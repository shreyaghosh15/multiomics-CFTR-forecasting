from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_JOBS = [
    ("results/Setup-A", "results/Analysis-Notebooks/Setup-A"),
    ("results/Setup-B/raw-features-simple", "results/Analysis-Notebooks/Setup-B/raw-features-simple"),
    (
        "results/Setup-B/raw-features-int-ext-grouped-holdout",
        "results/Analysis-Notebooks/Setup-B/raw-features-int-ext-grouped-holdout",
    ),
    (
        "results/Setup-B/raw-features-int-ext-fixed-external",
        "results/Analysis-Notebooks/Setup-B/raw-features-int-ext-fixed-external",
    ),
    (
        "results/Setup-D/D1/tabpfn-cohort-external-2to5",
        "results/Analysis-Notebooks/Setup-D/D1/tabpfn-cohort-external-2to5",
    ),
    (
        "results/Setup-D/D1/tabpfn-grouped-holdout",
        "results/Analysis-Notebooks/Setup-D/D1/tabpfn-grouped-holdout",
    ),
    (
        "results/Setup-D/D1/tabpfn-site-external-gh-to-others",
        "results/Analysis-Notebooks/Setup-D/D1/tabpfn-site-external-gh-to-others",
    ),
    (
        "results/Setup-D/D1/tabpfn-site-external-others-to-gh",
        "results/Analysis-Notebooks/Setup-D/D1/tabpfn-site-external-others-to-gh",
    ),
]


@dataclass(frozen=True)
class CombineJob:
    source_dir: Path
    output_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine per-target CSV result tables by appending rows into one CSV per filename. "
            "By default, this runs the eight analysis-prep jobs requested for Setups A, B, and D1."
        )
    )
    parser.add_argument(
        "--job",
        action="append",
        default=[],
        metavar="SOURCE=DEST",
        help=(
            "Optional override. SOURCE and DEST may be absolute or project-relative paths. "
            "Repeat for multiple jobs."
        ),
    )
    return parser.parse_args()


def _resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_jobs(raw_jobs: list[str]) -> list[CombineJob]:
    if not raw_jobs:
        return [CombineJob(_resolve_project_path(src), _resolve_project_path(dest)) for src, dest in DEFAULT_JOBS]

    jobs: list[CombineJob] = []
    for raw in raw_jobs:
        if "=" not in raw:
            raise ValueError(f"Invalid --job '{raw}'. Expected SOURCE=DEST.")
        src, dest = raw.split("=", 1)
        jobs.append(CombineJob(_resolve_project_path(src), _resolve_project_path(dest)))
    return jobs


def discover_target_dirs(source_dir: Path) -> list[Path]:
    target_dirs = sorted(
        [path for path in source_dir.iterdir() if path.is_dir() and any(path.glob("*.csv"))],
        key=lambda path: path.name,
    )
    if not target_dirs:
        raise FileNotFoundError(f"No per-target CSV folders found under {source_dir}")
    return target_dirs


def discover_common_csvs(target_dirs: list[Path]) -> list[str]:
    csv_sets = [{path.name for path in target_dir.glob("*.csv")} for target_dir in target_dirs]
    common = sorted(set.intersection(*csv_sets)) if csv_sets else []
    if not common:
        raise FileNotFoundError(f"No common CSV files found across targets: {[str(path) for path in target_dirs]}")
    return common


def read_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if header is None:
        raise ValueError(f"CSV file is empty: {csv_path}")
    return header


def combine_csv(csv_name: str, target_dirs: list[Path], output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / csv_name

    expected_header: list[str] | None = None
    rows_written = 0
    per_target_rows: dict[str, int] = {}

    with output_path.open("w", encoding="utf-8", newline="") as out_handle:
        writer = csv.writer(out_handle)

        for target_dir in target_dirs:
            src_path = target_dir / csv_name
            header = read_header(src_path)
            if expected_header is None:
                expected_header = header
                writer.writerow(header)
            elif header != expected_header:
                raise ValueError(f"Header mismatch in {src_path}; refusing to combine incompatible tables.")

            row_count = 0
            with src_path.open("r", encoding="utf-8-sig", newline="") as in_handle:
                reader = csv.reader(in_handle)
                next(reader, None)
                for row in reader:
                    writer.writerow(row)
                    row_count += 1

            rows_written += row_count
            per_target_rows[target_dir.name] = row_count

    return {
        "csv_name": csv_name,
        "output_path": output_path,
        "rows_written": rows_written,
        "n_columns": len(expected_header or []),
        "per_target_rows": per_target_rows,
    }


def run_job(job: CombineJob) -> list[dict[str, object]]:
    if not job.source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {job.source_dir}")

    target_dirs = discover_target_dirs(job.source_dir)
    common_csvs = discover_common_csvs(target_dirs)
    summaries = [combine_csv(csv_name, target_dirs, job.output_dir) for csv_name in common_csvs]

    print(f"[ok] {job.source_dir.relative_to(PROJECT_ROOT)} -> {job.output_dir.relative_to(PROJECT_ROOT)}")
    print(f"     targets={', '.join(path.name for path in target_dirs)}")
    for summary in summaries:
        counts = ", ".join(f"{target}={count}" for target, count in summary["per_target_rows"].items())
        print(
            f"     {summary['csv_name']}: rows={summary['rows_written']}, "
            f"cols={summary['n_columns']} [{counts}]"
        )
    return summaries


def main() -> None:
    args = parse_args()
    jobs = parse_jobs(args.job)
    for job in jobs:
        run_job(job)


if __name__ == "__main__":
    main()
