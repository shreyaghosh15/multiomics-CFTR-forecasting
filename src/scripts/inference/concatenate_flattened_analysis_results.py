from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = PROJECT_ROOT / "results"
ANALYSIS_ROOT = RESULTS_ROOT / "Analysis-Notebooks"
DEFAULT_OUTPUT_DIR = ANALYSIS_ROOT / "All-Setups" / "tables"
TARGET_FOLDERS = ["BMI", "FEV1pp", "MEF25", "LCI", "SweatCl"]

CLASSICAL_SOURCE_FILES = [
    "coefficients.csv",
    "cv_fold_metrics.csv",
    "cv_overfit_gaps.csv",
    "cv_overfit_summary.csv",
    "cv_summary.csv",
    "delta_vs_baseline.csv",
    "delta_vs_dummy.csv",
    "feature_bootstrap_inference.csv",
    "feature_importances.csv",
    "holdout_metrics.csv",
    "permutation_tests.csv",
    "predictions.csv",
]

TABPFN_SOURCE_FILES = [
    "metrics.csv",
    "permutation_null.csv",
    "predictions.csv",
    "significance.csv",
    "uncertainty_predictions.csv",
    "uncertainty_summary.csv",
    "run_info.json",
]

DEFAULT_CLASSICAL_UNIT_ROOTS = [
    RESULTS_ROOT / "Setup-A" / "rerun-with-permtest",
    RESULTS_ROOT / "Setup-B" / "raw-features-simple",
    RESULTS_ROOT / "Setup-B" / "descriptor-features-6to11-12plus-to-2to5",
    RESULTS_ROOT / "Setup-B" / "descriptor-features-grouped-holdout",
    RESULTS_ROOT / "Setup-B" / "raw-features-int-ext-grouped-holdout",
    RESULTS_ROOT / "Setup-B" / "raw-features-int-ext-fixed-external",
    RESULTS_ROOT / "Setup-C" / "MOFA" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C" / "MOFA" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C" / "MOFA" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C" / "MOFA" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-C" / "MOFAplus" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C" / "MOFAplus" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C" / "MOFAplus" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C" / "MOFAplus" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-C" / "MEFISTO" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C" / "MEFISTO" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C" / "MEFISTO" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C" / "MEFISTO" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-B2" / "descriptor-features" / "grouped_holdout",
    RESULTS_ROOT / "Setup-B2" / "descriptor-features" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-B2" / "descriptor-features" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-B2" / "descriptor-features" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-B2" / "raw-features-int-ext" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-B2" / "raw-features-int-ext" / "grouped_holdout",
    RESULTS_ROOT / "Setup-B2" / "raw-features-int-ext" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-B2" / "raw-features-int-ext" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-C2" / "MEFISTO" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C2" / "MEFISTO" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C2" / "MEFISTO" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C2" / "MEFISTO" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-C2" / "MOFA" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C2" / "MOFA" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C2" / "MOFA" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C2" / "MOFA" / "site_external_hg_to_hannover",
    RESULTS_ROOT / "Setup-C2" / "MOFAplus" / "cohort_external_2to5",
    RESULTS_ROOT / "Setup-C2" / "MOFAplus" / "grouped_holdout",
    RESULTS_ROOT / "Setup-C2" / "MOFAplus" / "site_external_hannover_to_hg",
    RESULTS_ROOT / "Setup-C2" / "MOFAplus" / "site_external_hg_to_hannover",
]

DEFAULT_TABPFN_UNIT_ROOTS = [
    RESULTS_ROOT / "Setup-D" / "D1" / "metagenome-required-retrain-final-500" / "tabpfn-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D1" / "metagenome-required-retrain-final-500" / "tabpfn-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D1" / "metagenome-required-retrain-final-500" / "tabpfn-site-external-gh-to-others",
    RESULTS_ROOT / "Setup-D" / "D1" / "metagenome-required-retrain-final-500" / "tabpfn-site-external-others-to-gh",
    RESULTS_ROOT / "Setup-D" / "D2.1" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2.1" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2.1" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-site-balanced-hg-to-hannover",
    RESULTS_ROOT / "Setup-D" / "D2.1" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-site-balanced-hannover-to-hg",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-site-external-gh-to-others",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-site-external-others-to-gh",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-full-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-full-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-full-site-external-gh-to-others",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-full-site-external-others-to-gh",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-site-external-gh-to-others",
    RESULTS_ROOT / "Setup-D" / "D2" / "metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-site-external-others-to-gh",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-site-balanced-hannover-to-hg",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-fewshot-k3-site-balanced-hg-to-hannover",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-site-balanced-hannover-to-hg",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-full-site-balanced-hg-to-hannover",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-cohort-external-2to5",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-grouped-holdout",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-site-balanced-hannover-to-hg",
    RESULTS_ROOT / "Setup-D" / "D2.2" / "balanced-metagenome-required-retrain-final-500" / "tabpfn-default-oneshot-site-balanced-hg-to-hannover",
]

EXCLUDED_ANALYSIS_PARTS = {
    "__pycache__",
    "_tabpfn_manual_extract_test",
    "All-Setups",
    "Final-Rule-Tables",
    "figures",
    "selection_tables",
    "tables",
}


def _resolve_repo_path(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _resolve_analysis_unit(root: Path | str) -> Path:
    path = _resolve_repo_path(root)
    if path.is_file():
        path = path.parent

    analysis_root = ANALYSIS_ROOT.resolve()
    results_root = RESULTS_ROOT.resolve()

    try:
        path.relative_to(analysis_root)
        return path
    except ValueError:
        pass

    try:
        relative = path.relative_to(results_root)
    except ValueError as exc:
        raise ValueError(f"Path must live under {RESULTS_ROOT} or {ANALYSIS_ROOT}: {path}") from exc

    if relative.parts and relative.parts[0] == "Analysis-Notebooks":
        relative = Path(*relative.parts[1:])
    analysis_candidate = analysis_root / relative
    if analysis_candidate.exists():
        return analysis_candidate
    return path


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            ordered.append(resolved)
            seen.add(resolved)
    return ordered


def _discover_analysis_units(expected_files: Sequence[str]) -> list[Path]:
    required = set(expected_files)
    units: list[Path] = []
    for directory in ANALYSIS_ROOT.rglob("*"):
        if not directory.is_dir():
            continue
        relative = directory.relative_to(ANALYSIS_ROOT)
        if any(part in EXCLUDED_ANALYSIS_PARTS for part in relative.parts):
            continue
        present_files = {child.name for child in directory.iterdir() if child.is_file()}
        if required.issubset(present_files):
            units.append(directory.resolve())
    return sorted(_dedupe_paths(units), key=lambda path: path.relative_to(ANALYSIS_ROOT).as_posix())


def _relative_to_results_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(RESULTS_ROOT.resolve())
    except ValueError:
        return resolved
    return relative


def _unit_relative_parts(unit_dir: Path) -> tuple[str, ...]:
    relative = _relative_to_results_root(unit_dir)
    parts = relative.parts
    if parts and parts[0] == "Analysis-Notebooks":
        parts = parts[1:]
    return parts


def _normalize_token(value: str) -> str:
    return value.lower().replace("-", "_").replace(" ", "_")


def _infer_split_mode(relative_unit: Path) -> object:
    text = "/".join(_normalize_token(part) for part in relative_unit.parts)
    patterns = [
        "site_balanced_hannover_to_hg",
        "site_balanced_hg_to_hannover",
        "site_external_hannover_to_hg",
        "site_external_hg_to_hannover",
        "site_external_others_to_gh",
        "site_external_gh_to_others",
        "cohort_external_2to5",
        "6to11_12plus_to_2to5",
        "fixed_external",
        "grouped_holdout",
    ]
    for pattern in patterns:
        if pattern in text:
            return "cohort_external_2to5" if pattern == "6to11_12plus_to_2to5" else pattern
    return pd.NA


def _build_classical_metadata(unit_dir: Path) -> dict[str, object]:
    parts = _unit_relative_parts(unit_dir)
    return {
        "framework": "classical_suite",
        "analysis_unit": Path(*parts).as_posix() if parts else pd.NA,
        "unit_name": parts[-1] if parts else pd.NA,
        "results_setup": parts[0] if len(parts) >= 1 else pd.NA,
        "results_subsetup": parts[1] if len(parts) >= 2 else pd.NA,
        "split_mode_raw": parts[-1] if parts else pd.NA,
        "split_mode": _infer_split_mode(Path(*parts)) if parts else pd.NA,
    }


def _build_tabpfn_metadata(unit_dir: Path) -> dict[str, object]:
    parts = _unit_relative_parts(unit_dir)
    branch = parts[1] if len(parts) >= 2 else pd.NA
    training_recipe = parts[2] if len(parts) >= 4 else pd.NA
    run_name = parts[3] if len(parts) >= 4 else (parts[2] if len(parts) >= 3 else pd.NA)
    return {
        "framework": "tabpfn",
        "analysis_unit": Path(*parts).as_posix() if parts else pd.NA,
        "unit_name": parts[-1] if parts else pd.NA,
        "results_setup": parts[0] if len(parts) >= 1 else pd.NA,
        "results_subsetup": run_name,
        "results_branch": branch,
        "training_recipe": training_recipe,
        "split_mode_raw": run_name,
        "split_mode": _infer_split_mode(Path(*parts)) if parts else pd.NA,
    }


def _load_source_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        raw_text = path.read_text(encoding="utf-8-sig")
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError:
            return pd.DataFrame(
                [
                    {
                        "run_info_parse_mode": "raw_text",
                        "run_info_raw_text": raw_text,
                    }
                ]
            )

        frame = pd.json_normalize(raw, sep="__")
        if frame.empty and len(frame.columns) == 0:
            frame = pd.DataFrame([{}])
        frame["run_info_parse_mode"] = "json"
        frame["run_info_raw_json"] = json.dumps(raw, ensure_ascii=False, sort_keys=True)
        return frame
    return pd.read_csv(path, low_memory=False)


def _prepend_metadata(frame: pd.DataFrame, metadata: dict[str, object]) -> pd.DataFrame:
    enriched = frame.copy()
    for key, value in reversed(list(metadata.items())):
        enriched.insert(0, key, value)
    return enriched


def _has_per_target_layout(unit_dir: Path) -> bool:
    return all((unit_dir / target).is_dir() for target in TARGET_FOLDERS)


def _load_combined_target_frame(unit_dir: Path, source_file: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for target in TARGET_FOLDERS:
        source_path = unit_dir / target / source_file
        if not source_path.exists():
            raise FileNotFoundError(f"Missing expected target file: {source_path}")
        frame = _load_source_frame(source_path)
        if "target" not in frame.columns:
            frame.insert(0, "target", target)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def _load_unit_source(unit_dir: Path, source_file: str) -> tuple[pd.DataFrame, object, str]:
    direct_source = unit_dir / source_file
    if direct_source.exists():
        relpath = _relative_to_results_root(direct_source).as_posix()
        return _load_source_frame(direct_source), relpath, "flattened_unit"

    if _has_per_target_layout(unit_dir):
        unit_rel = _relative_to_results_root(unit_dir).as_posix()
        relpath = f"{unit_rel}/<target>/{source_file}"
        return _load_combined_target_frame(unit_dir, source_file), relpath, "combined_from_target_dirs"

    raise FileNotFoundError(f"Missing expected source file: {direct_source}")


def _write_output(frame: pd.DataFrame, manifest: pd.DataFrame, output_path: Path | str | None) -> None:
    if output_path is None:
        return
    destination = _resolve_repo_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    manifest_path = destination.with_name(f"{destination.stem}_manifest.csv")
    manifest.to_csv(manifest_path, index=False)


def _concatenate_units(
    unit_roots: Sequence[Path | str] | None,
    source_files: Sequence[str],
    default_unit_roots: Sequence[Path | str],
    metadata_builder,
    output_path: Path | str | None,
    strict: bool,
) -> pd.DataFrame:
    if unit_roots:
        unit_dirs = _dedupe_paths(_resolve_analysis_unit(root) for root in unit_roots)
    else:
        unit_dirs = _dedupe_paths(_resolve_analysis_unit(root) for root in default_unit_roots)

    if not unit_dirs:
        raise FileNotFoundError("No matching flattened analysis units were found.")

    frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []
    column_order: list[str] = []
    seen_columns: set[str] = set()

    for unit_dir in unit_dirs:
        if not unit_dir.exists():
            raise FileNotFoundError(f"Flattened analysis unit does not exist: {unit_dir}")

        metadata = metadata_builder(unit_dir)
        for source_file in source_files:
            try:
                source_frame, source_relpath, source_origin = _load_unit_source(unit_dir, source_file)
            except FileNotFoundError:
                if strict:
                    raise
                continue

            manifest_rows.append(
                {
                    **metadata,
                    "source_file": source_file,
                    "source_relpath": source_relpath,
                    "source_origin": source_origin,
                    "n_rows": int(len(source_frame)),
                    "n_source_columns": int(len(source_frame.columns)),
                }
            )

            enriched = _prepend_metadata(
                source_frame,
                {
                    **metadata,
                    "source_file": source_file,
                    "source_relpath": source_relpath,
                    "source_origin": source_origin,
                },
            )
            frames.append(enriched)
            for column in enriched.columns:
                if column not in seen_columns:
                    seen_columns.add(column)
                    column_order.append(column)

    combined = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if column_order:
        combined = combined.reindex(columns=column_order)

    manifest = pd.DataFrame(manifest_rows)
    if not manifest.empty:
        manifest = manifest.sort_values(
            ["results_setup", "results_subsetup", "analysis_unit", "source_file"],
            na_position="last",
        ).reset_index(drop=True)

    _write_output(combined, manifest, output_path)
    return combined


def concatenate_classical_flattened_results(
    unit_roots: Sequence[Path | str] | None = None,
    output_path: Path | str | None = DEFAULT_OUTPUT_DIR / "all_results_classical.csv",
    strict: bool = True,
) -> pd.DataFrame:
    return _concatenate_units(
        unit_roots=unit_roots,
        source_files=CLASSICAL_SOURCE_FILES,
        default_unit_roots=DEFAULT_CLASSICAL_UNIT_ROOTS,
        metadata_builder=_build_classical_metadata,
        output_path=output_path,
        strict=strict,
    )


def concatenate_tabpfn_flattened_results(
    unit_roots: Sequence[Path | str] | None = None,
    output_path: Path | str | None = DEFAULT_OUTPUT_DIR / "all_results_tabpfn.csv",
    strict: bool = True,
) -> pd.DataFrame:
    return _concatenate_units(
        unit_roots=unit_roots,
        source_files=TABPFN_SOURCE_FILES,
        default_unit_roots=DEFAULT_TABPFN_UNIT_ROOTS,
        metadata_builder=_build_tabpfn_metadata,
        output_path=output_path,
        strict=strict,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Concatenate flattened Analysis-Notebooks result files into one classical-suite CSV "
            "and one TabPFN CSV."
        )
    )
    parser.add_argument(
        "--framework",
        choices=["classical", "tabpfn", "both"],
        default="both",
        help="Which consolidated output(s) to build.",
    )
    parser.add_argument(
        "--classical-root",
        action="append",
        default=[],
        help=(
            "Optional flattened-unit root for classical-suite results. Paths may point under "
            "results/... or results/Analysis-Notebooks/.... Repeat for multiple units."
        ),
    )
    parser.add_argument(
        "--tabpfn-root",
        action="append",
        default=[],
        help=(
            "Optional flattened-unit root for TabPFN results. Paths may point under results/... "
            "or results/Analysis-Notebooks/.... Repeat for multiple units."
        ),
    )
    parser.add_argument(
        "--classical-output",
        default=str(DEFAULT_OUTPUT_DIR / "all_results_classical.csv"),
        help="CSV path for the classical-suite concatenation.",
    )
    parser.add_argument(
        "--tabpfn-output",
        default=str(DEFAULT_OUTPUT_DIR / "all_results_tabpfn.csv"),
        help="CSV path for the TabPFN concatenation.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Build the concatenated DataFrame(s) but do not write CSV output.",
    )
    parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Skip missing source files instead of failing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strict = not args.non_strict

    if args.framework in {"classical", "both"}:
        classical = concatenate_classical_flattened_results(
            unit_roots=args.classical_root or None,
            output_path=None if args.no_write else args.classical_output,
            strict=strict,
        )
        print(
            f"[classical] rows={len(classical):,}, "
            f"units={classical['analysis_unit'].nunique():,}, "
            f"source_files={classical['source_file'].nunique():,}"
        )

    if args.framework in {"tabpfn", "both"}:
        tabpfn = concatenate_tabpfn_flattened_results(
            unit_roots=args.tabpfn_root or None,
            output_path=None if args.no_write else args.tabpfn_output,
            strict=strict,
        )
        print(
            f"[tabpfn] rows={len(tabpfn):,}, "
            f"units={tabpfn['analysis_unit'].nunique():,}, "
            f"source_files={tabpfn['source_file'].nunique():,}"
        )


if __name__ == "__main__":
    main()
