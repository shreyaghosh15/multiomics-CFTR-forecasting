"""
Build per-sample latent descriptor features from the integrated Setup-C spine.

Outputs (under data/processed/<version>/):
- latent_descriptors_per_sample.parquet
- latent_descriptors_qc_report.csv

This is the processed, model-ready latent table used by the full time-based
training-table builder. It keeps one row per Sample_ID and normalizes the
current preferred latent factor columns to stable names:
- latent__Factor_1
- ...
- latent__Factor_<N>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "timebased-linear-latent")
DEFAULT_INTEGRATED_SPINE = PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "integrated" / "tables" / "integrated_spine_samplewise.parquet"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TIME_COL = "Days_RelativeTo_ETI"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build processed latent per-sample descriptors from integrated spine.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Output version subfolder under data/processed.")
    p.add_argument("--integrated-spine", type=Path, default=DEFAULT_INTEGRATED_SPINE)
    return p.parse_args()


def _processed_dir(version: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / version


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}")


def _normalize_latent_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    latent_cols = [c for c in df.columns if c.startswith("latent__")]
    if not latent_cols:
        raise ValueError("Integrated spine does not contain any latent factor columns.")

    rename_map: dict[str, str] = {}
    normalized: list[str] = []
    seen: set[str] = set()
    for col in latent_cols:
        m = re.search(r"(Factor_\d+)$", col)
        if not m:
            continue
        new_col = f"latent__{m.group(1)}"
        if new_col in seen:
            raise ValueError(f"Multiple latent columns resolved to '{new_col}'")
        rename_map[col] = new_col
        normalized.append(new_col)
        seen.add(new_col)

    if not normalized:
        raise ValueError("Could not normalize any latent factor columns from integrated spine.")

    return df.rename(columns=rename_map).copy(), normalized


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    _require_exists(args.integrated_spine, "integrated_spine_samplewise")
    spine = pd.read_parquet(args.integrated_spine)

    required = {SAMPLE_ID_COL, "CanonicalPatient", "CanonicalCohort"}
    miss = required - set(spine.columns)
    if miss:
        raise ValueError(f"Integrated spine missing required columns: {sorted(miss)}")
    _unique_key_check(spine, SAMPLE_ID_COL, "integrated_spine_samplewise")

    spine, latent_cols = _normalize_latent_columns(spine)

    keep_cols = [c for c in [SAMPLE_ID_COL, "CanonicalPatient", VISIT_COL, "CanonicalCohort", "CanonicalDay"] if c in spine.columns]
    keep_cols.extend([c for c in latent_cols if c in spine.columns])
    out = spine[keep_cols].copy()
    out = out.rename(
        columns={
            "CanonicalPatient": ID_COL,
            "CanonicalCohort": "Cohort",
            "CanonicalDay": TIME_COL,
        }
    )

    out_path = out_dir / "latent_descriptors_per_sample.parquet"
    out.to_parquet(out_path, index=False)

    qc = pd.DataFrame(
        [
            {"metric": "rows_total", "value": int(len(out))},
            {"metric": "patients_total", "value": int(out[ID_COL].nunique())},
            {"metric": "latent_feature_columns", "value": int(len(latent_cols))},
        ]
        + [
            {"metric": f"non_null::{col}", "value": int(pd.to_numeric(out[col], errors="coerce").notna().sum())}
            for col in latent_cols
        ]
    )
    qc_path = out_dir / "latent_descriptors_qc_report.csv"
    qc.to_csv(qc_path, index=False)

    print(f"[ok] wrote {out_path}")
    print(f"[ok] wrote {qc_path}")


if __name__ == "__main__":
    main()
