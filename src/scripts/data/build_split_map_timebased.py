"""
Build a frozen patient-level split map for the timebased-linear workflow.

Outputs (under data/processed/<version>/):
- timebased_patient_split_map.csv
- timebased_split_map_qc_report.csv

Notes:
- Splits are patient-level only.
- Holdout sampling is stratified by cohort.
- Sample type is recorded for monitoring, not used as a feature.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "timebased-linear")
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
COHORT_COL = "cohort"
SPLIT_COL = "eval_split"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build patient-level split map for timebased linear workflow.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--pairs-index", type=Path, default=None)
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-holdout-per-cohort", type=int, default=1)
    return p.parse_args()


def _processed_dir(version: str) -> Path:
    vn = version.strip().upper()
    if vn in {"LEGACY", "V0"}:
        return PROCESSED_ROOT
    return PROCESSED_ROOT / version


def _upstream_dir(base: Path) -> Path:
    return base.parent if base.name == "timebased-linear" else base


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _mode_or_unknown(series: pd.Series) -> str:
    vals = series.dropna().astype(str)
    if vals.empty:
        return "unknown"
    mode_vals = vals.mode(dropna=True)
    return str(mode_vals.iloc[0]) if not mode_vals.empty else "unknown"


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)
    upstream_dir = _upstream_dir(out_dir)

    pairs_path = args.pairs_index or (upstream_dir / "timebased_pairs_index.parquet")
    x_clin_path = args.x_clinical or (upstream_dir / "X_clinical_timebased.parquet")
    _require_exists(pairs_path, "timebased_pairs_index")
    _require_exists(x_clin_path, "X_clinical_timebased")

    pairs = pd.read_parquet(pairs_path)
    x_clin = pd.read_parquet(x_clin_path)

    req_pairs = {"row_id", ID_COL, COHORT_COL}
    miss_pairs = req_pairs - set(pairs.columns)
    if miss_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(miss_pairs)}")
    req_clin = {SAMPLE_ID_COL, ID_COL}
    miss_clin = req_clin - set(x_clin.columns)
    if miss_clin:
        raise ValueError(f"X_clinical_timebased missing required columns: {sorted(miss_clin)}")

    sampletype_col = "SampleType" if "SampleType" in x_clin.columns else None
    clin_pt = x_clin[[c for c in [ID_COL, sampletype_col] if c is not None]].copy()
    if sampletype_col is not None:
        clin_pt = (
            clin_pt.groupby(ID_COL, as_index=False)[sampletype_col]
            .agg(_mode_or_unknown)
            .rename(columns={sampletype_col: "sample_type_mode"})
        )
    else:
        clin_pt = x_clin[[ID_COL]].drop_duplicates().copy()
        clin_pt["sample_type_mode"] = "unknown"

    patient_df = (
        pairs.groupby(ID_COL, as_index=False)
        .agg(
            cohort=(COHORT_COL, "first"),
            n_pairs=("row_id", "size"),
            n_prev_samples=("prev_sample_id", "nunique"),
            n_next_samples=("next_sample_id", "nunique"),
        )
        .merge(clin_pt, on=ID_COL, how="left", validate="one_to_one")
    )
    if patient_df[ID_COL].duplicated().any():
        raise RuntimeError("Duplicate patients in patient split table.")

    rng = np.random.default_rng(int(args.seed))
    patient_df[SPLIT_COL] = "trainval"

    if not (0.0 < float(args.holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")

    for cohort, grp in patient_df.groupby("cohort", sort=True):
        idx = grp.index.to_numpy()
        n_pat = len(idx)
        if n_pat < 2:
            continue
        n_holdout = max(int(round(n_pat * float(args.holdout_fraction))), int(args.min_holdout_per_cohort))
        n_holdout = min(n_holdout, n_pat - 1)
        chosen = rng.choice(idx, size=n_holdout, replace=False)
        patient_df.loc[chosen, SPLIT_COL] = "holdout"

    out_map = out_dir / "timebased_patient_split_map.csv"
    out_qc = out_dir / "timebased_split_map_qc_report.csv"

    patient_df = patient_df.sort_values(["cohort", SPLIT_COL, ID_COL]).reset_index(drop=True)
    patient_df.to_csv(out_map, index=False)

    qc_rows: list[dict] = [
        {"metric": "n_patients_total", "value": int(len(patient_df))},
        {"metric": "n_patients_trainval", "value": int((patient_df[SPLIT_COL] == "trainval").sum())},
        {"metric": "n_patients_holdout", "value": int((patient_df[SPLIT_COL] == "holdout").sum())},
        {"metric": "seed", "value": int(args.seed)},
        {"metric": "holdout_fraction", "value": float(args.holdout_fraction)},
    ]
    for (cohort, split), g in patient_df.groupby(["cohort", SPLIT_COL], dropna=False):
        qc_rows.append({"metric": f"patients::{cohort}::{split}", "value": int(len(g))})
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)

    print(f"[ok] wrote {out_map}")
    print(f"[ok] wrote {out_qc}")
    print(
        f"Patients: total={len(patient_df)} trainval={(patient_df[SPLIT_COL] == 'trainval').sum()} "
        f"holdout={(patient_df[SPLIT_COL] == 'holdout').sum()}"
    )


if __name__ == "__main__":
    main()
