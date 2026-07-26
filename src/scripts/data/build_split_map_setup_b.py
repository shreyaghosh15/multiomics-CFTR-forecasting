"""
Build a frozen patient-level split map for Setup-B descriptor-features.

Outputs (under data/processed/Setup-B/descriptor-features/):
- timebased_patient_split_map.csv
- timebased_split_map_qc_report.csv

Notes:
- Splits are patient-level only.
- Holdout sampling is stratified by cohort and observed secretome availability.
- Clinical + metagenome is the required backbone; secretome is optional and
  recorded for monitoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-B") / "descriptor-features")
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
COHORT_COL = "cohort"
SPLIT_COL = "eval_split"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build patient-level split map for Setup-B descriptor-features.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--pairs-index", type=Path, default=None)
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--x-metagenome", type=Path, default=None)
    p.add_argument("--x-secretome", type=Path, default=None)
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-holdout-per-stratum", type=int, default=1)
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


def _mode_lower_or_unknown(series: pd.Series) -> str:
    vals = series.dropna().astype(str).str.strip()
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
    x_mg_path = args.x_metagenome or (upstream_dir / "mg_descriptors_per_sample.parquet")
    x_secr_path = args.x_secretome or (upstream_dir / "secr_descriptors_per_sample__obs.parquet")
    _require_exists(pairs_path, "timebased_pairs_index")
    _require_exists(x_clin_path, "X_clinical_timebased")
    _require_exists(x_mg_path, "mg_descriptors_per_sample")
    _require_exists(x_secr_path, "secr_descriptors_per_sample__obs")

    pairs = pd.read_parquet(pairs_path)
    x_clin = pd.read_parquet(x_clin_path)
    x_mg = pd.read_parquet(x_mg_path)
    x_secr = pd.read_parquet(x_secr_path)

    req_pairs = {"row_id", ID_COL, COHORT_COL}
    miss_pairs = req_pairs - set(pairs.columns)
    if miss_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(miss_pairs)}")
    req_clin = {SAMPLE_ID_COL, ID_COL}
    miss_clin = req_clin - set(x_clin.columns)
    if miss_clin:
        raise ValueError(f"X_clinical_timebased missing required columns: {sorted(miss_clin)}")
    req_mg = {SAMPLE_ID_COL, ID_COL}
    miss_mg = req_mg - set(x_mg.columns)
    if miss_mg:
        raise ValueError(f"mg_descriptors_per_sample missing required columns: {sorted(miss_mg)}")
    req_secr = {SAMPLE_ID_COL, ID_COL}
    miss_secr = req_secr - set(x_secr.columns)
    if miss_secr:
        raise ValueError(f"secr_descriptors_per_sample__obs missing required columns: {sorted(miss_secr)}")

    sampletype_col = "SampleType" if "SampleType" in x_clin.columns else None
    site_col = "Site" if "Site" in x_clin.columns else None
    clin_pt = x_clin[[c for c in [ID_COL, sampletype_col, site_col] if c is not None]].copy()
    if sampletype_col is not None:
        clin_pt = (
            clin_pt.groupby(ID_COL, as_index=False)[sampletype_col]
            .agg(_mode_or_unknown)
            .rename(columns={sampletype_col: "sample_type_mode"})
        )
    else:
        clin_pt = x_clin[[ID_COL]].drop_duplicates().copy()
        clin_pt["sample_type_mode"] = "unknown"

    if site_col is not None:
        site_pt = (
            x_clin[[ID_COL, site_col]]
            .groupby(ID_COL, as_index=False)[site_col]
            .agg(_mode_lower_or_unknown)
            .rename(columns={site_col: "site_mode"})
        )
        clin_pt = clin_pt.merge(site_pt, on=ID_COL, how="left", validate="one_to_one")
    else:
        clin_pt["site_mode"] = "unknown"

    mg_pt = (
        x_mg[[ID_COL, SAMPLE_ID_COL]]
        .drop_duplicates()
        .groupby(ID_COL, as_index=False)
        .agg(n_metagenome_samples=(SAMPLE_ID_COL, "nunique"))
    )
    mg_pt["has_metagenome_any"] = mg_pt["n_metagenome_samples"].gt(0)

    secr_pt = (
        x_secr[[ID_COL, SAMPLE_ID_COL]]
        .drop_duplicates()
        .groupby(ID_COL, as_index=False)
        .agg(n_secretome_samples=(SAMPLE_ID_COL, "nunique"))
    )
    secr_pt["has_secretome_any"] = secr_pt["n_secretome_samples"].gt(0)

    patient_df = (
        pairs.groupby(ID_COL, as_index=False)
        .agg(
            cohort=(COHORT_COL, "first"),
            n_pairs=("row_id", "size"),
            n_prev_samples=("prev_sample_id", "nunique"),
            n_next_samples=("next_sample_id", "nunique"),
        )
        .merge(clin_pt, on=ID_COL, how="left", validate="one_to_one")
        .merge(mg_pt, on=ID_COL, how="left", validate="one_to_one")
        .merge(secr_pt, on=ID_COL, how="left", validate="one_to_one")
    )
    patient_df["n_metagenome_samples"] = pd.to_numeric(patient_df["n_metagenome_samples"], errors="coerce").fillna(0).astype(int)
    patient_df["has_metagenome_any"] = patient_df["n_metagenome_samples"].gt(0)
    patient_df["n_secretome_samples"] = pd.to_numeric(patient_df["n_secretome_samples"], errors="coerce").fillna(0).astype(int)
    patient_df["has_secretome_any"] = patient_df["n_secretome_samples"].gt(0)

    if patient_df[ID_COL].duplicated().any():
        raise RuntimeError("Duplicate patients in patient split table.")

    rng = np.random.default_rng(int(args.seed))
    patient_df[SPLIT_COL] = "trainval"

    if not (0.0 < float(args.holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")

    strata_cols = ["cohort", "has_secretome_any"]
    sampleable = patient_df[patient_df["has_metagenome_any"]].copy()
    for _, grp in sampleable.groupby(strata_cols, sort=True, dropna=False):
        idx = grp.index.to_numpy()
        n_pat = len(idx)
        if n_pat < 2:
            continue
        n_holdout = max(int(round(n_pat * float(args.holdout_fraction))), int(args.min_holdout_per_stratum))
        n_holdout = min(n_holdout, n_pat - 1)
        chosen = rng.choice(idx, size=n_holdout, replace=False)
        patient_df.loc[chosen, SPLIT_COL] = "holdout"

    out_map = out_dir / "timebased_patient_split_map.csv"
    out_qc = out_dir / "timebased_split_map_qc_report.csv"

    patient_df = patient_df.sort_values(["cohort", "has_secretome_any", SPLIT_COL, ID_COL]).reset_index(drop=True)
    patient_df.to_csv(out_map, index=False)

    qc_rows: list[dict] = [
        {"metric": "n_patients_total", "value": int(len(patient_df))},
        {"metric": "n_patients_trainval", "value": int((patient_df[SPLIT_COL] == "trainval").sum())},
        {"metric": "n_patients_holdout", "value": int((patient_df[SPLIT_COL] == "holdout").sum())},
        {"metric": "n_patients_with_metagenome", "value": int(patient_df["has_metagenome_any"].sum())},
        {"metric": "n_patients_with_secretome", "value": int(patient_df["has_secretome_any"].sum())},
        {"metric": "seed", "value": int(args.seed)},
        {"metric": "holdout_fraction", "value": float(args.holdout_fraction)},
    ]
    for (cohort, has_secretome, split), g in patient_df.groupby(["cohort", "has_secretome_any", SPLIT_COL], dropna=False):
        suffix = "with_secretome" if bool(has_secretome) else "without_secretome"
        qc_rows.append({"metric": f"patients::{cohort}::{suffix}::{split}", "value": int(len(g))})
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)

    print(f"[ok] wrote {out_map}")
    print(f"[ok] wrote {out_qc}")
    print(
        f"Patients: total={len(patient_df)} trainval={(patient_df[SPLIT_COL] == 'trainval').sum()} "
        f"holdout={(patient_df[SPLIT_COL] == 'holdout').sum()}"
    )


if __name__ == "__main__":
    main()
