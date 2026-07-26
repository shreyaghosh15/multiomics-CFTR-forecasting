"""
build_X_clinical.py

Build per-visit clinical feature tables keyed by Pseudonym.

Outputs (for each visit Vx):
  data/processed/X_clinical__Vx__baseline.parquet  (Age, Sex, Days_RelativeTo_ETI)
  data/processed/X_clinical__Vx__batch.parquet     (Cohort, Site, SampleType)
  data/processed/X_clinical__Vx__obs.parquet       (combined)

Notes:
- Uses Visit as authoritative
- Drops target biomarker columns (so we don't leak targets as features)
- Splits covariates into baseline (biology) vs batch (design/collection)
"""

import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
IN_PATH = PROJECT_ROOT / "data" / "interim" / "clinical" / "cf_clinical_commoncols.csv"
DEFAULT_VERSION = "Setup-B-pairwise-non-imputed"

ID_COL = "Pseudonym"
VISIT_COL = "Visit"
VALID_VISITS = ["V1", "V2", "V3", "V4", "V5"]
ETI_COHORTS = {"CF_6to11", "CF_12plus"}

# Target columns to exclude from features to avoid leakage
TARGET_COLS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]

# Baseline covariates (patient biology + ETI timing anchor)
BASELINE_COVARIATES = ["Sex", "Age", "Days_RelativeTo_ETI"]

# Batch/design covariates (collection artifacts - use only in "adjusted" models)
BATCH_COVARIATES = ["Cohort", "Site", "Sample_Type", "SampleType"]

# Always drop (redundant or not useful)
DROP_ALWAYS = ["AgeGroup", "age"]  # AgeGroup is binned Age; lowercase "age" is duplicate


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build baseline clinical feature tables.")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=(
            "Data version label. Defaults to Setup-B-pairwise-non-imputed; "
            "use V0/LEGACY to write to data/processed root."
        ),
    )
    parser.add_argument(
        "--visits",
        nargs="*",
        default=VALID_VISITS,
        help="Visits to build (default: V1 V2 V3 V4 V5).",
    )
    return parser.parse_args()


def _processed_root(version: str) -> Path:
    version_norm = version.strip().upper()
    if version_norm in {"V0", "LEGACY"}:
        return PROJECT_ROOT / "data" / "processed"
    return PROJECT_ROOT / "data" / "processed" / version_norm


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_PATH, na_values=["", " "])

    required = {ID_COL, VISIT_COL}
    if missing := required - set(df.columns):
        raise ValueError(f"Input missing required columns: {sorted(missing)}")

    if args.version.strip().upper() == "V1" and "Cohort" in df.columns:
        df = df[df["Cohort"].isin(ETI_COHORTS)].copy()

    visits = [v for v in args.visits if v in VALID_VISITS]
    if not visits:
        raise ValueError("No valid visits provided. Use visits from V1..V5.")

    # Standardize column name once
    if "Sample_Type" in df.columns:
        df = df.rename(columns={"Sample_Type": "SampleType"})

    for visit in visits:
        out_baseline = out_dir / f"X_clinical__{visit}__baseline.parquet"
        out_batch = out_dir / f"X_clinical__{visit}__batch.parquet"
        out_combined = out_dir / f"X_clinical__{visit}__obs.parquet"

        df_v = df[df[VISIT_COL] == visit].copy()
        if df_v.empty:
            print(f"[skip] No rows for {visit}")
            continue

        # Keep one sample per patient for this visit (sputum > throat swab)
        if "Sample_ID" in df_v.columns:
            sid = df_v["Sample_ID"].astype(str).str.upper()
            df_v["_prio"] = sid.str.endswith("_SP").astype(int) * 2 + sid.str.endswith("_TS").astype(int)
            df_v = (
                df_v.sort_values([ID_COL, "_prio"], ascending=[True, False])
                .drop_duplicates(ID_COL)
                .drop(columns="_prio")
            )

        all_cols = [ID_COL] + [c for c in BASELINE_COVARIATES + BATCH_COVARIATES if c in df_v.columns]
        X = df_v[all_cols].drop(columns=[c for c in TARGET_COLS if c in all_cols], errors="ignore")

        if X[ID_COL].isna().any():
            raise ValueError(f"Found missing {ID_COL} values for {visit}.")
        X = X.drop_duplicates(ID_COL).sort_values(ID_COL).reset_index(drop=True)

        baseline_cols = [c for c in X.columns if c == ID_COL or c in BASELINE_COVARIATES]
        batch_cols = [c for c in X.columns if c == ID_COL or c in BATCH_COVARIATES]

        X[baseline_cols].to_parquet(out_baseline, index=False)
        X[batch_cols].to_parquet(out_batch, index=False)
        X.to_parquet(out_combined, index=False)

        print(f"Done. {out_baseline}: {len(X)} patients")
        print(f"Done. {out_batch}: {len(X)} patients")
        print(f"Done. {out_combined}: {len(X)} patients")


if __name__ == "__main__":
    main()
