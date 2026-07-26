"""
Build minimal future-prediction training tables for Setup-D simplified timebased.

Inputs:
- data/processed/Setup-C-time/X_clinical_timebased.parquet
- data/processed/Setup-C-time/timebased_pairs_index.parquet
- data/processed/Setup-C-time/timebased_targets_long.parquet
- data/processed/Setup-C-time/timebased-linear-latent/latent_descriptors_per_sample.parquet
- data/processed/Setup-C-time/timebased-linear/timebased_patient_split_map.csv

Outputs (under data/processed/<version>/):
- train_time__<TARGET>.parquet
- setup_d_simplified_timebased_qc_report.csv

Notes:
- Each row predicts y_next from data available at the previous sample only.
- No history summaries, visit labels, or engineered xprev__/xhist__/hist__* blocks.
- Predictors are current-row clinical/time covariates, forecast horizon, y_prev,
  and latent Factor_1-3 only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = "Setup-D-simplified-timebased"

TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
ROW_ID_COL = "row_id"
SPLIT_COL = "eval_split"
COHORT_COL = "cohort"
SAMPLE_TYPE_COL = "sample_type_mode"

CLINICAL_FEATURES = [
    "Age",
    "Sex",
    "clin__time__days_since_eti",
    "clin__time__log1p_abs_days_since_eti",
    "clin__time__is_pre_eti",
    "clin__time__days_imputed_flag",
]
LATENT_FEATURES = ["latent__Factor_1", "latent__Factor_2", "latent__Factor_3"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build minimal Setup-D future-prediction training tables.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--pairs-index", type=Path, default=None)
    p.add_argument("--targets-long", type=Path, default=None)
    p.add_argument("--latent", type=Path, default=None)
    p.add_argument("--split-map", type=Path, default=None)
    p.add_argument("--targets", nargs="*", default=TARGETS)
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


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = PROJECT_ROOT / "data" / "processed" / "Setup-C-time"
    x_clin_path = args.x_clinical or (base_dir / "X_clinical_timebased.parquet")
    pairs_path = args.pairs_index or (base_dir / "timebased_pairs_index.parquet")
    targets_long_path = args.targets_long or (base_dir / "timebased_targets_long.parquet")
    latent_path = args.latent or (base_dir / "timebased-linear-latent" / "latent_descriptors_per_sample.parquet")
    split_map_path = args.split_map or (base_dir / "timebased-linear" / "timebased_patient_split_map.csv")

    for pth, label in [
        (x_clin_path, "X_clinical_timebased"),
        (pairs_path, "timebased_pairs_index"),
        (targets_long_path, "timebased_targets_long"),
        (latent_path, "latent_descriptors_per_sample"),
        (split_map_path, "timebased_patient_split_map"),
    ]:
        _require_exists(pth, label)

    x_clin = pd.read_parquet(x_clin_path)
    pairs = pd.read_parquet(pairs_path)
    targets_long = pd.read_parquet(targets_long_path)
    latent = pd.read_parquet(latent_path)
    split_map = pd.read_csv(split_map_path, na_values=["", " "])

    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(pairs, ROW_ID_COL, "timebased_pairs_index")
    _unique_key_check(latent, SAMPLE_ID_COL, "latent_descriptors_per_sample")
    _unique_key_check(split_map, ID_COL, "timebased_patient_split_map")

    required_pairs = {ROW_ID_COL, ID_COL, COHORT_COL, "prev_sample_id", "delta_days"}
    missing_pairs = required_pairs - set(pairs.columns)
    if missing_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(missing_pairs)}")

    required_targets = {ROW_ID_COL, "target", "y_prev", "y_next", "has_y_prev"}
    missing_targets = required_targets - set(targets_long.columns)
    if missing_targets:
        raise ValueError(f"timebased_targets_long missing required columns: {sorted(missing_targets)}")

    if SPLIT_COL not in split_map.columns:
        raise ValueError(f"timebased_patient_split_map missing required column '{SPLIT_COL}'")

    missing_clin = set(CLINICAL_FEATURES + [SAMPLE_ID_COL, ID_COL]) - set(x_clin.columns)
    if missing_clin:
        raise ValueError(f"X_clinical_timebased missing required columns: {sorted(missing_clin)}")

    missing_latent = set(LATENT_FEATURES + [SAMPLE_ID_COL]) - set(latent.columns)
    if missing_latent:
        raise ValueError(f"latent_descriptors_per_sample missing required columns: {sorted(missing_latent)}")

    clin_small = x_clin[[SAMPLE_ID_COL, ID_COL] + CLINICAL_FEATURES].copy()
    latent_small = latent[[SAMPLE_ID_COL] + LATENT_FEATURES].copy()
    split_small = split_map[[c for c in [ID_COL, SPLIT_COL, SAMPLE_TYPE_COL] if c in split_map.columns]].copy()
    pairs_small = pairs[[c for c in [ROW_ID_COL, ID_COL, COHORT_COL, "prev_sample_id", "next_sample_id", "delta_days"] if c in pairs.columns]].copy()

    anchors = pairs_small.merge(split_small, on=ID_COL, how="left", validate="many_to_one")
    if anchors[SPLIT_COL].isna().any():
        missing_patients = anchors.loc[anchors[SPLIT_COL].isna(), ID_COL].dropna().astype(str).unique().tolist()
        raise ValueError(f"Missing split assignments for patients: {missing_patients[:10]}")

    merged = anchors.merge(
        clin_small,
        left_on="prev_sample_id",
        right_on=SAMPLE_ID_COL,
        how="left",
        validate="many_to_one",
        suffixes=("", "_clin"),
    )
    merged = merged.merge(
        latent_small,
        left_on="prev_sample_id",
        right_on=SAMPLE_ID_COL,
        how="left",
        validate="many_to_one",
        suffixes=("", "_latent"),
    )
    merged = merged.drop(
        columns=[
            c
            for c in [
                SAMPLE_ID_COL,
                f"{SAMPLE_ID_COL}_latent",
                f"{ID_COL}_clin",
                f"{ID_COL}_latent",
            ]
            if c in merged.columns
        ]
    )
    merged = merged.rename(
        columns={
            "clin__time__days_since_eti": "time__days_since_eti_current",
            "clin__time__log1p_abs_days_since_eti": "time__log1p_abs_days_since_eti_current",
            "clin__time__is_pre_eti": "time__is_pre_eti_current",
            "clin__time__days_imputed_flag": "time__days_imputed_flag_current",
            "delta_days": "time__forecast_horizon_days",
        }
    )

    qc_rows: list[dict[str, object]] = [
        {"target": "__all__", "metric": "anchor_rows_total", "value": int(len(merged))},
        {"target": "__all__", "metric": "anchor_patients_total", "value": int(merged[ID_COL].nunique())},
        {"target": "__all__", "metric": "clinical_feature_columns", "value": int(len(CLINICAL_FEATURES))},
        {"target": "__all__", "metric": "latent_feature_columns", "value": int(len(LATENT_FEATURES))},
    ]

    targets_requested = [t for t in args.targets if t in set(targets_long["target"].astype(str))]
    if not targets_requested:
        raise ValueError("No requested targets found in timebased_targets_long.")

    produced: list[str] = []
    base_cols = [ROW_ID_COL, ID_COL, COHORT_COL, SPLIT_COL]
    if SAMPLE_TYPE_COL in merged.columns:
        base_cols.append(SAMPLE_TYPE_COL)

    feature_cols = [
        "Age",
        "Sex",
        "time__days_since_eti_current",
        "time__log1p_abs_days_since_eti_current",
        "time__is_pre_eti_current",
        "time__days_imputed_flag_current",
        "time__forecast_horizon_days",
        "y_prev",
        *LATENT_FEATURES,
    ]

    for target in targets_requested:
        target_small = targets_long.loc[targets_long["target"] == target, [ROW_ID_COL, "y_prev", "y_next", "has_y_prev"]].copy()
        out = merged.merge(target_small, on=ROW_ID_COL, how="inner", validate="one_to_one")
        out["y_prev"] = pd.to_numeric(out["y_prev"], errors="coerce")
        out["y"] = pd.to_numeric(out["y_next"], errors="coerce")

        rows_before = int(len(out))
        out = out.loc[out["has_y_prev"].fillna(False)].copy()
        rows_after_has_prev = int(len(out))
        out = out.loc[out["y"].notna()].copy()
        rows_after_y = int(len(out))

        keep_cols = [c for c in base_cols + feature_cols + ["y"] if c in out.columns]
        out = out[keep_cols].reset_index(drop=True)
        if out.empty:
            continue

        out_path = out_dir / f"train_time__{target}.parquet"
        out.to_parquet(out_path, index=False)
        produced.append(target)

        qc_rows.extend(
            [
                {"target": target, "metric": "rows_before_target_filters", "value": rows_before},
                {"target": target, "metric": "rows_after_has_y_prev", "value": rows_after_has_prev},
                {"target": target, "metric": "rows_final", "value": rows_after_y},
                {"target": target, "metric": "patients_final", "value": int(out[ID_COL].nunique())},
                {"target": target, "metric": "trainval_rows", "value": int((out[SPLIT_COL] == "trainval").sum())},
                {"target": target, "metric": "holdout_rows", "value": int((out[SPLIT_COL] == "holdout").sum())},
            ]
        )

    if not produced:
        raise ValueError("No Setup-D training tables were produced.")

    qc_path = out_dir / "setup_d_simplified_timebased_qc_report.csv"
    pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    print(f"[ok] wrote {qc_path}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
