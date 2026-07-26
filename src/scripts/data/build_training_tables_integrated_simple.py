"""
Build simple flat training tables from the integrated Setup-C spine.

This is an exploratory shortcut for fast modelling runs:
- one row per integrated sample
- current clinical target as y
- predictors = clinical features + selected latent factors

It is intentionally separate from the main time-based Setup-C pipeline. Unlike
the full time-based workflow, this shortcut does not build within-patient
history blocks or predict future outcomes
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "integrated-simple-latent")

TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
ROW_ID_COL = "row_id"
SPLIT_COL = "eval_split"
COHORT_COL = "cohort"
SAMPLE_TYPE_COL = "sample_type_mode"

CLINICAL_BASE_FEATURES = ["Age", "Sex"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build simple integrated training tables with clinical + latent features.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--integrated-spine", type=Path, default=None)
    p.add_argument("--x-clinical", type=Path, default=None)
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


def _assert_integrated_feature_contract(feature_cols: list[str]) -> None:
    leaked = [c for c in feature_cols if c.startswith(("meta__", "secr__", "xprev__", "xhist__"))]
    if leaked:
        raise ValueError(
            "Integrated simple latent setup must only use current clinical + latent features. "
            f"Unexpected columns in feature set: {leaked[:10]}"
        )


def _normalize_latent_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    latent_cols = [c for c in df.columns if c.startswith("latent__")]
    if not latent_cols:
        raise ValueError("Integrated spine does not contain any latent__ columns.")

    rename_map: dict[str, str] = {}
    normalized: list[str] = []
    seen: set[str] = set()
    for col in latent_cols:
        m = re.search(r"(Factor_\d+)$", col)
        if not m:
            continue
        new_col = f"latent__{m.group(1)}"
        if new_col in seen:
            raise ValueError(f"Multiple latent columns resolved to the same name '{new_col}'")
        rename_map[col] = new_col
        normalized.append(new_col)
        seen.add(new_col)

    if not normalized:
        raise ValueError("Unable to normalize latent columns from integrated spine.")

    out = df.rename(columns=rename_map).copy()
    return out, normalized


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    integrated_path = args.integrated_spine or (
        PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "integrated" / "tables" / "integrated_spine_samplewise.parquet"
    )
    x_clin_path = args.x_clinical or (PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "X_clinical_timebased.parquet")
    split_map_path = args.split_map or (
        PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased-linear" / "timebased_patient_split_map.csv"
    )

    for pth, label in [
        (integrated_path, "integrated_spine_samplewise"),
        (x_clin_path, "X_clinical_timebased"),
        (split_map_path, "timebased_patient_split_map"),
    ]:
        _require_exists(pth, label)

    spine = pd.read_parquet(integrated_path)
    x_clin = pd.read_parquet(x_clin_path)
    split_map = pd.read_csv(split_map_path, na_values=["", " "])

    if "spine_row_id" not in spine.columns:
        raise ValueError("Integrated spine missing 'spine_row_id'")
    if "CanonicalPatient" not in spine.columns:
        raise ValueError("Integrated spine missing 'CanonicalPatient'")
    if "CanonicalCohort" not in spine.columns:
        raise ValueError("Integrated spine missing 'CanonicalCohort'")
    _unique_key_check(spine, SAMPLE_ID_COL, "integrated_spine_samplewise")
    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(split_map, ID_COL, "timebased_patient_split_map")
    if SPLIT_COL not in split_map.columns:
        raise ValueError(f"timebased_patient_split_map missing required column '{SPLIT_COL}'")

    spine, latent_cols = _normalize_latent_columns(spine)

    clin_feature_cols = [c for c in x_clin.columns if c in CLINICAL_BASE_FEATURES or c.startswith("clin__")]
    if not clin_feature_cols:
        raise ValueError("No clinical feature columns detected in X_clinical_timebased")

    clin_keep = [c for c in [SAMPLE_ID_COL] + clin_feature_cols if c in x_clin.columns]
    clin_small = x_clin[clin_keep].copy()

    split_keep = [c for c in [ID_COL, SPLIT_COL, SAMPLE_TYPE_COL] if c in split_map.columns]
    split_small = split_map[split_keep].copy().rename(columns={ID_COL: "_split_pid"})

    merged = spine.merge(clin_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(
        split_small,
        left_on="CanonicalPatient",
        right_on="_split_pid",
        how="left",
        validate="many_to_one",
    )

    missing_split = merged[SPLIT_COL].isna()
    dropped_missing_split_rows = int(missing_split.sum())
    dropped_missing_split_patients = int(merged.loc[missing_split, "CanonicalPatient"].nunique()) if missing_split.any() else 0
    if missing_split.any():
        merged = merged.loc[~missing_split].copy()

    merged = merged.rename(
        columns={
            "spine_row_id": ROW_ID_COL,
            "CanonicalPatient": ID_COL,
            "CanonicalCohort": COHORT_COL,
        }
    )
    merged = merged.drop(columns=[c for c in ["_split_pid"] if c in merged.columns])

    qc_rows: list[dict] = [
        {"target": "__all__", "metric": "rows_total", "value": int(len(merged))},
        {"target": "__all__", "metric": "patients_total", "value": int(merged[ID_COL].nunique())},
        {"target": "__all__", "metric": "rows_dropped_missing_split", "value": dropped_missing_split_rows},
        {"target": "__all__", "metric": "patients_dropped_missing_split", "value": dropped_missing_split_patients},
        {"target": "__all__", "metric": "clinical_feature_columns", "value": int(len(clin_feature_cols))},
        {"target": "__all__", "metric": "latent_feature_columns", "value": int(len(latent_cols))},
    ]

    targets = [t for t in args.targets if t in set(merged.columns)]
    if not targets:
        raise ValueError("No requested targets found in integrated spine.")

    base_cols = [ROW_ID_COL, ID_COL, COHORT_COL, SPLIT_COL]
    if SAMPLE_TYPE_COL in merged.columns:
        base_cols.append(SAMPLE_TYPE_COL)
    feature_cols = clin_feature_cols + latent_cols
    _assert_integrated_feature_contract(feature_cols)

    produced: list[str] = []
    for target in targets:
        keep_cols = [c for c in base_cols + feature_cols + [target] if c in merged.columns]
        out = merged[keep_cols].copy()
        out = out.rename(columns={target: "y"})
        out["y"] = pd.to_numeric(out["y"], errors="coerce")
        out = out.loc[out["y"].notna()].reset_index(drop=True)
        if out.empty:
            continue

        out_path = out_dir / f"train_time__{target}.parquet"
        out.to_parquet(out_path, index=False)
        produced.append(target)

        qc_rows.extend(
            [
                {"target": target, "metric": "rows_final", "value": int(len(out))},
                {"target": target, "metric": "patients_final", "value": int(out[ID_COL].nunique())},
                {"target": target, "metric": "trainval_rows", "value": int((out[SPLIT_COL] == "trainval").sum())},
                {"target": target, "metric": "holdout_rows", "value": int((out[SPLIT_COL] == "holdout").sum())},
            ]
        )

    if not produced:
        raise ValueError("No training tables were produced. Check target availability.")

    qc_path = out_dir / "integrated_simple_training_qc_report.csv"
    pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    print(f"[ok] wrote {qc_path}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
