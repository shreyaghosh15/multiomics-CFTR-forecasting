"""
Build time-based clinical feature and outcome tables (per sample) for downstream modelling.

Outputs (under data/processed/<version>/):
- X_clinical_timebased.parquet        (features + identifiers/meta; targets excluded)
- clinical_targets_timebased.parquet  (target biomarkers + identifiers/meta)
- clinical_timebased_qc_report.csv    (join/count/mismatch summary)
- clinical_timebased_duplicate_patient_visits.csv (if any duplicates exist)

Design notes:
- Anchors on master_index Sample_ID and preserves one row per Sample_ID (no visit collapsing).
- Keeps explicit covariates and timing variables for later row-building.
- Filters to ETI cohorts (CF_12plus / CF_6to11 / CF_2to5) by default.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-B") / "descriptor-features")

MASTER_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "master_index.parquet"
CLIN_PATH = PROJECT_ROOT / "data" / "interim" / "clinical" / "cf_clinical_commoncols.csv"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"

TARGET_COLS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
ETI_COHORTS = {"CF_12plus", "CF_6to11", "CF_2to5"}
VALID_VISIT_RE = r"^V\d+$"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build time-based clinical X and target tables per sample.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Output version subfolder under data/processed.")
    p.add_argument("--master-index", type=Path, default=MASTER_INDEX_PATH)
    p.add_argument("--clinical", type=Path, default=CLIN_PATH)
    p.add_argument("--no-eti-filter", action="store_true", help="Disable default ETI cohort filter (CF_12plus/CF_6to11/CF_2to5).")
    p.add_argument(
        "--allow-missing-days-relative-to-eti",
        action="store_true",
        help="Allow rows with missing Days_RelativeTo_ETI (default is to fail).",
    )
    p.add_argument(
        "--cohort-include-regex",
        default=None,
        help="Optional regex to apply to clinical Cohort after ETI filter stage (or alone if --no-eti-filter).",
    )
    p.add_argument(
        "--impute-missing-days-cohort-visit-median",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Impute missing Days_RelativeTo_ETI using median within (Cohort, Visit), with audit flags.",
    )
    return p.parse_args()


def _processed_root(version: str) -> Path:
    version_norm = version.strip().upper()
    if version_norm in {"V0", "LEGACY"}:
        return PROJECT_ROOT / "data" / "processed"
    return PROJECT_ROOT / "data" / "processed" / version


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        dup_ids = df.loc[df.duplicated(subset=[key], keep=False), key].astype(str).unique()[:10]
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}; example IDs: {list(dup_ids)}")


def _normalize_pseudonym(value: object) -> str:
    s = str(value).strip().upper()
    return re.sub(r"^([A-Z]+)0+([1-9][0-9]*)$", r"\1\2", s)


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    _require_exists(args.master_index, "master_index")
    _require_exists(args.clinical, "clinical table")

    master = pd.read_parquet(args.master_index)
    clin = pd.read_csv(args.clinical, na_values=["", " "])

    _unique_key_check(master, SAMPLE_ID_COL, "master_index")
    _unique_key_check(clin, SAMPLE_ID_COL, "clinical table")

    need_master = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "has_clin"}
    miss_master = need_master - set(master.columns)
    if miss_master:
        raise ValueError(f"master_index missing required columns: {sorted(miss_master)}")

    need_clin = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "Cohort", "Days_RelativeTo_ETI"}
    miss_clin = need_clin - set(clin.columns)
    if miss_clin:
        raise ValueError(f"clinical table missing required columns: {sorted(miss_clin)}")

    if "Sample_Type" in clin.columns and "SampleType" not in clin.columns:
        clin = clin.rename(columns={"Sample_Type": "SampleType"})

    qc_rows: list[dict] = []
    qc_rows.append({"metric": "master_rows_total", "value": int(len(master))})
    qc_rows.append({"metric": "master_has_clin_rows", "value": int(master["has_clin"].astype(bool).sum())})
    qc_rows.append({"metric": "clinical_rows_total", "value": int(len(clin))})
    qc_rows.append({"metric": "clinical_unique_sample_ids", "value": int(clin[SAMPLE_ID_COL].nunique())})

    master = master[master["has_clin"].astype(bool)].copy()

    mset = set(master[SAMPLE_ID_COL].astype(str))
    cset = set(clin[SAMPLE_ID_COL].astype(str))
    qc_rows.append({"metric": "overlap_master_clin_sample_ids", "value": int(len(mset & cset))})
    qc_rows.append({"metric": "master_only_sample_ids", "value": int(len(mset - cset))})
    qc_rows.append({"metric": "clinical_only_sample_ids", "value": int(len(cset - mset))})

    overlap_ids = sorted(mset & cset)
    if not overlap_ids:
        raise ValueError("No overlap between master_index has_clin rows and clinical table by Sample_ID.")

    master = master[master[SAMPLE_ID_COL].astype(str).isin(overlap_ids)].copy()
    clin = clin[clin[SAMPLE_ID_COL].astype(str).isin(overlap_ids)].copy()

    # Validate Sample_ID-consistent Pseudonym/Visit between master and clinical.
    check = master[[SAMPLE_ID_COL, ID_COL, VISIT_COL]].merge(
        clin[[SAMPLE_ID_COL, ID_COL, VISIT_COL]], on=SAMPLE_ID_COL, how="inner", suffixes=("_master", "_clin")
    )
    pid_mismatch = int(
        (
            check[f"{ID_COL}_master"].notna()
            & check[f"{ID_COL}_clin"].notna()
            & (
                check[f"{ID_COL}_master"].map(_normalize_pseudonym)
                != check[f"{ID_COL}_clin"].map(_normalize_pseudonym)
            )
        ).sum()
    )
    visit_mismatch = int(
        (
            check[f"{VISIT_COL}_master"].notna()
            & check[f"{VISIT_COL}_clin"].notna()
            & (check[f"{VISIT_COL}_master"].astype(str) != check[f"{VISIT_COL}_clin"].astype(str))
        ).sum()
    )
    qc_rows.append({"metric": "pseudonym_mismatch_master_vs_clin_on_overlap", "value": pid_mismatch})
    qc_rows.append({"metric": "visit_mismatch_master_vs_clin_on_overlap", "value": visit_mismatch})
    if pid_mismatch or visit_mismatch:
        raise ValueError(
            f"Found master/clinical mismatches on overlap Sample_IDs: Pseudonym mismatches={pid_mismatch}, Visit mismatches={visit_mismatch}"
        )

    # Join on Sample_ID only; master_index remains the canonical source for ID/Visit formatting.
    merged = master[[SAMPLE_ID_COL, ID_COL, VISIT_COL, "SampleType"]].merge(
        clin, on=[SAMPLE_ID_COL], how="inner", suffixes=("", "_clin")
    )
    if len(merged) != len(master):
        raise RuntimeError(
            f"Row loss after exact master-clinical join: master has {len(master)} rows, merged has {len(merged)} rows."
        )

    if f"{ID_COL}_clin" in merged.columns:
        merged[ID_COL] = merged[ID_COL].fillna(merged[f"{ID_COL}_clin"])
    if f"{VISIT_COL}_clin" in merged.columns:
        merged[VISIT_COL] = merged[VISIT_COL].fillna(merged[f"{VISIT_COL}_clin"])

    if "SampleType" not in merged.columns and "SampleType_clin" in merged.columns:
        merged["SampleType"] = merged["SampleType_clin"]
    elif "SampleType_clin" in merged.columns:
        merged["SampleType"] = merged["SampleType"].fillna(merged["SampleType_clin"])

    # Cohort filter (default: ETI cohorts only).
    before_filter = len(merged)
    if not args.no_eti_filter:
        merged = merged[merged["Cohort"].astype(str).isin(ETI_COHORTS)].copy()
    if args.cohort_include_regex:
        merged = merged[merged["Cohort"].astype(str).str.contains(args.cohort_include_regex, na=False, regex=True)].copy()
    qc_rows.append({"metric": "rows_before_cohort_filter", "value": int(before_filter)})
    qc_rows.append({"metric": "rows_after_cohort_filter", "value": int(len(merged))})
    if merged.empty:
        raise ValueError("No rows remain after cohort filtering.")

    # Validate visits and timing column.
    visit_series = merged[VISIT_COL].astype(str).str.strip().str.upper()
    valid_visit_mask = merged[VISIT_COL].isna() | visit_series.str.fullmatch(VALID_VISIT_RE)
    invalid_visits = int((~valid_visit_mask).sum())
    qc_rows.append({"metric": "invalid_visit_labels", "value": invalid_visits})
    if invalid_visits:
        raise ValueError(
            f"Invalid Visit labels present after filtering (expected pattern {VALID_VISIT_RE})."
        )
    # Preserve raw time and optionally impute missing values using cohort x visit medians.
    days_raw = pd.to_numeric(merged["Days_RelativeTo_ETI"], errors="coerce")
    merged["days_relative_to_eti_raw"] = days_raw

    missing_days_before = int(days_raw.isna().sum())
    qc_rows.append({"metric": "missing_days_relative_to_eti_before_impute", "value": missing_days_before})

    days_used = days_raw.copy()
    days_source = pd.Series(np.where(days_raw.notna(), "exact", "missing"), index=merged.index, dtype="object")
    days_imputed_flag = pd.Series(0, index=merged.index, dtype="Int64")

    if missing_days_before and args.impute_missing_days_cohort_visit_median:
        medians = (
            merged.loc[days_raw.notna(), ["Cohort", VISIT_COL]]
            .assign(_days=days_raw.loc[days_raw.notna()].to_numpy())
            .groupby(["Cohort", VISIT_COL], dropna=False)["_days"]
            .median()
        )
        key_tuples = list(zip(merged["Cohort"].astype(str), merged[VISIT_COL].astype(str)))
        fallback = pd.Series([medians.get(k, np.nan) for k in key_tuples], index=merged.index, dtype="float64")
        fill_mask = days_used.isna() & fallback.notna()
        days_used.loc[fill_mask] = fallback.loc[fill_mask]
        days_source.loc[fill_mask] = "cohort_visit_median"
        days_imputed_flag.loc[fill_mask] = 1
        qc_rows.append({"metric": "days_relative_to_eti_imputed_cohort_visit_median", "value": int(fill_mask.sum())})
        unresolved_mask = days_raw.isna() & days_used.isna()
        qc_rows.append({"metric": "days_relative_to_eti_not_imputable_by_cohort_visit_median", "value": int(unresolved_mask.sum())})
        if unresolved_mask.any():
            unresolved_groups = (
                merged.loc[unresolved_mask, ["Cohort", VISIT_COL]]
                .astype(str)
                .drop_duplicates()
                .sort_values(["Cohort", VISIT_COL])
            )
            print(
                "[warn] Missing Days_RelativeTo_ETI remained after cohort-visit median fallback for groups: "
                + ", ".join(f"{r.Cohort}:{getattr(r, VISIT_COL)}" for r in unresolved_groups.itertuples(index=False))
            )

    merged["days_relative_to_eti_used"] = pd.to_numeric(days_used, errors="coerce")
    merged["days_time_imputed_flag"] = days_imputed_flag.astype("Int64")
    merged["days_time_source"] = days_source.astype(str)
    # Keep backward compatibility for downstream scripts that currently expect this column.
    merged["Days_RelativeTo_ETI"] = merged["days_relative_to_eti_used"]

    missing_days_after = int(merged["Days_RelativeTo_ETI"].isna().sum())
    qc_rows.append({"metric": "missing_days_relative_to_eti_after_impute", "value": missing_days_after})
    if missing_days_after and not args.allow_missing_days_relative_to_eti:
        raise ValueError(
            f"Found {missing_days_after} rows with missing Days_RelativeTo_ETI after filtering"
            f"{' and cohort-visit median fallback' if args.impute_missing_days_cohort_visit_median else ''}. "
            "Use --allow-missing-days-relative-to-eti only if downstream code handles missing time explicitly."
        )

    # Patient-visit duplicates are important to inspect (e.g., SP/RA on same visit).
    dup_pv_mask = merged.duplicated(subset=[ID_COL, VISIT_COL], keep=False)
    dup_cols = [
        SAMPLE_ID_COL,
        ID_COL,
        VISIT_COL,
        "Cohort",
        "SampleType",
        "Days_RelativeTo_ETI",
        "days_relative_to_eti_raw",
        "days_relative_to_eti_used",
        "days_time_imputed_flag",
        "days_time_source",
    ]
    dup_pv = merged.loc[dup_pv_mask, [c for c in dup_cols if c in merged.columns]].copy()
    qc_rows.append({"metric": "duplicate_patient_visit_rows", "value": int(len(dup_pv))})
    qc_rows.append({"metric": "duplicate_patient_visit_groups", "value": int(dup_pv[[ID_COL, VISIT_COL]].drop_duplicates().shape[0]) if not dup_pv.empty else 0})

    # Build X (features only; targets excluded) and Y (targets only) tables.
    feature_cols_order = [
        SAMPLE_ID_COL,
        "ParticipantID",
        ID_COL,
        VISIT_COL,
        "VisitNumber",
        "Timepoint",
        "Cohort",
        "Site",
        "Sex",
        "Age",
        "SampleType",
        "Days_RelativeTo_ETI",
        "days_relative_to_eti_raw",
        "days_relative_to_eti_used",
        "days_time_imputed_flag",
        "days_time_source",
    ]
    x_cols = [c for c in feature_cols_order if c in merged.columns]
    X = merged[x_cols].copy()
    # Explicit time features for downstream modeling (continuous-time).
    if "Days_RelativeTo_ETI" in X.columns:
        dcol = "days_relative_to_eti_used" if "days_relative_to_eti_used" in X.columns else "Days_RelativeTo_ETI"
        d = pd.to_numeric(X[dcol], errors="coerce")
        X["clin__time__days_since_eti"] = d
        X["clin__time__log1p_abs_days_since_eti"] = np.log1p(d.abs())
        X["clin__time__is_pre_eti"] = (d < 0).astype("Int64")
        if "days_time_imputed_flag" in X.columns:
            X["clin__time__days_imputed_flag"] = pd.to_numeric(X["days_time_imputed_flag"], errors="coerce").fillna(0).astype("Int64")

    y_base_cols = [c for c in [SAMPLE_ID_COL, "ParticipantID", ID_COL, VISIT_COL, "VisitNumber", "Timepoint", "Cohort", "Days_RelativeTo_ETI", "days_relative_to_eti_raw", "days_relative_to_eti_used", "days_time_imputed_flag", "days_time_source"] if c in merged.columns]
    y_cols = [c for c in TARGET_COLS if c in merged.columns]
    Y = merged[y_base_cols + y_cols].copy()

    # Deterministic time-first ordering for downstream row-building.
    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", SAMPLE_ID_COL] if c in X.columns]
    if sort_cols:
        X = X.sort_values(sort_cols).reset_index(drop=True)
    sort_cols_y = [c for c in [ID_COL, "Days_RelativeTo_ETI", SAMPLE_ID_COL] if c in Y.columns]
    if sort_cols_y:
        Y = Y.sort_values(sort_cols_y).reset_index(drop=True)

    # Final row-level checks.
    if X[SAMPLE_ID_COL].duplicated().any() or Y[SAMPLE_ID_COL].duplicated().any():
        raise RuntimeError("Duplicate Sample_ID rows in final clinical timebased outputs.")
    if len(X) != len(Y):
        raise RuntimeError(f"X/Y row count mismatch: X={len(X)}, Y={len(Y)}")

    qc_rows.extend(
        [
            {"metric": "n_output_rows", "value": int(len(X))},
            {"metric": "n_output_unique_samples", "value": int(X[SAMPLE_ID_COL].nunique())},
            {"metric": "n_output_unique_patients", "value": int(X[ID_COL].nunique()) if ID_COL in X.columns else 0},
            {"metric": "n_x_feature_columns_excl_ids", "value": int(len([c for c in X.columns if c not in {SAMPLE_ID_COL, 'ParticipantID', ID_COL, VISIT_COL, 'VisitNumber', 'Timepoint', 'Cohort'}]))},
            {"metric": "n_target_columns", "value": int(len(y_cols))},
        ]
    )

    out_x = out_dir / "X_clinical_timebased.parquet"
    out_y = out_dir / "clinical_targets_timebased.parquet"
    out_qc = out_dir / "clinical_timebased_qc_report.csv"
    out_dups = out_dir / "clinical_timebased_duplicate_patient_visits.csv"

    X.to_parquet(out_x, index=False)
    Y.to_parquet(out_y, index=False)
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)
    dup_pv.sort_values([ID_COL, VISIT_COL, SAMPLE_ID_COL]).to_csv(out_dups, index=False)

    print(f"[ok] wrote {out_x}")
    print(f"[ok] wrote {out_y}")
    print(f"[ok] wrote {out_qc}")
    print(f"[ok] wrote {out_dups}")
    print(f"Rows: {len(X)} | Unique Sample_ID: {X[SAMPLE_ID_COL].nunique()} | Unique Pseudonym: {X[ID_COL].nunique() if ID_COL in X.columns else 'NA'}")


if __name__ == "__main__":
    main()
