"""
Build shared Setup-D transition-level training tables for TabPFN.

Inputs:
- data/processed/Setup-D/clinical_samplewise.parquet
- data/processed/Setup-D/clinical_l2c_light_samplewise.parquet
- data/processed/Setup-D/metagenome_common_clr_samplewise.parquet
- data/processed/Setup-D/metagenome_common_clr_l2c_light_samplewise.parquet
- data/processed/Setup-D/metagenome_rare_hurdle_samplewise.parquet
- data/processed/Setup-D/metagenome_rare_hurdle_l2c_light_samplewise.parquet
- data/processed/Setup-D/metagenome_genus_clr_samplewise.parquet
- data/processed/Setup-D/metagenome_genus_clr_l2c_light_samplewise.parquet
- data/processed/Setup-D/secretome_9marker_samplewise.parquet
- data/processed/Setup-D/secretome_9marker_l2c_light_samplewise.parquet
- optional: data/processed/Setup-C-time/timebased-linear/timebased_patient_split_map.csv

Outputs:
- data/processed/Setup-D/tabpfn-training/train_tabpfn__<TARGET>.parquet
- data/processed/Setup-D/tabpfn-training/tabpfn_training_qc_report.csv

Notes:
- One row corresponds to one patient transition from time t to time t+1.
- Features are taken from the previous/current sample only.
- Targets are the next-visit clinical outcomes.
- Current raw clinical outcome columns are excluded from X by construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
ROW_ID_COL = "row_id"
SPLIT_COL = "eval_split"
TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
TARGET_SET = set(TARGETS)
BASE_L2C_COLS = ["l2c__n_prior_visits", "l2c__delta_t_last", "l2c__days_since_first"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build shared Setup-D TabPFN transition training tables for both D1 and D2.")
    p.add_argument("--setup-d-dir", "--setup-e-dir", dest="setup_dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "Setup-D" / "tabpfn")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--support-mode",
        choices=["broad", "metagenome_required"],
        default="broad",
        help=(
            "broad keeps all clinical transitions and leaves omics optional. "
            "metagenome_required keeps only transitions whose anchor sample has metagenome support; "
            "secretome remains optional."
        ),
    )
    p.add_argument(
        "--split-map",
        type=Path,
        default=None,
    )
    p.add_argument("--targets", nargs="*", default=TARGETS)
    return p.parse_args()


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _check_unique(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing required key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        raise ValueError(f"{label} has {dup_n} duplicate rows by '{key}'")


def _read_parquet(path: Path, label: str) -> pd.DataFrame:
    _require_exists(path, label)
    return pd.read_parquet(path)


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    _require_exists(path, label)
    return pd.read_csv(path, na_values=["", " "])


def _cols_by_prefix(df: pd.DataFrame, prefixes: list[str]) -> list[str]:
    return [c for c in df.columns if any(c.startswith(prefix) for prefix in prefixes)]


def _rename_base_clinical(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Cohort": "cohort",
        "Site": "site",
        "Age": "Age",
        "Sex": "Sex",
        "Days_RelativeTo_ETI": "time__days_since_eti_current",
        "VisitNumber": "visit_number_current",
        "Visit": "visit_current",
        "Timepoint": "timepoint_current",
        "Sample_Type_model": "sample_type_mode",
    }
    keep_cols = [c for c in [SAMPLE_ID_COL, ID_COL, "Cohort", "Site", "Sample_Type_model", "VisitNumber", "Visit", "Timepoint", "Age", "Sex", "Days_RelativeTo_ETI"] if c in df.columns]
    out = df[keep_cols].drop_duplicates(subset=[SAMPLE_ID_COL]).copy()
    out = out.rename(columns=rename_map)
    return out


def _build_feature_frame(setup_e_dir: Path) -> pd.DataFrame:
    clinical = _read_parquet(setup_e_dir / "clinical_samplewise.parquet", "clinical_samplewise")
    clinical_l2c = _read_parquet(setup_e_dir / "clinical_l2c_light_samplewise.parquet", "clinical_l2c_light_samplewise")
    mg_common = _read_parquet(setup_e_dir / "metagenome_common_clr_samplewise.parquet", "metagenome_common_clr_samplewise")
    mg_common_l2c = _read_parquet(setup_e_dir / "metagenome_common_clr_l2c_light_samplewise.parquet", "metagenome_common_clr_l2c_light_samplewise")
    mg_rare = _read_parquet(setup_e_dir / "metagenome_rare_hurdle_samplewise.parquet", "metagenome_rare_hurdle_samplewise")
    mg_rare_l2c = _read_parquet(setup_e_dir / "metagenome_rare_hurdle_l2c_light_samplewise.parquet", "metagenome_rare_hurdle_l2c_light_samplewise")
    mg_genus = _read_parquet(setup_e_dir / "metagenome_genus_clr_samplewise.parquet", "metagenome_genus_clr_samplewise")
    mg_genus_l2c = _read_parquet(setup_e_dir / "metagenome_genus_clr_l2c_light_samplewise.parquet", "metagenome_genus_clr_l2c_light_samplewise")
    secr = _read_parquet(setup_e_dir / "secretome_9marker_samplewise.parquet", "secretome_9marker_samplewise")
    secr_l2c = _read_parquet(setup_e_dir / "secretome_9marker_l2c_light_samplewise.parquet", "secretome_9marker_l2c_light_samplewise")

    for df, label in [
        (clinical, "clinical_samplewise"),
        (clinical_l2c, "clinical_l2c_light_samplewise"),
        (mg_common, "metagenome_common_clr_samplewise"),
        (mg_common_l2c, "metagenome_common_clr_l2c_light_samplewise"),
        (mg_rare, "metagenome_rare_hurdle_samplewise"),
        (mg_rare_l2c, "metagenome_rare_hurdle_l2c_light_samplewise"),
        (mg_genus, "metagenome_genus_clr_samplewise"),
        (mg_genus_l2c, "metagenome_genus_clr_l2c_light_samplewise"),
        (secr, "secretome_9marker_samplewise"),
        (secr_l2c, "secretome_9marker_l2c_light_samplewise"),
    ]:
        _check_unique(df, SAMPLE_ID_COL, label)

    base = _rename_base_clinical(clinical)

    clinical_l2c_cols = [c for c in clinical_l2c.columns if c in BASE_L2C_COLS] + _cols_by_prefix(
        clinical_l2c,
        ["l2c__mr__", "l2c__time_since_mr__", "l2c__change__", "l2c__low__", "l2c__high__"],
    )
    clinical_l2c_small = clinical_l2c[[SAMPLE_ID_COL] + sorted(set(clinical_l2c_cols))].copy()

    mg_common_small = mg_common[[SAMPLE_ID_COL] + _cols_by_prefix(mg_common, ["meta__clr__"])].copy()
    mg_common_l2c_small = mg_common_l2c[[SAMPLE_ID_COL] + _cols_by_prefix(
        mg_common_l2c,
        ["l2c__mr__meta__clr__", "l2c__time_since_mr__meta__clr__", "l2c__change__meta__clr__"],
    )].copy()

    mg_rare_small = mg_rare[[SAMPLE_ID_COL] + _cols_by_prefix(mg_rare, ["meta__pa__", "meta__hurdle__"])].copy()
    mg_rare_l2c_small = mg_rare_l2c[[SAMPLE_ID_COL] + _cols_by_prefix(
        mg_rare_l2c,
        ["l2c__ever_seen__", "l2c__count_seen__", "l2c__time_since_last_seen__", "l2c__last_nonzero__"],
    )].copy()

    mg_genus_small = mg_genus[[SAMPLE_ID_COL] + _cols_by_prefix(mg_genus, ["meta__genus_clr__"])].copy()
    mg_genus_l2c_small = mg_genus_l2c[[SAMPLE_ID_COL] + _cols_by_prefix(
        mg_genus_l2c,
        ["l2c__mr__meta__genus_clr__", "l2c__time_since_mr__meta__genus_clr__", "l2c__change__meta__genus_clr__"],
    )].copy()

    secr_small = secr[[SAMPLE_ID_COL] + [c for c in ["panel_available", "secr__panel_available"] if c in secr.columns] + _cols_by_prefix(
        secr,
        ["secr__raw__", "secr__detected__", "secr__log2__"],
    )].copy()
    secr_small = secr_small.rename(columns={"panel_available": "secr__panel_available"})
    secr_l2c_small = secr_l2c[[SAMPLE_ID_COL] + _cols_by_prefix(
        secr_l2c,
        ["l2c__mr__secr__", "l2c__time_since_mr__secr__", "l2c__change__secr__", "l2c__low__secr__", "l2c__high__secr__"],
    )].copy()

    merged = base.merge(clinical_l2c_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_common_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_common_l2c_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_rare_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_rare_l2c_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_genus_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(mg_genus_l2c_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(secr_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    merged = merged.merge(secr_l2c_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")

    merged["meta__panel_available"] = merged[_cols_by_prefix(merged, ["meta__clr__", "meta__pa__", "meta__genus_clr__"])].notna().any(axis=1).astype(float)
    if "secr__panel_available" not in merged.columns:
        merged["secr__panel_available"] = 0.0

    return merged


def _build_transition_anchors(clinical: pd.DataFrame, split_map: pd.DataFrame | None) -> pd.DataFrame:
    required_cols = [SAMPLE_ID_COL, ID_COL, "Cohort", "VisitNumber", "Visit", "Timepoint", "Days_RelativeTo_ETI"] + TARGETS
    missing = [c for c in required_cols if c not in clinical.columns]
    if missing:
        raise ValueError(f"clinical_samplewise missing required columns: {missing}")

    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in clinical.columns]
    anchors = clinical[required_cols].drop_duplicates(subset=[SAMPLE_ID_COL]).sort_values(sort_cols, na_position="last").reset_index(drop=True)
    grp = anchors.groupby(ID_COL, dropna=False)

    anchors["prev_sample_id"] = anchors[SAMPLE_ID_COL]
    anchors["next_sample_id"] = grp[SAMPLE_ID_COL].shift(-1)
    anchors["visit_number_next"] = grp["VisitNumber"].shift(-1)
    anchors["visit_next"] = grp["Visit"].shift(-1)
    anchors["timepoint_next"] = grp["Timepoint"].shift(-1)
    anchors["time__days_since_eti_next"] = grp["Days_RelativeTo_ETI"].shift(-1)
    anchors["time__forecast_horizon_days"] = anchors["time__days_since_eti_next"] - anchors["Days_RelativeTo_ETI"]
    for target in TARGETS:
        anchors[f"y_next__{target}"] = grp[target].shift(-1)

    anchors = anchors.loc[anchors["next_sample_id"].notna()].copy()
    anchors = anchors.drop(columns=[c for c in TARGETS if c in anchors.columns])
    anchors = anchors.rename(
        columns={
            "Cohort": "cohort",
            "VisitNumber": "visit_number_current",
            "Visit": "visit_current",
            "Timepoint": "timepoint_current",
            "Days_RelativeTo_ETI": "time__days_since_eti_current",
        }
    )
    anchors[ROW_ID_COL] = range(1, len(anchors) + 1)

    if split_map is not None:
        if ID_COL not in split_map.columns or SPLIT_COL not in split_map.columns:
            raise ValueError(f"split map must contain '{ID_COL}' and '{SPLIT_COL}'")

        split_keep = [c for c in [ID_COL, SPLIT_COL, "sample_type_mode"] if c in split_map.columns]
        anchors = anchors.merge(split_map[split_keep], on=ID_COL, how="left", validate="many_to_one")
        if anchors[SPLIT_COL].isna().any():
            missing_patients = anchors.loc[anchors[SPLIT_COL].isna(), ID_COL].dropna().astype(str).unique().tolist()
            raise ValueError(f"Missing split assignments for patients: {missing_patients[:10]}")

    return anchors


def _ordered_feature_columns(df: pd.DataFrame) -> list[str]:
    meta_cols = {
        ROW_ID_COL,
        SAMPLE_ID_COL,
        f"{SAMPLE_ID_COL}__feat",
        ID_COL,
        f"{ID_COL}__feat",
        "cohort",
        "cohort__feat",
        "site",
        "sample_type_mode",
        "sample_type_mode__feat",
        "prev_sample_id",
        "next_sample_id",
        "visit_number_current",
        "visit_number_current__feat",
        "visit_current",
        "visit_current__feat",
        "timepoint_current",
        "timepoint_current__feat",
        "time__days_since_eti_current",
        "time__days_since_eti_current__feat",
        "visit_number_next",
        "visit_next",
        "timepoint_next",
        "time__days_since_eti_next",
        "time__forecast_horizon_days",
        "y",
        "target",
        *TARGETS,
        *[f"y_next__{target}" for target in TARGETS],
    }
    if SPLIT_COL in df.columns:
        meta_cols.add(SPLIT_COL)
    preferred = [
        "Age",
        "Sex",
        "time__days_since_eti_current",
        "time__forecast_horizon_days",
        *BASE_L2C_COLS,
        "meta__panel_available",
        "secr__panel_available",
    ]
    present_preferred = [c for c in preferred if c in df.columns and c not in meta_cols]
    remaining = [c for c in df.columns if c not in meta_cols and c not in present_preferred]
    return present_preferred + remaining


def _apply_support_mode(df: pd.DataFrame, support_mode: str) -> pd.DataFrame:
    mode = str(support_mode)
    if mode == "broad":
        return df.copy()
    if mode == "metagenome_required":
        if "meta__panel_available" not in df.columns:
            raise ValueError("support-mode=metagenome_required requires column 'meta__panel_available'.")
        meta_available = pd.to_numeric(df["meta__panel_available"], errors="coerce").fillna(0.0) > 0.0
        return df.loc[meta_available].copy()
    raise ValueError(f"Unknown support mode: {support_mode}")


def _numeric_col_or_zero(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)


def main() -> None:
    args = _parse_args()
    setup_dir = args.setup_dir
    default_out_name = "tabpfn-training" if args.support_mode == "broad" else f"tabpfn-training-{args.support_mode.replace('_', '-')}"
    out_dir = args.out_dir or (setup_dir / default_out_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_split_map = setup_dir / "setup_d_patient_split_map.csv"
    split_map_path = args.split_map or (default_split_map if default_split_map.exists() else None)
    split_map = _read_csv(split_map_path, "setup_d_patient_split_map") if split_map_path else None
    clinical = _read_parquet(setup_dir / "clinical_samplewise.parquet", "clinical_samplewise")
    _check_unique(clinical, SAMPLE_ID_COL, "clinical_samplewise")
    if split_map is not None:
        _check_unique(split_map, ID_COL, "setup_d_patient_split_map")

    feature_frame = _build_feature_frame(setup_dir)
    anchors = _build_transition_anchors(clinical, split_map)

    merged = anchors.merge(
        feature_frame,
        left_on="prev_sample_id",
        right_on=SAMPLE_ID_COL,
        how="left",
        validate="many_to_one",
        suffixes=("", "__feat"),
    )

    # Keep anchor-side metadata as source of truth.
    drop_cols = [
        SAMPLE_ID_COL,
        f"{SAMPLE_ID_COL}__feat",
        f"{ID_COL}__feat",
        "cohort__feat",
        "sample_type_mode__feat",
        "visit_number_current__feat",
        "visit_current__feat",
        "timepoint_current__feat",
        "time__days_since_eti_current__feat",
    ]
    merged = merged.drop(columns=[c for c in drop_cols if c in merged.columns])
    if "sample_type_mode" not in merged.columns and "sample_type_mode__feat" in merged.columns:
        merged = merged.rename(columns={"sample_type_mode__feat": "sample_type_mode"})

    rows_before_support = int(len(merged))
    patients_before_support = int(merged[ID_COL].nunique())
    merged = _apply_support_mode(merged, str(args.support_mode))
    rows_after_support = int(len(merged))
    patients_after_support = int(merged[ID_COL].nunique())

    qc_rows: list[dict[str, object]] = [
        {"target": "__all__", "metric": "support_mode", "value": str(args.support_mode)},
        {"target": "__all__", "metric": "transition_rows_total", "value": int(len(anchors))},
        {"target": "__all__", "metric": "patients_total", "value": int(anchors[ID_COL].nunique())},
        {"target": "__all__", "metric": "rows_before_support_filter", "value": rows_before_support},
        {"target": "__all__", "metric": "patients_before_support_filter", "value": patients_before_support},
        {"target": "__all__", "metric": "rows_after_support_filter", "value": rows_after_support},
        {"target": "__all__", "metric": "patients_after_support_filter", "value": patients_after_support},
        {"target": "__all__", "metric": "feature_columns_total", "value": int(len(_ordered_feature_columns(merged)))},
    ]

    requested_targets = [t for t in args.targets if t in TARGET_SET]
    if not requested_targets:
        raise ValueError("No valid requested targets.")

    produced: list[str] = []
    for target in requested_targets:
        y_col = f"y_next__{target}"
        if y_col not in merged.columns:
            continue

        out = merged.copy()
        out["target"] = target
        out["y"] = pd.to_numeric(out[y_col], errors="coerce")
        rows_before = int(len(out))
        out = out.loc[out["y"].notna()].copy()
        rows_after_y = int(len(out))

        meta_cols = [
            ROW_ID_COL,
            ID_COL,
            "cohort",
            "site",
            "sample_type_mode",
            "prev_sample_id",
            "next_sample_id",
            "visit_number_current",
            "visit_current",
            "timepoint_current",
            "visit_number_next",
            "visit_next",
            "timepoint_next",
            "time__days_since_eti_current",
            "time__days_since_eti_next",
            "time__forecast_horizon_days",
            "target",
        ]
        meta_cols = [c for c in meta_cols if c in out.columns]
        if SPLIT_COL in out.columns:
            meta_cols.append(SPLIT_COL)
        feature_cols = _ordered_feature_columns(out)
        keep_cols = meta_cols + feature_cols + ["y"]
        out = out[keep_cols].reset_index(drop=True)

        if out.empty:
            continue

        out_path = out_dir / f"train_tabpfn__{target}.parquet"
        out.to_parquet(out_path, index=False)
        produced.append(target)

        meta_available_final = _numeric_col_or_zero(out, "meta__panel_available") > 0.0
        secr_available_final = _numeric_col_or_zero(out, "secr__panel_available") > 0.0
        qc_rows.extend(
            [
                {"target": target, "metric": "rows_before_y_filter", "value": rows_before},
                {"target": target, "metric": "rows_final", "value": rows_after_y},
                {"target": target, "metric": "patients_final", "value": int(out[ID_COL].nunique())},
                {"target": target, "metric": "rows_with_metagenome", "value": int(meta_available_final.sum())},
                {"target": target, "metric": "patients_with_metagenome", "value": int(out.loc[meta_available_final, ID_COL].nunique())},
                {"target": target, "metric": "rows_with_secretome", "value": int(secr_available_final.sum())},
                {"target": target, "metric": "patients_with_secretome", "value": int(out.loc[secr_available_final, ID_COL].nunique())},
                {"target": target, "metric": "feature_columns", "value": int(len(feature_cols))},
            ]
        )
        if SPLIT_COL in out.columns:
            qc_rows.extend(
                [
                    {"target": target, "metric": "trainval_rows", "value": int((out[SPLIT_COL] == "trainval").sum())},
                    {"target": target, "metric": "holdout_rows", "value": int((out[SPLIT_COL] == "holdout").sum())},
                ]
            )

    if not produced:
        raise ValueError("No TabPFN training tables were produced.")

    pd.DataFrame(qc_rows).to_csv(out_dir / "tabpfn_training_qc_report.csv", index=False)
    print(f"[ok] wrote {out_dir}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
