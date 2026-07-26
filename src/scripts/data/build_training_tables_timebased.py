"""
Build single time-based training tables per target for the timebased-linear workflow.

Inputs:
- data/processed/Setup-C-time/X_clinical_timebased.parquet
- data/processed/Setup-C-time/timebased_pairs_index.parquet
- data/processed/Setup-C-time/timebased_targets_long.parquet
- data/processed/Setup-C-time/timebased-linear/mg_descriptors_per_sample.parquet
- data/processed/Setup-C-time/timebased-linear/secr_descriptors_per_sample__obs.parquet
- optional: data/processed/Setup-C-time/timebased-linear/timebased_patient_split_map.csv

Outputs:
- train_time__<TARGET>.parquet
- timebased_training_tables_qc_report.csv

Notes:
- Each row predicts y_next from data available at or before t.
- Feature histories are built within-patient only.
- No combined/combined_adjusted split is produced.
- Sample type / cohort stay as metadata only and are not added as predictors here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "timebased-linear")
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TIME_COL = "Days_RelativeTo_ETI"
SPLIT_COL = "eval_split"

CLINICAL_BASE_FEATURES = ["Age", "Sex"]
DROP_MG_FEATURES = {"meta__qc__LibrarySize", "meta__qc__log10_LibrarySize"}
META_ONLY_CLIN_COLS = {
    SAMPLE_ID_COL,
    "ParticipantID",
    ID_COL,
    VISIT_COL,
    "VisitNumber",
    "Timepoint",
    "Cohort",
    "Site",
    "SampleType",
    TIME_COL,
    "days_relative_to_eti_raw",
    "days_relative_to_eti_used",
    "days_time_imputed_flag",
    "days_time_source",
}
META_ONLY_MG_COLS = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "Cohort", "Cohort_mg", "DiseaseGroup", "SampleType"}
META_ONLY_SECR_COLS = {
    SAMPLE_ID_COL,
    ID_COL,
    VISIT_COL,
    "AgeGroup",
    "SampleType",
    "LabID",
    "PathogenStatus",
    "Cohort",
    "Cohort_source",
}
DISALLOWED_RAW_META_PREFIXES = ("meta__clr__", "meta__genus_clr__", "meta__pa__", "meta__hurdle__")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build timebased-linear training tables per target.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--x-metagenome", type=Path, default=None)
    p.add_argument("--x-secretome", type=Path, default=None)
    p.add_argument("--pairs-index", type=Path, default=None)
    p.add_argument("--targets-long", type=Path, default=None)
    p.add_argument("--split-map", type=Path, default=None)
    p.add_argument("--targets", nargs="*", default=TARGETS)
    p.add_argument("--allow-missing-y-prev", action="store_true", help="Allow rows without previous target value.")
    p.add_argument(
        "--history-mode",
        choices=["full", "light"],
        default="full",
        help=(
            "History feature expansion mode. "
            "'full' keeps clinical+omics summaries (prev/mean/low/high/delta/slope/time-since-last); "
            "'light' keeps full clinical summaries but omics prev-only."
        ),
    )
    p.add_argument(
        "--include-current-omics",
        action="store_true",
        help="Include current-time omics features (from prev_sample_id anchor) as xcurr__meta__/xcurr__secr__ columns.",
    )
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


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}")


def _assert_descriptor_input_contract(x_mg: pd.DataFrame, x_secr: pd.DataFrame) -> None:
    mg_cols = [c for c in x_mg.columns if c.startswith("meta__")]
    secr_cols = [c for c in x_secr.columns if c.startswith("secr__")]
    if not mg_cols:
        raise ValueError("mg_descriptors_per_sample does not contain any meta__ columns.")
    if not secr_cols:
        raise ValueError("secr_descriptors_per_sample does not contain any secr__ columns.")

    bad_mg = [c for c in mg_cols if c.startswith(DISALLOWED_RAW_META_PREFIXES)]
    if bad_mg:
        raise ValueError(
            "Descriptor setup received raw metagenome columns (e.g., clr/pa/hurdle). "
            f"Use descriptor inputs only. Example offending columns: {bad_mg[:8]}"
        )

    mg_has_secr = [c for c in x_mg.columns if c.startswith("secr__")]
    secr_has_meta = [c for c in x_secr.columns if c.startswith("meta__")]
    if mg_has_secr or secr_has_meta:
        raise ValueError(
            "Descriptor modality contract violated: metagenome table contains secr__ or secretome table contains meta__ columns. "
            f"mg_has_secr={mg_has_secr[:5]}, secr_has_meta={secr_has_meta[:5]}"
        )


def _assert_no_direct_omics_columns(out: pd.DataFrame, target: str) -> None:
    leaked = [c for c in out.columns if c.startswith(("meta__", "secr__"))]
    if leaked:
        raise RuntimeError(
            f"{target}: direct omics columns leaked into descriptor-history table. "
            f"Expected history-only omics blocks. Example columns: {leaked[:10]}"
        )


def _sample_lookup(x_clin: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_lookup = x_clin[[c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, TIME_COL] if c in x_clin.columns]].copy()
    _unique_key_check(sample_lookup, SAMPLE_ID_COL, "X_clinical_timebased sample lookup")
    visit_lookup = (
        sample_lookup[[ID_COL, VISIT_COL, TIME_COL]]
        .dropna(subset=[ID_COL, VISIT_COL])
        .groupby([ID_COL, VISIT_COL], as_index=False)[TIME_COL]
        .median()
    )
    return sample_lookup, visit_lookup


def _attach_time_metadata(
    df: pd.DataFrame,
    *,
    sample_lookup: pd.DataFrame,
    visit_lookup: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    work = df.copy()
    if SAMPLE_ID_COL not in work.columns:
        raise ValueError(f"{label} missing {SAMPLE_ID_COL}")

    sample_lu = sample_lookup.rename(
        columns={
            ID_COL: "_lk_pid",
            VISIT_COL: "_lk_visit",
            TIME_COL: "_lk_days",
        }
    )
    work = work.merge(sample_lu, on=SAMPLE_ID_COL, how="left", validate="one_to_one")

    if ID_COL not in work.columns:
        work[ID_COL] = work["_lk_pid"]
    else:
        work[ID_COL] = work[ID_COL].fillna(work["_lk_pid"])

    if VISIT_COL not in work.columns:
        work[VISIT_COL] = work["_lk_visit"]
    else:
        work[VISIT_COL] = work[VISIT_COL].fillna(work["_lk_visit"])

    if TIME_COL not in work.columns:
        work[TIME_COL] = work["_lk_days"]
    else:
        work[TIME_COL] = pd.to_numeric(work[TIME_COL], errors="coerce").fillna(pd.to_numeric(work["_lk_days"], errors="coerce"))

    visit_lu = visit_lookup.rename(columns={TIME_COL: "_visit_days"})
    work = work.merge(visit_lu, on=[ID_COL, VISIT_COL], how="left")
    work[TIME_COL] = pd.to_numeric(work[TIME_COL], errors="coerce").fillna(pd.to_numeric(work["_visit_days"], errors="coerce"))

    work = work.drop(columns=[c for c in ["_lk_pid", "_lk_visit", "_lk_days", "_visit_days"] if c in work.columns])
    work = work.dropna(subset=[ID_COL, TIME_COL]).copy()
    work[TIME_COL] = pd.to_numeric(work[TIME_COL], errors="coerce")
    work = work.sort_values([ID_COL, TIME_COL, SAMPLE_ID_COL]).reset_index(drop=True)
    return work


def _last_nonnull(series: pd.Series):
    s = series.dropna()
    return s.iloc[-1] if not s.empty else np.nan


def _first_nonnull(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan


def _slope_last_two(values: pd.Series, days: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    d = pd.to_numeric(days, errors="coerce")
    mask = vals.notna() & d.notna()
    vals = vals[mask]
    d = d[mask]
    if len(vals) < 2:
        return np.nan
    vals = vals.iloc[-2:]
    d = d.iloc[-2:]
    delta_d = float(d.iloc[-1] - d.iloc[-2])
    if delta_d == 0:
        return np.nan
    return float((vals.iloc[-1] - vals.iloc[-2]) / delta_d)


def _time_since_last_nonmissing(values: pd.Series, days: pd.Series, anchor_day: float) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    d = pd.to_numeric(days, errors="coerce")
    mask = vals.notna() & d.notna()
    if not mask.any():
        return np.nan
    last_day = float(d[mask].iloc[-1])
    return float(anchor_day - last_day)


def _build_history_block(
    anchors: pd.DataFrame,
    modality_df: pd.DataFrame,
    *,
    feature_cols: list[str],
    prefix: str,
    include_numeric_summaries: bool = True,
) -> pd.DataFrame:
    anchors = anchors[[ "row_id", ID_COL, "prev_days_relative_to_eti"]].copy()
    numeric_cols = [c for c in feature_cols if c in modality_df.columns and pd.api.types.is_numeric_dtype(modality_df[c])]
    other_cols = [c for c in feature_cols if c in modality_df.columns and c not in numeric_cols]

    rows: list[dict] = []
    modality_groups = {pid: g.sort_values([TIME_COL, SAMPLE_ID_COL]).reset_index(drop=True) for pid, g in modality_df.groupby(ID_COL, sort=False)}

    for pid, anchor_g in anchors.groupby(ID_COL, sort=False):
        hist_source = modality_groups.get(pid)
        for row in anchor_g.itertuples(index=False):
            out = {
                "row_id": row.row_id,
                f"hist__n_obs__{prefix}": 0,
                f"hist__days_since_first__{prefix}": np.nan,
                f"hist__days_since_last__{prefix}": np.nan,
            }
            if hist_source is None or hist_source.empty:
                rows.append(out)
                continue

            hist = hist_source[pd.to_numeric(hist_source[TIME_COL], errors="coerce") <= float(row.prev_days_relative_to_eti)].copy()
            if hist.empty:
                rows.append(out)
                continue

            out[f"hist__n_obs__{prefix}"] = int(len(hist))
            first_day = float(pd.to_numeric(hist[TIME_COL], errors="coerce").iloc[0])
            last_day = float(pd.to_numeric(hist[TIME_COL], errors="coerce").iloc[-1])
            out[f"hist__days_since_first__{prefix}"] = float(row.prev_days_relative_to_eti - first_day)
            out[f"hist__days_since_last__{prefix}"] = float(row.prev_days_relative_to_eti - last_day)

            for col in numeric_cols:
                s = pd.to_numeric(hist[col], errors="coerce")
                out[f"xprev__{prefix}__{col}"] = _last_nonnull(s)
                if include_numeric_summaries:
                    out[f"xhist__{prefix}__{col}__mean"] = float(s.mean()) if s.notna().any() else np.nan
                    out[f"xhist__{prefix}__{col}__low"] = float(s.min()) if s.notna().any() else np.nan
                    out[f"xhist__{prefix}__{col}__high"] = float(s.max()) if s.notna().any() else np.nan
                    first_val = _first_nonnull(s)
                    last_val = _last_nonnull(s)
                    out[f"xhist__{prefix}__{col}__delta_from_first"] = (
                        float(last_val - first_val) if pd.notna(first_val) and pd.notna(last_val) else np.nan
                    )
                    out[f"xhist__{prefix}__{col}__slope_last2"] = _slope_last_two(s, hist[TIME_COL])
                    out[f"xhist__{prefix}__{col}__time_since_last_nonmissing"] = _time_since_last_nonmissing(
                        s,
                        hist[TIME_COL],
                        float(row.prev_days_relative_to_eti),
                    )

            for col in other_cols:
                out[f"xprev__{prefix}__{col}"] = _last_nonnull(hist[col])

            rows.append(out)

    return pd.DataFrame(rows)


def main() -> None:
    args = _parse_args()
    base = _processed_dir(args.version)
    base.mkdir(parents=True, exist_ok=True)
    upstream = _upstream_dir(base)

    x_clin_path = args.x_clinical or (upstream / "X_clinical_timebased.parquet")
    x_mg_path = args.x_metagenome or (base / "mg_descriptors_per_sample.parquet")
    x_secr_path = args.x_secretome or (base / "secr_descriptors_per_sample__obs.parquet")
    pairs_path = args.pairs_index or (upstream / "timebased_pairs_index.parquet")
    targets_long_path = args.targets_long or (upstream / "timebased_targets_long.parquet")
    split_map_path = args.split_map or (base / "timebased_patient_split_map.csv")

    for pth, label in [
        (x_clin_path, "X_clinical_timebased"),
        (x_mg_path, "mg_descriptors_per_sample"),
        (x_secr_path, "secr_descriptors_per_sample"),
        (pairs_path, "timebased_pairs_index"),
        (targets_long_path, "timebased_targets_long"),
    ]:
        _require_exists(pth, label)

    x_clin = pd.read_parquet(x_clin_path)
    x_mg = pd.read_parquet(x_mg_path)
    x_secr = pd.read_parquet(x_secr_path)
    pairs = pd.read_parquet(pairs_path)
    tlong = pd.read_parquet(targets_long_path)
    split_map = pd.read_csv(split_map_path, na_values=["", " "]) if split_map_path.exists() else None

    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(x_mg, SAMPLE_ID_COL, "mg_descriptors_per_sample")
    _unique_key_check(x_secr, SAMPLE_ID_COL, "secr_descriptors_per_sample")
    _unique_key_check(pairs, "row_id", "timebased_pairs_index")
    _assert_descriptor_input_contract(x_mg, x_secr)
    if split_map is not None:
        _unique_key_check(split_map, ID_COL, "timebased_patient_split_map")

    req_pairs = {"row_id", ID_COL, "prev_sample_id", "next_sample_id", "prev_days_relative_to_eti", "delta_days", "cohort"}
    miss_pairs = req_pairs - set(pairs.columns)
    if miss_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(miss_pairs)}")
    req_tlong = {"row_id", "target", "y_next", "y_prev", "has_y_prev"}
    miss_tlong = req_tlong - set(tlong.columns)
    if miss_tlong:
        raise ValueError(f"timebased_targets_long missing required columns: {sorted(miss_tlong)}")
    if split_map is not None and SPLIT_COL not in split_map.columns:
        raise ValueError(f"timebased_patient_split_map missing required column '{SPLIT_COL}'")

    sample_lookup, visit_lookup = _sample_lookup(x_clin)

    clin_feature_cols = [c for c in x_clin.columns if c in CLINICAL_BASE_FEATURES or c.startswith("clin__")]
    mg_feature_cols = [c for c in x_mg.columns if c.startswith("meta__") and c not in DROP_MG_FEATURES]
    secr_feature_cols = [c for c in x_secr.columns if c.startswith("secr__")]

    x_clin_hist = _attach_time_metadata(x_clin[[c for c in x_clin.columns if c not in META_ONLY_CLIN_COLS or c in {SAMPLE_ID_COL, ID_COL, VISIT_COL, TIME_COL}]].copy(), sample_lookup=sample_lookup, visit_lookup=visit_lookup, label="X_clinical_timebased")
    x_mg_hist = _attach_time_metadata(x_mg[[c for c in x_mg.columns if c not in META_ONLY_MG_COLS or c in {SAMPLE_ID_COL, ID_COL, VISIT_COL}]].copy(), sample_lookup=sample_lookup, visit_lookup=visit_lookup, label="mg_descriptors_per_sample")
    x_secr_hist = _attach_time_metadata(x_secr[[c for c in x_secr.columns if c not in META_ONLY_SECR_COLS or c in {SAMPLE_ID_COL, ID_COL, VISIT_COL}]].copy(), sample_lookup=sample_lookup, visit_lookup=visit_lookup, label="secr_descriptors_per_sample")

    patient_meta = x_clin[[c for c in [ID_COL, "SampleType"] if c in x_clin.columns]].copy()
    if "SampleType" in patient_meta.columns:
        patient_meta = (
            patient_meta.groupby(ID_COL, as_index=False)["SampleType"]
            .agg(_first_nonnull)
            .rename(columns={"SampleType": "sample_type_mode"})
        )
    else:
        patient_meta = x_clin[[ID_COL]].drop_duplicates().copy()
        patient_meta["sample_type_mode"] = "unknown"

    sample_site_lookup = x_clin[[c for c in [SAMPLE_ID_COL, "Site"] if c in x_clin.columns]].copy()
    if "Site" in sample_site_lookup.columns:
        _unique_key_check(sample_site_lookup, SAMPLE_ID_COL, "X_clinical_timebased sample site lookup")

    anchors = pairs.copy()
    if "Site" in sample_site_lookup.columns:
        anchors = anchors.merge(
            sample_site_lookup.rename(columns={SAMPLE_ID_COL: "prev_sample_id", "Site": "site_current"}),
            on="prev_sample_id",
            how="left",
            validate="many_to_one",
        )
    if split_map is not None:
        anchors = anchors.merge(
            split_map[[ID_COL, SPLIT_COL] + [c for c in ["sample_type_mode"] if c in split_map.columns]],
            on=ID_COL,
            how="left",
            validate="many_to_one",
        )
        if anchors[SPLIT_COL].isna().any():
            missing_patients = anchors.loc[anchors[SPLIT_COL].isna(), ID_COL].astype(str).unique().tolist()
            raise ValueError(f"Missing split assignments for patients: {missing_patients[:10]}")

    if "sample_type_mode" not in anchors.columns:
        anchors = anchors.merge(patient_meta, on=ID_COL, how="left", validate="many_to_one")
    else:
        anchors = anchors.merge(patient_meta, on=ID_COL, how="left", validate="many_to_one", suffixes=("", "_clin"))
        if "sample_type_mode_clin" in anchors.columns:
            anchors["sample_type_mode"] = anchors["sample_type_mode"].fillna(anchors["sample_type_mode_clin"])
            anchors = anchors.drop(columns=["sample_type_mode_clin"])

    clin_hist_block = _build_history_block(anchors, x_clin_hist, feature_cols=clin_feature_cols, prefix="clin")
    mg_hist_block = _build_history_block(
        anchors,
        x_mg_hist,
        feature_cols=mg_feature_cols,
        prefix="meta",
        include_numeric_summaries=(args.history_mode == "full"),
    )
    secr_hist_block = _build_history_block(
        anchors,
        x_secr_hist,
        feature_cols=secr_feature_cols,
        prefix="secr",
        include_numeric_summaries=(args.history_mode == "full"),
    )

    common = anchors[
        [
            c
            for c in [
                "row_id",
                ID_COL,
                "cohort",
                "site_current",
                SPLIT_COL,
                "sample_type_mode",
                "prev_sample_id",
                "next_sample_id",
                "prev_visit",
                "next_visit",
                "prev_days_relative_to_eti",
                "next_days_relative_to_eti",
                "delta_days",
                "baseline_sample_id",
                "baseline_days_relative_to_eti",
                "n_obs_patient",
                "prev_obs_index",
            ]
            if c in anchors.columns
        ]
    ].copy()
    common["hist__delta_days"] = pd.to_numeric(common["delta_days"], errors="coerce")
    common["hist__prev_days_since_eti"] = pd.to_numeric(common["prev_days_relative_to_eti"], errors="coerce")
    common["hist__days_since_baseline"] = (
        pd.to_numeric(common["prev_days_relative_to_eti"], errors="coerce")
        - pd.to_numeric(common.get("baseline_days_relative_to_eti"), errors="coerce")
    )

    for block in [clin_hist_block, mg_hist_block, secr_hist_block]:
        common = common.merge(block, on="row_id", how="left", validate="one_to_one")

    if args.include_current_omics:
        if mg_feature_cols:
            mg_current = x_mg[[SAMPLE_ID_COL] + mg_feature_cols].copy()
            mg_current = mg_current.rename(columns={c: f"xcurr__{c}" for c in mg_feature_cols})
            common = common.merge(
                mg_current.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
                on="prev_sample_id",
                how="left",
                validate="many_to_one",
            )
        if secr_feature_cols:
            secr_current = x_secr[[SAMPLE_ID_COL] + secr_feature_cols].copy()
            secr_current = secr_current.rename(columns={c: f"xcurr__{c}" for c in secr_feature_cols})
            common = common.merge(
                secr_current.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
                on="prev_sample_id",
                how="left",
                validate="many_to_one",
            )

    qc_rows: list[dict] = [
        {"target": "__all__", "metric": "pair_rows_total", "value": int(len(common))},
        {"target": "__all__", "metric": "pair_rows_trainval", "value": int((common[SPLIT_COL] == "trainval").sum()) if SPLIT_COL in common.columns else np.nan},
        {"target": "__all__", "metric": "pair_rows_holdout", "value": int((common[SPLIT_COL] == "holdout").sum()) if SPLIT_COL in common.columns else np.nan},
        {"target": "__all__", "metric": "clinical_feature_columns", "value": int(len(clin_feature_cols))},
        {"target": "__all__", "metric": "metagenome_feature_columns", "value": int(len(mg_feature_cols))},
        {"target": "__all__", "metric": "secretome_feature_columns", "value": int(len(secr_feature_cols))},
        {"target": "__all__", "metric": "history_mode", "value": args.history_mode},
        {"target": "__all__", "metric": "include_current_omics", "value": bool(args.include_current_omics)},
    ]

    targets = [t for t in args.targets if t in set(tlong["target"].astype(str))]
    if not targets:
        raise ValueError("No requested targets found in timebased_targets_long.")

    produced: list[str] = []
    for target in targets:
        tg = tlong[tlong["target"].astype(str) == target].copy()
        if not args.allow_missing_y_prev:
            tg = tg[tg["has_y_prev"].astype(bool)].copy()

        out = common.merge(
            tg[["row_id", "y_prev", "y_next"]],
            on="row_id",
            how="inner",
            validate="one_to_one",
        )
        out = out.rename(columns={"y_next": "y", "y_prev": "hist__y_prev"})
        out["has_metagenome_history"] = pd.to_numeric(out.get("hist__n_obs__meta"), errors="coerce").fillna(0) > 0
        out["has_secretome_history"] = pd.to_numeric(out.get("hist__n_obs__secr"), errors="coerce").fillna(0) > 0

        qc_rows.append({"target": target, "metric": "rows_after_target_join", "value": int(len(out))})
        qc_rows.append({"target": target, "metric": "rows_with_metagenome_history", "value": int(out["has_metagenome_history"].sum())})
        qc_rows.append({"target": target, "metric": "rows_with_secretome_history", "value": int(out["has_secretome_history"].sum())})

        out = out[out["has_metagenome_history"]].copy()
        out = out.drop(columns=["has_metagenome_history", "has_secretome_history"])
        if out.empty:
            continue
        _assert_no_direct_omics_columns(out, target)

        out_path = base / f"train_time__{target}.parquet"
        out.to_parquet(out_path, index=False)

        qc_rows.append({"target": target, "metric": "rows_final", "value": int(len(out))})
        qc_rows.append({"target": target, "metric": "n_features_excl_meta_target", "value": int(len([c for c in out.columns if c.startswith(("xprev__", "xhist__", "hist__")) and c not in {"hist__y_prev", "hist__delta_days", "hist__prev_days_since_eti", "hist__days_since_baseline"}] + [c for c in ["hist__y_prev", "hist__delta_days", "hist__prev_days_since_eti", "hist__days_since_baseline"] if c in out.columns]))})
        produced.append(target)

    if not produced:
        raise ValueError("No training tables were produced. Check modality history overlap and target availability.")

    qc_path = base / "timebased_training_tables_qc_report.csv"
    pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    print(f"[ok] wrote {qc_path}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
