"""
Build full time-based training tables using clinical history + latent-factor history.

Inputs:
- data/processed/Setup-C-time/X_clinical_timebased.parquet
- data/processed/Setup-C-time/timebased_targets_long.parquet
- data/processed/Setup-C-time/timebased_pairs_index.parquet
- data/processed/Setup-C-time/timebased-linear/timebased_patient_split_map.csv
- data/processed/Setup-C-time/timebased-linear-latent/latent_descriptors_per_sample.parquet

Outputs (under data/processed/<version>/):
- train_time__<TARGET>.parquet
- timebased_latent_training_tables_qc_report.csv

Notes:
- Each row predicts y_next from data available at or before t.
- Feature histories are built within-patient only.
- Predictors are clinical history + latent factor history only.
- The 5 clinical targets remain unchanged: FEV1pp, MEF25, SweatCl, LCI, BMI.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "timebased-linear-latent")

TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TIME_COL = "Days_RelativeTo_ETI"
SPLIT_COL = "eval_split"

CLINICAL_BASE_FEATURES = ["Age", "Sex"]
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
META_ONLY_LATENT_COLS = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "Cohort", TIME_COL}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build time-based training tables with clinical + latent histories.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--x-latent", type=Path, default=None)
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
            "'full' keeps clinical+latent summaries (prev/mean/delta/slope); "
            "'light' keeps full clinical summaries but latent prev-only."
        ),
    )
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


def _assert_latent_input_contract(x_latent: pd.DataFrame) -> None:
    latent_cols = [c for c in x_latent.columns if c.startswith("latent__")]
    if not latent_cols:
        raise ValueError("No latent__ feature columns detected in latent_descriptors_per_sample.")
    bad_modal_cols = [c for c in x_latent.columns if c.startswith(("meta__", "secr__"))]
    if bad_modal_cols:
        raise ValueError(
            "Latent setup received raw/descriptor omics columns in latent table. "
            f"Expected latent-only predictors. Example offending columns: {bad_modal_cols[:10]}"
        )


def _assert_no_omics_leak(out: pd.DataFrame, target: str) -> None:
    leaked = [
        c
        for c in out.columns
        if c.startswith(
            (
                "meta__",
                "secr__",
                "xprev__meta__",
                "xhist__meta__",
                "xprev__secr__",
                "xhist__secr__",
            )
        )
    ]
    if leaked:
        raise RuntimeError(
            f"{target}: omics columns leaked into latent-history table. "
            f"Expected clinical + latent only. Example columns: {leaked[:10]}"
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


def _build_history_block(
    anchors: pd.DataFrame,
    modality_df: pd.DataFrame,
    *,
    feature_cols: list[str],
    prefix: str,
    include_numeric_summaries: bool = True,
) -> pd.DataFrame:
    anchors = anchors[["row_id", ID_COL, "prev_days_relative_to_eti"]].copy()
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
                    first_val = _first_nonnull(s)
                    last_val = _last_nonnull(s)
                    out[f"xhist__{prefix}__{col}__delta_from_first"] = (
                        float(last_val - first_val) if pd.notna(first_val) and pd.notna(last_val) else np.nan
                    )
                    out[f"xhist__{prefix}__{col}__slope_last2"] = _slope_last_two(s, hist[TIME_COL])

            for col in other_cols:
                out[f"xprev__{prefix}__{col}"] = _last_nonnull(hist[col])

            rows.append(out)

    return pd.DataFrame(rows)


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_clin_path = args.x_clinical or (PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "X_clinical_timebased.parquet")
    x_latent_path = args.x_latent or (out_dir / "latent_descriptors_per_sample.parquet")
    pairs_path = args.pairs_index or (PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased_pairs_index.parquet")
    targets_long_path = args.targets_long or (PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased_targets_long.parquet")
    split_map_path = args.split_map or (PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased-linear" / "timebased_patient_split_map.csv")

    for pth, label in [
        (x_clin_path, "X_clinical_timebased"),
        (x_latent_path, "latent_descriptors_per_sample"),
        (pairs_path, "timebased_pairs_index"),
        (targets_long_path, "timebased_targets_long"),
        (split_map_path, "timebased_patient_split_map"),
    ]:
        _require_exists(pth, label)

    x_clin = pd.read_parquet(x_clin_path)
    x_latent = pd.read_parquet(x_latent_path)
    pairs = pd.read_parquet(pairs_path)
    tlong = pd.read_parquet(targets_long_path)
    split_map = pd.read_csv(split_map_path, na_values=["", " "])

    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(x_latent, SAMPLE_ID_COL, "latent_descriptors_per_sample")
    _unique_key_check(pairs, "row_id", "timebased_pairs_index")
    _unique_key_check(split_map, ID_COL, "timebased_patient_split_map")
    _assert_latent_input_contract(x_latent)

    req_pairs = {"row_id", ID_COL, "prev_sample_id", "next_sample_id", "prev_days_relative_to_eti", "delta_days", "cohort"}
    miss_pairs = req_pairs - set(pairs.columns)
    if miss_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(miss_pairs)}")
    req_tlong = {"row_id", "target", "y_next", "y_prev", "has_y_prev"}
    miss_tlong = req_tlong - set(tlong.columns)
    if miss_tlong:
        raise ValueError(f"timebased_targets_long missing required columns: {sorted(miss_tlong)}")
    if SPLIT_COL not in split_map.columns:
        raise ValueError(f"timebased_patient_split_map missing required column '{SPLIT_COL}'")

    sample_lookup, visit_lookup = _sample_lookup(x_clin)

    clin_feature_cols = [c for c in x_clin.columns if c in CLINICAL_BASE_FEATURES or c.startswith("clin__")]
    latent_feature_cols_raw = [c for c in x_latent.columns if c.startswith("latent__")]
    if not latent_feature_cols_raw:
        raise ValueError("No latent__ feature columns detected in latent_descriptors_per_sample")
    latent_rename_map = {c: c.replace("latent__", "", 1) for c in latent_feature_cols_raw}
    x_latent = x_latent.rename(columns=latent_rename_map)
    latent_feature_cols = [latent_rename_map[c] for c in latent_feature_cols_raw]

    x_clin_hist = _attach_time_metadata(
        x_clin[[c for c in x_clin.columns if c not in META_ONLY_CLIN_COLS or c in {SAMPLE_ID_COL, ID_COL, VISIT_COL, TIME_COL}]].copy(),
        sample_lookup=sample_lookup,
        visit_lookup=visit_lookup,
        label="X_clinical_timebased",
    )
    x_latent_hist = _attach_time_metadata(
        x_latent[[c for c in x_latent.columns if c not in META_ONLY_LATENT_COLS or c in {SAMPLE_ID_COL, ID_COL, VISIT_COL, TIME_COL}]].copy(),
        sample_lookup=sample_lookup,
        visit_lookup=visit_lookup,
        label="latent_descriptors_per_sample",
    )

    sample_site_lookup = x_clin[[c for c in [SAMPLE_ID_COL, "Site"] if c in x_clin.columns]].copy()
    if "Site" in sample_site_lookup.columns:
        _unique_key_check(sample_site_lookup, SAMPLE_ID_COL, "X_clinical_timebased sample site lookup")

    anchors = pairs.merge(
        split_map[[ID_COL, SPLIT_COL] + [c for c in ["sample_type_mode"] if c in split_map.columns]],
        on=ID_COL,
        how="left",
        validate="many_to_one",
    )
    if anchors[SPLIT_COL].isna().any():
        missing_patients = anchors.loc[anchors[SPLIT_COL].isna(), ID_COL].astype(str).unique().tolist()
        raise ValueError(f"Missing split assignments for patients: {missing_patients[:10]}")

    if "Site" in sample_site_lookup.columns:
        anchors = anchors.merge(
            sample_site_lookup.rename(columns={SAMPLE_ID_COL: "prev_sample_id", "Site": "site_current"}),
            on="prev_sample_id",
            how="left",
            validate="many_to_one",
        )

    clin_hist_block = _build_history_block(
        anchors,
        x_clin_hist,
        feature_cols=clin_feature_cols,
        prefix="clin",
        include_numeric_summaries=True,
    )
    latent_hist_block = _build_history_block(
        anchors,
        x_latent_hist,
        feature_cols=latent_feature_cols,
        prefix="latent",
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

    for block in [clin_hist_block, latent_hist_block]:
        common = common.merge(block, on="row_id", how="left", validate="one_to_one")

    qc_rows: list[dict] = [
        {"target": "__all__", "metric": "pair_rows_total", "value": int(len(common))},
        {"target": "__all__", "metric": "pair_rows_trainval", "value": int((common[SPLIT_COL] == "trainval").sum())},
        {"target": "__all__", "metric": "pair_rows_holdout", "value": int((common[SPLIT_COL] == "holdout").sum())},
        {"target": "__all__", "metric": "clinical_feature_columns", "value": int(len(clin_feature_cols))},
        {"target": "__all__", "metric": "latent_feature_columns", "value": int(len(latent_feature_cols))},
        {"target": "__all__", "metric": "history_mode", "value": args.history_mode},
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
        out["has_required_history"] = (
            (pd.to_numeric(out.get("hist__n_obs__clin"), errors="coerce").fillna(0) > 0)
            & (pd.to_numeric(out.get("hist__n_obs__latent"), errors="coerce").fillna(0) > 0)
        )

        qc_rows.append({"target": target, "metric": "rows_after_target_join", "value": int(len(out))})
        qc_rows.append({"target": target, "metric": "rows_with_required_history", "value": int(out["has_required_history"].sum())})

        out = out[out["has_required_history"]].copy()
        out = out.drop(columns=["has_required_history"])
        if out.empty:
            continue
        _assert_no_omics_leak(out, target)

        out_path = out_dir / f"train_time__{target}.parquet"
        out.to_parquet(out_path, index=False)

        qc_rows.append({"target": target, "metric": "rows_final", "value": int(len(out))})
        produced.append(target)

    if not produced:
        raise ValueError("No training tables were produced. Check latent history overlap and target availability.")

    qc_path = out_dir / "timebased_latent_training_tables_qc_report.csv"
    pd.DataFrame(qc_rows).to_csv(qc_path, index=False)

    print(f"[ok] wrote {qc_path}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
