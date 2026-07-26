from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from setup_a_common import (
    ID_COL,
    SAMPLE_ID_COL,
    TARGETS,
    VISIT_COL,
    RawModalities,
    build_raw_modalities_union,
    choose_one_sample_per_patient_visit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASE_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-B"
DEFAULT_DESCRIPTOR_DIR = DEFAULT_BASE_DIR / "descriptor-features"
TIME_COL = "Days_RelativeTo_ETI"

CURRENT_META_RENAME = {
    "Cohort": "cohort",
    "Site": "site_current",
    "Sample_Type_model": "sample_type_mode",
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Setup-B raw training tables.")
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--descriptor-dir", type=Path, default=DEFAULT_DESCRIPTOR_DIR)
    p.add_argument(
        "--subsetup",
        choices=["raw-features-simple", "raw-features-int-ext", "all"],
        default="all",
    )
    p.add_argument("--split-map", type=Path, default=None, help="Optional patient split map CSV to embed eval_split.")
    p.add_argument(
        "--history-mode",
        choices=["full", "light"],
        default="full",
        help=(
            "History feature expansion mode for int-ext. "
            "'full' keeps clinical+omics summaries (prev/mean/low/high/delta/slope/time-since-last); "
            "'light' keeps full clinical summaries but omics prev-only."
        ),
    )
    p.add_argument(
        "--include-current-omics",
        action="store_true",
        help="Include current-time omics features (from prev_sample_id anchor) as xcurr__meta__/xcurr__secr__ columns.",
    )
    p.add_argument("--targets", nargs="*", default=TARGETS)
    return p.parse_args()


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _remove_legacy_outputs(out_dir: Path, pattern: str) -> None:
    for path in out_dir.glob(pattern):
        path.unlink(missing_ok=True)


def _first_nonnull(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan


def _last_nonnull(series: pd.Series):
    s = series.dropna()
    return s.iloc[-1] if not s.empty else np.nan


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
    anchors = anchors[["row_id", ID_COL, "prev_days_relative_to_eti"]].copy()
    numeric_cols = [c for c in feature_cols if c in modality_df.columns and pd.api.types.is_numeric_dtype(modality_df[c])]
    other_cols = [c for c in feature_cols if c in modality_df.columns and c not in numeric_cols]

    rows: list[dict] = []
    groups = {
        pid: g.sort_values([TIME_COL, SAMPLE_ID_COL], na_position="last").reset_index(drop=True)
        for pid, g in modality_df.groupby(ID_COL, sort=False)
    }

    for pid, anchor_g in anchors.groupby(ID_COL, sort=False):
        hist_source = groups.get(pid)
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


def _site_eval_group(cohort: object, site: object) -> str:
    cohort_text = str(cohort).strip()
    site_text = str(site).strip().lower()
    if cohort_text == "CF_2to5" and site_text in {"heidelberg", "giessen"}:
        return "external_2to5_hg"
    return "internal_pool"


def _build_raw_modalities_union() -> RawModalities:
    return build_raw_modalities_union(include_2to5=True)


def _clinical_feature_cols(raw: RawModalities) -> list[str]:
    return [
        c
        for c in raw.clinical.columns
        if c
        not in {
            SAMPLE_ID_COL,
            ID_COL,
            "ParticipantID",
            VISIT_COL,
            "VisitNumber",
            "Timepoint",
            TIME_COL,
            *TARGETS,
        }
    ]


def _metagenome_feature_cols(raw: RawModalities) -> list[str]:
    mg_feature_cols = [c for c in raw.metagenome_common_clr.columns if c.startswith("meta__clr__")]
    mg_feature_cols += [c for c in raw.metagenome_rare_hurdle.columns if c.startswith(("meta__pa__", "meta__hurdle__"))]
    mg_feature_cols += [c for c in raw.metagenome_genus_clr.columns if c.startswith("meta__genus_clr__")]
    return sorted(set(mg_feature_cols))


def _secretome_feature_cols(raw: RawModalities) -> list[str]:
    return [c for c in raw.secretome_9marker.columns if c.startswith("secr__")]


def _build_full_raw_table(raw: RawModalities) -> pd.DataFrame:
    clinical_feature_cols = _clinical_feature_cols(raw)
    mg_feature_cols = _metagenome_feature_cols(raw)
    secr_feature_cols = _secretome_feature_cols(raw)

    clinical_base = raw.clinical[
        [
            c
            for c in [
                SAMPLE_ID_COL,
                ID_COL,
                VISIT_COL,
                "VisitNumber",
                "Timepoint",
                TIME_COL,
                *clinical_feature_cols,
            ]
            if c in raw.clinical.columns
        ]
    ].copy()
    clinical_base = clinical_base.drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").copy()

    metagenome = raw.metagenome_common_clr[[SAMPLE_ID_COL] + [c for c in mg_feature_cols if c in raw.metagenome_common_clr.columns]].copy()
    rare_extra = raw.metagenome_rare_hurdle[[SAMPLE_ID_COL] + [c for c in mg_feature_cols if c in raw.metagenome_rare_hurdle.columns]].copy()
    genus_extra = raw.metagenome_genus_clr[[SAMPLE_ID_COL] + [c for c in mg_feature_cols if c in raw.metagenome_genus_clr.columns]].copy()

    metagenome = metagenome.merge(
        rare_extra.drop(columns=[c for c in rare_extra.columns if c != SAMPLE_ID_COL and c in metagenome.columns], errors="ignore"),
        on=SAMPLE_ID_COL,
        how="inner",
        validate="one_to_one",
    )
    metagenome = metagenome.merge(
        genus_extra.drop(columns=[c for c in genus_extra.columns if c != SAMPLE_ID_COL and c in metagenome.columns], errors="ignore"),
        on=SAMPLE_ID_COL,
        how="inner",
        validate="one_to_one",
    )

    full = clinical_base.merge(metagenome, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")

    if secr_feature_cols:
        secr_df = raw.secretome_9marker[[SAMPLE_ID_COL] + secr_feature_cols].copy()
        secr_df = secr_df.drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").copy()
        full = full.merge(secr_df, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
        if "secr__panel_available" in full.columns:
            full["secr__panel_available"] = pd.to_numeric(full["secr__panel_available"], errors="coerce").fillna(0.0)

    target_cols = [c for c in TARGETS if c in raw.clinical.columns]
    target_meta = raw.clinical[[SAMPLE_ID_COL] + target_cols].drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").copy()
    full = full.merge(target_meta, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    return full


def _standardize_covariate_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename_map = {src: dst for src, dst in CURRENT_META_RENAME.items() if src in out.columns}
    out = out.rename(columns=rename_map)
    return out


def build_raw_features_simple(base_dir: Path, raw: RawModalities, targets: list[str]) -> None:
    out_dir = base_dir / "raw-features-simple"
    out_dir.mkdir(parents=True, exist_ok=True)
    _remove_legacy_outputs(out_dir, "train_simple__*__*.parquet")

    full = _standardize_covariate_names(_build_full_raw_table(raw))
    chosen_ids = set(choose_one_sample_per_patient_visit(raw.clinical)[SAMPLE_ID_COL].astype(str))
    work = full[full[SAMPLE_ID_COL].astype(str).isin(chosen_ids)].copy()
    work = work.drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").copy()

    qc_rows: list[dict[str, object]] = []
    raw.metagenome_taxa_summary.to_csv(out_dir / "mg_taxa_union_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(out_dir / "mg_genus_union_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(out_dir / "secretome_detection_summary.csv", index=False)

    for target in targets:
        if target not in work.columns:
            continue
        out = work.copy()
        out["y"] = pd.to_numeric(out[target], errors="coerce")
        out = out.dropna(subset=["y"]).copy()
        out = out.drop(columns=[c for c in TARGETS if c in out.columns], errors="ignore")
        out_path = out_dir / f"train_simple__{target}.parquet"
        out.to_parquet(out_path, index=False)
        qc_rows.append(
            {
                "target": target,
                "rows": int(len(out)),
                "patients": int(out[ID_COL].nunique()),
                "feature_columns": int(len([c for c in out.columns if c != "y"])),
                "secretome_panel_available_rows": int(pd.to_numeric(out.get("secr__panel_available"), errors="coerce").fillna(0).gt(0).sum())
                if "secr__panel_available" in out.columns
                else 0,
            }
        )

    pd.DataFrame(qc_rows).to_csv(out_dir / "raw_features_simple_qc_report.csv", index=False)


def build_raw_features_int_ext(
    base_dir: Path,
    descriptor_dir: Path,
    raw: RawModalities,
    targets: list[str],
    *,
    split_map_path: Path | None = None,
    history_mode: str = "full",
    include_current_omics: bool = False,
) -> None:
    out_dir = base_dir / "raw-features-int-ext"
    out_dir.mkdir(parents=True, exist_ok=True)
    _remove_legacy_outputs(out_dir, "train_int_ext__*__*.parquet")

    pairs_path = descriptor_dir / "timebased_pairs_index.parquet"
    targets_long_path = descriptor_dir / "timebased_targets_long.parquet"
    _require_exists(pairs_path, "timebased_pairs_index")
    _require_exists(targets_long_path, "timebased_targets_long")

    pairs = pd.read_parquet(pairs_path)
    targets_long = pd.read_parquet(targets_long_path)
    split_map: pd.DataFrame | None = None
    if split_map_path is not None:
        _require_exists(split_map_path, "timebased_patient_split_map")
        split_map = pd.read_csv(split_map_path, na_values=["", " "])
        if ID_COL not in split_map.columns:
            raise ValueError(f"split map missing {ID_COL}: {split_map_path}")
        if "eval_split" not in split_map.columns:
            raise ValueError(f"split map missing eval_split: {split_map_path}")
    full = _standardize_covariate_names(_build_full_raw_table(raw))

    clinical_feature_cols = [c for c in _clinical_feature_cols(raw) if c in full.columns]
    meta_feature_cols = [c for c in _metagenome_feature_cols(raw) if c in full.columns]
    secr_feature_cols = [c for c in _secretome_feature_cols(raw) if c in full.columns]

    full_lookup_cols = [
        c
        for c in [
            SAMPLE_ID_COL,
            "cohort",
            "site_current",
            "sample_type_mode",
            "VisitNumber",
            VISIT_COL,
            "Timepoint",
            TIME_COL,
        ]
        if c in full.columns
    ]
    anchors = pairs.merge(
        full[full_lookup_cols],
        left_on="prev_sample_id",
        right_on=SAMPLE_ID_COL,
        how="left",
        validate="many_to_one",
    )
    for base_col in [ID_COL, "cohort", "site_current", "sample_type_mode"]:
        if base_col in anchors.columns:
            continue
        for candidate in [f"{base_col}_x", f"{base_col}_y"]:
            if candidate in anchors.columns:
                anchors[base_col] = anchors[candidate]
                break
    anchors = anchors.rename(
        columns={
            "VisitNumber": "visit_number_current",
            VISIT_COL: "visit_current",
            "Timepoint": "timepoint_current",
            TIME_COL: "prev_days_relative_to_eti_check",
        }
    )
    anchors = anchors[anchors["prev_sample_id"].astype(str).isin(set(full[SAMPLE_ID_COL].astype(str)))].copy()
    anchors["site_eval_group"] = [
        _site_eval_group(cohort, site)
        for cohort, site in zip(
            anchors.get("cohort", pd.Series(index=anchors.index)),
            anchors.get("site_current", pd.Series(index=anchors.index)),
        )
    ]
    anchors["hist__delta_days"] = pd.to_numeric(anchors["delta_days"], errors="coerce")
    anchors["hist__prev_days_since_eti"] = pd.to_numeric(anchors["prev_days_relative_to_eti"], errors="coerce")
    anchors["hist__days_since_baseline"] = (
        pd.to_numeric(anchors["prev_days_relative_to_eti"], errors="coerce")
        - pd.to_numeric(anchors.get("baseline_days_relative_to_eti"), errors="coerce")
    )
    if split_map is not None:
        anchors = anchors.merge(
            split_map[[ID_COL, "eval_split"]].drop_duplicates(subset=[ID_COL]),
            on=ID_COL,
            how="left",
            validate="many_to_one",
        )
        if anchors["eval_split"].isna().any():
            missing_patients = anchors.loc[anchors["eval_split"].isna(), ID_COL].astype(str).unique().tolist()
            raise ValueError(f"Missing eval_split assignments for patients: {missing_patients[:10]}")

    hist_meta_cols = [c for c in [SAMPLE_ID_COL, ID_COL, TIME_COL] if c in full.columns]
    clin_hist_source = full[hist_meta_cols + clinical_feature_cols].copy()
    meta_hist_source = full[hist_meta_cols + meta_feature_cols].copy()
    if secr_feature_cols:
        if "secr__panel_available" in full.columns:
            secr_hist_source = full[pd.to_numeric(full["secr__panel_available"], errors="coerce").fillna(0).gt(0)].copy()
        else:
            secr_hist_source = full[full[secr_feature_cols].notna().any(axis=1)].copy()
        secr_hist_source = secr_hist_source[hist_meta_cols + secr_feature_cols].copy()
    else:
        secr_hist_source = full[hist_meta_cols].copy()

    clin_hist_block = _build_history_block(
        anchors,
        clin_hist_source,
        feature_cols=clinical_feature_cols,
        prefix="clin",
        include_numeric_summaries=True,
    )
    meta_hist_block = _build_history_block(
        anchors,
        meta_hist_source,
        feature_cols=meta_feature_cols,
        prefix="meta",
        include_numeric_summaries=(history_mode == "full"),
    )
    secr_hist_block = _build_history_block(
        anchors,
        secr_hist_source,
        feature_cols=secr_feature_cols,
        prefix="secr",
        include_numeric_summaries=(history_mode == "full"),
    )

    common = anchors[
        [
            c
            for c in [
                "row_id",
                ID_COL,
                "cohort",
                "site_current",
                "sample_type_mode",
                "site_eval_group",
                "eval_split",
                "prev_sample_id",
                "next_sample_id",
                "prev_visit",
                "next_visit",
                "prev_timepoint",
                "next_timepoint",
                "prev_days_relative_to_eti",
                "next_days_relative_to_eti",
                "delta_days",
                "baseline_sample_id",
                "baseline_days_relative_to_eti",
                "n_obs_patient",
                "prev_obs_index",
                "hist__delta_days",
                "hist__prev_days_since_eti",
                "hist__days_since_baseline",
            ]
            if c in anchors.columns
        ]
    ].copy()

    for block in [clin_hist_block, meta_hist_block, secr_hist_block]:
        common = common.merge(block, on="row_id", how="left", validate="one_to_one")

    if include_current_omics:
        if meta_feature_cols:
            meta_current = full[[SAMPLE_ID_COL] + meta_feature_cols].copy()
            meta_current = meta_current.rename(columns={c: f"xcurr__{c}" for c in meta_feature_cols})
            common = common.merge(
                meta_current.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
                on="prev_sample_id",
                how="left",
                validate="many_to_one",
            )
        if secr_feature_cols:
            secr_current = full[[SAMPLE_ID_COL] + secr_feature_cols].copy()
            secr_current = secr_current.rename(columns={c: f"xcurr__{c}" for c in secr_feature_cols})
            common = common.merge(
                secr_current.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
                on="prev_sample_id",
                how="left",
                validate="many_to_one",
            )

    qc_rows: list[dict[str, object]] = []
    raw.metagenome_taxa_summary.to_csv(out_dir / "mg_taxa_union_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(out_dir / "mg_genus_union_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(out_dir / "secretome_detection_summary.csv", index=False)

    for target in targets:
        tg = targets_long[targets_long["target"].astype(str) == str(target)].copy()
        tg = tg[tg["has_y_prev"].astype(bool)].copy()
        out = common.merge(tg[["row_id", "y_prev", "y_next"]], on="row_id", how="inner", validate="one_to_one")
        out = out.rename(columns={"y_prev": "hist__y_prev", "y_next": "y"})

        if out.empty:
            continue

        out_path = out_dir / f"train_int_ext__{target}.parquet"
        out.to_parquet(out_path, index=False)
        qc_rows.append(
            {
                "target": target,
                "rows": int(len(out)),
                "patients": int(out[ID_COL].nunique()),
                "external_rows": int((out["site_eval_group"] == "external_2to5_hg").sum()),
                "external_patients": int(out.loc[out["site_eval_group"] == "external_2to5_hg", ID_COL].nunique()),
                "rows_with_secretome_history": int(pd.to_numeric(out.get("hist__n_obs__secr"), errors="coerce").fillna(0).gt(0).sum()),
                "feature_columns": int(len([c for c in out.columns if c != "y"])),
            }
        )

    pd.DataFrame(qc_rows).to_csv(out_dir / "raw_features_int_ext_qc_report.csv", index=False)
    pd.DataFrame(
        [
            {"metric": "history_mode", "value": history_mode},
            {"metric": "include_current_omics", "value": bool(include_current_omics)},
            {"metric": "has_split_map", "value": bool(split_map is not None)},
        ]
    ).to_csv(out_dir / "raw_features_int_ext_build_settings.csv", index=False)


def main() -> None:
    args = _parse_args()
    raw = _build_raw_modalities_union()
    requested_targets = [t for t in args.targets if t in set(TARGETS)]
    if not requested_targets:
        raise ValueError("No valid targets requested.")

    if args.subsetup in {"raw-features-simple", "all"}:
        build_raw_features_simple(args.base_dir, raw, requested_targets)
    if args.subsetup in {"raw-features-int-ext", "all"}:
        build_raw_features_int_ext(
            args.base_dir,
            args.descriptor_dir,
            raw,
            requested_targets,
            split_map_path=args.split_map,
            history_mode=str(args.history_mode),
            include_current_omics=bool(args.include_current_omics),
        )


if __name__ == "__main__":
    main()
