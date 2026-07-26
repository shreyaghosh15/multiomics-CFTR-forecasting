"""
Build time-based training tables (combined / combined_adjusted) per target.

Inputs (under data/processed/<version>/ by default):
- X_clinical_timebased.parquet
- mg_descriptors_per_sample.parquet
- secr_descriptors_per_sample__obs.parquet (or imputed)
- timebased_pairs_index.parquet
- timebased_targets_long.parquet

Outputs:
- train_time__<TARGET>__combined.parquet
- train_time__<TARGET>__combined_adjusted.parquet
- timebased_training_tables_qc_report.csv
- timebased_training_tables_manifest.json

Notes:
- Anchors each training row on prev_sample_id (predictor observation) and y_next (target).
- Keeps only rows with both metagenome and secretome descriptor rows present (all modalities included).
- Explicitly drops metagenome library-size QC features from training outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = "Setup-C-time"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"

CLINICAL_ADJUSTERS = ["Cohort", "Site", "SampleType"]
CLINICAL_BASE_FEATURES = ["Age", "Sex", "Days_RelativeTo_ETI"]
DROP_MG_FEATURES = {"meta__qc__LibrarySize", "meta__qc__log10_LibrarySize"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build time-based training tables per target.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--x-clinical", type=Path, default=None)
    p.add_argument("--x-metagenome", type=Path, default=None)
    p.add_argument("--x-secretome", type=Path, default=None, help="Descriptor table path (obs or imp).")
    p.add_argument("--pairs-index", type=Path, default=None)
    p.add_argument("--targets-long", type=Path, default=None)
    p.add_argument("--targets", nargs="*", default=TARGETS)
    p.add_argument("--allow-missing-y-prev", action="store_true", help="Allow rows without previous target value feature.")
    return p.parse_args()


def _processed_dir(version: str) -> Path:
    vn = version.strip().upper()
    if vn in {"LEGACY", "V0"}:
        return PROCESSED_ROOT
    return PROCESSED_ROOT / version


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}")


def _prefix_cols(df: pd.DataFrame, prefix: str, exclude: set[str]) -> pd.DataFrame:
    ren = {c: f"{prefix}{c}" for c in df.columns if c not in exclude}
    return df.rename(columns=ren)


def main() -> None:
    args = _parse_args()
    base = _processed_dir(args.version)
    base.mkdir(parents=True, exist_ok=True)

    x_clin_path = args.x_clinical or (base / "X_clinical_timebased.parquet")
    x_mg_path = args.x_metagenome or (base / "mg_descriptors_per_sample.parquet")
    x_secr_path = args.x_secretome or (base / "secr_descriptors_per_sample__obs.parquet")
    pairs_path = args.pairs_index or (base / "timebased_pairs_index.parquet")
    targets_long_path = args.targets_long or (base / "timebased_targets_long.parquet")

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

    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(x_mg, SAMPLE_ID_COL, "mg_descriptors")
    _unique_key_check(x_secr, SAMPLE_ID_COL, "secr_descriptors")
    _unique_key_check(pairs, "row_id", "timebased_pairs_index")

    req_pairs = {"row_id", ID_COL, "prev_sample_id", "next_sample_id", "delta_days", "split_group"}
    miss_pairs = req_pairs - set(pairs.columns)
    if miss_pairs:
        raise ValueError(f"timebased_pairs_index missing required columns: {sorted(miss_pairs)}")
    req_tlong = {"row_id", "target", "y_next", "y_prev", "has_y_prev"}
    miss_tlong = req_tlong - set(tlong.columns)
    if miss_tlong:
        raise ValueError(f"timebased_targets_long missing required columns: {sorted(miss_tlong)}")

    # Prepare feature subsets.
    clin_meta_cols = {SAMPLE_ID_COL, "ParticipantID", ID_COL, "Visit", "VisitNumber", "Timepoint", "Cohort", "Site", "SampleType"}
    clin_feature_cols = [c for c in x_clin.columns if c in CLINICAL_BASE_FEATURES or c.startswith("clin__")]
    clin_adjuster_cols = [c for c in CLINICAL_ADJUSTERS if c in x_clin.columns]
    if "Days_RelativeTo_ETI" in x_clin.columns and "Days_RelativeTo_ETI" not in clin_feature_cols:
        clin_feature_cols.append("Days_RelativeTo_ETI")
    if not clin_feature_cols:
        raise ValueError("No clinical feature columns found in X_clinical_timebased.")

    mg_feature_cols = [c for c in x_mg.columns if c.startswith("meta__") and c not in DROP_MG_FEATURES]
    secr_feature_cols = [c for c in x_secr.columns if c.startswith("secr__")]
    if not mg_feature_cols:
        raise ValueError("No metagenome descriptor feature columns found (after dropping library size features).")
    if not secr_feature_cols:
        raise ValueError("No secretome descriptor feature columns found.")

    # Join key-only tables to track modality availability without dropping rows.
    mg_keys = x_mg[[SAMPLE_ID_COL]].copy()
    mg_keys["has_mg_descriptor_row"] = True
    secr_keys = x_secr[[SAMPLE_ID_COL]].copy()
    secr_keys["has_secr_descriptor_row"] = True

    # Feature tables with prefixed columns to avoid collisions.
    x_clin_feat = x_clin[[SAMPLE_ID_COL] + sorted(set(clin_feature_cols + clin_adjuster_cols))].copy()
    x_clin_feat = _prefix_cols(x_clin_feat, "xprev__clin__", exclude={SAMPLE_ID_COL})

    x_mg_feat = x_mg[[SAMPLE_ID_COL] + mg_feature_cols].copy()
    x_mg_feat = _prefix_cols(x_mg_feat, "xprev__", exclude={SAMPLE_ID_COL})

    x_secr_feat = x_secr[[SAMPLE_ID_COL] + secr_feature_cols].copy()
    x_secr_feat = _prefix_cols(x_secr_feat, "xprev__", exclude={SAMPLE_ID_COL})

    qc_rows: list[dict] = []
    manifest: dict = {
        "paths": {
            "x_clinical": str(x_clin_path),
            "x_metagenome": str(x_mg_path),
            "x_secretome": str(x_secr_path),
            "pairs_index": str(pairs_path),
            "targets_long": str(targets_long_path),
        },
        "feature_columns": {
            "clinical_features": sorted(clin_feature_cols),
            "clinical_adjusters": sorted(clin_adjuster_cols),
            "metagenome_features": sorted(mg_feature_cols),
            "secretome_features": sorted(secr_feature_cols),
        },
    }

    targets = [t for t in args.targets if t in set(tlong["target"].astype(str))]
    if not targets:
        raise ValueError("No requested targets found in timebased_targets_long.")

    produced = []
    for target in targets:
        tg = tlong[tlong["target"].astype(str) == target].copy()
        if not args.allow_missing_y_prev:
            tg = tg[tg["has_y_prev"].astype(bool)].copy()

        qc_rows.append({"target": target, "metric": "target_rows_in_long", "value": int(len(tlong[tlong['target'].astype(str) == target]) )})
        qc_rows.append({"target": target, "metric": "target_rows_after_has_y_prev_filter", "value": int(len(tg))})
        if tg.empty:
            continue
        if tg["row_id"].duplicated().any():
            raise ValueError(f"Duplicate row_id for target {target} in targets_long after filtering.")

        df = tg.merge(pairs, on="row_id", how="inner", validate="one_to_one")
        if len(df) != len(tg):
            raise RuntimeError(f"Row loss joining target {target} to pairs index: {len(tg)} -> {len(df)}")
        qc_rows.append({"target": target, "metric": "rows_after_join_pairs", "value": int(len(df))})

        df = df.merge(mg_keys.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}), on="prev_sample_id", how="left")
        df = df.merge(secr_keys.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}), on="prev_sample_id", how="left")
        df["has_mg_descriptor_row"] = df["has_mg_descriptor_row"].fillna(False)
        df["has_secr_descriptor_row"] = df["has_secr_descriptor_row"].fillna(False)
        qc_rows.append({"target": target, "metric": "rows_missing_mg_descriptor_row", "value": int((~df['has_mg_descriptor_row']).sum())})
        qc_rows.append({"target": target, "metric": "rows_missing_secr_descriptor_row", "value": int((~df['has_secr_descriptor_row']).sum())})

        # Enforce all modalities present.
        before_modal = len(df)
        df = df[df["has_mg_descriptor_row"] & df["has_secr_descriptor_row"]].copy()
        qc_rows.append({"target": target, "metric": "rows_after_all_modalities_filter", "value": int(len(df))})
        if df.empty:
            continue

        # Join features from predictor (prev) sample.
        prev_key = df[["row_id", "prev_sample_id"]].drop_duplicates()
        clin_join = prev_key.merge(
            x_clin_feat.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
            on="prev_sample_id",
            how="left",
            validate="many_to_one",
        )
        mg_join = prev_key.merge(
            x_mg_feat.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
            on="prev_sample_id",
            how="left",
            validate="many_to_one",
        )
        secr_join = prev_key.merge(
            x_secr_feat.rename(columns={SAMPLE_ID_COL: "prev_sample_id"}),
            on="prev_sample_id",
            how="left",
            validate="many_to_one",
        )

        # Check join completeness.
        clin_missing = int(clin_join.drop(columns=["row_id", "prev_sample_id"]).isna().all(axis=1).sum())
        mg_missing = int(mg_join.drop(columns=["row_id", "prev_sample_id"]).isna().all(axis=1).sum())
        secr_missing = int(secr_join.drop(columns=["row_id", "prev_sample_id"]).isna().all(axis=1).sum())
        qc_rows.append({"target": target, "metric": "rows_all_clin_features_missing_after_join", "value": clin_missing})
        qc_rows.append({"target": target, "metric": "rows_all_mg_features_missing_after_join", "value": mg_missing})
        qc_rows.append({"target": target, "metric": "rows_all_secr_features_missing_after_join", "value": secr_missing})
        if clin_missing:
            raise RuntimeError(f"Clinical feature join failed for {clin_missing} rows in target {target}.")
        if mg_missing:
            raise RuntimeError(f"Metagenome feature join failed for {mg_missing} rows in target {target}.")
        if secr_missing:
            raise RuntimeError(f"Secretome feature join failed for {secr_missing} rows in target {target}.")

        # Assemble final row table.
        meta_cols = [
            "row_id",
            ID_COL,
            "cohort",
            "split_group",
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
        ]
        keep_meta = [c for c in meta_cols if c in df.columns]
        out = df[keep_meta + ["y_prev", "y_next"]].copy()
        out = out.rename(columns={"y_next": "y", "y_prev": "hist__y_prev"})
        out["hist__delta_days"] = pd.to_numeric(out["delta_days"], errors="coerce")
        out["hist__prev_days_since_eti"] = pd.to_numeric(out.get("prev_days_relative_to_eti"), errors="coerce")
        out["hist__next_days_since_eti"] = pd.to_numeric(out.get("next_days_relative_to_eti"), errors="coerce")

        out = out.merge(clin_join.drop(columns=["prev_sample_id"]), on="row_id", how="left", validate="one_to_one")
        out = out.merge(mg_join.drop(columns=["prev_sample_id"]), on="row_id", how="left", validate="one_to_one")
        out = out.merge(secr_join.drop(columns=["prev_sample_id"]), on="row_id", how="left", validate="one_to_one")

        # Build combined / combined_adjusted column lists.
        pref_clin_cols = [c for c in out.columns if c.startswith("xprev__clin__")]
        pref_mg_cols = [c for c in out.columns if c.startswith("xprev__meta__")]
        pref_secr_cols = [c for c in out.columns if c.startswith("xprev__secr__")]
        # Adjusters come from clinical prefixed names.
        pref_adjusters = [f"xprev__clin__{c}" for c in clin_adjuster_cols if f"xprev__clin__{c}" in out.columns]

        model_meta_cols = keep_meta + ["y", "hist__y_prev"]
        extra_hist_cols = [c for c in ["hist__delta_days", "hist__prev_days_since_eti", "hist__next_days_since_eti"] if c in out.columns]
        combined_feature_cols = sorted(set([c for c in pref_clin_cols if c not in pref_adjusters] + pref_mg_cols + pref_secr_cols + extra_hist_cols))
        combined_adjusted_feature_cols = sorted(set(combined_feature_cols + pref_adjusters))

        combined_cols = model_meta_cols + combined_feature_cols
        combined_adjusted_cols = model_meta_cols + combined_adjusted_feature_cols
        combined = out[combined_cols].copy()
        combined_adjusted = out[combined_adjusted_cols].copy()

        # No duplicate rows by row_id.
        if combined["row_id"].duplicated().any() or combined_adjusted["row_id"].duplicated().any():
            raise RuntimeError(f"Duplicate row_id in final training table for target {target}.")

        out_combined = base / f"train_time__{target}__combined.parquet"
        out_combined_adj = base / f"train_time__{target}__combined_adjusted.parquet"
        combined.to_parquet(out_combined, index=False)
        combined_adjusted.to_parquet(out_combined_adj, index=False)

        qc_rows.append({"target": target, "metric": "rows_final_combined", "value": int(len(combined))})
        qc_rows.append({"target": target, "metric": "rows_final_combined_adjusted", "value": int(len(combined_adjusted))})
        qc_rows.append({"target": target, "metric": "n_features_combined_excl_meta_target", "value": int(len([c for c in combined.columns if c not in model_meta_cols]))})
        qc_rows.append({"target": target, "metric": "n_features_combined_adjusted_excl_meta_target", "value": int(len([c for c in combined_adjusted.columns if c not in model_meta_cols]))})

        produced.append(
            {
                "target": target,
                "combined_path": str(out_combined),
                "combined_adjusted_path": str(out_combined_adj),
                "n_rows": int(len(combined)),
            }
        )

    if not produced:
        raise ValueError("No training tables were produced. Check modality overlap and target availability.")

    qc_df = pd.DataFrame(qc_rows)
    qc_path = base / "timebased_training_tables_qc_report.csv"
    qc_df.to_csv(qc_path, index=False)

    manifest["produced_tables"] = produced
    manifest["settings"] = {"allow_missing_y_prev": bool(args.allow_missing_y_prev)}
    manifest_path = base / "timebased_training_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[ok] wrote {qc_path}")
    print(f"[ok] wrote {manifest_path}")
    print(f"Produced targets: {[p['target'] for p in produced]}")


if __name__ == "__main__":
    main()
