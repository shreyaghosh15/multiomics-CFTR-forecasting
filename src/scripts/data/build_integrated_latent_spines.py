"""
Build cohort-aware integrated latent-factor spines (MOFA and/or MEFISTO) for Setup-C.

Key behavior:
- Keeps samples with any omics coverage (metagenome and/or secretome).
- Allows cohort-specific missing modalities (e.g., CF_2to5 metagenome-only rows).
- Runs MOFA and MEFISTO as separate latent sources (no "pick best" overwrite).
- Exports method-specific integrated spine files with prefixed latent columns.

Outputs (under results/EDA/Setup-C/integrated/tables by default):
- integrated_spine_samplewise_base.parquet
- integrated_spine_samplewise_<method>_k<n>_seed<seed>.parquet
- integrated_alignment_audit.csv
- integrated_latent_feature_audit.csv
- integrated_latent_runtime_audit.csv
- latent_scores_<method>_k<n>_seed<seed>.csv
- latent_loadings_<method>_k<n>_seed<seed>.csv
- latent_variance_<method>_k<n>_seed<seed>.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_handling.visualization.integrated_mofa_helpers import (
    align_view_to_spine,
    annotate_view_with_sample_meta,
    build_mofa_long,
    infer_age_group,
    run_mofa_family,
)


RESULTS_ROOT = PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "integrated"
TABLES_DIR_DEFAULT = RESULTS_ROOT / "tables"
DECISIONS_DIR_DEFAULT = RESULTS_ROOT / "decisions"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TIME_COL = "Days_RelativeTo_ETI"
TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build integrated MOFA/MEFISTO latent spines.")
    p.add_argument(
        "--x-clinical",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "X_clinical_timebased.parquet",
    )
    p.add_argument(
        "--clinical-targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "clinical_targets_timebased.parquet",
    )
    p.add_argument(
        "--mg-descriptors",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased-linear" / "mg_descriptors_per_sample.parquet",
    )
    p.add_argument(
        "--secr-descriptors",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-C-time" / "timebased-linear" / "secr_descriptors_per_sample__obs.parquet",
    )
    p.add_argument("--tables-dir", type=Path, default=TABLES_DIR_DEFAULT)
    p.add_argument("--decisions-dir", type=Path, default=DECISIONS_DIR_DEFAULT)
    p.add_argument("--methods", nargs="+", default=["mofa", "mefisto"], choices=["mofa", "mefisto"])
    p.add_argument("--n-factors", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--match-window-days", type=float, default=7.0)
    p.add_argument("--min-non-null", type=int, default=12)
    p.add_argument("--min-unique", type=int, default=2)
    p.add_argument("--mofa-iter", type=int, default=220)
    p.add_argument("--mefisto-iter", type=int, default=180)
    p.add_argument(
        "--skip-latent-fit",
        action="store_true",
        help="Build and audit the integrated spine only; skip MOFA/MEFISTO fitting.",
    )
    p.add_argument(
        "--require-any-primary-target",
        action="store_true",
        help="If set, keep only rows with at least one primary target (FEV1pp/LCI).",
    )
    return p.parse_args()


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}")


def _safe_project_relative(path: Path) -> str:
    p = path if path.is_absolute() else (Path.cwd() / path)
    p = p.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def _numeric_prefixed_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    cols: list[str] = []
    for col in df.columns:
        if not col.startswith(prefix):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def _build_clinical_spine(x_clin: pd.DataFrame, y_clin: pd.DataFrame) -> pd.DataFrame:
    keep_x = [c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, "VisitNumber", "Timepoint", "Cohort", TIME_COL, "Age"] if c in x_clin.columns]
    spine = x_clin[keep_x].drop_duplicates(subset=[SAMPLE_ID_COL]).copy()
    _unique_key_check(spine, SAMPLE_ID_COL, "X_clinical_timebased spine")

    y_keep = [c for c in [SAMPLE_ID_COL] + TARGETS if c in y_clin.columns]
    y_small = y_clin[y_keep].drop_duplicates(subset=[SAMPLE_ID_COL]).copy()
    _unique_key_check(y_small, SAMPLE_ID_COL, "clinical_targets_timebased")

    spine = spine.merge(y_small, on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    spine = spine.rename(
        columns={
            ID_COL: "CanonicalPatient",
            "Cohort": "CanonicalCohort",
            TIME_COL: "CanonicalDay",
        }
    )
    spine["AgeGroup"] = infer_age_group(spine.get("CanonicalCohort", pd.Series(index=spine.index, dtype=object)))
    spine["spine_row_id"] = np.arange(len(spine))
    return spine


def main() -> None:
    args = _parse_args()

    for path, label in [
        (args.x_clinical, "X_clinical_timebased"),
        (args.clinical_targets, "clinical_targets_timebased"),
        (args.mg_descriptors, "mg_descriptors_per_sample"),
        (args.secr_descriptors, "secr_descriptors_per_sample__obs"),
    ]:
        _require_exists(path, label)

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.decisions_dir.mkdir(parents=True, exist_ok=True)

    x_clin = pd.read_parquet(args.x_clinical)
    y_clin = pd.read_parquet(args.clinical_targets)
    mg = pd.read_parquet(args.mg_descriptors)
    secr = pd.read_parquet(args.secr_descriptors)

    _unique_key_check(x_clin, SAMPLE_ID_COL, "X_clinical_timebased")
    _unique_key_check(y_clin, SAMPLE_ID_COL, "clinical_targets_timebased")
    _unique_key_check(mg, SAMPLE_ID_COL, "mg_descriptors_per_sample")
    _unique_key_check(secr, SAMPLE_ID_COL, "secr_descriptors_per_sample__obs")

    spine = _build_clinical_spine(x_clin, y_clin)

    sample_meta = spine[
        [SAMPLE_ID_COL, "CanonicalPatient", "CanonicalDay", "CanonicalCohort", "AgeGroup"]
    ].drop_duplicates(subset=[SAMPLE_ID_COL]).copy()

    mg_features = _numeric_prefixed_cols(mg, "meta__")
    secr_features = _numeric_prefixed_cols(secr, "secr__")
    if not mg_features:
        raise ValueError("No numeric metagenome descriptor columns found (expected prefix 'meta__').")
    if not secr_features:
        raise ValueError("No numeric secretome descriptor columns found (expected prefix 'secr__').")

    mg_view = annotate_view_with_sample_meta(
        mg[[SAMPLE_ID_COL] + mg_features].copy(),
        sample_meta,
        patient_col=ID_COL,
        day_col=TIME_COL,
        cohort_col="Cohort",
    )
    secr_view = annotate_view_with_sample_meta(
        secr[[SAMPLE_ID_COL] + secr_features].copy(),
        sample_meta,
        patient_col=ID_COL,
        day_col=TIME_COL,
        cohort_col="Cohort",
    )

    mg_aligned = align_view_to_spine(spine, mg_view, mg_features, label="mg", tolerance_days=float(args.match_window_days))
    secr_aligned = align_view_to_spine(spine, secr_view, secr_features, label="secr", tolerance_days=float(args.match_window_days))

    integrated = spine.merge(mg_aligned, on="spine_row_id", how="left").merge(secr_aligned, on="spine_row_id", how="left")
    integrated["has_mg"] = integrated[mg_features].notna().any(axis=1)
    integrated["has_secr"] = integrated[secr_features].notna().any(axis=1)
    integrated["has_any_omics"] = integrated["has_mg"] | integrated["has_secr"]
    primary_targets = [t for t in ["FEV1pp", "LCI"] if t in integrated.columns]
    integrated["has_primary_target"] = integrated[primary_targets].notna().any(axis=1) if primary_targets else False

    integrated = integrated.loc[integrated["has_any_omics"]].copy()
    if args.require_any_primary_target:
        integrated = integrated.loc[integrated["has_primary_target"]].copy()
    if integrated.empty:
        raise ValueError("Integrated spine is empty after applying omics/target filters.")

    alignment_audit = pd.DataFrame(
        [
            {"metric": "spine_rows_after_omics_filter", "value": int(len(integrated))},
            {"metric": "spine_patients_after_omics_filter", "value": int(integrated["CanonicalPatient"].nunique())},
            {"metric": "rows_with_metagenome", "value": int(integrated["has_mg"].sum())},
            {"metric": "rows_with_secretome", "value": int(integrated["has_secr"].sum())},
            {"metric": "rows_with_primary_target", "value": int(integrated["has_primary_target"].sum())},
            {"metric": "rows_without_secretome_but_with_metagenome", "value": int(((integrated["has_mg"]) & (~integrated["has_secr"])).sum())},
            {"metric": "match_window_days", "value": float(args.match_window_days)},
            {"metric": "require_any_primary_target", "value": int(bool(args.require_any_primary_target))},
        ]
    )
    alignment_audit.to_csv(args.tables_dir / "integrated_alignment_audit.csv", index=False)
    integrated.to_parquet(args.tables_dir / "integrated_spine_samplewise_base.parquet", index=False)

    latent_meta = integrated[
        ["spine_row_id", SAMPLE_ID_COL, "CanonicalPatient", "AgeGroup", "CanonicalCohort", "CanonicalDay"]
    ].copy()
    latent_meta["latent_sample"] = latent_meta["spine_row_id"].map(lambda x: f"spine_{int(x)}")
    latent_meta["latent_group"] = (
        latent_meta["CanonicalCohort"]
        .astype(str)
        .mask(latent_meta["CanonicalCohort"].isna(), "unknown")
    )

    bio_matrix = pd.concat(
        [latent_meta.reset_index(drop=True), integrated[mg_features + secr_features].reset_index(drop=True)],
        axis=1,
    )

    audit_rows: list[dict] = []
    for feat in mg_features + secr_features:
        vals = pd.to_numeric(bio_matrix[feat], errors="coerce")
        audit_rows.append(
            {
                "feature": feat,
                "view": "metagenome" if feat in mg_features else "secretome",
                "n_non_null": int(vals.notna().sum()),
                "n_unique_non_null": int(vals.dropna().nunique()),
                "keep_for_latent_model": bool(vals.notna().sum() >= int(args.min_non_null) and vals.dropna().nunique() >= int(args.min_unique)),
            }
        )
    latent_feature_audit = pd.DataFrame(audit_rows)
    latent_feature_audit.to_csv(args.tables_dir / "integrated_latent_feature_audit.csv", index=False)

    mg_keep = latent_feature_audit.loc[
        latent_feature_audit["view"].eq("metagenome") & latent_feature_audit["keep_for_latent_model"],
        "feature",
    ].tolist()
    secr_keep = latent_feature_audit.loc[
        latent_feature_audit["view"].eq("secretome") & latent_feature_audit["keep_for_latent_model"],
        "feature",
    ].tolist()
    if not mg_keep and not secr_keep:
        raise ValueError("No features passed latent-model filters.")

    latent_long = build_mofa_long(
        bio_matrix,
        {"metagenome": mg_keep, "secretome": secr_keep},
        group_col="latent_group",
    )
    if latent_long.empty:
        raise ValueError("Latent input long table is empty after filtering and missing-value handling.")

    if args.skip_latent_fit:
        print("[ok] skip-latent-fit enabled: integrated spine and audits were written; no latent model fitting executed.")
        return

    runtime_rows: list[dict] = []
    for method in args.methods:
        try:
            scores, loadings, variance = run_mofa_family(
                latent_long,
                latent_meta,
                n_factors=int(args.n_factors),
                method=method,
                random_state=int(args.seed),
                mofa_iter=int(args.mofa_iter),
                mefisto_iter=int(args.mefisto_iter),
            )
        except ModuleNotFoundError as exc:
            if "mofapy2" in str(exc):
                raise ModuleNotFoundError(
                    "mofapy2 is required for MOFA/MEFISTO fitting. "
                    "Install it in the active environment or rerun with --skip-latent-fit for audit-only mode."
                ) from exc
            raise
        factor_cols = [c for c in scores.columns if c.startswith("Factor_")]
        if len(factor_cols) != int(args.n_factors):
            raise RuntimeError(
                f"{method}: expected {args.n_factors} factors, got {len(factor_cols)} ({factor_cols})"
            )
        rename_map = {
            col: f"latent__{method}__k{int(args.n_factors)}__seed{int(args.seed)}__{col}"
            for col in factor_cols
        }
        factors = scores[["spine_row_id"] + factor_cols].rename(columns=rename_map)
        integrated_method = integrated.merge(factors, on="spine_row_id", how="left", validate="one_to_one")

        stem = f"{method}_k{int(args.n_factors)}_seed{int(args.seed)}"
        integrated_method.to_parquet(
            args.tables_dir / f"integrated_spine_samplewise_{stem}.parquet",
            index=False,
        )
        scores.to_csv(args.tables_dir / f"latent_scores_{stem}.csv", index=False)
        loadings.to_csv(args.tables_dir / f"latent_loadings_{stem}.csv", index=False)
        variance.to_csv(args.tables_dir / f"latent_variance_{stem}.csv", index=False)

        runtime_rows.append(
            {
                "method": method,
                "n_factors": int(args.n_factors),
                "seed": int(args.seed),
                "rows_input": int(len(latent_meta)),
                "patients_input": int(latent_meta["CanonicalPatient"].nunique()),
                "mg_features_used": int(len(mg_keep)),
                "secr_features_used": int(len(secr_keep)),
                "rows_missing_secretome": int((~integrated["has_secr"]).sum()),
                "output_path": _safe_project_relative(args.tables_dir / f"integrated_spine_samplewise_{stem}.parquet"),
            }
        )

    runtime_df = pd.DataFrame(runtime_rows)
    runtime_df.to_csv(args.tables_dir / "integrated_latent_runtime_audit.csv", index=False)

    decision_payload = {
        "n_factors": int(args.n_factors),
        "seed": int(args.seed),
        "methods": list(args.methods),
        "min_non_null": int(args.min_non_null),
        "min_unique": int(args.min_unique),
        "match_window_days": float(args.match_window_days),
        "require_any_primary_target": bool(args.require_any_primary_target),
        "mg_features_used": mg_keep,
        "secr_features_used": secr_keep,
    }
    (args.decisions_dir / "integrated_latent_run_contract.json").write_text(
        json.dumps(decision_payload, indent=2),
        encoding="utf-8",
    )

    print(f"[ok] wrote {args.tables_dir / 'integrated_spine_samplewise_base.parquet'}")
    print(f"[ok] wrote {args.tables_dir / 'integrated_alignment_audit.csv'}")
    print(f"[ok] wrote {args.tables_dir / 'integrated_latent_feature_audit.csv'}")
    print(f"[ok] wrote {args.tables_dir / 'integrated_latent_runtime_audit.csv'}")


if __name__ == "__main__":
    main()
