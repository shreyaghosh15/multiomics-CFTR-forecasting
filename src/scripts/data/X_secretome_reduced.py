"""
Build reduced secretome descriptor features (per sample) for downstream modelling.

Descriptor-first design (no outcome-based feature selection):
- detection-rate + variability filtered marker panel
- optional global PCA summary axes (disabled by default for fold-safe training)
- optional composite indices from a JSON config

Inputs (defaults; override via CLI):
- data/processed/master_index.parquet
- data/interim/secretomics/secretome_log2_observed.csv
- data/interim/secretomics/secretome_log2_imputed.csv
- results/EDA/Setup-A/secretome/tables/q5_eligible_continuous_markers.csv (optional)

Outputs (under data/processed/<version>/; source-specific):
- secr_descriptors_per_sample__obs.parquet or __imp.parquet
- secr_qc_report__obs.csv or __imp.csv              (marker-level QC table)
- secr_marker_list__obs.json or __imp.json          (selection + join summary + settings)

Notes:
- One row per Sample_ID (no per-visit collapsing).
- Detection filtering is always computed from the observed table when available.
- EDA eligible markers are used by default as a conservative first-pass filter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-B") / "descriptor-features")

MASTER_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "master_index.parquet"
OBS_PATH = PROJECT_ROOT / "data" / "interim" / "secretomics" / "secretome_log2_observed.csv"
IMP_PATH = PROJECT_ROOT / "data" / "interim" / "secretomics" / "secretome_log2_imputed.csv"
EDA_ELIGIBLE_MARKERS_PATH = (
    PROJECT_ROOT / "results" / "EDA" / "Setup-A" / "secretome" / "tables" / "q5_eligible_continuous_markers.csv"
)
MODULE_SCORES_PATH = PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "secretomic" / "tables" / "q22_module_scores_samplewise.csv"
COMPOSITE_SCORES_PATH = (
    PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "secretomic" / "tables" / "q22_composite_inflammation_score.csv"
)

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"

KNOWN_META_COLS = {
    SAMPLE_ID_COL,
    ID_COL,
    VISIT_COL,
    "AgeGroup",
    "SampleType",
    "LabID",
    "PathogenStatus",
    "Cohort",
    "Cohort_source",
    "is_duplicate",
    "dup_group_id",
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build reduced secretome descriptors per sample.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Output version subfolder under data/processed")
    p.add_argument("--master-index", type=Path, default=MASTER_INDEX_PATH)
    p.add_argument("--observed", type=Path, default=OBS_PATH)
    p.add_argument("--imputed", type=Path, default=IMP_PATH)
    p.add_argument(
        "--source",
        choices=["observed", "imputed"],
        default="observed",
        help="Which table supplies the marker values for output descriptors",
    )
    p.add_argument(
        "--eligible-markers",
        type=Path,
        default=EDA_ELIGIBLE_MARKERS_PATH,
        help="Optional EDA-derived marker allowlist CSV with column 'marker'",
    )
    p.add_argument("--no-use-eda-eligible", action="store_true", help="Disable EDA eligible marker prefilter")
    p.add_argument("--detection-threshold", type=float, default=0.60)
    p.add_argument(
        "--detection-mode",
        choices=["notna", "gt0"],
        default="notna",
        help="How to define detection from observed log2 values (default: notna)",
    )
    p.add_argument("--iqr-threshold", type=float, default=0.0)
    p.add_argument("--std-threshold", type=float, default=0.0)
    p.add_argument("--max-markers", type=int, default=20, help="Cap kept raw markers (0 = no cap).")
    p.add_argument("--winsorize-quantile", type=float, default=0.0, help="Optional per-marker winsorization, e.g. 0.01")
    p.add_argument("--pca-min-markers", type=int, default=15)
    p.add_argument("--pca-components", type=int, default=2)
    p.add_argument(
        "--include-global-pca-features",
        action="store_true",
        help="Export globally fit PCA summary features (off by default to avoid fold leakage)",
    )
    p.add_argument("--module-scores", type=Path, default=MODULE_SCORES_PATH, help="Optional Setup-C secretome module score CSV")
    p.add_argument(
        "--composite-scores",
        type=Path,
        default=COMPOSITE_SCORES_PATH,
        help="Optional Setup-C secretome samplewise composite score CSV",
    )
    p.add_argument("--composite-config", type=Path, default=None, help="Optional JSON: {'composites': {'name': [markers...]}}")
    p.add_argument("--min-overlap-rows", type=int, default=5)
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


def _detect_marker_cols(df: pd.DataFrame) -> list[str]:
    marker_cols: list[str] = []
    for c in df.columns:
        lc = c.lower()
        if c in KNOWN_META_COLS:
            continue
        if lc.endswith(("_imputed", "_imputed_flag", "_flag", "_indicator")):
            continue
        if lc.startswith("calc_concnano_") or lc.endswith("_log2"):
            marker_cols.append(c)
    return marker_cols


def _marker_stem(colname: str) -> str:
    return colname[:-5] if str(colname).lower().endswith("_log2") else str(colname)


def _flag_col_for_stem(df: pd.DataFrame, stem: str) -> str | None:
    candidates = [
        f"{stem}_imputed_flag",
        f"{stem}_imputed",
        f"{stem}_flag",
        f"{stem}_indicator",
    ]
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def _load_marker_allowlist(path: Path | None, use_eda: bool) -> set[str] | None:
    if not use_eda or path is None or not path.exists():
        return None
    eligible = pd.read_csv(path, na_values=["", " "])
    if "marker" not in eligible.columns:
        raise ValueError(f"Expected column 'marker' in eligible marker file: {path}")
    markers = set(eligible["marker"].dropna().astype(str).str.strip())
    return markers if markers else None


def _read_secretome_table(path: Path, label: str) -> pd.DataFrame:
    _require_exists(path, label)
    df = pd.read_csv(path, na_values=["", " "])
    _unique_key_check(df, SAMPLE_ID_COL, label)
    required = {SAMPLE_ID_COL, ID_COL, VISIT_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {sorted(missing)}")
    return df


def _winsorize(df: pd.DataFrame, q: float) -> pd.DataFrame:
    if q <= 0:
        return df.copy()
    if not (0.0 < q < 0.5):
        raise ValueError("--winsorize-quantile must be in [0, 0.5).")
    out = df.copy()
    for c in out.columns:
        s = pd.to_numeric(out[c], errors="coerce")
        lo = s.quantile(q)
        hi = s.quantile(1 - q)
        out[c] = s.clip(lower=lo, upper=hi)
    return out


def _series_iqr(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return float("nan")
    return float(s.quantile(0.75) - s.quantile(0.25))


def _load_composites(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    _require_exists(path, "composite config")
    data = json.loads(path.read_text(encoding="utf-8"))
    comps = data.get("composites", {})
    if not isinstance(comps, dict):
        raise ValueError("Composite config must contain object field 'composites'")
    out: dict[str, list[str]] = {}
    for k, v in comps.items():
        if isinstance(v, list):
            out[str(k)] = [str(x) for x in v]
    return out


def _load_optional_samplewise_scores(path: Path | None, label: str, value_cols: list[str]) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    df = pd.read_csv(path, na_values=["", " "])
    if SAMPLE_ID_COL not in df.columns:
        raise ValueError(f"{label} missing required column '{SAMPLE_ID_COL}'")
    keep = [SAMPLE_ID_COL] + [c for c in value_cols if c in df.columns]
    if len(keep) <= 1:
        return None
    out = df[keep].drop_duplicates(subset=[SAMPLE_ID_COL]).copy()
    _unique_key_check(out, SAMPLE_ID_COL, label)
    return out


def _detected_mask(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "notna":
        return df.notna()
    if mode == "gt0":
        return df.notna() & (df > 0)
    raise ValueError(f"Unsupported detection mode: {mode}")


def _normalize_pseudonym(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.upper()
    # Normalize embedded numeric chunks so KP01 and KP1 compare equal.
    return s.str.replace(r"(\D)0+(\d)", r"\1\2", regex=True)


def _check_master_source_mismatches(master: pd.DataFrame, src: pd.DataFrame, label: str) -> dict[str, int]:
    stats: dict[str, int] = {}
    for col in [ID_COL, VISIT_COL]:
        if col not in src.columns:
            stats[f"{label}_{col}_mismatch_nonnull"] = 0
            continue
        m = master[[SAMPLE_ID_COL, col]].merge(src[[SAMPLE_ID_COL, col]], on=SAMPLE_ID_COL, how="inner", suffixes=("_master", "_src"))
        both = m[f"{col}_master"].notna() & m[f"{col}_src"].notna()
        left = m.loc[both, f"{col}_master"]
        right = m.loc[both, f"{col}_src"]
        if col == ID_COL:
            left = _normalize_pseudonym(left)
            right = _normalize_pseudonym(right)
        else:
            left = left.astype(str).str.strip().str.upper()
            right = right.astype(str).str.strip().str.upper()
        mismatch = int((left != right).sum())
        stats[f"{label}_{col}_mismatch_nonnull"] = mismatch
    return stats


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    _require_exists(args.master_index, "master_index")
    obs = _read_secretome_table(args.observed, "secretome observed")
    src = obs if args.source == "observed" else _read_secretome_table(args.imputed, "secretome imputed")

    master = pd.read_parquet(args.master_index)
    _unique_key_check(master, SAMPLE_ID_COL, "master_index")
    need_master = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "has_secr"}
    missing_master = need_master - set(master.columns)
    if missing_master:
        raise ValueError(f"master_index missing required columns: {sorted(missing_master)}")
    master = master[master["has_secr"].astype(bool)].copy()

    join_summary: list[dict] = []
    join_summary.append({"metric": "master_has_secr_rows", "value": int(len(master))})
    join_summary.append({"metric": "master_has_secr_unique_samples", "value": int(master[SAMPLE_ID_COL].nunique())})
    join_summary.append({"metric": "observed_rows", "value": int(len(obs))})
    join_summary.append({"metric": f"{args.source}_rows", "value": int(len(src))})

    obs_only = sorted(set(obs[SAMPLE_ID_COL].astype(str)) - set(master[SAMPLE_ID_COL].astype(str)))
    master_missing_obs = sorted(set(master[SAMPLE_ID_COL].astype(str)) - set(obs[SAMPLE_ID_COL].astype(str)))
    join_summary.append({"metric": "observed_samples_not_in_master", "value": int(len(obs_only))})
    join_summary.append({"metric": "master_samples_missing_observed", "value": int(len(master_missing_obs))})

    src_only = sorted(set(src[SAMPLE_ID_COL].astype(str)) - set(master[SAMPLE_ID_COL].astype(str)))
    master_missing_src = sorted(set(master[SAMPLE_ID_COL].astype(str)) - set(src[SAMPLE_ID_COL].astype(str)))
    join_summary.append({"metric": f"{args.source}_samples_not_in_master", "value": int(len(src_only))})
    join_summary.append({"metric": f"master_samples_missing_{args.source}", "value": int(len(master_missing_src))})

    overlap_ids = (
        set(master[SAMPLE_ID_COL].astype(str))
        & set(obs[SAMPLE_ID_COL].astype(str))
        & set(src[SAMPLE_ID_COL].astype(str))
    )
    join_summary.append({"metric": "rows_in_master_obs_source_intersection", "value": int(len(overlap_ids))})
    if len(overlap_ids) < args.min_overlap_rows:
        raise ValueError(f"Only {len(overlap_ids)} overlapping secretome samples across master/obs/{args.source}; aborting")

    master = master[master[SAMPLE_ID_COL].astype(str).isin(overlap_ids)].copy()
    src = src[src[SAMPLE_ID_COL].astype(str).isin(overlap_ids)].copy()
    obs = obs[obs[SAMPLE_ID_COL].astype(str).isin(overlap_ids)].copy()

    mismatch_stats = {}
    mismatch_stats.update(_check_master_source_mismatches(master, obs, "observed"))
    mismatch_stats.update(_check_master_source_mismatches(master, src, args.source))
    for k, v in mismatch_stats.items():
        join_summary.append({"metric": k, "value": int(v)})
    bad = {k: v for k, v in mismatch_stats.items() if v > 0}
    if bad:
        raise ValueError(f"Found master/source ID or Visit mismatches by Sample_ID: {bad}")

    marker_cols_obs = _detect_marker_cols(obs)
    marker_cols_src = _detect_marker_cols(src)
    if not marker_cols_obs:
        raise ValueError("No marker columns detected in observed secretome table")
    if not marker_cols_src:
        raise ValueError(f"No marker columns detected in {args.source} secretome table")

    stem_to_obs = {_marker_stem(c): c for c in marker_cols_obs}
    stem_to_src = {_marker_stem(c): c for c in marker_cols_src}
    common_stems = sorted(set(stem_to_obs).intersection(stem_to_src))
    if not common_stems:
        raise ValueError("No overlapping marker stems between observed and source secretome tables")
    join_summary.append({"metric": "n_marker_cols_observed", "value": int(len(marker_cols_obs))})
    join_summary.append({"metric": f"n_marker_cols_{args.source}", "value": int(len(marker_cols_src))})
    join_summary.append({"metric": "n_marker_stems_overlap_obs_source", "value": int(len(common_stems))})

    # Align by Sample_ID using master as anchor and preserve one row per sample.
    base_meta = master[[c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, "SampleType"] if c in master.columns]].copy()
    src_meta_cols = [c for c in src.columns if c in {"Cohort", "AgeGroup", "SampleType", "PathogenStatus", "LabID"}]
    src_meta = src[[SAMPLE_ID_COL] + [c for c in src_meta_cols if c != SAMPLE_ID_COL]].copy()
    if src_meta_cols:
        pre = len(base_meta)
        base_meta = base_meta.merge(src_meta, on=SAMPLE_ID_COL, how="left", suffixes=("", "_src"))
        if len(base_meta) != pre:
            raise RuntimeError("Row count changed after secretome metadata left join")
        if "SampleType_src" in base_meta.columns:
            base_meta["SampleType"] = base_meta["SampleType"].fillna(base_meta["SampleType_src"])
            base_meta = base_meta.drop(columns=["SampleType_src"])

    base_meta = base_meta.drop_duplicates(subset=[SAMPLE_ID_COL]).copy()
    _unique_key_check(base_meta, SAMPLE_ID_COL, "aligned base_meta")
    base_meta = base_meta.set_index(SAMPLE_ID_COL)

    obs_idx = obs.set_index(SAMPLE_ID_COL)
    src_idx = src.set_index(SAMPLE_ID_COL)
    # Order all tables by master to keep deterministic row order.
    ordered_ids = base_meta.index.astype(str).tolist()
    base_meta.index = base_meta.index.astype(str)
    obs_idx.index = obs_idx.index.astype(str)
    src_idx.index = src_idx.index.astype(str)
    obs_idx = obs_idx.loc[ordered_ids]
    src_idx = src_idx.loc[ordered_ids]

    allowlist = _load_marker_allowlist(args.eligible_markers, use_eda=not args.no_use_eda_eligible)

    source_vals_raw = pd.DataFrame(
        {stem: pd.to_numeric(src_idx[stem_to_src[stem]], errors="coerce") for stem in common_stems},
        index=ordered_ids,
    )
    observed_vals = pd.DataFrame(
        {stem: pd.to_numeric(obs_idx[stem_to_obs[stem]], errors="coerce") for stem in common_stems},
        index=ordered_ids,
    )
    source_vals = _winsorize(source_vals_raw, args.winsorize_quantile)

    # Detection is always derived from observed values, with configurable rule.
    detected_obs = _detected_mask(observed_vals, args.detection_mode)
    det_rate = detected_obs.mean(axis=0)
    nonmissing_obs = observed_vals.notna().mean(axis=0)
    iqr_vals = source_vals.apply(_series_iqr, axis=0)
    std_vals = source_vals.std(axis=0, ddof=0)

    marker_stats = pd.DataFrame(
        {
            "marker": common_stems,
            "source_column": [stem_to_src[s] for s in common_stems],
            "observed_column": [stem_to_obs[s] for s in common_stems],
            "in_eda_eligible_allowlist": [True if (allowlist is None or s in allowlist) else False for s in common_stems],
            "obs_detection_rate": [float(det_rate.get(s, np.nan)) for s in common_stems],
            "obs_nonmissing_rate": [float(nonmissing_obs.get(s, np.nan)) for s in common_stems],
            "source_iqr": [float(iqr_vals.get(s, np.nan)) for s in common_stems],
            "source_std": [float(std_vals.get(s, np.nan)) for s in common_stems],
        }
    )
    marker_stats["pass_allowlist"] = marker_stats["in_eda_eligible_allowlist"].astype(bool)
    marker_stats["pass_detection"] = marker_stats["obs_detection_rate"] >= float(args.detection_threshold)
    marker_stats["pass_variability"] = (marker_stats["source_iqr"] > float(args.iqr_threshold)) | (
        marker_stats["source_std"] > float(args.std_threshold)
    )
    marker_stats["keep_pre_cap"] = (
        marker_stats["pass_allowlist"] & marker_stats["pass_detection"] & marker_stats["pass_variability"]
    )
    marker_stats["rank_iqr_desc"] = marker_stats["source_iqr"].rank(method="first", ascending=False)

    keep_df = marker_stats[marker_stats["keep_pre_cap"]].copy().sort_values(["source_iqr", "source_std"], ascending=[False, False])
    if args.max_markers > 0 and len(keep_df) > args.max_markers:
        keep_df = keep_df.head(args.max_markers).copy()
    kept_markers = keep_df["marker"].tolist()
    if not kept_markers:
        raise ValueError(
            "No secretome markers passed filtering. Check thresholds or disable EDA marker prefilter with --no-use-eda-eligible"
        )
    marker_stats["keep_final"] = marker_stats["marker"].isin(kept_markers)

    def _drop_reason(row: pd.Series) -> str:
        if bool(row["keep_final"]):
            return ""
        reasons = []
        if not bool(row["pass_allowlist"]):
            reasons.append("not_in_allowlist")
        if not bool(row["pass_detection"]):
            reasons.append("low_detection")
        if not bool(row["pass_variability"]):
            reasons.append("low_variability")
        if bool(row["keep_pre_cap"]) and not bool(row["keep_final"]):
            reasons.append("trimmed_by_max_markers")
        return "|".join(reasons)

    marker_stats["drop_reason"] = marker_stats.apply(_drop_reason, axis=1)
    marker_stats = marker_stats.sort_values(["keep_final", "source_iqr", "obs_detection_rate", "marker"], ascending=[False, False, False, True]).reset_index(drop=True)

    module_scores = _load_optional_samplewise_scores(
        args.module_scores,
        "secretome module scores",
        ["protein_module_1_score", "protein_module_2_score", "protein_module_3_score"],
    )
    composite_scores = _load_optional_samplewise_scores(
        args.composite_scores,
        "secretome composite scores",
        ["CompositeInflammationScore"],
    )

    # Assemble final descriptor table.
    descriptor = base_meta.copy()
    descriptor["secr__panel_available"] = observed_vals.notna().any(axis=1).astype(float).reindex(descriptor.index)
    for stem in kept_markers:
        descriptor[f"secr__{stem}_log2"] = source_vals[stem].reindex(descriptor.index)
        if args.source == "imputed":
            flag_col = _flag_col_for_stem(src_idx, stem)
            if flag_col is not None:
                descriptor[f"secr__{stem}_imputed_flag"] = pd.to_numeric(src_idx[flag_col], errors="coerce").reindex(descriptor.index)

    module_meta: dict[str, list[str]] = {}
    if module_scores is not None:
        module_scores = module_scores.set_index(SAMPLE_ID_COL).reindex(descriptor.index)
        for col in [c for c in module_scores.columns if c != SAMPLE_ID_COL]:
            descriptor[f"secr__module__{col}"] = pd.to_numeric(module_scores[col], errors="coerce")
        module_meta["samplewise_module_scores"] = [c for c in module_scores.columns if c != SAMPLE_ID_COL]

    external_composite_meta: dict[str, list[str]] = {}
    if composite_scores is not None:
        composite_scores = composite_scores.set_index(SAMPLE_ID_COL).reindex(descriptor.index)
        for col in [c for c in composite_scores.columns if c != SAMPLE_ID_COL]:
            descriptor[f"secr__comp__{col}"] = pd.to_numeric(composite_scores[col], errors="coerce")
        external_composite_meta["samplewise_composites"] = [c for c in composite_scores.columns if c != SAMPLE_ID_COL]

    # Optional PCA summary axes on kept raw markers.
    pca_info = {"enabled": False}
    pca_cols: list[str] = []
    if args.include_global_pca_features and len(kept_markers) >= int(args.pca_min_markers):
        pca_input = source_vals[kept_markers].copy()
        # Median impute for PCA only.
        pca_input = pca_input.fillna(pca_input.median(axis=0, skipna=True))
        # Drop any columns that remain all-NaN after median impute.
        pca_input = pca_input.loc[:, pca_input.notna().any(axis=0)]
        # Z-score for PCA across markers.
        means = pca_input.mean(axis=0)
        stds = pca_input.std(axis=0, ddof=0).replace(0, np.nan)
        pca_z = (pca_input - means) / stds
        pca_z = pca_z.fillna(0.0)
        n_comp = min(int(args.pca_components), pca_z.shape[0], pca_z.shape[1])
        if n_comp >= 1:
            pca = PCA(n_components=n_comp, random_state=42)
            pca_scores = pca.fit_transform(pca_z.to_numpy(dtype=float))
            pca_cols = [f"secr__pc__PC{i+1}" for i in range(n_comp)]
            pca_df = pd.DataFrame(pca_scores, index=pca_z.index.astype(str), columns=pca_cols)
            descriptor = descriptor.join(pca_df[pca_cols], how="left")
            pca_info = {
                "enabled": True,
                "n_components": int(n_comp),
                "n_markers_input": int(pca_z.shape[1]),
                "markers_input": pca_z.columns.tolist(),
                "explained_variance_ratio": {f"PC{i+1}": float(v) for i, v in enumerate(pca.explained_variance_ratio_)},
                "median_imputed_for_pca_only": True,
            }
    elif not args.include_global_pca_features:
        pca_info = {
            "enabled": False,
            "reason": "Global secretome PCA features were disabled to keep exported descriptors fold-safe",
        }

    # Optional composite indices (mean z-score across listed markers; skips missing markers).
    composites_cfg = _load_composites(args.composite_config)
    composite_meta: dict[str, dict] = {}
    if composites_cfg:
        kept_df = source_vals[kept_markers].copy()
        z_means = kept_df.mean(axis=0)
        z_stds = kept_df.std(axis=0, ddof=0).replace(0, np.nan)
        z = (kept_df - z_means) / z_stds
        for name, requested in composites_cfg.items():
            requested_stems = [_marker_stem(x) if str(x).lower().startswith("calc_concnano_") or str(x).lower().endswith("_log2") else str(x) for x in requested]
            use = [m for m in requested_stems if m in z.columns]
            if not use:
                composite_meta[name] = {"requested": requested_stems, "used": []}
                continue
            descriptor[f"secr__comp__{name}"] = z[use].mean(axis=1, skipna=True).reindex(descriptor.index)
            composite_meta[name] = {"requested": requested_stems, "used": use}

    descriptor = descriptor.reset_index().rename(columns={"index": SAMPLE_ID_COL})
    if descriptor[SAMPLE_ID_COL].duplicated().any():
        raise RuntimeError("Final secretome descriptor table has duplicate Sample_ID rows.")

    # Output paths (source-specific to avoid overwriting).
    suffix = "obs" if args.source == "observed" else "imp"
    out_parquet = out_dir / f"secr_descriptors_per_sample__{suffix}.parquet"
    out_qc = out_dir / f"secr_qc_report__{suffix}.csv"
    out_json = out_dir / f"secr_marker_list__{suffix}.json"

    descriptor.to_parquet(out_parquet, index=False)
    marker_stats.to_csv(out_qc, index=False)

    payload = {
        "source": args.source,
        "settings": {
            "detection_threshold": float(args.detection_threshold),
            "detection_mode": str(args.detection_mode),
            "iqr_threshold": float(args.iqr_threshold),
            "std_threshold": float(args.std_threshold),
            "max_markers": int(args.max_markers),
            "winsorize_quantile": float(args.winsorize_quantile),
            "include_global_pca_features": bool(args.include_global_pca_features),
            "use_eda_eligible": bool(not args.no_use_eda_eligible),
            "eligible_markers_path": str(args.eligible_markers) if args.eligible_markers else None,
        },
        "join_summary": join_summary,
        "n_output_rows": int(len(descriptor)),
        "n_output_unique_samples": int(descriptor[SAMPLE_ID_COL].nunique()),
        "metadata_columns": [c for c in descriptor.columns if c in {SAMPLE_ID_COL, ID_COL, VISIT_COL, "SampleType", "AgeGroup", "Cohort", "PathogenStatus", "LabID"}],
        "kept_markers": kept_markers,
        "n_kept_markers": int(len(kept_markers)),
        "panel_available_feature": "secr__panel_available",
        "pca": pca_info,
        "module_scores": module_meta,
        "composites": composite_meta,
        "external_composites": external_composite_meta,
        "kept_detection_summary": (
            marker_stats.loc[marker_stats["keep_final"], ["marker", "obs_detection_rate", "source_iqr", "source_std"]]
            .sort_values("marker")
            .to_dict(orient="records")
        ),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Done!! wrote {out_parquet}")
    print(f"Done!! wrote {out_qc}")
    print(f"Done!! wrote {out_json}")
    print(
        f"Rows: {len(descriptor)} | Unique Sample_ID: {descriptor[SAMPLE_ID_COL].nunique()} | "
        f"Kept raw markers: {len(kept_markers)} | PCA cols: {len(pca_cols)}"
    )


if __name__ == "__main__":
    main()
