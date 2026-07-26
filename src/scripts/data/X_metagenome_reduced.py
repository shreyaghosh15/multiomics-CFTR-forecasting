"""
Build reduced metagenome descriptor features (per sample) for downstream modelling.

Descriptor-first design (no outcome-based feature selection):
- depth / alpha diversity / dominance
- curated group fractions (pathogen / oral-anaerobe / subgroup fractions)
- optional global ordination features (CLR-PCA / dysbiosis; disabled by default for fold-safe training)
- optional signature taxa (disabled by default)

Inputs (defaults; override via CLI):
- data/processed/master_index.parquet
- data/interim/microbiome/cf_mg_wide_counts.csv
- data/interim/microbiome/cf_mg_wide_rel.csv

Outputs (under data/processed/<version>/):
- mg_descriptors_per_sample.parquet
- mg_descriptor_qc_report.csv
- mg_taxa_lists.json
- mg_centroid_definition.json

Notes:
- One row per Sample_ID (no per-visit collapsing).
- Designed to preserve metadata needed later for time-based row construction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-B") / "descriptor-features")

MASTER_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "master_index.parquet"
COUNTS_PATH = PROJECT_ROOT / "data" / "interim" / "microbiome" / "cf_mg_wide_counts.csv"
REL_PATH = PROJECT_ROOT / "data" / "interim" / "microbiome" / "cf_mg_wide_rel.csv"
MODULE_MEMBERSHIP_PATH = (
    PROJECT_ROOT / "results" / "EDA" / "Setup-C" / "metagenomic" / "tables" / "descriptor_module_membership.csv"
)
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
SAMPLE_ID_COL = "Sample_ID"

GENUS_RE = re.compile(r"^\d+_[^_]+_\d+_([^_]+)_.+$")

# Small, curated genus sets. Can be overridden with --taxonomy-config.
DEFAULT_TAXON_GROUPS = {
    "cf_pathogen_genera": [
        "Pseudomonas",
        "Staphylococcus",
        "Haemophilus",
        "Stenotrophomonas",
        "Achromobacter",
        "Burkholderia",
        "Moraxella",
    ],
    "oral_anaerobe_genera": [
        "Prevotella",
        "Veillonella",
        "Fusobacterium",
        "Porphyromonas",
        "Capnocytophaga",
        "Campylobacter",
        "Neisseria",
        "Gemella",
        "Rothia",
        "Streptococcus",
    ],
    "group_fractions": {
        "pseudomonas_fraction": ["Pseudomonas"],
        "staph_fraction": ["Staphylococcus"],
        "haemophilus_fraction": ["Haemophilus"],
        "oral_core_fraction": ["Streptococcus", "Veillonella", "Prevotella", "Gemella", "Rothia"],
        "fusobacterium_fraction": ["Fusobacterium"],
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build reduced metagenome descriptors per sample")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="Output version subfolder under data/processed")
    parser.add_argument("--master-index", type=Path, default=MASTER_INDEX_PATH)
    parser.add_argument("--counts", type=Path, default=COUNTS_PATH)
    parser.add_argument("--rel", type=Path, default=REL_PATH)
    parser.add_argument(
        "--module-membership",
        type=Path,
        default=MODULE_MEMBERSHIP_PATH,
        help="Optional Setup-C descriptor module membership CSV",
    )
    parser.add_argument(
        "--mg-meta",
        type=Path,
        default=None,
        help="Optional supplemental metadata CSV. Cohort anchoring still comes from master_index.",
    )
    parser.add_argument("--taxonomy-config", type=Path, default=None, help="JSON with curated genus lists")
    parser.add_argument("--baseline-visit", default="V1")
    parser.add_argument("--prevalence-threshold", type=float, default=0.10)
    parser.add_argument("--mean-abund-threshold", type=float, default=1e-4)
    parser.add_argument("--clr-eps", type=float, default=1e-8)
    parser.add_argument("--n-clr-pcs", type=int, default=5)
    parser.add_argument("--pc-outlier-z", type=float, default=6.0)
    parser.add_argument(
        "--include-global-ordination-features",
        action="store_true",
        help="Export globally fit CLR-PCA and dysbiosis features (off by default to avoid fold leakage)",
    )
    parser.add_argument("--signature-k", type=int, default=0, help="Dysbiosis signature taxa count (default 0 = off).")
    parser.add_argument("--signature-prev-threshold", type=float, default=0.20)
    parser.add_argument("--signature-younger-prev-threshold", type=float, default=0.10)
    parser.add_argument("--min-reference-n", type=int, default=8)
    parser.add_argument(
        "--cohort-include-regex",
        default=r"CF_(?:2to5|6to11|12plus)(?:_ETI)?",
        help="Keep only samples whose Cohort_mg/Cohort matches this regex (default keeps ETI 2-5, 6-11, and 12+ only)",
    )
    parser.add_argument("--no-cohort-filter", action="store_true", help="Disable cohort filtering")
    return parser.parse_args()


def _processed_root(version: str) -> Path:
    version_norm = version.strip().upper()
    if version_norm in {"V0", "LEGACY"}:
        return PROJECT_ROOT / "data" / "processed"
    return PROJECT_ROOT / "data" / "processed" / version


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _load_taxon_groups(config_path: Path | None) -> dict:
    groups = json.loads(json.dumps(DEFAULT_TAXON_GROUPS))
    if config_path is None:
        return groups
    _require_exists(config_path, "taxonomy config")
    user_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    for key, val in user_cfg.items():
        if key == "group_fractions" and isinstance(val, dict):
            groups.setdefault("group_fractions", {}).update(val)
        else:
            groups[key] = val
    return groups


def _load_module_membership(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=["feature", "module_name"])
    df = pd.read_csv(path, na_values=["", " "])
    need = {"feature", "module_name"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"module membership file missing required columns: {sorted(missing)}")
    return df.loc[:, ["feature", "module_name"]].dropna().copy()


def _unique_key_check(df: pd.DataFrame, key: str, label: str) -> None:
    if key not in df.columns:
        raise ValueError(f"{label} missing key column '{key}'")
    dup_n = int(df.duplicated(subset=[key]).sum())
    if dup_n:
        dup_ids = df.loc[df.duplicated(subset=[key], keep=False), key].astype(str).unique()[:10]
        raise ValueError(f"{label} has {dup_n} duplicate rows by {key}; example IDs: {list(dup_ids)}")


def _infer_genus(taxon: str) -> str | None:
    if not isinstance(taxon, str):
        return None
    m = GENUS_RE.match(taxon)
    if m:
        return m.group(1)
    parts = taxon.split("_")
    # Common pattern: <n> <accession> <n> <Genus> <species> ...
    if len(parts) >= 4:
        return parts[3]
    return None


def _alpha_diversity(mg_rel: pd.DataFrame) -> pd.DataFrame:
    x = mg_rel.to_numpy(dtype=float)
    x = np.clip(x, 0.0, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        positive = x > 0
        richness = positive.sum(axis=1).astype(float)
        shannon = -np.nansum(np.where(positive, x * np.log(x), 0.0), axis=1)
        gini_simpson = 1.0 - np.sum(x * x, axis=1)
        pielou = np.divide(shannon, np.log(richness), out=np.full_like(shannon, np.nan), where=richness > 1)

    return pd.DataFrame(
        {
            "meta__alpha__Shannon": shannon,
            "meta__alpha__Richness": richness,
            "meta__alpha__GiniSimpson": gini_simpson,
            "meta__alpha__Pielou": pielou,
        },
        index=mg_rel.index,
    )


def _dominance_descriptors(mg_rel: pd.DataFrame) -> pd.DataFrame:
    x = mg_rel.to_numpy(dtype=float)
    x = np.clip(x, 0.0, None)
    x_sorted = np.sort(x, axis=1)
    top1 = x_sorted[:, -1]
    top5 = x_sorted[:, -min(5, x_sorted.shape[1]) :].sum(axis=1)
    top10 = x_sorted[:, -min(10, x_sorted.shape[1]) :].sum(axis=1)
    dominance_index = np.sum(x * x, axis=1)
    return pd.DataFrame(
        {
            "meta__dom__max": top1,
            "meta__dom__top5": top5,
            "meta__dom__top10": top10,
            "meta__dom__dominance_index": dominance_index,
        },
        index=mg_rel.index,
    )


def _clr_transform(mg_rel: pd.DataFrame, eps: float) -> pd.DataFrame:
    x = np.clip(mg_rel.to_numpy(dtype=float), 0.0, None) + eps
    logx = np.log(x)
    clr = logx - logx.mean(axis=1, keepdims=True)
    return pd.DataFrame(clr, index=mg_rel.index, columns=mg_rel.columns)


def _derive_disease_group(meta: pd.DataFrame) -> pd.Series:
    if "DiseaseGroup" in meta.columns:
        return meta["DiseaseGroup"].astype(str)
    src = None
    if "Cohort_mg" in meta.columns:
        src = meta["Cohort_mg"].astype(str)
    elif "Cohort" in meta.columns:
        src = meta["Cohort"].astype(str)
    else:
        return pd.Series(["unknown"] * len(meta), index=meta.index)
    return np.where(src.str.upper().str.startswith("CF"), "CF", "non-CF")


def _safe_quantile(series: pd.Series, q: float) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return float("nan")
    return float(vals.quantile(q))


def _group_fraction_features(
    rel_full: pd.DataFrame,
    rel_kept: pd.DataFrame,
    taxon_to_genus: dict[str, str | None],
    groups: dict,
) -> tuple[pd.DataFrame, dict]:
    genus_to_taxa: dict[str, list[str]] = {}
    for taxon in rel_full.columns:
        genus = taxon_to_genus.get(taxon)
        if genus is None:
            continue
        genus_to_taxa.setdefault(genus, []).append(taxon)

    out = pd.DataFrame(index=rel_full.index)
    lists_out: dict[str, list[str]] = {}
    def _sum_for_genus_list(genus_list: list[str], out_name: str) -> None:
        taxa = [t for g in genus_list for t in genus_to_taxa.get(g, [])]
        taxa = sorted(set(taxa))
        lists_out[out_name] = taxa
        if taxa:
            out[out_name] = rel_full[taxa].sum(axis=1)
        else:
            out[out_name] = 0.0

    _sum_for_genus_list(groups.get("cf_pathogen_genera", []), "meta__score__cf_pathogen_load")
    _sum_for_genus_list(groups.get("oral_anaerobe_genera", []), "meta__score__oral_anaerobe_fraction")

    for name, genus_list in (groups.get("group_fractions") or {}).items():
        _sum_for_genus_list(genus_list, f"meta__score__{name}")

    kept_fraction = rel_kept.sum(axis=1)
    out["meta__score__filtered_taxa_fraction"] = kept_fraction
    out["meta__score__rare_taxa_fraction"] = 1.0 - kept_fraction
    return out, lists_out


def _compute_descriptor_modules(
    descriptor: pd.DataFrame,
    membership: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    if membership.empty:
        return pd.DataFrame(index=descriptor.index), {}

    feature_aliases = {
        "Shannon": "meta__alpha__Shannon",
        "Richness": "meta__alpha__Richness",
        "GiniSimpson": "meta__alpha__GiniSimpson",
        "Pielou": "meta__alpha__Pielou",
        "dominance_top1": "meta__dom__max",
        "dominance_top5": "meta__dom__top5",
        "dominance_top10": "meta__dom__top10",
        "dominance_index": "meta__dom__dominance_index",
        "log_library_size": "meta__qc__log10_LibrarySize",
        "library_size": "meta__qc__LibrarySize",
        "pathogen_fraction": "meta__score__cf_pathogen_load",
        "anaerobe_fraction": "meta__score__oral_anaerobe_fraction",
        "oral_fraction": "meta__score__oral_core_fraction",
        "dysbiosis_distance": "meta__dysbiosis__dist_clrpc",
    }
    for i in range(1, 6):
        feature_aliases[f"clr_pc{i}"] = f"meta__clrpc__PC{i}"

    module_to_cols: dict[str, list[str]] = {}
    for row in membership.itertuples(index=False):
        feature = feature_aliases.get(str(row.feature), str(row.feature))
        if feature not in descriptor.columns:
            continue
        module_to_cols.setdefault(str(row.module_name), []).append(feature)

    out = pd.DataFrame(index=descriptor.index)
    used: dict[str, list[str]] = {}
    for module_name in sorted(module_to_cols):
        cols = sorted(dict.fromkeys(module_to_cols[module_name]))
        vals = descriptor[cols].apply(pd.to_numeric, errors="coerce")
        z = (vals - vals.mean(axis=0)) / vals.std(axis=0, ddof=0).replace(0, np.nan)
        out[f"meta__module__{module_name}_score"] = z.mean(axis=1, skipna=True)
        used[module_name] = cols
    return out, used


def _build_signature_taxa(
    *,
    args: argparse.Namespace,
    rel_filtered: pd.DataFrame,
    clr_filtered: pd.DataFrame,
    meta: pd.DataFrame,
    dysbiosis_dist: pd.Series,
) -> tuple[pd.DataFrame, list[dict], list[str]]:
    if args.signature_k <= 0:
        return pd.DataFrame(index=rel_filtered.index), [], []

    work = meta.copy()
    work["_dysbiosis_dist"] = dysbiosis_dist.reindex(work.index)
    work = work[(work[VISIT_COL].astype(str) == str(args.baseline_visit))].copy()
    if "Cohort_mg" in work.columns:
        train_mask = work["Cohort_mg"].astype(str).str.contains("12plus", case=False, na=False)
    else:
        train_mask = pd.Series([True] * len(work), index=work.index)
    train_ids = work[train_mask].index
    if len(train_ids) < 8:
        return pd.DataFrame(index=rel_filtered.index), [], []

    rel_train = rel_filtered.loc[train_ids]
    clr_train = clr_filtered.loc[train_ids]
    dys_train = work.loc[train_ids, "_dysbiosis_dist"]

    prev_train = (rel_train > 0).mean(axis=0)
    candidate_taxa = prev_train[prev_train >= args.signature_prev_threshold].index.tolist()
    if not candidate_taxa:
        return pd.DataFrame(index=rel_filtered.index), [], []

    # Younger-cohort replication gate (if cohorts exist).
    younger_prev = pd.Series(1.0, index=rel_filtered.columns)
    if "Cohort_mg" in meta.columns:
        younger_mask = meta["Cohort_mg"].astype(str).str.contains("2to5|6to11|children", case=False, na=False)
        younger_ids = meta[younger_mask].index.intersection(rel_filtered.index)
        if len(younger_ids):
            younger_prev = (rel_filtered.loc[younger_ids] > 0).mean(axis=0)

    rows = []
    for taxon in candidate_taxa:
        rho = pd.Series(clr_train[taxon]).corr(pd.Series(dys_train), method="spearman")
        if pd.isna(rho):
            continue
        yp = float(younger_prev.get(taxon, np.nan))
        if not np.isnan(yp) and yp < args.signature_younger_prev_threshold:
            continue
        rows.append(
            {
                "taxon": taxon,
                "spearman_rho": float(rho),
                "abs_rho": float(abs(rho)),
                "prev_train_12plus_baseline": float(prev_train.get(taxon, np.nan)),
                "prev_younger": yp,
            }
        )
    if not rows:
        return pd.DataFrame(index=rel_filtered.index), [], []

    sig_df = pd.DataFrame(rows).sort_values(["abs_rho", "prev_train_12plus_baseline"], ascending=[False, False]).head(args.signature_k)
    selected = sig_df["taxon"].tolist()
    # Use CLR values consistently for signature features.
    out = clr_filtered[selected].copy()
    out.columns = [f"meta__sigclr__{c}" for c in selected]
    return out, sig_df.to_dict(orient="records"), selected


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path, label in [
        (args.master_index, "master_index"),
        (args.counts, "metagenome counts"),
        (args.rel, "metagenome relative abundance"),
    ]:
        _require_exists(path, label)

    taxon_groups = _load_taxon_groups(args.taxonomy_config)
    if args.signature_k > 0 and not args.include_global_ordination_features:
        raise ValueError(
            "Signature taxa require global ordination features. Re-run with --include-global-ordination-features "
            "or keep --signature-k=0."
        )

    master = pd.read_parquet(args.master_index)
    _unique_key_check(master, SAMPLE_ID_COL, "master_index")
    needed_master = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "has_meta"}
    missing_master = needed_master - set(master.columns)
    if missing_master:
        raise ValueError(f"master_index missing required columns: {sorted(missing_master)}")
    master = master[master["has_meta"].astype(bool)].copy()

    counts = pd.read_csv(args.counts, na_values=["", " "])
    rel = pd.read_csv(args.rel, na_values=["", " "])
    _unique_key_check(counts, SAMPLE_ID_COL, "counts table")
    _unique_key_check(rel, SAMPLE_ID_COL, "relative abundance table")

    taxa_counts = [c for c in counts.columns if c != SAMPLE_ID_COL]
    taxa_rel = [c for c in rel.columns if c != SAMPLE_ID_COL]
    if not taxa_counts or not taxa_rel:
        raise ValueError("Could not identify taxa columns in counts/rel tables.")

    common_taxa = sorted(set(taxa_counts).intersection(taxa_rel))
    if not common_taxa:
        raise ValueError("No common taxa columns between counts and rel tables.")

    counts = counts[[SAMPLE_ID_COL] + common_taxa].copy()
    rel = rel[[SAMPLE_ID_COL] + common_taxa].copy()

    # Metadata from EDA export is optional; master_index remains the join anchor.
    mg_meta = None
    if args.mg_meta and args.mg_meta.exists():
        mg_meta = pd.read_csv(args.mg_meta, na_values=["", " "])
        _unique_key_check(mg_meta, SAMPLE_ID_COL, "metagenome metadata table")
        keep_cols = [SAMPLE_ID_COL]
        if "Cohort_mg" in mg_meta.columns:
            keep_cols.append("Cohort_mg")
        elif "Cohort" in mg_meta.columns:
            keep_cols.append("Cohort")
        if "SampleType" in mg_meta.columns:
            keep_cols.append("SampleType")
        mg_meta = mg_meta[keep_cols].copy()

    join_counts: list[dict] = []
    join_counts.append({"metric": "master_has_meta_rows", "value": int(len(master))})
    join_counts.append({"metric": "master_has_meta_unique_samples", "value": int(master[SAMPLE_ID_COL].nunique())})
    join_counts.append({"metric": "counts_rows", "value": int(len(counts))})
    join_counts.append({"metric": "rel_rows", "value": int(len(rel))})
    join_counts.append({"metric": "n_common_taxa_counts_rel", "value": int(len(common_taxa))})

    counts_idx = counts.set_index(SAMPLE_ID_COL)
    rel_idx = rel.set_index(SAMPLE_ID_COL)

    overlap_ids = master[SAMPLE_ID_COL].astype(str).isin(counts_idx.index.astype(str)) & master[SAMPLE_ID_COL].astype(str).isin(rel_idx.index.astype(str))
    master_aligned = master.loc[overlap_ids].copy()
    join_counts.append({"metric": "rows_after_master_counts_rel_intersection", "value": int(len(master_aligned))})

    sample_ids = master_aligned[SAMPLE_ID_COL].astype(str).tolist()
    counts_al = counts_idx.loc[sample_ids].copy()
    rel_al = rel_idx.loc[sample_ids].copy()

    meta_keep = [c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, "SampleType", "Cohort", "Site"] if c in master_aligned.columns]
    meta = master_aligned[meta_keep].copy()
    if "Cohort" in meta.columns and "Cohort_mg" not in meta.columns:
        meta["Cohort_mg"] = meta["Cohort"]
    if mg_meta is not None:
        pre = len(meta)
        meta = meta.merge(mg_meta, on=SAMPLE_ID_COL, how="left", suffixes=("", "_mg"))
        join_counts.append({"metric": "mg_meta_rows", "value": int(len(mg_meta))})
        join_counts.append({"metric": "meta_rows_after_mg_meta_left_join", "value": int(len(meta))})
        if len(meta) != pre:
            raise RuntimeError("Row count changed unexpectedly after metadata left join.")

        # Only allow supplemental metadata to fill missing sample type; master_index remains canonical.
        if "Cohort_mg_mg" in meta.columns:
            meta["Cohort_mg"] = meta["Cohort_mg"].fillna(meta["Cohort_mg_mg"])
            meta = meta.drop(columns=["Cohort_mg_mg"])
        if "Cohort_mg" in meta.columns and "Cohort" in meta.columns:
            meta["Cohort"] = meta["Cohort"].fillna(meta["Cohort_mg"])
        if "SampleType_mg" in meta.columns:
            meta["SampleType"] = meta["SampleType"].fillna(meta["SampleType_mg"])
            meta = meta.drop(columns=["SampleType_mg"])
    else:
        join_counts.append({"metric": "mg_meta_rows", "value": 0})

    if meta[SAMPLE_ID_COL].duplicated().any():
        raise RuntimeError("Duplicate Sample_ID after metagenome joins.")

    meta = meta.set_index(SAMPLE_ID_COL)
    counts_al.index = counts_al.index.astype(str)
    rel_al.index = rel_al.index.astype(str)
    meta.index = meta.index.astype(str)

    if not counts_al.index.equals(rel_al.index) or not rel_al.index.equals(meta.index):
        raise RuntimeError("Sample order mismatch after alignment.")

    # Compute / validate depth.
    library_size = counts_al.sum(axis=1).astype(float)
    bad_depth = int((library_size <= 0).sum())
    if bad_depth:
        raise ValueError(f"Found {bad_depth} samples with non-positive library size.")
    join_counts.append({"metric": "nonpositive_library_size_samples", "value": bad_depth})

    # Recompute rel from counts for consistency, but keep rel table for taxon values if close.
    rel_from_counts = counts_al.div(library_size, axis=0)
    rel_al = rel_al.astype(float)
    diff = (rel_al.fillna(0.0) - rel_from_counts.fillna(0.0)).abs().to_numpy()
    rel_max_abs_diff = float(np.nanmax(diff)) if diff.size else 0.0
    join_counts.append({"metric": "rel_vs_counts_max_abs_diff", "value": rel_max_abs_diff})
    # Use counts-derived rel for guaranteed normalization.
    rel_al = rel_from_counts

    # Metadata normalization.
    if "Cohort_mg" not in meta.columns and "Cohort" in meta.columns:
        meta["Cohort_mg"] = meta["Cohort"]
    if "Cohort" not in meta.columns and "Cohort_mg" in meta.columns:
        meta["Cohort"] = meta["Cohort_mg"]
    meta["DiseaseGroup"] = _derive_disease_group(meta)

    # Restrict to ETI cohorts only by default so naive cohorts do not shape descriptors/axes.
    if not args.no_cohort_filter:
        cohort_col = "Cohort_mg" if "Cohort_mg" in meta.columns else ("Cohort" if "Cohort" in meta.columns else None)
        if cohort_col is None:
            raise ValueError("Cohort filtering requested but neither Cohort_mg nor Cohort is available after joins.")
        before_n = len(meta)
        keep_mask = meta[cohort_col].astype(str).str.contains(args.cohort_include_regex, case=False, na=False, regex=True)
        kept_n = int(keep_mask.sum())
        join_counts.append({"metric": "cohort_filter_enabled", "value": 1})
        join_counts.append({"metric": "rows_before_cohort_filter", "value": int(before_n)})
        join_counts.append({"metric": "rows_after_cohort_filter", "value": kept_n})
        if kept_n < 2:
            raise ValueError(
                f"Cohort filter kept only {kept_n} rows using regex '{args.cohort_include_regex}' on {cohort_col}."
            )
        if kept_n == 0:
            raise ValueError("Cohort filter removed all rows.")
        keep_ids = meta.index[keep_mask]
        meta = meta.loc[keep_ids].copy()
        counts_al = counts_al.loc[keep_ids].copy()
        rel_al = rel_al.loc[keep_ids].copy()
        library_size = library_size.loc[keep_ids].copy()
    else:
        join_counts.append({"metric": "cohort_filter_enabled", "value": 0})

    alpha_df = _alpha_diversity(rel_al)
    dom_df = _dominance_descriptors(rel_al)

    prev = (rel_al > 0).mean(axis=0)
    mean_abund = rel_al.mean(axis=0)
    keep_taxa = prev[(prev >= args.prevalence_threshold) | (mean_abund >= args.mean_abund_threshold)].index.tolist()
    if len(keep_taxa) < 2:
        raise ValueError(
            f"Only {len(keep_taxa)} taxa passed filtering (prev>={args.prevalence_threshold} OR mean>={args.mean_abund_threshold})."
        )
    join_counts.append({"metric": "taxa_pre_filter", "value": int(rel_al.shape[1])})
    join_counts.append({"metric": "taxa_post_filter", "value": int(len(keep_taxa))})

    rel_filtered = rel_al[keep_taxa].copy()
    clr_filtered = _clr_transform(rel_filtered, args.clr_eps)

    n_pcs = min(int(args.n_clr_pcs), rel_filtered.shape[0], rel_filtered.shape[1])
    if n_pcs < 1:
        raise ValueError("Cannot compute CLR-PCA (insufficient samples/taxa after filtering).")
    pca = PCA(n_components=n_pcs, random_state=42)
    pc_vals = pca.fit_transform(clr_filtered.to_numpy(dtype=float))
    pc_cols = [f"meta__clrpc__PC{i+1}" for i in range(n_pcs)]
    pc_df = pd.DataFrame(pc_vals, index=rel_filtered.index, columns=pc_cols)
    pc_z = (pc_df - pc_df.mean()) / pc_df.std(ddof=0).replace(0, np.nan)
    pc_outlier_flags = (pc_z.abs() > args.pc_outlier_z).fillna(False)
    outlier_any = pc_outlier_flags.any(axis=1)
    join_counts.append({"metric": "clr_pc_outlier_samples_absz_gt_threshold", "value": int(outlier_any.sum())})

    taxon_to_genus = {t: _infer_genus(t) for t in rel_al.columns}
    group_scores_df, group_lists = _group_fraction_features(rel_al, rel_filtered, taxon_to_genus, taxon_groups)

    pc_for_dys = pc_df.copy()
    dys_meta = pd.concat([meta, alpha_df, dom_df, pc_for_dys], axis=1)
    ref_universe = dys_meta.copy()
    cf_mask = ref_universe["DiseaseGroup"].astype(str).str.upper().eq("CF")
    sputum_mask = ref_universe["SampleType"].astype(str).str.contains("sput", case=False, na=False)
    ref_pool = ref_universe[cf_mask & sputum_mask].copy()
    ref_scope = "CF+sputum"
    if len(ref_pool) < args.min_reference_n:
        ref_pool = ref_universe[cf_mask].copy()
        ref_scope = "CF_any_sampletype"
    if len(ref_pool) < args.min_reference_n:
        ref_pool = ref_universe.copy()
        ref_scope = "all_samples"
    if ref_pool.empty:
        raise ValueError("No samples available for dysbiosis reference centroid.")

    sh_col = "meta__alpha__Shannon"
    dom_col = "meta__dom__top5"
    sh_q75 = _safe_quantile(ref_pool[sh_col], 0.75)
    dom_q25 = _safe_quantile(ref_pool[dom_col], 0.25)
    ref_sel = ref_pool[(ref_pool[sh_col] >= sh_q75) & (ref_pool[dom_col] <= dom_q25)].copy()
    if len(ref_sel) < max(3, min(args.min_reference_n, 8)):
        ref_sel = ref_pool[ref_pool[sh_col] >= sh_q75].copy()
    if ref_sel.empty:
        ref_sel = ref_pool.copy()

    pc_use_cols = [c for c in pc_cols if c in ref_sel.columns]
    centroid = ref_sel[pc_use_cols].mean(axis=0)
    dys_dist = np.sqrt(((pc_for_dys[pc_use_cols] - centroid.values) ** 2).sum(axis=1))
    dys_df = pd.DataFrame({"meta__dysbiosis__dist_clrpc": dys_dist}, index=pc_for_dys.index)
    centroid_payload = {
        "enabled": True,
        "raw_pc_features_exported": bool(args.include_global_ordination_features),
        "baseline_visit": args.baseline_visit,
        "reference_scope": ref_scope,
        "min_reference_n": int(args.min_reference_n),
        "reference_pool_n": int(len(ref_pool)),
        "reference_selected_n": int(len(ref_sel)),
        "shannon_q75": sh_q75,
        "dom_top5_q25": dom_q25,
        "pc_columns_used": pc_use_cols,
        "centroid": {k: float(v) for k, v in centroid.to_dict().items()},
        "pc_explained_variance_ratio": {f"PC{i+1}": float(v) for i, v in enumerate(pca.explained_variance_ratio_)},
        "pc_outlier_z_threshold": float(args.pc_outlier_z),
    }

    dysbiosis_series = (
        dys_df["meta__dysbiosis__dist_clrpc"]
        if "meta__dysbiosis__dist_clrpc" in dys_df.columns
        else pd.Series(index=rel_filtered.index, dtype=float)
    )

    sig_df, sig_records, sig_taxa = _build_signature_taxa(
        args=args,
        rel_filtered=rel_filtered,
        clr_filtered=clr_filtered,
        meta=meta,
        dysbiosis_dist=dysbiosis_series,
    )

    pc_export_df = pc_df if args.include_global_ordination_features else pd.DataFrame(index=pc_df.index)
    descriptor_full = pd.concat(
        [
            meta[[c for c in [ID_COL, VISIT_COL, "Cohort", "Cohort_mg", "DiseaseGroup", "SampleType"] if c in meta.columns]],
            pd.DataFrame(
                {
                    "meta__qc__LibrarySize": library_size,
                    "meta__qc__log10_LibrarySize": np.log10(library_size + 1.0),
                },
                index=meta.index,
            ),
            alpha_df,
            dom_df,
            pc_df,
            dys_df,
            group_scores_df,
            sig_df,
        ],
        axis=1,
    )
    module_membership = _load_module_membership(args.module_membership)
    module_df, module_used = _compute_descriptor_modules(descriptor_full, module_membership)

    export_meta_cols = [
        "meta__alpha__Shannon",
        "meta__alpha__Richness",
        "meta__dom__max",
        "meta__dysbiosis__dist_clrpc",
    ]
    export_meta_cols += [c for c in module_df.columns if c.startswith("meta__module__")]
    export_meta_cols += [c for c in group_scores_df.columns if c.startswith("meta__score__")]
    export_meta_cols += [c for c in sig_df.columns if c.startswith("meta__sigclr__")]
    export_meta_cols += [c for c in pc_export_df.columns if c.startswith("meta__clrpc__")]
    export_meta_cols = [c for c in export_meta_cols if c in descriptor_full.columns or c in module_df.columns]

    descriptor = pd.concat(
        [
            descriptor_full[[c for c in [ID_COL, VISIT_COL, "Cohort", "Cohort_mg", "DiseaseGroup", "SampleType"] if c in descriptor_full.columns]],
            descriptor_full[[c for c in export_meta_cols if c in descriptor_full.columns]],
            module_df[[c for c in module_df.columns if c in export_meta_cols]],
        ],
        axis=1,
    ).reset_index().rename(columns={"index": SAMPLE_ID_COL})

    if descriptor[SAMPLE_ID_COL].duplicated().any():
        raise RuntimeError("Final metagenome descriptor table has duplicate Sample_ID rows.")

    # Core descriptors should be complete; fail loudly if not.
    core_prefixes = ("meta__qc__", "meta__alpha__", "meta__dom__")
    core_cols = [c for c in descriptor.columns if c.startswith(core_prefixes)]
    core_na = int(descriptor[core_cols].isna().sum().sum()) if core_cols else 0
    if core_na:
        na_cols = descriptor[core_cols].columns[descriptor[core_cols].isna().any()].tolist()
        raise ValueError(f"NaNs found in core metagenome descriptors ({core_na} cells). Columns: {na_cols[:10]}")

    out_parquet = out_dir / "mg_descriptors_per_sample.parquet"
    out_qc = out_dir / "mg_descriptor_qc_report.csv"
    out_lists = out_dir / "mg_taxa_lists.json"
    out_centroid = out_dir / "mg_centroid_definition.json"

    descriptor.to_parquet(out_parquet, index=False)

    qc_rows = join_counts + [
        {"metric": "n_output_rows", "value": int(len(descriptor))},
        {"metric": "n_output_unique_samples", "value": int(descriptor[SAMPLE_ID_COL].nunique())},
        {"metric": "n_output_features_excluding_ids_meta", "value": int(len([c for c in descriptor.columns if c.startswith("meta__")]))},
        {"metric": "n_signature_taxa_features", "value": int(len(sig_taxa))},
        {"metric": "global_ordination_features_exported", "value": int(args.include_global_ordination_features)},
        {"metric": "clr_pca_components", "value": int(n_pcs)},
    ]
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)

    taxa_payload = {
        "prevalence_threshold": args.prevalence_threshold,
        "mean_abundance_threshold": args.mean_abund_threshold,
        "n_taxa_pre_filter": int(rel_al.shape[1]),
        "n_taxa_post_filter": int(len(keep_taxa)),
        "filtered_taxa_for_clr_pca": keep_taxa,
        "taxon_group_lists": group_lists,
        "descriptor_module_membership_path": str(args.module_membership) if args.module_membership else None,
        "descriptor_modules_used": module_used,
        "signature_taxa_enabled": bool(args.signature_k > 0),
        "signature_taxa_k_requested": int(args.signature_k),
        "signature_taxa_selected": sig_taxa,
        "signature_taxa_stats": sig_records,
    }
    out_lists.write_text(json.dumps(taxa_payload, indent=2), encoding="utf-8")

    out_centroid.write_text(json.dumps(centroid_payload, indent=2), encoding="utf-8")

    print(f"Done!! wrote {out_parquet}")
    print(f"Done!! wrote {out_qc}")
    print(f"Done!! wrote {out_lists}")
    print(f"Done!! wrote {out_centroid}")
    print(f"Rows: {len(descriptor)} | Unique Sample_ID: {descriptor[SAMPLE_ID_COL].nunique()} | Meta descriptor cols: {len([c for c in descriptor.columns if c.startswith('meta__')])}")


if __name__ == "__main__":
    main()
