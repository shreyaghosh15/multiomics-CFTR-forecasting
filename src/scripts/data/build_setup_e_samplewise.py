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
    build_raw_modalities_union,
    choose_one_sample_per_patient_visit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-D" / "tabpfn"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build shared Setup-D samplewise raw + L2C tables for both D1 and D2, including 2-5 cohort.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return p.parse_args()


def _sorted_l2c_base(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in out.columns]
    out = out.sort_values(sort_cols, na_position="last").reset_index(drop=True)
    out["l2c__n_prior_visits"] = out.groupby(ID_COL).cumcount()
    if "Days_RelativeTo_ETI" in out.columns:
        out["l2c__delta_t_last"] = out.groupby(ID_COL)["Days_RelativeTo_ETI"].diff()
        first_day = out.groupby(ID_COL)["Days_RelativeTo_ETI"].transform("min")
        out["l2c__days_since_first"] = out["Days_RelativeTo_ETI"] - first_day
    else:
        out["l2c__delta_t_last"] = np.nan
        out["l2c__days_since_first"] = np.nan
    return out


def add_dense_l2c(df: pd.DataFrame, value_cols: list[str], add_extremes: bool = False) -> pd.DataFrame:
    out = _sorted_l2c_base(df)
    if not value_cols:
        return out
    feature_blocks: dict[str, np.ndarray] = {}
    for _, idx in out.groupby(ID_COL).groups.items():
        g = out.loc[idx]
        days = pd.to_numeric(g.get("Days_RelativeTo_ETI"), errors="coerce").to_numpy(dtype=float)
        for col in value_cols:
            mr_col = f"l2c__mr__{col}"
            time_col = f"l2c__time_since_mr__{col}"
            change_col = f"l2c__change__{col}"
            if mr_col not in feature_blocks:
                feature_blocks[mr_col] = np.full(len(out), np.nan, dtype=float)
                feature_blocks[time_col] = np.full(len(out), np.nan, dtype=float)
                feature_blocks[change_col] = np.full(len(out), np.nan, dtype=float)
                if add_extremes:
                    feature_blocks[f"l2c__low__{col}"] = np.full(len(out), np.nan, dtype=float)
                    feature_blocks[f"l2c__high__{col}"] = np.full(len(out), np.nan, dtype=float)
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            mr = np.full(len(g), np.nan)
            time_since = np.full(len(g), np.nan)
            change = np.full(len(g), np.nan)
            low = np.full(len(g), np.nan)
            high = np.full(len(g), np.nan)
            observed_idx: list[int] = []
            for i in range(len(g)):
                prior_idx = observed_idx.copy()
                if prior_idx:
                    j = prior_idx[-1]
                    mr[i] = vals[j]
                    if np.isfinite(days[i]) and np.isfinite(days[j]):
                        time_since[i] = days[i] - days[j]
                    if add_extremes:
                        observed_vals = vals[prior_idx]
                        low[i] = np.nanmin(observed_vals)
                        high[i] = np.nanmax(observed_vals)
                if len(prior_idx) >= 2:
                    j_prev, j_last = prior_idx[-2], prior_idx[-1]
                    dt = days[j_last] - days[j_prev]
                    if np.isfinite(dt) and dt != 0:
                        change[i] = (vals[j_last] - vals[j_prev]) / dt
                if np.isfinite(vals[i]):
                    observed_idx.append(i)
            feature_blocks[mr_col][idx] = mr
            feature_blocks[time_col][idx] = time_since
            feature_blocks[change_col][idx] = change
            if add_extremes:
                feature_blocks[f"l2c__low__{col}"][idx] = low
                feature_blocks[f"l2c__high__{col}"][idx] = high
    return pd.concat([out, pd.DataFrame(feature_blocks, index=out.index)], axis=1)


def add_rare_event_l2c(df: pd.DataFrame) -> pd.DataFrame:
    out = _sorted_l2c_base(df)
    rare_bases = sorted(
        {
            col[len("meta__pa__") :]
            for col in out.columns
            if col.startswith("meta__pa__") and f"meta__hurdle__{col[len('meta__pa__'):]}" in out.columns
        }
    )
    if not rare_bases:
        return out

    feature_blocks: dict[str, np.ndarray] = {}
    for _, idx in out.groupby(ID_COL).groups.items():
        g = out.loc[idx]
        days = pd.to_numeric(g.get("Days_RelativeTo_ETI"), errors="coerce").to_numpy(dtype=float)
        for base in rare_bases:
            ever_col = f"l2c__ever_seen__{base}"
            count_col = f"l2c__count_seen__{base}"
            time_col = f"l2c__time_since_last_seen__{base}"
            last_col = f"l2c__last_nonzero__{base}"
            if ever_col not in feature_blocks:
                feature_blocks[ever_col] = np.full(len(out), np.nan, dtype=float)
                feature_blocks[count_col] = np.full(len(out), np.nan, dtype=float)
                feature_blocks[time_col] = np.full(len(out), np.nan, dtype=float)
                feature_blocks[last_col] = np.full(len(out), np.nan, dtype=float)
            pa_col = f"meta__pa__{base}"
            hurdle_col = f"meta__hurdle__{base}"
            pa = pd.to_numeric(g[pa_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            hurdle = pd.to_numeric(g[hurdle_col], errors="coerce").to_numpy(dtype=float)
            ever_seen = np.full(len(g), 0.0)
            count_seen = np.full(len(g), 0.0)
            time_since_last_seen = np.full(len(g), np.nan)
            last_nonzero = np.full(len(g), np.nan)
            seen_idx: list[int] = []
            for i in range(len(g)):
                prior_seen = seen_idx.copy()
                if prior_seen:
                    ever_seen[i] = 1.0
                    count_seen[i] = float(len(prior_seen))
                    j = prior_seen[-1]
                    if np.isfinite(days[i]) and np.isfinite(days[j]):
                        time_since_last_seen[i] = days[i] - days[j]
                    if np.isfinite(hurdle[j]):
                        last_nonzero[i] = hurdle[j]
                if pa[i] > 0:
                    seen_idx.append(i)
            feature_blocks[ever_col][idx] = ever_seen
            feature_blocks[count_col][idx] = count_seen
            feature_blocks[time_col][idx] = time_since_last_seen
            feature_blocks[last_col][idx] = last_nonzero
    return pd.concat([out, pd.DataFrame(feature_blocks, index=out.index)], axis=1)


def _filter_to_sample_ids(df: pd.DataFrame, sample_ids: set[str]) -> pd.DataFrame:
    return df[df[SAMPLE_ID_COL].astype(str).isin(sample_ids)].copy().drop_duplicates(subset=[SAMPLE_ID_COL]).reset_index(drop=True)


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = build_raw_modalities_union(include_2to5=True)

    clinical_samplewise = choose_one_sample_per_patient_visit(raw.clinical)
    clinical_samplewise = clinical_samplewise.sort_values(
        [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in clinical_samplewise.columns],
        na_position="last",
    ).reset_index(drop=True)
    sample_ids = set(clinical_samplewise[SAMPLE_ID_COL].astype(str))

    mg_common = _filter_to_sample_ids(raw.metagenome_common_clr, sample_ids)
    mg_rare = _filter_to_sample_ids(raw.metagenome_rare_hurdle, sample_ids)
    mg_genus = _filter_to_sample_ids(raw.metagenome_genus_clr, sample_ids)
    secr = _filter_to_sample_ids(raw.secretome_9marker, sample_ids)
    if "secr__panel_available" in secr.columns and "panel_available" not in secr.columns:
        secr = secr.rename(columns={"secr__panel_available": "panel_available"})

    clinical_samplewise.to_parquet(args.out_dir / "clinical_samplewise.parquet", index=False)
    mg_common.to_parquet(args.out_dir / "metagenome_common_clr_samplewise.parquet", index=False)
    mg_rare.to_parquet(args.out_dir / "metagenome_rare_hurdle_samplewise.parquet", index=False)
    mg_genus.to_parquet(args.out_dir / "metagenome_genus_clr_samplewise.parquet", index=False)
    secr.to_parquet(args.out_dir / "secretome_9marker_samplewise.parquet", index=False)

    clinical_l2c = add_dense_l2c(clinical_samplewise, [c for c in TARGETS if c in clinical_samplewise.columns], add_extremes=True)
    mg_common_l2c = add_dense_l2c(mg_common, [c for c in mg_common.columns if c.startswith("meta__clr__")], add_extremes=False)
    mg_genus_l2c = add_dense_l2c(mg_genus, [c for c in mg_genus.columns if c.startswith("meta__genus_clr__")], add_extremes=False)
    mg_rare_l2c = add_rare_event_l2c(mg_rare)
    secr_l2c = add_dense_l2c(secr, [c for c in secr.columns if c.startswith("secr__") or c == "panel_available"], add_extremes=True)

    clinical_l2c.to_parquet(args.out_dir / "clinical_l2c_light_samplewise.parquet", index=False)
    mg_common_l2c.to_parquet(args.out_dir / "metagenome_common_clr_l2c_light_samplewise.parquet", index=False)
    mg_genus_l2c.to_parquet(args.out_dir / "metagenome_genus_clr_l2c_light_samplewise.parquet", index=False)
    mg_rare_l2c.to_parquet(args.out_dir / "metagenome_rare_hurdle_l2c_light_samplewise.parquet", index=False)
    secr_l2c.to_parquet(args.out_dir / "secretome_9marker_l2c_light_samplewise.parquet", index=False)

    raw.metagenome_taxa_summary.to_csv(args.out_dir / "metagenome_taxa_prevalence_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(args.out_dir / "metagenome_genus_prevalence_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(args.out_dir / "secretome_detection_summary.csv", index=False)

    pd.DataFrame(
        [
            {"feature_family": "common_clr_taxa", "n_features": int(len([c for c in mg_common.columns if c.startswith('meta__clr__')]))},
            {"feature_family": "rare_taxa_presence", "n_features": int(len([c for c in mg_rare.columns if c.startswith('meta__pa__')]))},
            {"feature_family": "rare_taxa_hurdle", "n_features": int(len([c for c in mg_rare.columns if c.startswith('meta__hurdle__')]))},
            {"feature_family": "genus_clr", "n_features": int(len([c for c in mg_genus.columns if c.startswith('meta__genus_clr__')]))},
        ]
    ).to_csv(args.out_dir / "metagenome_feature_family_counts.csv", index=False)
    pd.DataFrame(
        [
            {"feature_family": "secretome_columns", "n_features": int(len([c for c in secr.columns if c.startswith('secr__')]))},
        ]
    ).to_csv(args.out_dir / "secretome_feature_family_counts.csv", index=False)

    inventory = pd.DataFrame(
        [
            {"table": "clinical_samplewise.parquet", "rows": len(clinical_samplewise), "patients": int(clinical_samplewise[ID_COL].nunique())},
            {"table": "metagenome_common_clr_samplewise.parquet", "rows": len(mg_common), "patients": int(mg_common[ID_COL].nunique()) if ID_COL in mg_common.columns else np.nan},
            {"table": "metagenome_rare_hurdle_samplewise.parquet", "rows": len(mg_rare), "patients": int(mg_rare[ID_COL].nunique()) if ID_COL in mg_rare.columns else np.nan},
            {"table": "metagenome_genus_clr_samplewise.parquet", "rows": len(mg_genus), "patients": int(mg_genus[ID_COL].nunique()) if ID_COL in mg_genus.columns else np.nan},
            {"table": "secretome_9marker_samplewise.parquet", "rows": len(secr), "patients": int(secr[ID_COL].nunique()) if ID_COL in secr.columns else np.nan},
            {"table": "clinical_l2c_light_samplewise.parquet", "rows": len(clinical_l2c), "patients": int(clinical_l2c[ID_COL].nunique())},
            {"table": "metagenome_common_clr_l2c_light_samplewise.parquet", "rows": len(mg_common_l2c), "patients": int(mg_common_l2c[ID_COL].nunique()) if ID_COL in mg_common_l2c.columns else np.nan},
            {"table": "metagenome_rare_hurdle_l2c_light_samplewise.parquet", "rows": len(mg_rare_l2c), "patients": int(mg_rare_l2c[ID_COL].nunique()) if ID_COL in mg_rare_l2c.columns else np.nan},
            {"table": "metagenome_genus_clr_l2c_light_samplewise.parquet", "rows": len(mg_genus_l2c), "patients": int(mg_genus_l2c[ID_COL].nunique()) if ID_COL in mg_genus_l2c.columns else np.nan},
            {"table": "secretome_9marker_l2c_light_samplewise.parquet", "rows": len(secr_l2c), "patients": int(secr_l2c[ID_COL].nunique()) if ID_COL in secr_l2c.columns else np.nan},
        ]
    )
    inventory.to_csv(args.out_dir / "setup_e_output_inventory.csv", index=False)

    qc = pd.DataFrame(
        [
            {"metric": "clinical_rows", "value": int(len(clinical_samplewise))},
            {"metric": "clinical_patients", "value": int(clinical_samplewise[ID_COL].nunique())},
            {"metric": "clinical_sites", "value": int(clinical_samplewise["Site"].nunique()) if "Site" in clinical_samplewise.columns else np.nan},
            {"metric": "metagenome_rows", "value": int(len(mg_common))},
            {"metric": "secretome_rows", "value": int(len(secr))},
        ]
    )
    qc.to_csv(args.out_dir / "clinical_qc_summary.csv", index=False)

    print(f"[ok] wrote {args.out_dir}")
    print(f"Clinical rows={len(clinical_samplewise)} patients={clinical_samplewise[ID_COL].nunique()}")


if __name__ == "__main__":
    main()
