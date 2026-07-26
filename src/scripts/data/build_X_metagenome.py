"""
Build per-visit metagenome feature tables keyed by Pseudonym.

Inputs:
  data/processed/master_index.parquet
  data/interim/microbiome/cf_mg_wide_counts.csv
  data/interim/microbiome/cf_mg_wide_rel.csv
  data/interim/microbiome/cf_alpha_diversity.csv

Outputs (for each visit Vx):
  data/processed/X_metagenome__Vx__clr.parquet (CLR-transformed taxa only)
  data/processed/X_metagenome__Vx__summary.parquet (alpha diversity metrics only)

Notes:
- Filters by visit via master_index
- Keeps one sample per patient (sputum > throat swab)
- CLR from relative abundances (pseudocount 1e-9)
- NO Sample_ID, NO meta__libsize (batch-like variables removed)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = "Setup-B-pairwise-non-imputed"

MASTER_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "master_index.parquet"
COUNTS_PATH = PROJECT_ROOT / "data" / "interim" / "microbiome" / "cf_mg_wide_counts.csv"
REL_PATH = PROJECT_ROOT / "data" / "interim" / "microbiome" / "cf_mg_wide_rel.csv"
ALPHA_PATH = PROJECT_ROOT / "data" / "interim" / "microbiome" / "cf_alpha_diversity.csv"
V1_FILTERED_TAXA_PATH = (
    PROJECT_ROOT
    / "results"
    / "EDA"
    / "V1"
    / "metagenome"
    / "tables"
    / "taxa_prevalence_abundance_filtered.csv"
)

ID_COL = "Pseudonym"
VISIT_COL = "Visit"
VALID_VISITS = ["V1", "V2", "V3", "V4", "V5"]
SAMPLE_ID_COL = "Sample_ID"

VALID_SUFFIX_SP = "_SP"
VALID_SUFFIX_TS = "_TS"

# Small pseudocount for relative abundances before log
PSEUDOCOUNT = 1e-9


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build baseline metagenome feature tables.")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=(
            "Data version label. Defaults to Setup-B-pairwise-non-imputed; "
            "use V0/LEGACY to write to data/processed root."
        ),
    )
    parser.add_argument(
        "--visits",
        nargs="*",
        default=VALID_VISITS,
        help="Visits to build (default: V1 V2 V3 V4 V5).",
    )
    return parser.parse_args()


def _processed_root(version: str) -> Path:
    version_norm = version.strip().upper()
    if version_norm in {"V0", "LEGACY"}:
        return PROJECT_ROOT / "data" / "processed"
    return PROJECT_ROOT / "data" / "processed" / version_norm


def _v1_filtered_taxa() -> set[str]:
    if not V1_FILTERED_TAXA_PATH.exists():
        return set()

    filt = pd.read_csv(V1_FILTERED_TAXA_PATH, na_values=["", " "])
    if "taxon" not in filt.columns:
        raise ValueError(f"Expected 'taxon' column in {V1_FILTERED_TAXA_PATH}")

    if "DiseaseGroup" in filt.columns:
        filt = filt[filt["DiseaseGroup"].astype(str).str.upper() == "CF"].copy()

    return set(filt["taxon"].dropna().astype(str).str.strip())


def _pick_one_sample_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministically pick one baseline sample per patient.
    Priority: sputum (_SP) over throat swab (_TS), else keep first by Sample_ID.
    """
    sid = df[SAMPLE_ID_COL].astype(str).str.upper()
    df = df.copy()
    df["_prio"] = 2
    df.loc[sid.str.endswith(VALID_SUFFIX_TS), "_prio"] = 1
    df.loc[sid.str.endswith(VALID_SUFFIX_SP), "_prio"] = 0

    df = (
        df.sort_values([ID_COL, "_prio", SAMPLE_ID_COL])
        .drop_duplicates(subset=[ID_COL], keep="first")
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )
    return df


def _clr_from_rel(rel: pd.DataFrame, taxa_cols: list[str]) -> pd.DataFrame:
    """
    Compute CLR features from relative abundance columns.
    """
    X = rel[taxa_cols].astype(float).to_numpy()

    # Ensure non-negative; clip tiny negatives due to rounding
    X = np.clip(X, 0.0, None)

    # Add pseudocount, log, center by per-row mean log
    X = X + PSEUDOCOUNT
    logX = np.log(X)
    clr = logX - logX.mean(axis=1, keepdims=True)

    clr_df = pd.DataFrame(clr, columns=[f"meta__clr__{c}" for c in taxa_cols])
    return clr_df


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load master index and metagenome sources once
    master = pd.read_parquet(MASTER_INDEX_PATH)

    required_master = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "has_meta"}
    missing_master = required_master - set(master.columns)
    if missing_master:
        raise ValueError(f"master_index missing required columns: {sorted(missing_master)}")

    counts = pd.read_csv(COUNTS_PATH, na_values=["", " "])
    rel = pd.read_csv(REL_PATH, na_values=["", " "])
    alpha = pd.read_csv(ALPHA_PATH, na_values=["", " "]) if ALPHA_PATH.exists() else None

    if SAMPLE_ID_COL not in counts.columns or SAMPLE_ID_COL not in rel.columns:
        raise ValueError("Metagenome tables must contain Sample_ID column.")

    # Identify taxa columns (everything except Sample_ID)
    taxa_counts = [c for c in counts.columns if c != SAMPLE_ID_COL]
    taxa_rel = [c for c in rel.columns if c != SAMPLE_ID_COL]

    if not taxa_counts or not taxa_rel:
        raise ValueError("Could not identify taxa columns in metagenome tables.")

    if args.version.strip().upper() == "V1":
        keep_taxa = _v1_filtered_taxa()
        if keep_taxa:
            taxa_rel = [c for c in taxa_rel if c in keep_taxa]
            taxa_counts = [c for c in taxa_counts if c in keep_taxa]
            if not taxa_rel:
                raise ValueError("No metagenome taxa left after applying V1 filtered taxa list.")
            print(f"Applying V1 taxa filter: {len(taxa_rel)} taxa retained")
        else:
            print("V1 taxa filter file not found or empty; proceeding with all taxa.")

    visits = [v for v in args.visits if v in VALID_VISITS]
    if not visits:
        raise ValueError("No valid visits provided. Use visits from V1..V5.")

    for visit in visits:
        out_clr = out_dir / f"X_metagenome__{visit}__clr.parquet"
        out_summary = out_dir / f"X_metagenome__{visit}__summary.parquet"

        key = master[(master[VISIT_COL] == visit) & (master["has_meta"].astype(bool))][
            [SAMPLE_ID_COL, ID_COL]
        ].drop_duplicates()
        if key.empty:
            print(f"[skip] No metagenome rows for {visit}")
            continue

        df = key.merge(counts[[SAMPLE_ID_COL] + taxa_counts], on=SAMPLE_ID_COL, how="left")
        df = df.merge(rel[[SAMPLE_ID_COL] + taxa_rel], on=SAMPLE_ID_COL, how="left", suffixes=("", "__rel"))

        if alpha is not None and SAMPLE_ID_COL in alpha.columns:
            alpha_metrics = alpha.drop(columns=[ID_COL, VISIT_COL], errors="ignore")
            alpha_cols = [c for c in alpha_metrics.columns if c != SAMPLE_ID_COL]
            df = df.merge(alpha_metrics[[SAMPLE_ID_COL] + alpha_cols], on=SAMPLE_ID_COL, how="left")
            df.rename(columns={c: f"meta__alpha__{c}" for c in alpha_cols}, inplace=True)

        if ID_COL not in df.columns:
            raise ValueError(f"'{ID_COL}' missing after merges for {visit}. Columns: {list(df.columns)}")

        # Keep one sample per patient for this visit
        df = _pick_one_sample_per_patient(df)

        rel_cols_in_df = [c for c in taxa_rel if c in df.columns]
        clr_df = _clr_from_rel(df, rel_cols_in_df)
        X_clr = pd.concat([df[[ID_COL]].reset_index(drop=True), clr_df], axis=1)

        summary_cols = [ID_COL] + [c for c in df.columns if c.startswith("meta__alpha__")]
        X_summary = df[summary_cols].copy()

        X_clr.to_parquet(out_clr, index=False)
        X_summary.to_parquet(out_summary, index=False)

        print(f"Done. Wrote {out_clr}")
        print(f"Done. Wrote {out_summary}")
        print(f"Patients ({visit} with meta): {X_clr[ID_COL].nunique()}")
        print(f"CLR features: {X_clr.shape[1] - 1}")


if __name__ == "__main__":
    main()
