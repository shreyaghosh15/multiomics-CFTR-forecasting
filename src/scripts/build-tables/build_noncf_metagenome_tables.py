"""
build_noncf_microbiome_tables.py

Creating non-CF microbiome tables from RPMM summary files:
- bronchiectasis_Dundee_summary_RPMM.csv
- bronchiectasis_MHH_summary_RPMM.csv
- preterm_summary_RPMM.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Setting paths
DATA_ROOT = Path("../../data/raw/metagenomics")
OUT_DIR = Path("../../data/interim/microbiome")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NONCF_SOURCES = {
    "Bronchiectasis_Dundee": {
        "path": DATA_ROOT/"non-CF"/"bronchiectasis_Dundee_summary_RPMM.csv",
        "sample_type": "sputum",
        "disease_group": "bronchiectasis",
    },
    "Bronchiectasis_MHH": {
        "path": DATA_ROOT/"non-CF"/"bronchiectasis_MHH_summary_RPMM.csv",
        "sample_type": "sputum",
        "disease_group": "bronchiectasis",
    },
    "Preterm": {
        "path": DATA_ROOT/"non-CF"/"preterm_summary_RPMM.csv",
        "sample_type": "airway",
        "disease_group": "preterm",
    },
}

# Defining alpha-diversity helpers
def richness(counts: np.ndarray) -> int:
    counts = np.asarray(counts, dtype=float)
    return int((counts > 0).sum())


def shannon(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.nan
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def gini_simpson(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.nan
    p = counts / total
    return float(1.0 - (p ** 2).sum())


def pielou(counts: np.ndarray) -> float:
    r = richness(counts)
    if r <= 1:
        return np.nan
    H = shannon(counts)
    return float(H / np.log(r))


def main():
    long_frames = []

    # Reading and melting each non-CF RPMM file
    for study_group, meta in NONCF_SOURCES.items():
        path = meta["path"]
        sample_type = meta["sample_type"]
        disease_group = meta["disease_group"]

        df = pd.read_csv(path, sep=";")
        df.columns = df.columns.str.strip()

        # Detecting ID columns present in this file
        id_vars = [c for c in ["species", "chr_length", "gc_ref"] if c in df.columns]

        df_long = df.melt(
            id_vars=id_vars,
            var_name="Sample_ID",
            value_name="Abundance",)

        df_long["StudyGroup"] = study_group
        df_long["SampleType"] = sample_type
        df_long["DiseaseGroup"] = disease_group

        # Renaming species column to Taxon for consistency
        df_long = df_long.rename(columns={"species": "Taxon"})
        long_frames.append(df_long)

    # Concatenating all non-CF cohorts into one long table
    microbiome_long = pd.concat(long_frames, ignore_index=True)
    microbiome_long.to_csv(OUT_DIR / "noncf_microbiome_long.csv", index=False)

    # Building wide counts matrix
    mg_wide = (
        microbiome_long
        .pivot_table(
            index="Sample_ID",
            columns="Taxon",
            values="Abundance",
            aggfunc="sum",
            fill_value=0.0,)
        .sort_index())
    mg_wide.to_csv(OUT_DIR / "noncf_mg_wide_counts.csv")

    # Computing relative abundances per sample
    mg_wide_rel = mg_wide.div(mg_wide.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    mg_wide_rel.to_csv(OUT_DIR / "noncf_mg_wide_rel.csv")

    # Computing alpha diversity per sample
    alpha_records = []
    for sample_id, row in mg_wide_rel.iterrows():
        counts = row.values
        R = richness(counts)
        H = shannon(counts)
        G = gini_simpson(counts)
        P = pielou(counts)
        alpha_records.append(
            {
                "Sample_ID": sample_id,
                "Richness": R,
                "Shannon": H,
                "GiniSimpson": G,
                "Pielou": P,
            }
        )

    alpha_df = pd.DataFrame(alpha_records)
    alpha_df.to_csv(OUT_DIR / "noncf_alpha_diversity.csv", index=False)

    print("Writing non-CF microbiome tables to:", OUT_DIR)
    print("noncf_microbiome_long.csv:", microbiome_long.shape)
    print("noncf_mg_wide_counts.csv:", mg_wide.shape)
    print("noncf_mg_wide_rel.csv:", mg_wide_rel.shape)
    print("noncf_alpha_diversity.csv:", alpha_df.shape)


if __name__ == "__main__":
    main()