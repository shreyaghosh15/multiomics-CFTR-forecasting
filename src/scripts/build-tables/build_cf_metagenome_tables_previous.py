"""
build_cf_microbiome_tables.py

Creating CF-only microbiome tables from RPMM summary files:
- cf_6to11_summary_RPMM.csv
- cf_12plus_summary_RPMM.csv
- cf_pust_ChildrenNaive_summary_RPMM.csv
- cf_naive_sputum_summary_RPMM.csv
- cf_naive_throatswab_summary_RPMM.csv
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

# Setting paths
DATA_ROOT = Path("../../data/raw/metagenomics")
OUT_DIR = Path("../../data/interim/microbiome")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CF_SOURCES = {
    "CF_6to11_ETI": {
        "path": DATA_ROOT/"CF"/"cf_6to11_summary_RPMM.csv",
        "sample_type": "sputum",
    },
    "CF_12plus_ETI": {
        "path": DATA_ROOT/"CF"/"cf_12plus_summary_RPMM.csv",
        "sample_type": "sputum",
    },
    "CF_children_naive_pust": {
        "path": DATA_ROOT/"CF"/"cf_pust_ChildrenNaive_summary_RPMM.csv",
        "sample_type": "sputum",
    },
    "CF_naive_sputum": {
        "path": DATA_ROOT/"CF"/"cf_naive_sputum_summary_RPMM.csv",
        "sample_type": "sputum",
    },
    "CF_naive_throatswab": {
        "path": DATA_ROOT/"CF"/"cf_naive_throatswab_summary_RPMM.csv",
        "sample_type": "throat",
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


def extract_pseudonym(identifier: str):
    """
    Extracting Pseudonym (patient ID) from Sample_ID.
    Looks for patterns like KP01, X01, CF_01 anywhere in the string.
    """
    if not isinstance(identifier, str) or pd.isna(identifier):
        return None
    match = re.search(r"(KP\d+|X\d+|CF_\d+)", identifier, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def extract_visit(sample_id: str):
    """
    Extracting Visit (V1-V5) from Sample_ID.
    """
    if not isinstance(sample_id, str) or pd.isna(sample_id):
        return None
    match = re.search(r"(V[1-5])", sample_id, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def main():
    long_frames = []

    # Reading and melting each CF RPMM file
    for study_group, meta in CF_SOURCES.items():
        path = meta["path"]
        sample_type = meta["sample_type"]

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

        # Renaming species column to Taxon for consistency
        df_long = df_long.rename(columns={"species": "Taxon"})

        # Extracting Pseudonym and Visit from Sample_ID
        df_long["Pseudonym"] = df_long["Sample_ID"].apply(extract_pseudonym)
        df_long["Visit"] = df_long["Sample_ID"].apply(extract_visit)

        long_frames.append(df_long)

    # Concatenating all CF cohorts into one long table
    microbiome_long = pd.concat(long_frames, ignore_index=True)
    microbiome_long.to_csv(OUT_DIR / "cf_microbiome_long.csv", index=False)

    # Building wide counts matrix (samples × taxa)
    mg_wide = (
        microbiome_long
        .pivot_table(
            index="Sample_ID",
            columns="Taxon",
            values="Abundance",
            aggfunc="sum",
            fill_value=0.0,)
        .sort_index())
    mg_wide.to_csv(OUT_DIR / "cf_mg_wide_counts.csv")

    # Computing relative abundances per sample
    mg_wide_rel = mg_wide.div(mg_wide.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    mg_wide_rel.to_csv(OUT_DIR / "cf_mg_wide_rel.csv")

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
                "Pseudonym": extract_pseudonym(sample_id),
                "Visit": extract_visit(sample_id),
                "Richness": R,
                "Shannon": H,
                "GiniSimpson": G,
                "Pielou": P,
            }
        )

    alpha_df = pd.DataFrame(alpha_records)
    alpha_df.to_csv(OUT_DIR / "cf_alpha_diversity.csv", index=False)

    print("Writing CF microbiome tables to:", OUT_DIR)
    print("cf_microbiome_long.csv:", microbiome_long.shape)
    print("cf_mg_wide_counts.csv:", mg_wide.shape)
    print("cf_mg_wide_rel.csv:", mg_wide_rel.shape)
    print("cf_alpha_diversity.csv:", alpha_df.shape)


if __name__ == "__main__":
    main()