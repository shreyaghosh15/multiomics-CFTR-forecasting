"""
build_cf_metagenome_tables_2to5.py

Creating CF 2-5 microbiome tables from the raw RPMM summary file:
- cf_2-5yo_summary_RPMM.xlsx

Writing (to data/interim/microbiome/):
- cf_2to5_sample_id_map.csv
- cf_2to5_microbiome_long.csv
- cf_2to5_mg_wide_counts.csv
- cf_2to5_mg_wide_rel.csv
- cf_2to5_alpha_diversity.csv
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import re


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "metagenomics"
OUT_DIR = PROJECT_ROOT / "data" / "interim" / "microbiome"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FILE = DATA_ROOT / "CF" / "cf_2-5yo_summary_RPMM.xlsx"
STUDY_GROUP = "CF_2to5_ETI"


def canonical_patient_id(value: object) -> object:
    if pd.isna(value):
        return np.nan
    raw = str(value).strip()
    compact = re.sub(r"\s+", "", raw)
    compact_no_dash = compact.replace("-", "")
    match = re.match(r"(?i)^KAFGI_?(\d+)$", compact_no_dash)
    if match:
        return f"KAFGI_{int(match.group(1)):03d}"
    match = re.match(r"(?i)^KP(\d+)$", compact_no_dash)
    if match:
        return f"KP{int(match.group(1))}"
    if re.match(r"^RBB[0-9A-Za-z]+$", compact):
        return compact
    return compact_no_dash


def clean_sample_id(sample_id: object) -> object:
    if pd.isna(sample_id):
        return np.nan
    text = str(sample_id).strip()
    text = re.sub(r"_S\d+$", "", text, flags=re.IGNORECASE)
    return text


def extract_pseudonym(sample_id: str) -> Optional[str]:
    if not isinstance(sample_id, str) or pd.isna(sample_id):
        return None
    match = re.match(r"(.+?)_V\d+(?:_S\d+)?$", sample_id, flags=re.IGNORECASE)
    if not match:
        return None
    return canonical_patient_id(match.group(1))


def extract_visit(sample_id: str) -> Optional[str]:
    if not isinstance(sample_id, str) or pd.isna(sample_id):
        return None
    match = re.search(r"(V[1-5])", sample_id, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def extract_visit_number(sample_id: str) -> Optional[int]:
    visit = extract_visit(sample_id)
    if visit is None:
        return None
    try:
        return int(visit[1:])
    except ValueError:
        return None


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
    h = shannon(counts)
    return float(h / np.log(r))


def main():
    df = pd.read_excel(SOURCE_FILE, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    id_vars = [c for c in ["species", "chr_length", "gc_ref"] if c in df.columns]

    df_long = df.melt(id_vars=id_vars, var_name="Sample_ID_raw", value_name="Abundance")
    df_long = df_long.rename(columns={"species": "Taxon"})
    df_long["Sample_ID"] = df_long["Sample_ID_raw"].apply(clean_sample_id)
    df_long["StudyGroup"] = STUDY_GROUP
    df_long["Pseudonym"] = df_long["Sample_ID_raw"].apply(extract_pseudonym)
    df_long["Visit"] = df_long["Sample_ID_raw"].apply(extract_visit)
    df_long["VisitNumber"] = df_long["Sample_ID_raw"].apply(extract_visit_number)
    df_long["Abundance"] = pd.to_numeric(df_long["Abundance"], errors="coerce").fillna(0.0)

    sample_map = (
        df_long[["Sample_ID_raw", "Sample_ID", "Pseudonym", "Visit", "VisitNumber"]]
        .drop_duplicates()
        .sort_values(["Pseudonym", "VisitNumber", "Sample_ID_raw"], na_position="last")
    )
    sample_map.to_csv(OUT_DIR / "cf_2to5_sample_id_map.csv", index=False)

    df_long.to_csv(OUT_DIR / "cf_2to5_microbiome_long.csv", index=False)

    mg_wide = (
        df_long
        .pivot_table(
            index="Sample_ID",
            columns="Taxon",
            values="Abundance",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
    )
    mg_wide.to_csv(OUT_DIR / "cf_2to5_mg_wide_counts.csv")

    mg_wide_rel = mg_wide.div(mg_wide.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    mg_wide_rel.to_csv(OUT_DIR / "cf_2to5_mg_wide_rel.csv")

    alpha_records = []
    sample_meta = sample_map.drop_duplicates(subset=["Sample_ID"]).set_index("Sample_ID")
    for sample_id, row in mg_wide_rel.iterrows():
        counts = row.values
        meta = sample_meta.loc[sample_id] if sample_id in sample_meta.index else {}
        alpha_records.append(
            {
                "Sample_ID": sample_id,
                "Pseudonym": meta.get("Pseudonym", np.nan),
                "Visit": meta.get("Visit", np.nan),
                "VisitNumber": meta.get("VisitNumber", np.nan),
                "Richness": richness(counts),
                "Shannon": shannon(counts),
                "GiniSimpson": gini_simpson(counts),
                "Pielou": pielou(counts),
            }
        )

    alpha_df = pd.DataFrame(alpha_records)
    alpha_df.to_csv(OUT_DIR / "cf_2to5_alpha_diversity.csv", index=False)

    print("Built CF 2-5 microbiome tables.")
    print(" Writing files to:", OUT_DIR)
    print(" cf_2to5_microbiome_long.csv:", df_long.shape)
    print(" cf_2to5_mg_wide_counts.csv:", mg_wide.shape)
    print(" cf_2to5_mg_wide_rel.csv:", mg_wide_rel.shape)
    print(" cf_2to5_alpha_diversity.csv:", alpha_df.shape)


if __name__ == "__main__":
    main()
