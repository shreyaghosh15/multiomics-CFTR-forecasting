"""
build_cf_metagenome_tables.py

Create unified CF microbiome tables from RPMM summary files for:
- 6-11 ETI
- 12+ ETI
- optional 2-5 ETI
- naive reference cohorts already used in the project
"""

from pathlib import Path
from typing import Optional
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "metagenomics"
OUT_DIR = PROJECT_ROOT / "data" / "interim" / "microbiome"
CLINICAL_COMMON_FILE = PROJECT_ROOT / "data" / "interim" / "clinical" / "cf_clinical_commoncols.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CF_SOURCES = {
    "CF_6to11_ETI": {
        "path": DATA_ROOT / "CF" / "cf_6to11_summary_RPMM.csv",
        "sample_type": "sputum",
        "reader": "csv",
    },
    "CF_12plus_ETI": {
        "path": DATA_ROOT / "CF" / "cf_12plus_summary_RPMM.csv",
        "sample_type": "sputum",
        "reader": "csv",
    },
    "CF_2to5_ETI": {
        "path": DATA_ROOT / "CF" / "cf_2-5yo_summary_RPMM.xlsx",
        "sample_type": "unknown",
        "reader": "excel",
    },
    "CF_children_naive_pust": {
        "path": DATA_ROOT / "CF" / "cf_pust_ChildrenNaive_summary_RPMM.csv",
        "sample_type": "sputum",
        "reader": "csv",
    },
    "CF_naive_sputum": {
        "path": DATA_ROOT / "CF" / "cf_naive_sputum_summary_RPMM.csv",
        "sample_type": "sputum",
        "reader": "csv",
    },
    "CF_naive_throatswab": {
        "path": DATA_ROOT / "CF" / "cf_naive_throatswab_summary_RPMM.csv",
        "sample_type": "throat",
        "reader": "csv",
    },
}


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


def canonical_patient_id(value: object) -> object:
    if pd.isna(value):
        return np.nan
    raw = str(value).strip()
    compact = re.sub(r"\s+", "", raw)
    compact_no_dash = compact.replace("-", "")
    kafgi = re.match(r"(?i)^KAFGI_?(\d+)$", compact_no_dash)
    if kafgi:
        return f"KAFGI_{int(kafgi.group(1)):03d}"
    kp = re.match(r"(?i)^KP(\d+)$", compact_no_dash)
    if kp:
        return f"KP{int(kp.group(1))}"
    if re.match(r"(?i)^X\d+$", compact_no_dash):
        return compact_no_dash.upper()
    if re.match(r"(?i)^CF_\d+$", compact):
        return compact.upper()
    if re.match(r"^RBB[0-9A-Za-z]+$", compact):
        return compact
    return compact_no_dash


def clean_sample_id(sample_id: object) -> object:
    if pd.isna(sample_id):
        return np.nan
    text = str(sample_id).strip()
    text = re.sub(r"_S\d+$", "", text, flags=re.IGNORECASE)
    return text


def extract_pseudonym(identifier: object, *, clean_2to5: bool = False) -> Optional[str]:
    if not isinstance(identifier, str) or pd.isna(identifier):
        return None
    if clean_2to5:
        match = re.match(r"(.+?)_V\d+(?:_S\d+)?$", identifier, flags=re.IGNORECASE)
        if not match:
            return None
        return str(canonical_patient_id(match.group(1)))
    match = re.search(r"(KP\d+|X\d+|CF_\d+)", identifier, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def extract_visit(sample_id: object) -> Optional[str]:
    if not isinstance(sample_id, str) or pd.isna(sample_id):
        return None
    match = re.search(r"(V[1-5])", sample_id, re.IGNORECASE)
    return match.group(1).upper() if match else None


def extract_visit_number(sample_id: object) -> Optional[int]:
    visit = extract_visit(sample_id)
    if visit is None:
        return None
    try:
        return int(visit[1:])
    except ValueError:
        return None


def extract_genus(taxon: object) -> str:
    text = str(taxon)
    match = re.search(r"_(?P<genus>[A-Z][a-z]+)_[a-z]+", text)
    if match:
        return match.group("genus")
    fallback = re.search(r"(?P<genus>[A-Z][a-z]+)", text)
    return fallback.group("genus") if fallback else "Unknown"


def load_clinical_sample_lookup() -> pd.DataFrame:
    if not CLINICAL_COMMON_FILE.exists():
        return pd.DataFrame(columns=["Sample_ID", "Pseudonym", "Visit", "VisitNumber", "Cohort", "Site"])

    keep_cols = ["Sample_ID", "Pseudonym", "Visit", "VisitNumber", "Cohort", "Site"]
    clin = pd.read_csv(CLINICAL_COMMON_FILE, usecols=lambda c: c in keep_cols)
    if "Sample_ID" not in clin.columns:
        return pd.DataFrame(columns=keep_cols)

    clin["Sample_ID"] = clin["Sample_ID"].astype(str).str.strip()
    if "Pseudonym" in clin.columns:
        clin["Pseudonym"] = clin["Pseudonym"].map(canonical_patient_id)
    if "VisitNumber" in clin.columns:
        clin["VisitNumber"] = pd.to_numeric(clin["VisitNumber"], errors="coerce")
    if "Visit" not in clin.columns and "VisitNumber" in clin.columns:
        clin["Visit"] = clin["VisitNumber"].apply(lambda x: f"V{int(x)}" if pd.notna(x) else np.nan)

    return clin.drop_duplicates(subset=["Sample_ID"], keep="first").reset_index(drop=True)


def read_source(meta: dict[str, object]) -> pd.DataFrame:
    path = Path(meta["path"])
    if not path.exists():
        return pd.DataFrame()
    if meta["reader"] == "excel":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=";")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def melt_source(study_group: str, meta: dict[str, object]) -> pd.DataFrame:
    df = read_source(meta)
    if df.empty:
        return df

    id_vars = [c for c in ["species", "chr_length", "gc_ref"] if c in df.columns]
    df_long = df.melt(id_vars=id_vars, var_name="Sample_ID_raw", value_name="Abundance")
    df_long = df_long.rename(columns={"species": "Taxon"})
    df_long["StudyGroup"] = study_group
    df_long["SampleType"] = meta["sample_type"]
    if study_group == "CF_2to5_ETI":
        df_long["Sample_ID"] = df_long["Sample_ID_raw"].apply(clean_sample_id)
        df_long["Pseudonym"] = df_long["Sample_ID_raw"].apply(lambda x: extract_pseudonym(x, clean_2to5=True))
        df_long["Visit"] = df_long["Sample_ID_raw"].apply(extract_visit)
        df_long["VisitNumber"] = df_long["Sample_ID_raw"].apply(extract_visit_number)
    else:
        df_long["Sample_ID"] = df_long["Sample_ID_raw"].astype(str).str.strip()
        df_long["Pseudonym"] = df_long["Sample_ID"].apply(extract_pseudonym)
        df_long["Visit"] = df_long["Sample_ID"].apply(extract_visit)
        df_long["VisitNumber"] = df_long["Sample_ID"].apply(extract_visit_number)
    df_long["Abundance"] = pd.to_numeric(df_long["Abundance"], errors="coerce").fillna(0.0)
    return df_long


def build_taxa_prevalence_summary(microbiome_long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for study_group in ["__all__", *sorted(microbiome_long["StudyGroup"].dropna().unique().tolist())]:
        sub = microbiome_long if study_group == "__all__" else microbiome_long.loc[microbiome_long["StudyGroup"] == study_group]
        if sub.empty:
            continue
        patient_taxon = (
            sub.groupby(["Pseudonym", "Taxon"], dropna=False)["Abundance"]
            .max()
            .reset_index()
        )
        patient_pivot = patient_taxon.pivot(index="Pseudonym", columns="Taxon", values="Abundance").fillna(0.0)
        present = patient_pivot.gt(0)
        prevalence = present.mean(axis=0)
        nonzero_count = present.sum(axis=0)
        n_patients = int(patient_pivot.shape[0])
        for taxon in prevalence.index:
            prev = float(prevalence.loc[taxon])
            count = int(nonzero_count.loc[taxon])
            rows.append(
                {
                    "StudyGroup": study_group,
                    "taxon": taxon,
                    "n_patients": n_patients,
                    "patient_prevalence": prev,
                    "patient_nonzero_count": count,
                    "keep_common_ge10pct": bool(prev >= 0.10),
                    "keep_rare_lt10pct_ge2patients": bool((prev > 0) and (prev < 0.10) and (count >= 2)),
                }
            )
    return pd.DataFrame(rows)


def build_genus_prevalence_summary(microbiome_long: pd.DataFrame) -> pd.DataFrame:
    work = microbiome_long.copy()
    work["Genus"] = work["Taxon"].apply(extract_genus)
    rows: list[dict[str, object]] = []
    for study_group in ["__all__", *sorted(work["StudyGroup"].dropna().unique().tolist())]:
        sub = work if study_group == "__all__" else work.loc[work["StudyGroup"] == study_group]
        if sub.empty:
            continue
        patient_genus = (
            sub.groupby(["Pseudonym", "Genus"], dropna=False)["Abundance"]
            .sum()
            .reset_index()
        )
        patient_pivot = patient_genus.pivot(index="Pseudonym", columns="Genus", values="Abundance").fillna(0.0)
        present = patient_pivot.gt(0)
        prevalence = present.mean(axis=0)
        nonzero_count = present.sum(axis=0)
        n_patients = int(patient_pivot.shape[0])
        for genus in prevalence.index:
            prev = float(prevalence.loc[genus])
            count = int(nonzero_count.loc[genus])
            rows.append(
                {
                    "StudyGroup": study_group,
                    "genus": genus,
                    "n_patients": n_patients,
                    "patient_prevalence": prev,
                    "patient_nonzero_count": count,
                    "keep_common_ge10pct": bool(prev >= 0.10),
                    "keep_rare_lt10pct_ge2patients": bool((prev > 0) and (prev < 0.10) and (count >= 2)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    long_frames = []
    for study_group, meta in CF_SOURCES.items():
        df_long = melt_source(study_group, meta)
        if df_long.empty:
            continue
        long_frames.append(df_long)

    if not long_frames:
        raise FileNotFoundError("No metagenome source files were found.")

    microbiome_long = pd.concat(long_frames, ignore_index=True, sort=False)

    sample_map = (
        microbiome_long[["StudyGroup", "SampleType", "Sample_ID_raw", "Sample_ID", "Pseudonym", "Visit", "VisitNumber"]]
        .drop_duplicates()
        .sort_values(["StudyGroup", "Pseudonym", "VisitNumber", "Sample_ID_raw"], na_position="last")
    )

    clinical_lookup = load_clinical_sample_lookup().rename(
        columns={
            "Pseudonym": "Pseudonym_clin",
            "Visit": "Visit_clin",
            "VisitNumber": "VisitNumber_clin",
            "Cohort": "Cohort_clin",
            "Site": "Site_clin",
        }
    )
    if not clinical_lookup.empty:
        sample_map = sample_map.merge(clinical_lookup, on="Sample_ID", how="left")
        sample_map["Pseudonym"] = sample_map["Pseudonym_clin"].combine_first(sample_map["Pseudonym"])
        sample_map["Visit"] = sample_map["Visit_clin"].combine_first(sample_map["Visit"])
        sample_map["VisitNumber"] = sample_map["VisitNumber_clin"].combine_first(sample_map["VisitNumber"])
        sample_map["Cohort"] = sample_map["Cohort_clin"]
        sample_map["Site"] = sample_map["Site_clin"]
        sample_map = sample_map.drop(
            columns=["Pseudonym_clin", "Visit_clin", "VisitNumber_clin", "Cohort_clin", "Site_clin"]
        )
    else:
        sample_map["Cohort"] = np.nan
        sample_map["Site"] = np.nan

    resolved_cols = ["Sample_ID", "Pseudonym", "Visit", "VisitNumber", "Cohort", "Site"]
    sample_resolved = sample_map[resolved_cols].drop_duplicates(subset=["Sample_ID"], keep="first")
    microbiome_long = microbiome_long.drop(columns=["Pseudonym", "Visit", "VisitNumber"], errors="ignore").merge(
        sample_resolved,
        on="Sample_ID",
        how="left",
    )
    microbiome_long.to_csv(OUT_DIR / "cf_microbiome_long.csv", index=False)

    sample_map.to_csv(OUT_DIR / "cf_sample_id_map.csv", index=False)

    mg_wide = (
        microbiome_long
        .pivot_table(
            index="Sample_ID",
            columns="Taxon",
            values="Abundance",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
    )
    mg_wide.to_csv(OUT_DIR / "cf_mg_wide_counts.csv")

    mg_wide_rel = mg_wide.div(mg_wide.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    mg_wide_rel.to_csv(OUT_DIR / "cf_mg_wide_rel.csv")

    taxa_prevalence = build_taxa_prevalence_summary(microbiome_long)
    taxa_prevalence.to_csv(OUT_DIR / "cf_taxa_prevalence_by_cohort.csv", index=False)

    genus_prevalence = build_genus_prevalence_summary(microbiome_long)
    genus_prevalence.to_csv(OUT_DIR / "cf_genus_prevalence_by_cohort.csv", index=False)

    sample_meta = sample_map.drop_duplicates(subset=["Sample_ID"]).set_index("Sample_ID")
    alpha_records = []
    for sample_id, row in mg_wide_rel.iterrows():
        counts = row.values
        meta = sample_meta.loc[sample_id] if sample_id in sample_meta.index else {}
        alpha_records.append(
            {
                "Sample_ID": sample_id,
                "Pseudonym": meta.get("Pseudonym", np.nan),
                "Visit": meta.get("Visit", np.nan),
                "VisitNumber": meta.get("VisitNumber", np.nan),
                "Cohort": meta.get("Cohort", np.nan),
                "Site": meta.get("Site", np.nan),
                "Richness": richness(counts),
                "Shannon": shannon(counts),
                "GiniSimpson": gini_simpson(counts),
                "Pielou": pielou(counts),
            }
        )
    alpha_df = pd.DataFrame(alpha_records)
    alpha_df.to_csv(OUT_DIR / "cf_alpha_diversity.csv", index=False)

    print("Writing CF microbiome tables to:", OUT_DIR)
    print("cf_microbiome_long.csv:", microbiome_long.shape)
    print("cf_sample_id_map.csv:", sample_map.shape)
    print("cf_mg_wide_counts.csv:", mg_wide.shape)
    print("cf_mg_wide_rel.csv:", mg_wide_rel.shape)
    print("cf_alpha_diversity.csv:", alpha_df.shape)
    print("cf_taxa_prevalence_by_cohort.csv:", taxa_prevalence.shape)
    print("cf_genus_prevalence_by_cohort.csv:", genus_prevalence.shape)


if __name__ == "__main__":
    main()
