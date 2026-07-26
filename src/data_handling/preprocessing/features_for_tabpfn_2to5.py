from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore")

COMMON_PREVALENCE_THRESHOLD = 0.10
RARE_MIN_PATIENTS = 2
VISIT_TO_TIMEPOINT = {
    1: "baseline",
    2: "3m",
    3: "12m",
    4: "24m",
    5: "60m",
}


def find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root.")


ROOT = find_project_root(Path.cwd())
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "Setup-E-2to5"
OUT.mkdir(parents=True, exist_ok=True)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", " ", str(c)).strip().replace(" .", ".") for c in out.columns]
    return out


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    missing_tokens = {"NA", "N/A", " ", "", ".", "-", "nan", "NaN", "n.d", "n.d.", "nd"}
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype(str).str.strip().replace(list(missing_tokens), np.nan)
    return out


def parse_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], dayfirst=True, errors="coerce")
    return out


def to_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )


def canonical_patient_id(value: object) -> object:
    if pd.isna(value):
        return np.nan
    raw = str(value).strip()
    compact = re.sub(r"\s+", "", raw)
    compact_no_dash = compact.replace("-", "")
    m = re.match(r"(?i)^KAFGI(\d+)$", compact_no_dash)
    if m:
        return f"KAFGI_{int(m.group(1)):03d}"
    m = re.match(r"(?i)^KP(\d+)$", compact_no_dash)
    if m:
        return f"KP{int(m.group(1))}"
    if re.match(r"^RBB[0-9A-Za-z]+$", compact):
        return compact
    return compact_no_dash


def normalize_join_id(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    text = re.sub(r"_S\d+$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\s-]+", "", text)
    return text.upper()


def normalize_sex(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in {"m", "male", "männlich", "mannlich"}:
        return "m"
    if text in {"f", "female", "w", "weiblich"}:
        return "f"
    return np.nan


def normalize_sample_type(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if "sputum" in text:
        return "Sputum"
    if text in {"ra", "rachenabstrich"} or "rachen" in text:
        return "RA"
    if "cough" in text:
        return "Cough Swab"
    if "nasal" in text or "lavage" in text:
        return "Nasal Lavage"
    return value


def collapse_sample_type(value: object) -> object:
    if pd.isna(value):
        return np.nan
    if value == "RA":
        return "Cough Swab"
    return value


def is_trueish(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "ja", "x"}
    try:
        return float(value) > 0
    except Exception:
        return False


def row_normalize(df_vals: pd.DataFrame) -> pd.DataFrame:
    sums = df_vals.sum(axis=1)
    return df_vals.div(sums.replace(0, np.nan), axis=0).fillna(0.0)


def clr_transform(df_rel: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    x = df_rel.astype(float).to_numpy()
    x = np.clip(x, eps, None)
    gm = np.exp(np.mean(np.log(x), axis=1, keepdims=True))
    clr = np.log(x / gm)
    return pd.DataFrame(clr, index=df_rel.index, columns=df_rel.columns)


def extract_genus(taxon: str) -> str:
    match = re.search(r"_(?P<genus>[A-Z][a-z]+)_[a-z]+", str(taxon))
    if match:
        return match.group("genus")
    fallback = re.search(r"(?P<genus>[A-Z][a-z]+)", str(taxon))
    return fallback.group("genus") if fallback else "Unknown"


def build_giessen() -> pd.DataFrame:
    df = pd.read_excel(
        RAW / "metadata" / "cf_2-5_metadata_giessen.xlsx",
        sheet_name="Verlauf Kaftrio Patienten",
        header=2,
    )
    df = clean_strings(normalize_columns(df))
    df = parse_dates(df, ["Untersuchungsdatum", "Beginn Therapie Kaftrio"])
    for col in ["Pseudonym", "Geschlecht", "Beginn Therapie Kaftrio"]:
        if col in df.columns:
            df[col] = df[col].ffill()
    df = df.loc[df["Pseudonym"].notna() & df["Untersuchungsdatum"].notna()].copy()
    df["Pseudonym"] = df["Pseudonym"].map(canonical_patient_id)
    df = df.sort_values(["Pseudonym", "Untersuchungsdatum"]).reset_index(drop=True)
    df["ParticipantID"] = df["Pseudonym"]
    df["Cohort"] = "CF_2to5"
    df["Site"] = "Giessen"
    df["Birthdate"] = pd.NaT
    df["VisitDate"] = df["Untersuchungsdatum"]
    df["StartETI"] = df["Beginn Therapie Kaftrio"]
    df["Age"] = to_numeric_series(df["Alter [Jahre]"])
    df["Sex"] = df["Geschlecht"].map(normalize_sex)
    df["BMI"] = to_numeric_series(df["BMI"])
    df["FEV1pp"] = to_numeric_series(df["FEV1 % pred."])
    df["MEF25"] = to_numeric_series(df["MEF 25 % pred."])
    df["LCI"] = to_numeric_series(df["MBW [LCI 2,5]"])
    df["SweatCl"] = to_numeric_series(df["Schweißtest (Cl-; mmol/l)"])
    df["percentile_BMI"] = to_numeric_series(df["BMI (Perz.)"])
    df["Sample_Type"] = df["Sputum /RA"].map(normalize_sample_type)
    df["VisitNumber"] = df.groupby("Pseudonym").cumcount().add(1).astype(float)
    return df


def build_hannover() -> pd.DataFrame:
    df = pd.read_excel(
        RAW / "metadata" / "cf_2-5_metadata_hannover.xlsx",
        sheet_name="Modulate-CF",
        header=3,
    )
    df = clean_strings(normalize_columns(df))
    df = parse_dates(df, ["Geburtsdatum (dd.mm.yyyy)", "StartETI (dd.mm.yyyy)", "Visite_Datum (dd.mm.yyyy)"])
    tp_col = "Timepoint (V0 -BL; V1-FU3Mo,; V2-FU12 Mo.-V5)"
    df = df.loc[df["Pseudonym"].notna() & df[tp_col].notna()].copy()
    df["Pseudonym"] = df["Pseudonym"].map(canonical_patient_id)
    df["ParticipantID"] = df["Pseudonym"]
    df["Cohort"] = "CF_2to5"
    df["Site"] = "Hannover"
    df["Birthdate"] = df["Geburtsdatum (dd.mm.yyyy)"]
    df["VisitDate"] = df["Visite_Datum (dd.mm.yyyy)"]
    df["StartETI"] = df["StartETI (dd.mm.yyyy)"]
    df["VisitNumber"] = pd.to_numeric(df[tp_col].astype(str).str.extract(r"V(\d+)", expand=False), errors="coerce")
    df = df.loc[df["VisitNumber"].notna()].copy()
    df["Age"] = to_numeric_series(df["Alter (Jahre)"])
    df["Sex"] = df["Geschlecht (m/f)"].map(normalize_sex)
    df["BMI"] = to_numeric_series(df["BMI"])
    df["FEV1pp"] = to_numeric_series(df["FEV1_pred"])
    df["MEF25"] = to_numeric_series(df["MEF25_pred"])
    df["LCI"] = to_numeric_series(df["LCI_2.5"])
    df["SweatCl"] = to_numeric_series(df["Schweißtest"])
    df["percentile_BMI"] = to_numeric_series(df["BMI_Perzentile"])
    df["Sample_Type"] = df["Material (Sputum, Rachenabstrich)"].map(normalize_sample_type)
    return df


def block_col(base: str, block: int) -> str:
    return base if block == 0 else f"{base}.{block}"


def build_heidelberg() -> pd.DataFrame:
    df = pd.read_excel(
        RAW / "metadata" / "cf_2-5_metadata_heidelberg.xlsx",
        sheet_name="KaftrioFacts 2-5",
        header=5,
    )
    df = clean_strings(normalize_columns(df))
    date_cols = [c for c in df.columns if c.startswith("Untersuchungsdatum")]
    df = parse_dates(df, ["Geburtsdatum", "Beginn Therapie Elexacaftor-Tezacaftor-Ivacaftor", *date_cols])
    df = df.loc[df["Pseudonym"].notna()].copy()
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        pid = canonical_patient_id(row.get("Pseudonym"))
        for block in range(5):
            visit_date = row.get(block_col("Untersuchungsdatum", block))
            bmi = row.get(block_col("BMI", block))
            sweat = row.get(block_col("Schweißtest (Cl-; mmol/l)", block))
            fev1 = row.get(block_col("FEV1 % pred.", block))
            mef25 = row.get(block_col("MEF 25 % pred.", block))
            lci = row.get(block_col("LCI2,5", block))
            ra_flag = row.get(block_col("Rachenabstrich", block))
            cough_flag = row.get(block_col("cough swab", block))
            nasal_flag = row.get(block_col("Nasale Lavage", block))
            if pd.isna(visit_date) and all(pd.isna(v) for v in [bmi, sweat, fev1, mef25, lci]) and not any(
                [is_trueish(ra_flag), is_trueish(cough_flag), is_trueish(nasal_flag)]
            ):
                continue
            sample_type = np.nan
            if is_trueish(ra_flag):
                sample_type = "RA"
            elif is_trueish(cough_flag):
                sample_type = "Cough Swab"
            elif is_trueish(nasal_flag):
                sample_type = "Nasal Lavage"
            records.append(
                {
                    "Pseudonym": pid,
                    "ParticipantID": pid,
                    "Cohort": "CF_2to5",
                    "Site": "Heidelberg",
                    "Birthdate": row.get("Geburtsdatum"),
                    "VisitDate": visit_date,
                    "StartETI": row.get("Beginn Therapie Elexacaftor-Tezacaftor-Ivacaftor"),
                    "Age": np.nan,
                    "Sex": normalize_sex(row.get("Geschlecht")),
                    "BMI": pd.to_numeric(str(bmi).replace(",", "."), errors="coerce") if pd.notna(bmi) else np.nan,
                    "FEV1pp": pd.to_numeric(str(fev1).replace(",", "."), errors="coerce") if pd.notna(fev1) else np.nan,
                    "MEF25": pd.to_numeric(str(mef25).replace(",", "."), errors="coerce") if pd.notna(mef25) else np.nan,
                    "LCI": pd.to_numeric(str(lci).replace(",", "."), errors="coerce") if pd.notna(lci) else np.nan,
                    "SweatCl": pd.to_numeric(str(sweat).replace(",", "."), errors="coerce") if pd.notna(sweat) else np.nan,
                    "percentile_BMI": np.nan,
                    "Sample_Type": sample_type,
                    "VisitNumber": float(block + 1),
                }
            )
    out = pd.DataFrame.from_records(records)
    out["Age"] = (out["VisitDate"] - out["Birthdate"]).dt.days / 365.25
    return out


def build_clinical() -> tuple[pd.DataFrame, pd.DataFrame]:
    clinical = pd.concat([build_giessen(), build_hannover(), build_heidelberg()], ignore_index=True, sort=False)
    clinical["Age"] = clinical["Age"].where(
        clinical["Age"].notna(),
        (clinical["VisitDate"] - clinical["Birthdate"]).dt.days / 365.25,
    )
    clinical["Visit"] = clinical["VisitNumber"].apply(lambda x: f"V{int(x)}" if pd.notna(x) else np.nan)
    clinical["Timepoint"] = clinical["VisitNumber"].map(VISIT_TO_TIMEPOINT)
    clinical["Days_RelativeTo_ETI"] = (clinical["VisitDate"] - clinical["StartETI"]).dt.days
    clinical["Sample_Type"] = clinical["Sample_Type"].map(normalize_sample_type)
    clinical["Sample_Type_model"] = clinical["Sample_Type"].map(collapse_sample_type)
    clinical["Sample_ID"] = clinical.apply(
        lambda row: f"{row['Pseudonym']}_V{int(row['VisitNumber'])}"
        if pd.notna(row["Pseudonym"]) and pd.notna(row["VisitNumber"])
        else np.nan,
        axis=1,
    )
    keep = [
        "Sample_ID",
        "Pseudonym",
        "ParticipantID",
        "Cohort",
        "Site",
        "Sample_Type",
        "Sample_Type_model",
        "VisitNumber",
        "Visit",
        "Timepoint",
        "Birthdate",
        "VisitDate",
        "StartETI",
        "Age",
        "Days_RelativeTo_ETI",
        "Sex",
        "BMI",
        "FEV1pp",
        "MEF25",
        "LCI",
        "SweatCl",
        "percentile_BMI",
    ]
    clinical_samplewise = (
        clinical[keep]
        .dropna(subset=["Sample_ID"])
        .drop_duplicates(subset=["Sample_ID"])
        .sort_values(["Pseudonym", "VisitNumber", "Sample_ID"])
        .reset_index(drop=True)
    )
    qc = pd.DataFrame(
        [
            {"metric": "n_rows", "value": int(len(clinical_samplewise))},
            {"metric": "n_patients", "value": int(clinical_samplewise["Pseudonym"].nunique())},
            {"metric": "n_sites", "value": int(clinical_samplewise["Site"].nunique())},
            {"metric": "missing_days_relative_to_eti", "value": int(clinical_samplewise["Days_RelativeTo_ETI"].isna().sum())},
            {"metric": "missing_fev1pp", "value": int(clinical_samplewise["FEV1pp"].isna().sum())},
            {"metric": "missing_mef25", "value": int(clinical_samplewise["MEF25"].isna().sum())},
            {"metric": "missing_lci", "value": int(clinical_samplewise["LCI"].isna().sum())},
            {"metric": "missing_sweatcl", "value": int(clinical_samplewise["SweatCl"].isna().sum())},
        ]
    )
    clinical_samplewise.to_parquet(OUT / "clinical_samplewise.parquet", index=False)
    qc.to_csv(OUT / "clinical_qc_summary.csv", index=False)
    return clinical_samplewise, qc


def build_metagenome(clinical_samplewise: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mg = pd.read_excel(RAW / "metagenomics" / "CF" / "cf_2-5yo_summary_RPMM.xlsx", sheet_name=0)
    mg = clean_strings(normalize_columns(mg))
    mg_long = (
        mg.melt(id_vars=["species"], var_name="Sample_ID_raw", value_name="Abundance")
        .rename(columns={"species": "Taxon"})
    )
    mg_long["Sample_ID_norm"] = mg_long["Sample_ID_raw"].map(normalize_join_id)
    mg_long["Abundance"] = pd.to_numeric(mg_long["Abundance"], errors="coerce").fillna(0.0)

    mg_meta_cols = [
        "Sample_ID",
        "Pseudonym",
        "Cohort",
        "Sample_Type_model",
        "VisitNumber",
        "Visit",
        "Timepoint",
        "Age",
        "Days_RelativeTo_ETI",
        "BMI",
        "FEV1pp",
        "MEF25",
        "LCI",
        "SweatCl",
    ]
    mg_meta = clinical_samplewise[mg_meta_cols].drop_duplicates(subset=["Sample_ID"]).copy()
    mg_meta["Sample_ID_norm"] = mg_meta["Sample_ID"].map(normalize_join_id)

    sample_alignment = mg_long[["Sample_ID_raw", "Sample_ID_norm"]].drop_duplicates().merge(
        mg_meta[["Sample_ID", "Sample_ID_norm"]], on="Sample_ID_norm", how="left"
    )
    sample_alignment.to_csv(OUT / "metagenome_sample_id_alignment.csv", index=False)
    sample_alignment.loc[sample_alignment["Sample_ID"].isna(), ["Sample_ID_raw", "Sample_ID_norm"]].drop_duplicates().to_csv(
        OUT / "metagenome_unmatched_ids.csv", index=False
    )

    mg_wide_counts = (
        mg_long
        .pivot_table(index="Sample_ID_norm", columns="Taxon", values="Abundance", aggfunc="sum", fill_value=0.0)
        .sort_index()
    )
    mg_wide_rel = row_normalize(mg_wide_counts)
    mg_rel_aligned = mg_meta.merge(mg_wide_rel.reset_index(), on="Sample_ID_norm", how="inner")

    rel_taxa_cols = [c for c in mg_rel_aligned.columns if c not in [*mg_meta_cols, "Sample_ID_norm"]]
    rel_taxa = mg_rel_aligned[rel_taxa_cols].astype(float).fillna(0.0)
    patient_nonzero = (mg_rel_aligned[["Pseudonym"] + rel_taxa_cols].groupby("Pseudonym").max() > 0)
    taxa_prevalence = patient_nonzero.mean(axis=0)
    taxa_patient_count = patient_nonzero.sum(axis=0)

    prevalence_summary = pd.DataFrame(
        {
            "taxon": rel_taxa_cols,
            "patient_prevalence": taxa_prevalence.reindex(rel_taxa_cols).to_numpy(float),
            "patient_nonzero_count": taxa_patient_count.reindex(rel_taxa_cols).to_numpy(int),
        }
    )
    prevalence_summary["keep_common_clr"] = prevalence_summary["patient_prevalence"].ge(COMMON_PREVALENCE_THRESHOLD)
    prevalence_summary["keep_rare_hurdle"] = (
        prevalence_summary["patient_prevalence"].gt(0)
        & prevalence_summary["patient_prevalence"].lt(COMMON_PREVALENCE_THRESHOLD)
        & prevalence_summary["patient_nonzero_count"].ge(RARE_MIN_PATIENTS)
    )

    common_taxa = prevalence_summary.loc[prevalence_summary["keep_common_clr"], "taxon"].tolist()
    rare_taxa = prevalence_summary.loc[prevalence_summary["keep_rare_hurdle"], "taxon"].tolist()
    clr_all = clr_transform(rel_taxa)

    metagenome_common_clr = mg_rel_aligned[mg_meta_cols].copy()
    for taxon in common_taxa:
        metagenome_common_clr[f"meta__clr__{taxon}"] = clr_all[taxon].to_numpy(float)

    metagenome_rare_hurdle = mg_rel_aligned[mg_meta_cols].copy()
    for taxon in rare_taxa:
        vals = rel_taxa[taxon]
        metagenome_rare_hurdle[f"meta__pa__{taxon}"] = (vals > 0).astype(float)
        metagenome_rare_hurdle[f"meta__hurdle__{taxon}"] = np.where(vals > 0, np.log10(vals), np.nan)

    sample_genus = rel_taxa.copy()
    sample_genus.columns = [extract_genus(c) for c in rel_taxa_cols]
    sample_genus = sample_genus.T.groupby(level=0).sum().T
    patient_genus_nonzero = (sample_genus.groupby(mg_rel_aligned["Pseudonym"]).max() > 0)
    genus_prevalence = patient_genus_nonzero.mean(axis=0)
    keep_genera = genus_prevalence.loc[genus_prevalence.ge(COMMON_PREVALENCE_THRESHOLD)].index.tolist()
    genus_rel = row_normalize(sample_genus[keep_genera]) if keep_genera else pd.DataFrame(index=sample_genus.index)
    genus_clr = clr_transform(genus_rel) if keep_genera else pd.DataFrame(index=sample_genus.index)

    metagenome_genus_clr = mg_rel_aligned[mg_meta_cols].copy()
    for genus in keep_genera:
        metagenome_genus_clr[f"meta__genus_clr__{genus}"] = genus_clr[genus].to_numpy(float)

    metagenome_common_clr.to_parquet(OUT / "metagenome_common_clr_samplewise.parquet", index=False)
    metagenome_rare_hurdle.to_parquet(OUT / "metagenome_rare_hurdle_samplewise.parquet", index=False)
    metagenome_genus_clr.to_parquet(OUT / "metagenome_genus_clr_samplewise.parquet", index=False)

    prevalence_summary.to_csv(OUT / "metagenome_taxa_prevalence_summary.csv", index=False)
    pd.DataFrame(
        {
            "genus": keep_genera,
            "patient_prevalence": genus_prevalence.reindex(keep_genera).to_numpy(float),
        }
    ).to_csv(OUT / "metagenome_genus_prevalence_summary.csv", index=False)
    pd.DataFrame(
        [
            {"feature_family": "common_clr_taxa", "n_features": int(len(common_taxa))},
            {"feature_family": "rare_taxa_presence", "n_features": int(len(rare_taxa))},
            {"feature_family": "rare_taxa_hurdle", "n_features": int(len(rare_taxa))},
            {"feature_family": "genus_clr", "n_features": int(len(keep_genera))},
        ]
    ).to_csv(OUT / "metagenome_feature_family_counts.csv", index=False)

    inventory = pd.DataFrame(
        [
            {"table": "clinical_samplewise.parquet", "rows": len(clinical_samplewise), "feature_columns": int(max(0, clinical_samplewise.shape[1] - 1))},
            {"table": "metagenome_common_clr_samplewise.parquet", "rows": len(metagenome_common_clr), "feature_columns": int(max(0, metagenome_common_clr.shape[1] - len(mg_meta_cols)))},
            {"table": "metagenome_rare_hurdle_samplewise.parquet", "rows": len(metagenome_rare_hurdle), "feature_columns": int(max(0, metagenome_rare_hurdle.shape[1] - len(mg_meta_cols)))},
            {"table": "metagenome_genus_clr_samplewise.parquet", "rows": len(metagenome_genus_clr), "feature_columns": int(max(0, metagenome_genus_clr.shape[1] - len(mg_meta_cols)))},
        ]
    )
    inventory.to_csv(OUT / "setup_e_output_inventory.csv", index=False)
    return metagenome_common_clr, metagenome_rare_hurdle, metagenome_genus_clr, inventory


def _sorted_l2c_base(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sort_cols = [c for c in ["Pseudonym", "Days_RelativeTo_ETI", "VisitNumber", "Sample_ID"] if c in out.columns]
    out = out.sort_values(sort_cols, na_position="last").reset_index(drop=True)
    out["l2c__n_prior_visits"] = out.groupby("Pseudonym").cumcount()
    if "Days_RelativeTo_ETI" in out.columns:
        out["l2c__delta_t_last"] = out.groupby("Pseudonym")["Days_RelativeTo_ETI"].diff()
        first_day = out.groupby("Pseudonym")["Days_RelativeTo_ETI"].transform("min")
        out["l2c__days_since_first"] = out["Days_RelativeTo_ETI"] - first_day
    else:
        out["l2c__delta_t_last"] = np.nan
        out["l2c__days_since_first"] = np.nan
    return out


def add_dense_l2c(df: pd.DataFrame, value_cols: list[str], add_extremes: bool = False) -> pd.DataFrame:
    out = _sorted_l2c_base(df)
    if not value_cols:
        return out
    for _, idx in out.groupby("Pseudonym").groups.items():
        g = out.loc[idx]
        days = pd.to_numeric(g.get("Days_RelativeTo_ETI"), errors="coerce").to_numpy(dtype=float)
        for col in value_cols:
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
            out.loc[idx, f"l2c__mr__{col}"] = mr
            out.loc[idx, f"l2c__time_since_mr__{col}"] = time_since
            out.loc[idx, f"l2c__change__{col}"] = change
            if add_extremes:
                out.loc[idx, f"l2c__low__{col}"] = low
                out.loc[idx, f"l2c__high__{col}"] = high
    return out


def add_rare_event_l2c(df: pd.DataFrame) -> pd.DataFrame:
    out = _sorted_l2c_base(df)
    rare_bases = sorted(
        {
            col[len("meta__pa__"):]
            for col in out.columns
            if col.startswith("meta__pa__") and f"meta__hurdle__{col[len('meta__pa__'):]}" in out.columns
        }
    )
    if not rare_bases:
        return out
    for _, idx in out.groupby("Pseudonym").groups.items():
        g = out.loc[idx]
        days = pd.to_numeric(g.get("Days_RelativeTo_ETI"), errors="coerce").to_numpy(dtype=float)
        for base in rare_bases:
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
            out.loc[idx, f"l2c__ever_seen__{base}"] = ever_seen
            out.loc[idx, f"l2c__count_seen__{base}"] = count_seen
            out.loc[idx, f"l2c__time_since_last_seen__{base}"] = time_since_last_seen
            out.loc[idx, f"l2c__last_nonzero__{base}"] = last_nonzero
    return out


def build_l2c(
    clinical_samplewise: pd.DataFrame,
    metagenome_common_clr: pd.DataFrame,
    metagenome_rare_hurdle: pd.DataFrame,
    metagenome_genus_clr: pd.DataFrame,
) -> pd.DataFrame:
    clinical_value_cols = [c for c in ["BMI", "FEV1pp", "MEF25", "LCI", "SweatCl"] if c in clinical_samplewise.columns]
    clinical_l2c_light = add_dense_l2c(clinical_samplewise, clinical_value_cols, add_extremes=True)
    clinical_l2c_light.to_parquet(OUT / "clinical_l2c_light_samplewise.parquet", index=False)

    common_value_cols = [c for c in metagenome_common_clr.columns if c.startswith("meta__clr__")]
    metagenome_common_clr_l2c_light = add_dense_l2c(metagenome_common_clr, common_value_cols, add_extremes=False)
    metagenome_common_clr_l2c_light.to_parquet(OUT / "metagenome_common_clr_l2c_light_samplewise.parquet", index=False)

    genus_value_cols = [c for c in metagenome_genus_clr.columns if c.startswith("meta__genus_clr__")]
    metagenome_genus_clr_l2c_light = add_dense_l2c(metagenome_genus_clr, genus_value_cols, add_extremes=False)
    metagenome_genus_clr_l2c_light.to_parquet(OUT / "metagenome_genus_clr_l2c_light_samplewise.parquet", index=False)

    metagenome_rare_hurdle_l2c_light = add_rare_event_l2c(metagenome_rare_hurdle)
    metagenome_rare_hurdle_l2c_light.to_parquet(OUT / "metagenome_rare_hurdle_l2c_light_samplewise.parquet", index=False)

    l2c_inventory = pd.DataFrame(
        [
            {"table": "clinical_l2c_light_samplewise.parquet", "rows": len(clinical_l2c_light), "feature_columns": int(max(0, clinical_l2c_light.shape[1] - clinical_samplewise.shape[1]))},
            {"table": "metagenome_common_clr_l2c_light_samplewise.parquet", "rows": len(metagenome_common_clr_l2c_light), "feature_columns": int(max(0, metagenome_common_clr_l2c_light.shape[1] - metagenome_common_clr.shape[1]))},
            {"table": "metagenome_genus_clr_l2c_light_samplewise.parquet", "rows": len(metagenome_genus_clr_l2c_light), "feature_columns": int(max(0, metagenome_genus_clr_l2c_light.shape[1] - metagenome_genus_clr.shape[1]))},
            {"table": "metagenome_rare_hurdle_l2c_light_samplewise.parquet", "rows": len(metagenome_rare_hurdle_l2c_light), "feature_columns": int(max(0, metagenome_rare_hurdle_l2c_light.shape[1] - metagenome_rare_hurdle.shape[1]))},
        ]
    )
    l2c_inventory.to_csv(OUT / "setup_e_l2c_output_inventory.csv", index=False)
    return l2c_inventory


def main() -> dict[str, pd.DataFrame]:
    clinical_samplewise, clinical_qc = build_clinical()
    metagenome_common_clr, metagenome_rare_hurdle, metagenome_genus_clr, inventory = build_metagenome(clinical_samplewise)
    l2c_inventory = build_l2c(
        clinical_samplewise,
        metagenome_common_clr,
        metagenome_rare_hurdle,
        metagenome_genus_clr,
    )
    return {
        "clinical_samplewise": clinical_samplewise,
        "clinical_qc": clinical_qc,
        "metagenome_common_clr": metagenome_common_clr,
        "metagenome_rare_hurdle": metagenome_rare_hurdle,
        "metagenome_genus_clr": metagenome_genus_clr,
        "inventory": inventory,
        "l2c_inventory": l2c_inventory,
    }


if __name__ == "__main__":
    outputs = main()
    print(json.dumps({key: list(value.shape) for key, value in outputs.items()}, indent=2))
