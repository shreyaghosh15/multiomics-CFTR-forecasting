"""
build_cf_clinical_tables.py

Combine and harmonize CF clinical metadata for:
- 6-11 years ETI cohort
- 12+ years ETI cohort
- 2-5 years ETI cohort

Writes:
- data/interim/clinical/cf_clinical_combined_full.csv
- data/interim/clinical/cf_clinical_commoncols.csv
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import re


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "metadata"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

CLINICAL_INTERIM_DIR = DATA_INTERIM / "clinical"
CLINICAL_INTERIM_DIR.mkdir(parents=True, exist_ok=True)

CF_6TO11_FILE = DATA_ROOT / "cf_6-11_metadata_IR.xlsx"
CF_12PLUS_FILE = DATA_ROOT / "cf_12+_metadata.xlsx"
CF_2TO5_GIESSEN_FILE = DATA_ROOT / "cf_2-5_metadata_giessen.xlsx"
CF_2TO5_HANNOVER_FILE = DATA_ROOT / "cf_2-5_metadata_hannover_with_BMI_percentile.xlsx"
if not CF_2TO5_HANNOVER_FILE.exists():
    CF_2TO5_HANNOVER_FILE = DATA_ROOT / "cf_2-5_metadata_hannover.xlsx"
CF_2TO5_HEIDELBERG_FILE = DATA_ROOT / "cf_2-5_metadata_heidelberg_with_BMI_percentile.xlsx"
if not CF_2TO5_HEIDELBERG_FILE.exists():
    CF_2TO5_HEIDELBERG_FILE = DATA_ROOT / "cf_2-5_metadata_heidelberg.xlsx"
GENERIC_META_FILE = DATA_ROOT / "metadata.xlsx"

MISSING_TOKENS = ["NA", "N/A", " ", "", ".", "-", "nan", "NaN", "n.d", "n.d.", "nd"]
TIMEPOINT_SPECS = [
    (1, "baseline", 0.0),
    (2, "3m", 90.0),
    (3, "12m", 365.0),
    (4, "24m", 730.0),
    (5, "60m", 1825.0),
]
VISIT_TO_TIMEPOINT = {visit: label for visit, label, _ in TIMEPOINT_SPECS}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", " ", str(c)).strip().replace(" .", ".") for c in out.columns]
    return out


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for idx, col in enumerate(out.columns):
        series = out.iloc[:, idx]
        if not pd.api.types.is_object_dtype(series):
            continue
        out.iloc[:, idx] = series.astype(str).str.strip().replace(MISSING_TOKENS, np.nan)
    return out


def parse_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], dayfirst=True, errors="coerce")
    return out


def to_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def extract_visit_from_sample_id(sample_id: object) -> Optional[int]:
    if not isinstance(sample_id, str):
        return None
    match = re.search(r"V([1-5])", sample_id.upper())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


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


def extract_pseudonym(identifier: object) -> object:
    if not isinstance(identifier, str) or pd.isna(identifier):
        return np.nan
    match = re.search(r"(KAF[\-_]?GI[\-_]?\d+|KP\d+|X\d+|CF_\d+|RBB[0-9A-Za-z]+)", identifier, re.IGNORECASE)
    if not match:
        return np.nan
    return canonical_patient_id(match.group(1))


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


def block_col(base: str, block: int) -> str:
    return base if block == 0 else f"{base}.{block}"


def load_cf_6to11() -> pd.DataFrame:
    df = pd.read_excel(CF_6TO11_FILE)
    df = clean_strings(df)
    rename_map = {
        "Standort": "Site",
        "Pseudonym": "ParticipantID",
        "Geburtsdatum": "Birthdate",
        "Geschlecht": "Sex",
        "Visite_Datum": "VisitDate",
        "FEV1pred": "FEV1pp",
        "Sweat chloride": "SweatCl",
        "Sweat chloride_Datum": "SweatClDate",
    }
    df = df.rename(columns=rename_map)
    df["Cohort"] = "CF_6to11"
    if "Sample_ID" not in df.columns:
        raise ValueError("cf_6-11 metadata is missing 'Sample_ID' column.")
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()
    if "Sample_Type" not in df.columns:
        df["Sample_Type"] = np.nan
    df["Sample_Type"] = df["Sample_Type"].map(normalize_sample_type)
    df["Sample_Type_model"] = df["Sample_Type"].map(collapse_sample_type)
    df["VisitNumber"] = df["Sample_ID"].apply(extract_visit_from_sample_id)
    return df


def load_cf_12plus() -> pd.DataFrame:
    df = pd.read_excel(CF_12PLUS_FILE)
    df = clean_strings(df)
    rename_map = {
        "Sample Type": "Sample_Type",
        "Standort": "Site",
        "Pseudonym": "ParticipantID",
        "Geburtsdate": "Birthdate",
        "gender": "Sex",
        "visit_date": "VisitDate",
        "sweatChloride": "SweatCl",
        "FEV1_pred": "FEV1pp",
        "MEF25_pred": "MEF25",
        "LCI_2.5": "LCI",
    }
    df = df.rename(columns=rename_map)
    df["Cohort"] = "CF_12plus"
    if "Sample_ID" not in df.columns:
        raise ValueError("cf_12+ metadata is missing 'Sample_ID' column.")
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()
    df["Sample_Type"] = df.get("Sample_Type", np.nan)
    df["Sample_Type"] = df["Sample_Type"].map(normalize_sample_type)
    df["Sample_Type_model"] = df["Sample_Type"].map(collapse_sample_type)
    if "Visit" in df.columns:
        visit_numeric = pd.to_numeric(df["Visit"], errors="coerce")
        df["VisitNumber"] = visit_numeric
        mask = df["VisitNumber"].isna() & df["Sample_ID"].notna()
        df.loc[mask, "VisitNumber"] = df.loc[mask, "Sample_ID"].apply(extract_visit_from_sample_id)
        df = df.drop(columns=["Visit"])
    else:
        df["VisitNumber"] = df["Sample_ID"].apply(extract_visit_from_sample_id)
    return df


def load_cf_2to5_giessen() -> pd.DataFrame:
    df = pd.read_excel(CF_2TO5_GIESSEN_FILE, sheet_name="Verlauf Kaftrio Patienten", header=2)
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
    df["SourceFile"] = CF_2TO5_GIESSEN_FILE.name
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
    df["Raw_Sample_Type"] = df["Sputum /RA"]
    df["Sample_Type_model"] = df["Sample_Type"].map(collapse_sample_type)
    df["VisitNumber"] = df.groupby("Pseudonym").cumcount().add(1).astype(float)
    df["Raw_VisitOrder"] = df["VisitNumber"]
    return df


def load_cf_2to5_hannover() -> pd.DataFrame:
    df = pd.read_excel(CF_2TO5_HANNOVER_FILE, sheet_name="Modulate-CF", header=3)
    df = clean_strings(normalize_columns(df))
    df = parse_dates(df, ["Geburtsdatum (dd.mm.yyyy)", "StartETI (dd.mm.yyyy)", "Visite_Datum (dd.mm.yyyy)"])
    tp_col = "Timepoint (V0 -BL; V1-FU3Mo,; V2-FU12 Mo.-V5)"
    df = df.loc[df["Pseudonym"].notna() & df[tp_col].notna()].copy()
    df["Pseudonym"] = df["Pseudonym"].map(canonical_patient_id)
    df["ParticipantID"] = df["Pseudonym"]
    df["Cohort"] = "CF_2to5"
    df["Site"] = "Hannover"
    df["SourceFile"] = CF_2TO5_HANNOVER_FILE.name
    df["Birthdate"] = df["Geburtsdatum (dd.mm.yyyy)"]
    df["VisitDate"] = df["Visite_Datum (dd.mm.yyyy)"]
    df["StartETI"] = df["StartETI (dd.mm.yyyy)"]
    df["Age"] = to_numeric_series(df["Alter (Jahre)"])
    df["Sex"] = df["Geschlecht (m/f)"].map(normalize_sex)
    df["BMI"] = to_numeric_series(df["BMI"])
    df["FEV1pp"] = to_numeric_series(df["FEV1_pred"])
    df["MEF25"] = to_numeric_series(df["MEF25_pred"])
    df["LCI"] = to_numeric_series(df["LCI_2.5"])
    df["SweatCl"] = to_numeric_series(df["Schweißtest"])
    df["percentile_BMI"] = to_numeric_series(df["BMI_Perzentile"])
    df["Sample_Type"] = df["Material (Sputum, Rachenabstrich)"].map(normalize_sample_type)
    df["Raw_Sample_Type"] = df["Material (Sputum, Rachenabstrich)"]
    df["Sample_Type_model"] = df["Sample_Type"].map(collapse_sample_type)
    df["VisitNumber"] = pd.to_numeric(df[tp_col].astype(str).str.extract(r"V(\d+)", expand=False), errors="coerce")
    return df.loc[df["VisitNumber"].notna()].copy()


def load_cf_2to5_heidelberg() -> pd.DataFrame:
    df = pd.read_excel(CF_2TO5_HEIDELBERG_FILE, sheet_name="KaftrioFacts 2-5", header=5)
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
            percentile_bmi = row.get(block_col("BMI Perzentile", block))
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
                    "SourceFile": CF_2TO5_HEIDELBERG_FILE.name,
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
                    "percentile_BMI": pd.to_numeric(str(percentile_bmi).replace(",", "."), errors="coerce")
                    if pd.notna(percentile_bmi)
                    else np.nan,
                    "Sample_Type": sample_type,
                    "Sample_Type_model": collapse_sample_type(sample_type),
                    "Raw_Sample_Type": sample_type,
                    "VisitNumber": float(block + 1),
                }
            )
    out = pd.DataFrame.from_records(records)
    out["Age"] = (out["VisitDate"] - out["Birthdate"]).dt.days / 365.25
    return out


def load_cf_2to5() -> pd.DataFrame:
    required = [CF_2TO5_GIESSEN_FILE, CF_2TO5_HANNOVER_FILE, CF_2TO5_HEIDELBERG_FILE]
    if not all(path.exists() for path in required):
        return pd.DataFrame()
    cf_2to5 = pd.concat(
        [load_cf_2to5_giessen(), load_cf_2to5_hannover(), load_cf_2to5_heidelberg()],
        ignore_index=True,
        sort=False,
    )
    cf_2to5["Age"] = cf_2to5["Age"].where(
        cf_2to5["Age"].notna(),
        (cf_2to5["VisitDate"] - cf_2to5["Birthdate"]).dt.days / 365.25,
    )
    cf_2to5["Days_RelativeTo_ETI"] = (cf_2to5["VisitDate"] - cf_2to5["StartETI"]).dt.days
    cf_2to5["Visit"] = cf_2to5["VisitNumber"].apply(lambda x: f"V{int(x)}" if pd.notna(x) else np.nan)
    cf_2to5["Timepoint"] = pd.to_numeric(cf_2to5["VisitNumber"], errors="coerce").map(VISIT_TO_TIMEPOINT)
    cf_2to5["Sample_Type_model"] = cf_2to5["Sample_Type"].map(collapse_sample_type)
    cf_2to5["Sample_ID"] = cf_2to5.apply(
        lambda row: f"{row['Pseudonym']}_V{int(row['VisitNumber'])}"
        if pd.notna(row["Pseudonym"]) and pd.notna(row["VisitNumber"])
        else np.nan,
        axis=1,
    )
    return cf_2to5


def load_generic_metadata() -> pd.DataFrame:
    df = pd.read_excel(GENERIC_META_FILE)
    df = clean_strings(df)
    if "sample" not in df.columns:
        raise ValueError("metadata.xlsx is missing 'sample' column.")
    df = df.rename(columns={"sample": "Sample_ID"})
    rename_map = {}
    for col in df.columns:
        if col == "Sample_ID":
            continue
        if col == "disease":
            rename_map[col] = "meta_disease"
        elif col == "sample_type":
            rename_map[col] = "meta_sample_type"
        elif col == "location":
            rename_map[col] = "meta_location"
        else:
            rename_map[col] = f"meta_{col}"
    df = df.rename(columns=rename_map)
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()
    return df


def build_cf_clinical_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    cf_6to11 = load_cf_6to11()
    cf_12plus = load_cf_12plus()
    cf_2to5 = load_cf_2to5()

    date_cols = ["Birthdate", "VisitDate", "StartETI"]
    cf_6to11 = parse_dates(cf_6to11, date_cols)
    cf_12plus = parse_dates(cf_12plus, date_cols)

    frames = [cf_6to11, cf_12plus]
    if not cf_2to5.empty:
        frames.append(cf_2to5)

    cf_clinical_combined = pd.concat(frames, ignore_index=True, sort=False)

    if "Birthdate" in cf_clinical_combined.columns and "VisitDate" in cf_clinical_combined.columns:
        age = (cf_clinical_combined["VisitDate"] - cf_clinical_combined["Birthdate"]).dt.days / 365.25
        if "Age" in cf_clinical_combined.columns:
            cf_clinical_combined["Age"] = cf_clinical_combined["Age"].combine_first(age)
        else:
            cf_clinical_combined["Age"] = age

    if "StartETI" in cf_clinical_combined.columns and "VisitDate" in cf_clinical_combined.columns:
        days = (cf_clinical_combined["VisitDate"] - cf_clinical_combined["StartETI"]).dt.days
        if "Days_RelativeTo_ETI" in cf_clinical_combined.columns:
            cf_clinical_combined["Days_RelativeTo_ETI"] = cf_clinical_combined["Days_RelativeTo_ETI"].combine_first(days)
        else:
            cf_clinical_combined["Days_RelativeTo_ETI"] = days

    cf_clinical_combined["VisitNumber"] = pd.to_numeric(cf_clinical_combined.get("VisitNumber", np.nan), errors="coerce")
    cf_clinical_combined["Timepoint"] = cf_clinical_combined["VisitNumber"].map(VISIT_TO_TIMEPOINT)
    cf_clinical_combined["Visit"] = cf_clinical_combined["VisitNumber"].apply(lambda x: f"V{int(x)}" if pd.notna(x) else np.nan)

    if "Pseudonym" not in cf_clinical_combined.columns:
        cf_clinical_combined["Pseudonym"] = np.nan
    if "ParticipantID" in cf_clinical_combined.columns:
        mask = cf_clinical_combined["Pseudonym"].isna()
        cf_clinical_combined.loc[mask, "Pseudonym"] = cf_clinical_combined.loc[mask, "ParticipantID"].apply(extract_pseudonym)
    mask = cf_clinical_combined["Pseudonym"].isna()
    cf_clinical_combined.loc[mask, "Pseudonym"] = cf_clinical_combined.loc[mask, "Sample_ID"].apply(extract_pseudonym)

    if "Sample_Type" in cf_clinical_combined.columns:
        cf_clinical_combined["Sample_Type"] = cf_clinical_combined["Sample_Type"].map(normalize_sample_type)
    if "Sample_Type_model" not in cf_clinical_combined.columns:
        cf_clinical_combined["Sample_Type_model"] = cf_clinical_combined.get("Sample_Type")
    cf_clinical_combined["Sample_Type_model"] = cf_clinical_combined["Sample_Type_model"].map(collapse_sample_type)

    try:
        meta = load_generic_metadata()
        cf_clinical_combined = cf_clinical_combined.merge(meta, on="Sample_ID", how="left")
    except FileNotFoundError:
        pass

    for col in ["Sample_ID", "ParticipantID", "Pseudonym", "Site", "Sample_Type", "Sample_Type_model"]:
        if col in cf_clinical_combined.columns:
            cf_clinical_combined[col] = cf_clinical_combined[col].astype(str).str.strip().replace({"nan": np.nan})

    cf_clinical_combined = cf_clinical_combined.drop_duplicates(subset=["Sample_ID"], keep="first").reset_index(drop=True)

    combined_path = CLINICAL_INTERIM_DIR / "cf_clinical_combined_full.csv"
    cf_clinical_combined.to_csv(combined_path, index=False)

    common_cols = [
        "Sample_ID",
        "ParticipantID",
        "Pseudonym",
        "Site",
        "Birthdate",
        "Sex",
        "VisitDate",
        "StartETI",
        "BMI",
        "FEV1pp",
        "MEF25",
        "SweatCl",
        "LCI",
        "percentile_BMI",
        "Cohort",
        "Sample_Type",
        "Sample_Type_model",
        "Age",
        "Days_RelativeTo_ETI",
        "VisitNumber",
        "Visit",
        "Timepoint",
        "meta_disease",
        "meta_sample_type",
        "meta_location",
    ]
    common_cols_present = [c for c in common_cols if c in cf_clinical_combined.columns]
    cf_clinical_common = cf_clinical_combined.reindex(columns=common_cols_present)

    common_path = CLINICAL_INTERIM_DIR / "cf_clinical_commoncols.csv"
    cf_clinical_common.to_csv(common_path, index=False)
    return cf_clinical_combined, cf_clinical_common


if __name__ == "__main__":
    combined, common = build_cf_clinical_tables()
    print("Built CF clinical tables.")
    print(f" Combined full shape: {combined.shape}")
    print(f" Common cols shape:   {common.shape}")
    print(f" Writing files to: {CLINICAL_INTERIM_DIR}")
