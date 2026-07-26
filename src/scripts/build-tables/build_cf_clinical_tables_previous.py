"""
build_cf_clinical_tables.py

Combining and harmonising CF clinical metadata for:
- 6–11 years ETI cohort
- 12+ years ETI cohort

Adding:
- Cohort label
- Parsed dates
- Age at visit
- Days_RelativeTo_ETI
- VisitNumber (V1–V5)
- Timepoint (baseline, 3m, 12m, 24m, 60m)
- Optional metadata (disease, sample_type, location) from metadata.xlsx

Writing (to data/interim/clinical/):
- cf_clinical_combined_full.csv (all columns from both clinical files + derived fields)
- cf_clinical_commoncols.csv (subset with commonly used fields)
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import re

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DATA_ROOT = Path("../../data/raw/metadata")
DATA_INTERIM = Path("../../data/interim")

CLINICAL_INTERIM_DIR = DATA_INTERIM / "clinical"
CLINICAL_INTERIM_DIR.mkdir(parents=True, exist_ok=True)

CF_6TO11_FILE = DATA_ROOT / "cf_6-11_metadata_IR.xlsx"
CF_12PLUS_FILE = DATA_ROOT / "cf_12+_metadata.xlsx"
GENERIC_META_FILE = DATA_ROOT / "metadata.xlsx"

MISSING_TOKENS = ["NA", "N/A", " ", "", ".", "-", "nan", "NaN"]

# Mapping VisitNumber → Timepoint label (from the email)
VISIT_TO_TIMEPOINT = {
    1: "baseline",
    2: "3m",
    3: "12m",
    4: "24m",
    5: "60m",}

# Helpers

def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Stripping whitespace and converting common missing tokens to NaN for all object columns."""
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace(MISSING_TOKENS, np.nan)
    return df


def parse_dates(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Parsing date columns with dayfirst=True and keeping NaT on errors."""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce")
    return df


def extract_visit_from_sample_id(sample_id: str) -> Optional[int]:
    """
    Extracting VisitNumber from Sample_ID strings like:
      - 'KP36_V1'
      - 'CF_01_V1_SP'
      - 'KP06_V4', etc.

    Returning an integer (1–5) or None if nothing is found.
    """
    if not isinstance(sample_id, str):
        return None

    match = re.search(r"V([1-5])", sample_id.upper())
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def extract_pseudonym(identifier: str) -> Optional[str]:
    """
    Extracting Pseudonym (patient ID) from ParticipantID or Sample_ID.
    
    Looks for patterns like:
      - KP01, KP36 (KP + digits)
      - X01, X02 (X + digits)
      - CF_01 (CF_ + digits)
    
    The pattern can appear anywhere in the string.
    Returns the first match or None.
    """
    if not isinstance(identifier, str) or pd.isna(identifier):
        return None
    
    # Match common pseudonym patterns: KP01, X01, CF_01, etc.
    match = re.search(r"(KP\d+|X\d+|CF_\d+)", identifier, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    return None


# Loading and harmonising cohort-specific metadata

def load_cf_6to11() -> pd.DataFrame:
    """Loading and standardising 6–11 CF cohort metadata while keeping all columns."""
    df = pd.read_excel(CF_6TO11_FILE)
    df = clean_strings(df)

    # Renaming selected columns to common names and keeping all others
    rename_map = {
        "Standort": "Site",
        "Pseudonym": "ParticipantID",
        "Geburtsdatum": "Birthdate",
        "Geschlecht": "Sex",
        "Visite_Datum": "VisitDate",
        "FEV1pred": "FEV1pp",
        "Sweat chloride": "SweatCl",
        "Sweat chloride_Datum": "SweatClDate",}
    df = df.rename(columns=rename_map)

    df["Cohort"] = "CF_6to11"

    # Ensuring Sample_ID exists and is stripped
    if "Sample_ID" not in df.columns:
        raise ValueError("cf_6-11 metadata is missing 'Sample_ID' column.")
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()

    # Adding Sample_Type as NaN if not present
    if "Sample_Type" not in df.columns:
        df["Sample_Type"] = np.nan

    # Deriving VisitNumber from Sample_ID (e.g. KP36_V1 → 1)
    df["VisitNumber"] = df["Sample_ID"].apply(extract_visit_from_sample_id)

    return df


def load_cf_12plus() -> pd.DataFrame:
    """Loading and standardising 12+ CF cohort metadata while keeping all columns."""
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
        "LCI_2.5": "LCI",}
    df = df.rename(columns=rename_map)

    df["Cohort"] = "CF_12plus"

    # Ensuring Sample_ID exists and is stripped
    if "Sample_ID" not in df.columns:
        raise ValueError("cf_12+ metadata is missing 'Sample_ID' column.")
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()

    # Filling VisitNumber by preferring explicit Visit and falling back to Sample_ID parsing
    if "Visit" in df.columns:
        visit_numeric = pd.to_numeric(df["Visit"], errors="coerce")
        df["VisitNumber"] = visit_numeric
        mask = df["VisitNumber"].isna() & df["Sample_ID"].notna()
        df.loc[mask, "VisitNumber"] = df.loc[mask, "Sample_ID"].apply(
            extract_visit_from_sample_id)
        # Dropping the original Visit column and creating a new one
        df = df.drop(columns=["Visit"])
    else:
        df["VisitNumber"] = df["Sample_ID"].apply(extract_visit_from_sample_id)

    return df


def load_generic_metadata() -> pd.DataFrame:
    """
    Loading generic metadata.xlsx with columns like:
    - sample, disease, sample_type, location

    Renaming 'sample' to 'Sample_ID' and prefixing the rest to avoid collisions.
    """
    df = pd.read_excel(GENERIC_META_FILE)
    df = clean_strings(df)

    if "sample" not in df.columns:
        raise ValueError("metadata.xlsx is missing 'sample' column.")

    df = df.rename(columns={"sample": "Sample_ID"})

    # Prefixing non-ID columns to keep clinical columns distinct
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
    """
    Building and saving CF clinical tables:
    - Combined full table
    - Common columns view

    Returning (combined_full, commoncols).
    """
    # Loading cohort-specific metadata
    cf_6to11 = load_cf_6to11()
    cf_12plus = load_cf_12plus()

    # Parsing date columns
    date_cols = ["Birthdate", "VisitDate", "StartETI"]
    cf_6to11 = parse_dates(cf_6to11, date_cols)
    cf_12plus = parse_dates(cf_12plus, date_cols)

    # Concatenating both cohorts and keeping all columns
    cf_clinical_combined = pd.concat(
        [cf_6to11, cf_12plus],
        ignore_index=True,
        sort=False,)

    # Computing Age and Days_RelativeTo_ETI (used as auxiliary variables, not for defining Timepoint)
    if "Birthdate" in cf_clinical_combined.columns and "VisitDate" in cf_clinical_combined.columns:
        cf_clinical_combined["Age"] = (
            cf_clinical_combined["VisitDate"] - cf_clinical_combined["Birthdate"]).dt.days / 365.25

    if "StartETI" in cf_clinical_combined.columns and "VisitDate" in cf_clinical_combined.columns:
        cf_clinical_combined["Days_RelativeTo_ETI"] = (
            cf_clinical_combined["VisitDate"] - cf_clinical_combined["StartETI"]).dt.days

    # Mapping VisitNumber to Timepoint (V1–V5 → baseline, 3m, 12m, 24m, 60m)
    cf_clinical_combined["VisitNumber"] = pd.to_numeric(
        cf_clinical_combined.get("VisitNumber", np.nan), errors="coerce")
    cf_clinical_combined["Timepoint"] = cf_clinical_combined["VisitNumber"].map(VISIT_TO_TIMEPOINT)

    # Adding Visit column (V1, V2, ..., V5) from VisitNumber
    cf_clinical_combined["Visit"] = cf_clinical_combined["VisitNumber"].apply(
        lambda x: f"V{int(x)}" if pd.notna(x) else np.nan)

    # Extracting Pseudonym (clean patient ID) from ParticipantID or Sample_ID
    cf_clinical_combined["Pseudonym"] = cf_clinical_combined["ParticipantID"].apply(extract_pseudonym)
    # Fallback to Sample_ID if ParticipantID didn't yield a match
    mask = cf_clinical_combined["Pseudonym"].isna()
    cf_clinical_combined.loc[mask, "Pseudonym"] = cf_clinical_combined.loc[mask, "Sample_ID"].apply(extract_pseudonym)

    # Merging generic metadata (if available)
    try:
        meta = load_generic_metadata()
        cf_clinical_combined = cf_clinical_combined.merge(meta,
            on="Sample_ID",
            how="left",)
    except FileNotFoundError:
        # Skipping metadata merge when metadata.xlsx is not present
        pass

    # Normalising identifiers by stripping whitespace
    for col in ["Sample_ID", "ParticipantID", "Site", "Sample_Type"]:
        if col in cf_clinical_combined.columns:
            cf_clinical_combined[col] = cf_clinical_combined[col].astype(str).str.strip()

    # Writing the full combined table (main artifact; all columns retained)
    combined_path = CLINICAL_INTERIM_DIR / "cf_clinical_combined_full.csv"
    cf_clinical_combined.to_csv(combined_path, index=False)

    # Building a common-columns view including Pseudonym, VisitNumber, Visit, and Timepoint
    common_cols = ["Sample_ID", "ParticipantID", "Pseudonym", "Site", "Birthdate", "Sex",
        "VisitDate", "StartETI",
        "BMI", "FEV1pp", "MEF25", "SweatCl", "LCI", "Cohort",
        "Sample_Type", "Age", "Days_RelativeTo_ETI",
        "VisitNumber", "Visit", "Timepoint",]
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