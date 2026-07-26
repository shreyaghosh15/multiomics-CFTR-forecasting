"""
build_master_index.py

Purpose: Create the canonical "index spine" used everywhere
"""

import argparse
from pathlib import Path
import pandas as pd
import re

# Paths anchored to repo root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# Input paths
CLINICAL_PATH = DATA_INTERIM / "clinical" / "cf_clinical_commoncols.csv"
METAGENOME_PATH = DATA_INTERIM / "microbiome" / "cf_alpha_diversity.csv"
SECRETOME_PATH = DATA_INTERIM / "secretomics" / "secretome_clean_qcpass.csv"

DEFAULT_VERSION = "LEGACY"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build master_index spine")
    p.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help="Output subfolder under data/processed (use LEGACY/V0 to write to data/processed root).",
    )
    return p.parse_args()


def _processed_root(version: str) -> Path:
    version_norm = version.strip().upper()
    if version_norm in {"LEGACY", "V0"}:
        return DATA_PROCESSED
    return DATA_PROCESSED / version

def parse_sample_type(sample_id: str) -> str:
    """Extract sample type from Sample_ID (expects _SP or _TS)"""
    sample_id = sample_id.upper()
    if sample_id.endswith("_SP"):
        return "sputum"
    if sample_id.endswith("_TS"):
        return "throatswab"
    return "unknown"


def main():
    args = _parse_args()
    output_dir = _processed_root(args.version)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "master_index.parquet"

    clin = pd.read_csv(CLINICAL_PATH)
    meta = pd.read_csv(METAGENOME_PATH)
    secr = pd.read_csv(SECRETOME_PATH)

    # Keep only required columns
    clin = clin[["Sample_ID", "Pseudonym", "Visit"]].drop_duplicates()
    meta = meta[["Sample_ID"]].drop_duplicates()
    secr = secr[["Sample_ID", "Pseudonym", "Visit"]].drop_duplicates()

    # Merge
    all_samples = (
        pd.concat(
            [
                clin[["Sample_ID"]],
                meta[["Sample_ID"]],
                secr[["Sample_ID"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates()
    )

    master = all_samples.merge(clin, on="Sample_ID", how="left", suffixes=("", "_clin"))
    master = master.merge(
        secr[["Sample_ID", "Pseudonym", "Visit"]],
        on="Sample_ID",
        how="left",
        suffixes=("", "_secr"),
    )

    # Prefer clinical values if present
    master["Pseudonym"] = master["Pseudonym"].combine_first(master["Pseudonym_secr"])
    master["Visit"] = master["Visit"].combine_first(master["Visit_secr"])

    master.drop(columns=["Pseudonym_secr", "Visit_secr"], inplace=True)

    # Presence flags
    master["has_clin"] = master["Sample_ID"].isin(clin["Sample_ID"])
    master["has_meta"] = master["Sample_ID"].isin(meta["Sample_ID"])
    master["has_secr"] = master["Sample_ID"].isin(secr["Sample_ID"])

    
    # Parse sample type
    master["SampleType"] = master["Sample_ID"].apply(parse_sample_type)

    # Validation
    VALID_VISITS = {"V1", "V2", "V3", "V4", "V5"}

    # If Visit is present, it must be valid
    invalid_visits = master.loc[master["Visit"].notna() & ~master["Visit"].isin(VALID_VISITS)]
    if not invalid_visits.empty:
        raise ValueError(
            f"Invalid Visit labels found (non-null Visit not in {sorted(VALID_VISITS)}):\n"
            f"{invalid_visits[['Sample_ID', 'Visit']].head(50)}"
        )

    # For clinical or secretome rows, Visit must exist (and thus be valid)
    missing_visit_required = master.loc[(master["has_clin"] | master["has_secr"]) & master["Visit"].isna()]
    if not missing_visit_required.empty:
        raise ValueError(
            "Visit is missing for samples that have clinical and/or secretome data:\n"
            f"{missing_visit_required[['Sample_ID', 'has_clin', 'has_secr']].head(50)}"
        )

    # Finalizing
    master = master.sort_values(["Pseudonym", "Visit"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(output_path, index=False)

    print(f"Done. Master_index written to {output_path}")
    print(master[["has_clin", "has_meta", "has_secr"]].mean().to_string())
    print("\nCounts:")
    print(master[["has_clin", "has_meta", "has_secr"]].sum().to_string())
    print(f"Total samples in master_index: {len(master)}")


if __name__ == "__main__":
    main()