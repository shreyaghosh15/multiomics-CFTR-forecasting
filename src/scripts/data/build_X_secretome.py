"""
build_X_secretome.py

Build per-visit secretome feature tables keyed by Pseudonym.

Inputs:
  data/processed/master_index.parquet
  data/interim/secretomics/secretome_log2_observed.csv   (NaN for non-detects preferred)
  data/interim/secretomics/secretome_log2_imputed.csv    (optional; for later use)

Outputs (for each visit Vx):
  data/processed/X_secretome__Vx__obs.parquet
  data/processed/X_secretome__Vx__imp.parquet            (only if input exists)

Notes:
- Filters by visit via master_index (and keeps one sample per patient deterministically)
- Observed table includes:
    secr__<marker>_log2 and secr__<marker>_detected (0/1)
- Imputed table includes:
    secr__<marker>_log2 plus any existing imputation indicator columns (if present)
"""

import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = "Setup-B-pairwise-non-imputed"

MASTER_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "master_index.parquet"
OBS_PATH = PROJECT_ROOT / "data" / "interim" / "secretomics" / "secretome_log2_observed.csv"
IMP_PATH = PROJECT_ROOT / "data" / "interim" / "secretomics" / "secretome_log2_imputed.csv"
V1_ELIGIBLE_MARKERS_PATH = (
    PROJECT_ROOT
    / "results"
    / "EDA"
    / "V1"
    / "secretome"
    / "tables"
    / "q5_eligible_continuous_markers.csv"
)


ID_COL = "Pseudonym"
VISIT_COL = "Visit"
VALID_VISITS = ["V1", "V2", "V3", "V4", "V5"]
SAMPLE_ID_COL = "Sample_ID"

VALID_SUFFIX_SP = "_SP"
VALID_SUFFIX_TS = "_TS"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build baseline secretome feature tables.")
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


def _marker_stem(colname: str) -> str:
    if colname.lower().endswith("_log2"):
        return colname[:-5]
    return colname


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


def _detect_marker_cols(df: pd.DataFrame) -> list[str]:
    """
    Identify marker columns in secretome tables.
    Excludes known identifier/meta columns if present.
    """
    exclude = {
        ID_COL, VISIT_COL, SAMPLE_ID_COL,
        "AgeGroup", "SampleType", "LabID", "PathogenStatus",
        "Cohort", "Cohort_source", "is_duplicate", "dup_group_id",
    }
    flag_suffixes = ("_imputed", "_imputed_flag", "_flag", "_indicator")

    # Markers are the log2 value columns; keep anything that looks like a marker value
    marker_cols = []
    for c in df.columns:
        if c in exclude:
            continue
        lc = c.lower()
        if lc.endswith(flag_suffixes):
            continue
        # Prefer Calc_ConcNaNo_*_log2, but fallback to any *_log2 column
        if lc.startswith("calc_concnano_") or lc.endswith("_log2"):
            marker_cols.append(c)

    return marker_cols


def _v1_eligible_marker_stems() -> set[str]:
    if not V1_ELIGIBLE_MARKERS_PATH.exists():
        # Fallback to the key EDA decision if artifact is missing.
        return {
            "Calc_ConcNaNo_G_CSF",
            "Calc_ConcNaNo_GM_CSF",
            "Calc_ConcNaNo_IL_10",
            "Calc_ConcNaNo_IL_13",
            "Calc_ConcNaNo_IL_17",
            "Calc_ConcNaNo_IL_1ß",
            "Calc_ConcNaNo_IL_6",
            "Calc_ConcNaNo_IL_8",
            "Calc_ConcNaNo_MCP_1",
        }

    eligible = pd.read_csv(V1_ELIGIBLE_MARKERS_PATH, na_values=["", " "])
    if "marker" not in eligible.columns:
        raise ValueError(f"Expected 'marker' column in {V1_ELIGIBLE_MARKERS_PATH}")
    return set(eligible["marker"].dropna().astype(str).str.strip())


def _include_continuous_marker(version: str, marker_stem: str, v1_allowed: set[str]) -> bool:
    if version.strip().upper() != "V1":
        return True
    return marker_stem in v1_allowed


def build_observed(master_key: pd.DataFrame, visit: str, version: str, v1_allowed: set[str]) -> pd.DataFrame:
    obs = pd.read_csv(OBS_PATH, na_values=["", " "])

    required = {SAMPLE_ID_COL, ID_COL, VISIT_COL}
    missing = required - set(obs.columns)
    if missing:
        raise ValueError(f"Observed secretome missing required columns: {sorted(missing)}")

    obs = obs[obs[VISIT_COL] == visit].copy()
    obs = master_key.merge(obs, on=[SAMPLE_ID_COL, ID_COL], how="left")

    # choose one baseline sample per patient
    obs = _pick_one_sample_per_patient(obs)

    marker_cols = _detect_marker_cols(obs)
    if not marker_cols:
        raise ValueError("No marker columns detected in observed secretome table.")

    out = obs[[ID_COL]].copy()

    # Keep detected flags for all markers; keep continuous values based on version policy.
    for c in marker_cols:
        values = pd.to_numeric(obs[c], errors="coerce")
        stem = _marker_stem(c)

        if _include_continuous_marker(version, stem, v1_allowed):
            out[f"secr__{stem}_log2"] = values

        out[f"secr__{stem}_detected"] = values.notna().astype(int)

    return out


def build_imputed(master_key: pd.DataFrame, visit: str, version: str, v1_allowed: set[str]) -> pd.DataFrame:
    imp = pd.read_csv(IMP_PATH, na_values=["", " "])

    required = {SAMPLE_ID_COL, ID_COL, VISIT_COL}
    missing = required - set(imp.columns)
    if missing:
        raise ValueError(f"Imputed secretome missing required columns: {sorted(missing)}")

    imp = imp[imp[VISIT_COL] == visit].copy()
    imp = master_key.merge(imp, on=[SAMPLE_ID_COL, ID_COL], how="left")

    imp = _pick_one_sample_per_patient(imp)

    # markers (log2 values)
    marker_cols = _detect_marker_cols(imp)
    if not marker_cols:
        raise ValueError("No marker columns detected in imputed secretome table.")

    out = imp[[ID_COL]].copy()
    for c in marker_cols:
        stem = _marker_stem(c)
        if _include_continuous_marker(version, stem, v1_allowed):
            out[f"secr__{stem}_log2"] = pd.to_numeric(imp[c], errors="coerce")

    # keep any imputation indicator columns if they exist
    flag_cols = [c for c in imp.columns if c.lower().endswith(("_imputed", "_flag", "_indicator"))]
    for c in flag_cols:
        out[f"secr__{c}"] = imp[c]

    return out


def main() -> None:
    args = _parse_args()
    out_dir = _processed_root(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_allowed = _v1_eligible_marker_stems()
    master = pd.read_parquet(MASTER_INDEX_PATH)

    required_master = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "has_secr"}
    missing_master = required_master - set(master.columns)
    if missing_master:
        raise ValueError(f"master_index missing required columns: {sorted(missing_master)}")

    visits = [v for v in args.visits if v in VALID_VISITS]
    if not visits:
        raise ValueError("No valid visits provided. Use visits from V1..V5.")

    for visit in visits:
        out_obs = out_dir / f"X_secretome__{visit}__obs.parquet"
        out_imp = out_dir / f"X_secretome__{visit}__imp.parquet"

        master_key = master[(master[VISIT_COL] == visit) & (master["has_secr"].astype(bool))][
            [SAMPLE_ID_COL, ID_COL]
        ].dropna().drop_duplicates()

        if master_key.empty:
            print(f"[skip] No secretome rows for {visit}")
            continue

        X_obs = build_observed(master_key, visit, args.version, v1_allowed)
        X_obs.to_parquet(out_obs, index=False)
        print(f"Done. Wrote {out_obs}")
        print(f"Patients ({visit} with secretome): {X_obs[ID_COL].nunique()}")
        print(f"Features (observed): {X_obs.shape[1] - 1}")

        if IMP_PATH.exists():
            X_imp = build_imputed(master_key, visit, args.version, v1_allowed)
            X_imp.to_parquet(out_imp, index=False)
            print(f"Done. Wrote {out_imp}")
            print(f"Patients ({visit} with secretome, imputed): {X_imp[ID_COL].nunique()}")
            print(f"Features (imputed): {X_imp.shape[1] - 1}")


if __name__ == "__main__":
    main()
