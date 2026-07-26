"""
Build a frozen patient-level split map for Setup-D 4A TabPFN tables.

Outputs (under data/processed/Setup-D/tabpfn/):
- setup_d_patient_split_map.csv
- setup_d_split_map_qc_report.csv

Notes:
- Splits are patient-level only.
- Holdout sampling is stratified by cohort and observed secretome availability.
- The split universe is the union of patients present in the produced
  `train_tabpfn__*.parquet` tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETUP_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-D" / "tabpfn"
ID_COL = "Pseudonym"
SPLIT_COL = "eval_split"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build patient-level split map for Setup-D 4A TabPFN.")
    p.add_argument("--setup-d-dir", type=Path, default=DEFAULT_SETUP_DIR)
    p.add_argument("--tables-dir", type=Path, default=None)
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-holdout-per-stratum", type=int, default=1)
    return p.parse_args()


def _mode_or_unknown(series: pd.Series) -> str:
    vals = series.dropna().astype(str).str.strip()
    if vals.empty:
        return "unknown"
    mode_vals = vals.mode(dropna=True)
    return str(mode_vals.iloc[0]) if not mode_vals.empty else "unknown"


def main() -> None:
    args = _parse_args()
    setup_dir = args.setup_d_dir
    setup_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = args.tables_dir or (setup_dir / "tabpfn-training")
    if not tables_dir.exists():
        raise FileNotFoundError(f"TabPFN tables directory not found: {tables_dir}")

    table_paths = sorted(tables_dir.glob("train_tabpfn__*.parquet"))
    if not table_paths:
        raise FileNotFoundError(f"No train_tabpfn__*.parquet files found in {tables_dir}")

    frames: list[pd.DataFrame] = []
    for path in table_paths:
        df = pd.read_parquet(path)
        keep_cols = [
            c
            for c in [
                ID_COL,
                "cohort",
                "site",
                "sample_type_mode",
                "prev_sample_id",
                "next_sample_id",
                "secr__panel_available",
            ]
            if c in df.columns
        ]
        if ID_COL not in keep_cols or "cohort" not in keep_cols:
            raise ValueError(f"{path.name} missing required patient metadata columns.")
        frames.append(df[keep_cols].copy())

    stacked = pd.concat(frames, ignore_index=True)
    if stacked.empty:
        raise ValueError("No rows found across TabPFN training tables.")

    if "secr__panel_available" in stacked.columns:
        stacked["has_secretome_any_row"] = (
            pd.to_numeric(stacked["secr__panel_available"], errors="coerce").fillna(0.0).gt(0)
        )
    else:
        stacked["has_secretome_any_row"] = False

    patient_df = (
        stacked.groupby(ID_COL, as_index=False)
        .agg(
            cohort=("cohort", _mode_or_unknown),
            site_mode=("site", _mode_or_unknown) if "site" in stacked.columns else ("cohort", lambda s: "unknown"),
            sample_type_mode=("sample_type_mode", _mode_or_unknown)
            if "sample_type_mode" in stacked.columns
            else ("cohort", lambda s: "unknown"),
            n_rows=(ID_COL, "size"),
            n_prev_samples=("prev_sample_id", "nunique") if "prev_sample_id" in stacked.columns else (ID_COL, "size"),
            n_next_samples=("next_sample_id", "nunique") if "next_sample_id" in stacked.columns else (ID_COL, "size"),
            has_secretome_any=("has_secretome_any_row", "max"),
        )
        .reset_index(drop=True)
    )

    if patient_df[ID_COL].duplicated().any():
        raise RuntimeError("Duplicate patients in Setup-D split map.")

    if not (0.0 < float(args.holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")

    rng = np.random.default_rng(int(args.seed))
    patient_df[SPLIT_COL] = "trainval"
    for _, grp in patient_df.groupby(["cohort", "has_secretome_any"], sort=True, dropna=False):
        idx = grp.index.to_numpy()
        n_pat = len(idx)
        if n_pat < 2:
            continue
        n_holdout = max(int(round(n_pat * float(args.holdout_fraction))), int(args.min_holdout_per_stratum))
        n_holdout = min(n_holdout, n_pat - 1)
        chosen = rng.choice(idx, size=n_holdout, replace=False)
        patient_df.loc[chosen, SPLIT_COL] = "holdout"

    out_map = setup_dir / "setup_d_patient_split_map.csv"
    out_qc = setup_dir / "setup_d_split_map_qc_report.csv"

    patient_df = patient_df.sort_values(["cohort", "has_secretome_any", SPLIT_COL, ID_COL]).reset_index(drop=True)
    patient_df.to_csv(out_map, index=False)

    qc_rows: list[dict[str, object]] = [
        {"metric": "n_patients_total", "value": int(len(patient_df))},
        {"metric": "n_patients_trainval", "value": int((patient_df[SPLIT_COL] == "trainval").sum())},
        {"metric": "n_patients_holdout", "value": int((patient_df[SPLIT_COL] == "holdout").sum())},
        {"metric": "n_patients_with_secretome", "value": int(patient_df["has_secretome_any"].sum())},
        {"metric": "seed", "value": int(args.seed)},
        {"metric": "holdout_fraction", "value": float(args.holdout_fraction)},
    ]
    for (cohort, has_secretome, split), grp in patient_df.groupby(["cohort", "has_secretome_any", SPLIT_COL], dropna=False):
        suffix = "with_secretome" if bool(has_secretome) else "without_secretome"
        qc_rows.append({"metric": f"patients::{cohort}::{suffix}::{split}", "value": int(len(grp))})
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)

    print(f"[ok] wrote {out_map}")
    print(f"[ok] wrote {out_qc}")
    print(
        f"Patients: total={len(patient_df)} trainval={(patient_df[SPLIT_COL] == 'trainval').sum()} "
        f"holdout={(patient_df[SPLIT_COL] == 'holdout').sum()}"
    )


if __name__ == "__main__":
    main()
