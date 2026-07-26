from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

ID_COL = "Pseudonym"
SPLIT_COL = "eval_split"
DEFAULT_VERSION = "Setup-A"
TABLE_GLOB = "train_setup_a__*.parquet"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a frozen patient-level split map for Setup-A.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--data-dir", type=Path, default=None, help="Override processed Setup-A directory.")
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-holdout-per-stratum", type=int, default=1)
    return p.parse_args()


def _processed_dir(version: str) -> Path:
    vn = version.strip().upper()
    if vn in {"V0", "LEGACY"}:
        return PROCESSED_ROOT
    return PROCESSED_ROOT / version


def _mode_or_unknown(series: pd.Series) -> str:
    vals = series.dropna().astype(str)
    if vals.empty:
        return "unknown"
    mode_vals = vals.mode(dropna=True)
    return str(mode_vals.iloc[0]) if not mode_vals.empty else "unknown"


def main() -> None:
    args = _parse_args()
    data_dir = args.data_dir or _processed_dir(args.version)
    tables = sorted(data_dir.glob(TABLE_GLOB))
    if not tables:
        raise FileNotFoundError(f"No {TABLE_GLOB} tables found in {data_dir}. Run build_setup_a.py first.")

    frames = [pd.read_parquet(path) for path in tables]
    stacked = pd.concat(frames, ignore_index=True, sort=False)
    if ID_COL not in stacked.columns or "cohort" not in stacked.columns:
        raise ValueError("Setup-A tables must contain Pseudonym and cohort columns.")

    secr_avail = pd.to_numeric(stacked.get("secr__panel_available"), errors="coerce").fillna(0).gt(0)
    work = stacked.assign(_has_secretome=secr_avail.astype(bool))

    patient_df = (
        work.groupby(ID_COL, as_index=False)
        .agg(
            cohort=("cohort", _mode_or_unknown),
            site_mode=("site_current", _mode_or_unknown),
            sample_type_mode=("sample_type_mode", _mode_or_unknown),
            n_rows=("row_id", "nunique"),
            n_prev_samples=("prev_sample_id", "nunique"),
            n_next_samples=("next_sample_id", "nunique"),
            has_secretome_any=("_has_secretome", "max"),
        )
    )
    patient_df["has_secretome_any"] = patient_df["has_secretome_any"].astype(bool)
    patient_df[SPLIT_COL] = "trainval"

    if not (0.0 < float(args.holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")

    rng = np.random.default_rng(int(args.seed))
    strata_cols = ["cohort", "has_secretome_any"]
    for _, grp in patient_df.groupby(strata_cols, sort=True, dropna=False):
        idx = grp.index.to_numpy()
        n_pat = len(idx)
        if n_pat < 2:
            continue
        n_holdout = max(int(round(n_pat * float(args.holdout_fraction))), int(args.min_holdout_per_stratum))
        n_holdout = min(n_holdout, n_pat - 1)
        chosen = rng.choice(idx, size=n_holdout, replace=False)
        patient_df.loc[chosen, SPLIT_COL] = "holdout"

    out_map = data_dir / "setup_a_patient_split_map.csv"
    out_qc = data_dir / "setup_a_split_map_qc_report.csv"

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
    for (cohort, has_secretome, split), g in patient_df.groupby(["cohort", "has_secretome_any", SPLIT_COL], dropna=False):
        suffix = "with_secretome" if bool(has_secretome) else "without_secretome"
        qc_rows.append({"metric": f"patients::{cohort}::{suffix}::{split}", "value": int(len(g))})
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)

    print(f"[ok] wrote {out_map}")
    print(f"[ok] wrote {out_qc}")
    print(
        f"Patients: total={len(patient_df)} trainval={(patient_df[SPLIT_COL] == 'trainval').sum()} "
        f"holdout={(patient_df[SPLIT_COL] == 'holdout').sum()}"
    )


if __name__ == "__main__":
    main()
