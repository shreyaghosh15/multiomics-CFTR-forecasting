"""
Build time-based next-observation target rows from clinical targets.

Outputs (under data/processed/<version>/):
- timebased_pairs_index.parquet     (adjacent observation transitions per patient)
- timebased_targets_long.parquet    (one row per pair x target with y_prev/y_next/y_delta)
- timebased_targets_wide.parquet    (one row per pair with all target prev/next/delta columns)
- timebased_targets_qc_report.csv   (counts + duplicate handling summary)
- timebased_duplicate_resolution.csv (duplicate same-day/visit rows and chosen representative)

Notes:
- Uses Pseudonym + Days_RelativeTo_ETI ordering (continuous time).
- Resolves duplicate same-patient same-time rows deterministically (SP > TS > RA > other).
- Does not use visit deltas as tasks; outputs adjacent next-observation rows.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = "Setup-C-time"

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TARGET_COLS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]

VALID_VISIT_RE = re.compile(r"^V\d+$")
SAMPLETYPE_SUFFIX_PRIORITY = {
    "_SP": 0,
    "_TS": 1,
    "_RA": 2,
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build time-based next-observation target rows.")
    p.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version subfolder.")
    p.add_argument("--clinical-targets", type=Path, default=None)
    p.add_argument("--allow-missing-days", action="store_true", help="Allow missing Days_RelativeTo_ETI (default: fail).")
    p.add_argument(
        "--cohort-include-regex",
        default=r"CF_(?:12plus|6to11|2to5)$",
        help="Optional regex filter applied to Cohort in clinical targets (default keeps ETI 12+/6-11/2-5 naming).",
    )
    return p.parse_args()


def _processed_dir(version: str) -> Path:
    vn = version.strip().upper()
    if vn in {"LEGACY", "V0"}:
        return PROCESSED_ROOT
    return PROCESSED_ROOT / version


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _suffix_priority(sample_id: str) -> int:
    sid = str(sample_id).upper()
    for suffix, prio in SAMPLETYPE_SUFFIX_PRIORITY.items():
        if sid.endswith(suffix):
            return prio
    return 9


def _split_group_from_cohort(cohort: str) -> str:
    c = str(cohort)
    if c == "CF_12plus":
        return "internal_12plus"
    if c == "CF_6to11":
        return "external_6to11"
    if c == "CF_2to5":
        return "cohort_2to5"
    return "other"


def main() -> None:
    args = _parse_args()
    out_dir = _processed_dir(args.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    clinical_targets_path = args.clinical_targets or (out_dir / "clinical_targets_timebased.parquet")
    _require_exists(clinical_targets_path, "clinical targets timebased table")
    df = pd.read_parquet(clinical_targets_path)

    required = {SAMPLE_ID_COL, ID_COL, VISIT_COL, "Cohort", "Days_RelativeTo_ETI"}
    miss = required - set(df.columns)
    if miss:
        raise ValueError(f"clinical target table missing required columns: {sorted(miss)}")
    if not set(TARGET_COLS).intersection(df.columns):
        raise ValueError("No expected clinical target columns found.")
    if df[SAMPLE_ID_COL].duplicated().any():
        raise ValueError("clinical_targets_timebased has duplicate Sample_ID rows; expected one row per Sample_ID.")

    qc_rows: list[dict] = []
    qc_rows.append({"metric": "rows_input", "value": int(len(df))})
    qc_rows.append({"metric": "unique_sample_ids_input", "value": int(df[SAMPLE_ID_COL].nunique())})
    qc_rows.append({"metric": "unique_patients_input", "value": int(df[ID_COL].nunique())})

    if args.cohort_include_regex:
        before = len(df)
        df = df[df["Cohort"].astype(str).str.contains(args.cohort_include_regex, na=False, regex=True)].copy()
        qc_rows.append({"metric": "rows_before_cohort_filter", "value": int(before)})
        qc_rows.append({"metric": "rows_after_cohort_filter", "value": int(len(df))})
        if df.empty:
            raise ValueError("Cohort filter removed all rows in clinical targets.")

    missing_days = int(df["Days_RelativeTo_ETI"].isna().sum())
    qc_rows.append({"metric": "missing_days_relative_to_eti", "value": missing_days})
    if missing_days and not args.allow_missing_days:
        raise ValueError(
            f"Found {missing_days} rows with missing Days_RelativeTo_ETI. "
            "Use --allow-missing-days only if downstream row building explicitly handles missing times."
        )

    invalid_visits = int(
        (
            df[VISIT_COL].notna()
            & ~df[VISIT_COL].astype(str).str.strip().str.upper().str.match(VALID_VISIT_RE)
        ).sum()
    )
    qc_rows.append({"metric": "invalid_visit_labels", "value": invalid_visits})

    # Resolve duplicate same patient same time (or same visit fallback if days missing).
    work = df.copy()
    work["_sid_prio"] = work[SAMPLE_ID_COL].map(_suffix_priority)
    day_key = pd.to_numeric(work["Days_RelativeTo_ETI"], errors="coerce")
    work["_time_key"] = day_key
    work["_dedup_key"] = work[ID_COL].astype(str) + "||" + work["_time_key"].astype(str)
    if work["_time_key"].isna().any():
        miss_mask = work["_time_key"].isna()
        work.loc[miss_mask, "_dedup_key"] = work.loc[miss_mask, ID_COL].astype(str) + "||VISIT||" + work.loc[miss_mask, VISIT_COL].astype(str)

    dup_mask = work.duplicated(subset=["_dedup_key"], keep=False)
    dup_groups = work.loc[dup_mask].copy()
    qc_rows.append({"metric": "duplicate_same_time_rows_before_resolution", "value": int(len(dup_groups))})
    qc_rows.append({"metric": "duplicate_same_time_groups_before_resolution", "value": int(dup_groups["_dedup_key"].nunique()) if not dup_groups.empty else 0})

    work = (
        work.sort_values([ID_COL, "_time_key", "_sid_prio", SAMPLE_ID_COL], na_position="last")
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .copy()
    )
    qc_rows.append({"metric": "rows_after_duplicate_resolution", "value": int(len(work))})

    dup_resolution = pd.DataFrame()
    if not dup_groups.empty:
        chosen = work[[SAMPLE_ID_COL, "_dedup_key"]].rename(columns={SAMPLE_ID_COL: "chosen_sample_id"})
        dup_resolution = dup_groups.merge(chosen, on="_dedup_key", how="left")
        dup_resolution["is_chosen"] = dup_resolution[SAMPLE_ID_COL].astype(str) == dup_resolution["chosen_sample_id"].astype(str)
        keep_cols = [c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, "Days_RelativeTo_ETI", "Timepoint", "VisitNumber", "Cohort", "SampleType"] if c in dup_resolution.columns]
        dup_resolution = dup_resolution[keep_cols + [c for c in ["_sid_prio", "_dedup_key", "chosen_sample_id", "is_chosen"] if c in dup_resolution.columns]]

    # Sort deterministically for pair creation.
    work = work.sort_values([ID_COL, "Days_RelativeTo_ETI", SAMPLE_ID_COL]).reset_index(drop=True)

    # Monotonic-time check after duplicate handling.
    nonmono_patients = []
    for pid, g in work.groupby(ID_COL, sort=False):
        days = pd.to_numeric(g["Days_RelativeTo_ETI"], errors="coerce").to_numpy()
        if len(days) > 1 and np.any(np.diff(days) <= 0):
            nonmono_patients.append(str(pid))
    qc_rows.append({"metric": "patients_nonmonotonic_time_after_resolution", "value": int(len(nonmono_patients))})
    if nonmono_patients:
        raise ValueError(f"Found non-monotonic or tied times after duplicate resolution for patients: {nonmono_patients[:10]}")

    # Build adjacent pairs.
    pair_rows: list[dict] = []
    wide_rows: list[dict] = []
    long_rows: list[dict] = []
    row_counter = 0

    for pid, g in work.groupby(ID_COL, sort=False):
        g = g.sort_values("Days_RelativeTo_ETI").reset_index(drop=True)
        cohort_vals = g["Cohort"].dropna().astype(str).unique().tolist() if "Cohort" in g.columns else []
        if len(cohort_vals) > 1:
            # Keep but record; row-level pairs will assert consistency.
            qc_rows.append({"metric": f"multi_cohort_patient::{pid}", "value": len(cohort_vals)})
        baseline_idx = 0
        for i in range(len(g) - 1):
            prev = g.iloc[i]
            nxt = g.iloc[i + 1]
            if str(prev.get("Cohort", "")) != str(nxt.get("Cohort", "")):
                raise ValueError(
                    f"Cohort changed within patient trajectory for {pid}: {prev[SAMPLE_ID_COL]} ({prev.get('Cohort')}) -> {nxt[SAMPLE_ID_COL]} ({nxt.get('Cohort')})"
                )
            row_id = f"tr{row_counter:06d}"
            row_counter += 1
            pair = {
                "row_id": row_id,
                ID_COL: pid,
                "cohort": prev.get("Cohort"),
                "split_group": _split_group_from_cohort(prev.get("Cohort")),
                "n_obs_patient": int(len(g)),
                "prev_obs_index": int(i),
                "prev_sample_id": prev[SAMPLE_ID_COL],
                "next_sample_id": nxt[SAMPLE_ID_COL],
                "prev_visit": prev.get(VISIT_COL),
                "next_visit": nxt.get(VISIT_COL),
                "prev_timepoint": prev.get("Timepoint"),
                "next_timepoint": nxt.get("Timepoint"),
                "prev_days_relative_to_eti": float(prev["Days_RelativeTo_ETI"]),
                "next_days_relative_to_eti": float(nxt["Days_RelativeTo_ETI"]),
                "delta_days": float(nxt["Days_RelativeTo_ETI"] - prev["Days_RelativeTo_ETI"]),
                "baseline_sample_id": g.iloc[baseline_idx][SAMPLE_ID_COL],
                "baseline_days_relative_to_eti": float(g.iloc[baseline_idx]["Days_RelativeTo_ETI"]),
                "has_baseline_observation": bool(len(g) > 0),
            }
            pair_rows.append(pair)

            wide = dict(pair)
            for t in [c for c in TARGET_COLS if c in g.columns]:
                y_prev = pd.to_numeric(prev.get(t), errors="coerce")
                y_next = pd.to_numeric(nxt.get(t), errors="coerce")
                wide[f"{t}__prev"] = y_prev
                wide[f"{t}__next"] = y_next
                wide[f"{t}__delta"] = (y_next - y_prev) if (pd.notna(y_prev) and pd.notna(y_next)) else np.nan
                if pd.notna(y_next):
                    long_rows.append(
                        {
                            "row_id": row_id,
                            "target": t,
                            "y_prev": float(y_prev) if pd.notna(y_prev) else np.nan,
                            "y_next": float(y_next),
                            "y_delta": float(y_next - y_prev) if pd.notna(y_prev) else np.nan,
                            "has_y_prev": bool(pd.notna(y_prev)),
                        }
                    )
            wide_rows.append(wide)

    pairs_df = pd.DataFrame(pair_rows)
    targets_wide = pd.DataFrame(wide_rows)
    targets_long = pd.DataFrame(long_rows)

    if pairs_df.empty:
        raise ValueError("No adjacent next-observation pairs were created.")
    if pairs_df["row_id"].duplicated().any():
        raise RuntimeError("Duplicate row_id in timebased pairs index.")
    if targets_wide["row_id"].duplicated().any():
        raise RuntimeError("Duplicate row_id in timebased targets wide table.")

    qc_rows.extend(
        [
            {"metric": "n_pairs_rows", "value": int(len(pairs_df))},
            {"metric": "n_pairs_internal_12plus", "value": int((pairs_df["split_group"] == "internal_12plus").sum())},
            {"metric": "n_pairs_external_6to11", "value": int((pairs_df["split_group"] == "external_6to11").sum())},
            {"metric": "n_pairs_cohort_2to5", "value": int((pairs_df["split_group"] == "cohort_2to5").sum())},
            {"metric": "n_targets_long_rows", "value": int(len(targets_long))},
            {"metric": "n_targets_with_prev_available_rows", "value": int(targets_long["has_y_prev"].sum()) if not targets_long.empty else 0},
        ]
    )
    if not targets_long.empty:
        for t, g in targets_long.groupby("target"):
            qc_rows.append({"metric": f"n_rows_target::{t}", "value": int(len(g))})
            qc_rows.append({"metric": f"n_rows_target_with_prev::{t}", "value": int(g["has_y_prev"].sum())})

    out_pairs = out_dir / "timebased_pairs_index.parquet"
    out_long = out_dir / "timebased_targets_long.parquet"
    out_wide = out_dir / "timebased_targets_wide.parquet"
    out_qc = out_dir / "timebased_targets_qc_report.csv"
    out_dups = out_dir / "timebased_duplicate_resolution.csv"

    pairs_df.to_parquet(out_pairs, index=False)
    targets_long.to_parquet(out_long, index=False)
    targets_wide.to_parquet(out_wide, index=False)
    pd.DataFrame(qc_rows).to_csv(out_qc, index=False)
    dup_resolution.to_csv(out_dups, index=False)

    print(f"[ok] wrote {out_pairs}")
    print(f"[ok] wrote {out_long}")
    print(f"[ok] wrote {out_wide}")
    print(f"[ok] wrote {out_qc}")
    print(f"[ok] wrote {out_dups}")
    print(f"Pairs: {len(pairs_df)} | Long target rows: {len(targets_long)} | Patients: {pairs_df[ID_COL].nunique()}")


if __name__ == "__main__":
    main()
