"""
Build a target-evaluation package for clinical biomarkers.

Outputs are written to:
  results/Setup-A/tables/target-eval

Includes:
  - patient-visit target table (wide + long)
  - missingness and baseline-followup pairing summaries
  - delta summaries (baseline-anchored and adjacent transitions)
  - trajectory plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "clinical" / "cf_clinical_commoncols.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "Setup-A" / "tables" / "target-eval"

ID_COL = "Pseudonym"
VISIT_COL = "Visit"
COHORT_COL = "Cohort"
VISITDATE_COL = "VisitDate"
TARGETS = ["BMI", "FEV1pp", "MEF25", "SweatCl", "LCI"]
ETI_COHORTS = {"CF_6to11", "CF_12plus"}
VISIT_TO_MONTHS = {"V1": 0, "V2": 3, "V3": 12, "V4": 24, "V5": 60}
BASELINE_TRANSITIONS = [("V1", "V2"), ("V1", "V3"), ("V1", "V4"), ("V1", "V5")]
ADJACENT_TRANSITIONS = [("V2", "V3"), ("V3", "V4"), ("V4", "V5")]
EXTRA_NONADJ_TRANSITIONS = [("V2", "V4"), ("V2", "V5"), ("V3", "V5")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build target evaluation tables and trajectory plots.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Clinical source CSV.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=10,
        help="Minimum n_pairs threshold for modeling-ready transition rows.",
    )
    parser.add_argument(
        "--all-cohorts",
        action="store_true",
        help="If set, keep all cohorts. Default keeps ETI cohorts only (CF_6to11, CF_12plus).",
    )
    return parser.parse_args()


def _validate_columns(df: pd.DataFrame) -> None:
    required = {ID_COL, VISIT_COL, COHORT_COL, *TARGETS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _first_non_null(series: pd.Series):
    non_null = series.dropna()
    return non_null.iloc[0] if not non_null.empty else np.nan


def _prepare(df: pd.DataFrame, keep_all_cohorts: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_columns(df)

    if not keep_all_cohorts:
        df = df[df[COHORT_COL].isin(ETI_COHORTS)].copy()

    df = df[df[VISIT_COL].isin(VISIT_TO_MONTHS)].copy()
    if VISITDATE_COL in df.columns:
        df[VISITDATE_COL] = pd.to_datetime(df[VISITDATE_COL], errors="coerce")

    dup_summary = (
        df.groupby([ID_COL, VISIT_COL], as_index=False)
        .size()
        .rename(columns={"size": "rows_per_patient_visit"})
    )

    aggregations = {
        COHORT_COL: _first_non_null,
    }
    if VISITDATE_COL in df.columns:
        aggregations[VISITDATE_COL] = "min"
    for target in TARGETS:
        aggregations[target] = "mean"

    patient_visit = (
        df.groupby([ID_COL, VISIT_COL], as_index=False)
        .agg(aggregations)
        .sort_values([ID_COL, VISIT_COL])
        .reset_index(drop=True)
    )
    patient_visit["VisitMonths"] = patient_visit[VISIT_COL].map(VISIT_TO_MONTHS)
    patient_visit["n_targets_present"] = patient_visit[TARGETS].notna().sum(axis=1)

    return patient_visit, dup_summary


def _build_long(patient_visit: pd.DataFrame) -> pd.DataFrame:
    id_vars = [ID_COL, COHORT_COL, VISIT_COL, "VisitMonths", "n_targets_present"]
    if VISITDATE_COL in patient_visit.columns:
        id_vars.append(VISITDATE_COL)

    long_df = patient_visit.melt(
        id_vars=id_vars,
        value_vars=TARGETS,
        var_name="target",
        value_name="value",
    )
    long_df["is_observed"] = long_df["value"].notna().astype(int)
    return long_df


def _missingness_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    out = (
        long_df.groupby(["target", VISIT_COL], as_index=False)
        .agg(
            n_rows=("value", "size"),
            n_observed=("is_observed", "sum"),
        )
        .sort_values(["target", VISIT_COL])
        .reset_index(drop=True)
    )
    out["pct_observed"] = 100.0 * out["n_observed"] / out["n_rows"].clip(lower=1)
    return out


def _delta_summary_for_transitions(
    patient_visit: pd.DataFrame,
    transitions: list[tuple[str, str]],
    transition_set: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    cohorts = ["ALL"] + sorted(patient_visit[COHORT_COL].dropna().astype(str).unique().tolist())

    for cohort in cohorts:
        sub = patient_visit if cohort == "ALL" else patient_visit[patient_visit[COHORT_COL] == cohort]
        if sub.empty:
            continue

        for target in TARGETS:
            wide = sub.pivot(index=ID_COL, columns=VISIT_COL, values=target)

            for visit_from, visit_to in transitions:
                if visit_from not in wide.columns or visit_to not in wide.columns:
                    continue

                mask = wide[visit_from].notna() & wide[visit_to].notna()
                deltas = (wide.loc[mask, visit_to] - wide.loc[mask, visit_from]).dropna()
                n_pairs = int(mask.sum())

                rows.append(
                    {
                        "transition_set": transition_set,
                        "cohort_group": cohort,
                        "target": target,
                        "horizon": f"d{visit_to}" if visit_from == "V1" else f"{visit_from}_to_{visit_to}",
                        "visit_from": visit_from,
                        "visit_to": visit_to,
                        "month_from": VISIT_TO_MONTHS.get(visit_from, np.nan),
                        "month_to": VISIT_TO_MONTHS.get(visit_to, np.nan),
                        "month_delta": VISIT_TO_MONTHS.get(visit_to, np.nan) - VISIT_TO_MONTHS.get(visit_from, np.nan),
                        "n_pairs": n_pairs,
                        "delta_mean": float(deltas.mean()) if n_pairs else np.nan,
                        "delta_median": float(deltas.median()) if n_pairs else np.nan,
                        "delta_std": float(deltas.std()) if n_pairs else np.nan,
                        "delta_q25": float(deltas.quantile(0.25)) if n_pairs else np.nan,
                        "delta_q75": float(deltas.quantile(0.75)) if n_pairs else np.nan,
                    }
                )

    return pd.DataFrame(rows).sort_values(
        ["transition_set", "cohort_group", "target", "visit_from", "visit_to"]
    ).reset_index(drop=True)


def _trajectory_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    obs = long_df[long_df["value"].notna()].copy()
    return (
        obs.groupby(["target", COHORT_COL, VISIT_COL, "VisitMonths"], as_index=False)
        .agg(
            n=("value", "size"),
            mean=("value", "mean"),
            median=("value", "median"),
            std=("value", "std"),
            q25=("value", lambda s: s.quantile(0.25)),
            q75=("value", lambda s: s.quantile(0.75)),
        )
        .sort_values(["target", COHORT_COL, "VisitMonths"])
        .reset_index(drop=True)
    )


def _plot_trajectories(trajectory_df: pd.DataFrame, long_df: pd.DataFrame, out_dir: Path) -> None:
    colors = {"CF_6to11": "#6E24C2", "CF_12plus": "#55B422"}
    visits_sorted = sorted(long_df["VisitMonths"].dropna().unique().tolist())
    tick_labels = [f"V{k}" for k in range(1, len(visits_sorted) + 1)]

    for target in TARGETS:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        sub_long = long_df[(long_df["target"] == target) & long_df["value"].notna()]

        for _, grp in sub_long.groupby(ID_COL):
            ax.plot(grp["VisitMonths"], grp["value"], color="#a0a0a0", alpha=0.15, linewidth=1)

        sub_summary = trajectory_df[trajectory_df["target"] == target]
        for cohort, g in sub_summary.groupby(COHORT_COL):
            c = colors.get(cohort, None)
            g = g.sort_values("VisitMonths")
            ax.plot(g["VisitMonths"], g["median"], marker="o", linewidth=2, color=c, label=cohort)
            ax.fill_between(g["VisitMonths"], g["q25"], g["q75"], alpha=0.2, color=c)

        ax.set_title(target)
        ax.set_xticks(visits_sorted)
        if tick_labels and len(tick_labels) == len(visits_sorted):
            ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Visit")
        ax.set_ylabel("Value")
        ax.grid(alpha=0.3)
        ax.set_title(f"{target}: trajectory (patient lines + cohort median/IQR)")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False, title="Cohort")

        out_name = f"trajectory_{target}.png"
        fig.savefig(out_dir / out_name, dpi=200)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.input, na_values=["", " "])
    patient_visit, dup_summary = _prepare(raw, keep_all_cohorts=args.all_cohorts)
    long_df = _build_long(patient_visit)
    missing_df = _missingness_summary(long_df)
    baseline_delta_df = _delta_summary_for_transitions(
        patient_visit, BASELINE_TRANSITIONS, transition_set="baseline_anchored"
    )
    adjacent_delta_df = _delta_summary_for_transitions(
        patient_visit, ADJACENT_TRANSITIONS, transition_set="adjacent"
    )
    extra_nonadj_delta_df = _delta_summary_for_transitions(
        patient_visit, EXTRA_NONADJ_TRANSITIONS, transition_set="non_adjacent_extra"
    )
    pair_delta_df = pd.concat(
        [baseline_delta_df, adjacent_delta_df, extra_nonadj_delta_df], ignore_index=True
    )
    pair_delta_df = pair_delta_df.drop_duplicates(
        subset=["cohort_group", "target", "visit_from", "visit_to"],
        keep="first",
    ).reset_index(drop=True)
    pair_delta_df_min = (
        pair_delta_df[pair_delta_df["n_pairs"] >= args.min_pairs]
        .copy()
        .sort_values(["cohort_group", "target", "visit_from", "visit_to"])
        .reset_index(drop=True)
    )
    trajectory_df = _trajectory_summary(long_df)

    patient_visit.to_csv(args.out_dir / "target_eval_patient_visit_wide.csv", index=False)
    long_df.to_csv(args.out_dir / "target_eval_long.csv", index=False)
    dup_summary.to_csv(args.out_dir / "target_eval_duplicate_patient_visit_summary.csv", index=False)
    missing_df.to_csv(args.out_dir / "target_eval_missingness_by_visit.csv", index=False)
    pair_delta_df.to_csv(args.out_dir / "target_eval_baseline_followup_delta_summary.csv", index=False)
    adjacent_delta_df.to_csv(args.out_dir / "target_eval_adjacent_delta_summary.csv", index=False)
    pair_delta_df_min.to_csv(args.out_dir / "target_eval_delta_summary_min_pairs.csv", index=False)
    trajectory_df.to_csv(args.out_dir / "target_eval_trajectory_summary.csv", index=False)

    _plot_trajectories(trajectory_df, long_df, args.out_dir)
    print(f"Done. Wrote target-eval tables and plot to: {args.out_dir}")


if __name__ == "__main__":
    main()
