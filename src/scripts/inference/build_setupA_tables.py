from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_DIR = PROJECT_ROOT / "results" / "Analysis-Notebooks" / "Setup-A"
OUTPUT_DIR = INPUT_DIR / "02-model-selection" / "tables"

TARGET_ORDER = ["BMI", "FEV1pp", "LCI", "MEF25", "SweatCl"]
MODEL_SIMPLICITY_RANK = {
    "persistence": 0,
    "dummy_mean": 1,
    "linear": 2,
    "ridge": 3,
    "bayesianridge": 4,
    "lasso": 5,
    "elasticnet": 6,
    "dt_pruned": 7,
    "dt": 8,
    "rf": 9,
    "bagging": 10,
    "extratrees": 11,
    "hgb": 12,
    "gbr": 13,
    "xgboost": 14,
    "catboost": 15,
}
BASELINE_MODEL = "persistence"
ALL_SCOPE = "__all__"
WEIGHTING = "row_weighted"


def save_table(df: pd.DataFrame, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / f"{stem}.csv", index=False)
    try:
        df.to_parquet(OUTPUT_DIR / f"{stem}.parquet", index=False)
    except Exception:
        pass


def fmt_num(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    return f"{float(value):.3f}"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv = pd.read_csv(INPUT_DIR / "cv_summary.csv")
    holdout = pd.read_csv(INPUT_DIR / "holdout_metrics.csv")
    delta = pd.read_csv(INPUT_DIR / "delta_vs_baseline.csv")
    perm = pd.read_csv(INPUT_DIR / "permutation_tests.csv")
    return cv, holdout, delta, perm


def filter_overall_scope(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "cohort_scope" in out.columns:
        out = out[out["cohort_scope"].fillna(ALL_SCOPE) == ALL_SCOPE]
    if "secretome_scope" in out.columns:
        out = out[out["secretome_scope"].fillna(ALL_SCOPE) == ALL_SCOPE]
    if "weighting" in out.columns:
        out = out[out["weighting"] == WEIGHTING]
    return out.copy()


def build_candidate_table() -> pd.DataFrame:
    cv, holdout, delta, perm = load_inputs()

    cv = filter_overall_scope(cv)
    holdout = filter_overall_scope(holdout)
    delta = filter_overall_scope(delta)

    train = cv[cv["split"] == "cv_train"][
        ["target", "setup", "model", "nrmse_mean", "rmse_mean"]
    ].rename(columns={"nrmse_mean": "nrmse_train", "rmse_mean": "rmse_train"})
    val = cv[cv["split"] == "cv_val"][
        ["target", "setup", "model", "nrmse_mean", "rmse_mean"]
    ].rename(columns={"nrmse_mean": "nrmse_val", "rmse_mean": "rmse_val"})
    test = holdout[holdout["split"] == "holdout"][
        ["target", "setup", "model", "nrmse", "rmse"]
    ].rename(columns={"nrmse": "nrmse_test", "rmse": "rmse_test"})

    delta_val = delta[delta["split"] == "cv_val"][
        ["target", "setup", "model", "baseline_model", "delta_rmse_vs_baseline", "delta_nrmse_vs_baseline"]
    ].rename(
        columns={
            "delta_rmse_vs_baseline": "delta_rmse_vs_baseline_val",
            "delta_nrmse_vs_baseline": "delta_nrmse_vs_baseline_val",
        }
    )
    delta_test = delta[delta["split"] == "holdout"][
        ["target", "setup", "model", "delta_rmse_vs_baseline", "delta_nrmse_vs_baseline"]
    ].rename(
        columns={
            "delta_rmse_vs_baseline": "delta_rmse_vs_baseline_test",
            "delta_nrmse_vs_baseline": "delta_nrmse_vs_baseline_test",
        }
    )

    perm = perm.rename(
        columns={
            "permutation_pvalue": "p_val_validation",
            "permutation_qvalue_bh_global": "q_val_global_validation",
            "permutation_qvalue_bh_within_setup_model": "q_val_within_model_validation",
        }
    )
    perm = perm[
        [
            "target",
            "setup",
            "model",
            "p_val_validation",
            "q_val_global_validation",
            "q_val_within_model_validation",
        ]
    ]

    candidates = (
        val.merge(train, on=["target", "setup", "model"], how="left")
        .merge(test, on=["target", "setup", "model"], how="left")
        .merge(delta_val, on=["target", "setup", "model"], how="left")
        .merge(delta_test, on=["target", "setup", "model"], how="left")
        .merge(perm, on=["target", "setup", "model"], how="left")
    )
    candidates["model_simplicity_rank"] = candidates["model"].map(MODEL_SIMPLICITY_RANK).fillna(999).astype(int)
    candidates["beats_baseline_val"] = pd.to_numeric(
        candidates["delta_nrmse_vs_baseline_val"], errors="coerce"
    ) > 0
    candidates["beats_baseline_test"] = pd.to_numeric(
        candidates["delta_nrmse_vs_baseline_test"], errors="coerce"
    ) > 0
    candidates["p_val_test"] = np.nan
    candidates["q_val_global_test"] = np.nan
    candidates["q_val_within_model_test"] = np.nan

    candidates["target"] = pd.Categorical(candidates["target"], categories=TARGET_ORDER, ordered=True)
    candidates = candidates.sort_values(
        ["target", "nrmse_val", "rmse_val", "model_simplicity_rank", "model"],
        na_position="last",
    ).reset_index(drop=True)
    candidates["rank_by_validation_nrmse"] = candidates.groupby("target", observed=False).cumcount() + 1
    candidates["is_best_model"] = candidates["rank_by_validation_nrmse"] == 1
    return candidates


def build_primary_table(candidates: pd.DataFrame) -> pd.DataFrame:
    best = candidates[candidates["is_best_model"]].copy()
    best = best.rename(columns={"model": "Best model", "target": "Target"})
    best = best[
        [
            "Target",
            "Best model",
            "p_val_validation",
            "p_val_test",
            "q_val_global_validation",
            "q_val_global_test",
            "q_val_within_model_validation",
            "q_val_within_model_test",
            "nrmse_train",
            "nrmse_val",
            "nrmse_test",
        ]
    ].rename(
        columns={
            "p_val_validation": "p_val validation",
            "p_val_test": "p_val_test",
            "q_val_global_validation": "q_val global validation",
            "q_val_global_test": "q_val global test",
            "q_val_within_model_validation": "q_val within-model validation",
            "q_val_within_model_test": "q_val within-model test",
            "nrmse_train": "NRMSE train",
            "nrmse_val": "NRMSE val",
            "nrmse_test": "NRMSE test",
        }
    )
    return best.reset_index(drop=True)


def build_primary_table_with_deltas(candidates: pd.DataFrame) -> pd.DataFrame:
    best = candidates[candidates["is_best_model"]].copy()
    best = best.rename(columns={"model": "Best model", "target": "Target", "baseline_model": "Baseline model"})
    best = best[
        [
            "Target",
            "Best model",
            "Baseline model",
            "delta_rmse_vs_baseline_val",
            "delta_rmse_vs_baseline_test",
            "delta_nrmse_vs_baseline_val",
            "delta_nrmse_vs_baseline_test",
            "p_val_validation",
            "p_val_test",
            "q_val_global_validation",
            "q_val_global_test",
            "q_val_within_model_validation",
            "q_val_within_model_test",
            "nrmse_train",
            "nrmse_val",
            "nrmse_test",
        ]
    ].rename(
        columns={
            "delta_rmse_vs_baseline_val": "Delta RMSE vs baseline (val)",
            "delta_rmse_vs_baseline_test": "Delta RMSE vs baseline (test)",
            "delta_nrmse_vs_baseline_val": "Delta NRMSE vs baseline (val)",
            "delta_nrmse_vs_baseline_test": "Delta NRMSE vs baseline (test)",
            "p_val_validation": "p_val validation",
            "p_val_test": "p_val_test",
            "q_val_global_validation": "q_val global validation",
            "q_val_global_test": "q_val global test",
            "q_val_within_model_validation": "q_val within-model validation",
            "q_val_within_model_test": "q_val within-model test",
            "nrmse_train": "NRMSE train",
            "nrmse_val": "NRMSE val",
            "nrmse_test": "NRMSE test",
        }
    )
    return best.reset_index(drop=True)


def build_significance_summary(candidates: pd.DataFrame) -> pd.DataFrame:
    summary = candidates.copy()
    summary = summary.rename(columns={"target": "Target", "model": "Model"})
    summary = summary[
        [
            "Target",
            "Model",
            "rank_by_validation_nrmse",
            "is_best_model",
            "baseline_model",
            "nrmse_train",
            "nrmse_val",
            "nrmse_test",
            "delta_nrmse_vs_baseline_val",
            "delta_nrmse_vs_baseline_test",
            "p_val_validation",
            "q_val_global_validation",
            "q_val_within_model_validation",
            "p_val_test",
            "q_val_global_test",
            "q_val_within_model_test",
        ]
    ].rename(
        columns={
            "rank_by_validation_nrmse": "Validation rank",
            "is_best_model": "Selected as best",
            "baseline_model": "Baseline model",
            "nrmse_train": "NRMSE train",
            "nrmse_val": "NRMSE val",
            "nrmse_test": "NRMSE test",
            "delta_nrmse_vs_baseline_val": "Delta NRMSE vs baseline (val)",
            "delta_nrmse_vs_baseline_test": "Delta NRMSE vs baseline (test)",
            "p_val_validation": "p_val validation",
            "q_val_global_validation": "q_val global validation",
            "q_val_within_model_validation": "q_val within-model validation",
            "p_val_test": "p_val_test",
            "q_val_global_test": "q_val global test",
            "q_val_within_model_test": "q_val within-model test",
        }
    )
    return summary.reset_index(drop=True)


def build_rationale(candidates: pd.DataFrame) -> str:
    lines = [
        "# Setup-A model-selection rationale",
        "",
        "Scope",
        f"- Use the combined Setup-A tables in `{INPUT_DIR.relative_to(PROJECT_ROOT)}`.",
        f"- Restrict to `cohort_scope={ALL_SCOPE}`, `secretome_scope={ALL_SCOPE}`, `weighting={WEIGHTING}`.",
        "- This is the only scope aligned with the stored validation permutation summary in `permutation_tests.csv`.",
        "",
        "Definition of leaderboard",
        "- One leaderboard per target across all Setup-A models.",
        "- Rank models by lowest validation NRMSE (`cv_summary.csv`, split=`cv_val`).",
        "- Tie-breaks: lower validation RMSE, then lower model-simplicity rank.",
        "",
        "How the best model is chosen",
        "- Select the model with the best validation NRMSE only.",
        "- Do not use holdout/test performance to choose the winner; holdout is report-only to avoid test leakage.",
        "- Report delta vs baseline from `delta_vs_baseline.csv`, but do not require significance to define the winner.",
        "",
        "Significance policy",
        "- Validation p/q values come from `permutation_tests.csv`.",
        "- Setup-A does not contain a separate holdout/test p-value table in the saved outputs, so all test-significance columns remain `NA`.",
        "",
        "Per-target consistency notes",
    ]

    raw_best = candidates[candidates["is_best_model"]].copy()
    for row in raw_best.itertuples(index=False):
        note_bits = [f"- {row.target}: `{row.model}` is rank 1 by validation NRMSE ({fmt_num(row.nrmse_val)})."]
        if row.model == BASELINE_MODEL:
            note_bits.append("Baseline persistence remains the top validation model.")
        else:
            if pd.notna(row.delta_nrmse_vs_baseline_val):
                direction = "beats" if row.delta_nrmse_vs_baseline_val > 0 else "does not beat"
                note_bits.append(
                    f"On validation it {direction} persistence by {fmt_num(row.delta_nrmse_vs_baseline_val)} NRMSE."
                )
            if pd.notna(row.delta_nrmse_vs_baseline_test):
                test_direction = "beats" if row.delta_nrmse_vs_baseline_test > 0 else "does not beat"
                note_bits.append(
                    f"On holdout it {test_direction} persistence by {fmt_num(row.delta_nrmse_vs_baseline_test)} NRMSE."
                )
        if pd.notna(row.p_val_validation):
            note_bits.append(
                "Validation significance: "
                f"p={fmt_num(row.p_val_validation)}, "
                f"q_global={fmt_num(row.q_val_global_validation)}, "
                f"q_within_model={fmt_num(row.q_val_within_model_validation)}."
            )
        else:
            note_bits.append("No validation permutation p/q is available for persistence.")
        lines.append(" ".join(note_bits))

    return "\n".join(lines) + "\n"


def main() -> None:
    candidates = build_candidate_table()
    primary = build_primary_table(candidates)
    primary_with_deltas = build_primary_table_with_deltas(candidates)
    significance = build_significance_summary(candidates)

    save_table(primary, "setup_a_target_leaderboard")
    save_table(primary_with_deltas, "setup_a_target_leaderboard_with_deltas")
    save_table(significance, "setup_a_model_significance_summary")

    rationale = build_rationale(candidates)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "setup_a_model_selection_rationale.md").write_text(rationale, encoding="utf-8")

    print(f"[ok] wrote {OUTPUT_DIR / 'setup_a_target_leaderboard.csv'}")
    print(f"[ok] wrote {OUTPUT_DIR / 'setup_a_target_leaderboard_with_deltas.csv'}")
    print(f"[ok] wrote {OUTPUT_DIR / 'setup_a_model_significance_summary.csv'}")
    print(f"[ok] wrote {OUTPUT_DIR / 'setup_a_model_selection_rationale.md'}")


if __name__ == "__main__":
    main()
