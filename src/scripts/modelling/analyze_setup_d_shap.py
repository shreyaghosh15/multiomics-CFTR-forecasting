"""
Post-hoc SHAP analysis for one fitted Setup-D TabPFN target run.

This script is intended for shortlisted targets/splits only.
It loads a fitted target-level results dir, selects one evaluation split,
and computes permutation SHAP values through `tabpfn-extensions`.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from train_tabpfn_regressor import _prepare_xy


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute SHAP diagnostics for one fitted Setup-D target run.")
    p.add_argument("--train-path", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True, help="Target-level results dir containing run_info.json")
    p.add_argument("--split", default=None, help="Eval split to analyze; defaults to final_split_name from run_info.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--max-test-rows", type=int, default=25)
    p.add_argument("--algorithm", default="permutation")
    return p.parse_args()


def _load_run_info(results_dir: Path) -> dict:
    path = results_dir / "run_info.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing run_info.json in {results_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    out_dir = (args.out_dir or (results_dir / "diagnostics" / "shap")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_info = _load_run_info(results_dir)
    final_split_name = str(args.split or run_info.get("final_split_name", "holdout"))

    pred_path = results_dir / "predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions.csv in {results_dir}")
    preds = pd.read_csv(pred_path)
    if "row_id" not in preds.columns:
        raise ValueError("predictions.csv is missing row_id; rerun Setup-D with the updated trainer.")

    df = pd.read_parquet(args.train_path).reset_index(drop=True)
    if "row_id" not in df.columns:
        raise ValueError(f"{args.train_path.name} is missing row_id.")

    eval_rows = preds.loc[preds["split"].astype(str) == final_split_name, "row_id"].astype(str)
    if eval_rows.empty:
        raise ValueError(f"No rows found for split '{final_split_name}' in predictions.csv")

    eval_df = df.loc[df["row_id"].astype(str).isin(set(eval_rows))].reset_index(drop=True)
    if int(args.max_test_rows) > 0:
        eval_df = eval_df.iloc[: int(args.max_test_rows)].reset_index(drop=True)
    X_eval, _ = _prepare_xy(eval_df)
    feature_names = list(X_eval.columns)

    from tabpfn.model_loading import load_fitted_tabpfn_model
    from tabpfn_extensions import interpretability

    fitted_model_path = Path(run_info["fitted_model_path"])
    if not fitted_model_path.exists():
        raise FileNotFoundError(
            f"Missing fitted model referenced by run_info.json: {fitted_model_path}. "
            "Run this script on the machine that also has the corresponding models/tabpfn-weights artifacts."
        )
    model = load_fitted_tabpfn_model(fitted_model_path, device="cpu")

    shap_values = interpretability.shap.get_shap_values(
        estimator=model,
        test_x=X_eval,
        attribute_names=feature_names,
        algorithm=str(args.algorithm),
    )
    with open(out_dir / "shap_values.pkl", "wb") as f:
        pickle.dump(shap_values, f)

    fig = interpretability.shap.plot_shap(shap_values)
    if fig is not None:
        fig.savefig(out_dir / "shap_summary.png", dpi=160, bbox_inches="tight")

    eval_df.loc[:, [c for c in ("row_id", "Pseudonym", "cohort", "site", "sample_type_mode", "time__forecast_horizon_days", "y") if c in eval_df.columns]].to_csv(
        out_dir / "eval_rows.csv",
        index=False,
    )
    print(f"[ok] wrote {out_dir}")


if __name__ == "__main__":
    main()
