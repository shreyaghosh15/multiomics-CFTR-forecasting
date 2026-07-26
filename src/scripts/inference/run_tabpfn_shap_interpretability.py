"""
Run post-hoc SHAP interpretation for one selected fine-tuned Setup-D TabPFN run.

This is the script version of the notebook Section 11A-D logic. It is intended
for shortlisted thesis runs, not for sweeping the full Setup-D grid.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scripts.modelling.train_tabpfn_regressor import (  # noqa: E402
    _drop_all_nan_train_columns,
    _prepare_xy,
)


BRANCH_ROOTS = {
    "D2": Path("results/Setup-D/D2/metagenome-required-retrain-final-500"),
    "D2.2": Path("results/Setup-D/D2.2/balanced-metagenome-required-retrain-final-500"),
}

VARIANT_PREFIXES = {
    "oneshot": "tabpfn-default-oneshot-",
    "fewshot_k3": "tabpfn-default-fewshot-k3-",
    "full": "tabpfn-default-full-",
}

SPLIT_SUFFIXES = {
    "grouped_holdout": "grouped-holdout",
    "cohort_external_2to5": "cohort-external-2to5",
    "site_external_hannover_to_hg": "site-external-others-to-gh",
    "site_external_hg_to_hannover": "site-external-gh-to-others",
}

SPLIT_LABELS = {
    "grouped_holdout": "Grouped holdout",
    "cohort_external_2to5": "Older -> 2-5",
    "site_external_hannover_to_hg": "H -> GI-HD",
    "site_external_hg_to_hannover": "GI-HD -> H",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=sorted(BRANCH_ROOTS), required=True)
    parser.add_argument("--variant", choices=sorted(VARIANT_PREFIXES), required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_SUFFIXES), required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-eval-rows", type=int, default=1)
    parser.add_argument("--shap-algorithm", default="permutation")
    parser.add_argument("--shap-max-evals", type=int, default=None)
    parser.add_argument("--graph-top-k", type=int, default=6)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("results/Analysis-Notebooks/Setup-D/tabpfn-interpretability"),
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args()


def resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def default_results_dir(branch: str, variant: str, split_key: str, target: str) -> Path:
    branch_root = PROJECT_ROOT / BRANCH_ROOTS[branch]
    split_dir = branch_root / f"{VARIANT_PREFIXES[variant]}{SPLIT_SUFFIXES[split_key]}"
    return split_dir / target


def feature_family(feature_name: str) -> str:
    name = str(feature_name)
    lname = name.lower()
    if name.startswith("l2c__") or name.startswith("hist__") or "__hist__" in lname or "y_prev" in lname:
        return "history"
    if lname.startswith("meta__") or "__meta__" in lname:
        return "metagenome"
    if lname.startswith("secr__") or "__secr__" in lname:
        return "secretome"
    if lname.startswith("time__") or "forecast_horizon" in lname or "days_since_eti" in lname:
        return "time"
    if "factor" in lname or "mofa" in lname or "mefisto" in lname or "latent" in lname:
        return "latent"
    if name in {"Age", "Sex"} or lname.startswith("clin__") or "pseudomonas" in lname or "pathogen" in lname:
        return "clinical"
    return "other"


def manual_load_fitted_tabpfn_model(run_info: dict, *, device: str, temp_root: Path):
    from tabpfn import TabPFNRegressor
    from tabpfn.inference import InferenceEngine

    fit_path = resolve_repo_path(run_info["fitted_model_path"])
    if not fit_path.exists():
        raise FileNotFoundError(f"Missing fitted model archive: {fit_path}")

    if temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)
    temp_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(fit_path, "r") as zf:
        zf.extractall(temp_root)

    params = json.loads((temp_root / "init_params.json").read_text(encoding="utf-8"))
    params.pop("__class_name__", None)
    if isinstance(params.get("inference_precision"), str) and params["inference_precision"].startswith("torch."):
        params["inference_precision"] = getattr(torch, params["inference_precision"].split(".")[1])
    params["device"] = str(device)
    params["model_path"] = str(resolve_repo_path(run_info["initial_model_path"]))

    model = TabPFNRegressor(**params)
    model._initialize_model_variables()

    attrs = joblib.load(temp_root / "fitted_attrs.joblib")
    for key, value in attrs.items():
        setattr(model, key, value)
    model.executor_ = InferenceEngine.load_state(temp_root / "executor_state.joblib", model.models_)
    model.to(str(device))
    return model, attrs, temp_root


def resolve_saved_feature_columns(attrs: dict, feature_columns: list[str]) -> list[str]:
    """Recover the feature subset/order used by the fitted TabPFN archive.

    The training script can drop additional columns inside preprocessing. The
    fitted estimator then rejects wider reconstructed matrices at predict time.
    The saved ordinal encoder stores the retained input column indices.
    """

    feature_names_in = attrs.get("feature_names_in_")
    if feature_names_in is not None:
        names = [str(x) for x in list(feature_names_in)]
        if names and all(name in feature_columns for name in names):
            return names

    ordinal_encoder = attrs.get("ordinal_encoder_")
    if ordinal_encoder is not None and hasattr(ordinal_encoder, "transformers_"):
        keep_idx: set[int] = set()
        for _, _, cols in ordinal_encoder.transformers_:
            try:
                keep_idx.update(int(idx) for idx in cols)
            except TypeError:
                continue
        if keep_idx:
            return [feature_columns[i] for i in sorted(keep_idx) if 0 <= i < len(feature_columns)]

    expected = attrs.get("n_features_in_")
    if expected is not None and int(expected) == len(feature_columns):
        return list(feature_columns)

    return list(feature_columns)


def load_run_frames(results_dir: Path):
    run_info_path = results_dir / "run_info.json"
    pred_path = results_dir / "predictions.csv"
    if not run_info_path.exists():
        raise FileNotFoundError(f"Missing run_info.json: {run_info_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions.csv: {pred_path}")

    run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    preds = pd.read_csv(pred_path)
    train_path = resolve_repo_path(run_info["train_path"])
    df = pd.read_parquet(train_path).reset_index(drop=True)

    final_split = str(run_info.get("final_split_name", "holdout"))
    train_rows = preds.loc[preds["split"].astype(str).eq("trainval_full"), "row_id"].astype(str)
    eval_rows = preds.loc[preds["split"].astype(str).eq(final_split), "row_id"].astype(str)
    if train_rows.empty or eval_rows.empty:
        raise ValueError(f"Could not resolve train/eval row IDs in {pred_path}")

    train_df = df.loc[df["row_id"].astype(str).isin(set(train_rows))].reset_index(drop=True)
    eval_df = df.loc[df["row_id"].astype(str).isin(set(eval_rows))].reset_index(drop=True)

    X_train, y_train = _prepare_xy(train_df)
    X_eval, y_eval = _prepare_xy(eval_df)
    X_train, X_eval = _drop_all_nan_train_columns(X_train, X_eval)

    eval_meta_cols = [
        c
        for c in ["row_id", "Pseudonym", "cohort", "site", "sample_type_mode", "time__forecast_horizon_days"]
        if c in eval_df.columns
    ]
    eval_meta = eval_df[eval_meta_cols].copy()
    eval_meta["y_true"] = y_eval
    return run_info, X_train, y_train, X_eval, y_eval, eval_meta


def _safe_abs_spearman(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 5:
        return 0.0
    x_valid = x[valid]
    y_valid = y[valid]
    if x_valid.nunique(dropna=True) <= 1 or y_valid.nunique(dropna=True) <= 1:
        return 0.0
    score = x_valid.corr(y_valid, method="spearman")
    return 0.0 if pd.isna(score) else float(abs(score))


def screen_top_features_by_train_signal(X_train: pd.DataFrame, y_train: np.ndarray, top_k: int) -> pd.DataFrame:
    y = pd.to_numeric(pd.Series(y_train), errors="coerce")
    rows = []
    for col in X_train.columns:
        series = X_train[col]
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() >= 5 and numeric.nunique(dropna=True) > 1:
            score = _safe_abs_spearman(numeric, y)
        else:
            coded = pd.Series(pd.factorize(series.astype("string").fillna("__nan__"))[0], index=series.index, dtype=float)
            score = _safe_abs_spearman(coded, y)
        rows.append({"feature": col, "screen_score": float(score), "family": feature_family(col)})
    out = pd.DataFrame(rows).sort_values(["screen_score", "feature"], ascending=[False, True], kind="mergesort")
    return out.head(int(top_k)).reset_index(drop=True)


def build_numeric_candidate_views(X_train: pd.DataFrame, X_eval: pd.DataFrame, candidate_cols: list[str]):
    X_train_sub = X_train.loc[:, candidate_cols].copy()
    X_eval_sub = X_eval.loc[:, candidate_cols].copy()
    decode_maps: dict[str, dict[int, str]] = {}
    for col in candidate_cols:
        if pd.api.types.is_numeric_dtype(X_train_sub[col]):
            continue
        values = (
            pd.concat([X_train_sub[col].astype("string"), X_eval_sub[col].astype("string")], ignore_index=True)
            .dropna()
            .unique()
            .tolist()
        )
        code_map = {val: float(i) for i, val in enumerate(values)}
        decode_maps[col] = {int(v): k for k, v in code_map.items()}
        X_train_sub[col] = X_train_sub[col].astype("string").map(code_map).astype(float)
        X_eval_sub[col] = X_eval_sub[col].astype("string").map(code_map).astype(float)
    return X_train_sub, X_eval_sub, decode_maps


def build_local_topk_predict_fn(model, x_full_row: pd.Series, candidate_cols: list[str], decode_maps: dict[str, dict[int, str]]):
    all_columns = list(x_full_row.index)

    def predict_fn(X_subset):
        arr = np.asarray(X_subset)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        full = pd.DataFrame([x_full_row.copy() for _ in range(arr.shape[0])], columns=all_columns)
        for j, col in enumerate(candidate_cols):
            full[col] = arr[:, j]
        for col, inv_map in decode_maps.items():
            def decode_value(value):
                if pd.isna(value):
                    return np.nan
                return inv_map.get(int(round(float(value))), np.nan)

            full[col] = pd.Series(full[col]).map(decode_value).values
        return model.predict(full)

    return predict_fn


def compute_local_shap_values(
    model,
    x_full_row: pd.Series,
    x_numeric_row: pd.Series,
    candidate_cols: list[str],
    decode_maps: dict[str, dict[int, str]],
    *,
    algorithm: str,
    max_evals: int | None,
):
    import shap

    x_numeric_df = pd.DataFrame([x_numeric_row.loc[candidate_cols].copy()], columns=candidate_cols)
    evals = max_evals or (2 * len(candidate_cols) + 1)
    predict_fn = build_local_topk_predict_fn(model, x_full_row, candidate_cols, decode_maps)
    masker = np.ones((1, len(candidate_cols)), dtype=float) * float("nan")
    explainer = shap.Explainer(predict_fn, masker, algorithm=algorithm)
    return explainer(x_numeric_df, max_evals=evals)


def plot_shap_summary_bar(summary_df: pd.DataFrame, out_path: Path) -> None:
    if summary_df.empty:
        return
    plot_df = summary_df.sort_values("mean_abs_shap", ascending=True).copy()
    colors = plot_df["mean_shap"].ge(0).map({True: "#2E8B57", False: "#B22222"})
    plt.figure(figsize=(10, max(3, 0.45 * len(plot_df))))
    plt.barh(plot_df["feature"], plot_df["mean_abs_shap"], color=colors)
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Feature")
    title = f"{plot_df['branch'].iloc[0]} {plot_df['variant'].iloc[0]} | {plot_df['split_label'].iloc[0]} | {plot_df['target'].iloc[0]}"
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def build_candidate_graph(summary_df: pd.DataFrame, out_dir: Path, graph_top_k: int) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    top_df = summary_df.sort_values("mean_abs_shap", ascending=False).head(int(graph_top_k)).copy()
    target_node = f"{top_df['target'].iloc[0]} (future)"
    graph = nx.DiGraph()
    graph.add_node(target_node, node_type="target")
    rows = []
    for _, row in top_df.iterrows():
        feat = str(row["feature"])
        graph.add_node(feat, node_type=row["family"])
        graph.add_edge(feat, target_node, weight=float(row["mean_abs_shap"]), sign="positive" if row["mean_shap"] >= 0 else "negative")
        rows.append(
            {
                "source": feat,
                "target": target_node,
                "weight": float(row["mean_abs_shap"]),
                "mean_shap": float(row["mean_shap"]),
                "sign": "positive" if row["mean_shap"] >= 0 else "negative",
                "family": row["family"],
            }
        )

    pos = nx.spring_layout(graph, seed=42)
    edge_colors = ["#2E8B57" if graph.edges[e]["sign"] == "positive" else "#B22222" for e in graph.edges]
    node_colors = ["#F4A261" if node == target_node else "#8ECAE6" for node in graph.nodes]
    plt.figure(figsize=(11, 7))
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=1200)
    nx.draw_networkx_labels(graph, pos, font_size=8)
    nx.draw_networkx_edges(graph, pos, edge_color=edge_colors, arrows=True, arrowstyle="-|>", arrowsize=18)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "candidate_target_directed_graph.png", dpi=180, bbox_inches="tight")
    plt.close()

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")

    results_dir = (args.results_dir or default_results_dir(args.branch, args.variant, args.split, args.target)).resolve()
    out_dir = (PROJECT_ROOT / args.out_root / args.branch / args.variant / args.split / args.target).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[config] results_dir={results_dir}", flush=True)
    print(f"[config] out_dir={out_dir}", flush=True)
    print(f"[config] device={args.device}", flush=True)

    run_info, X_train, y_train, X_eval, y_eval, eval_meta = load_run_frames(results_dir)
    model, attrs, temp_root = manual_load_fitted_tabpfn_model(run_info, device=args.device, temp_root=out_dir / "_tmp_tabpfn_fit")

    saved_feature_cols = resolve_saved_feature_columns(attrs, list(X_train.columns))
    missing_cols = [col for col in saved_feature_cols if col not in X_train.columns]
    if missing_cols:
        raise ValueError(f"Saved fitted model expects columns absent from reconstructed training table: {missing_cols[:10]}")
    X_train = X_train.loc[:, saved_feature_cols].copy()
    X_eval = X_eval.loc[:, saved_feature_cols].copy()
    print(f"[features] aligned reconstructed matrix to fitted model columns: {X_train.shape[1]}", flush=True)

    screen_df = screen_top_features_by_train_signal(X_train, y_train, args.top_k)
    candidate_cols = screen_df["feature"].tolist()
    if not candidate_cols:
        raise ValueError("No candidate features selected.")
    screen_df.to_csv(out_dir / "screened_top_features.csv", index=False)

    max_rows = max(1, min(int(args.max_eval_rows), len(X_eval)))
    X_train_sub, X_eval_sub, decode_maps = build_numeric_candidate_views(X_train, X_eval.iloc[:max_rows], candidate_cols)

    shap_rows = []
    for eval_pos in range(max_rows):
        shap_values = compute_local_shap_values(
            model,
            X_eval.iloc[eval_pos],
            X_eval_sub.iloc[eval_pos],
            candidate_cols,
            decode_maps,
            algorithm=args.shap_algorithm,
            max_evals=args.shap_max_evals,
        )
        values = np.asarray(shap_values.values).reshape(-1)
        base_values = np.asarray(shap_values.base_values).reshape(-1)
        for feature, value in zip(candidate_cols, values):
            shap_rows.append(
                {
                    "branch": args.branch,
                    "variant": args.variant,
                    "split_key": args.split,
                    "split_label": SPLIT_LABELS.get(args.split, args.split),
                    "target": args.target,
                    "eval_position": eval_pos,
                    "row_id": eval_meta["row_id"].iloc[eval_pos] if "row_id" in eval_meta.columns else eval_pos,
                    "feature": feature,
                    "family": feature_family(feature),
                    "shap_value": float(value),
                    "base_value": float(base_values[0]) if len(base_values) else np.nan,
                    "y_true": float(y_eval[eval_pos]) if len(y_eval) > eval_pos else np.nan,
                }
            )

    shap_long = pd.DataFrame(shap_rows)
    shap_long.to_csv(out_dir / "shap_values_long.csv", index=False)
    eval_meta.iloc[:max_rows].to_csv(out_dir / "eval_rows_used.csv", index=False)

    summary = (
        shap_long.groupby(["branch", "variant", "split_key", "split_label", "target", "feature", "family"], as_index=False)
        .agg(mean_shap=("shap_value", "mean"), mean_abs_shap=("shap_value", lambda x: float(np.mean(np.abs(x)))))
        .sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    )
    summary.to_csv(out_dir / "shap_summary.csv", index=False)
    plot_shap_summary_bar(summary, out_dir / "shap_summary_bar.png")

    edges = build_candidate_graph(summary, out_dir, args.graph_top_k)
    edges.to_csv(out_dir / "candidate_target_directed_edges.csv", index=False)

    manifest = {
        "branch": args.branch,
        "variant": args.variant,
        "split": args.split,
        "target": args.target,
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "device": args.device,
        "top_k": args.top_k,
        "max_eval_rows": max_rows,
        "candidate_features": candidate_cols,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
