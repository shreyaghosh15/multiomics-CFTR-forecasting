"""
Post-hoc embedding diagnostics for a fitted Setup-D TabPFN target run.

This script:
- loads one `train_tabpfn__*.parquet` table
- loads the corresponding fitted TabPFN estimator from a target results dir
- extracts train/eval embeddings with `tabpfn-extensions`
- projects them to 2D with t-SNE
- saves CSV/NPZ artifacts plus simple diagnostic plots
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from train_tabpfn_regressor import ID_COL, Y_COL, _prepare_xy


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Setup-D embeddings for one fitted TabPFN target run.")
    p.add_argument("--train-path", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True, help="Target-level results dir containing run_info.json")
    p.add_argument("--split", default=None, help="Eval split to visualize; defaults to final_split_name from run_info.json")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--perplexity", type=float, default=15.0)
    return p.parse_args()


def _load_run_info(results_dir: Path) -> dict:
    path = results_dir / "run_info.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing run_info.json in {results_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _secretome_available(df: pd.DataFrame) -> pd.Series:
    if "secr__panel_available" in df.columns:
        return pd.to_numeric(df["secr__panel_available"], errors="coerce").fillna(0).astype(float) > 0
    secr_cols = [c for c in df.columns if c.startswith("secr__")]
    if not secr_cols:
        return pd.Series(False, index=df.index)
    return df[secr_cols].notna().any(axis=1)


def _horizon_bin(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() < 3:
        return pd.Series(["unknown"] * len(series), index=series.index)
    try:
        return pd.qcut(s.rank(method="first"), q=3, labels=["short", "mid", "long"])
    except Exception:
        return pd.Series(["unknown"] * len(series), index=series.index)


def _coerce_embedding_array(x: object) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 3:
        return arr[0]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unexpected embedding shape: {arr.shape}")


def _extract_embeddings(model: object, X_train: pd.DataFrame, y_train: np.ndarray, X_eval: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    from tabpfn_extensions.embedding import TabPFNEmbedding

    init_sig = inspect.signature(TabPFNEmbedding.__init__)
    kwargs = {"n_fold": 0}
    if "tabpfn_reg" in init_sig.parameters:
        kwargs["tabpfn_reg"] = model
    elif "tabpfn_clf" in init_sig.parameters:
        kwargs["tabpfn_clf"] = model
    else:
        raise RuntimeError("Unsupported TabPFNEmbedding signature; expected tabpfn_reg or tabpfn_clf.")

    extractor = TabPFNEmbedding(**kwargs)
    train_embeddings = extractor.get_embeddings(X_train, y_train, X_eval, data_source="train")
    eval_embeddings = extractor.get_embeddings(X_train, y_train, X_eval, data_source="test")
    return _coerce_embedding_array(train_embeddings), _coerce_embedding_array(eval_embeddings)


def _plot_embedding(df: pd.DataFrame, color_col: str, out_path: Path) -> None:
    if color_col not in df.columns:
        return
    plt.figure(figsize=(8, 6))
    vals = df[color_col]
    if pd.api.types.is_numeric_dtype(vals) and vals.nunique(dropna=True) > 8:
        sc = plt.scatter(df["tsne_1"], df["tsne_2"], c=vals, cmap="viridis", s=36, alpha=0.85)
        plt.colorbar(sc, label=color_col)
    else:
        cats = vals.fillna("missing").astype(str)
        unique = list(pd.unique(cats))
        cmap = plt.cm.get_cmap("tab10", max(len(unique), 1))
        for i, cat in enumerate(unique):
            mask = cats == cat
            plt.scatter(df.loc[mask, "tsne_1"], df.loc[mask, "tsne_2"], s=36, alpha=0.85, label=str(cat), color=cmap(i))
        plt.legend(title=color_col, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.title(f"Setup-D embeddings colored by {color_col}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    out_dir = (args.out_dir or (results_dir / "diagnostics" / "embeddings")).resolve()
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

    train_rows = preds.loc[preds["split"].astype(str) == "trainval_full", "row_id"].astype(str)
    eval_rows = preds.loc[preds["split"].astype(str) == final_split_name, "row_id"].astype(str)
    if train_rows.empty or eval_rows.empty:
        raise ValueError(f"Could not resolve train/eval rows for split '{final_split_name}'.")

    train_df = df.loc[df["row_id"].astype(str).isin(set(train_rows))].reset_index(drop=True)
    eval_df = df.loc[df["row_id"].astype(str).isin(set(eval_rows))].reset_index(drop=True)
    X_train, y_train = _prepare_xy(train_df)
    X_eval, y_eval = _prepare_xy(eval_df)

    from tabpfn.model_loading import load_fitted_tabpfn_model

    fitted_model_path = Path(run_info["fitted_model_path"])
    if not fitted_model_path.exists():
        raise FileNotFoundError(
            f"Missing fitted model referenced by run_info.json: {fitted_model_path}. "
            "Run this script on the machine that also has the corresponding models/tabpfn-weights artifacts."
        )
    model = load_fitted_tabpfn_model(fitted_model_path, device="cpu")

    train_embeddings, eval_embeddings = _extract_embeddings(model, X_train, y_train, X_eval)
    combined_embeddings = np.vstack([train_embeddings, eval_embeddings])
    tsne = TSNE(n_components=2, random_state=int(args.random_state), perplexity=float(args.perplexity))
    coords = tsne.fit_transform(combined_embeddings)

    train_meta = train_df.loc[:, [c for c in ("row_id", ID_COL, "cohort", "site", "sample_type_mode", "time__forecast_horizon_days") if c in train_df.columns]].copy()
    train_meta["split_role"] = "trainval_full"
    train_meta["y_true"] = y_train
    train_meta["secretome_available"] = _secretome_available(train_df).astype(bool).values

    eval_meta = eval_df.loc[:, [c for c in ("row_id", ID_COL, "cohort", "site", "sample_type_mode", "time__forecast_horizon_days") if c in eval_df.columns]].copy()
    eval_meta["split_role"] = final_split_name
    eval_meta["y_true"] = y_eval
    eval_meta["secretome_available"] = _secretome_available(eval_df).astype(bool).values
    eval_preds = preds.loc[preds["split"].astype(str) == final_split_name, ["row_id", "y_true", "y_pred"]].copy()
    eval_preds["row_id"] = eval_preds["row_id"].astype(str)
    eval_meta = eval_meta.merge(eval_preds.rename(columns={"y_true": "y_true_pred_file"}), on="row_id", how="left")
    eval_meta["abs_error"] = np.abs(pd.to_numeric(eval_meta["y_true"], errors="coerce") - pd.to_numeric(eval_meta["y_pred"], errors="coerce"))

    plot_df = pd.concat([train_meta, eval_meta], ignore_index=True)
    plot_df["tsne_1"] = coords[:, 0]
    plot_df["tsne_2"] = coords[:, 1]
    plot_df["horizon_bin"] = _horizon_bin(plot_df.get("time__forecast_horizon_days", pd.Series(index=plot_df.index, dtype=float))).astype(str)
    try:
        plot_df["target_quantile"] = pd.qcut(pd.to_numeric(plot_df["y_true"], errors="coerce").rank(method="first"), q=4, labels=["q1", "q2", "q3", "q4"]).astype(str)
    except Exception:
        plot_df["target_quantile"] = "unknown"
    try:
        eval_mask = plot_df["split_role"].astype(str) == final_split_name
        plot_df.loc[eval_mask, "abs_error_bin"] = pd.qcut(
            pd.to_numeric(plot_df.loc[eval_mask, "abs_error"], errors="coerce").rank(method="first"),
            q=4,
            labels=["low", "mid_low", "mid_high", "high"],
        ).astype(str).values
    except Exception:
        plot_df["abs_error_bin"] = plot_df.get("abs_error_bin", pd.Series(index=plot_df.index, dtype=object)).fillna("unknown")

    plot_df.to_csv(out_dir / "embeddings_2d.csv", index=False)
    np.savez_compressed(
        out_dir / "embeddings_raw.npz",
        train_embeddings=train_embeddings,
        eval_embeddings=eval_embeddings,
        train_row_ids=train_df["row_id"].astype(str).to_numpy(),
        eval_row_ids=eval_df["row_id"].astype(str).to_numpy(),
    )

    for color_col in [
        "split_role",
        "cohort",
        "site",
        "sample_type_mode",
        "secretome_available",
        "horizon_bin",
        "target_quantile",
        "abs_error_bin",
    ]:
        _plot_embedding(plot_df, color_col, out_dir / f"tsne_by_{color_col}.png")

    print(f"[ok] wrote {out_dir}")


if __name__ == "__main__":
    main()
