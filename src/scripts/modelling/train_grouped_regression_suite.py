from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ID_COL = "Pseudonym"
Y_COL = "y"
EXCLUDE_X_COLS = {
    ID_COL,
    Y_COL,
    "target",
    "task",
    "feature_family",
    "row_id",
    "sample_id_current",
    "sample_id_target",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: object
    scale_numeric: bool = False
    impute_numeric: bool = True
    skip_native_importance: bool = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train grouped regression models with per-model folders.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--train-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-size", type=float, default=0.20)
    p.add_argument("--n-permutations", type=int, default=1000)
    p.add_argument("--perm-repeats", type=int, default=10)
    p.add_argument("--perm-top-k", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument(
        "--max-missing-frac",
        type=float,
        default=0.995,
        help="Drop features above this missing-value fraction based on the training split only.",
    )
    p.add_argument(
        "--min-non-missing",
        type=int,
        default=2,
        help="Drop features with fewer than this many observed values in the training split.",
    )
    p.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of models.",
    )
    return p.parse_args()


def _onehot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    denom = float(np.nanmax(y) - np.nanmin(y)) if len(y) else np.nan
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return rmse(y_true, y_pred) / denom


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return np.nan
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    return safe_corr(pd.Series(a).rank(method="average").to_numpy(float), pd.Series(b).rank(method="average").to_numpy(float))


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
        "pearson_r": safe_corr(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)),
        "spearman_r": safe_spearman(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)),
    }


def sanitize_feature_dtypes(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_bool_dtype(out[col]):
            continue
        missing = out[col].isna()
        out[col] = out[col].astype(str)
        out.loc[missing, col] = np.nan
    return out


def select_feature_columns(
    X: pd.DataFrame,
    *,
    max_missing_frac: float,
    min_non_missing: int,
) -> tuple[list[str], dict[str, int | float]]:
    if X.empty:
        return [], {
            "n_features_input": 0,
            "n_features_kept": 0,
            "dropped_constant_or_single_value": 0,
            "dropped_insufficient_observed": 0,
            "dropped_high_missing": 0,
        }

    non_missing = X.notna().sum()
    missing_frac = X.isna().mean()
    nunique = X.nunique(dropna=False)

    keep = pd.Series(True, index=X.columns, dtype=bool)
    drop_constant = nunique <= 1
    keep &= ~drop_constant

    drop_insufficient = keep & (non_missing < int(min_non_missing))
    keep &= ~drop_insufficient

    if float(max_missing_frac) < 1.0:
        drop_high_missing = keep & (missing_frac > float(max_missing_frac))
        keep &= ~drop_high_missing
    else:
        drop_high_missing = pd.Series(False, index=X.columns, dtype=bool)

    kept_cols = X.columns[keep].tolist()
    return kept_cols, {
        "n_features_input": int(X.shape[1]),
        "n_features_kept": int(len(kept_cols)),
        "dropped_constant_or_single_value": int(drop_constant.sum()),
        "dropped_insufficient_observed": int(drop_insufficient.sum()),
        "dropped_high_missing": int(drop_high_missing.sum()),
    }


def build_preprocessor(X: pd.DataFrame, spec: ModelSpec) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    if spec.impute_numeric:
        num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    else:
        num_steps = []
    if spec.scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _onehot())]) if categorical_cols else "drop"

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(X: pd.DataFrame, spec: ModelSpec) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(X, spec)), ("model", spec.builder())])


def make_model_specs(seed: int, n_jobs: int) -> tuple[list[ModelSpec], list[str]]:
    specs: list[ModelSpec] = [
        ModelSpec("dummy_mean", lambda: DummyRegressor(strategy="mean"), scale_numeric=False, impute_numeric=True, skip_native_importance=True),
        ModelSpec("linear", lambda: LinearRegression(), scale_numeric=True, impute_numeric=True),
        ModelSpec("ridge", lambda: Ridge(alpha=1.0), scale_numeric=True, impute_numeric=True),
        ModelSpec("bayesianridge", lambda: BayesianRidge(), scale_numeric=True, impute_numeric=True),
        ModelSpec("lasso", lambda: Lasso(alpha=0.01, max_iter=10000), scale_numeric=True, impute_numeric=True),
        ModelSpec("elasticnet", lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=seed), scale_numeric=True, impute_numeric=True),
        ModelSpec("dt", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=seed), scale_numeric=False, impute_numeric=True),
        ModelSpec("dt_pruned", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, ccp_alpha=0.01, random_state=seed), scale_numeric=False, impute_numeric=True),
        ModelSpec("bagging", lambda: BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=seed), n_estimators=200, bootstrap=True, random_state=seed, n_jobs=n_jobs), scale_numeric=False, impute_numeric=True),
        ModelSpec("rf", lambda: RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs), scale_numeric=False, impute_numeric=True),
        ModelSpec("extratrees", lambda: ExtraTreesRegressor(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs), scale_numeric=False, impute_numeric=True),
        ModelSpec("hgb", lambda: HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=400, random_state=seed), scale_numeric=False, impute_numeric=False),
        ModelSpec("gbr", lambda: GradientBoostingRegressor(random_state=seed), scale_numeric=False, impute_numeric=True),
    ]
    skipped: list[str] = []
    try:
        from xgboost import XGBRegressor  # type: ignore

        specs.append(
            ModelSpec(
                "xgboost",
                lambda: XGBRegressor(
                    n_estimators=500,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="reg:squarederror",
                    random_state=seed,
                    n_jobs=n_jobs,
                ),
                scale_numeric=False,
                impute_numeric=False,
            )
        )
    except Exception as exc:  # pragma: no cover
        skipped.append(f"xgboost: {exc}")

    try:
        from catboost import CatBoostRegressor  # type: ignore

        specs.append(
            ModelSpec(
                "catboost",
                lambda: CatBoostRegressor(
                    iterations=500,
                    depth=6,
                    learning_rate=0.05,
                    loss_function="RMSE",
                    random_seed=seed,
                    verbose=False,
                ),
                scale_numeric=False,
                impute_numeric=False,
            )
        )
    except Exception as exc:  # pragma: no cover
        skipped.append(f"catboost: {exc}")
    return specs, skipped


def resolve_tables(data_dir: Path | None, train_path: Path | None) -> list[Path]:
    if train_path is not None:
        if not train_path.exists():
            raise FileNotFoundError(train_path)
        return [train_path]
    if data_dir is None:
        raise ValueError("Provide either --train-path or --data-dir.")
    tables = sorted(data_dir.glob("train_*.parquet"))
    if not tables:
        raise FileNotFoundError(f"No train_*.parquet files found in {data_dir}")
    return tables


def make_block_permuted_y(y_true: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.empty_like(y_true, dtype=float)
    group_df = pd.DataFrame({"group": groups, "idx": np.arange(len(groups))})
    sizes = group_df.groupby("group", sort=False).size()
    strata: dict[int, list[str]] = {}
    for group_name, size in sizes.items():
        strata.setdefault(int(size), []).append(group_name)
    for _, group_names in strata.items():
        permuted = rng.permutation(group_names)
        for src_group, dst_group in zip(group_names, permuted):
            src_idx = group_df.loc[group_df["group"] == src_group, "idx"].to_numpy()
            dst_idx = group_df.loc[group_df["group"] == dst_group, "idx"].to_numpy()
            out[src_idx] = y_true[dst_idx]
    return out


def rmse_permutation_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    n_permutations: int,
    seed: int,
) -> dict[str, float | int | str]:
    observed = rmse(y_true, y_pred)
    rng = np.random.default_rng(seed)
    null_scores = np.asarray(
        [rmse(make_block_permuted_y(y_true, groups, rng), y_pred) for _ in range(int(n_permutations))],
        dtype=float,
    )
    p_value = float((1 + np.sum(null_scores <= observed)) / (1 + len(null_scores)))
    return {
        "metric": "rmse",
        "permutation_mode": "patient_block_posthoc_oof",
        "observed_rmse": float(observed),
        "null_rmse_mean": float(np.mean(null_scores)),
        "null_rmse_std": float(np.std(null_scores)),
        "p_value_rmse": p_value,
        "n_permutations": int(n_permutations),
        "n_groups": int(pd.Series(groups).nunique()),
    }


def native_importance(pipe: Pipeline) -> tuple[np.ndarray | None, np.ndarray | None]:
    model = pipe.named_steps["model"]
    if hasattr(pipe.named_steps["preprocess"], "get_feature_names_out"):
        names = pipe.named_steps["preprocess"].get_feature_names_out()
    else:
        return None, None
    if hasattr(model, "feature_importances_"):
        return np.asarray(names), np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim > 1:
            coef = coef.ravel()
        return np.asarray(names), np.abs(coef)
    return np.asarray(names), None


def permutation_importance_selected(
    pipe: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    top_k: int,
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    feat_names, native = native_importance(pipe)
    if feat_names is None:
        return pd.DataFrame()
    if native is not None and len(native):
        order = np.argsort(np.nan_to_num(native, nan=-np.inf))[::-1]
    else:
        order = np.arange(len(feat_names))
    keep = order[: min(int(top_k), len(order))]
    if len(keep) == 0 or len(y_val) < 2:
        return pd.DataFrame()

    base_pred = pipe.predict(X_val)
    base_rmse = rmse(y_val, base_pred)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for feat_name in feat_names[keep]:
        deltas: list[float] = []
        # Only permute original columns; transformed feature names are not directly accessible.
        if not str(feat_name).startswith("num__"):
            continue
        raw_col = str(feat_name).replace("num__", "", 1)
        if raw_col not in X_val.columns:
            continue
        for _ in range(int(n_repeats)):
            X_perm = X_val.copy()
            X_perm[raw_col] = rng.permutation(X_perm[raw_col].to_numpy())
            pred = pipe.predict(X_perm)
            deltas.append(rmse(y_val, pred) - base_rmse)
        rows.append(
            {
                "feature": raw_col,
                "importance_type": "permutation_delta_rmse",
                "importance_mean": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "n_repeats": int(n_repeats),
            }
        )
    return pd.DataFrame(rows)


def _model_bucket(name: str) -> str:
    if name in {"dummy_mean", "linear", "ridge", "bayesianridge", "lasso", "elasticnet"}:
        return "simple-models"
    return "trees"


def _metric_row(split: str, y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, object]:
    return {
        "split": split,
        "n_rows": int(len(y_true)),
        "n_groups": int(pd.Series(groups).nunique()),
        **metrics_dict(y_true, y_pred),
    }


def train_one_table(
    train_path: Path,
    out_root: Path,
    *,
    splits: int,
    seed: int,
    holdout_size: float,
    n_permutations: int,
    perm_repeats: int,
    perm_top_k: int,
    n_jobs: int,
    max_missing_frac: float,
    min_non_missing: int,
    models_filter: set[str] | None,
) -> None:
    df = pd.read_parquet(train_path)
    if ID_COL not in df.columns or Y_COL not in df.columns:
        raise ValueError(f"{train_path} missing required columns: {ID_COL}, {Y_COL}")

    df = df.copy()
    df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce")
    df = df[df[Y_COL].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{train_path} has no rows with non-null y.")

    all_feature_cols = [c for c in df.columns if c not in EXCLUDE_X_COLS]
    X_all = df[all_feature_cols].copy()
    X_all = sanitize_feature_dtypes(X_all)
    if X_all.empty:
        raise ValueError(f"{train_path} has no usable feature columns after selecting predictors.")

    y = df[Y_COL].to_numpy(dtype=float)
    groups = df[ID_COL].astype(str).to_numpy()
    n_groups = int(pd.Series(groups).nunique())
    if n_groups < 3:
        raise ValueError(f"{train_path} does not have enough patient groups for train/holdout evaluation.")

    gss = GroupShuffleSplit(n_splits=1, test_size=float(holdout_size), random_state=int(seed))
    trainval_idx, holdout_idx = next(gss.split(X_all, y, groups))
    X_trainval_full = X_all.iloc[trainval_idx].reset_index(drop=True)
    y_trainval = y[trainval_idx]
    g_trainval = groups[trainval_idx]
    X_holdout_full = X_all.iloc[holdout_idx].reset_index(drop=True)
    y_holdout = y[holdout_idx]
    g_holdout = groups[holdout_idx]
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_holdout = df.iloc[holdout_idx].reset_index(drop=True)

    if set(g_trainval) & set(g_holdout):
        raise RuntimeError(f"Patient leakage detected between trainval and holdout for {train_path.name}.")

    trainval_feature_cols, trainval_filter_report = select_feature_columns(
        X_trainval_full,
        max_missing_frac=max_missing_frac,
        min_non_missing=min_non_missing,
    )
    if not trainval_feature_cols:
        raise ValueError(f"{train_path} has no usable feature columns after missingness filtering.")

    X_trainval = X_trainval_full.loc[:, trainval_feature_cols].copy()
    X_trainval = X_trainval_full.loc[:, trainval_feature_cols].copy()
    X_holdout = X_holdout_full.loc[:, trainval_feature_cols].copy()

    n_splits = min(int(splits), int(pd.Series(g_trainval).nunique()))
    if n_splits < 2:
        raise ValueError(f"{train_path} does not have enough trainval patient groups for CV.")

    cv = list(GroupKFold(n_splits=n_splits).split(X_trainval, y_trainval, g_trainval))
    specs, skipped = make_model_specs(seed, n_jobs)
    if models_filter is not None:
        specs = [s for s in specs if s.name in models_filter]

    simple_root = out_root / "simple-models" / train_path.stem
    tree_root = out_root / "trees" / train_path.stem
    simple_root.mkdir(parents=True, exist_ok=True)
    tree_root.mkdir(parents=True, exist_ok=True)
    for bucket_root in (simple_root, tree_root):
        (bucket_root / "skipped_models.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")

    meta_cols_for_preds = [c for c in df.columns if c not in all_feature_cols and c not in {Y_COL}]

    for spec in specs:
        model_dir = out_root / _model_bucket(spec.name) / train_path.stem / spec.name
        model_dir.mkdir(parents=True, exist_ok=True)

        fold_rows: list[dict[str, object]] = []
        oof_pred = np.full(len(df_trainval), np.nan, dtype=float)
        fi_rows: list[dict[str, object]] = []
        filter_rows: list[dict[str, object]] = [
            {
                "scope": "trainval_final",
                "fold": np.nan,
                **trainval_filter_report,
            }
        ]

        for fold_idx, (tr_idx, va_idx) in enumerate(cv, start=1):
            X_train_full = X_trainval.iloc[tr_idx].copy()
            X_val_full = X_trainval.iloc[va_idx].copy()
            y_train = y_trainval[tr_idx]
            y_val = y_trainval[va_idx]
            g_train = g_trainval[tr_idx]
            g_val = g_trainval[va_idx]
            if set(g_train) & set(g_val):
                raise RuntimeError(f"Group leakage in {train_path.name} fold {fold_idx} for model {spec.name}")

            fold_feature_cols, fold_filter_report = select_feature_columns(
                X_train_full,
                max_missing_frac=max_missing_frac,
                min_non_missing=min_non_missing,
            )
            if not fold_feature_cols:
                raise ValueError(f"{train_path.name} fold {fold_idx} has no usable features for model {spec.name}")
            X_train = X_train_full.loc[:, fold_feature_cols].copy()
            X_val = X_val_full.loc[:, fold_feature_cols].copy()
            filter_rows.append({"scope": "cv_train", "fold": fold_idx, **fold_filter_report})

            pipe = build_pipeline(X_train, spec)
            pipe.fit(X_train, y_train)
            pred_train = np.asarray(pipe.predict(X_train), dtype=float)
            pred_val = np.asarray(pipe.predict(X_val), dtype=float)
            oof_pred[va_idx] = pred_val

            fold_rows.append({"fold": fold_idx, **_metric_row("train", y_train, pred_train, g_train)})
            fold_rows.append({"fold": fold_idx, **_metric_row("val", y_val, pred_val, g_val)})

            if not spec.skip_native_importance:
                names, native = native_importance(pipe)
                if names is not None and native is not None:
                    fi_rows.extend(
                        [
                            {
                                "fold": fold_idx,
                                "feature": str(name),
                                "importance_type": "native",
                                "importance_mean": float(val),
                                "importance_std": np.nan,
                                "n_repeats": np.nan,
                            }
                            for name, val in zip(names, native)
                        ]
                    )
                perm_df = permutation_importance_selected(
                    pipe,
                    X_val,
                    y_val,
                    top_k=perm_top_k,
                    n_repeats=perm_repeats,
                    seed=seed + fold_idx,
                )
                if not perm_df.empty:
                    perm_df.insert(0, "fold", fold_idx)
                    fi_rows.extend(perm_df.to_dict("records"))

        if np.isnan(oof_pred).any():
            raise RuntimeError(f"OOF predictions incomplete for {train_path.name} model {spec.name}")

        fold_df = pd.DataFrame(fold_rows)
        fold_df.to_csv(model_dir / "metrics_folds.csv", index=False)
        pd.DataFrame(filter_rows).to_csv(model_dir / "feature_filtering_folds.csv", index=False)

        final_pipe = build_pipeline(X_trainval, spec)
        final_pipe.fit(X_trainval, y_trainval)
        pred_trainval_final = np.asarray(final_pipe.predict(X_trainval), dtype=float)
        pred_holdout = np.asarray(final_pipe.predict(X_holdout), dtype=float)

        train_rows = fold_df[fold_df["split"] == "train"].copy()
        summary_df = pd.DataFrame(
            [
                {
                    "split": "train",
                    "n_rows": int(train_rows["n_rows"].sum()),
                    "n_groups": int(pd.Series(g_trainval).nunique()),
                    **{
                        k: float(pd.to_numeric(train_rows[k], errors="coerce").mean())
                        for k in ["r2", "mae", "rmse", "nrmse", "pearson_r", "spearman_r"]
                    },
                },
                _metric_row("val", y_trainval, oof_pred, g_trainval),
                _metric_row("test", y_holdout, pred_holdout, g_holdout),
                _metric_row("trainval_final", y_trainval, pred_trainval_final, g_trainval),
            ]
        )
        summary_df.to_csv(model_dir / "metrics_summary.csv", index=False)

        pred_trainval_df = df_trainval[meta_cols_for_preds].copy()
        pred_trainval_df["split"] = "val"
        pred_trainval_df["y_true"] = y_trainval
        pred_trainval_df["y_pred"] = oof_pred
        pred_holdout_df = df_holdout[meta_cols_for_preds].copy()
        pred_holdout_df["split"] = "test"
        pred_holdout_df["y_true"] = y_holdout
        pred_holdout_df["y_pred"] = pred_holdout
        pred_df = pd.concat([pred_trainval_df, pred_holdout_df], ignore_index=True)
        pred_df.to_csv(model_dir / "predictions.csv", index=False)

        sig_rows = [
            {"split": "val", **rmse_permutation_test(y_trainval, oof_pred, g_trainval, n_permutations=n_permutations, seed=seed)},
            {"split": "test", **rmse_permutation_test(y_holdout, pred_holdout, g_holdout, n_permutations=n_permutations, seed=seed + 1)},
        ]
        pd.DataFrame(sig_rows).to_csv(model_dir / "significance.csv", index=False)

        fi_df = pd.DataFrame(fi_rows)
        if not fi_df.empty:
            fi_df.to_csv(model_dir / "feature_importance_folds.csv", index=False)
            fi_summary = (
                fi_df.groupby(["feature", "importance_type"], as_index=False)
                .agg(
                    importance_mean=("importance_mean", "mean"),
                    importance_std=("importance_mean", "std"),
                    n_folds=("fold", "nunique"),
                )
                .sort_values(["importance_type", "importance_mean"], ascending=[True, False])
            )
        else:
            fi_summary = pd.DataFrame(columns=["feature", "importance_type", "importance_mean", "importance_std", "n_folds"])
        fi_summary.to_csv(model_dir / "feature_importance_summary.csv", index=False)

        joblib.dump(final_pipe, model_dir / "model.joblib")

        run_info = {
            "train_path": str(train_path),
            "model": spec.name,
            "n_rows_total": int(len(df)),
            "n_rows_trainval": int(len(df_trainval)),
            "n_rows_holdout": int(len(df_holdout)),
            "n_groups_total": int(n_groups),
            "n_groups_trainval": int(pd.Series(g_trainval).nunique()),
            "n_groups_holdout": int(pd.Series(g_holdout).nunique()),
            "n_features_input": int(X_all.shape[1]),
            "n_features": int(X_trainval.shape[1]),
            "splits": int(n_splits),
            "seed": int(seed),
            "holdout_size": float(holdout_size),
            "n_permutations": int(n_permutations),
            "perm_repeats": int(perm_repeats),
            "perm_top_k": int(perm_top_k),
            "n_jobs": int(n_jobs),
            "max_missing_frac": float(max_missing_frac),
            "min_non_missing": int(min_non_missing),
            "split_strategy": "GroupShuffleSplit + GroupKFold",
            "feature_filtering_trainval": trainval_filter_report,
            "feature_columns": X_trainval.columns.tolist(),
        }
        (model_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
        print(f"[ok] {train_path.stem} | {spec.name} -> {model_dir}")


def main() -> None:
    args = parse_args()
    if not 0.0 <= float(args.max_missing_frac) <= 1.0:
        raise ValueError("--max-missing-frac must be between 0 and 1.")
    if int(args.min_non_missing) < 1:
        raise ValueError("--min-non-missing must be at least 1.")
    tables = resolve_tables(args.data_dir, args.train_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_filter = set(args.models) if args.models else None
    for train_path in tables:
        train_one_table(
            train_path,
            args.out_dir,
            splits=int(args.splits),
            seed=int(args.seed),
            holdout_size=float(args.holdout_size),
            n_permutations=int(args.n_permutations),
            perm_repeats=int(args.perm_repeats),
            perm_top_k=int(args.perm_top_k),
            n_jobs=int(args.n_jobs),
            max_missing_frac=float(args.max_missing_frac),
            min_non_missing=int(args.min_non_missing),
            models_filter=models_filter,
        )


if __name__ == "__main__":
    main()
