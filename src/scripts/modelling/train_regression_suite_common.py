from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[3]

warnings.filterwarnings(
    "ignore",
    message=r"Skipping features without any observed values: .*",
    category=UserWarning,
    module=r"sklearn\.impute\._base",
)
warnings.filterwarnings(
    "ignore",
    category=ConvergenceWarning,
    module=r"sklearn\.linear_model\._coordinate_descent",
)

ID_COL = "Pseudonym"
ROW_ID_COL = "row_id"
Y_COL = "y"
COHORT_COL = "cohort"
SAMPLE_TYPE_COL = "sample_type_mode"

ALL_SCOPE = "__all__"
ROW_WEIGHTED = "row_weighted"
PATIENT_WEIGHTED = "patient_weighted"
SECRETOME_AVAILABLE = "secretome_available"
SECRETOME_UNAVAILABLE = "secretome_unavailable"
METRIC_NAMES = ["r2", "mae", "rmse", "nrmse", "pearson_r", "spearman_r"]
BASELINE_MODEL = "persistence"
LINEAR_INTERPRETABLE_MODELS = {"linear", "ridge", "bayesianridge", "lasso", "elasticnet"}

META_EXCLUDE_BASE = {
    ROW_ID_COL,
    ID_COL,
    Y_COL,
    "eval_split",
    "prev_sample_id",
    "next_sample_id",
    "prev_visit",
    "next_visit",
    "prev_timepoint",
    "next_timepoint",
    "next_days_relative_to_eti",
    "delta_days",
    "prev_days_relative_to_eti",
    "baseline_sample_id",
    "baseline_days_relative_to_eti",
    "n_obs_patient",
    "prev_obs_index",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: Callable[[], object]
    scale_numeric: bool = True
    impute_numeric: bool = True


@dataclass(frozen=True)
class SplitConfig:
    split_mode: str
    site_col: str | None = None
    external_sites: tuple[str, ...] = ()
    external_flag_col: str | None = None
    external_flag_values: tuple[str, ...] = ()
    setup_name: str = "all_covariates"


def resolve_tables(data_dir: Path | None, train_path: Path | None, pattern: str) -> list[Path]:
    if train_path is not None:
        if not train_path.exists():
            raise FileNotFoundError(train_path)
        return [train_path]
    if data_dir is None:
        raise ValueError("Provide either --train-path or --data-dir.")
    tables = sorted(data_dir.glob(pattern))
    if not tables:
        raise FileNotFoundError(f"No {pattern} files found in {data_dir}")
    return tables


def _progress(message: str, *, progress_path: Path | None = None) -> None:
    ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[progress] {ts} {message}"
    print(line, flush=True)
    if progress_path is not None:
        with progress_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _task_name_from_path(path: Path) -> str:
    parts = path.stem.split("__")
    if len(parts) >= 2 and parts[0].startswith("train"):
        return parts[1]
    return path.stem


def _onehot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def sanitize_feature_dtypes(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_bool_dtype(out[col]):
            continue
        missing = out[col].isna()
        out[col] = out[col].astype(str)
        out.loc[missing, col] = np.nan
    return out


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    rmse = _rmse(y_true, y_pred)
    if len(y) == 0:
        return np.nan
    y_range = float(np.nanmax(y) - np.nanmin(y))
    if y_range > 0:
        return float(rmse / y_range)
    y_std = float(np.nanstd(y, ddof=0))
    if y_std > 0:
        return float(rmse / y_std)
    return np.nan


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return np.nan
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    return _safe_corr(ra, rb)


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": _rmse(y_true, y_pred),
        "nrmse": _nrmse(y_true, y_pred),
        "pearson_r": _safe_corr(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)),
        "spearman_r": _safe_spearman(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)),
    }


def _patient_weighted_metrics(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    gdf = pd.DataFrame({"group": groups, "y_true": y_true, "y_pred": y_pred})
    if gdf.empty:
        out_empty = {k: np.nan for k in METRIC_NAMES}
        out_empty["n_patients_r2"] = 0
        return out_empty
    group_metrics = []
    n_patients_r2 = 0
    for _, sub in gdf.groupby("group", dropna=False):
        gm = metrics_dict(sub["y_true"].to_numpy(dtype=float), sub["y_pred"].to_numpy(dtype=float))
        if len(sub) < 3:
            gm["r2"] = np.nan
        elif np.isfinite(gm.get("r2", np.nan)):
            n_patients_r2 += 1
        group_metrics.append(gm)
    mdf = pd.DataFrame(group_metrics)
    out: dict[str, float] = {}
    for key in METRIC_NAMES:
        vals = pd.to_numeric(mdf[key], errors="coerce").to_numpy(dtype=float)
        out[key] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
    out["n_patients_r2"] = int(n_patients_r2)
    return out


def _bh_fdr(pvalues: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvalues, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return pd.Series(out, index=pvalues.index)
    idx = np.where(valid)[0]
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    q = np.empty_like(ranked)
    prev = 1.0
    m = len(ranked)
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(prev, ranked[i] * m / rank)
        q[i] = val
        prev = val
    out[idx[order]] = q
    return pd.Series(out, index=pvalues.index)


def build_preprocessor(X: pd.DataFrame, spec: ModelSpec) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    num_steps: list[tuple[str, object]] = []
    if spec.impute_numeric:
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if spec.scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", _onehot())])

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))
    if not transformers:
        raise ValueError("No usable feature columns after preprocessing selection.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(X: pd.DataFrame, spec: ModelSpec) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(X, spec)), ("model", spec.builder())])


def _build_xgb_regressor(*, seed: int, n_jobs: int, use_gpu: bool):
    from xgboost import XGBRegressor  # type: ignore

    common = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "random_state": seed,
        "n_jobs": n_jobs,
    }
    if use_gpu:
        try:
            return XGBRegressor(**(common | {"tree_method": "hist", "device": "cuda"}))
        except TypeError:
            return XGBRegressor(**(common | {"tree_method": "gpu_hist"}))
    return XGBRegressor(**(common | {"tree_method": "hist"}))


def _build_catboost_regressor(*, seed: int, use_gpu: bool):
    from catboost import CatBoostRegressor  # type: ignore

    common = {
        "iterations": 500,
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "random_seed": seed,
        "verbose": False,
        "task_type": "GPU" if use_gpu else "CPU",
    }
    if use_gpu:
        return CatBoostRegressor(**(common | {"devices": "0"}))
    return CatBoostRegressor(**common)


def model_specs(*, seed: int, n_jobs: int, lasso_alpha: float, device: str = "auto") -> list[ModelSpec]:
    device_norm = str(device).strip().lower()
    use_gpu = device_norm in {"cuda", "gpu"} or (device_norm == "auto" and False)
    specs: list[ModelSpec] = [
        ModelSpec("persistence", lambda: DummyRegressor(strategy="mean"), scale_numeric=False),
        ModelSpec("dummy_mean", lambda: DummyRegressor(strategy="mean"), scale_numeric=False),
        ModelSpec("linear", lambda: LinearRegression(), scale_numeric=True),
        ModelSpec("ridge", lambda: Ridge(alpha=1.0), scale_numeric=True),
        ModelSpec("bayesianridge", lambda: BayesianRidge(), scale_numeric=True),
        ModelSpec("lasso", lambda: Lasso(alpha=float(lasso_alpha), max_iter=50000), scale_numeric=True),
        ModelSpec("elasticnet", lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=seed), scale_numeric=True),
        ModelSpec("dt", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=seed), scale_numeric=False),
        ModelSpec("dt_pruned", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, ccp_alpha=0.01, random_state=seed), scale_numeric=False),
        ModelSpec("bagging", lambda: BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=seed), n_estimators=200, bootstrap=True, random_state=seed, n_jobs=n_jobs), scale_numeric=False),
        ModelSpec("rf", lambda: RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs), scale_numeric=False),
        ModelSpec("extratrees", lambda: ExtraTreesRegressor(n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs), scale_numeric=False),
        ModelSpec("hgb", lambda: HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=400, random_state=seed), scale_numeric=False, impute_numeric=False),
        ModelSpec("gbr", lambda: GradientBoostingRegressor(random_state=seed), scale_numeric=False),
    ]

    try:
        specs.append(
            ModelSpec(
                "xgboost",
                lambda: _build_xgb_regressor(seed=seed, n_jobs=n_jobs, use_gpu=use_gpu),
                scale_numeric=False,
                impute_numeric=False,
            )
        )
    except Exception:
        pass

    try:
        specs.append(
            ModelSpec(
                "catboost",
                lambda: _build_catboost_regressor(seed=seed, use_gpu=use_gpu),
                scale_numeric=False,
                impute_numeric=False,
            )
        )
    except Exception:
        pass

    return specs


def _infer_secretome_available(df: pd.DataFrame) -> pd.Series | None:
    for col in ["hist__n_obs__secr", "xprev__secr__secr__panel_available", "secr__panel_available"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0).gt(0).reset_index(drop=True)
    secr_cols = [c for c in df.columns if c.startswith("secr__") or "__secr__" in c]
    if secr_cols:
        return df[secr_cols].notna().any(axis=1).reset_index(drop=True)
    return None


def _prepare_xy(df: pd.DataFrame, exclude_cols: set[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series, pd.Series | None]:
    if Y_COL not in df.columns:
        raise ValueError(f"Training table missing '{Y_COL}' column.")
    if ID_COL not in df.columns:
        raise ValueError(f"Training table missing '{ID_COL}' column.")
    if COHORT_COL not in df.columns:
        raise ValueError(f"Training table missing '{COHORT_COL}' column.")

    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = sanitize_feature_dtypes(df[feature_cols].copy())
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y)
    X = X.loc[valid].reset_index(drop=True)
    y = y[valid]
    groups = df.loc[valid, ID_COL].astype(str).to_numpy()
    cohorts = df.loc[valid, COHORT_COL].astype(str).reset_index(drop=True)
    secretome_available = _infer_secretome_available(df.loc[valid].reset_index(drop=True))
    return X, y, groups, cohorts, secretome_available


def _feature_names(pipe: Pipeline) -> np.ndarray | None:
    prep = pipe.named_steps["preprocess"]
    try:
        return prep.get_feature_names_out()
    except Exception:
        return None


def _extract_coefficients(pipe: Pipeline) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    feat_names = _feature_names(pipe)
    if feat_names is None:
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    coef = np.asarray(model.coef_, dtype=float).ravel()
    n = min(len(feat_names), len(coef))
    return pd.DataFrame(
        {
            "feature": feat_names[:n],
            "coefficient": coef[:n],
            "abs_coefficient": np.abs(coef[:n]),
        }
    )


def _importance_map(pipe: Pipeline) -> dict[str, float]:
    model = pipe.named_steps["model"]
    feat_names = _feature_names(pipe)
    if feat_names is None:
        return {}
    vals = None
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float).ravel()
    elif hasattr(model, "estimators_"):
        per_est = []
        for est in getattr(model, "estimators_", []):
            if hasattr(est, "feature_importances_"):
                per_est.append(np.asarray(est.feature_importances_, dtype=float).ravel())
        if per_est:
            vals = np.nanmean(np.vstack(per_est), axis=0)
    if vals is None:
        return {}
    n = min(len(feat_names), len(vals))
    return {str(feat_names[i]): float(vals[i]) for i in range(n)}


def _extract_feature_importances(pipe: Pipeline) -> pd.DataFrame:
    fmap = _importance_map(pipe)
    if not fmap:
        return pd.DataFrame(columns=["feature", "importance", "abs_importance"])
    items = list(fmap.items())
    return pd.DataFrame(
        {
            "feature": [k for k, _ in items],
            "importance": [v for _, v in items],
            "abs_importance": [abs(v) for _, v in items],
        }
    )


def _metric_rows(
    *,
    target: str,
    setup: str,
    model: str,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_series: pd.Series | np.ndarray | None = None,
    cohort_series: pd.Series | np.ndarray | None = None,
    secretome_available_series: pd.Series | np.ndarray | None = None,
    fold_id: int | None = None,
) -> list[dict]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    groups = np.asarray(group_series, dtype=str) if group_series is not None else None
    cohorts = np.asarray(cohort_series, dtype=str) if cohort_series is not None else None
    secretome_available = (
        np.asarray(secretome_available_series, dtype=bool) if secretome_available_series is not None else None
    )

    def _scope_rows(scope_name: str, mask: np.ndarray) -> list[dict]:
        rows: list[dict] = []
        secretome_masks = [(ALL_SCOPE, mask)]
        if secretome_available is not None:
            avail_mask = mask & secretome_available
            unavail_mask = mask & ~secretome_available
            if int(avail_mask.sum()) > 0:
                secretome_masks.append((SECRETOME_AVAILABLE, avail_mask))
            if int(unavail_mask.sum()) > 0:
                secretome_masks.append((SECRETOME_UNAVAILABLE, unavail_mask))

        for secretome_scope, scoped_mask in secretome_masks:
            ys = y_true_arr[scoped_mask]
            ps = y_pred_arr[scoped_mask]
            gs = groups[scoped_mask] if groups is not None else None
            n_patients = int(pd.Series(gs).nunique()) if gs is not None else np.nan

            row = {
                "target": target,
                "setup": setup,
                "model": model,
                "split": split_name,
                "fold": fold_id,
                "cohort_scope": scope_name,
                "secretome_scope": secretome_scope,
                "weighting": ROW_WEIGHTED,
                "n_rows": int(scoped_mask.sum()),
                "n_patients": n_patients,
                "n_patients_r2": np.nan,
            }
            row.update(metrics_dict(ys, ps))
            rows.append(row)

            if gs is not None:
                prow = {
                    "target": target,
                    "setup": setup,
                    "model": model,
                    "split": split_name,
                    "fold": fold_id,
                    "cohort_scope": scope_name,
                    "secretome_scope": secretome_scope,
                    "weighting": PATIENT_WEIGHTED,
                    "n_rows": int(scoped_mask.sum()),
                    "n_patients": n_patients,
                    "n_patients_r2": np.nan,
                }
                prow.update(_patient_weighted_metrics(ys, ps, gs))
                rows.append(prow)

        return rows

    if len(y_true_arr) == 0:
        return []

    rows: list[dict] = []
    all_mask = np.ones(len(y_true_arr), dtype=bool)
    rows.extend(_scope_rows(ALL_SCOPE, all_mask))

    if cohorts is not None:
        for cohort in sorted(pd.unique(cohorts)):
            c_mask = cohorts == cohort
            if int(c_mask.sum()) == 0:
                continue
            rows.extend(_scope_rows(str(cohort), c_mask))
    return rows


def _prediction_rows(
    *,
    target: str,
    setup: str,
    model: str,
    split_name: str,
    fold_id: int | None,
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    secretome_available_series: pd.Series | np.ndarray | None = None,
) -> list[dict]:
    out: list[dict] = []
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    secretome_available = (
        np.asarray(secretome_available_series, dtype=bool) if secretome_available_series is not None else None
    )
    split_label = {"cv_train": "train", "cv_val": "val"}.get(split_name, split_name)
    meta_cols = [
        ROW_ID_COL,
        ID_COL,
        COHORT_COL,
        "site_current",
        "site_eval_group",
        SAMPLE_TYPE_COL,
        "eval_split",
        "prev_sample_id",
        "next_sample_id",
        "prev_visit",
        "next_visit",
        "prev_days_relative_to_eti",
        "next_days_relative_to_eti",
        "delta_days",
        "baseline_sample_id",
        "baseline_days_relative_to_eti",
        "n_obs_patient",
        "prev_obs_index",
    ]
    meta_use = [c for c in meta_cols if c in meta_df.columns]
    meta_view = meta_df.reset_index(drop=True)[meta_use].copy()

    for idx in range(len(meta_view)):
        row = {
            "target": target,
            "setup": setup,
            "model": model,
            "split": split_label,
            "fold": fold_id,
            "y_true": float(y_true_arr[idx]),
            "y_pred": float(y_pred_arr[idx]),
        }
        if secretome_available is not None:
            row["secretome_available"] = bool(secretome_available[idx])
        row.update(meta_view.iloc[idx].to_dict())
        out.append(row)
    return out


def _gap_rows(
    *,
    target: str,
    setup: str,
    model: str,
    fold_id: int,
    train_rows: list[dict],
    val_rows: list[dict],
) -> list[dict]:
    train_map = {(r["cohort_scope"], r["secretome_scope"], r["weighting"]): r for r in train_rows}
    val_map = {(r["cohort_scope"], r["secretome_scope"], r["weighting"]): r for r in val_rows}
    keys = sorted(set(train_map.keys()).intersection(set(val_map.keys())))
    out: list[dict] = []
    for cohort_scope, secretome_scope, weighting in keys:
        tr = train_map[(cohort_scope, secretome_scope, weighting)]
        va = val_map[(cohort_scope, secretome_scope, weighting)]
        tr_rmse = float(tr.get("rmse", np.nan))
        va_rmse = float(va.get("rmse", np.nan))
        tr_mae = float(tr.get("mae", np.nan))
        va_mae = float(va.get("mae", np.nan))
        tr_r2 = float(tr.get("r2", np.nan))
        va_r2 = float(va.get("r2", np.nan))
        out.append(
            {
                "target": target,
                "setup": setup,
                "model": model,
                "fold": fold_id,
                "cohort_scope": cohort_scope,
                "secretome_scope": secretome_scope,
                "weighting": weighting,
                "n_rows_train": tr.get("n_rows", np.nan),
                "n_rows_val": va.get("n_rows", np.nan),
                "n_patients_train": tr.get("n_patients", np.nan),
                "n_patients_val": va.get("n_patients", np.nan),
                "rmse_train": tr_rmse,
                "rmse_val": va_rmse,
                "rmse_gap_val_minus_train": va_rmse - tr_rmse if np.isfinite(tr_rmse) and np.isfinite(va_rmse) else np.nan,
                "rmse_ratio_val_over_train": va_rmse / tr_rmse if np.isfinite(tr_rmse) and tr_rmse > 0 and np.isfinite(va_rmse) else np.nan,
                "mae_train": tr_mae,
                "mae_val": va_mae,
                "mae_gap_val_minus_train": va_mae - tr_mae if np.isfinite(tr_mae) and np.isfinite(va_mae) else np.nan,
                "r2_train": tr_r2,
                "r2_val": va_r2,
                "r2_gap_train_minus_val": tr_r2 - va_r2 if np.isfinite(tr_r2) and np.isfinite(va_r2) else np.nan,
            }
        )
    return out


def _delta_vs_baseline(table: pd.DataFrame, source: str) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    needed = {"target", "setup", "model", "cohort_scope", "secretome_scope", "weighting", "r2", "rmse", "nrmse", "mae"}
    if not needed.issubset(set(table.columns)):
        return pd.DataFrame()
    baseline_name = BASELINE_MODEL if (table["model"] == BASELINE_MODEL).any() else "dummy_mean"
    base = table[table["model"] == baseline_name][
        ["target", "setup", "cohort_scope", "secretome_scope", "weighting", "r2", "rmse", "nrmse", "mae"]
    ].rename(columns={"r2": "baseline_r2", "rmse": "baseline_rmse", "nrmse": "baseline_nrmse", "mae": "baseline_mae"})
    merged = table.merge(base, on=["target", "setup", "cohort_scope", "secretome_scope", "weighting"], how="left")
    merged["baseline_model"] = baseline_name
    merged["delta_r2_vs_baseline"] = merged["r2"] - merged["baseline_r2"]
    merged["delta_rmse_vs_baseline"] = merged["baseline_rmse"] - merged["rmse"]
    merged["delta_nrmse_vs_baseline"] = merged["baseline_nrmse"] - merged["nrmse"]
    merged["delta_mae_vs_baseline"] = merged["baseline_mae"] - merged["mae"]
    merged["source"] = source
    return merged


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def _materialize_suite_outputs(
    *,
    out_dir: Path,
    fold_rows: list[dict],
    gap_rows: list[dict],
    holdout_rows: list[dict],
    perm_rows: list[dict],
    coef_rows: list[dict],
    importance_rows: list[dict],
    bootstrap_rows: list[dict],
    prediction_rows: list[dict],
) -> None:
    fold_df = pd.DataFrame(fold_rows)
    gap_df = pd.DataFrame(gap_rows)
    holdout_df = pd.DataFrame(holdout_rows)
    perm_df = pd.DataFrame(perm_rows)
    coef_df = pd.DataFrame(coef_rows)
    importance_df = pd.DataFrame(importance_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    if not fold_df.empty:
        cv_summary = (
            fold_df.groupby(["target", "setup", "model", "split", "cohort_scope", "secretome_scope", "weighting"], as_index=False)
            .agg(
                n_folds=("fold", "nunique"),
                n_rows_total=("n_rows", "sum"),
                n_patients_mean=("n_patients", "mean"),
                n_patients_r2_mean=("n_patients_r2", "mean"),
                r2_mean=("r2", "mean"),
                r2_std=("r2", "std"),
                mae_mean=("mae", "mean"),
                mae_std=("mae", "std"),
                rmse_mean=("rmse", "mean"),
                rmse_std=("rmse", "std"),
                nrmse_mean=("nrmse", "mean"),
                nrmse_std=("nrmse", "std"),
                pearson_r_mean=("pearson_r", "mean"),
                spearman_r_mean=("spearman_r", "mean"),
            )
        )
    else:
        cv_summary = pd.DataFrame()

    if not gap_df.empty:
        gap_summary = (
            gap_df.groupby(["target", "setup", "model", "cohort_scope", "secretome_scope", "weighting"], as_index=False)
            .agg(
                n_folds=("fold", "nunique"),
                rmse_gap_mean=("rmse_gap_val_minus_train", "mean"),
                rmse_gap_std=("rmse_gap_val_minus_train", "std"),
                rmse_ratio_mean=("rmse_ratio_val_over_train", "mean"),
                rmse_ratio_std=("rmse_ratio_val_over_train", "std"),
                mae_gap_mean=("mae_gap_val_minus_train", "mean"),
                mae_gap_std=("mae_gap_val_minus_train", "std"),
                r2_gap_mean=("r2_gap_train_minus_val", "mean"),
                r2_gap_std=("r2_gap_train_minus_val", "std"),
            )
        )
    else:
        gap_summary = pd.DataFrame()

    delta_parts: list[pd.DataFrame] = []
    if not cv_summary.empty:
        cv_val = cv_summary[cv_summary["split"] == "cv_val"].copy()
        cv_val = cv_val.rename(columns={"r2_mean": "r2", "rmse_mean": "rmse", "nrmse_mean": "nrmse", "mae_mean": "mae"})
        delta_parts.append(_delta_vs_baseline(cv_val, source="cv_val_mean"))
    if not holdout_df.empty:
        delta_parts.append(_delta_vs_baseline(holdout_df.copy(), source="holdout"))
    delta_df = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()

    if not perm_df.empty:
        perm_df["permutation_qvalue_bh_global"] = _bh_fdr(perm_df["permutation_pvalue"])
        perm_df["permutation_qvalue_bh_within_setup_model_split"] = perm_df.groupby(["setup", "model", "split"])["permutation_pvalue"].transform(_bh_fdr)
        perm_df["permutation_qvalue_bh_within_setup_model"] = perm_df["permutation_qvalue_bh_within_setup_model_split"]

        if not cv_summary.empty:
            cv_for_perm = cv_summary[
                (cv_summary["split"] == "cv_val")
                & (cv_summary["cohort_scope"] == ALL_SCOPE)
                & (cv_summary["secretome_scope"] == ALL_SCOPE)
                & (cv_summary["weighting"] == ROW_WEIGHTED)
            ][["target", "setup", "model", "r2_mean", "rmse_mean", "nrmse_mean", "mae_mean"]]
            baseline_name = BASELINE_MODEL if (cv_for_perm["model"] == BASELINE_MODEL).any() else "dummy_mean"
            dummy_ref = cv_for_perm[cv_for_perm["model"] == baseline_name][
                ["target", "setup", "r2_mean", "rmse_mean", "nrmse_mean", "mae_mean"]
            ].rename(
                columns={
                    "r2_mean": "baseline_r2_mean",
                    "rmse_mean": "baseline_rmse_mean",
                    "nrmse_mean": "baseline_nrmse_mean",
                    "mae_mean": "baseline_mae_mean",
                }
            )
            cv_perm_mask = perm_df["split"].astype(str).eq("cv_val")
            perm_df.loc[cv_perm_mask, "baseline_model"] = baseline_name
            cv_merged = perm_df.loc[cv_perm_mask].merge(cv_for_perm, on=["target", "setup", "model"], how="left").merge(
                dummy_ref, on=["target", "setup"], how="left"
            )
            for col in [
                "r2_mean",
                "rmse_mean",
                "nrmse_mean",
                "mae_mean",
                "baseline_r2_mean",
                "baseline_rmse_mean",
                "baseline_nrmse_mean",
                "baseline_mae_mean",
            ]:
                perm_df.loc[cv_perm_mask, col] = cv_merged[col].to_numpy()
            perm_df.loc[cv_perm_mask, "delta_r2_vs_baseline_cv"] = cv_merged["r2_mean"] - cv_merged["baseline_r2_mean"]
            perm_df.loc[cv_perm_mask, "delta_rmse_vs_baseline_cv"] = cv_merged["baseline_rmse_mean"] - cv_merged["rmse_mean"]
            perm_df.loc[cv_perm_mask, "delta_nrmse_vs_baseline_cv"] = cv_merged["baseline_nrmse_mean"] - cv_merged["nrmse_mean"]
            perm_df.loc[cv_perm_mask, "delta_mae_vs_baseline_cv"] = cv_merged["baseline_mae_mean"] - cv_merged["mae_mean"]

    _write_csv_atomic(fold_df, out_dir / "cv_fold_metrics.csv")
    _write_csv_atomic(cv_summary, out_dir / "cv_summary.csv")
    _write_csv_atomic(gap_df, out_dir / "cv_overfit_gaps.csv")
    _write_csv_atomic(gap_summary, out_dir / "cv_overfit_summary.csv")
    _write_csv_atomic(holdout_df, out_dir / "holdout_metrics.csv")
    _write_csv_atomic(perm_df, out_dir / "permutation_tests.csv")
    _write_csv_atomic(delta_df, out_dir / "delta_vs_baseline.csv")
    _write_csv_atomic(delta_df, out_dir / "delta_vs_dummy.csv")
    _write_csv_atomic(bootstrap_df, out_dir / "feature_bootstrap_inference.csv")
    _write_csv_atomic(coef_df, out_dir / "coefficients.csv")
    _write_csv_atomic(importance_df, out_dir / "feature_importances.csv")
    _write_csv_atomic(predictions_df, out_dir / "predictions.csv")


def _coef_map(pipe: Pipeline) -> dict[str, float]:
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return {}
    feat_names = _feature_names(pipe)
    if feat_names is None:
        return {}
    coef = np.asarray(model.coef_, dtype=float).ravel()
    n = min(len(feat_names), len(coef))
    return {str(feat_names[i]): float(coef[i]) for i in range(n)}


def _stable_int(text: str) -> int:
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(text)))


def _block_permute_targets(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    groups = np.asarray(groups, dtype=str)
    y = np.asarray(y, dtype=float)
    unique_groups = pd.unique(groups)
    group_to_idx = {group: np.flatnonzero(groups == group) for group in unique_groups}
    strata: dict[int, list[str]] = {}
    for group, idx in group_to_idx.items():
        strata.setdefault(int(len(idx)), []).append(group)

    y_perm = np.empty_like(y)
    n_permutable_groups = 0
    for stratum_groups in strata.values():
        if len(stratum_groups) > 1:
            n_permutable_groups += len(stratum_groups)
        permuted_groups = rng.permutation(stratum_groups)
        for dest_group, src_group in zip(stratum_groups, permuted_groups):
            y_perm[group_to_idx[dest_group]] = y[group_to_idx[src_group]]
    return y_perm, int(len(unique_groups)), int(n_permutable_groups)


def _retraining_holdout_permutation_test(
    *,
    pipe_template: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    observed_rmse: float,
    n_permutations: int,
    seed: int,
    progress_path: Path | None = None,
    progress_prefix: str = "",
) -> dict[str, float | int | str]:
    if int(n_permutations) <= 0 or len(y_eval) < 2:
        return {
            "significance_metric": "rmse",
            "cv_score_rmse": np.nan,
            "permutation_pvalue": np.nan,
            "n_permutations": int(n_permutations),
            "perm_score_mean": np.nan,
            "perm_score_std": np.nan,
            "n_permutation_success": 0,
            "permutation_mode": "retraining_patient_block_train_labels_within_blocksize_strata_holdout",
        }

    rng = np.random.default_rng(int(seed))
    null_scores: list[float] = []
    progress_every = max(1, int(n_permutations) // 10)

    for perm_i in range(int(n_permutations)):
        y_perm, _, n_permutable_groups = _block_permute_targets(y_train, g_train, rng=rng)
        if n_permutable_groups <= 1:
            continue
        pipe = clone(pipe_template)
        try:
            pipe.fit(X_train, y_perm)
            pred = pipe.predict(X_eval)
        except Exception:
            continue
        null_scores.append(float(_rmse(y_eval, np.asarray(pred, dtype=float))))
        if progress_path is not None and (
            perm_i == 0 or (perm_i + 1) % progress_every == 0 or (perm_i + 1) == int(n_permutations)
        ):
            _progress(
                f"{progress_prefix} permutation_holdout {perm_i + 1}/{int(n_permutations)} success={len(null_scores)}",
                progress_path=progress_path,
            )

    if not null_scores:
        return {
            "significance_metric": "rmse",
            "cv_score_rmse": float(observed_rmse),
            "permutation_pvalue": np.nan,
            "n_permutations": int(n_permutations),
            "perm_score_mean": np.nan,
            "perm_score_std": np.nan,
            "n_permutation_success": 0,
            "permutation_mode": "retraining_patient_block_train_labels_within_blocksize_strata_holdout",
        }

    null_arr = np.asarray(null_scores, dtype=float)
    pvalue = float((1 + np.sum(null_arr <= float(observed_rmse))) / (1 + len(null_arr)))
    return {
        "significance_metric": "rmse",
        "cv_score_rmse": float(observed_rmse),
        "permutation_pvalue": pvalue,
        "n_permutations": int(n_permutations),
        "perm_score_mean": float(np.nanmean(null_arr)),
        "perm_score_std": float(np.nanstd(null_arr, ddof=0)),
        "n_permutation_success": int(len(null_arr)),
        "permutation_mode": "retraining_patient_block_train_labels_within_blocksize_strata_holdout",
    }


def _feature_stat_map(pipe: Pipeline) -> tuple[str | None, dict[str, float]]:
    coef_map = _coef_map(pipe)
    if coef_map:
        return "coefficient", coef_map
    imp_map = _importance_map(pipe)
    if imp_map:
        return "importance", imp_map
    return None, {}


def _should_bootstrap_model(model_name: str, bootstrap_model_scope: str) -> bool:
    scope = str(bootstrap_model_scope).strip().lower()
    if scope == "none":
        return False
    if scope == "linear_only":
        return str(model_name) in LINEAR_INTERPRETABLE_MODELS
    return True


def _bootstrap_feature_stability(
    *,
    target: str,
    setup: str,
    model_name: str,
    pipe_template: Pipeline,
    final_pipe: Pipeline,
    X_trainval: pd.DataFrame,
    y_trainval: np.ndarray,
    g_trainval: np.ndarray,
    n_bootstrap: int,
    bootstrap_topk: int,
    seed: int,
    progress_path: Path | None = None,
    progress_label: str | None = None,
) -> pd.DataFrame:
    stat_type, ref_map = _feature_stat_map(final_pipe)
    if not ref_map or stat_type is None:
        return pd.DataFrame()

    features = list(ref_map.keys())
    if int(bootstrap_topk) > 0 and len(features) > int(bootstrap_topk):
        features = sorted(features, key=lambda f: abs(ref_map.get(f, 0.0)), reverse=True)[: int(bootstrap_topk)]
    patient_to_idx: dict[str, list[int]] = {}
    for i, pid in enumerate(g_trainval):
        patient_to_idx.setdefault(str(pid), []).append(i)
    patients = np.array(list(patient_to_idx.keys()), dtype=object)
    if len(patients) == 0 or int(n_bootstrap) <= 0:
        return pd.DataFrame()

    rng = np.random.default_rng(int(seed))
    coef_store: dict[str, list[float]] = {f: [] for f in features}
    n_success = 0

    progress_every = max(1, int(n_bootstrap) // 10) if int(n_bootstrap) > 0 else 1

    for boot_i in range(int(n_bootstrap)):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        boot_idx = np.concatenate([np.asarray(patient_to_idx[str(pid)], dtype=int) for pid in sampled_patients])
        pipe = clone(pipe_template)
        try:
            pipe.fit(X_trainval.iloc[boot_idx], y_trainval[boot_idx])
        except Exception:
            continue
        boot_type, cmap = _feature_stat_map(pipe)
        if not cmap or boot_type != stat_type:
            continue
        n_success += 1
        for f in features:
            coef_store[f].append(float(cmap.get(f, 0.0)))
        if progress_path is not None and (
            boot_i == 0 or (boot_i + 1) % progress_every == 0 or (boot_i + 1) == int(n_bootstrap)
        ):
            label = progress_label or f"{target}/{model_name}"
            _progress(
                f"bootstrap {label} {boot_i + 1}/{int(n_bootstrap)} success={n_success}",
                progress_path=progress_path,
            )

    rows: list[dict] = []
    for f in features:
        vals = np.asarray(coef_store[f], dtype=float)
        if vals.size == 0:
            rows.append(
                {
                    "target": target,
                    "setup": setup,
                    "model": model_name,
                    "feature": f,
                    "feature_stat_type": stat_type,
                    "feature_value_ref": float(ref_map[f]),
                    "n_bootstrap_requested": int(n_bootstrap),
                    "n_bootstrap_success": int(n_success),
                    "feature_value_boot_mean": np.nan,
                    "feature_value_boot_std": np.nan,
                    "feature_value_boot_ci_lower": np.nan,
                    "feature_value_boot_ci_upper": np.nan,
                    "ci_excludes_zero": np.nan,
                    "sign_consistency": np.nan,
                    "nonzero_fraction": np.nan,
                }
            )
            continue

        ci_low = float(np.nanpercentile(vals, 2.5))
        ci_high = float(np.nanpercentile(vals, 97.5))
        rows.append(
            {
                "target": target,
                "setup": setup,
                "model": model_name,
                "feature": f,
                "feature_stat_type": stat_type,
                "feature_value_ref": float(ref_map[f]),
                "n_bootstrap_requested": int(n_bootstrap),
                "n_bootstrap_success": int(n_success),
                "feature_value_boot_mean": float(np.nanmean(vals)),
                "feature_value_boot_std": float(np.nanstd(vals, ddof=0)),
                "feature_value_boot_ci_lower": ci_low,
                "feature_value_boot_ci_upper": ci_high,
                "ci_excludes_zero": int((ci_low > 0.0) or (ci_high < 0.0)),
                "sign_consistency": float(max(np.mean(vals > 0.0), np.mean(vals < 0.0))),
                "nonzero_fraction": float(np.mean(vals != 0.0)),
            }
        )

    return pd.DataFrame(rows)


def _persistence_predict(X: pd.DataFrame, fallback_value: float) -> np.ndarray:
    if "hist__y_prev" in X.columns:
        prev = pd.to_numeric(X["hist__y_prev"], errors="coerce")
        if prev.notna().any():
            return prev.fillna(float(fallback_value)).to_numpy(dtype=float)
    return np.full(len(X), float(fallback_value), dtype=float)


def _split_train_holdout(
    *,
    df: pd.DataFrame,
    y_all: np.ndarray,
    g_all: np.ndarray,
    split_cfg: SplitConfig,
    holdout_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    def _require_2to5_site_columns() -> tuple[pd.Series, pd.Series]:
        if "cohort" not in df.columns or "site_current" not in df.columns:
            raise ValueError(
                "Directional 2to5 external splits require columns 'cohort' and 'site_current'."
            )
        cohort = df["cohort"].astype(str).str.strip()
        site = df["site_current"].astype(str).str.strip().str.lower()
        return cohort, site

    if split_cfg.split_mode == "grouped_holdout":
        if "eval_split" in df.columns:
            split_values = df["eval_split"].astype(str).str.strip().str.lower()
            train_mask = split_values.eq("trainval")
            hold_mask = split_values.eq("holdout")
            if train_mask.any() and hold_mask.any():
                train_idx = np.flatnonzero(train_mask.to_numpy())
                hold_idx = np.flatnonzero(hold_mask.to_numpy())
                return train_idx, hold_idx
        outer_cv = GroupShuffleSplit(n_splits=1, test_size=float(holdout_fraction), random_state=int(seed))
        return next(outer_cv.split(df, y_all, groups=g_all))

    if split_cfg.split_mode != "site_external":
        raise ValueError(f"Unknown split mode: {split_cfg.split_mode}")

    if split_cfg.external_flag_col:
        external_values = {str(v) for v in split_cfg.external_flag_values}
        if split_cfg.external_flag_col == "cohort_site_directional_2to5":
            direction = next(iter(external_values), "").strip().lower()
            cohort, site = _require_2to5_site_columns()
            is_2to5 = cohort.eq("CF_2to5")
            is_hg = site.isin({"heidelberg", "giessen"})
            is_hannover = site.eq("hannover")
            if direction == "hannover_to_hg":
                train_mask = is_2to5 & is_hannover
                hold_mask = is_2to5 & is_hg
            elif direction == "hg_to_hannover":
                train_mask = is_2to5 & is_hg
                hold_mask = is_2to5 & is_hannover
            else:
                raise ValueError(
                    "cohort_site_directional_2to5 requires external_flag_values in "
                    "{hannover_to_hg, hg_to_hannover}."
                )
            train_idx = np.flatnonzero(train_mask.to_numpy())
            hold_idx = np.flatnonzero(hold_mask.to_numpy())
            if len(train_idx) == 0 or len(hold_idx) == 0:
                raise ValueError("Directional 2to5 split produced an empty internal or external partition.")
            return train_idx, hold_idx
        elif split_cfg.external_flag_col == "site_directional_all":
            if "site_current" not in df.columns:
                raise ValueError("Directional site splits require column 'site_current'.")
            direction = next(iter(external_values), "").strip().lower()
            site = df["site_current"].astype(str).str.strip().str.lower()
            is_hg = site.isin({"heidelberg", "giessen"})
            is_hannover = site.eq("hannover")
            if direction == "hannover_to_hg":
                train_mask = is_hannover
                hold_mask = is_hg
            elif direction == "hg_to_hannover":
                train_mask = is_hg
                hold_mask = is_hannover
            else:
                raise ValueError(
                    "site_directional_all requires external_flag_values in "
                    "{hannover_to_hg, hg_to_hannover}."
                )
            train_idx = np.flatnonzero(train_mask.to_numpy())
            hold_idx = np.flatnonzero(hold_mask.to_numpy())
            if len(train_idx) == 0 or len(hold_idx) == 0:
                raise ValueError("Directional all-site split produced an empty internal or external partition.")
            return train_idx, hold_idx
        elif split_cfg.external_flag_col in df.columns:
            mask = df[split_cfg.external_flag_col].astype(str).isin(external_values)
        elif (
            split_cfg.external_flag_col == "site_eval_group"
            and {"cohort", "site_current"}.issubset(df.columns)
            and ("external_2to5_hg" in external_values or not external_values)
        ):
            cohort_mask = df["cohort"].astype(str).str.strip().eq("CF_2to5")
            site_mask = df["site_current"].astype(str).str.strip().str.lower().isin({"heidelberg", "giessen"})
            mask = cohort_mask & site_mask
        else:
            raise ValueError(f"Missing external flag column: {split_cfg.external_flag_col}")
    else:
        if not split_cfg.site_col:
            raise ValueError("site_external requires site_col or external_flag_col.")
        external_sites = {str(v).strip().lower() for v in split_cfg.external_sites}
        mask = df[split_cfg.site_col].astype(str).str.strip().str.lower().isin(external_sites)

    train_idx = np.flatnonzero(~mask.to_numpy())
    hold_idx = np.flatnonzero(mask.to_numpy())
    if len(train_idx) == 0 or len(hold_idx) == 0:
        raise ValueError("site_external split produced an empty internal or external partition.")
    return train_idx, hold_idx


def run_suite(
    *,
    data_dir: Path | None,
    train_path: Path | None,
    out_dir: Path,
    table_glob: str,
    exclude_x_cols: set[str],
    split_cfg: SplitConfig,
    splits: int,
    seed: int,
    holdout_size: float,
    n_permutations_val: int,
    n_permutations_final: int,
    n_bootstrap: int,
    bootstrap_topk: int,
    bootstrap_model_scope: str = "all",
    n_jobs: int,
    lasso_alpha: float,
    device: str,
    models_filter: set[str] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.log"
    progress_path.write_text("", encoding="utf-8")

    specs = model_specs(seed=int(seed), n_jobs=int(n_jobs), lasso_alpha=float(lasso_alpha), device=str(device))
    if models_filter:
        specs = [s for s in specs if s.name in models_filter]
    if not specs:
        raise ValueError("No models selected after filtering.")

    table_paths = resolve_tables(data_dir, train_path, table_glob)
    total_tables = len(table_paths)
    total_model_runs = total_tables * len(specs)
    model_run_idx = 0
    _progress(
        f"suite_start setup={split_cfg.setup_name} tables={total_tables} models={len(specs)} total_model_runs={total_model_runs} "
        f"split_mode={split_cfg.split_mode} permutations_val={int(n_permutations_val)} "
        f"permutations_final={int(n_permutations_final)} bootstrap={int(n_bootstrap)} "
        f"bootstrap_scope={bootstrap_model_scope}",
        progress_path=progress_path,
    )

    fold_rows: list[dict] = []
    gap_rows: list[dict] = []
    holdout_rows: list[dict] = []
    perm_rows: list[dict] = []
    coef_rows: list[dict] = []
    importance_rows: list[dict] = []
    bootstrap_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for table_idx, path in enumerate(table_paths, start=1):
        task = _task_name_from_path(path)
        raw_df = pd.read_parquet(path)
        y_mask = np.isfinite(pd.to_numeric(raw_df[Y_COL], errors="coerce"))
        df = raw_df.loc[y_mask].reset_index(drop=True).copy()
        exclude_cols = set(META_EXCLUDE_BASE).union(set(exclude_x_cols))
        X_all, y_all, g_all, c_all, s_all = _prepare_xy(df, exclude_cols=exclude_cols)
        if int(pd.Series(g_all).nunique()) < 2:
            raise ValueError(f"{path.name}: need at least 2 patients.")

        train_idx, hold_idx = _split_train_holdout(
            df=df,
            y_all=y_all,
            g_all=g_all,
            split_cfg=split_cfg,
            holdout_fraction=float(holdout_size),
            seed=int(seed),
        )

        X_trainval = X_all.iloc[train_idx].reset_index(drop=True)
        y_trainval = y_all[train_idx]
        g_trainval = g_all[train_idx]
        c_trainval = c_all.iloc[train_idx].reset_index(drop=True)
        s_trainval = s_all.iloc[train_idx].reset_index(drop=True) if s_all is not None else None
        meta_trainval = df.iloc[train_idx].reset_index(drop=True).copy()

        X_holdout = X_all.iloc[hold_idx].reset_index(drop=True)
        y_holdout = y_all[hold_idx]
        g_holdout = g_all[hold_idx]
        c_holdout = c_all.iloc[hold_idx].reset_index(drop=True)
        s_holdout = s_all.iloc[hold_idx].reset_index(drop=True) if s_all is not None else None
        meta_holdout = df.iloc[hold_idx].reset_index(drop=True).copy()

        train_feature_cols = [c for c in X_trainval.columns if not X_trainval[c].isna().all()]
        if not train_feature_cols:
            raise ValueError(f"{path.name}: no usable feature columns after dropping all-missing trainval columns.")
        X_trainval = X_trainval[train_feature_cols].copy()
        X_holdout = X_holdout.reindex(columns=train_feature_cols)

        overlap = set(g_trainval).intersection(set(g_holdout))
        if overlap:
            leak = sorted(list(overlap))[:10]
            raise RuntimeError(f"{path.name}: holdout patient leakage detected for patients {leak}")

        _progress(
            f"table_start [{table_idx}/{total_tables}] target={task} rows={len(df)} trainval_rows={len(train_idx)} holdout_rows={len(hold_idx)} "
            f"trainval_patients={int(pd.Series(g_trainval).nunique())} holdout_patients={int(pd.Series(g_holdout).nunique())}",
            progress_path=progress_path,
        )

        n_groups = int(pd.Series(g_trainval).nunique())
        n_splits = min(int(splits), n_groups)
        if n_splits < 2:
            raise ValueError(f"{path.name}: need at least 2 trainval patients, found {n_groups}.")
        cv = GroupKFold(n_splits=n_splits)

        for spec in specs:
            model_run_idx += 1
            _progress(
                f"model_start [{model_run_idx}/{total_model_runs}] target={task} model={spec.name}",
                progress_path=progress_path,
            )
            if spec.name == BASELINE_MODEL:
                train_mean = float(np.nanmean(y_trainval))
                for fold_id, (tr_idx, va_idx) in enumerate(cv.split(X_trainval, y_trainval, groups=g_trainval), start=1):
                    tr_pred = _persistence_predict(X_trainval.iloc[tr_idx], float(np.nanmean(y_trainval[tr_idx])))
                    va_pred = _persistence_predict(X_trainval.iloc[va_idx], float(np.nanmean(y_trainval[tr_idx])))

                    train_metric_rows = _metric_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="cv_train",
                        y_true=y_trainval[tr_idx],
                        y_pred=tr_pred,
                        group_series=g_trainval[tr_idx],
                        cohort_series=c_trainval.iloc[tr_idx],
                        secretome_available_series=s_trainval.iloc[tr_idx] if s_trainval is not None else None,
                        fold_id=fold_id,
                    )
                    val_metric_rows = _metric_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="cv_val",
                        y_true=y_trainval[va_idx],
                        y_pred=va_pred,
                        group_series=g_trainval[va_idx],
                        cohort_series=c_trainval.iloc[va_idx],
                        secretome_available_series=s_trainval.iloc[va_idx] if s_trainval is not None else None,
                        fold_id=fold_id,
                    )
                    fold_rows.extend(train_metric_rows)
                    fold_rows.extend(val_metric_rows)
                    prediction_rows.extend(
                        _prediction_rows(
                            target=task,
                            setup=split_cfg.setup_name,
                            model=spec.name,
                            split_name="cv_train",
                            fold_id=fold_id,
                            meta_df=meta_trainval.iloc[tr_idx].reset_index(drop=True),
                            y_true=y_trainval[tr_idx],
                            y_pred=tr_pred,
                            secretome_available_series=s_trainval.iloc[tr_idx] if s_trainval is not None else None,
                        )
                    )
                    prediction_rows.extend(
                        _prediction_rows(
                            target=task,
                            setup=split_cfg.setup_name,
                            model=spec.name,
                            split_name="cv_val",
                            fold_id=fold_id,
                            meta_df=meta_trainval.iloc[va_idx].reset_index(drop=True),
                            y_true=y_trainval[va_idx],
                            y_pred=va_pred,
                            secretome_available_series=s_trainval.iloc[va_idx] if s_trainval is not None else None,
                        )
                    )
                    gap_rows.extend(
                        _gap_rows(
                            target=task,
                            setup=split_cfg.setup_name,
                            model=spec.name,
                            fold_id=fold_id,
                            train_rows=train_metric_rows,
                            val_rows=val_metric_rows,
                        )
                    )

                if len(X_holdout) > 0:
                    hold_pred = _persistence_predict(X_holdout, train_mean)
                    prediction_rows.extend(
                        _prediction_rows(
                            target=task,
                            setup=split_cfg.setup_name,
                            model=spec.name,
                            split_name="holdout",
                            fold_id=None,
                            meta_df=meta_holdout,
                            y_true=y_holdout,
                            y_pred=hold_pred,
                            secretome_available_series=s_holdout,
                        )
                    )
                    holdout_rows.extend(
                        _metric_rows(
                            target=task,
                            setup=split_cfg.setup_name,
                            model=spec.name,
                            split_name="holdout",
                            y_true=y_holdout,
                            y_pred=hold_pred,
                            group_series=g_holdout,
                            cohort_series=c_holdout,
                            secretome_available_series=s_holdout,
                            fold_id=None,
                        )
                    )
                _progress(
                    f"model_done [{model_run_idx}/{total_model_runs}] target={task} model={spec.name} baseline=persistence",
                    progress_path=progress_path,
                )
                _materialize_suite_outputs(
                    out_dir=out_dir,
                    fold_rows=fold_rows,
                    gap_rows=gap_rows,
                    holdout_rows=holdout_rows,
                    perm_rows=perm_rows,
                    coef_rows=coef_rows,
                    importance_rows=importance_rows,
                    bootstrap_rows=bootstrap_rows,
                    prediction_rows=prediction_rows,
                )
                _progress(
                    f"checkpoint_written target={task} model={spec.name}",
                    progress_path=progress_path,
                )
                continue

            pipe_template = build_pipeline(X_trainval, spec)

            for fold_id, (tr_idx, va_idx) in enumerate(cv.split(X_trainval, y_trainval, groups=g_trainval), start=1):
                train_groups = set(g_trainval[tr_idx])
                val_groups = set(g_trainval[va_idx])
                if train_groups.intersection(val_groups):
                    raise RuntimeError(f"{path.name}: patient leakage in fold {fold_id} for model {spec.name}")

                pipe = clone(pipe_template)
                pipe.fit(X_trainval.iloc[tr_idx], y_trainval[tr_idx])

                tr_pred = np.asarray(pipe.predict(X_trainval.iloc[tr_idx]), dtype=float)
                va_pred = np.asarray(pipe.predict(X_trainval.iloc[va_idx]), dtype=float)

                train_metric_rows = _metric_rows(
                    target=task,
                    setup=split_cfg.setup_name,
                    model=spec.name,
                    split_name="cv_train",
                    y_true=y_trainval[tr_idx],
                    y_pred=tr_pred,
                    group_series=g_trainval[tr_idx],
                    cohort_series=c_trainval.iloc[tr_idx],
                    secretome_available_series=s_trainval.iloc[tr_idx] if s_trainval is not None else None,
                    fold_id=fold_id,
                )
                val_metric_rows = _metric_rows(
                    target=task,
                    setup=split_cfg.setup_name,
                    model=spec.name,
                    split_name="cv_val",
                    y_true=y_trainval[va_idx],
                    y_pred=va_pred,
                    group_series=g_trainval[va_idx],
                    cohort_series=c_trainval.iloc[va_idx],
                    secretome_available_series=s_trainval.iloc[va_idx] if s_trainval is not None else None,
                    fold_id=fold_id,
                )
                fold_rows.extend(train_metric_rows)
                fold_rows.extend(val_metric_rows)
                prediction_rows.extend(
                    _prediction_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="cv_train",
                        fold_id=fold_id,
                        meta_df=meta_trainval.iloc[tr_idx].reset_index(drop=True),
                        y_true=y_trainval[tr_idx],
                        y_pred=tr_pred,
                        secretome_available_series=s_trainval.iloc[tr_idx] if s_trainval is not None else None,
                    )
                )
                prediction_rows.extend(
                    _prediction_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="cv_val",
                        fold_id=fold_id,
                        meta_df=meta_trainval.iloc[va_idx].reset_index(drop=True),
                        y_true=y_trainval[va_idx],
                        y_pred=va_pred,
                        secretome_available_series=s_trainval.iloc[va_idx] if s_trainval is not None else None,
                    )
                )
                gap_rows.extend(
                    _gap_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        fold_id=fold_id,
                        train_rows=train_metric_rows,
                        val_rows=val_metric_rows,
                    )
                )

            final_pipe = clone(pipe_template)
            final_pipe.fit(X_trainval, y_trainval)

            if len(X_holdout) > 0:
                hold_pred = np.asarray(final_pipe.predict(X_holdout), dtype=float)
                prediction_rows.extend(
                    _prediction_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="holdout",
                        fold_id=None,
                        meta_df=meta_holdout,
                        y_true=y_holdout,
                        y_pred=hold_pred,
                        secretome_available_series=s_holdout,
                    )
                )
                holdout_rows.extend(
                    _metric_rows(
                        target=task,
                        setup=split_cfg.setup_name,
                        model=spec.name,
                        split_name="holdout",
                        y_true=y_holdout,
                        y_pred=hold_pred,
                        group_series=g_holdout,
                        cohort_series=c_holdout,
                        secretome_available_series=s_holdout,
                        fold_id=None,
                    )
                )

            coef_df = _extract_coefficients(final_pipe)
            if not coef_df.empty:
                coef_df["target"] = task
                coef_df["setup"] = split_cfg.setup_name
                coef_df["model"] = spec.name
                coef_rows.extend(coef_df.to_dict(orient="records"))

            imp_df = _extract_feature_importances(final_pipe)
            if not imp_df.empty:
                imp_df["target"] = task
                imp_df["setup"] = split_cfg.setup_name
                imp_df["model"] = spec.name
                importance_rows.extend(imp_df.to_dict(orient="records"))

            if int(n_bootstrap) > 0 and _should_bootstrap_model(spec.name, bootstrap_model_scope):
                seed_text = f"{task}|{split_cfg.setup_name}|{spec.name}"
                _progress(
                    f"bootstrap_start target={task} model={spec.name} n_bootstrap={int(n_bootstrap)}",
                    progress_path=progress_path,
                )
                boot_df = _bootstrap_feature_stability(
                    target=task,
                    setup=split_cfg.setup_name,
                    model_name=spec.name,
                    pipe_template=pipe_template,
                    final_pipe=final_pipe,
                    X_trainval=X_trainval,
                    y_trainval=y_trainval,
                    g_trainval=g_trainval,
                    n_bootstrap=int(n_bootstrap),
                    bootstrap_topk=int(bootstrap_topk),
                    seed=int(seed) + _stable_int(seed_text),
                    progress_path=progress_path,
                    progress_label=f"{task}/{spec.name}",
                )
                if not boot_df.empty:
                    bootstrap_rows.extend(boot_df.to_dict(orient="records"))
                    n_boot_success = int(pd.to_numeric(boot_df["n_bootstrap_success"], errors="coerce").dropna().max()) if "n_bootstrap_success" in boot_df.columns else 0
                else:
                    n_boot_success = 0
                _progress(
                    f"bootstrap_done target={task} model={spec.name} success={n_boot_success}/{int(n_bootstrap)}",
                    progress_path=progress_path,
                )
            elif int(n_bootstrap) > 0:
                _progress(
                    f"bootstrap_skip target={task} model={spec.name} reason=bootstrap_model_scope_{bootstrap_model_scope}",
                    progress_path=progress_path,
                )

            if spec.name not in {BASELINE_MODEL, "dummy_mean"} and int(n_permutations_val) > 0:
                _progress(
                    f"permutation_start split=cv_val target={task} model={spec.name} n_permutations={int(n_permutations_val)}",
                    progress_path=progress_path,
                )
                score, perm_scores, pvalue = permutation_test_score(
                    estimator=clone(pipe_template),
                    X=X_trainval,
                    y=y_trainval,
                    groups=g_trainval,
                    cv=cv,
                    scoring="neg_root_mean_squared_error",
                    n_permutations=int(n_permutations_val),
                    n_jobs=1,
                    random_state=int(seed),
                )
                perm_rows.append(
                    {
                        "target": task,
                        "setup": split_cfg.setup_name,
                        "model": spec.name,
                        "split": "cv_val",
                        "significance_metric": "rmse",
                        "cv_score_rmse": float(-score),
                        "permutation_pvalue": float(pvalue),
                        "n_permutations": int(n_permutations_val),
                        "perm_score_mean": float(np.mean(-perm_scores)),
                        "perm_score_std": float(np.std(-perm_scores, ddof=0)),
                        "n_permutation_success": int(len(perm_scores)),
                        "permutation_mode": "retraining_cv_pipeline",
                    }
                )
                _progress(
                    f"permutation_done split=cv_val target={task} model={spec.name} pvalue={float(pvalue):.6g} cv_rmse={float(-score):.6g}",
                    progress_path=progress_path,
                )

            if spec.name not in {BASELINE_MODEL, "dummy_mean"} and int(n_permutations_final) > 0 and len(X_holdout) > 1:
                _progress(
                    f"permutation_start split=holdout target={task} model={spec.name} n_permutations={int(n_permutations_final)}",
                    progress_path=progress_path,
                )
                hold_perm = _retraining_holdout_permutation_test(
                    pipe_template=pipe_template,
                    X_train=X_trainval,
                    y_train=y_trainval,
                    g_train=g_trainval,
                    X_eval=X_holdout,
                    y_eval=y_holdout,
                    observed_rmse=float(metrics_dict(y_holdout, hold_pred)["rmse"]) if len(X_holdout) > 0 else np.nan,
                    n_permutations=int(n_permutations_final),
                    seed=int(seed) + _stable_int(f"{task}|{spec.name}|holdout"),
                    progress_path=progress_path,
                    progress_prefix=f"target={task} model={spec.name}",
                )
                perm_rows.append(
                    {
                        "target": task,
                        "setup": split_cfg.setup_name,
                        "model": spec.name,
                        "split": "holdout",
                        **hold_perm,
                    }
                )
                _progress(
                    f"permutation_done split=holdout target={task} model={spec.name} "
                    f"pvalue={hold_perm.get('permutation_pvalue', np.nan)} holdout_rmse={hold_perm.get('cv_score_rmse', np.nan)}",
                    progress_path=progress_path,
                )

            _progress(
                f"model_done [{model_run_idx}/{total_model_runs}] target={task} model={spec.name}",
                progress_path=progress_path,
            )
            _materialize_suite_outputs(
                out_dir=out_dir,
                fold_rows=fold_rows,
                gap_rows=gap_rows,
                holdout_rows=holdout_rows,
                perm_rows=perm_rows,
                coef_rows=coef_rows,
                importance_rows=importance_rows,
                bootstrap_rows=bootstrap_rows,
                prediction_rows=prediction_rows,
            )
            _progress(
                f"checkpoint_written target={task} model={spec.name}",
                progress_path=progress_path,
            )

        _progress(
            f"table_done [{table_idx}/{total_tables}] target={task}",
            progress_path=progress_path,
        )

    _materialize_suite_outputs(
        out_dir=out_dir,
        fold_rows=fold_rows,
        gap_rows=gap_rows,
        holdout_rows=holdout_rows,
        perm_rows=perm_rows,
        coef_rows=coef_rows,
        importance_rows=importance_rows,
        bootstrap_rows=bootstrap_rows,
        prediction_rows=prediction_rows,
    )

    _progress(f"suite_done setup={split_cfg.setup_name}", progress_path=progress_path)

    print(f"Done!! wrote {out_dir / 'cv_fold_metrics.csv'}")
    print(f"Done!! wrote {out_dir / 'cv_summary.csv'}")
    print(f"Done!! wrote {out_dir / 'cv_overfit_gaps.csv'}")
    print(f"Done!! wrote {out_dir / 'cv_overfit_summary.csv'}")
    print(f"Done!! wrote {out_dir / 'holdout_metrics.csv'}")
    print(f"Done!! wrote {out_dir / 'permutation_tests.csv'}")
    print(f"Done!! wrote {out_dir / 'delta_vs_baseline.csv'}")
    print(f"Done!! wrote {out_dir / 'delta_vs_dummy.csv'}")
    print(f"Done!! wrote {out_dir / 'feature_bootstrap_inference.csv'}")
    print(f"Done!! wrote {out_dir / 'coefficients.csv'}")
    print(f"Done!! wrote {out_dir / 'feature_importances.csv'}")
    print(f"Done!! wrote {out_dir / 'predictions.csv'}")
