"""
Train time-based regression models (combined / combined_adjusted) with run-capsule logging.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ID_COL = "Pseudonym"
Y_COL = "y"
ROW_ID_COL = "row_id"
SPLIT_COL = "split_group"
INTERNAL_SPLIT_VALUE = "internal_12plus"
EXTERNAL_SPLIT_VALUE = "external_6to11"

DEFAULT_VERSION = "Setup-C-time"
DEFAULT_SPLITS = 5
DEFAULT_SEED = 42
DEFAULT_INTERNAL_TEST_SIZE = 0.20
DEFAULT_PERM_REPEATS = 5
DEFAULT_MIN_VAL_ROWS_PER_FOLD = 4

LOW_PATIENT_TARGET_MODEL_ALLOWLIST = {
    "ridge",
    "bayesianridge",
    "elasticnet",
    "huber",
    "spline_ridge",
    "rf",
    "extratrees",
    "tabpfn",
}

META_EXCLUDE_COLS = {
    ROW_ID_COL,
    ID_COL,
    "cohort",
    SPLIT_COL,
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
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: Callable[[int], object]
    needs_scaling: bool = False
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train time-based models with CV + internal test + external holdout.")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version (used if --data-dir omitted).")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--train-path", type=Path, default=None, help="Optional single train_time__*.parquet file.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--splits", type=int, default=DEFAULT_SPLITS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--internal-test-size", type=float, default=DEFAULT_INTERNAL_TEST_SIZE)
    parser.add_argument("--perm-repeats", type=int, default=DEFAULT_PERM_REPEATS)
    parser.add_argument("--min-val-rows-per-fold", type=int, default=DEFAULT_MIN_VAL_ROWS_PER_FOLD)
    parser.add_argument("--skip-permutation", action="store_true")
    parser.add_argument("--include-tabpfn", action="store_true", help="Opt-in TabPFN (off by default).")
    parser.add_argument("--include-deprioritized", action="store_true", help="Include Lasso/HGB/GBR comparators.")
    parser.add_argument("--disable-target-overrides", action="store_true", help="Disable auto fold/model restrictions for low-patient targets.")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names.")
    return parser.parse_args()


def parse_task_from_stem(stem: str) -> dict[str, str]:
    parts = stem.split("__")
    if len(parts) >= 3 and parts[0] == "train_time":
        return {"target": parts[1], "feature_set": parts[2], "task": f"{parts[1]}__{parts[2]}"}
    return {"target": "", "feature_set": "", "task": stem}


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    a = pd.Series(np.asarray(y_true, dtype=float)).rank(method="average").to_numpy(dtype=float)
    b = pd.Series(np.asarray(y_pred, dtype=float)).rank(method="average").to_numpy(dtype=float)
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "spearman_r": safe_spearman(y_true, y_pred),
        "pearson_r": safe_pearson(y_true, y_pred),
    }


def make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame, needs_scaling: bool) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_ohe())])
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))
    if not transformers:
        raise ValueError("No usable feature columns.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(X: pd.DataFrame, spec: ModelSpec, seed: int) -> Pipeline:
    if spec.name == "spline_ridge":
        numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        categorical_cols = [c for c in X.columns if c not in numeric_cols]
        time_cols = [c for c in ["hist__delta_days", "hist__prev_days_since_eti", "xprev__clin__clin__time__days_since_eti"] if c in numeric_cols]
        other_num_cols = [c for c in numeric_cols if c not in time_cols]
        transformers: list[tuple[str, object, list[str]]] = []
        if time_cols:
            time_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("time_spline", time_pipe, time_cols))
        if other_num_cols:
            num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
            transformers.append(("num", num_pipe, other_num_cols))
        if categorical_cols:
            cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_ohe())])
            transformers.append(("cat", cat_pipe, categorical_cols))
        if not transformers:
            raise ValueError("No usable features for spline_ridge.")
        prep = ColumnTransformer(transformers=transformers, remainder="drop")
        return Pipeline([("preprocess", prep), ("model", spec.builder(seed))])
    return Pipeline([("preprocess", build_preprocessor(X, spec.needs_scaling)), ("model", spec.builder(seed))])


def _build_tabpfn(seed: int) -> object:
    try:
        from tabpfn import TabPFNRegressor  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"TabPFN import failed: {e}") from e
    kwargs: dict[str, object] = {}
    try:
        params = inspect.signature(TabPFNRegressor).parameters
        if "random_state" in params:
            kwargs["random_state"] = seed
        elif "seed" in params:
            kwargs["seed"] = seed
        if "device" in params:
            kwargs["device"] = "cpu"
    except Exception:
        pass
    return TabPFNRegressor(**kwargs)


def make_models(seed: int, skip_tabpfn: bool, include_deprioritized: bool) -> tuple[list[ModelSpec], list[str]]:
    models: list[ModelSpec] = [
        ModelSpec("ridge", lambda s: Ridge(alpha=1.0), needs_scaling=True),
        ModelSpec(
            "bayesianridge",
            lambda s: BayesianRidge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, tol=1e-4),
            needs_scaling=True,
        ),
        ModelSpec("elasticnet", lambda s: ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=s), needs_scaling=True),
        ModelSpec("huber", lambda s: HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=500), needs_scaling=True),
        ModelSpec("spline_ridge", lambda s: Ridge(alpha=1.0), needs_scaling=False, notes="SplineTransformer(time; n_knots=5, degree=3)+Ridge(alpha=1.0)"),
        ModelSpec("svr_rbf", lambda s: SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1), needs_scaling=True, notes="Small-n nonlinear baseline"),
        ModelSpec(
            "rf",
            lambda s: RandomForestRegressor(
                n_estimators=400, max_depth=6, min_samples_leaf=3, max_features="sqrt", bootstrap=True, random_state=s, n_jobs=-1
            ),
        ),
        ModelSpec(
            "extratrees",
            lambda s: ExtraTreesRegressor(
                n_estimators=500, max_depth=6, min_samples_leaf=3, min_samples_split=8, max_features="sqrt", bootstrap=False, random_state=s, n_jobs=-1
            ),
        ),
        ModelSpec(
            "bagging",
            lambda s: BaggingRegressor(
                estimator=DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, min_samples_split=10, random_state=s),
                n_estimators=200,
                max_samples=0.8,
                bootstrap=True,
                random_state=s,
                n_jobs=-1,
            ),
        ),
    ]
    if include_deprioritized:
        models.extend(
            [
                ModelSpec("lasso", lambda s: Lasso(alpha=0.01, max_iter=10000), needs_scaling=True, notes="deprioritized"),
                ModelSpec("hgb", lambda s: HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=500, random_state=s), notes="deprioritized"),
                ModelSpec("gbr", lambda s: GradientBoostingRegressor(random_state=s), notes="deprioritized"),
            ]
        )
    skipped: list[str] = []
    if not skip_tabpfn:
        try:
            _ = _build_tabpfn(seed)
            models.append(ModelSpec("tabpfn", _build_tabpfn, notes="optional"))
        except Exception as e:  # pragma: no cover
            skipped.append(f"tabpfn: {e}")
    return models, skipped


def permutation_importance_all(
    pipe: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    feature_names: list[str],
    n_repeats: int,
    seed: int,
) -> list[dict]:
    if len(y_eval) < 2 or X_eval.empty:
        return []
    base_pred = np.asarray(pipe.predict(X_eval), dtype=float)
    base_rmse = rmse(y_eval, base_pred)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for feature in feature_names:
        deltas: list[float] = []
        for _ in range(int(n_repeats)):
            Xp = X_eval.copy()
            Xp[feature] = rng.permutation(Xp[feature].to_numpy())
            deltas.append(rmse(y_eval, np.asarray(pipe.predict(Xp), dtype=float)) - base_rmse)
        rows.append(
            {
                "feature": feature,
                "importance": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "n_repeats": int(n_repeats),
            }
        )
    return rows


def git_commit_hash(project_root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True)
        return out.stdout.strip()
    except Exception:
        return ""


def to_jsonable(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return str(value)


def write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


def infer_feature_columns(df: pd.DataFrame) -> list[str]:
    if Y_COL not in df.columns:
        raise ValueError(f"Missing target column '{Y_COL}'")
    cols = [c for c in df.columns if c not in META_EXCLUDE_COLS and c != Y_COL]
    if not cols:
        raise ValueError("No feature columns found.")
    return cols


def summarize_metrics(fold_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["r2", "mae", "rmse", "spearman_r", "pearson_r", "r2_dummy", "mae_dummy", "rmse_dummy"]
    rows: list[dict] = []
    for (model, split), g in fold_df.groupby(["model", "split"], dropna=False):
        row = {"model": model, "split": split, "n_rows": int(len(g))}
        for mc in metric_cols:
            s = pd.to_numeric(g.get(mc), errors="coerce")
            row[f"{mc}_mean"] = float(s.mean()) if s.notna().any() else np.nan
            row[f"{mc}_std"] = float(s.std(ddof=0)) if s.notna().any() else np.nan
            row[f"{mc}_median"] = float(s.median()) if s.notna().any() else np.nan
        nvals = pd.to_numeric(g["n"], errors="coerce")
        row["n_mean"] = float(nvals.mean()) if nvals.notna().any() else np.nan
        row["n_min"] = float(nvals.min()) if nvals.notna().any() else np.nan
        row["n_max"] = float(nvals.max()) if nvals.notna().any() else np.nan
        row["n_rows_mean"] = row["n_mean"]
        row["n_rows_min"] = row["n_min"]
        row["n_rows_max"] = row["n_max"]
        if "n_patients" in g.columns:
            pvals = pd.to_numeric(g["n_patients"], errors="coerce")
            row["n_patients_mean"] = float(pvals.mean()) if pvals.notna().any() else np.nan
            row["n_patients_min"] = float(pvals.min()) if pvals.notna().any() else np.nan
            row["n_patients_max"] = float(pvals.max()) if pvals.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "split"]).reset_index(drop=True)


def train_one_table(train_path: Path, args: argparse.Namespace) -> dict:
    df = pd.read_parquet(train_path)
    required = {ROW_ID_COL, ID_COL, SPLIT_COL, Y_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{train_path.name}: missing columns {sorted(missing)}")

    df = df.copy()
    df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce")
    df = df[df[Y_COL].notna()].copy()
    if df.empty:
        raise ValueError(f"{train_path.name}: no rows with non-null target")

    feature_cols = infer_feature_columns(df)
    X_all = df[feature_cols].copy()
    y_all = df[Y_COL].to_numpy(dtype=float)
    groups_all = df[ID_COL].astype(str).to_numpy()
    row_ids_all = df[ROW_ID_COL].astype(str).to_numpy()
    split_vals = df[SPLIT_COL].astype(str).to_numpy()

    internal_mask = split_vals == INTERNAL_SPLIT_VALUE
    external_mask = split_vals == EXTERNAL_SPLIT_VALUE
    if int(internal_mask.sum()) == 0:
        raise ValueError(f"{train_path.name}: no internal rows ({INTERNAL_SPLIT_VALUE})")

    X_internal = X_all.loc[internal_mask].reset_index(drop=True)
    y_internal = y_all[internal_mask]
    g_internal = groups_all[internal_mask]
    rid_internal = row_ids_all[internal_mask]

    X_external = X_all.loc[external_mask].reset_index(drop=True)
    y_external = y_all[external_mask]
    g_external = groups_all[external_mask]
    rid_external = row_ids_all[external_mask]

    n_internal_groups = int(pd.Series(g_internal).nunique())
    if n_internal_groups < 3:
        raise ValueError(f"{train_path.name}: need >=3 internal patients, found {n_internal_groups}")

    task_meta = parse_task_from_stem(train_path.stem)
    if args.disable_target_overrides:
        adequacy_label = "standard_no_overrides"
        requested_cv_splits = int(args.splits)
        auto_restrict_models = False
    elif n_internal_groups < 20:
        adequacy_label = "exploratory_low_internal_patients"
        requested_cv_splits = min(int(args.splits), 3)
        auto_restrict_models = True
    elif n_internal_groups <= 25:
        adequacy_label = "conservative_moderate_internal_patients"
        requested_cv_splits = min(int(args.splits), 3)
        auto_restrict_models = False
    else:
        adequacy_label = "standard"
        requested_cv_splits = int(args.splits)
        auto_restrict_models = False

    gss = GroupShuffleSplit(n_splits=1, test_size=float(args.internal_test_size), random_state=int(args.seed))
    trainval_idx, test_idx = next(gss.split(X_internal, y_internal, g_internal))

    X_trainval = X_internal.iloc[trainval_idx].reset_index(drop=True)
    y_trainval = y_internal[trainval_idx]
    g_trainval = g_internal[trainval_idx]
    rid_trainval = rid_internal[trainval_idx]

    X_test = X_internal.iloc[test_idx].reset_index(drop=True)
    y_test = y_internal[test_idx]
    g_test = g_internal[test_idx]
    rid_test = rid_internal[test_idx]

    n_trainval_groups = int(pd.Series(g_trainval).nunique())
    n_splits = min(int(requested_cv_splits), n_trainval_groups)
    if n_splits < 2:
        raise ValueError(f"{train_path.name}: internal trainval has <2 groups after holdout split")
    min_val_rows_per_fold_req = max(1, int(args.min_val_rows_per_fold))
    cv_splits_list: list[tuple[np.ndarray, np.ndarray]] | None = None
    min_val_rows_per_fold_obs = np.nan
    while n_splits >= 2:
        candidate_splits = list(GroupKFold(n_splits=n_splits).split(X_trainval, y_trainval, g_trainval))
        min_val_rows = min((len(va_idx) for _, va_idx in candidate_splits), default=0)
        if min_val_rows >= min_val_rows_per_fold_req or n_splits == 2:
            cv_splits_list = candidate_splits
            min_val_rows_per_fold_obs = int(min_val_rows)
            break
        n_splits -= 1
    if cv_splits_list is None:
        raise RuntimeError(f"{train_path.name}: unable to construct CV splits")

    models, skipped_models = make_models(int(args.seed), (not bool(args.include_tabpfn)), bool(args.include_deprioritized))
    if args.models:
        allow = {m.lower() for m in args.models}
        models = [m for m in models if m.name.lower() in allow]
    elif auto_restrict_models:
        models = [m for m in models if m.name in LOW_PATIENT_TARGET_MODEL_ALLOWLIST]
    if not models:
        raise ValueError("No models selected to run.")

    ts = datetime.now(timezone.utc)
    run_hash = hashlib.sha1(f"{train_path.resolve()}|{args.seed}|{ts.isoformat()}".encode("utf-8")).hexdigest()[:8]
    run_id = f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{run_hash}"
    run_dir = args.runs_dir / f"{train_path.stem}__{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    fold_rows: list[dict] = []
    pred_rows: list[dict] = []
    fi_rows: list[dict] = []
    compat_rows: list[dict] = []
    overlap_checks: list[bool] = []

    print(
        f"[info] {train_path.name}: selected_models={[m.name for m in models]} "
        f"adequacy={adequacy_label} internal_patients={n_internal_groups} cv_splits={n_splits} "
        f"min_val_rows={min_val_rows_per_fold_obs}"
    )
    for spec in models:
        print(f"[model] {train_path.name} :: {spec.name}")
        fold_id = 0
        for tr_idx, va_idx in cv_splits_list:
            fold_id += 1
            tr_groups = set(g_trainval[tr_idx])
            va_groups = set(g_trainval[va_idx])
            no_overlap = len(tr_groups.intersection(va_groups)) == 0
            overlap_checks.append(no_overlap)
            if not no_overlap:
                raise RuntimeError(f"{train_path.name}: group leakage in model={spec.name}, fold={fold_id}")

            X_tr = X_trainval.iloc[tr_idx].copy()
            X_va = X_trainval.iloc[va_idx].copy()
            y_tr = y_trainval[tr_idx]
            y_va = y_trainval[va_idx]

            pipe = build_pipeline(X_trainval, spec, int(args.seed))
            pipe.fit(X_tr, y_tr)

            pred_tr = np.asarray(pipe.predict(X_tr), dtype=float)
            pred_va = np.asarray(pipe.predict(X_va), dtype=float)
            dummy_tr = np.full_like(y_tr, np.nanmean(y_tr), dtype=float)
            dummy_va = np.full_like(y_va, np.nanmean(y_tr), dtype=float)

            m_tr = metrics_dict(y_tr, pred_tr)
            m_va = metrics_dict(y_va, pred_va)
            d_tr = metrics_dict(y_tr, dummy_tr)
            d_va = metrics_dict(y_va, dummy_va)

            for split_name, idxs, y_true, y_pred, mm, dd in [
                ("train", tr_idx, y_tr, pred_tr, m_tr, d_tr),
                ("val", va_idx, y_va, pred_va, m_va, d_va),
            ]:
                fold_rows.append(
                    {
                        "run_id": run_id,
                        "file": train_path.name,
                        "task": task_meta["task"],
                        "target_name": task_meta["target"],
                        "feature_set": task_meta["feature_set"],
                        "model": spec.name,
                        "fold": int(fold_id),
                        "split": split_name,
                        "n": int(len(y_true)),
                        "n_rows": int(len(y_true)),
                        "n_patients": int(pd.Series(g_trainval[idxs]).nunique()),
                        **mm,
                        "r2_dummy": dd["r2"],
                        "mae_dummy": dd["mae"],
                        "rmse_dummy": dd["rmse"],
                    }
                )
                rid_src = rid_trainval[idxs]
                pid_src = g_trainval[idxs]
                for rid, pid, yt, yp in zip(rid_src, pid_src, y_true, y_pred):
                    pred_rows.append(
                        {
                            "run_id": run_id,
                            "file": train_path.name,
                            "task": task_meta["task"],
                            "target_name": task_meta["target"],
                            "feature_set": task_meta["feature_set"],
                            "model": spec.name,
                            "fold": int(fold_id),
                            "split": split_name,
                            "sample_id": str(rid),
                            "row_id": str(rid),
                            "patient_id": str(pid),
                            "y_true": float(yt),
                            "y_pred": float(yp),
                        }
                    )

            compat_rows.append(
                {
                    "model": spec.name,
                    "fold": int(fold_id),
                    "split": "val",
                    "rmse": m_va["rmse"],
                    "mae": m_va["mae"],
                    "r2": m_va["r2"],
                    "rmse_dummy": d_va["rmse"],
                    "mae_dummy": d_va["mae"],
                    "r2_dummy": d_va["r2"],
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(va_idx)),
                    "n_rows_train": int(len(tr_idx)),
                    "n_rows_val": int(len(va_idx)),
                    "n_patients_train": int(pd.Series(g_trainval[tr_idx]).nunique()),
                    "n_patients_val": int(pd.Series(g_trainval[va_idx]).nunique()),
                    "train_rmse": m_tr["rmse"],
                    "train_mae": m_tr["mae"],
                    "train_r2": m_tr["r2"],
                    "gap_rmse": (m_va["rmse"] - m_tr["rmse"]),
                    "gap_mae": (m_va["mae"] - m_tr["mae"]),
                    "gap_r2": (m_va["r2"] - m_tr["r2"]) if pd.notna(m_va["r2"]) and pd.notna(m_tr["r2"]) else np.nan,
                    "gap_ratio_rmse": (m_va["rmse"] / m_tr["rmse"]) if pd.notna(m_tr["rmse"]) and m_tr["rmse"] > 0 else np.nan,
                }
            )

            if not args.skip_permutation:
                perm = permutation_importance_all(
                    pipe=pipe,
                    X_eval=X_va,
                    y_eval=y_va,
                    feature_names=feature_cols,
                    n_repeats=int(args.perm_repeats),
                    seed=int(args.seed) + fold_id,
                )
                for r in perm:
                    fi_rows.append(
                        {
                            "run_id": run_id,
                            "file": train_path.name,
                            "task": task_meta["task"],
                            "target_name": task_meta["target"],
                            "feature_set": task_meta["feature_set"],
                            "model": spec.name,
                            "fold": int(fold_id),
                            "split": "val",
                            "importance_type": "permutation_delta_rmse",
                            "feature": r["feature"],
                            "importance": r["importance"],
                            "importance_std": r["importance_std"],
                            "n_repeats": r["n_repeats"],
                        }
                    )

        pipe_final = build_pipeline(X_trainval, spec, int(args.seed))
        pipe_final.fit(X_trainval, y_trainval)
        final_sets = [("trainval_final", X_trainval, y_trainval, g_trainval, rid_trainval)]
        if len(X_test):
            final_sets.append(("test", X_test, y_test, g_test, rid_test))
        if len(X_external):
            final_sets.append(("external", X_external, y_external, g_external, rid_external))

        for split_name, X_sp, y_sp, g_sp, rid_sp in final_sets:
            pred_sp = np.asarray(pipe_final.predict(X_sp), dtype=float)
            dummy_sp = np.full_like(y_sp, np.nanmean(y_trainval), dtype=float)
            m_sp = metrics_dict(y_sp, pred_sp)
            d_sp = metrics_dict(y_sp, dummy_sp)
            fold_rows.append(
                {
                    "run_id": run_id,
                    "file": train_path.name,
                    "task": task_meta["task"],
                    "target_name": task_meta["target"],
                    "feature_set": task_meta["feature_set"],
                    "model": spec.name,
                    "fold": 0,
                    "split": split_name,
                    "n": int(len(y_sp)),
                    "n_rows": int(len(y_sp)),
                    "n_patients": int(pd.Series(g_sp).nunique()),
                    **m_sp,
                    "r2_dummy": d_sp["r2"],
                    "mae_dummy": d_sp["mae"],
                    "rmse_dummy": d_sp["rmse"],
                }
            )
            for rid, pid, yt, yp in zip(rid_sp, g_sp, y_sp, pred_sp):
                pred_rows.append(
                    {
                        "run_id": run_id,
                        "file": train_path.name,
                        "task": task_meta["task"],
                        "target_name": task_meta["target"],
                        "feature_set": task_meta["feature_set"],
                        "model": spec.name,
                        "fold": 0,
                        "split": split_name,
                        "sample_id": str(rid),
                        "row_id": str(rid),
                        "patient_id": str(pid),
                        "y_true": float(yt),
                        "y_pred": float(yp),
                    }
                )

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(pred_rows)
    fi_df = pd.DataFrame(fi_rows)
    compat_df = pd.DataFrame(compat_rows)
    summary_df = summarize_metrics(fold_df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    compat_metrics_path = args.out_dir / f"{train_path.stem}__metrics.csv"
    compat_fi_path = args.out_dir / f"{train_path.stem}__feature_importance.csv"
    compat_df.to_csv(compat_metrics_path, index=False)
    if not fi_df.empty:
        fi_agg = (
            fi_df[fi_df["importance_type"] == "permutation_delta_rmse"]
            .groupby(["model", "feature"], dropna=False)["importance"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"mean": "importance_mean", "std": "importance_std", "count": "n_rows"})
        )
    else:
        fi_agg = pd.DataFrame(columns=["model", "feature", "importance_mean", "importance_std", "n_rows"])
    fi_agg.to_csv(compat_fi_path, index=False)

    fold_path = run_dir / "metrics_folds.csv"
    summary_path = run_dir / "metrics_summary.csv"
    pred_path = run_dir / "predictions.csv"
    fi_path = run_dir / "feature_importance.csv"
    manifest_path = run_dir / "manifest.json"

    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    fi_df.to_csv(fi_path, index=False)

    manifest = {
        "run_id": run_id,
        "task": task_meta["task"],
        "target_name": task_meta["target"],
        "feature_set": task_meta["feature_set"],
        "train_file": str(train_path),
        "feature_columns": feature_cols,
        "feature_count_raw": int(len(feature_cols)),
        "split_strategy": {
            "internal_value": INTERNAL_SPLIT_VALUE,
            "external_value": EXTERNAL_SPLIT_VALUE,
            "internal_test_size": float(args.internal_test_size),
            "cv": "GroupKFold",
            "cv_splits": int(n_splits),
            "min_val_rows_per_fold_requested": int(min_val_rows_per_fold_req),
            "min_val_rows_per_fold_observed": int(min_val_rows_per_fold_obs) if pd.notna(min_val_rows_per_fold_obs) else None,
            "group_column": ID_COL,
        },
        "counts": {
            "rows_total_nonnull_y": int(len(df)),
            "internal_rows_total": int(internal_mask.sum()),
            "external_rows_total": int(external_mask.sum()),
            "internal_total_patients": int(pd.Series(g_internal).nunique()),
            "internal_trainval_rows": int(len(X_trainval)),
            "internal_test_rows": int(len(X_test)),
            "internal_trainval_patients": int(pd.Series(g_trainval).nunique()),
            "internal_test_patients": int(pd.Series(g_test).nunique()),
            "external_patients": int(pd.Series(g_external).nunique()) if len(g_external) else 0,
        },
        "target_data_adequacy": {
            "label": adequacy_label,
            "internal_unique_patients": int(n_internal_groups),
            "requested_cv_splits_after_override": int(requested_cv_splits),
            "effective_cv_splits": int(n_splits),
            "auto_model_restriction_applied": bool(auto_restrict_models and not args.models),
        },
        "models": [
            {
                "name": m.name,
                "needs_scaling": bool(m.needs_scaling),
                "notes": m.notes,
                "params": "TabPFNRegressor(defaults + seed/device if supported)"
                if m.name == "tabpfn"
                else str(m.builder(int(args.seed)).get_params()),
            }
            for m in models
        ],
        "skipped_models": skipped_models,
        "preprocessing": {
            "feature_exclusion_meta_cols": sorted(META_EXCLUDE_COLS),
            "target_column": Y_COL,
            "fit_inside_fold": True,
            "column_transformer": "numeric median impute (+scale for linear), categorical most_frequent + onehot",
        },
        "leakage_checks": {
            "group_overlap_cv_train_val": bool(all(overlap_checks)) if overlap_checks else True,
            "group_split_internal_test_disjoint": len(set(g_trainval).intersection(set(g_test))) == 0,
            "external_not_used_for_cv_or_selection": True,
        },
        "artifacts": {
            "metrics_folds": str(fold_path),
            "metrics_summary": str(summary_path),
            "predictions": str(pred_path),
            "feature_importance": str(fi_path),
            "compat_metrics": str(compat_metrics_path),
            "compat_feature_importance": str(compat_fi_path),
        },
        "args": vars(args),
        "env": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "git_commit": git_commit_hash(PROJECT_ROOT),
        },
    }
    write_manifest(manifest_path, manifest)

    print(
        f"[ok] {train_path.name}: models={len(models)} internal={int(internal_mask.sum())} "
        f"external={int(external_mask.sum())} adequacy={adequacy_label} cv_splits={n_splits} run_id={run_id}"
    )
    return {"train_file": train_path.name, "run_id": run_id, "n_models": len(models), "run_dir": str(run_dir)}


def main() -> None:
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = PROJECT_ROOT / "results" / args.version / "performance" / "timebased"
    if args.runs_dir is None:
        args.runs_dir = PROJECT_ROOT / "results" / args.version / "runs" / "timebased"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    if args.train_path is not None:
        files = [Path(args.train_path)]
    else:
        data_dir = args.data_dir or (PROJECT_ROOT / "data" / "processed" / args.version)
        files = sorted(Path(data_dir).glob("train_time__*.parquet"))
    if not files:
        raise FileNotFoundError("No train_time__*.parquet files found.")

    batch_rows = []
    for path in files:
        batch_rows.append(train_one_table(Path(path), args))

    if len(files) == 1:
        summary_path = args.out_dir / f"_batch_run_summary__{files[0].stem}.json"
    else:
        summary_path = args.out_dir / "_batch_run_summary.json"
    summary_path.write_text(json.dumps({"runs": batch_rows}, indent=2), encoding="utf-8")
    print(f"[done] processed {len(batch_rows)} files -> {summary_path}")


if __name__ == "__main__":
    main()
