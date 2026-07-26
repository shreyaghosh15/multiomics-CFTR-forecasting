"""
Train simple linear models on timebased-linear tables with group-aware CV and permutation testing.

Outputs (under results/Setup-C-time/linear-stats by default):
- cv_fold_metrics.csv
- cv_summary.csv
- cv_overfit_gaps.csv
- cv_overfit_summary.csv
- holdout_metrics.csv
- permutation_tests.csv
- delta_vs_dummy.csv
- feature_bootstrap_inference.csv
- coefficients.csv

Notes:
- Uses patient-level GroupKFold on trainval rows.
- Evaluates on locked patient-level holdout rows.
- Reports row-weighted and patient-weighted metrics.
- covariate-mode=both runs cohort-only main analysis plus cohort+sample_type sensitivity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSION = str(Path("Setup-C-time") / "timebased-linear")
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "Setup-C-time" / "linear-stats"

ID_COL = "Pseudonym"
ROW_ID_COL = "row_id"
Y_COL = "y"
COHORT_COL = "cohort"
SAMPLE_TYPE_COL = "sample_type_mode"
SPLIT_COL = "eval_split"

ALL_SCOPE = "__all__"
ROW_WEIGHTED = "row_weighted"
PATIENT_WEIGHTED = "patient_weighted"
METRIC_NAMES = ["r2", "mae", "rmse", "nrmse", "pearson_r", "spearman_r"]

# Always drop IDs and future-only fields from predictors.
META_EXCLUDE_BASE = {
    ROW_ID_COL,
    ID_COL,
    Y_COL,
    "eval_split",
    "prev_sample_id",
    "next_sample_id",
    "prev_visit",
    "next_visit",
    "next_days_relative_to_eti",
    "delta_days",
    "prev_days_relative_to_eti",
    "baseline_sample_id",
    "baseline_days_relative_to_eti",
    "n_obs_patient",
    "prev_obs_index",
}
UNADJUSTED_EXTRA_EXCLUDE = {COHORT_COL, SAMPLE_TYPE_COL}
COHORT_ONLY_EXTRA_EXCLUDE = {SAMPLE_TYPE_COL}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: Callable[[], object]
    scale_numeric: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train timebased linear models with group-aware CV and permutation testing.")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="Processed data version if --data-dir is omitted.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing train_time__*.parquet tables.")
    parser.add_argument("--train-path", type=Path, default=None, help="Optional single train_time__*.parquet file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument(
        "--split-mode",
        choices=[
            "grouped_holdout",
            "cohort_external_2to5",
            "site_external_hannover_to_hg",
            "site_external_hg_to_hannover",
            "site_external",
            "site_external_others_to_gh",
            "site_external_gh_to_others",
        ],
        default="grouped_holdout",
    )
    parser.add_argument("--external-sites", nargs="*", default=["Giessen", "Heidelberg"])
    parser.add_argument("--n-permutations", type=int, default=None)
    parser.add_argument("--n-permutations-val", type=int, default=250)
    parser.add_argument("--n-permutations-final", type=int, default=500)
    parser.add_argument("--n-bootstrap", type=int, default=0, help="Patient-bootstrap iterations for feature-level coefficient inference.")
    parser.add_argument(
        "--bootstrap-topk",
        type=int,
        default=0,
        help="If >0, bootstrap only the top-k features by |coef_ref| per model/target/setup.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lasso-alpha", type=float, default=0.01, help="Lasso regularization strength.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of models: dummy_mean linear ridge bayesianridge lasso",
    )
    parser.add_argument(
        "--covariate-mode",
        choices=["cohort_only", "sensitivity_only", "both", "unadjusted"],
        default="both",
        help=(
            "cohort_only uses cohort covariate only; "
            "sensitivity_only uses cohort+sample_type (unknown kept as category); "
            "both runs both setups; "
            "unadjusted excludes cohort and sample_type."
        ),
    )
    return parser.parse_args()


def _processed_dir(version: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / version


def _onehot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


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
        # Patient-level R2 is unstable with very short trajectories.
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


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)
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
    return Pipeline(
        [
            ("preprocess", build_preprocessor(X, scale_numeric=spec.scale_numeric)),
            ("model", spec.builder()),
        ]
    )


def model_specs(lasso_alpha: float) -> list[ModelSpec]:
    return [
        ModelSpec("dummy_mean", lambda: DummyRegressor(strategy="mean"), scale_numeric=False),
        ModelSpec("linear", lambda: LinearRegression(), scale_numeric=True),
        ModelSpec("ridge", lambda: Ridge(alpha=1.0), scale_numeric=True),
        ModelSpec("bayesianridge", lambda: BayesianRidge(), scale_numeric=True),
        ModelSpec("lasso", lambda: Lasso(alpha=float(lasso_alpha), max_iter=50000), scale_numeric=True),
    ]


def _iter_task_files(args: argparse.Namespace) -> list[Path]:
    if args.train_path is not None:
        return [args.train_path]
    data_dir = args.data_dir or _processed_dir(args.version)
    files = sorted(Path(data_dir).glob("train_time__*.parquet"))
    if not files:
        raise FileNotFoundError(f"No train_time__*.parquet files found in {data_dir}")
    return files


def _task_name_from_path(path: Path) -> str:
    parts = path.stem.split("__")
    if len(parts) >= 2 and parts[0] == "train_time":
        return parts[1]
    return path.stem


def _setup_specs(covariate_mode: str) -> list[tuple[str, set[str]]]:
    if covariate_mode == "cohort_only":
        return [("cohort_only", set(COHORT_ONLY_EXTRA_EXCLUDE))]
    if covariate_mode == "sensitivity_only":
        return [("cohort_plus_sample_type", set())]
    if covariate_mode == "unadjusted":
        return [("unadjusted", set(UNADJUSTED_EXTRA_EXCLUDE))]
    return [
        ("cohort_only", set(COHORT_ONLY_EXTRA_EXCLUDE)),
        ("cohort_plus_sample_type", set()),
    ]


def _prepare_xy(df: pd.DataFrame, exclude_cols: set[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series, pd.DataFrame]:
    if Y_COL not in df.columns:
        raise ValueError(f"Training table missing '{Y_COL}' column.")
    if ID_COL not in df.columns:
        raise ValueError(f"Training table missing '{ID_COL}' column.")
    if COHORT_COL not in df.columns:
        raise ValueError(f"Training table missing '{COHORT_COL}' column.")

    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].copy()
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y)
    df_valid = df.loc[valid].reset_index(drop=True)
    X = X.loc[valid].reset_index(drop=True)
    y = y[valid]
    groups = df_valid[ID_COL].astype(str).to_numpy()
    cohorts = df_valid[COHORT_COL].astype(str).reset_index(drop=True)
    return X, y, groups, cohorts, df_valid


def _resolve_site_series(df: pd.DataFrame) -> pd.Series:
    for col in ("site_current", "site", "Site"):
        if col in df.columns:
            return df[col].astype(str).str.strip().str.lower()
    raise ValueError(
        "Requested site-external split but no site column found. "
        "Expected one of: site_current, site, Site."
    )


def _outer_split_indices(
    *,
    df: pd.DataFrame,
    y_all: np.ndarray,
    g_all: np.ndarray,
    split_mode: str,
    holdout_fraction: float,
    seed: int,
    external_sites: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, str]:
    mode = str(split_mode)
    if mode == "site_external":
        mode = "site_external_others_to_gh"

    if mode == "grouped_holdout":
        if SPLIT_COL in df.columns:
            split_values = df[SPLIT_COL].astype(str).str.strip().str.lower()
            train_mask = split_values.eq("trainval")
            hold_mask = split_values.eq("holdout")
            if train_mask.any() and hold_mask.any():
                train_idx = np.flatnonzero(train_mask.to_numpy())
                hold_idx = np.flatnonzero(hold_mask.to_numpy())
                return train_idx, hold_idx, "holdout"
        outer_cv = GroupShuffleSplit(n_splits=1, test_size=float(holdout_fraction), random_state=int(seed))
        train_idx, hold_idx = next(outer_cv.split(df, y_all, groups=g_all))
        return train_idx, hold_idx, "holdout"

    if mode == "cohort_external_2to5":
        cohort_values = df[COHORT_COL].astype(str).str.strip()
        hold_mask = cohort_values.eq("CF_2to5")
        train_mask = ~hold_mask
        train_idx = np.flatnonzero(train_mask.to_numpy())
        hold_idx = np.flatnonzero(hold_mask.to_numpy())
        if len(train_idx) == 0 or len(hold_idx) == 0:
            raise ValueError("cohort_external_2to5 produced an empty internal or external partition.")
        return train_idx, hold_idx, "external_2to5"

    site_values = _resolve_site_series(df)
    external_site_set = {str(s).strip().lower() for s in external_sites}
    is_external = site_values.isin(external_site_set)
    is_hg = site_values.isin({"heidelberg", "giessen"})
    is_hannover = site_values.eq("hannover")

    if mode == "site_external_hannover_to_hg":
        train_mask = is_hannover
        hold_mask = is_hg
        split_name = "external_hg"
    elif mode == "site_external_hg_to_hannover":
        train_mask = is_hg
        hold_mask = is_hannover
        split_name = "external_hannover"
    elif mode == "site_external_others_to_gh":
        train_mask = ~is_external
        hold_mask = is_external
        split_name = "external_gh"
    elif mode == "site_external_gh_to_others":
        train_mask = is_external
        hold_mask = ~is_external
        split_name = "external_others"
    else:
        raise ValueError(f"Unknown split mode: {mode}")

    train_idx = np.flatnonzero(train_mask.to_numpy())
    hold_idx = np.flatnonzero(hold_mask.to_numpy())
    if len(train_idx) == 0 or len(hold_idx) == 0:
        raise ValueError(f"{mode} produced an empty trainval or holdout partition.")
    return train_idx, hold_idx, split_name


def _extract_coefficients(pipe: Pipeline) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    prep = pipe.named_steps["preprocess"]
    try:
        feat_names = prep.get_feature_names_out()
    except Exception:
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
    fold_id: int | None = None,
) -> list[dict]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    groups = np.asarray(group_series, dtype=str) if group_series is not None else None
    cohorts = np.asarray(cohort_series, dtype=str) if cohort_series is not None else None

    def _scope_rows(scope_name: str, mask: np.ndarray) -> list[dict]:
        rows: list[dict] = []
        ys = y_true_arr[mask]
        ps = y_pred_arr[mask]
        gs = groups[mask] if groups is not None else None
        n_patients = int(pd.Series(gs).nunique()) if gs is not None else np.nan

        row = {
            "target": target,
            "setup": setup,
            "model": model,
            "split": split_name,
            "fold": fold_id,
            "cohort_scope": scope_name,
            "weighting": ROW_WEIGHTED,
            "n_rows": int(mask.sum()),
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
                "weighting": PATIENT_WEIGHTED,
                "n_rows": int(mask.sum()),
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


def _gap_rows(
    *,
    target: str,
    setup: str,
    model: str,
    fold_id: int,
    train_rows: list[dict],
    val_rows: list[dict],
) -> list[dict]:
    train_map = {(r["cohort_scope"], r["weighting"]): r for r in train_rows}
    val_map = {(r["cohort_scope"], r["weighting"]): r for r in val_rows}
    keys = sorted(set(train_map.keys()).intersection(set(val_map.keys())))
    out: list[dict] = []
    for cohort_scope, weighting in keys:
        tr = train_map[(cohort_scope, weighting)]
        va = val_map[(cohort_scope, weighting)]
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


def _delta_vs_dummy(table: pd.DataFrame, source: str) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    needed = {"target", "setup", "model", "cohort_scope", "weighting", "r2", "rmse", "nrmse", "mae"}
    if not needed.issubset(set(table.columns)):
        return pd.DataFrame()
    base = table[table["model"] == "dummy_mean"][
        ["target", "setup", "cohort_scope", "weighting", "r2", "rmse", "nrmse", "mae"]
    ].rename(columns={"r2": "dummy_r2", "rmse": "dummy_rmse", "nrmse": "dummy_nrmse", "mae": "dummy_mae"})
    merged = table.merge(base, on=["target", "setup", "cohort_scope", "weighting"], how="left")
    merged["delta_r2_vs_dummy"] = merged["r2"] - merged["dummy_r2"]
    merged["delta_rmse_vs_dummy"] = merged["dummy_rmse"] - merged["rmse"]
    merged["delta_nrmse_vs_dummy"] = merged["dummy_nrmse"] - merged["nrmse"]
    merged["delta_mae_vs_dummy"] = merged["dummy_mae"] - merged["mae"]
    merged["source"] = source
    return merged


def _coef_map(pipe: Pipeline) -> dict[str, float]:
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return {}
    prep = pipe.named_steps["preprocess"]
    try:
        feat_names = prep.get_feature_names_out()
    except Exception:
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
    for _ in range(int(n_permutations)):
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


def _bootstrap_feature_inference(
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
) -> pd.DataFrame:
    ref_map = _coef_map(final_pipe)
    if not ref_map:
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

    for _ in range(int(n_bootstrap)):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        boot_idx = np.concatenate([np.asarray(patient_to_idx[str(pid)], dtype=int) for pid in sampled_patients])
        pipe = clone(pipe_template)
        try:
            pipe.fit(X_trainval.iloc[boot_idx], y_trainval[boot_idx])
        except Exception:
            continue
        cmap = _coef_map(pipe)
        if not cmap:
            continue
        n_success += 1
        for f in features:
            coef_store[f].append(float(cmap.get(f, 0.0)))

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
                    "coef_ref": float(ref_map[f]),
                    "n_bootstrap_requested": int(n_bootstrap),
                    "n_bootstrap_success": int(n_success),
                    "coef_boot_mean": np.nan,
                    "coef_boot_std": np.nan,
                    "coef_boot_ci_lower": np.nan,
                    "coef_boot_ci_upper": np.nan,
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
                "coef_ref": float(ref_map[f]),
                "n_bootstrap_requested": int(n_bootstrap),
                "n_bootstrap_success": int(n_success),
                "coef_boot_mean": float(np.nanmean(vals)),
                "coef_boot_std": float(np.nanstd(vals, ddof=0)),
                "coef_boot_ci_lower": ci_low,
                "coef_boot_ci_upper": ci_high,
                "ci_excludes_zero": int((ci_low > 0.0) or (ci_high < 0.0)),
                "sign_consistency": float(max(np.mean(vals > 0.0), np.mean(vals < 0.0))),
                "nonzero_fraction": float(np.mean(vals != 0.0)),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.n_permutations is not None:
        n_permutations_val = int(args.n_permutations)
        n_permutations_final = int(args.n_permutations)
    else:
        n_permutations_val = int(args.n_permutations_val)
        n_permutations_final = int(args.n_permutations_final)

    if float(args.lasso_alpha) <= 0:
        raise ValueError("--lasso-alpha must be > 0.")
    if not (0.0 < float(args.holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")
    specs = model_specs(lasso_alpha=float(args.lasso_alpha))
    if args.models:
        wanted = set(args.models)
        specs = [s for s in specs if s.name in wanted]
        if not specs:
            raise ValueError("No requested models matched available specs.")

    fold_rows: list[dict] = []
    gap_rows: list[dict] = []
    holdout_rows: list[dict] = []
    perm_rows: list[dict] = []
    coef_rows: list[dict] = []
    bootstrap_rows: list[dict] = []

    for train_path in _iter_task_files(args):
        task = _task_name_from_path(train_path)
        raw_df = pd.read_parquet(train_path)

        for setup_name, setup_extra_exclude in _setup_specs(args.covariate_mode):
            exclude_cols = set(META_EXCLUDE_BASE).union(setup_extra_exclude)
            df = raw_df.copy()
            X_all, y_all, g_all, c_all, df_valid = _prepare_xy(df, exclude_cols=exclude_cols)
            n_groups_total = int(pd.Series(g_all).nunique())
            if n_groups_total < 2:
                raise ValueError(f"{train_path.name}: need at least 2 patients, found {n_groups_total}.")

            train_idx, hold_idx, final_split_name = _outer_split_indices(
                df=df_valid,
                y_all=y_all,
                g_all=g_all,
                split_mode=str(args.split_mode),
                holdout_fraction=float(args.holdout_fraction),
                seed=int(args.seed),
                external_sites=tuple(str(s) for s in args.external_sites),
            )

            X_trainval = X_all.iloc[train_idx].reset_index(drop=True)
            y_trainval = y_all[train_idx]
            g_trainval = g_all[train_idx]
            c_trainval = c_all.iloc[train_idx].reset_index(drop=True)

            X_holdout = X_all.iloc[hold_idx].reset_index(drop=True)
            y_holdout = y_all[hold_idx]
            g_holdout = g_all[hold_idx]
            c_holdout = c_all.iloc[hold_idx].reset_index(drop=True)

            train_feature_cols = [c for c in X_trainval.columns if not X_trainval[c].isna().all()]
            if not train_feature_cols:
                raise ValueError(f"{train_path.name}: no usable feature columns after dropping all-missing trainval columns.")
            X_trainval = X_trainval[train_feature_cols].copy()
            X_holdout = X_holdout.reindex(columns=train_feature_cols)
            n_groups = int(pd.Series(g_trainval).nunique())
            n_splits = min(int(args.splits), n_groups)
            if n_splits < 2:
                raise ValueError(f"{train_path.name}: need at least 2 trainval patients, found {n_groups}.")
            cv = GroupKFold(n_splits=n_splits)
            overlap = set(g_trainval).intersection(set(g_holdout))
            if overlap:
                leak = sorted(list(overlap))[:10]
                raise RuntimeError(f"{train_path.name}: holdout patient leakage detected for patients {leak}")

            for spec in specs:
                pipe_template = build_pipeline(X_trainval, spec)

                for fold_id, (tr_idx, va_idx) in enumerate(cv.split(X_trainval, y_trainval, groups=g_trainval), start=1):
                    train_groups = set(g_trainval[tr_idx])
                    val_groups = set(g_trainval[va_idx])
                    if train_groups.intersection(val_groups):
                        raise RuntimeError(f"{train_path.name}: patient leakage in fold {fold_id} for model {spec.name}")

                    pipe = clone(pipe_template)
                    pipe.fit(X_trainval.iloc[tr_idx], y_trainval[tr_idx])

                    tr_pred = np.asarray(pipe.predict(X_trainval.iloc[tr_idx]), dtype=float)
                    va_pred = np.asarray(pipe.predict(X_trainval.iloc[va_idx]), dtype=float)

                    train_metric_rows = _metric_rows(
                        target=task,
                        setup=setup_name,
                        model=spec.name,
                        split_name="cv_train",
                        y_true=y_trainval[tr_idx],
                        y_pred=tr_pred,
                        group_series=g_trainval[tr_idx],
                        cohort_series=c_trainval.iloc[tr_idx],
                        fold_id=fold_id,
                    )
                    val_metric_rows = _metric_rows(
                        target=task,
                        setup=setup_name,
                        model=spec.name,
                        split_name="cv_val",
                        y_true=y_trainval[va_idx],
                        y_pred=va_pred,
                        group_series=g_trainval[va_idx],
                        cohort_series=c_trainval.iloc[va_idx],
                        fold_id=fold_id,
                    )
                    fold_rows.extend(train_metric_rows)
                    fold_rows.extend(val_metric_rows)
                    gap_rows.extend(
                        _gap_rows(
                            target=task,
                            setup=setup_name,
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
                    holdout_rows.extend(
                        _metric_rows(
                            target=task,
                            setup=setup_name,
                            model=spec.name,
                            split_name=final_split_name,
                            y_true=y_holdout,
                            y_pred=hold_pred,
                            group_series=g_holdout,
                            cohort_series=c_holdout,
                            fold_id=None,
                        )
                    )

                coef_df = _extract_coefficients(final_pipe)
                if not coef_df.empty:
                    coef_df["target"] = task
                    coef_df["setup"] = setup_name
                    coef_df["model"] = spec.name
                    coef_rows.extend(coef_df.to_dict(orient="records"))

                if spec.name != "dummy_mean" and int(args.n_bootstrap) > 0:
                    seed_text = f"{task}|{setup_name}|{spec.name}"
                    boot_df = _bootstrap_feature_inference(
                        target=task,
                        setup=setup_name,
                        model_name=spec.name,
                        pipe_template=pipe_template,
                        final_pipe=final_pipe,
                        X_trainval=X_trainval,
                        y_trainval=y_trainval,
                        g_trainval=g_trainval,
                        n_bootstrap=int(args.n_bootstrap),
                        bootstrap_topk=int(args.bootstrap_topk),
                        seed=int(args.seed) + _stable_int(seed_text),
                    )
                    if not boot_df.empty:
                        bootstrap_rows.extend(boot_df.to_dict(orient="records"))

                if spec.name != "dummy_mean" and int(n_permutations_val) > 0:
                    score, perm_scores, pvalue = permutation_test_score(
                        estimator=clone(pipe_template),
                        X=X_trainval,
                        y=y_trainval,
                        groups=g_trainval,
                        cv=cv,
                        scoring="neg_root_mean_squared_error",
                        n_permutations=int(n_permutations_val),
                        n_jobs=1,
                        random_state=int(args.seed),
                    )
                    perm_rows.append(
                        {
                            "target": task,
                            "setup": setup_name,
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

                if spec.name != "dummy_mean" and int(n_permutations_final) > 0 and len(X_holdout) > 1:
                    hold_perm = _retraining_holdout_permutation_test(
                        pipe_template=pipe_template,
                        X_train=X_trainval,
                        y_train=y_trainval,
                        g_train=g_trainval,
                        X_eval=X_holdout,
                        y_eval=y_holdout,
                        observed_rmse=float(_rmse(y_holdout, hold_pred)),
                        n_permutations=int(n_permutations_final),
                        seed=int(args.seed) + _stable_int(f"{task}|{setup_name}|{spec.name}|holdout"),
                    )
                    perm_rows.append(
                        {
                            "target": task,
                            "setup": setup_name,
                            "model": spec.name,
                            "split": final_split_name,
                            **hold_perm,
                        }
                    )

    fold_df = pd.DataFrame(fold_rows)
    gap_df = pd.DataFrame(gap_rows)
    holdout_df = pd.DataFrame(holdout_rows)
    perm_df = pd.DataFrame(perm_rows)
    coef_df = pd.DataFrame(coef_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)

    if not fold_df.empty:
        cv_summary = (
            fold_df.groupby(["target", "setup", "model", "split", "cohort_scope", "weighting"], as_index=False)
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
            gap_df.groupby(["target", "setup", "model", "cohort_scope", "weighting"], as_index=False)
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
        delta_parts.append(_delta_vs_dummy(cv_val, source="cv_val_mean"))
    if not holdout_df.empty:
        delta_parts.append(_delta_vs_dummy(holdout_df.copy(), source="holdout"))
    delta_df = pd.concat(delta_parts, ignore_index=True) if delta_parts else pd.DataFrame()

    if not perm_df.empty:
        perm_df["permutation_qvalue_bh_global"] = _bh_fdr(perm_df["permutation_pvalue"])
        perm_df["permutation_qvalue_bh_within_setup_model_split"] = perm_df.groupby(["setup", "model", "split"])[
            "permutation_pvalue"
        ].transform(_bh_fdr)
        perm_df["permutation_qvalue_bh_within_setup_model"] = perm_df["permutation_qvalue_bh_within_setup_model_split"]

        if not cv_summary.empty:
            cv_for_perm = cv_summary[
                (cv_summary["split"] == "cv_val")
                & (cv_summary["cohort_scope"] == ALL_SCOPE)
                & (cv_summary["weighting"] == ROW_WEIGHTED)
            ][["target", "setup", "model", "r2_mean", "rmse_mean", "nrmse_mean", "mae_mean"]]
            dummy_ref = cv_for_perm[cv_for_perm["model"] == "dummy_mean"][
                ["target", "setup", "r2_mean", "rmse_mean", "nrmse_mean", "mae_mean"]
            ].rename(
                columns={
                    "r2_mean": "dummy_r2_mean",
                    "rmse_mean": "dummy_rmse_mean",
                    "nrmse_mean": "dummy_nrmse_mean",
                    "mae_mean": "dummy_mae_mean",
                }
            )
            cv_perm_mask = perm_df["split"].astype(str).eq("cv_val")
            cv_merged = perm_df.loc[cv_perm_mask].merge(cv_for_perm, on=["target", "setup", "model"], how="left").merge(
                dummy_ref, on=["target", "setup"], how="left"
            )
            for col in [
                "r2_mean",
                "rmse_mean",
                "nrmse_mean",
                "mae_mean",
                "dummy_r2_mean",
                "dummy_rmse_mean",
                "dummy_nrmse_mean",
                "dummy_mae_mean",
            ]:
                perm_df.loc[cv_perm_mask, col] = cv_merged[col].to_numpy()
            perm_df.loc[cv_perm_mask, "delta_r2_vs_dummy_cv"] = cv_merged["r2_mean"] - cv_merged["dummy_r2_mean"]
            perm_df.loc[cv_perm_mask, "delta_rmse_vs_dummy_cv"] = cv_merged["dummy_rmse_mean"] - cv_merged["rmse_mean"]
            perm_df.loc[cv_perm_mask, "delta_nrmse_vs_dummy_cv"] = cv_merged["dummy_nrmse_mean"] - cv_merged["nrmse_mean"]
            perm_df.loc[cv_perm_mask, "delta_mae_vs_dummy_cv"] = cv_merged["dummy_mae_mean"] - cv_merged["mae_mean"]

    out_fold = args.out_dir / "cv_fold_metrics.csv"
    out_cv_summary = args.out_dir / "cv_summary.csv"
    out_gap = args.out_dir / "cv_overfit_gaps.csv"
    out_gap_summary = args.out_dir / "cv_overfit_summary.csv"
    out_holdout = args.out_dir / "holdout_metrics.csv"
    out_perm = args.out_dir / "permutation_tests.csv"
    out_delta = args.out_dir / "delta_vs_dummy.csv"
    out_bootstrap = args.out_dir / "feature_bootstrap_inference.csv"
    out_coef = args.out_dir / "coefficients.csv"

    fold_df.to_csv(out_fold, index=False)
    cv_summary.to_csv(out_cv_summary, index=False)
    gap_df.to_csv(out_gap, index=False)
    gap_summary.to_csv(out_gap_summary, index=False)
    holdout_df.to_csv(out_holdout, index=False)
    perm_df.to_csv(out_perm, index=False)
    delta_df.to_csv(out_delta, index=False)
    bootstrap_df.to_csv(out_bootstrap, index=False)
    coef_df.to_csv(out_coef, index=False)

    print(f"Done!! wrote {out_fold}")
    print(f"Done!! wrote {out_cv_summary}")
    print(f"Done!! wrote {out_gap}")
    print(f"Done!! wrote {out_gap_summary}")
    print(f"Done!! wrote {out_holdout}")
    print(f"Done!! wrote {out_perm}")
    print(f"Done!! wrote {out_delta}")
    print(f"Done!! wrote {out_bootstrap}")
    print(f"Done!! wrote {out_coef}")


if __name__ == "__main__":
    main()
