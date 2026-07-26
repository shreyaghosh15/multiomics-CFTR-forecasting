"""
Train TabPFN regressors for Setup-D foundation-model transition tables.

This script supports two canonical Setup-D stages:
- D1: zero-shot / standard pretrained fit on our data
- D2: true regression fine-tuning, followed by evaluation-time refit

It:
- reads `train_tabpfn__*.parquet` tables
- downloads the requested TabPFN regressor checkpoint at runtime if needed
- saves the initial checkpoint, final foundation checkpoints, and fitted estimator
- saves fine-tuned transformer state for D2 runs
- reports train / validation / final-eval metrics
- exports uncertainty / quantile outputs where available
- performs patient-block permutation testing on saved validation and
  final-evaluation predictions with configurable budgets, for RMSE / NRMSE

Notes:
- one target is trained at a time
- validation is an internal patient-grouped split inside `trainval`
- grouped holdout uses a frozen patient-level `eval_split`
- external modes support both cohort-based and site-based directions
- shot-mode can subsample the training rows per patient for D2-style runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
ID_COL = "Pseudonym"
Y_COL = "y"
SPLIT_COL = "eval_split"
TARGET_COL = "target"

META_COLS = {
    "row_id",
    ID_COL,
    "cohort",
    "site",
    "sample_type_mode",
    SPLIT_COL,
    "prev_sample_id",
    "next_sample_id",
    "visit_number_current",
    "visit_current",
    "timepoint_current",
    "visit_number_next",
    "visit_next",
    "timepoint_next",
    "time__days_since_eti_current",
    "time__days_since_eti_next",
    "time__forecast_horizon_days",
    TARGET_COL,
    Y_COL,
}

PRED_META_COLS = [
    "row_id",
    ID_COL,
    "cohort",
    "site",
    "sample_type_mode",
    "prev_sample_id",
    "next_sample_id",
    "visit_number_current",
    "visit_current",
    "timepoint_current",
    "visit_number_next",
    "visit_next",
    "timepoint_next",
    "time__days_since_eti_current",
    "time__days_since_eti_next",
    "time__forecast_horizon_days",
]

warnings.filterwarnings(
    "ignore",
    message="All-NaN slice encountered",
    category=RuntimeWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`bardist_` is deprecated.*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"X has feature names, but TabPFNRegressor was fitted without feature names",
    category=UserWarning,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TabPFN regressors on Setup-D transition tables.")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "Setup-D" / "tabpfn" / "tabpfn-training")
    p.add_argument("--train-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "Setup-D" / "D1" / "tabpfn-grouped-holdout")
    p.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / "models" / "tabpfn-weights")
    p.add_argument("--source-results-dir", type=Path, default=PROJECT_ROOT / "results" / "Setup-D" / "D1" / "tabpfn-grouped-holdout")
    p.add_argument("--device", default="auto", help="TabPFN device: auto | cpu | cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=float, default=0.20)
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--stage", choices=["D1", "D2", "D2.1", "D2.2"], default="D1")
    p.add_argument(
        "--checkpoint-variant",
        choices=["default", "real", "real-variant", "small-samples", "variant", "low-skew", "quantiles"],
        default="default",
    )
    p.add_argument("--shot-mode", choices=["full", "one_shot", "few_shot"], default="full")
    p.add_argument("--few-shot-k", type=int, default=3)
    p.add_argument("--n-estimators", type=int, default=8)
    p.add_argument("--fit-mode", default="fit_preprocessors")
    p.add_argument("--ignore-pretraining-limits", action="store_true")
    p.add_argument("--ft-epochs", type=int, default=1)
    p.add_argument("--ft-learning-rate", type=float, default=1e-5)
    p.add_argument("--ft-max-data-size", type=int, default=1500)
    p.add_argument("--ft-inner-test-size", type=float, default=0.20)
    p.add_argument("--ft-gradient-clip", type=float, default=1.0)
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument("--n-permutations-val", type=int, default=500)
    p.add_argument("--n-permutations-final", type=int, default=500)
    p.add_argument(
        "--permutation-mode",
        choices=["prediction_block", "retrain_final"],
        default="prediction_block",
        help=(
            "prediction_block keeps fitted predictions fixed and block-permutes eval labels. "
            "retrain_final block-permutes final train labels, retrains, and evaluates on the final split only."
        ),
    )
    p.add_argument(
        "--split-mode",
        choices=[
            "grouped_holdout",
            "site_external",
            "cohort_external_2to5",
            "site_external_hannover_to_hg",
            "site_external_hg_to_hannover",
            "site_external_others_to_gh",
            "site_external_gh_to_others",
            "site_balanced_hannover_to_hg",
            "site_balanced_hg_to_hannover",
        ],
        default="grouped_holdout",
    )
    p.add_argument("--external-sites", nargs="*", default=["Giessen", "Heidelberg"])
    p.add_argument(
        "--site-balance-n-per-site",
        type=int,
        default=12,
        help=(
            "Requested patient count per Giessen/Heidelberg site for balanced site splits. "
            "If fewer eligible patients exist for a target, all eligible patients from that site are used."
        ),
    )
    p.add_argument("--significance-only", action="store_true")
    return p.parse_args()


def _progress(target: str, message: str) -> None:
    print(f"[progress] target={target} {message}", flush=True)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    denom = float(np.nanmax(y) - np.nanmin(y))
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return rmse(y_true, y_pred) / denom


def metric_row(split_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    return {
        "split": split_name,
        "n_rows": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
    }


def _prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    feature_cols = [c for c in df.columns if c not in META_COLS]
    if not feature_cols:
        raise ValueError("No usable feature columns found.")
    X = df[feature_cols].copy()
    y = pd.to_numeric(df[Y_COL], errors="coerce").to_numpy(dtype=float)
    return X, y


def _drop_all_nan_train_columns(
    X_train: pd.DataFrame,
    *others: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    keep_cols = [c for c in X_train.columns if not X_train[c].isna().all()]
    if not keep_cols:
        raise ValueError("All feature columns are entirely NaN in the training split.")
    return tuple(df.loc[:, keep_cols].copy() for df in (X_train, *others))


def _resolve_tables(data_dir: Path, train_path: Path | None) -> list[Path]:
    if train_path is not None:
        if not train_path.exists():
            raise FileNotFoundError(f"train table not found: {train_path}")
        return [train_path]
    tables = sorted(data_dir.glob("train_tabpfn__*.parquet"))
    if not tables:
        raise FileNotFoundError(f"No train_tabpfn__*.parquet files found in {data_dir}")
    return tables


def _target_name_from_train_path(train_path: Path) -> str:
    return train_path.stem.replace("train_tabpfn__", "")


def _tagify(value: Any) -> str:
    text = str(value).strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    return text.replace(".", "p")


def _canonical_stage(stage: str) -> str:
    stage_text = str(stage).strip()
    if stage_text in {"D1", "D2.1"}:
        return "D1"
    if stage_text in {"D2", "D2.2"}:
        return "D2"
    raise ValueError(f"Unknown stage: {stage}")


def _build_split_tag(
    *,
    stage: str,
    split_mode: str,
    checkpoint_variant: str,
    shot_mode: str,
    few_shot_k: int,
    seed: int,
    val_size: float,
    holdout_fraction: float,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
    ft_epochs: int,
    ft_learning_rate: float,
    ft_max_data_size: int,
    ft_inner_test_size: float,
    ft_gradient_clip: float,
    site_balance_n_per_site: int,
) -> str:
    shot_tag = str(shot_mode)
    if shot_tag == "few_shot":
        shot_tag = f"{shot_tag}{int(few_shot_k)}"

    stage_canonical = _canonical_stage(stage)
    parts = [
        _tagify(stage).lower(),
        _tagify(split_mode),
        _tagify(checkpoint_variant),
        _tagify(shot_tag),
        f"seed{int(seed)}",
        f"val{_tagify(val_size)}",
        f"holdout{_tagify(holdout_fraction)}",
        f"ens{int(n_estimators)}",
        f"fit{_tagify(fit_mode)}",
        "ignorelimits1" if bool(ignore_pretraining_limits) else "ignorelimits0",
    ]
    if str(split_mode).startswith("site_balanced"):
        parts.append(f"sitebal{int(site_balance_n_per_site)}")
    if stage_canonical == "D2":
        parts.extend(
            [
                f"fte{int(ft_epochs)}",
                f"ftlr{_tagify(ft_learning_rate)}",
                f"ftmax{int(ft_max_data_size)}",
                f"fttest{_tagify(ft_inner_test_size)}",
                f"ftclip{_tagify(ft_gradient_clip)}",
            ]
    )
    return "__".join(parts)


def _path_safe_tag(tag: str, *, max_len: int = 96) -> str:
    text = str(tag)
    if len(text) <= max_len:
        return text
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    keep = max_len - len(digest) - 2
    return f"{text[:keep]}__{digest}"


def _prediction_frame(df: pd.DataFrame, *, split_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    cols = [c for c in PRED_META_COLS if c in df.columns]
    return df[cols].reset_index(drop=True).assign(split=split_name, y_true=y_true, y_pred=y_pred)


def _checkpoint_filename(checkpoint_variant: str) -> str:
    mapping = {
        "default": "tabpfn-v2.5-regressor-v2.5_default.ckpt",
        "real": "tabpfn-v2.5-regressor-v2.5_real.ckpt",
        "real-variant": "tabpfn-v2.5-regressor-v2.5_real-variant.ckpt",
        "small-samples": "tabpfn-v2.5-regressor-v2.5_small-samples.ckpt",
        "variant": "tabpfn-v2.5-regressor-v2.5_variant.ckpt",
        "low-skew": "tabpfn-v2.5-regressor-v2.5_low-skew.ckpt",
        "quantiles": "tabpfn-v2.5-regressor-v2.5_quantiles.ckpt",
    }
    if checkpoint_variant not in mapping:
        raise ValueError(f"Unknown checkpoint variant: {checkpoint_variant}")
    return mapping[checkpoint_variant]


def _download_initial_checkpoint(weights_dir: Path, checkpoint_variant: str) -> Path:
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str((weights_dir / "cache").resolve()))

    initial_dir = weights_dir / "initial"
    initial_dir.mkdir(parents=True, exist_ok=True)
    initial_path = initial_dir / _checkpoint_filename(str(checkpoint_variant))

    if str(checkpoint_variant) == "default":
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import download_model

        result = download_model(initial_path, version=ModelVersion.V2_5, which="regressor")
        if result != "ok":
            raise RuntimeError(f"TabPFN model download failed: {result}")
        return initial_path

    if initial_path.exists():
        return initial_path

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="Prior-Labs/tabpfn_2_5",
        filename=initial_path.name,
        local_dir=str(initial_dir),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


def _shots_per_patient(shot_mode: str, few_shot_k: int) -> int | None:
    if str(shot_mode) == "full":
        return None
    if str(shot_mode) == "one_shot":
        return 1
    if str(shot_mode) == "few_shot":
        if int(few_shot_k) <= 0:
            raise ValueError("--few-shot-k must be > 0 when --shot-mode=few_shot")
        return int(few_shot_k)
    raise ValueError(f"Unknown shot mode: {shot_mode}")


def _subsample_train_rows(
    df: pd.DataFrame,
    *,
    groups: np.ndarray,
    shot_mode: str,
    few_shot_k: int,
    seed: int,
) -> pd.DataFrame:
    shots = _shots_per_patient(str(shot_mode), int(few_shot_k))
    if shots is None:
        return df.reset_index(drop=True).copy()

    rng = np.random.default_rng(int(seed))
    keep_idx: list[int] = []
    group_series = pd.Series(np.asarray(groups, dtype=str))
    for _, idx in group_series.groupby(group_series, sort=False).groups.items():
        idx_arr = np.asarray(list(idx), dtype=int)
        if len(idx_arr) <= shots:
            keep_idx.extend(idx_arr.tolist())
        else:
            sampled = np.sort(rng.choice(idx_arr, size=shots, replace=False))
            keep_idx.extend(sampled.tolist())
    keep_idx = sorted(keep_idx)
    return df.iloc[keep_idx].reset_index(drop=True).copy()


def _save_final_base_weights(model: object, target: str, weights_dir: Path, split_tag: str) -> list[str]:
    from tabpfn.model_loading import save_tabpfn_model

    final_dir = weights_dir / split_tag / "final-base"
    final_dir.mkdir(parents=True, exist_ok=True)

    model_count = len(model.models_)  # type: ignore[attr-defined]
    if model_count == 1:
        save_path = final_dir / f"{target}.ckpt"
        save_tabpfn_model(model, save_path)
        return [str(save_path)]

    save_paths = [final_dir / f"{target}__ens{i:02d}.ckpt" for i in range(model_count)]
    save_tabpfn_model(model, save_paths)
    return [str(p) for p in save_paths]


def _json_safe_param_value(value: Any) -> Any:
    try:
        import torch

        if isinstance(value, (torch.device, torch.dtype)):
            return str(value)
    except Exception:
        pass

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_json_safe_param_value(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe_param_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_param_value(v) for k, v in value.items()}
    return value


def _save_fitted_tabpfn_model_safe(model: object, path: Path) -> None:
    import json as _json
    import shutil
    import uuid

    import joblib
    import torch

    params = model.get_params(deep=False)  # type: ignore[attr-defined]
    for key, value in params.items():
        safe_value = _json_safe_param_value(value)
        try:
            _json.dumps(safe_value)
        except TypeError:
            safe_value = str(safe_value)
        params[key] = safe_value
        if safe_value != value and hasattr(model, key):
            setattr(model, key, safe_value)

    path = Path(path)
    if path.suffix != ".tabpfn_fit":
        raise ValueError("Path must end with .tabpfn_fit")
    if not hasattr(model, "executor_"):
        raise RuntimeError("Estimator must be fitted before saving.")

    tmp_root = PROJECT_ROOT / ".tmp_tabpfn_fit"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp = tmp_root / f"tmp_{uuid.uuid4().hex}"
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        blacklist = {"models_", "executor_", "configs_", "devices_"}
        params["__class_name__"] = model.__class__.__name__
        with (tmp / "init_params.json").open("w", encoding="utf-8") as f:
            _json.dump(params, f)

        fitted_attrs = {
            key: value
            for key, value in vars(model).items()
            if key.endswith("_") and key not in blacklist
        }
        fitted_attrs = {
            k: v.to("cpu") if isinstance(v, (torch.nn.Module, torch.Tensor)) else v
            for k, v in fitted_attrs.items()
        }
        joblib.dump(fitted_attrs, tmp / "fitted_attrs.joblib")
        model.executor_.save_state_except_model_weights(tmp / "executor_state.joblib")  # type: ignore[attr-defined]

        archive_base = tmp_root / f"archive_{uuid.uuid4().hex}"
        shutil.make_archive(str(archive_base), "zip", tmp)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(archive_base) + ".zip", path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fit_and_predict_d1(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_pred: pd.DataFrame,
    *,
    model_path: Path,
    device: str,
    seed: int,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
) -> tuple[object, np.ndarray]:
    from tabpfn import TabPFNRegressor

    model = TabPFNRegressor(
        model_path=str(model_path),
        device=device,
        random_state=seed,
        n_estimators=n_estimators,
        fit_mode=fit_mode,
        ignore_pretraining_limits=ignore_pretraining_limits,
    )
    model.fit(X_train, y_train)
    preds = np.asarray(model.predict(X_pred), dtype=float)
    return model, preds


def _save_finetuned_transformer_state(
    model: object,
    *,
    target: str,
    weights_dir: Path,
    split_tag: str,
    meta: dict[str, Any],
) -> str:
    import torch

    state_dir = weights_dir / split_tag / "finetuned-transformer"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / f"{target}.pt"
    payload = {
        "state_dict": model.model_.state_dict(),  # type: ignore[attr-defined]
        "config": getattr(model, "config_", None),
        **meta,
    }
    torch.save(payload, state_path)
    return str(state_path)


def _fit_and_predict_d2(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_pred: pd.DataFrame,
    X_finetune_val: pd.DataFrame | None,
    y_finetune_val: np.ndarray | None,
    *,
    model_path: Path,
    device: str,
    seed: int,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
    target: str,
    split_name: str,
    checkpoint_variant: str,
    ft_epochs: int,
    ft_learning_rate: float,
    ft_max_data_size: int,
    ft_inner_test_size: float,
    ft_gradient_clip: float,
    save_transformer_state: bool,
    weights_dir: Path,
    split_tag: str,
) -> tuple[object, np.ndarray, dict[str, Any]]:
    from tabpfn.finetuning import FinetunedTabPFNRegressor

    if int(ft_epochs) <= 0:
        raise ValueError("--ft-epochs must be > 0 for stage D2.")
    if not (0.0 < float(ft_inner_test_size) < 1.0):
        raise ValueError("--ft-inner-test-size must be between 0 and 1 for stage D2.")
    if int(ft_max_data_size) <= 0:
        raise ValueError("--ft-max-data-size must be > 0 for stage D2.")
    if len(X_train) < 2:
        raise ValueError(
            f"D2 fine-tuning requires at least 2 training rows after shot-mode subsampling; got {len(X_train)}."
        )

    checkpoint_dir = weights_dir / split_tag / "finetune-checkpoints" / target
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    finetuner = FinetunedTabPFNRegressor(
        device=device,
        epochs=int(ft_epochs),
        learning_rate=float(ft_learning_rate),
        validation_split_ratio=float(ft_inner_test_size),
        n_finetune_ctx_plus_query_samples=int(ft_max_data_size),
        finetune_ctx_query_split_ratio=float(ft_inner_test_size),
        random_state=int(seed),
        early_stopping=True,
        early_stopping_patience=max(1, min(3, int(ft_epochs))),
        grad_clip_value=float(ft_gradient_clip) if float(ft_gradient_clip) > 0 else None,
        n_estimators_finetune=min(2, int(n_estimators)),
        n_estimators_validation=min(2, int(n_estimators)),
        n_estimators_final_inference=int(n_estimators),
        use_activation_checkpointing=True,
        save_checkpoint_interval=None,
        extra_regressor_kwargs={
            "model_path": str(model_path),
        },
        eval_metric="mse",
    )

    _progress(
        target,
        f"finetune_start split={split_name} epochs={int(ft_epochs)} "
        f"n_estimators_finetune={min(2, int(n_estimators))} n_estimators_final={int(n_estimators)}",
    )
    finetuner.fit(
        X_train,
        y_train,
        X_val=X_finetune_val,
        y_val=y_finetune_val,
        output_dir=checkpoint_dir,
    )
    _progress(target, f"finetune_done split={split_name}")

    finetuned_transformer_path = None
    if save_transformer_state:
        finetuned_transformer_path = _save_finetuned_transformer_state(
            finetuner.finetuned_estimator_,
            target=target,
            weights_dir=weights_dir,
            split_tag=split_tag,
            meta={
                "stage": "D2",
                "target": target,
                "split_name": split_name,
                "seed": int(seed),
                "checkpoint_variant": str(checkpoint_variant),
                "ft_epochs": int(ft_epochs),
                "ft_learning_rate": float(ft_learning_rate),
                "ft_max_data_size": int(ft_max_data_size),
                "ft_inner_test_size": float(ft_inner_test_size),
                "fit_mode_eval": str(fit_mode),
                "checkpoint_dir": str(checkpoint_dir),
            },
        )

    reg_eval = finetuner.finetuned_inference_regressor_
    preds = np.asarray(reg_eval.predict(X_pred), dtype=float)
    return reg_eval, preds, {
        "finetune_history_rows": [],
        "finetuned_transformer_path": finetuned_transformer_path,
        "finetune_checkpoint_dir": str(checkpoint_dir),
    }


def _fit_and_predict_stage(
    stage: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_pred: pd.DataFrame,
    X_finetune_val: pd.DataFrame | None = None,
    y_finetune_val: np.ndarray | None = None,
    *,
    model_path: Path,
    device: str,
    seed: int,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
    target: str,
    split_name: str,
    checkpoint_variant: str,
    ft_epochs: int,
    ft_learning_rate: float,
    ft_max_data_size: int,
    ft_inner_test_size: float,
    ft_gradient_clip: float,
    save_transformer_state: bool,
    weights_dir: Path,
    split_tag: str,
) -> tuple[object, np.ndarray, dict[str, Any]]:
    stage_canonical = _canonical_stage(stage)
    if stage_canonical == "D1":
        model, preds = _fit_and_predict_d1(
            X_train,
            y_train,
            X_pred,
            model_path=model_path,
            device=device,
            seed=seed,
            n_estimators=n_estimators,
            fit_mode=fit_mode,
            ignore_pretraining_limits=ignore_pretraining_limits,
        )
        return model, preds, {"finetune_history_rows": [], "finetuned_transformer_path": None}

    if stage_canonical == "D2":
        return _fit_and_predict_d2(
            X_train,
            y_train,
            X_pred,
            X_finetune_val,
            y_finetune_val,
            model_path=model_path,
            device=device,
            seed=seed,
            n_estimators=n_estimators,
            fit_mode=fit_mode,
            ignore_pretraining_limits=ignore_pretraining_limits,
            target=target,
            split_name=split_name,
            checkpoint_variant=checkpoint_variant,
            ft_epochs=ft_epochs,
            ft_learning_rate=ft_learning_rate,
            ft_max_data_size=ft_max_data_size,
            ft_inner_test_size=ft_inner_test_size,
            ft_gradient_clip=ft_gradient_clip,
            save_transformer_state=save_transformer_state,
            weights_dir=weights_dir,
            split_tag=split_tag,
        )
    raise ValueError(f"Unknown stage: {stage}")


def _predict_full_output(model: object, X_pred: pd.DataFrame) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    try:
        full = model.predict(X_pred, output_type="full")  # type: ignore[attr-defined]
    except Exception as exc:
        return None, {
            "available": False,
            "error": f"{exc.__class__.__name__}: {exc}",
        }

    if not isinstance(full, dict):
        return None, {"available": False, "error": "full_output_not_dict"}

    quantiles = full.get("quantiles")
    if quantiles is None:
        return None, {"available": False, "error": "missing_quantiles"}

    q_arr = np.asarray(quantiles, dtype=float)
    if q_arr.ndim == 1:
        q_arr = q_arr.reshape(1, -1)
    if q_arr.shape[1] != len(X_pred) and q_arr.shape[0] == len(X_pred):
        q_arr = q_arr.T
    if q_arr.shape[1] != len(X_pred):
        return None, {"available": False, "error": "quantile_shape_mismatch"}

    levels = None
    for key in ("quantile_levels", "quantiles_levels", "levels", "level"):
        if key in full and full[key] is not None:
            levels = np.asarray(full[key], dtype=float).reshape(-1)
            break
    if levels is None or len(levels) != q_arr.shape[0]:
        levels = np.arange(q_arr.shape[0], dtype=float)

    point_pred = None
    for key in ("mean", "prediction", "predictions", "median"):
        if key in full and full[key] is not None:
            point_pred = np.asarray(full[key], dtype=float).reshape(-1)
            break

    return {
        "quantiles": q_arr,
        "levels": levels,
        "point_pred": point_pred,
    }, {"available": True, "error": None}


def _quantile_col_name(level: float, idx: int) -> str:
    if np.isfinite(level) and 0.0 <= float(level) <= 1.0:
        return f"q_{int(round(float(level) * 1000)):03d}"
    return f"q_idx_{idx:02d}"


def _closest_level_index(levels: np.ndarray, desired: float, tol: float = 0.051) -> int | None:
    if levels.size == 0:
        return None
    diffs = np.abs(levels.astype(float) - float(desired))
    idx = int(np.nanargmin(diffs))
    if not np.isfinite(diffs[idx]) or float(diffs[idx]) > float(tol):
        return None
    return idx


def _uncertainty_prediction_frame(
    df: pd.DataFrame,
    *,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    full_info: dict[str, Any] | None,
) -> pd.DataFrame:
    base = _prediction_frame(df, split_name=split_name, y_true=y_true, y_pred=y_pred)
    if full_info is None:
        return base.assign(uncertainty_available=False)

    q_arr = np.asarray(full_info["quantiles"], dtype=float)
    levels = np.asarray(full_info["levels"], dtype=float).reshape(-1)
    out = base.copy()
    out["uncertainty_available"] = True
    for i in range(q_arr.shape[0]):
        out[_quantile_col_name(float(levels[i]), i)] = q_arr[i]
    out["q_min"] = np.nanmin(q_arr, axis=0)
    out["q_max"] = np.nanmax(q_arr, axis=0)
    out["q_span"] = out["q_max"] - out["q_min"]
    idx_lo = _closest_level_index(levels, 0.10)
    idx_hi = _closest_level_index(levels, 0.90)
    if idx_lo is not None and idx_hi is not None and idx_lo < idx_hi:
        out["q10"] = q_arr[idx_lo]
        out["q90"] = q_arr[idx_hi]
        out["q10_q90_width"] = out["q90"] - out["q10"]
        out["q10_q90_contains_y"] = (y_true >= out["q10"]) & (y_true <= out["q90"])
    return out


def _uncertainty_summary_row(
    *,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    full_info: dict[str, Any] | None,
    status: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "split": split_name,
        "available": bool(status.get("available", False)),
        "error": status.get("error"),
        "n_rows": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
    }
    if full_info is None:
        return row

    q_arr = np.asarray(full_info["quantiles"], dtype=float)
    levels = np.asarray(full_info["levels"], dtype=float).reshape(-1)
    q_span = np.nanmax(q_arr, axis=0) - np.nanmin(q_arr, axis=0)
    abs_err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    row.update(
        {
            "n_quantiles": int(q_arr.shape[0]),
            "mean_q_span": float(np.nanmean(q_span)),
            "median_q_span": float(np.nanmedian(q_span)),
            "corr_abs_error_q_span": float(np.corrcoef(abs_err, q_span)[0, 1]) if len(abs_err) >= 2 else np.nan,
        }
    )
    idx_lo = _closest_level_index(levels, 0.10)
    idx_hi = _closest_level_index(levels, 0.90)
    if idx_lo is not None and idx_hi is not None and idx_lo < idx_hi:
        q10 = q_arr[idx_lo]
        q90 = q_arr[idx_hi]
        row["mean_q10_q90_width"] = float(np.nanmean(q90 - q10))
        row["coverage_q10_q90"] = float(np.nanmean((y_true >= q10) & (y_true <= q90)))
    idx_lo = _closest_level_index(levels, 0.25)
    idx_hi = _closest_level_index(levels, 0.75)
    if idx_lo is not None and idx_hi is not None and idx_lo < idx_hi:
        q25 = q_arr[idx_lo]
        q75 = q_arr[idx_hi]
        row["mean_q25_q75_width"] = float(np.nanmean(q75 - q25))
        row["coverage_q25_q75"] = float(np.nanmean((y_true >= q25) & (y_true <= q75)))
    return row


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


def _prediction_block_permutation_test(
    *,
    target: str,
    split_name: str,
    y_eval: np.ndarray,
    y_pred: np.ndarray,
    eval_groups: np.ndarray,
    observed_rmse: float,
    observed_nrmse: float,
    seed: int,
    n_permutations: int,
) -> dict[str, float | int | str]:
    if n_permutations <= 0 or len(y_eval) < 2:
        return {
            "n_permutations": int(n_permutations),
            "observed_rmse": observed_rmse,
            "observed_nrmse": observed_nrmse,
            "null_rmse_mean": np.nan,
            "null_rmse_std": np.nan,
            "null_nrmse_mean": np.nan,
            "null_nrmse_std": np.nan,
            "p_value_rmse": np.nan,
            "p_value_nrmse": np.nan,
            "permutation_mode": "patient_block_eval_labels_within_blocksize_strata_fixed_predictions",
            "n_groups": int(pd.Series(eval_groups).nunique()),
            "n_permutable_groups": int(pd.Series(eval_groups).nunique()),
        }

    rng = np.random.default_rng(seed)
    first_perm, n_groups, n_permutable_groups = _block_permute_targets(y_eval, eval_groups, rng=rng)
    if n_permutable_groups < 2:
        return {
            "n_permutations": int(n_permutations),
            "observed_rmse": observed_rmse,
            "observed_nrmse": observed_nrmse,
            "null_rmse_mean": np.nan,
            "null_rmse_std": np.nan,
            "null_nrmse_mean": np.nan,
            "null_nrmse_std": np.nan,
            "p_value_rmse": np.nan,
            "p_value_nrmse": np.nan,
            "permutation_mode": "patient_block_eval_labels_within_blocksize_strata_fixed_predictions",
            "n_groups": n_groups,
            "n_permutable_groups": n_permutable_groups,
        }

    null_rmse = np.empty(int(n_permutations), dtype=float)
    null_nrmse = np.empty(int(n_permutations), dtype=float)
    _progress(target, f"permutation_start split={split_name} n={n_permutations}")

    for i in range(int(n_permutations)):
        y_perm = first_perm if i == 0 else _block_permute_targets(y_eval, eval_groups, rng=rng)[0]
        null_rmse[i] = rmse(y_perm, y_pred)
        null_nrmse[i] = nrmse(y_perm, y_pred)
        if (i + 1) % 25 == 0 or (i + 1) == int(n_permutations):
            _progress(target, f"permutation_progress split={split_name} done={i + 1}/{n_permutations}")

    p_value_rmse = float((1 + np.sum(null_rmse <= observed_rmse)) / (1 + len(null_rmse)))
    valid_nrmse = np.isfinite(null_nrmse)
    if np.isfinite(observed_nrmse) and valid_nrmse.any():
        p_value_nrmse = float((1 + np.sum(null_nrmse[valid_nrmse] <= observed_nrmse)) / (1 + int(valid_nrmse.sum())))
    else:
        p_value_nrmse = np.nan

    _progress(target, f"permutation_done split={split_name} p_rmse={p_value_rmse}")
    return {
        "n_permutations": int(n_permutations),
        "observed_rmse": observed_rmse,
        "observed_nrmse": observed_nrmse,
        "null_rmse_mean": float(np.mean(null_rmse)),
        "null_rmse_std": float(np.std(null_rmse)),
        "null_nrmse_mean": float(np.nanmean(null_nrmse)),
        "null_nrmse_std": float(np.nanstd(null_nrmse)),
        "p_value_rmse": p_value_rmse,
        "p_value_nrmse": p_value_nrmse,
        "permutation_mode": "patient_block_eval_labels_within_blocksize_strata_fixed_predictions",
        "n_groups": n_groups,
        "n_permutable_groups": n_permutable_groups,
    }


def _retraining_block_permutation_test(
    *,
    target: str,
    split_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    eval_groups: np.ndarray,
    observed_rmse: float,
    observed_nrmse: float,
    seed: int,
    n_permutations: int,
    stage: str,
    model_path: Path,
    device: str,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
    checkpoint_variant: str,
    ft_epochs: int,
    ft_learning_rate: float,
    ft_max_data_size: int,
    ft_inner_test_size: float,
    ft_gradient_clip: float,
    weights_dir: Path,
    split_tag: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    if n_permutations <= 0 or len(y_eval) < 2 or len(y_train) < 2:
        summary = {
            "n_permutations": int(n_permutations),
            "observed_rmse": observed_rmse,
            "observed_nrmse": observed_nrmse,
            "null_rmse_mean": np.nan,
            "null_rmse_std": np.nan,
            "null_nrmse_mean": np.nan,
            "null_nrmse_std": np.nan,
            "p_value_rmse": np.nan,
            "p_value_nrmse": np.nan,
            "permutation_mode": "patient_block_train_labels_within_blocksize_strata_retrain_final",
            "n_train_groups": int(pd.Series(train_groups).nunique()),
            "n_permutable_train_groups": int(pd.Series(train_groups).nunique()),
            "n_eval_groups": int(pd.Series(eval_groups).nunique()),
        }
        return summary, pd.DataFrame()

    rng = np.random.default_rng(seed)
    first_perm, n_train_groups, n_permutable_train_groups = _block_permute_targets(y_train, train_groups, rng=rng)
    if n_permutable_train_groups < 2:
        summary = {
            "n_permutations": int(n_permutations),
            "observed_rmse": observed_rmse,
            "observed_nrmse": observed_nrmse,
            "null_rmse_mean": np.nan,
            "null_rmse_std": np.nan,
            "null_nrmse_mean": np.nan,
            "null_nrmse_std": np.nan,
            "p_value_rmse": np.nan,
            "p_value_nrmse": np.nan,
            "permutation_mode": "patient_block_train_labels_within_blocksize_strata_retrain_final",
            "n_train_groups": n_train_groups,
            "n_permutable_train_groups": n_permutable_train_groups,
            "n_eval_groups": int(pd.Series(eval_groups).nunique()),
        }
        return summary, pd.DataFrame()

    import gc

    null_rows: list[dict[str, float | int | str]] = []
    null_rmse = np.empty(int(n_permutations), dtype=float)
    null_nrmse = np.empty(int(n_permutations), dtype=float)
    _progress(target, f"retrain_permutation_start split={split_name} n={n_permutations}")

    for i in range(int(n_permutations)):
        y_perm = first_perm if i == 0 else _block_permute_targets(y_train, train_groups, rng=rng)[0]
        perm_seed = int(seed) + i + 1
        perm_tag = _path_safe_tag(f"{split_tag}__perm{i + 1:04d}", max_len=110)
        perm_model, _, _ = _fit_and_predict_stage(
            stage,
            X_train,
            y_perm,
            X_train,
            model_path=model_path,
            device=device,
            seed=perm_seed,
            n_estimators=n_estimators,
            fit_mode=fit_mode,
            ignore_pretraining_limits=ignore_pretraining_limits,
            target=target,
            split_name=f"{split_name}_perm{i + 1:04d}",
            checkpoint_variant=checkpoint_variant,
            ft_epochs=ft_epochs,
            ft_learning_rate=ft_learning_rate,
            ft_max_data_size=ft_max_data_size,
            ft_inner_test_size=ft_inner_test_size,
            ft_gradient_clip=ft_gradient_clip,
            save_transformer_state=False,
            weights_dir=weights_dir,
            split_tag=perm_tag,
        )
        y_perm_pred = np.asarray(perm_model.predict(X_eval), dtype=float)
        null_rmse[i] = rmse(y_eval, y_perm_pred)
        null_nrmse[i] = nrmse(y_eval, y_perm_pred)
        null_rows.append(
            {
                "split": split_name,
                "permutation_index": int(i + 1),
                "seed": int(perm_seed),
                "rmse": float(null_rmse[i]),
                "nrmse": float(null_nrmse[i]) if np.isfinite(null_nrmse[i]) else np.nan,
            }
        )
        del perm_model, y_perm_pred
        gc.collect()
        try:
            import torch

            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if (i + 1) % 10 == 0 or (i + 1) == int(n_permutations):
            _progress(target, f"retrain_permutation_progress split={split_name} done={i + 1}/{n_permutations}")

    p_value_rmse = float((1 + np.sum(null_rmse <= observed_rmse)) / (1 + len(null_rmse)))
    valid_nrmse = np.isfinite(null_nrmse)
    if np.isfinite(observed_nrmse) and valid_nrmse.any():
        p_value_nrmse = float((1 + np.sum(null_nrmse[valid_nrmse] <= observed_nrmse)) / (1 + int(valid_nrmse.sum())))
    else:
        p_value_nrmse = np.nan

    _progress(target, f"retrain_permutation_done split={split_name} p_rmse={p_value_rmse}")
    summary = {
        "n_permutations": int(n_permutations),
        "observed_rmse": observed_rmse,
        "observed_nrmse": observed_nrmse,
        "null_rmse_mean": float(np.mean(null_rmse)),
        "null_rmse_std": float(np.std(null_rmse)),
        "null_nrmse_mean": float(np.nanmean(null_nrmse)),
        "null_nrmse_std": float(np.nanstd(null_nrmse)),
        "p_value_rmse": p_value_rmse,
        "p_value_nrmse": p_value_nrmse,
        "permutation_mode": "patient_block_train_labels_within_blocksize_strata_retrain_final",
        "n_train_groups": int(n_train_groups),
        "n_permutable_train_groups": int(n_permutable_train_groups),
        "n_eval_groups": int(pd.Series(eval_groups).nunique()),
    }
    return summary, pd.DataFrame(null_rows)


def _sample_patients(patient_ids: pd.Series, *, n: int, rng: np.random.Generator) -> set[str]:
    unique_ids = np.asarray(sorted(set(patient_ids.dropna().astype(str))), dtype=object)
    if unique_ids.size == 0:
        return set()
    sample_n = min(max(int(n), 0), int(unique_ids.size))
    if sample_n == 0:
        return set()
    return set(rng.choice(unique_ids, size=sample_n, replace=False).astype(str).tolist())


def _site_patient_ids(df: pd.DataFrame, site_values: pd.Series, site_name: str) -> pd.Series:
    return df.loc[site_values.eq(site_name), ID_COL].astype(str)


def _sample_equal_hg_patients(
    df: pd.DataFrame,
    site_values: pd.Series,
    *,
    n_per_site: int,
    rng: np.random.Generator,
) -> tuple[set[str], int]:
    giessen_ids = _site_patient_ids(df, site_values, "giessen")
    heidelberg_ids = _site_patient_ids(df, site_values, "heidelberg")
    quota = min(int(n_per_site), int(giessen_ids.nunique()), int(heidelberg_ids.nunique()))
    if quota <= 0:
        return set(), 0
    return (
        _sample_patients(giessen_ids, n=quota, rng=rng)
        | _sample_patients(heidelberg_ids, n=quota, rng=rng),
        quota,
    )


def _resolve_outer_split(
    df_all: pd.DataFrame,
    *,
    split_mode: str,
    holdout_fraction: float,
    seed: int,
    external_sites: list[str],
    site_balance_n_per_site: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    mode = "site_external_others_to_gh" if split_mode == "site_external" else split_mode
    final_split_name = "holdout"

    if mode == "grouped_holdout":
        if SPLIT_COL not in df_all.columns:
            raise ValueError(
                "grouped_holdout for Setup-D requires embedded eval_split. "
                "Run build_training_table_TabPFN.py, build_split_map_setup_d.py, then build_training_table_TabPFN.py again."
            )
        trainval = df_all.loc[df_all[SPLIT_COL].astype(str) == "trainval"].reset_index(drop=True).copy()
        holdout = df_all.loc[df_all[SPLIT_COL].astype(str) == "holdout"].reset_index(drop=True).copy()
        if trainval.empty or holdout.empty:
            raise ValueError("grouped_holdout requires non-empty trainval and holdout sets from eval_split.")
        return trainval, holdout, final_split_name

    if mode == "cohort_external_2to5":
        if "cohort" not in df_all.columns:
            raise ValueError("Split mode 'cohort_external_2to5' requires column 'cohort'.")
        cohort_values = df_all["cohort"].astype(str).str.strip()
        external_mask = cohort_values.eq("CF_2to5")
        trainval = df_all.loc[~external_mask].reset_index(drop=True).copy()
        holdout = df_all.loc[external_mask].reset_index(drop=True).copy()
        final_split_name = "external_2to5"
        if trainval.empty or holdout.empty:
            raise ValueError("cohort_external_2to5 produced an empty internal or external partition.")
        return trainval, holdout, final_split_name

    if "site" not in df_all.columns:
        raise ValueError(f"Split mode '{mode}' requires column 'site'.")
    external_site_set = {str(s).strip().lower() for s in external_sites}
    external_mask = df_all["site"].astype(str).str.strip().str.lower().isin(external_site_set)
    site_values = df_all["site"].astype(str).str.strip().str.lower()
    is_hg = site_values.isin({"heidelberg", "giessen"})
    is_hannover = site_values.eq("hannover")

    if mode == "site_external_others_to_gh":
        trainval = df_all.loc[~external_mask].reset_index(drop=True).copy()
        holdout = df_all.loc[external_mask].reset_index(drop=True).copy()
        final_split_name = "external_gh"
    elif mode == "site_external_hannover_to_hg":
        trainval = df_all.loc[is_hannover].reset_index(drop=True).copy()
        holdout = df_all.loc[is_hg].reset_index(drop=True).copy()
        final_split_name = "external_hg"
    elif mode == "site_external_hg_to_hannover":
        trainval = df_all.loc[is_hg].reset_index(drop=True).copy()
        holdout = df_all.loc[is_hannover].reset_index(drop=True).copy()
        final_split_name = "external_hannover"
    elif mode == "site_external_gh_to_others":
        trainval = df_all.loc[external_mask].reset_index(drop=True).copy()
        holdout = df_all.loc[~external_mask].reset_index(drop=True).copy()
        final_split_name = "external_others"
    elif mode == "site_balanced_hannover_to_hg":
        rng = np.random.default_rng(int(seed))
        n_per_site = int(site_balance_n_per_site)
        holdout_patients, _ = _sample_equal_hg_patients(
            df_all,
            site_values,
            n_per_site=n_per_site,
            rng=rng,
        )
        train_patients = _sample_patients(
            _site_patient_ids(df_all, site_values, "hannover"),
            n=len(holdout_patients),
            rng=rng,
        )
        train_mask = is_hannover & df_all[ID_COL].astype(str).isin(train_patients)
        holdout_mask = is_hg & df_all[ID_COL].astype(str).isin(holdout_patients)
        trainval = df_all.loc[train_mask].reset_index(drop=True).copy()
        holdout = df_all.loc[holdout_mask].reset_index(drop=True).copy()
        final_split_name = "external_hg_balanced"
    elif mode == "site_balanced_hg_to_hannover":
        rng = np.random.default_rng(int(seed))
        n_per_site = int(site_balance_n_per_site)
        train_patients, _ = _sample_equal_hg_patients(
            df_all,
            site_values,
            n_per_site=n_per_site,
            rng=rng,
        )
        holdout_patients = _sample_patients(
            _site_patient_ids(df_all, site_values, "hannover"),
            n=len(train_patients),
            rng=rng,
        )
        train_mask = is_hg & df_all[ID_COL].astype(str).isin(train_patients)
        holdout_mask = is_hannover & df_all[ID_COL].astype(str).isin(holdout_patients)
        trainval = df_all.loc[train_mask].reset_index(drop=True).copy()
        holdout = df_all.loc[holdout_mask].reset_index(drop=True).copy()
        final_split_name = "external_hannover_balanced"
    else:
        if int(pd.Series(df_all[ID_COL].astype(str)).nunique()) < 2:
            raise ValueError("Random grouped holdout requires at least 2 patients.")
        outer = GroupShuffleSplit(n_splits=1, test_size=float(holdout_fraction), random_state=seed)
        groups_all = df_all[ID_COL].astype(str).to_numpy()
        trainval_idx, holdout_idx = next(outer.split(df_all, groups=groups_all))
        trainval = df_all.iloc[trainval_idx].reset_index(drop=True).copy()
        holdout = df_all.iloc[holdout_idx].reset_index(drop=True).copy()

    if trainval.empty or holdout.empty:
        raise ValueError(f"{mode} produced an empty trainval or final-eval split.")
    return trainval, holdout, final_split_name


def train_one_table(
    train_path: Path,
    out_dir: Path,
    weights_dir: Path,
    *,
    source_results_dir: Path,
    stage: str,
    device: str,
    seed: int,
    val_size: float,
    checkpoint_variant: str,
    shot_mode: str,
    few_shot_k: int,
    n_estimators: int,
    fit_mode: str,
    ignore_pretraining_limits: bool,
    ft_epochs: int,
    ft_learning_rate: float,
    ft_max_data_size: int,
    ft_inner_test_size: float,
    ft_gradient_clip: float,
    n_permutations_val: int,
    n_permutations_final: int,
    permutation_mode: str,
    split_mode: str,
    holdout_fraction: float,
    external_sites: list[str],
    site_balance_n_per_site: int,
    significance_only: bool,
) -> None:
    if significance_only:
        raise NotImplementedError("Setup-D significance is tied to saved predictions; significance-only mode is disabled.")

    target = _target_name_from_train_path(train_path)
    target_out = out_dir / target
    target_out.mkdir(parents=True, exist_ok=True)
    _progress(target, f"table_start train_path={train_path}")

    df = pd.read_parquet(train_path)
    if Y_COL not in df.columns or ID_COL not in df.columns:
        raise ValueError(f"{train_path.name} missing one of required columns: {Y_COL}, {ID_COL}")

    target = str(df[TARGET_COL].dropna().iloc[0]) if TARGET_COL in df.columns and df[TARGET_COL].notna().any() else target
    stage_requested = str(stage)
    stage_canonical = _canonical_stage(stage_requested)
    split_tag = _build_split_tag(
        stage=stage_requested,
        split_mode=str(split_mode),
        checkpoint_variant=str(checkpoint_variant),
        shot_mode=str(shot_mode),
        few_shot_k=int(few_shot_k),
        seed=int(seed),
        val_size=float(val_size),
        holdout_fraction=float(holdout_fraction),
        n_estimators=int(n_estimators),
        fit_mode=str(fit_mode),
        ignore_pretraining_limits=bool(ignore_pretraining_limits),
        ft_epochs=int(ft_epochs),
        ft_learning_rate=float(ft_learning_rate),
        ft_max_data_size=int(ft_max_data_size),
        ft_inner_test_size=float(ft_inner_test_size),
        ft_gradient_clip=float(ft_gradient_clip),
        site_balance_n_per_site=int(site_balance_n_per_site),
    )
    split_tag_fs = _path_safe_tag(split_tag)
    split_tag_fold_fs = _path_safe_tag(f"{split_tag}__fold")
    split_tag_final_fs = _path_safe_tag(f"{split_tag}__final")
    initial_model_path = _download_initial_checkpoint(weights_dir, checkpoint_variant=str(checkpoint_variant))

    if not (0.0 < float(holdout_fraction) < 1.0):
        raise ValueError("--holdout-fraction must be between 0 and 1.")

    df_all = df.reset_index(drop=True).copy()
    trainval, holdout, final_split_name = _resolve_outer_split(
        df_all,
        split_mode=str(split_mode),
        holdout_fraction=float(holdout_fraction),
        seed=int(seed),
        external_sites=[str(s) for s in external_sites],
        site_balance_n_per_site=int(site_balance_n_per_site),
    )
    _progress(target, f"outer_split_done mode={split_mode} trainval_rows={len(trainval)} final_rows={len(holdout)}")

    trainval_groups = trainval[ID_COL].astype(str).to_numpy()
    if int(pd.Series(trainval_groups).nunique()) < 2:
        raise ValueError(f"{train_path.name}: need at least 2 trainval patients for internal validation.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, val_idx = next(splitter.split(trainval, groups=trainval_groups))

    train_df = trainval.iloc[tr_idx].reset_index(drop=True)
    val_df = trainval.iloc[val_idx].reset_index(drop=True)
    val_groups = val_df[ID_COL].astype(str).to_numpy()
    train_df_fit = _subsample_train_rows(
        train_df,
        groups=train_df[ID_COL].astype(str).to_numpy(),
        shot_mode=str(shot_mode),
        few_shot_k=int(few_shot_k),
        seed=int(seed),
    )

    X_train, y_train = _prepare_xy(train_df_fit)
    X_val, y_val = _prepare_xy(val_df)
    trainval_full_df = trainval.reset_index(drop=True)
    trainval_groups_full = trainval_full_df[ID_COL].astype(str).to_numpy()
    trainval_fit_df = _subsample_train_rows(
        trainval_full_df,
        groups=trainval_groups_full,
        shot_mode=str(shot_mode),
        few_shot_k=int(few_shot_k),
        seed=int(seed) + 1000,
    )
    X_trainval, y_trainval = _prepare_xy(trainval_fit_df)
    X_train, X_val, X_trainval = _drop_all_nan_train_columns(X_train, X_val, X_trainval)
    trainval_fit_groups = trainval_fit_df[ID_COL].astype(str).to_numpy()

    _progress(
        target,
        f"train_budget stage={stage_requested} canonical_stage={stage_canonical} shot_mode={shot_mode} checkpoint={checkpoint_variant} "
        f"fold_train_rows={len(train_df_fit)}/{len(train_df)} trainval_rows={len(trainval_fit_df)}/{len(trainval_full_df)}",
    )

    finetune_history_rows: list[dict[str, Any]] = []
    finetuned_transformer_paths: dict[str, str | None] = {}
    finetune_checkpoint_dirs: dict[str, str | None] = {}
    val_base_paths: list[str] = []
    _progress(target, "fit_start split=train_val")
    val_model, train_pred, val_extra = _fit_and_predict_stage(
        stage_requested,
        X_train,
        y_train,
        X_train,
        X_finetune_val=X_val,
        y_finetune_val=y_val,
        model_path=initial_model_path,
        device=device,
        seed=seed,
        n_estimators=n_estimators,
        fit_mode=fit_mode,
        ignore_pretraining_limits=ignore_pretraining_limits,
        target=target,
        split_name="train",
        checkpoint_variant=checkpoint_variant,
        ft_epochs=ft_epochs,
        ft_learning_rate=ft_learning_rate,
        ft_max_data_size=ft_max_data_size,
        ft_inner_test_size=ft_inner_test_size,
        ft_gradient_clip=ft_gradient_clip,
        save_transformer_state=(stage_canonical == "D2"),
        weights_dir=weights_dir,
        split_tag=split_tag_fold_fs,
    )
    val_pred = np.asarray(val_model.predict(X_val), dtype=float)
    val_fitted_model_path = weights_dir / split_tag_fs / "fitted-val" / f"{target}.tabpfn_fit"
    val_fitted_model_path.parent.mkdir(parents=True, exist_ok=True)
    _save_fitted_tabpfn_model_safe(val_model, val_fitted_model_path)
    val_base_paths = _save_final_base_weights(val_model, target, weights_dir, split_tag_fold_fs)
    _progress(target, "fit_done split=train_val")
    finetune_history_rows.extend(val_extra.get("finetune_history_rows", []))
    finetuned_transformer_paths["train_val"] = val_extra.get("finetuned_transformer_path")
    finetune_checkpoint_dirs["train_val"] = val_extra.get("finetune_checkpoint_dir")

    metrics_rows = [
        metric_row("train", y_train, train_pred),
        metric_row("val", y_val, val_pred),
    ]
    significance_rows: list[dict[str, object]] = []
    permutation_null_frames: list[pd.DataFrame] = []
    uncertainty_summary_rows: list[dict[str, Any]] = []
    uncertainty_frames: list[pd.DataFrame] = []
    val_full_info, val_status = _predict_full_output(val_model, X_val)
    uncertainty_summary_rows.append(
        _uncertainty_summary_row(
            split_name="val",
            y_true=y_val,
            y_pred=val_pred,
            full_info=val_full_info,
            status=val_status,
        )
    )
    uncertainty_frames.append(
        _uncertainty_prediction_frame(
            val_df,
            split_name="val",
            y_true=y_val,
            y_pred=val_pred,
            full_info=val_full_info,
        )
    )
    if str(permutation_mode) == "prediction_block" and int(n_permutations_val) > 0:
        significance_rows.append(
            {
                "split": "val",
                **_prediction_block_permutation_test(
                    target=target,
                    split_name="val",
                    y_eval=y_val,
                    y_pred=val_pred,
                    eval_groups=val_groups,
                    observed_rmse=metrics_rows[1]["rmse"],
                    observed_nrmse=metrics_rows[1]["nrmse"],
                    seed=seed,
                    n_permutations=n_permutations_val,
                ),
            }
        )
    elif str(permutation_mode) == "retrain_final":
        _progress(target, "significance_skip split=val reason=retrain_final_is_final_split_only")
    else:
        _progress(target, "significance_skip split=val reason=n_permutations_val_le_zero")

    pred_frames = [
        _prediction_frame(train_df_fit, split_name="train", y_true=y_train, y_pred=train_pred),
        _prediction_frame(val_df, split_name="val", y_true=y_val, y_pred=val_pred),
    ]

    final_model = None
    final_base_paths: list[str] = []
    fitted_model_path = weights_dir / split_tag_fs / "fitted" / f"{target}.tabpfn_fit"
    fitted_model_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_groups = np.array([], dtype=str)

    holdout_reset = holdout.reset_index(drop=True)
    X_holdout, y_holdout = _prepare_xy(holdout_reset)
    holdout_groups = holdout_reset[ID_COL].astype(str).to_numpy()
    X_trainval, X_holdout = _drop_all_nan_train_columns(X_trainval, X_holdout)

    _progress(target, f"fit_start split={final_split_name}")
    final_model, trainval_pred, final_extra = _fit_and_predict_stage(
        stage_requested,
        X_trainval,
        y_trainval,
        X_trainval,
        model_path=initial_model_path,
        device=device,
        seed=seed,
        n_estimators=n_estimators,
        fit_mode=fit_mode,
        ignore_pretraining_limits=ignore_pretraining_limits,
        target=target,
        split_name="trainval_full",
        checkpoint_variant=checkpoint_variant,
        ft_epochs=ft_epochs,
        ft_learning_rate=ft_learning_rate,
        ft_max_data_size=ft_max_data_size,
        ft_inner_test_size=ft_inner_test_size,
        ft_gradient_clip=ft_gradient_clip,
        save_transformer_state=(stage_canonical == "D2"),
        weights_dir=weights_dir,
        split_tag=split_tag_final_fs,
    )
    holdout_pred = np.asarray(final_model.predict(X_holdout), dtype=float)
    _progress(target, f"fit_done split={final_split_name}")
    finetune_history_rows.extend(final_extra.get("finetune_history_rows", []))
    finetuned_transformer_paths["final"] = final_extra.get("finetuned_transformer_path")
    finetune_checkpoint_dirs["final"] = final_extra.get("finetune_checkpoint_dir")

    metrics_rows.extend(
        [
            metric_row("trainval_full", y_trainval, trainval_pred),
            metric_row(final_split_name, y_holdout, holdout_pred),
        ]
    )
    final_full_info, final_status = _predict_full_output(final_model, X_holdout)
    uncertainty_summary_rows.append(
        _uncertainty_summary_row(
            split_name=final_split_name,
            y_true=y_holdout,
            y_pred=holdout_pred,
            full_info=final_full_info,
            status=final_status,
        )
    )
    uncertainty_frames.append(
        _uncertainty_prediction_frame(
            holdout_reset,
            split_name=final_split_name,
            y_true=y_holdout,
            y_pred=holdout_pred,
            full_info=final_full_info,
        )
    )
    if str(permutation_mode) == "prediction_block" and int(n_permutations_final) > 0:
        significance_rows.append(
            {
                "split": final_split_name,
                **_prediction_block_permutation_test(
                    target=target,
                    split_name=final_split_name,
                    y_eval=y_holdout,
                    y_pred=holdout_pred,
                    eval_groups=holdout_groups,
                    observed_rmse=metrics_rows[-1]["rmse"],
                    observed_nrmse=metrics_rows[-1]["nrmse"],
                    seed=seed + 10000,
                    n_permutations=n_permutations_final,
                ),
            }
        )
    elif str(permutation_mode) == "retrain_final" and int(n_permutations_final) > 0:
        perm_summary, perm_null = _retraining_block_permutation_test(
            target=target,
            split_name=final_split_name,
            X_train=X_trainval,
            y_train=y_trainval,
            train_groups=trainval_fit_groups,
            X_eval=X_holdout,
            y_eval=y_holdout,
            eval_groups=holdout_groups,
            observed_rmse=metrics_rows[-1]["rmse"],
            observed_nrmse=metrics_rows[-1]["nrmse"],
            seed=seed + 10000,
            n_permutations=n_permutations_final,
            stage=stage_requested,
            model_path=initial_model_path,
            device=device,
            n_estimators=n_estimators,
            fit_mode=fit_mode,
            ignore_pretraining_limits=ignore_pretraining_limits,
            checkpoint_variant=checkpoint_variant,
            ft_epochs=ft_epochs,
            ft_learning_rate=ft_learning_rate,
            ft_max_data_size=ft_max_data_size,
            ft_inner_test_size=ft_inner_test_size,
            ft_gradient_clip=ft_gradient_clip,
            weights_dir=weights_dir,
            split_tag=split_tag_final_fs,
        )
        significance_rows.append({"split": final_split_name, **perm_summary})
        if not perm_null.empty:
            permutation_null_frames.append(perm_null)
    else:
        _progress(target, f"significance_skip split={final_split_name} reason=n_permutations_final_le_zero")
    pred_frames.extend(
        [
            _prediction_frame(trainval_fit_df, split_name="trainval_full", y_true=y_trainval, y_pred=trainval_pred),
            _prediction_frame(holdout_reset, split_name=final_split_name, y_true=y_holdout, y_pred=holdout_pred),
        ]
    )
    _save_fitted_tabpfn_model_safe(final_model, fitted_model_path)
    final_base_paths = _save_final_base_weights(final_model, target, weights_dir, split_tag_fs)

    metrics = pd.DataFrame(metrics_rows)
    metrics.insert(0, "target", target)
    metrics.to_csv(target_out / "metrics.csv", index=False)

    significance = pd.DataFrame(significance_rows)
    significance.insert(0, "target", target)
    significance.to_csv(target_out / "significance.csv", index=False)

    permutation_null = pd.concat(permutation_null_frames, ignore_index=True) if permutation_null_frames else pd.DataFrame()
    if not permutation_null.empty:
        permutation_null.insert(0, "target", target)
    permutation_null.to_csv(target_out / "permutation_null.csv", index=False)

    predictions = pd.concat(pred_frames, ignore_index=True)
    predictions.insert(0, "target", target)
    predictions.to_csv(target_out / "predictions.csv", index=False)

    uncertainty_predictions = pd.concat(uncertainty_frames, ignore_index=True) if uncertainty_frames else pd.DataFrame()
    if not uncertainty_predictions.empty:
        uncertainty_predictions.insert(0, "target", target)
    uncertainty_predictions.to_csv(target_out / "uncertainty_predictions.csv", index=False)

    uncertainty_summary = pd.DataFrame(uncertainty_summary_rows)
    if not uncertainty_summary.empty:
        uncertainty_summary.insert(0, "target", target)
    uncertainty_summary.to_csv(target_out / "uncertainty_summary.csv", index=False)

    if finetune_history_rows:
        pd.DataFrame(finetune_history_rows).to_csv(target_out / "finetune_history.csv", index=False)

    run_info = {
        "target": target,
        "stage": stage_requested,
        "stage_canonical": stage_canonical,
        "train_path": str(train_path),
        "out_dir": str(out_dir),
        "target_out_dir": str(target_out),
        "weights_dir": str(weights_dir),
        "significance_only": False,
        "source_results_dir": str(source_results_dir),
        "split_tag": split_tag,
        "split_tag_filesystem": split_tag_fs,
        "checkpoint_variant": str(checkpoint_variant),
        "initial_model_path": str(initial_model_path),
        "val_fitted_model_path": str(val_fitted_model_path),
        "val_base_paths": val_base_paths,
        "fitted_model_path": str(fitted_model_path),
        "final_base_paths": final_base_paths,
        "finetuned_transformer_paths": finetuned_transformer_paths,
        "finetune_checkpoint_dirs": finetune_checkpoint_dirs,
        "device": device,
        "seed": seed,
        "val_size": float(val_size),
        "holdout_fraction": float(holdout_fraction),
        "shot_mode": str(shot_mode),
        "few_shot_k": int(few_shot_k),
        "n_estimators": n_estimators,
        "fit_mode": fit_mode,
        "ignore_pretraining_limits": bool(ignore_pretraining_limits),
        "ft_epochs": int(ft_epochs),
        "ft_learning_rate": float(ft_learning_rate),
        "ft_max_data_size": int(ft_max_data_size),
        "ft_inner_test_size": float(ft_inner_test_size),
        "ft_gradient_clip": float(ft_gradient_clip),
        "n_permutations_val": int(n_permutations_val),
        "n_permutations_final": int(n_permutations_final),
        "permutation_mode": (
            "patient_block_train_labels_within_blocksize_strata_retrain_final"
            if str(permutation_mode) == "retrain_final"
            else "patient_block_eval_labels_within_blocksize_strata_fixed_predictions"
        ),
        "permutation_scope": "final_split_only" if str(permutation_mode) == "retrain_final" else "split_specific",
        "uncertainty_scope": "val_and_final",
        "split_mode": str(split_mode),
        "external_sites": list(external_sites),
        "site_balance_n_per_site": int(site_balance_n_per_site),
        "n_rows_total": int(len(df)),
        "n_rows_trainval": int(len(trainval_full_df)),
        "n_rows_trainval_fit": int(len(trainval_fit_df)),
        "n_rows_final_eval": int(len(holdout)),
        "n_rows_train": int(len(train_df)),
        "n_rows_train_fit": int(len(train_df_fit)),
        "n_rows_val": int(len(val_df)),
        "n_features": int(X_trainval.shape[1]),
        "n_trainval_groups": int(pd.Series(trainval_groups_full).nunique()),
        "n_trainval_fit_groups": int(pd.Series(trainval_fit_groups).nunique()),
        "n_val_groups": int(pd.Series(val_groups).nunique()),
        "n_final_eval_groups": int(pd.Series(holdout_groups).nunique()),
        "final_split_name": final_split_name,
    }
    (target_out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    _progress(target, f"table_done out={target_out}")
    print(f"[ok] {target}: wrote {target_out}")


def main() -> None:
    args = parse_args()
    tables = _resolve_tables(args.data_dir, args.train_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    for train_path in tables:
        train_one_table(
            train_path,
            args.out_dir,
            args.weights_dir,
            source_results_dir=args.source_results_dir,
            stage=str(args.stage),
            device=args.device,
            seed=int(args.seed),
            val_size=float(args.val_size),
            checkpoint_variant=str(args.checkpoint_variant),
            shot_mode=str(args.shot_mode),
            few_shot_k=int(args.few_shot_k),
            n_estimators=int(args.n_estimators),
            fit_mode=str(args.fit_mode),
            ignore_pretraining_limits=bool(args.ignore_pretraining_limits),
            ft_epochs=int(args.ft_epochs),
            ft_learning_rate=float(args.ft_learning_rate),
            ft_max_data_size=int(args.ft_max_data_size),
            ft_inner_test_size=float(args.ft_inner_test_size),
            ft_gradient_clip=float(args.ft_gradient_clip),
            n_permutations_val=int(args.n_permutations if args.n_permutations is not None else args.n_permutations_val),
            n_permutations_final=int(args.n_permutations if args.n_permutations is not None else args.n_permutations_final),
            permutation_mode=str(args.permutation_mode),
            split_mode=str(args.split_mode),
            holdout_fraction=float(args.holdout_fraction),
            external_sites=[str(s) for s in args.external_sites],
            site_balance_n_per_site=int(args.site_balance_n_per_site),
            significance_only=bool(args.significance_only),
        )


if __name__ == "__main__":
    main()
