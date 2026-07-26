from __future__ import annotations

import argparse
from pathlib import Path

from train_regression_suite_common import PROJECT_ROOT, SplitConfig, run_suite


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-B" / "descriptor-features"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "Setup-B" / "descriptor-features"
TABLE_GLOB = "train_time__*.parquet"

EXCLUDE_X_COLS: set[str] = set()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Setup-B descriptor-features models.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--train-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--split-mode",
        choices=[
            "grouped_holdout",
            "cohort_external_2to5",
            "site_external_all_hannover_to_hg",
            "site_external_all_hg_to_hannover",
            "site_external_hannover_to_hg",
            "site_external_hg_to_hannover",
            "cohort_external_hannover_2to5_to_hg_2to5",
            "cohort_external_hg_2to5_to_hannover_2to5",
            "fixed_external",
            "site_external",
        ],
        default="grouped_holdout",
    )
    p.add_argument("--external-sites", nargs="*", default=["Giessen", "Heidelberg"])
    p.add_argument("--external-flag-values", nargs="*", default=["external_2to5_hg"])
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-size", type=float, default=0.20)
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument("--n-permutations-val", type=int, default=0)
    p.add_argument("--n-permutations-final", type=int, default=500)
    p.add_argument("--n-bootstrap", type=int, default=100)
    p.add_argument("--bootstrap-topk", type=int, default=50)
    p.add_argument("--bootstrap-model-scope", choices=["all", "linear_only", "none"], default="linear_only")
    p.add_argument("--perm-repeats", type=int, default=10)
    p.add_argument("--perm-top-k", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--lasso-alpha", type=float, default=0.01)
    p.add_argument("--max-missing-frac", type=float, default=0.995)
    p.add_argument("--min-non-missing", type=int, default=2)
    p.add_argument("--models", nargs="*", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models_filter = set(args.models) if args.models else None
    if args.n_permutations is not None:
        n_permutations_val = int(args.n_permutations)
        n_permutations_final = int(args.n_permutations)
    else:
        n_permutations_val = int(args.n_permutations_val)
        n_permutations_final = int(args.n_permutations_final)
    split_mode = str(args.split_mode)
    if split_mode == "cohort_external_2to5":
        split_cfg = SplitConfig(
            split_mode="site_external",
            external_flag_col="cohort",
            external_flag_values=("CF_2to5",),
            setup_name="all_covariates",
        )
    elif split_mode in {"site_external_hannover_to_hg", "site_external_all_hannover_to_hg"}:
        split_cfg = SplitConfig(
            split_mode="site_external",
            site_col="site_current",
            external_sites=("Giessen", "Heidelberg"),
            setup_name="all_covariates",
        )
    elif split_mode in {"site_external_hg_to_hannover", "site_external_all_hg_to_hannover"}:
        split_cfg = SplitConfig(
            split_mode="site_external",
            site_col="site_current",
            external_sites=("Hannover",),
            setup_name="all_covariates",
        )
    elif split_mode == "cohort_external_hannover_2to5_to_hg_2to5":
        split_cfg = SplitConfig(
            split_mode="site_external",
            external_flag_col="cohort_site_directional_2to5",
            external_flag_values=("hannover_to_hg",),
            setup_name="all_covariates",
        )
    elif split_mode == "cohort_external_hg_2to5_to_hannover_2to5":
        split_cfg = SplitConfig(
            split_mode="site_external",
            external_flag_col="cohort_site_directional_2to5",
            external_flag_values=("hg_to_hannover",),
            setup_name="all_covariates",
        )
    elif split_mode == "fixed_external":
        split_cfg = SplitConfig(
            split_mode="site_external",
            external_flag_col="site_eval_group",
            external_flag_values=tuple(str(v) for v in args.external_flag_values),
            setup_name="all_covariates",
        )
    else:
        split_cfg = SplitConfig(
            split_mode=split_mode,
            site_col="site_current",
            external_sites=tuple(str(s) for s in args.external_sites),
            setup_name="all_covariates",
        )
    run_suite(
        data_dir=args.data_dir,
        train_path=args.train_path,
        out_dir=args.out_dir,
        table_glob=TABLE_GLOB,
        exclude_x_cols=EXCLUDE_X_COLS,
        split_cfg=split_cfg,
        splits=int(args.splits),
        seed=int(args.seed),
        holdout_size=float(args.holdout_size),
        n_permutations_val=n_permutations_val,
        n_permutations_final=n_permutations_final,
        n_bootstrap=int(args.n_bootstrap),
        bootstrap_topk=int(args.bootstrap_topk),
        bootstrap_model_scope=str(args.bootstrap_model_scope),
        n_jobs=int(args.n_jobs),
        lasso_alpha=float(args.lasso_alpha),
        device=str(args.device),
        models_filter=models_filter,
    )


if __name__ == "__main__":
    main()
