from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from train_regression_suite_common import PROJECT_ROOT, SplitConfig, run_suite


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-A"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "Setup-A"
TABLE_GLOB = "train_setup_a__*.parquet"
SPLIT_COL = "eval_split"

EXCLUDE_X_COLS = {
    "Sample_ID",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Setup-A current-visit to next-visit models.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--train-path", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--split-mode", choices=["grouped_holdout", "site_external"], default="grouped_holdout")
    p.add_argument("--external-sites", nargs="*", default=["Giessen", "Heidelberg"])
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-size", type=float, default=0.20)
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument("--n-permutations-val", type=int, default=250)
    p.add_argument("--n-permutations-final", type=int, default=500)
    p.add_argument("--n-bootstrap", type=int, default=100)
    p.add_argument("--bootstrap-topk", type=int, default=50)
    p.add_argument("--bootstrap-model-scope", choices=["all", "linear_only", "none"], default="all")
    p.add_argument("--perm-repeats", type=int, default=10)
    p.add_argument("--perm-top-k", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--lasso-alpha", type=float, default=0.01)
    p.add_argument("--max-missing-frac", type=float, default=0.995)
    p.add_argument("--min-non-missing", type=int, default=2)
    p.add_argument("--models", nargs="*", default=None)
    return p.parse_args()


def _resolve_tables(data_dir: Path | None, train_path: Path | None) -> list[Path]:
    if train_path is not None:
        if not train_path.exists():
            raise FileNotFoundError(train_path)
        return [train_path]
    if data_dir is None:
        raise ValueError("Provide either --train-path or --data-dir.")
    tables = sorted(data_dir.glob(TABLE_GLOB))
    if not tables:
        raise FileNotFoundError(f"No {TABLE_GLOB} files found in {data_dir}")
    return tables


def _require_frozen_split_map(table_paths: list[Path]) -> None:
    missing: list[str] = []
    for path in table_paths:
        cols = pd.read_parquet(path, columns=None).columns
        if SPLIT_COL not in cols:
            missing.append(path.name)
    if missing:
        sample = ", ".join(missing[:5])
        raise ValueError(
            "Setup-A grouped_holdout requires a frozen split map embedded in the training tables. "
            "Missing eval_split in: "
            f"{sample}. Run build_setup_a.py, then build_split_map_setup_a.py, then build_setup_a.py again."
        )


def main() -> None:
    args = parse_args()
    models_filter = set(args.models) if args.models else None
    if args.n_permutations is not None:
        n_permutations_val = int(args.n_permutations)
        n_permutations_final = int(args.n_permutations)
    else:
        n_permutations_val = int(args.n_permutations_val)
        n_permutations_final = int(args.n_permutations_final)
    table_paths = _resolve_tables(args.data_dir, args.train_path)
    if str(args.split_mode) == "grouped_holdout":
        _require_frozen_split_map(table_paths)
    split_cfg = SplitConfig(
        split_mode=str(args.split_mode),
        site_col="site_current",
        external_sites=tuple(str(s) for s in args.external_sites),
        setup_name="setup_a_current_visit",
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
