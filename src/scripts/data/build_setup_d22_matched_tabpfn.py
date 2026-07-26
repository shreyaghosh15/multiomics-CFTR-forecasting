"""
Build matched Setup-D D2.2 TabPFN tables.

D2.2 is an isolated controlled rerun of D2. It keeps the final evaluation
partition unchanged for each split mode, but restricts the trainval patient pool
so the available training patients are balanced by site and sample type wherever
the split contains multiple training sites.

Outputs:
- data/processed/Setup-D/D2.2/tabpfn-matched/<split-mode>/train_tabpfn__<TARGET>.parquet
- data/processed/Setup-D/D2.2/tabpfn-matched/manifest.csv
- data/processed/Setup-D/D2.2/tabpfn-matched/patient_selection.csv
- data/processed/Setup-D/D2.2/tabpfn-matched/composition_report.csv
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELLING_DIR = PROJECT_ROOT / "src" / "scripts" / "modelling"
if str(MODELLING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELLING_DIR))

from train_tabpfn_regressor import ID_COL, TARGET_COL, Y_COL, _resolve_outer_split, _target_name_from_train_path  # noqa: E402


DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-D" / "tabpfn" / "tabpfn-training"
DEFAULT_OUT_BASE_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-D" / "D2.2" / "tabpfn-matched"
DEFAULT_SPLIT_MODES = [
    "grouped_holdout",
    "cohort_external_2to5",
    "site_external_others_to_gh",
    "site_external_gh_to_others",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build matched Setup-D D2.2 TabPFN training tables.")
    p.add_argument("--source-data-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    p.add_argument("--out-base-dir", type=Path, default=DEFAULT_OUT_BASE_DIR)
    p.add_argument("--targets", nargs="*", default=None, help="Optional target names, e.g. BMI FEV1pp.")
    p.add_argument("--split-modes", nargs="+", default=DEFAULT_SPLIT_MODES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-fraction", type=float, default=0.20)
    p.add_argument("--external-sites", nargs="*", default=["Giessen", "Heidelberg"])
    p.add_argument("--site-balance-n-per-site", type=int, default=12)
    p.add_argument(
        "--sample-match",
        choices=["primary", "signature", "none"],
        default="primary",
        help=(
            "primary matches by each patient's most common sample_type_mode; "
            "signature matches by the sorted set of sample_type_mode values; none ignores sample type."
        ),
    )
    p.add_argument(
        "--max-patients-per-site-sample",
        type=int,
        default=0,
        help="Optional cap per site x sample cell after balancing. 0 means use the natural minimum count.",
    )
    p.add_argument(
        "--single-site-policy",
        choices=["keep_all", "cap_per_sample"],
        default="keep_all",
        help="What to do when a split's trainval partition contains only one site.",
    )
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing D2.2 matched parquet files.")
    return p.parse_args()


def _normal_label(value: object, *, fallback: str = "unknown") -> str:
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _stable_mode(values: Iterable[object], *, fallback: str = "unknown") -> str:
    labels = pd.Series([_normal_label(v, fallback=fallback) for v in values])
    if labels.empty:
        return fallback
    counts = labels.value_counts(dropna=False)
    max_count = int(counts.max())
    tied = sorted(str(x) for x in counts.loc[counts == max_count].index)
    return tied[0] if tied else fallback


def _sample_label(group: pd.DataFrame, sample_match: str) -> str:
    if sample_match == "none" or "sample_type_mode" not in group.columns:
        return "all"
    values = [_normal_label(v) for v in group["sample_type_mode"].tolist()]
    if sample_match == "primary":
        return _stable_mode(values)
    unique = sorted(set(values))
    return "+".join(unique) if unique else "unknown"


def _patient_profiles(trainval: pd.DataFrame, *, sample_match: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for patient_id, group in trainval.groupby(ID_COL, sort=False):
        site = _stable_mode(group["site"].tolist()) if "site" in group.columns else "unknown"
        sample = _sample_label(group, sample_match)
        rows.append(
            {
                ID_COL: str(patient_id),
                "site": site,
                "sample_match_label": sample,
                "n_rows": int(len(group)),
                "n_sample_type_modes": int(group["sample_type_mode"].nunique()) if "sample_type_mode" in group.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def _rng_for(seed: int, target: str, split_mode: str) -> np.random.Generator:
    digest = hashlib.sha1(f"{seed}|{target}|{split_mode}".encode("utf-8")).hexdigest()[:8]
    return np.random.default_rng(int(seed) + int(digest, 16))


def _choose_patient_ids(
    profiles: pd.DataFrame,
    *,
    rng: np.random.Generator,
    max_patients_per_site_sample: int,
    single_site_policy: str,
) -> tuple[set[str], str]:
    if profiles.empty:
        raise ValueError("Cannot match an empty trainval profile table.")

    sites = sorted(profiles["site"].astype(str).unique())
    selected: list[str] = []

    if len(sites) == 1:
        note = "single_train_site_site_balance_not_applicable"
        for sample_label, sample_df in profiles.groupby("sample_match_label", sort=True):
            ids = sorted(sample_df[ID_COL].astype(str).tolist())
            if single_site_policy == "cap_per_sample" and int(max_patients_per_site_sample) > 0:
                keep_n = min(len(ids), int(max_patients_per_site_sample))
                ids = sorted(rng.choice(ids, size=keep_n, replace=False).tolist())
            selected.extend(ids)
        return set(selected), note

    for sample_label, sample_df in profiles.groupby("sample_match_label", sort=True):
        counts = sample_df.groupby("site")[ID_COL].nunique().reindex(sites, fill_value=0)
        if (counts <= 0).any():
            continue
        quota = int(counts.min())
        if int(max_patients_per_site_sample) > 0:
            quota = min(quota, int(max_patients_per_site_sample))
        if quota <= 0:
            continue
        for site in sites:
            ids = sorted(sample_df.loc[sample_df["site"].astype(str) == site, ID_COL].astype(str).tolist())
            chosen = sorted(rng.choice(ids, size=quota, replace=False).tolist())
            selected.extend(chosen)

    if not selected:
        counts_text = profiles.groupby(["site", "sample_match_label"])[ID_COL].nunique().to_string()
        raise ValueError(
            "No matched patients could be selected. The trainval sites have no shared sample labels.\n"
            f"Counts:\n{counts_text}"
        )
    return set(selected), "balanced_by_site_and_sample_label"


def _composition_rows(df: pd.DataFrame, *, target: str, split_mode: str, role: str) -> list[dict[str, object]]:
    group_cols = [c for c in ["site", "sample_type_mode", "cohort"] if c in df.columns]
    if not group_cols:
        return [
            {
                "target": target,
                "split_mode": split_mode,
                "role": role,
                "site": "all",
                "sample_type_mode": "all",
                "cohort": "all",
                "n_rows": int(len(df)),
                "n_patients": int(df[ID_COL].astype(str).nunique()) if ID_COL in df.columns else 0,
            }
        ]

    rows: list[dict[str, object]] = []
    grouped = df.groupby(group_cols, dropna=False, sort=True)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {
            "target": target,
            "split_mode": split_mode,
            "role": role,
            "n_rows": int(len(group)),
            "n_patients": int(group[ID_COL].astype(str).nunique()),
        }
        for col, value in zip(group_cols, keys):
            row[col] = _normal_label(value)
        rows.append(row)
    return rows


def _resolve_tables(source_data_dir: Path, targets: list[str] | None) -> list[Path]:
    tables = sorted(source_data_dir.glob("train_tabpfn__*.parquet"))
    if targets:
        wanted = {str(t) for t in targets}
        tables = [p for p in tables if _target_name_from_train_path(p) in wanted]
    if not tables:
        raise FileNotFoundError(f"No matching train_tabpfn__*.parquet files found in {source_data_dir}")
    return tables


def main() -> None:
    args = parse_args()
    tables = _resolve_tables(args.source_data_dir, args.targets)
    args.out_base_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    composition_rows: list[dict[str, object]] = []

    for train_path in tables:
        target_from_path = _target_name_from_train_path(train_path)
        df_all = pd.read_parquet(train_path).reset_index(drop=True)
        if ID_COL not in df_all.columns or Y_COL not in df_all.columns:
            raise ValueError(f"{train_path} missing required columns: {ID_COL}, {Y_COL}")
        target = (
            str(df_all[TARGET_COL].dropna().iloc[0])
            if TARGET_COL in df_all.columns and df_all[TARGET_COL].notna().any()
            else target_from_path
        )

        for split_mode in args.split_modes:
            trainval, final_eval, final_split_name = _resolve_outer_split(
                df_all,
                split_mode=str(split_mode),
                holdout_fraction=float(args.holdout_fraction),
                seed=int(args.seed),
                external_sites=[str(s) for s in args.external_sites],
                site_balance_n_per_site=int(args.site_balance_n_per_site),
            )
            profiles = _patient_profiles(trainval, sample_match=str(args.sample_match))
            rng = _rng_for(int(args.seed), target, str(split_mode))
            selected_patients, matching_note = _choose_patient_ids(
                profiles,
                rng=rng,
                max_patients_per_site_sample=int(args.max_patients_per_site_sample),
                single_site_policy=str(args.single_site_policy),
            )

            matched_trainval = trainval.loc[trainval[ID_COL].astype(str).isin(selected_patients)].copy()
            matched_df = pd.concat([matched_trainval, final_eval], ignore_index=True)

            out_dir = args.out_base_dir / str(split_mode)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / train_path.name
            if out_path.exists() and not bool(args.overwrite):
                raise FileExistsError(f"{out_path} already exists. Use --overwrite to replace D2.2 matched data.")
            matched_df.to_parquet(out_path, index=False)

            selected_profiles = profiles.loc[profiles[ID_COL].astype(str).isin(selected_patients)].copy()
            for row in selected_profiles.to_dict(orient="records"):
                row.update({"target": target, "split_mode": str(split_mode)})
                selection_rows.append(row)

            composition_rows.extend(_composition_rows(matched_trainval, target=target, split_mode=str(split_mode), role="trainval_matched"))
            composition_rows.extend(_composition_rows(final_eval, target=target, split_mode=str(split_mode), role=final_split_name))

            manifest_rows.append(
                {
                    "target": target,
                    "split_mode": str(split_mode),
                    "source_path": str(train_path),
                    "out_path": str(out_path),
                    "final_split_name": final_split_name,
                    "matching_note": matching_note,
                    "sample_match": str(args.sample_match),
                    "single_site_policy": str(args.single_site_policy),
                    "max_patients_per_site_sample": int(args.max_patients_per_site_sample),
                    "n_rows_source": int(len(df_all)),
                    "n_rows_trainval_original": int(len(trainval)),
                    "n_rows_trainval_matched": int(len(matched_trainval)),
                    "n_rows_final_eval": int(len(final_eval)),
                    "n_patients_trainval_original": int(trainval[ID_COL].astype(str).nunique()),
                    "n_patients_trainval_matched": int(matched_trainval[ID_COL].astype(str).nunique()),
                    "n_patients_final_eval": int(final_eval[ID_COL].astype(str).nunique()),
                    "n_train_sites_original": int(profiles["site"].astype(str).nunique()),
                    "n_train_sites_matched": int(selected_profiles["site"].astype(str).nunique()),
                }
            )
            print(
                "[ok] "
                f"target={target} split={split_mode} "
                f"trainval_patients={matched_trainval[ID_COL].astype(str).nunique()}/"
                f"{trainval[ID_COL].astype(str).nunique()} final_patients={final_eval[ID_COL].astype(str).nunique()} "
                f"out={out_path}",
                flush=True,
            )

    pd.DataFrame(manifest_rows).to_csv(args.out_base_dir / "manifest.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(args.out_base_dir / "patient_selection.csv", index=False)
    pd.DataFrame(composition_rows).to_csv(args.out_base_dir / "composition_report.csv", index=False)
    print(f"[done] wrote D2.2 matched data under {args.out_base_dir}", flush=True)


if __name__ == "__main__":
    main()
