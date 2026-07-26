from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from setup_a_common import (
    ID_COL,
    SAMPLE_ID_COL,
    TARGETS,
    RawModalities,
    build_raw_modalities,
    choose_one_sample_per_patient_visit,
    make_family_tables,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Setup-A-Legacy-Delta training tables.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-A" / "Legacy-Delta",
    )
    p.add_argument("--include-2to5", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--targets", nargs="*", default=TARGETS)
    return p.parse_args()


def _filter_modalities_to_selected(raw: RawModalities, selected_ids: set[str]) -> RawModalities:
    def _keep(df: pd.DataFrame) -> pd.DataFrame:
        return df[df[SAMPLE_ID_COL].astype(str).isin(selected_ids)].copy()

    return RawModalities(
        clinical=_keep(raw.clinical),
        metagenome_common_clr=_keep(raw.metagenome_common_clr),
        metagenome_rare_hurdle=_keep(raw.metagenome_rare_hurdle),
        metagenome_genus_clr=_keep(raw.metagenome_genus_clr),
        secretome_9marker=_keep(raw.secretome_9marker),
        metagenome_taxa_summary=raw.metagenome_taxa_summary.copy(),
        metagenome_genus_summary=raw.metagenome_genus_summary.copy(),
        secretome_detection_summary=raw.secretome_detection_summary.copy(),
    )


def _wide_targets(clinical_selected: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    keep = [ID_COL, "Visit"] + [t for t in targets if t in clinical_selected.columns]
    df = clinical_selected[keep].copy()
    wide_blocks: list[pd.DataFrame] = []
    for target in targets:
        tmp = df[[ID_COL, "Visit", target]].copy()
        w = tmp.pivot(index=ID_COL, columns="Visit", values=target)
        w = w.reindex(columns=["V1", "V2", "V3", "V4", "V5"])
        w.columns = [f"{v}_{target}" for v in w.columns]
        v1 = w[f"V1_{target}"]
        for visit in ["V2", "V3", "V4", "V5"]:
            w[f"d{visit}_{target}"] = w[f"{visit}_{target}"] - v1
        wide_blocks.append(w)
    return pd.concat(wide_blocks, axis=1).reset_index()


def _build_v1_family_tables(families: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for family, df in families.items():
        v1 = df[df["Visit"].astype(str) == "V1"].copy()
        if v1.empty:
            continue
        if v1.duplicated(subset=[ID_COL]).any():
            raise ValueError(f"Duplicate V1 patient rows in family '{family}'.")
        out[family] = v1
    return out


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    train_dir = out_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)

    raw = build_raw_modalities(include_2to5=bool(args.include_2to5))
    clinical_selected = choose_one_sample_per_patient_visit(raw.clinical)
    selected_ids = set(clinical_selected[SAMPLE_ID_COL].astype(str))
    raw_selected = _filter_modalities_to_selected(raw, selected_ids)

    families = make_family_tables(raw_selected)
    family_v1 = _build_v1_family_tables(families)

    targets = [t for t in args.targets if t in TARGETS]
    wide = _wide_targets(clinical_selected, targets)

    qc_rows: list[dict[str, object]] = [
        {"scope": "__all__", "metric": "n_patients_total", "value": int(clinical_selected[ID_COL].nunique())},
        {"scope": "__all__", "metric": "n_rows_selected", "value": int(len(clinical_selected))},
    ]

    for family, df in family_v1.items():
        qc_rows.append({"scope": family, "metric": "n_patients_v1", "value": int(df[ID_COL].nunique())})
        qc_rows.append({"scope": family, "metric": "n_features_v1", "value": int(df.shape[1] - 5)})

    for target in targets:
        wide_target = wide.dropna(subset=[f"V1_{target}"]).copy()
        for visit in ["V2", "V3", "V4", "V5"]:
            y_col = f"d{visit}_{target}"
            if y_col not in wide_target.columns:
                continue
            y_df = wide_target[[ID_COL, y_col]].rename(columns={y_col: "y"}).dropna(subset=["y"])
            if y_df.empty:
                continue
            for family, x_df in family_v1.items():
                df = y_df.merge(x_df, on=ID_COL, how="inner")
                if df.empty:
                    continue
                df.insert(0, "task", "legacy_delta")
                df.insert(1, "feature_family", family)
                df.insert(2, "target", target)
                df.insert(3, "horizon", visit)
                out_name = f"train_legacy_delta__{target}__{visit}__{family}.parquet"
                df.to_parquet(train_dir / out_name, index=False)
                qc_rows.append({"scope": f"{family}__{target}__{visit}", "metric": "n_rows", "value": int(len(df))})

    pd.DataFrame(qc_rows).to_csv(out_dir / "legacy_delta_qc_report.csv", index=False)
    raw.metagenome_taxa_summary.to_csv(out_dir / "metagenome_taxa_prevalence_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(out_dir / "metagenome_genus_prevalence_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(out_dir / "secretome_detection_summary.csv", index=False)
    clinical_selected.to_parquet(out_dir / "clinical_selected_samplewise.parquet", index=False)

    print(f"[ok] wrote legacy delta tables to {train_dir}")


if __name__ == "__main__":
    main()
