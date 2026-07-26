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
    build_raw_modalities_union,
    choose_one_sample_per_patient_visit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "Setup-A"
SPLIT_COL = "eval_split"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Setup-A current-visit to next-visit training tables.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--split-map", type=Path, default=None)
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


def _build_single_snapshot_family(raw: RawModalities) -> pd.DataFrame:
    clinical_meta_cols = [
        c
        for c in [
            SAMPLE_ID_COL,
            ID_COL,
            "Cohort",
            "Site",
            "Sample_Type",
            "Sample_Type_model",
            "VisitNumber",
            "Visit",
            "Timepoint",
        ]
        if c in raw.clinical.columns
    ]
    clinical_feature_cols = [
        c
        for c in raw.clinical.columns
        if c not in set(clinical_meta_cols).union({"ParticipantID", *TARGETS})
    ]
    clinical_only = raw.clinical[clinical_meta_cols + clinical_feature_cols].copy()

    meta_feature_cols = [c for c in raw.metagenome_common_clr.columns if c.startswith("meta__clr__")]
    meta_feature_cols += [c for c in raw.metagenome_rare_hurdle.columns if c.startswith(("meta__pa__", "meta__hurdle__"))]
    meta_feature_cols += [c for c in raw.metagenome_genus_clr.columns if c.startswith("meta__genus_clr__")]
    meta_feature_cols = sorted(set(meta_feature_cols))

    common_df = raw.metagenome_common_clr[[SAMPLE_ID_COL] + [c for c in meta_feature_cols if c in raw.metagenome_common_clr.columns]].copy()
    rare_df = raw.metagenome_rare_hurdle[[SAMPLE_ID_COL] + [c for c in meta_feature_cols if c in raw.metagenome_rare_hurdle.columns]].copy()
    genus_df = raw.metagenome_genus_clr[[SAMPLE_ID_COL] + [c for c in meta_feature_cols if c in raw.metagenome_genus_clr.columns]].copy()

    clin_meta = clinical_only.merge(rare_df, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")
    clin_meta = clin_meta.merge(genus_df, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")
    clin_meta = clin_meta.merge(common_df, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")

    secr_feature_cols = [c for c in raw.secretome_9marker.columns if c.startswith("secr__")]
    if secr_feature_cols:
        clin_meta = clin_meta.merge(
            raw.secretome_9marker[[SAMPLE_ID_COL] + secr_feature_cols],
            on=SAMPLE_ID_COL,
            how="left",
            validate="one_to_one",
        )
    return clin_meta


def _build_snapshot_rows(snapshot_df: pd.DataFrame, clinical_df: pd.DataFrame, *, target: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    row_id = 1
    feature_exclude = {
        SAMPLE_ID_COL,
        ID_COL,
        "Cohort",
        "Site",
        "Sample_Type_model",
        "VisitNumber",
        "Visit",
        "Timepoint",
        *TARGETS,
    }
    feature_cols = [c for c in snapshot_df.columns if c not in feature_exclude]
    snapshot_lookup = snapshot_df.drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").set_index(SAMPLE_ID_COL, drop=False)
    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in clinical_df.columns]
    clinical_df = clinical_df.sort_values(sort_cols, na_position="last").reset_index(drop=True)

    for pid, g in clinical_df.groupby(ID_COL, sort=False):
        g = g.sort_values([c for c in ["Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in g.columns], na_position="last").reset_index(drop=True)
        if len(g) < 2:
            continue
        baseline = g.iloc[0]
        for idx in range(len(g) - 1):
            anchor = g.iloc[idx]
            nxt = g.iloc[idx + 1]
            anchor_sid = anchor.get(SAMPLE_ID_COL)
            if pd.isna(anchor_sid) or str(anchor_sid) not in snapshot_lookup.index:
                continue
            anchor_features = snapshot_lookup.loc[str(anchor_sid)]
            y_prev = pd.to_numeric(anchor.get(target), errors="coerce")
            y_next = pd.to_numeric(nxt.get(target), errors="coerce")
            if pd.isna(y_next):
                continue

            prev_days = pd.to_numeric(anchor.get("Days_RelativeTo_ETI"), errors="coerce")
            next_days = pd.to_numeric(nxt.get("Days_RelativeTo_ETI"), errors="coerce")
            horizon_days = next_days - prev_days if pd.notna(prev_days) and pd.notna(next_days) else np.nan

            record: dict[str, object] = {
                "row_id": f"setupa{row_id:06d}",
                ID_COL: pid,
                "cohort": anchor_features.get("Cohort"),
                "site_current": anchor_features.get("Site"),
                "sample_type_mode": anchor_features.get("Sample_Type_model"),
                "prev_sample_id": anchor_sid,
                "next_sample_id": nxt.get(SAMPLE_ID_COL),
                "prev_visit": anchor.get("Visit"),
                "next_visit": nxt.get("Visit"),
                "prev_days_relative_to_eti": prev_days,
                "next_days_relative_to_eti": next_days,
                "delta_days": horizon_days,
                "baseline_sample_id": baseline.get(SAMPLE_ID_COL),
                "baseline_days_relative_to_eti": pd.to_numeric(baseline.get("Days_RelativeTo_ETI"), errors="coerce"),
                "n_obs_patient": int(len(g)),
                "prev_obs_index": int(idx),
                "hist__delta_days": horizon_days,
                "hist__y_prev": y_prev,
                "y": y_next,
            }
            for col in feature_cols:
                record[col] = anchor_features.get(col)
            rows.append(record)
            row_id += 1
    return pd.DataFrame(rows)


def _load_split_map(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    split_map = pd.read_csv(path, na_values=["", " "])
    if ID_COL not in split_map.columns or SPLIT_COL not in split_map.columns:
        raise ValueError(f"split map must contain {ID_COL} and {SPLIT_COL}: {path}")
    if split_map.duplicated(subset=[ID_COL]).any():
        raise ValueError(f"split map has duplicate patients: {path}")
    return split_map[[ID_COL, SPLIT_COL]].copy()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    split_map_path = args.split_map or (out_dir / "setup_a_patient_split_map.csv")
    split_map = _load_split_map(split_map_path)

    raw = build_raw_modalities_union(include_2to5=bool(args.include_2to5))
    clinical_selected = choose_one_sample_per_patient_visit(raw.clinical)
    selected_ids = set(clinical_selected[SAMPLE_ID_COL].astype(str))
    raw_selected = _filter_modalities_to_selected(raw, selected_ids)

    snapshot_family = _build_single_snapshot_family(raw_selected)
    target_cols = [t for t in args.targets if t in TARGETS and t in raw_selected.clinical.columns]

    qc_rows: list[dict[str, object]] = [
        {"scope": "__all__", "metric": "n_patients_total", "value": int(clinical_selected[ID_COL].nunique())},
        {"scope": "__all__", "metric": "n_rows_selected", "value": int(len(clinical_selected))},
        {"scope": "__all__", "metric": "n_rows_with_metagenome", "value": int(len(snapshot_family))},
        {
            "scope": "__all__",
            "metric": "n_rows_with_secretome_panel",
            "value": int(pd.to_numeric(snapshot_family.get("secr__panel_available"), errors="coerce").fillna(0).gt(0).sum())
            if "secr__panel_available" in snapshot_family.columns
            else 0,
        },
    ]

    produced: list[str] = []
    for target in target_cols:
        out = _build_snapshot_rows(snapshot_family, raw_selected.clinical, target=target)
        if out.empty:
            continue
        if split_map is not None:
            out = out.merge(split_map, on=ID_COL, how="left", validate="many_to_one")
        out_path = out_dir / f"train_setup_a__{target}.parquet"
        out.to_parquet(out_path, index=False)
        produced.append(target)
        qc_rows.extend(
            [
                {"scope": target, "metric": "rows_final", "value": int(len(out))},
                {"scope": target, "metric": "patients_final", "value": int(out[ID_COL].nunique())},
                {
                    "scope": target,
                    "metric": "rows_with_secretome_panel",
                    "value": int(pd.to_numeric(out.get("secr__panel_available"), errors="coerce").fillna(0).gt(0).sum())
                    if "secr__panel_available" in out.columns
                    else 0,
                },
                {
                    "scope": target,
                    "metric": "trainval_rows",
                    "value": int((out[SPLIT_COL] == "trainval").sum()) if SPLIT_COL in out.columns else np.nan,
                },
                {
                    "scope": target,
                    "metric": "holdout_rows",
                    "value": int((out[SPLIT_COL] == "holdout").sum()) if SPLIT_COL in out.columns else np.nan,
                },
                {"scope": target, "metric": "n_features_total", "value": int(len([c for c in out.columns if c not in {ID_COL, "row_id", "y"}]))},
            ]
        )

    if not produced:
        raise ValueError("No Setup-A training tables were produced.")

    pd.DataFrame(qc_rows).to_csv(out_dir / "setup_a_qc_report.csv", index=False)
    raw.metagenome_taxa_summary.to_csv(out_dir / "metagenome_taxa_union_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(out_dir / "metagenome_genus_union_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(out_dir / "secretome_detection_summary.csv", index=False)
    clinical_selected.to_parquet(out_dir / "clinical_selected_samplewise.parquet", index=False)

    print(f"[ok] wrote Setup-A training tables to {out_dir}")
    if split_map is not None:
        print(f"[ok] embedded split map from {split_map_path}")
    print(f"Produced targets: {produced}")


if __name__ == "__main__":
    main()
