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
    merge_targets_into_families,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NON_FEATURE_COLS = {
    SAMPLE_ID_COL,
    ID_COL,
    "ParticipantID",
    "VisitNumber",
    "Visit",
    "Timepoint",
    *TARGETS,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Setup-A-Raw-History training tables.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "Setup-A" / "Raw-History",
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


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def _history_design(
    family_df: pd.DataFrame,
    *,
    task: str,
    max_lag: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    row_id = 1
    feat_cols = _feature_cols(family_df)

    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in family_df.columns]
    family_df = family_df.sort_values(sort_cols, na_position="last").reset_index(drop=True)

    for pid, g in family_df.groupby(ID_COL, sort=False):
        g = g.sort_values([c for c in ["Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in g.columns], na_position="last").reset_index(drop=True)
        for idx in range(len(g)):
            if task == "future" and idx + 1 >= len(g):
                continue
            anchor = g.iloc[idx]
            target_row = g.iloc[idx] if task == "present" else g.iloc[idx + 1]

            record: dict[str, object] = {
                "row_id": row_id,
                "task": task,
                "feature_family": "",
                ID_COL: pid,
                "cohort": anchor.get("Cohort"),
                "site": anchor.get("Site"),
                "sample_type_current": anchor.get("Sample_Type_model"),
                "sample_id_current": anchor.get(SAMPLE_ID_COL),
                "sample_id_target": target_row.get(SAMPLE_ID_COL),
                "visit_current": anchor.get("Visit"),
                "visit_number_current": anchor.get("VisitNumber"),
                "timepoint_current": anchor.get("Timepoint"),
                "time__days_since_eti_current": anchor.get("Days_RelativeTo_ETI"),
                "history_n_visits": int(idx + 1),
            }
            if task == "future":
                record["visit_target"] = target_row.get("Visit")
                record["visit_number_target"] = target_row.get("VisitNumber")
                record["timepoint_target"] = target_row.get("Timepoint")
                record["time__days_since_eti_target"] = target_row.get("Days_RelativeTo_ETI")
                record["horizon_visit_gap"] = float(pd.to_numeric(target_row.get("VisitNumber"), errors="coerce") - pd.to_numeric(anchor.get("VisitNumber"), errors="coerce"))
                record["horizon_days"] = float(pd.to_numeric(target_row.get("Days_RelativeTo_ETI"), errors="coerce") - pd.to_numeric(anchor.get("Days_RelativeTo_ETI"), errors="coerce"))
            else:
                record["visit_target"] = target_row.get("Visit")
                record["visit_number_target"] = target_row.get("VisitNumber")
                record["timepoint_target"] = target_row.get("Timepoint")
                record["time__days_since_eti_target"] = target_row.get("Days_RelativeTo_ETI")
                record["horizon_visit_gap"] = 0.0
                record["horizon_days"] = 0.0

            history = g.iloc[: idx + 1].reset_index(drop=True)
            for lag in range(max_lag + 1):
                hist_idx = idx - lag
                for col in feat_cols:
                    out_col = f"lag{lag}__{col}"
                    record[out_col] = history.iloc[hist_idx][col] if hist_idx >= 0 else np.nan

            rows.append(record)
            row_id += 1
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    train_dir = out_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)

    raw = build_raw_modalities(include_2to5=bool(args.include_2to5))
    clinical_selected = choose_one_sample_per_patient_visit(raw.clinical)
    selected_ids = set(clinical_selected[SAMPLE_ID_COL].astype(str))
    raw_selected = _filter_modalities_to_selected(raw, selected_ids)
    families = merge_targets_into_families(make_family_tables(raw_selected), raw_selected.clinical)

    max_visit_number = pd.to_numeric(clinical_selected.get("VisitNumber"), errors="coerce").dropna()
    max_lag = max(0, int(max_visit_number.max()) - 1) if not max_visit_number.empty else 0

    qc_rows: list[dict[str, object]] = [
        {"scope": "__all__", "metric": "n_patients_total", "value": int(clinical_selected[ID_COL].nunique())},
        {"scope": "__all__", "metric": "n_rows_selected", "value": int(len(clinical_selected))},
        {"scope": "__all__", "metric": "max_lag", "value": int(max_lag)},
    ]

    for family, df in families.items():
        target_maps = {
            target: (
                df[[SAMPLE_ID_COL, target]]
                .rename(columns={SAMPLE_ID_COL: "sample_id_target", target: "y"})
                .dropna(subset=["y"])
                .drop_duplicates(subset=["sample_id_target"])
            )
            for target in [t for t in args.targets if t in TARGETS and t in df.columns]
        }
        for task in ["present", "future"]:
            design = _history_design(df, task=task, max_lag=max_lag)
            if design.empty:
                continue
            for target, target_map in target_maps.items():
                out = design.merge(target_map, on="sample_id_target", how="inner", validate="many_to_one")
                if out.empty:
                    continue
                out.insert(3, "target", target)
                out["feature_family"] = family
                out_name = f"train_raw_history__{task}__{target}__{family}.parquet"
                out.to_parquet(train_dir / out_name, index=False)
                qc_rows.append({"scope": f"{family}__{task}__{target}", "metric": "n_rows", "value": int(len(out))})
                qc_rows.append({"scope": f"{family}__{task}__{target}", "metric": "n_features", "value": int(out.shape[1] - 16)})

    pd.DataFrame(qc_rows).to_csv(out_dir / "raw_history_qc_report.csv", index=False)
    raw.metagenome_taxa_summary.to_csv(out_dir / "metagenome_taxa_prevalence_summary.csv", index=False)
    raw.metagenome_genus_summary.to_csv(out_dir / "metagenome_genus_prevalence_summary.csv", index=False)
    raw.secretome_detection_summary.to_csv(out_dir / "secretome_detection_summary.csv", index=False)
    clinical_selected.to_parquet(out_dir / "clinical_selected_samplewise.parquet", index=False)

    print(f"[ok] wrote raw-history tables to {train_dir}")


if __name__ == "__main__":
    main()
