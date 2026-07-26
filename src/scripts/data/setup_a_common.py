from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"

CLINICAL_COMMON_OLDER = INTERIM_ROOT / "clinical" / "cf_clinical_commoncols.csv"
CLINICAL_COMMON_2TO5 = INTERIM_ROOT / "clinical" / "cf_2to5_clinical_commoncols.csv"

MG_REL_OLDER = INTERIM_ROOT / "microbiome" / "cf_mg_wide_rel.csv"
MG_REL_2TO5 = INTERIM_ROOT / "microbiome" / "cf_2to5_mg_wide_rel.csv"
MG_COUNTS_OLDER = INTERIM_ROOT / "microbiome" / "cf_mg_wide_counts.csv"
MG_COUNTS_2TO5 = INTERIM_ROOT / "microbiome" / "cf_2to5_mg_wide_counts.csv"

SECR_OBS = INTERIM_ROOT / "secretomics" / "secretome_log2_observed.csv"
SECR_PSEUDOCOUNTS = INTERIM_ROOT / "secretomics" / "marker_pseudocounts.csv"

SAMPLE_ID_COL = "Sample_ID"
ID_COL = "Pseudonym"
VISIT_COL = "Visit"
TARGETS = ["FEV1pp", "MEF25", "SweatCl", "LCI", "BMI"]
COMMON_PREVALENCE_THRESHOLD = 0.10
RARE_MIN_PATIENTS = 2
SECRETOME_DETECTION_THRESHOLD = 0.60

SECRETOME_MARKER_MAP = {
    "Calc_ConcNaNo_G_CSF": "G_CSF",
    "Calc_ConcNaNo_GM_CSF": "GM_CSF",
    "Calc_ConcNaNo_IL_10": "IL_10",
    "Calc_ConcNaNo_IL_13": "IL_13",
    "Calc_ConcNaNo_IL_17": "IL_17",
    "Calc_ConcNaNo_IL_1beta": "IL_1beta",
    "Calc_ConcNaNo_IL_1ß": "IL_1beta",
    "Calc_ConcNaNo_IL_4": "IL_4",
    "Calc_ConcNaNo_IL_6": "IL_6",
    "Calc_ConcNaNo_IL_8": "IL_8",
    "Calc_ConcNaNo_MCP_1": "MCP_1",
}


@dataclass(frozen=True)
class RawModalities:
    clinical: pd.DataFrame
    metagenome_common_clr: pd.DataFrame
    metagenome_rare_hurdle: pd.DataFrame
    metagenome_genus_clr: pd.DataFrame
    secretome_9marker: pd.DataFrame
    metagenome_taxa_summary: pd.DataFrame
    metagenome_genus_summary: pd.DataFrame
    secretome_detection_summary: pd.DataFrame


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _read_wide_csv(path: Path, label: str) -> pd.DataFrame:
    _require_exists(path, label)
    df = pd.read_csv(path, na_values=["", " "])
    if SAMPLE_ID_COL not in df.columns:
        first_col = str(df.columns[0])
        if first_col.lower().startswith("unnamed"):
            df = df.rename(columns={first_col: SAMPLE_ID_COL})
    if SAMPLE_ID_COL not in df.columns:
        raise ValueError(f"{label} missing {SAMPLE_ID_COL}")
    df[SAMPLE_ID_COL] = df[SAMPLE_ID_COL].astype(str).str.strip()
    return df


def _read_clinical(path: Path, label: str) -> pd.DataFrame:
    _require_exists(path, label)
    df = pd.read_csv(path, na_values=["", " "])
    if SAMPLE_ID_COL not in df.columns or ID_COL not in df.columns or VISIT_COL not in df.columns:
        raise ValueError(f"{label} missing one of required columns: {SAMPLE_ID_COL}, {ID_COL}, {VISIT_COL}")
    df[SAMPLE_ID_COL] = df[SAMPLE_ID_COL].astype(str).str.strip()
    df[ID_COL] = df[ID_COL].astype(str).str.strip()
    if "Site" not in df.columns:
        df["Site"] = np.nan
    if "Sample_Type_model" not in df.columns:
        if "Sample_Type" in df.columns:
            df["Sample_Type_model"] = df["Sample_Type"]
        else:
            df["Sample_Type_model"] = np.nan
    df["VisitNumber"] = pd.to_numeric(df.get("VisitNumber"), errors="coerce")
    df["Days_RelativeTo_ETI"] = pd.to_numeric(df.get("Days_RelativeTo_ETI"), errors="coerce")
    return df


def _normalize_secretome_stem(value: object) -> str:
    text = str(value).strip()
    text = text.replace("IL_1ß", "IL_1beta").replace("IL_1β", "IL_1beta").replace("�", "beta")
    if text.endswith("_log2"):
        text = text[:-5]
    return text


def extract_visit_from_sample_id(sample_id: object) -> str | None:
    if pd.isna(sample_id):
        return None
    match = re.search(r"(V[1-5])", str(sample_id), re.IGNORECASE)
    return match.group(1).upper() if match else None


def extract_visit_number(sample_id: object) -> float:
    visit = extract_visit_from_sample_id(sample_id)
    if visit is None:
        return np.nan
    return float(int(visit[1:]))


def extract_genus(taxon: str) -> str:
    match = re.search(r"_(?P<genus>[A-Z][a-z]+)_[a-z]+", str(taxon))
    if match:
        return match.group("genus")
    fallback = re.search(r"(?P<genus>[A-Z][a-z]+)", str(taxon))
    return fallback.group("genus") if fallback else "Unknown"


def sample_priority(sample_type: object, sample_id: object) -> int:
    text = str(sample_type).strip().lower() if pd.notna(sample_type) else ""
    sid = str(sample_id).strip().upper() if pd.notna(sample_id) else ""
    if "sputum" in text or sid.endswith("_SP"):
        return 0
    if "ra" == text or "rachen" in text or "cough swab" in text or "throat" in text or sid.endswith("_TS"):
        return 1
    if "nasal" in text or "lavage" in text:
        return 2
    return 3


def choose_one_sample_per_patient_visit(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if SAMPLE_ID_COL not in df.columns or ID_COL not in df.columns or VISIT_COL not in df.columns:
        raise ValueError("choose_one_sample_per_patient_visit requires Sample_ID, Pseudonym, and Visit columns.")
    work = df.copy()
    work["_prio"] = [
        sample_priority(sample_type, sample_id)
        for sample_type, sample_id in zip(work.get("Sample_Type_model", pd.Series(index=work.index)), work[SAMPLE_ID_COL])
    ]
    return (
        work.sort_values([ID_COL, VISIT_COL, "_prio", SAMPLE_ID_COL], na_position="last")
        .drop_duplicates(subset=[ID_COL, VISIT_COL], keep="first")
        .drop(columns="_prio")
        .reset_index(drop=True)
    )


def row_normalize(df_vals: pd.DataFrame) -> pd.DataFrame:
    sums = df_vals.sum(axis=1)
    return df_vals.div(sums.replace(0, np.nan), axis=0).fillna(0.0)


def clr_transform(df_rel: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    if df_rel.empty:
        return df_rel.copy()
    x = df_rel.astype(float).to_numpy()
    x = np.clip(x, eps, None)
    gm = np.exp(np.mean(np.log(x), axis=1, keepdims=True))
    clr = np.log(x / gm)
    return pd.DataFrame(clr, index=df_rel.index, columns=df_rel.columns)


def load_clinical_all(*, include_2to5: bool = True) -> pd.DataFrame:
    frames = [_read_clinical(CLINICAL_COMMON_OLDER, "cf_clinical_commoncols")]
    if include_2to5 and CLINICAL_COMMON_2TO5.exists():
        frames.append(_read_clinical(CLINICAL_COMMON_2TO5, "cf_2to5_clinical_commoncols"))
    clinical = pd.concat(frames, ignore_index=True, sort=False)
    clinical = clinical.drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").reset_index(drop=True)
    sort_cols = [c for c in [ID_COL, "Days_RelativeTo_ETI", "VisitNumber", SAMPLE_ID_COL] if c in clinical.columns]
    return clinical.sort_values(sort_cols, na_position="last").reset_index(drop=True)


def _merge_metagenome_tables(*, include_2to5: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rel_frames = [_read_wide_csv(MG_REL_OLDER, "cf_mg_wide_rel")]
    count_frames = [_read_wide_csv(MG_COUNTS_OLDER, "cf_mg_wide_counts")]
    if include_2to5 and MG_REL_2TO5.exists() and MG_COUNTS_2TO5.exists():
        rel_frames.append(_read_wide_csv(MG_REL_2TO5, "cf_2to5_mg_wide_rel"))
        count_frames.append(_read_wide_csv(MG_COUNTS_2TO5, "cf_2to5_mg_wide_counts"))
    rel = pd.concat(rel_frames, ignore_index=True, sort=False).drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").fillna(0.0)
    counts = pd.concat(count_frames, ignore_index=True, sort=False).drop_duplicates(subset=[SAMPLE_ID_COL], keep="first").fillna(0.0)
    return rel, counts


def build_raw_modalities(*, include_2to5: bool = True) -> RawModalities:
    clinical = load_clinical_all(include_2to5=include_2to5)
    clinical_base = clinical[
        [
            c
            for c in [
                SAMPLE_ID_COL,
                ID_COL,
                "ParticipantID",
                "Cohort",
                "Site",
                "Sample_Type",
                "Sample_Type_model",
                "VisitNumber",
                VISIT_COL,
                "Timepoint",
                "Age",
                "Sex",
                "Days_RelativeTo_ETI",
                *TARGETS,
            ]
            if c in clinical.columns
        ]
    ].copy()

    rel, counts = _merge_metagenome_tables(include_2to5=include_2to5)
    rel_taxa_cols = [c for c in rel.columns if c != SAMPLE_ID_COL]
    count_taxa_cols = [c for c in counts.columns if c != SAMPLE_ID_COL]
    if set(rel_taxa_cols) != set(count_taxa_cols):
        raise ValueError("Metagenome counts/rel columns do not match.")

    mg_rel_aligned = clinical_base.merge(rel, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")
    mg_counts_aligned = clinical_base[[SAMPLE_ID_COL]].merge(counts, on=SAMPLE_ID_COL, how="inner", validate="one_to_one")

    rel_taxa = mg_rel_aligned[rel_taxa_cols].astype(float)
    patient_nonzero = (rel_taxa.groupby(mg_rel_aligned[ID_COL]).max() > 0)
    prevalence_summary = pd.DataFrame(
        {
            "taxon": rel_taxa_cols,
            "patient_prevalence": patient_nonzero.mean(axis=0).to_numpy(float),
            "patient_nonzero_count": patient_nonzero.sum(axis=0).to_numpy(int),
        }
    )
    prevalence_summary["keep_common_clr"] = prevalence_summary["patient_prevalence"].ge(COMMON_PREVALENCE_THRESHOLD)
    prevalence_summary["keep_rare_hurdle"] = (
        prevalence_summary["patient_prevalence"].gt(0)
        & prevalence_summary["patient_prevalence"].lt(COMMON_PREVALENCE_THRESHOLD)
        & prevalence_summary["patient_nonzero_count"].ge(RARE_MIN_PATIENTS)
    )
    common_taxa = prevalence_summary.loc[prevalence_summary["keep_common_clr"], "taxon"].tolist()
    rare_taxa = prevalence_summary.loc[prevalence_summary["keep_rare_hurdle"], "taxon"].tolist()

    mg_meta_cols = [c for c in clinical_base.columns if c not in TARGETS]
    mg_meta_aligned = mg_rel_aligned[mg_meta_cols].copy()
    clr_all = clr_transform(rel_taxa)

    common_blocks: dict[str, np.ndarray] = {}
    for taxon in common_taxa:
        common_blocks[f"meta__clr__{taxon}"] = clr_all[taxon].to_numpy(float)
    metagenome_common_clr = pd.concat(
        [mg_meta_aligned.copy(), pd.DataFrame(common_blocks, index=mg_meta_aligned.index)],
        axis=1,
    )

    rare_blocks: dict[str, np.ndarray] = {}
    for taxon in rare_taxa:
        vals = rel_taxa[taxon]
        rare_blocks[f"meta__pa__{taxon}"] = (vals > 0).astype(float).to_numpy()
        hurdle = pd.Series(np.nan, index=vals.index, dtype=float)
        positive_mask = vals > 0
        hurdle.loc[positive_mask] = np.log10(vals.loc[positive_mask])
        rare_blocks[f"meta__hurdle__{taxon}"] = hurdle.to_numpy(float)
    metagenome_rare_hurdle = pd.concat(
        [mg_meta_aligned.copy(), pd.DataFrame(rare_blocks, index=mg_meta_aligned.index)],
        axis=1,
    )

    sample_genus = rel_taxa.copy()
    sample_genus.columns = [extract_genus(c) for c in rel_taxa_cols]
    sample_genus = sample_genus.T.groupby(level=0).sum().T
    patient_genus_nonzero = (sample_genus.groupby(mg_rel_aligned[ID_COL]).max() > 0)
    genus_prevalence = patient_genus_nonzero.mean(axis=0)
    keep_genera = genus_prevalence.loc[genus_prevalence.ge(COMMON_PREVALENCE_THRESHOLD)].index.tolist()
    genus_rel = row_normalize(sample_genus[keep_genera]) if keep_genera else pd.DataFrame(index=sample_genus.index)
    genus_clr = clr_transform(genus_rel) if keep_genera else pd.DataFrame(index=sample_genus.index)

    genus_blocks = {
        f"meta__genus_clr__{genus}": genus_clr[genus].to_numpy(float)
        for genus in keep_genera
    }
    metagenome_genus_clr = pd.concat(
        [mg_meta_aligned.copy(), pd.DataFrame(genus_blocks, index=mg_meta_aligned.index)],
        axis=1,
    )

    genus_summary = pd.DataFrame(
        {
            "genus": keep_genera,
            "patient_prevalence": genus_prevalence.reindex(keep_genera).to_numpy(float),
        }
    )

    _require_exists(SECR_OBS, "secretome_log2_observed")
    secretome_obs = pd.read_csv(SECR_OBS, na_values=["", " "])
    if SAMPLE_ID_COL not in secretome_obs.columns:
        raise ValueError("secretome_log2_observed missing Sample_ID")
    secretome_obs[SAMPLE_ID_COL] = secretome_obs[SAMPLE_ID_COL].astype(str).str.strip()

    secretome_meta = clinical_base[clinical_base["Cohort"].astype(str) != "CF_2to5"][mg_meta_cols].copy()
    rename_obs = {c: _normalize_secretome_stem(c) + "_log2" for c in secretome_obs.columns if c.endswith("_log2")}
    secretome_obs = secretome_obs.rename(columns=rename_obs)

    pseudocounts: dict[str, float] = {}
    if SECR_PSEUDOCOUNTS.exists():
        pseudo = pd.read_csv(SECR_PSEUDOCOUNTS, na_values=["", " "])
        if {"marker", "pseudocount"}.issubset(pseudo.columns):
            pseudo["marker"] = pseudo["marker"].map(_normalize_secretome_stem)
            pseudocounts = {
                str(marker): float(value)
                for marker, value in zip(pseudo["marker"], pseudo["pseudocount"])
                if pd.notna(marker) and pd.notna(value)
            }

    secretome_keep_cols = [SAMPLE_ID_COL] + [c for c in secretome_obs.columns if c.endswith("_log2")]
    secretome_raw = secretome_meta.merge(secretome_obs[secretome_keep_cols], on=SAMPLE_ID_COL, how="left", validate="one_to_one")
    secretome_raw["panel_available"] = secretome_raw[SAMPLE_ID_COL].isin(secretome_obs[SAMPLE_ID_COL]).astype(float)

    marker_stems = [stem for stem in SECRETOME_MARKER_MAP if f"{stem}_log2" in secretome_raw.columns]
    measured_panel = secretome_raw.loc[secretome_raw["panel_available"].fillna(0).astype(bool)].copy()
    det_rows: list[dict[str, object]] = []
    for marker_stem in marker_stems:
        vals = pd.to_numeric(measured_panel[f"{marker_stem}_log2"], errors="coerce")
        measured = len(measured_panel)
        detected = vals.notna().sum()
        det_rows.append(
            {
                "marker": marker_stem,
                "friendly_name": SECRETOME_MARKER_MAP[marker_stem],
                "measured": int(measured),
                "detected_gt0": int(detected),
                "det_rate": float(detected / max(measured, 1)),
            }
        )
    if det_rows:
        secretome_detection = pd.DataFrame(det_rows).sort_values(["det_rate", "marker"], ascending=[False, True])
    else:
        secretome_detection = pd.DataFrame(columns=["marker", "friendly_name", "measured", "detected_gt0", "det_rate"])
    keep_markers = secretome_detection.loc[secretome_detection["det_rate"].ge(SECRETOME_DETECTION_THRESHOLD), "marker"].tolist()

    secretome_9marker = secretome_meta.merge(
        secretome_raw[[SAMPLE_ID_COL, "panel_available"] + [f"{marker}_log2" for marker in keep_markers]],
        on=SAMPLE_ID_COL,
        how="left",
    )
    panel_available = pd.to_numeric(secretome_9marker["panel_available"], errors="coerce").fillna(0)
    for marker in keep_markers:
        friendly = SECRETOME_MARKER_MAP[marker]
        log2_col = f"{marker}_log2"
        vals_log2 = pd.to_numeric(secretome_9marker[log2_col], errors="coerce")
        pseudocount = float(pseudocounts.get(marker, 0.0))
        raw_vals = np.where(vals_log2.notna(), np.maximum(np.power(2.0, vals_log2) - pseudocount, 0.0), np.nan)
        secretome_9marker[f"secr__raw__{friendly}"] = raw_vals
        secretome_9marker[f"secr__detected__{friendly}"] = np.where(panel_available > 0, vals_log2.notna().astype(float), np.nan)
        secretome_9marker[f"secr__log2__{friendly}"] = vals_log2
    secretome_9marker = secretome_9marker.drop(columns=[f"{marker}_log2" for marker in keep_markers], errors="ignore")
    secretome_9marker = secretome_9marker.rename(columns={"panel_available": "secr__panel_available"})

    return RawModalities(
        clinical=clinical_base,
        metagenome_common_clr=metagenome_common_clr,
        metagenome_rare_hurdle=metagenome_rare_hurdle,
        metagenome_genus_clr=metagenome_genus_clr,
        secretome_9marker=secretome_9marker,
        metagenome_taxa_summary=prevalence_summary,
        metagenome_genus_summary=genus_summary,
        secretome_detection_summary=secretome_detection,
    )


def _cohortwise_union_lists(
    values: pd.DataFrame,
    *,
    cohorts: pd.Series,
    patients: pd.Series,
) -> tuple[list[str], list[str], pd.DataFrame]:
    common_union: set[str] = set()
    rare_union: set[str] = set()
    rows: list[dict[str, object]] = []

    cohort_series = cohorts.astype(str).reset_index(drop=True)
    patient_series = patients.astype(str).reset_index(drop=True)
    values = values.reset_index(drop=True)

    for cohort in sorted(cohort_series.dropna().unique()):
        mask = cohort_series == str(cohort)
        sub_vals = values.loc[mask].reset_index(drop=True)
        sub_patients = patient_series.loc[mask].reset_index(drop=True)
        if sub_vals.empty:
            continue
        patient_nonzero = (sub_vals.groupby(sub_patients).max() > 0)
        prevalence = patient_nonzero.mean(axis=0)
        patient_nonzero_count = patient_nonzero.sum(axis=0)

        keep_common = prevalence.ge(COMMON_PREVALENCE_THRESHOLD)
        keep_rare = prevalence.gt(0) & prevalence.lt(COMMON_PREVALENCE_THRESHOLD) & patient_nonzero_count.ge(RARE_MIN_PATIENTS)
        common_union.update(prevalence.index[keep_common].tolist())
        rare_union.update(prevalence.index[keep_rare].tolist())

        for feature in sub_vals.columns:
            rows.append(
                {
                    "cohort": cohort,
                    "feature": feature,
                    "patient_prevalence": float(prevalence.get(feature, np.nan)),
                    "patient_nonzero_count": int(patient_nonzero_count.get(feature, 0)),
                    "keep_common_cohort": bool(keep_common.get(feature, False)),
                    "keep_rare_cohort": bool(keep_rare.get(feature, False)),
                }
            )

    common_list = sorted(common_union)
    rare_list = sorted([f for f in rare_union if f not in common_union])
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["keep_common_union"] = summary["feature"].isin(common_list)
        summary["keep_rare_union"] = summary["feature"].isin(rare_list)
    return common_list, rare_list, summary


def build_raw_modalities_union(*, include_2to5: bool = True) -> RawModalities:
    base_raw = build_raw_modalities(include_2to5=include_2to5)
    clinical_base = base_raw.clinical.copy()

    rel, _counts = _merge_metagenome_tables(include_2to5=include_2to5)
    taxa_cols = [c for c in rel.columns if c != SAMPLE_ID_COL]
    mg_aligned = clinical_base.merge(rel[[SAMPLE_ID_COL] + taxa_cols], on=SAMPLE_ID_COL, how="inner", validate="one_to_one")
    rel_taxa = mg_aligned[taxa_cols].astype(float).fillna(0.0)

    common_taxa, rare_taxa, taxa_summary = _cohortwise_union_lists(
        rel_taxa,
        cohorts=mg_aligned["Cohort"],
        patients=mg_aligned[ID_COL],
    )

    mg_meta_cols = [c for c in clinical_base.columns if c not in TARGETS]
    mg_meta = mg_aligned[mg_meta_cols].copy()
    clr_all = clr_transform(rel_taxa)

    common_blocks = {
        f"meta__clr__{taxon}": clr_all[taxon].to_numpy(float)
        for taxon in common_taxa
        if taxon in clr_all.columns
    }
    metagenome_common_clr = pd.concat([mg_meta.copy(), pd.DataFrame(common_blocks, index=mg_meta.index)], axis=1)

    rare_blocks: dict[str, np.ndarray] = {}
    for taxon in rare_taxa:
        if taxon not in rel_taxa.columns:
            continue
        vals = rel_taxa[taxon]
        rare_blocks[f"meta__pa__{taxon}"] = (vals > 0).astype(float).to_numpy()
        hurdle = pd.Series(np.nan, index=vals.index, dtype=float)
        positive = vals > 0
        hurdle.loc[positive] = np.log10(vals.loc[positive])
        rare_blocks[f"meta__hurdle__{taxon}"] = hurdle.to_numpy(float)
    metagenome_rare_hurdle = pd.concat([mg_meta.copy(), pd.DataFrame(rare_blocks, index=mg_meta.index)], axis=1)

    sample_genus = rel_taxa.copy()
    sample_genus.columns = [extract_genus(c) for c in taxa_cols]
    sample_genus = sample_genus.T.groupby(level=0).sum().T
    keep_genera, _unused_rare_genera, genus_summary = _cohortwise_union_lists(
        sample_genus,
        cohorts=mg_aligned["Cohort"],
        patients=mg_aligned[ID_COL],
    )
    genus_rel = row_normalize(sample_genus[keep_genera]) if keep_genera else pd.DataFrame(index=sample_genus.index)
    genus_clr = clr_transform(genus_rel) if keep_genera else pd.DataFrame(index=sample_genus.index)
    genus_blocks = {
        f"meta__genus_clr__{genus}": genus_clr[genus].to_numpy(float)
        for genus in keep_genera
        if genus in genus_clr.columns
    }
    metagenome_genus_clr = pd.concat([mg_meta.copy(), pd.DataFrame(genus_blocks, index=mg_meta.index)], axis=1)

    return RawModalities(
        clinical=clinical_base,
        metagenome_common_clr=metagenome_common_clr,
        metagenome_rare_hurdle=metagenome_rare_hurdle,
        metagenome_genus_clr=metagenome_genus_clr,
        secretome_9marker=base_raw.secretome_9marker.copy(),
        metagenome_taxa_summary=taxa_summary,
        metagenome_genus_summary=genus_summary,
        secretome_detection_summary=base_raw.secretome_detection_summary.copy(),
    )


def make_family_tables(raw: RawModalities) -> dict[str, pd.DataFrame]:
    clinical_feature_cols = [
        c
        for c in raw.clinical.columns
        if c
        not in {
            SAMPLE_ID_COL,
            ID_COL,
            "ParticipantID",
            VISIT_COL,
            "VisitNumber",
            "Timepoint",
            *TARGETS,
        }
    ]
    clinical_only = raw.clinical[[SAMPLE_ID_COL, ID_COL, VISIT_COL, "VisitNumber", "Timepoint", *clinical_feature_cols]].copy()

    mg_meta_cols = [c for c in [SAMPLE_ID_COL, ID_COL, VISIT_COL, "VisitNumber", "Timepoint"] if c in raw.metagenome_common_clr.columns]
    mg_feature_cols = [c for c in raw.metagenome_common_clr.columns if c.startswith("meta__clr__")]
    mg_feature_cols += [c for c in raw.metagenome_rare_hurdle.columns if c.startswith(("meta__pa__", "meta__hurdle__"))]
    mg_feature_cols += [c for c in raw.metagenome_genus_clr.columns if c.startswith("meta__genus_clr__")]
    mg_feature_cols = sorted(set(mg_feature_cols))

    metagenome = raw.metagenome_common_clr[mg_meta_cols + [c for c in mg_feature_cols if c in raw.metagenome_common_clr.columns]].copy()
    rare_extra = raw.metagenome_rare_hurdle[mg_meta_cols + [c for c in mg_feature_cols if c in raw.metagenome_rare_hurdle.columns]].copy()
    genus_extra = raw.metagenome_genus_clr[mg_meta_cols + [c for c in mg_feature_cols if c in raw.metagenome_genus_clr.columns]].copy()

    clin_meta = clinical_only.merge(rare_extra.drop(columns=[c for c in mg_meta_cols if c != SAMPLE_ID_COL], errors="ignore"), on=SAMPLE_ID_COL, how="inner")
    clin_meta = clin_meta.merge(genus_extra.drop(columns=[c for c in mg_meta_cols if c != SAMPLE_ID_COL], errors="ignore"), on=SAMPLE_ID_COL, how="inner")
    clin_meta = clin_meta.merge(metagenome.drop(columns=[c for c in mg_meta_cols if c != SAMPLE_ID_COL], errors="ignore"), on=SAMPLE_ID_COL, how="inner")

    secr_feature_cols = [c for c in raw.secretome_9marker.columns if c.startswith("secr__")]
    clin_meta_secr = clin_meta.merge(
        raw.secretome_9marker[[SAMPLE_ID_COL] + secr_feature_cols],
        on=SAMPLE_ID_COL,
        how="inner",
    )

    return {
        "clin": clinical_only,
        "clin_meta": clin_meta,
        "clin_meta_secr": clin_meta_secr,
    }


def merge_targets_into_families(families: dict[str, pd.DataFrame], clinical: pd.DataFrame) -> dict[str, pd.DataFrame]:
    target_meta = clinical[[SAMPLE_ID_COL, ID_COL, VISIT_COL, "VisitNumber", "Timepoint", *[c for c in TARGETS if c in clinical.columns]]].copy()
    out: dict[str, pd.DataFrame] = {}
    for name, df in families.items():
        merged = df.merge(
            target_meta.drop(columns=[ID_COL, VISIT_COL, "VisitNumber", "Timepoint"], errors="ignore"),
            on=SAMPLE_ID_COL,
            how="left",
            validate="one_to_one",
        )
        out[name] = merged
    return out
