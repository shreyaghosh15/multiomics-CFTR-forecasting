"""
Build CF Secretome Tables from Raw Data

Medical-grade secretomics data processing with:
- Explicit non-detect handling (0 = left-censored, not true zero)
- QC flags, not silent drops
- Two-tier marker filtering (overall + group-specific detection)
- Parallel outputs: observed-only (censored-friendly) and imputed tables
"""

from pathlib import Path
from typing import Dict, List, Tuple
import json
import numpy as np
import pandas as pd

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "secretomics"
OUT_DIR = PROJECT_ROOT / "data" / "interim" / "secretomics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_12PLUS = DATA_ROOT / "inflammatory_data_12+.xlsx"
FILE_6_11 = DATA_ROOT / "inflammatory_data_6-11.xlsx"

# Configuration thresholds
MIN_DET_OVERALL = 0.20  # Minimum overall detection rate
MIN_DET_GROUP = 0.30    # Minimum detection in at least one group
MIN_DET_FLOOR = 0.05    # Floor for group-specific markers
MIN_SAMPLE_COVERAGE = 0.50  # Minimum fraction of markers observed per sample

# Pseudocount and imputation
PSEUDOCOUNT_MODE = "half_min"  # Options: "half_min", "fixed"
FIXED_PSEUDOCOUNT = 0.01
IMPUTATION_MODE = "groupwise_median"  # Options: "groupwise_median", "overall_median"

# Column name patterns
METADATA_COLS = ['Cohort', 'Sample_ID', 'Pseudonym', 'LabID', 'Visit']
CELL_COUNT_COLS = ['Leuko_gigaL', 'Neutro_gigaL', 'Lympho_gigaL', 'Mono_gigaL', 'CRP_mgL']
PATHOGEN_COLS = ['PSA_YN', 'Staph_YN', 'PSA_Status', 'SA_Status', 'Burkhold_jn', 'Achromobacter_jn']
MARKER_PREFIX = 'Calc_ConcNaNo_'

def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names: strip whitespace, standardize Greek/special chars."""
    df = df.copy()
    new_names = []
    for col in df.columns:
        col_norm = col.strip()
        col_norm = col_norm.replace('�', 'beta')
        col_norm = col_norm.replace('  ', ' ').replace('__', '_')
        col_norm = col_norm.replace(' _', '_').replace('_ ', '_')  # Remove space-underscore combos
        col_norm = col_norm.rstrip('_')
        new_names.append(col_norm)
    df.columns = new_names
    return df


def parse_identifiers(df: pd.DataFrame, age_group: str, source_file: str) -> pd.DataFrame:
    """Parse and normalize identifiers, derive AgeGroup and Cohort_source."""
    df = df.copy()
    
    # Normalize ID columns
    for id_col in ['Sample_ID', 'Pseudonym', 'LabID']:
        if id_col in df.columns:
            df[id_col] = df[id_col].astype(str).str.strip()
    
    df['AgeGroup'] = age_group
    df['Cohort_source'] = source_file
    
    # Parse sample type from Sample_ID (e.g., _SP, _RA)
    if 'Sample_ID' in df.columns:
        df['SampleType'] = df['Sample_ID'].str.extract(r'_([A-Z]{2})$', expand=False)
    
    return df


def identify_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Identify duplicate Sample_IDs and create duplicate report."""
    df = df.copy()
    
    dup_mask = df.duplicated(subset=['Sample_ID'], keep=False)
    df['is_duplicate'] = dup_mask
    
    df['dup_group_id'] = np.nan
    if dup_mask.any():
        dup_groups = df[dup_mask].groupby('Sample_ID').ngroup()
        df.loc[dup_mask, 'dup_group_id'] = dup_groups
    
    if dup_mask.any():
        dup_report = df[dup_mask].groupby('Sample_ID').agg({
            'Pseudonym': 'first',
            'Visit': 'first',
            'AgeGroup': 'first',
            'is_duplicate': 'count'
        }).rename(columns={'is_duplicate': 'n_duplicates'})
        print(f"Found {dup_mask.sum()} duplicate rows across {len(dup_report)} Sample_IDs")
    else:
        dup_report = pd.DataFrame()
    
    return df, dup_report

def identify_variable_blocks(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Categorize columns into metadata, cell counts, markers, pathogens."""
    blocks = {'metadata': [], 'cell_counts': [], 'markers': [], 'pathogens': [], 'other': []}
    
    for col in df.columns:
        if col in METADATA_COLS or col in ['AgeGroup', 'Cohort_source', 'SampleType', 
                                             'is_duplicate', 'dup_group_id']:
            blocks['metadata'].append(col)
        elif col in CELL_COUNT_COLS:
            blocks['cell_counts'].append(col)
        elif col.startswith(MARKER_PREFIX):
            blocks['markers'].append(col)
        elif col in PATHOGEN_COLS:
            blocks['pathogens'].append(col)
        else:
            blocks['other'].append(col)
    
    return blocks

def coerce_numeric_with_flags(df: pd.DataFrame, marker_cols: List[str]) -> pd.DataFrame:
    """Coerce marker columns to numeric and create measured/detected flags."""
    df = df.copy()
    
    for col in marker_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[f'{col}_measured'] = df[col].notna().astype(int)
        df[f'{col}_detected'] = (df[col] > 0).astype(int)
    
    return df


def compute_sample_qc_metrics(df: pd.DataFrame, marker_cols: List[str],
                                cell_count_cols: List[str]) -> pd.DataFrame:
    """Compute per-sample QC metrics."""
    df = df.copy()
    
    measured_flags = [f'{col}_measured' for col in marker_cols]
    detected_flags = [f'{col}_detected' for col in marker_cols]
    
    df['marker_measured_frac'] = df[measured_flags].mean(axis=1)
    df['marker_detected_frac'] = df[detected_flags].mean(axis=1)
    
    available_cell_cols = [col for col in cell_count_cols if col in df.columns]
    if available_cell_cols:
        df['cell_measured_frac'] = df[available_cell_cols].notna().mean(axis=1)
    else:
        df['cell_measured_frac'] = np.nan
    
    return df

def compute_marker_detection_rates(df: pd.DataFrame, marker_cols: List[str]) -> pd.DataFrame:
    """Compute detection rates overall, by AgeGroup, and by Visit."""
    results = []
    
    for marker in marker_cols:
        overall_measured = df[marker].notna().sum()
        overall_detected = (df[marker] > 0).sum()
        overall_det_rate = overall_detected / overall_measured if overall_measured > 0 else 0
        
        group_rates = df.groupby('AgeGroup')[marker].apply(
            lambda x: (x > 0).sum() / x.notna().sum() if x.notna().sum() > 0 else 0
        )
        max_group_rate = group_rates.max() if len(group_rates) > 0 else 0
        
        visit_rates = df.groupby('Visit')[marker].apply(
            lambda x: (x > 0).sum() / x.notna().sum() if x.notna().sum() > 0 else 0
        )
        max_visit_rate = visit_rates.max() if len(visit_rates) > 0 else 0
        
        results.append({
            'marker': marker,
            'overall_measured': overall_measured,
            'overall_detected': overall_detected,
            'overall_det_rate': overall_det_rate,
            'max_group_det_rate': max_group_rate,
            'max_visit_det_rate': max_visit_rate
        })
    
    return pd.DataFrame(results)


def filter_markers_two_tier(detection_summary: pd.DataFrame,
                              min_det_overall: float,
                              min_det_group: float,
                              min_det_floor: float) -> List[str]:
    """Two-tier filtering: overall OR group-specific detection."""
    tier1 = detection_summary['overall_det_rate'] >= min_det_overall
    tier2 = (detection_summary['max_group_det_rate'] >= min_det_group) & \
            (detection_summary['overall_det_rate'] >= min_det_floor)
    
    keep_mask = tier1 | tier2
    kept_markers = detection_summary.loc[keep_mask, 'marker'].tolist()
    
    print(f"Kept {len(kept_markers)}/{len(detection_summary)} markers "
          f"(tier1: {tier1.sum()}, tier2: {tier2.sum()})")
    
    return kept_markers

def flag_sample_qc(df: pd.DataFrame, min_coverage: float,
                   kept_markers: List[str]) -> pd.DataFrame:
    """Flag samples based on QC criteria (technical measurement completeness)."""
    df = df.copy()
    
    # Use measured fraction (technical QC), not detected fraction (biological signal)
    measured_flags = [f'{col}_measured' for col in kept_markers if f'{col}_measured' in df.columns]
    if measured_flags:
        df['kept_marker_measured_frac'] = df[measured_flags].mean(axis=1)
    else:
        df['kept_marker_measured_frac'] = 0.0
    
    df['sample_qc_pass'] = df['kept_marker_measured_frac'] >= min_coverage
    df['sample_qc_reason'] = ''
    df.loc[~df['sample_qc_pass'], 'sample_qc_reason'] = 'low_marker_coverage'
    
    n_fail = (~df['sample_qc_pass']).sum()
    print(f"{n_fail}/{len(df)} samples flagged as QC-fail")
    
    return df

def compute_pseudocounts(df: pd.DataFrame, marker_cols: List[str],
                          mode: str = "half_min") -> Dict[str, float]:
    """Compute per-marker pseudocounts for log transformation."""
    pseudocounts = {}
    
    for marker in marker_cols:
        positive_vals = df.loc[df[marker] > 0, marker]
        
        if mode == "half_min" and len(positive_vals) > 0:
            pseudocounts[marker] = 0.5 * positive_vals.min()
        else:
            pseudocounts[marker] = FIXED_PSEUDOCOUNT
    
    return pseudocounts


def create_log_observed_table(df: pd.DataFrame, marker_cols: List[str],
                                pseudocounts: Dict[str, float]) -> pd.DataFrame:
    """Create log2-transformed table preserving missingness (0 → NaN)."""
    df_log = df.copy()
    
    for marker in marker_cols:
        values = df_log[marker].copy()
        values = values.replace(0, np.nan)
        
        pc = pseudocounts.get(marker, FIXED_PSEUDOCOUNT)
        df_log[f'{marker}_log2'] = np.log2(values + pc)
    
    return df_log


def create_imputed_table(df: pd.DataFrame, marker_cols: List[str],
                          pseudocounts: Dict[str, float],
                          mode: str = "groupwise_median") -> pd.DataFrame:
    """Create imputed table for sensitivity analyses."""
    df_imp = df.copy()
    
    for marker in marker_cols:
        # Identify missing/censored values BEFORE imputation
        missing_mask = df_imp[marker].isna() | (df_imp[marker] == 0)
        df_imp[f'{marker}_imputed_flag'] = missing_mask.astype(int)
        
        # Convert 0 → NaN to treat non-detects as left-censored for imputation
        df_imp[marker] = df_imp[marker].replace(0, np.nan)
        
        if mode == "groupwise_median":
            df_imp[marker] = df_imp.groupby('Visit')[marker].transform(
                lambda x: x.fillna(x.median())
            )
            df_imp[marker] = df_imp.groupby('AgeGroup')[marker].transform(
                lambda x: x.fillna(x.median())
            )
        else:
            overall_median = df_imp[marker].median()
            df_imp[marker] = df_imp[marker].fillna(overall_median)
        
        pc = pseudocounts.get(marker, FIXED_PSEUDOCOUNT)
        df_imp[f'{marker}_log2'] = np.log2(df_imp[marker] + pc)
    
    return df_imp

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically interpretable derived features."""
    df = df.copy()
    
    if 'Neutro_gigaL' in df.columns and 'Lympho_gigaL' in df.columns:
        df['Neutro_Lympho_ratio'] = np.where(
            df['Lympho_gigaL'] > 0,
            df['Neutro_gigaL'] / df['Lympho_gigaL'],
            np.nan
        )
    
    il6_col = 'Calc_ConcNaNo_IL_6'
    il10_col = 'Calc_ConcNaNo_IL_10'
    if il6_col in df.columns and il10_col in df.columns:
        df['IL6_IL10_ratio'] = np.where(
            (df[il10_col] > 0),
            df[il6_col] / df[il10_col],
            np.nan
        )
    
    return df

def create_long_format(df: pd.DataFrame, marker_cols: List[str]) -> pd.DataFrame:
    """Create tidy long-format table: one row per sample-marker."""
    id_cols = ['Sample_ID', 'Pseudonym', 'LabID', 'Visit', 'AgeGroup', 'Cohort_source']
    id_cols = [col for col in id_cols if col in df.columns]
    
    df_long = df[id_cols + marker_cols].melt(
        id_vars=id_cols,
        value_vars=marker_cols,
        var_name='marker',
        value_name='value'
    )
    
    df_long['detected'] = (df_long['value'] > 0).astype(int)
    df_long['measured'] = df_long['value'].notna().astype(int)
    
    return df_long


def write_qc_reports(dup_report: pd.DataFrame, detection_summary: pd.DataFrame,
                     sample_qc_summary: pd.DataFrame):
    """Write QC reports."""
    with open(OUT_DIR / "secretome_qc_summary.txt", 'w') as f:
        f.write("CF SECRETOME QC REPORT\n")
        f.write("="*80 + "\n\n")
        
        if len(dup_report) > 0:
            f.write(f"Duplicates found: {len(dup_report)} Sample_IDs\n\n")
        
        f.write("Marker Detection Summary (top 10 by overall rate):\n")
        top_markers = detection_summary.nlargest(10, 'overall_det_rate')
        f.write(top_markers[['marker', 'overall_det_rate', 'max_group_det_rate']].to_string(index=False))
        f.write("\n\n")
        
        f.write("Sample QC Summary:\n")
        f.write(sample_qc_summary.to_string())
        f.write("\n")


def main():
    df_12plus = pd.read_excel(FILE_12PLUS)
    df_6_11 = pd.read_excel(FILE_6_11)
    print(f"Loaded {len(df_12plus) + len(df_6_11)} samples")
    
    # Normalize and parse
    df_12plus = normalize_column_names(df_12plus)
    df_6_11 = normalize_column_names(df_6_11)
    
    df_12plus = parse_identifiers(df_12plus, "12+", FILE_12PLUS.name)
    df_6_11 = parse_identifiers(df_6_11, "6-11", FILE_6_11.name)
    
    # Combine
    df = pd.concat([df_12plus, df_6_11], axis=0, ignore_index=True)
    
    # Identify duplicates
    df, dup_report = identify_duplicates(df)
    
    # Identify variable blocks
    blocks = identify_variable_blocks(df)
    
    # Numeric coercion and QC metrics
    df = coerce_numeric_with_flags(df, blocks['markers'])
    df = compute_sample_qc_metrics(df, blocks['markers'], blocks['cell_counts'])
    
    # Marker filtering
    detection_summary = compute_marker_detection_rates(df, blocks['markers'])
    kept_markers = filter_markers_two_tier(
        detection_summary,
        MIN_DET_OVERALL,
        MIN_DET_GROUP,
        MIN_DET_FLOOR
    )
    
    # Sample filtering
    df = flag_sample_qc(df, MIN_SAMPLE_COVERAGE, kept_markers)
    
    # Transformations
    pseudocounts = compute_pseudocounts(df, kept_markers, mode=PSEUDOCOUNT_MODE)
    df_log_obs = create_log_observed_table(df, kept_markers, pseudocounts)
    df_log_imp = create_imputed_table(df, kept_markers, pseudocounts, mode=IMPUTATION_MODE)
    
    # Derived features
    df = add_derived_features(df)
    df_log_obs = add_derived_features(df_log_obs)
    df_log_imp = add_derived_features(df_log_imp)
    
    # Write outputs
    
    output_cols = (blocks['metadata'] + blocks['cell_counts'] + kept_markers + 
                   blocks['pathogens'] + ['marker_measured_frac', 'marker_detected_frac',
                   'cell_measured_frac', 'sample_qc_pass', 'sample_qc_reason'])
    output_cols = [col for col in output_cols if col in df.columns]
    
    for feat in ['Neutro_Lympho_ratio', 'IL6_IL10_ratio']:
        if feat in df.columns:
            output_cols.append(feat)
    
    df[output_cols].to_csv(OUT_DIR / "secretome_clean_all.csv", index=False)
    
    df_qc = df[df['sample_qc_pass']].copy()
    df_qc[output_cols].to_csv(OUT_DIR / "secretome_clean_qcpass.csv", index=False)
    
    log_cols = blocks['metadata'] + [f'{m}_log2' for m in kept_markers]
    log_cols = [col for col in log_cols if col in df_log_obs.columns]
    
    df_log_obs[log_cols].to_csv(OUT_DIR / "secretome_log2_observed.csv", index=False)
    
    imputed_flag_cols = [f'{m}_imputed_flag' for m in kept_markers]
    df_log_imp[log_cols + imputed_flag_cols].to_csv(OUT_DIR / "secretome_log2_imputed.csv", index=False)
    
    df_long = create_long_format(df_qc, kept_markers)
    df_long.to_csv(OUT_DIR / "secretome_long.csv", index=False)
    
    detection_summary.to_csv(OUT_DIR / "marker_detection_summary.csv", index=False)
    
    pd.DataFrame([
        {'marker': k, 'pseudocount': v} for k, v in pseudocounts.items()
    ]).to_csv(OUT_DIR / "marker_pseudocounts.csv", index=False)
    
    sample_qc_summary = df.groupby('AgeGroup').agg({
        'sample_qc_pass': ['sum', 'count'],
        'marker_detected_frac': ['mean', 'median', 'std']
    }).round(3)
    sample_qc_summary.to_csv(OUT_DIR / "sample_coverage_summary.csv")
    
    if len(dup_report) > 0:
        dup_report.to_csv(OUT_DIR / "duplicates_report.csv")
    
    write_qc_reports(dup_report, detection_summary, sample_qc_summary)
    
    print(f"\nComplete: {len(df)} samples, {df['sample_qc_pass'].sum()} QC-pass, {len(kept_markers)} markers")


if __name__ == "__main__":
    main()
