from pathlib import Path
import json
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in [start] + list(start.parents):
        if (candidate / 'data' / 'processed' / 'Setup-C-time').exists() and (candidate / 'src').exists():
            return candidate
    raise FileNotFoundError(f'Could not locate repository root from: {start}')


def read_any(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Missing file: {path}')
    if path.suffix == '.parquet':
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _default_integrated_dirs() -> tuple[Path, Path, Path]:
    root = find_repo_root(Path(__file__).resolve())
    results_root = root / 'results' / 'EDA' / 'Setup-C' / 'integrated'
    tables_dir = results_root / 'tables'
    figs_dir = results_root / 'figures'
    decisions_dir = results_root / 'decisions'
    for d in [tables_dir, figs_dir, decisions_dir]:
        d.mkdir(parents=True, exist_ok=True)
    return tables_dir, figs_dir, decisions_dir


def save_table(df: pd.DataFrame, out_dir_or_name, name: str | None = None, index: bool = False) -> Path:
    if name is None:
        tables_dir, _, _ = _default_integrated_dirs()
        out_dir = tables_dir
        name = str(out_dir_or_name)
    else:
        out_dir = Path(out_dir_or_name)
    path = out_dir / f'{name}.csv'
    df.to_csv(path, index=index)
    return path


def save_fig(fig_dir_or_name, name: str | None = None) -> Path:
    if name is None:
        _, figs_dir, _ = _default_integrated_dirs()
        fig_dir = figs_dir
        name = str(fig_dir_or_name)
    else:
        fig_dir = Path(fig_dir_or_name)
    path = fig_dir / f'{name}.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    return path


def save_json(payload: dict, out_dir_or_name, name: str | None = None) -> Path:
    if name is None:
        _, _, decisions_dir = _default_integrated_dirs()
        out_dir = decisions_dir
        name = str(out_dir_or_name)
    else:
        out_dir = Path(out_dir_or_name)
    path = out_dir / f'{name}.json'
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return path


def infer_age_group(series: pd.Series) -> pd.Series:
    s = series.fillna('').astype(str)
    return np.where(s.str.contains('12', case=False, regex=False), '12+', '6-11')


def fdr_bh(p_values) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    q = np.full(len(p), np.nan)
    mask = np.isfinite(p)
    if not mask.any():
        return q
    pv = p[mask]
    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)
    scaled = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(scaled[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty_like(adj)
    out[order] = adj
    q[np.where(mask)[0]] = out
    return q


def spearman_safe(x, y):
    d = pd.DataFrame({'x': x, 'y': y}).dropna()
    if len(d) < 6 or d['x'].nunique() < 2 or d['y'].nunique() < 2:
        return np.nan, np.nan, int(len(d))
    rho, p = stats.spearmanr(d['x'], d['y'])
    return float(rho), float(p), int(len(d))


def group_demean(values: pd.Series, groups: pd.Series) -> pd.Series:
    out = values.astype(float).copy()
    g = groups.astype(str).copy()
    means = out.groupby(g).transform('mean')
    return out - means


def sanitize_marker_name(name: str) -> str:
    text = str(name)
    text = text.replace('ß', 'beta')
    text = text.replace(' ', '_').replace('-', '_')
    return text


def row_normalize(df_vals: pd.DataFrame) -> pd.DataFrame:
    s = df_vals.sum(axis=1)
    return df_vals.div(s.replace(0, np.nan), axis=0).fillna(0.0)


def clr_transform(df_rel: pd.DataFrame, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(df_rel, dtype=float)
    x = np.clip(x, eps, None)
    gm = np.exp(np.mean(np.log(x), axis=1, keepdims=True))
    return np.log(x / gm)


def extract_genus(taxon: str) -> str:
    m = re.search(r'_(?P<genus>[A-Z][a-z]+)_[a-z]+', str(taxon))
    if m:
        return m.group('genus')
    m2 = re.search(r'(?P<genus>[A-Z][a-z]+)', str(taxon))
    return m2.group('genus') if m2 else 'Unknown'


def annotate_view_with_sample_meta(view: pd.DataFrame, sample_meta: pd.DataFrame, patient_col='Pseudonym', day_col='Days_RelativeTo_ETI', cohort_col='Cohort') -> pd.DataFrame:
    meta_cols = ['Sample_ID', 'CanonicalPatient', 'CanonicalDay', 'CanonicalCohort', 'AgeGroup']
    out = view.merge(sample_meta[meta_cols], on='Sample_ID', how='left', suffixes=('', '__meta'))

    def _coalesce(primary: str, secondary: str):
        if primary in out.columns and secondary in out.columns:
            out[primary] = out[primary].fillna(out[secondary])
        elif secondary in out.columns and primary not in out.columns:
            out[primary] = out[secondary]

    _coalesce('CanonicalPatient', 'CanonicalPatient__meta')
    _coalesce('CanonicalDay', 'CanonicalDay__meta')
    _coalesce('CanonicalCohort', 'CanonicalCohort__meta')
    _coalesce('AgeGroup', 'AgeGroup__meta')

    if patient_col in out.columns:
        out['CanonicalPatient'] = out['CanonicalPatient'].fillna(out[patient_col])
    if day_col in out.columns:
        out['CanonicalDay'] = out['CanonicalDay'].fillna(out[day_col])
    if cohort_col in out.columns:
        out['CanonicalCohort'] = out['CanonicalCohort'].fillna(out[cohort_col])
        out['AgeGroup'] = out['AgeGroup'].fillna(pd.Series(infer_age_group(out[cohort_col]), index=out.index))
    out['AgeGroup'] = out['AgeGroup'].fillna('unknown')

    drop_cols = [c for c in ['CanonicalPatient__meta', 'CanonicalDay__meta', 'CanonicalCohort__meta', 'AgeGroup__meta'] if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    return out


def align_view_to_spine(spine: pd.DataFrame, view: pd.DataFrame, feature_cols: list[str], label: str, tolerance_days: float) -> pd.DataFrame:
    keep_cols = ['Sample_ID', 'CanonicalPatient', 'CanonicalDay'] + feature_cols
    keep_cols = [c for c in keep_cols if c in view.columns]
    v = view[keep_cols].drop_duplicates(subset=['Sample_ID']).copy()
    by_sample = v.set_index('Sample_ID', drop=False)
    by_patient = {
        pid: sub.sort_values('CanonicalDay').copy()
        for pid, sub in v.dropna(subset=['CanonicalPatient', 'CanonicalDay']).groupby('CanonicalPatient', sort=False)
    }
    records = []
    for row in spine[['spine_row_id', 'Sample_ID', 'CanonicalPatient', 'CanonicalDay']].itertuples(index=False):
        rec = {
            'spine_row_id': row.spine_row_id,
            f'{label}_match_type': 'none',
            f'{label}_match_sample_id': pd.NA,
            f'{label}_match_day_diff': np.nan,
        }
        for c in feature_cols:
            rec[c] = np.nan
        hit = None
        if row.Sample_ID in by_sample.index:
            hit = by_sample.loc[row.Sample_ID]
            rec[f'{label}_match_type'] = 'exact'
            rec[f'{label}_match_sample_id'] = row.Sample_ID
            if pd.notna(row.CanonicalDay) and 'CanonicalDay' in hit and pd.notna(hit['CanonicalDay']):
                rec[f'{label}_match_day_diff'] = float(abs(hit['CanonicalDay'] - row.CanonicalDay))
        else:
            candidates = by_patient.get(row.CanonicalPatient)
            if candidates is not None and pd.notna(row.CanonicalDay):
                diffs = (candidates['CanonicalDay'] - row.CanonicalDay).abs()
                if len(diffs):
                    best_idx = diffs.idxmin()
                    best_diff = float(diffs.loc[best_idx])
                    if math.isfinite(best_diff) and best_diff <= tolerance_days:
                        hit = candidates.loc[best_idx]
                        rec[f'{label}_match_type'] = 'nearest'
                        rec[f'{label}_match_sample_id'] = hit['Sample_ID']
                        rec[f'{label}_match_day_diff'] = best_diff
        if hit is not None:
            if isinstance(hit, pd.DataFrame):
                hit = hit.iloc[0]
            for c in feature_cols:
                if c in hit.index:
                    rec[c] = hit[c]
        records.append(rec)
    return pd.DataFrame(records)


def fit_linear_slope(days: pd.Series, values: pd.Series) -> tuple[float, int]:
    d = pd.DataFrame({'days': days, 'value': values}).dropna().sort_values('days')
    if d['days'].nunique() < 2:
        return np.nan, int(len(d))
    slope = np.polyfit(d['days'].to_numpy(dtype=float), d['value'].to_numpy(dtype=float), 1)[0]
    return float(slope), int(len(d))


def build_mofa_long(
    df: pd.DataFrame,
    view_to_features: dict[str, list[str]],
    *,
    group_col: str | None = None,
) -> pd.DataFrame:
    chunks = []
    group_available = bool(group_col) and group_col in df.columns
    for view_name, cols in view_to_features.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        id_vars = ['latent_sample'] + ([group_col] if group_available else [])
        tmp = df[id_vars + cols].melt(id_vars=id_vars, var_name='feature', value_name='value')
        tmp = tmp.dropna(subset=['value']).copy()
        tmp['sample'] = tmp.pop('latent_sample').astype(str)
        tmp['view'] = view_name
        if group_available:
            grp = tmp.pop(group_col).astype(str)
            tmp['group'] = grp.mask(grp.eq('') | grp.str.lower().eq('nan'), 'unknown')
        else:
            tmp['group'] = 'all'
        chunks.append(tmp[['sample', 'feature', 'view', 'group', 'value']])
    if not chunks:
        return pd.DataFrame(columns=['sample', 'feature', 'view', 'group', 'value'])
    return pd.concat(chunks, ignore_index=True)


def run_mofa_family(long_df: pd.DataFrame, sample_df: pd.DataFrame, n_factors: int, method: str, random_state: int = 42, mofa_iter: int = 220, mefisto_iter: int = 180):
    from mofapy2.run.entry_point import entry_point

    ent = entry_point()
    ent.set_data_options(scale_views=True, scale_groups=False, center_groups=True)
    ent.set_data_df(long_df)
    ent.set_model_options(factors=n_factors)

    samples_names_raw = ent.data_opts.get('samples_names', [])
    if samples_names_raw and isinstance(samples_names_raw[0], (list, tuple, np.ndarray, pd.Index)):
        sample_name_groups = [[str(s) for s in list(g)] for g in samples_names_raw]
    else:
        sample_name_groups = [[str(s) for s in list(samples_names_raw)]]

    if method == 'mofa':
        ent.set_train_options(iter=mofa_iter, startELBO=1, freqELBO=5, convergence_mode='fast', verbose=False, quiet=True, seed=random_state)
    elif method == 'mefisto':
        ent.set_train_options(iter=mefisto_iter, startELBO=1, freqELBO=5, convergence_mode='fast', verbose=False, quiet=True, seed=random_state)
        cov_map = pd.to_numeric(sample_df.set_index('latent_sample')['CanonicalDay'], errors='coerce')
        flat_sample_order = [s for grp in sample_name_groups for s in grp]
        flat_cov_series = cov_map.reindex(flat_sample_order)
        if flat_cov_series.isna().all():
            raise ValueError('MEFISTO requires a non-missing CanonicalDay covariate.')
        global_fill = float(np.nanmedian(flat_cov_series.to_numpy(dtype=float)))
        covariates: list[np.ndarray] = []
        for grp_samples in sample_name_groups:
            cov_series = cov_map.reindex(grp_samples)
            if cov_series.isna().all():
                cov_series = pd.Series([global_fill] * len(grp_samples), index=grp_samples, dtype='float64')
            elif cov_series.isna().any():
                fill_val = float(np.nanmedian(cov_series.to_numpy(dtype=float)))
                if not np.isfinite(fill_val):
                    fill_val = global_fill
                cov_series = cov_series.fillna(fill_val)
            cov = np.asarray([[float(v)] for v in cov_series.to_numpy(dtype=float)], dtype=float)
            covariates.append(cov)
        ent.set_covariates(covariates)
        multi_group = bool('latent_group' in sample_df.columns and sample_df['latent_group'].nunique(dropna=True) > 1)
        # MOFA2's Sigma_Node compares covariate arrays across groups; with unequal
        # group sample counts this can trigger shape-broadcast errors. Enable
        # group-specific smoothness only when group sizes are compatible.
        group_sizes = [len(g) for g in sample_name_groups]
        model_groups = bool(multi_group and len(set(group_sizes)) == 1)
        ent.set_smooth_options(scale_cov=True, start_opt=20, n_grid=20, opt_freq=10, model_groups=model_groups, sparseGP=False)
    else:
        raise ValueError(f'Unknown latent method: {method}')

    ent.build()
    ent.run()

    exp = ent.model.getExpectations()
    factor_cols = [f'Factor_{i}' for i in range(1, n_factors + 1)]
    z_exp = exp['Z']['E']
    if isinstance(z_exp, list):
        z_parts = [np.asarray(z, dtype=float) for z in z_exp if np.asarray(z).size > 0]
        z_matrix = np.vstack(z_parts) if z_parts else np.empty((0, int(n_factors)), dtype=float)
    else:
        z_matrix = np.asarray(z_exp, dtype=float)
    if z_matrix.ndim != 2:
        raise ValueError(f"Unexpected shape for MOFA factor scores: {z_matrix.shape}")

    sample_order = [s for grp in sample_name_groups for s in grp]
    if len(sample_order) != z_matrix.shape[0]:
        # Backward-compatible fallback for single-group layouts.
        first_group = sample_name_groups[0] if sample_name_groups else []
        if len(first_group) == z_matrix.shape[0]:
            sample_order = list(first_group)
        else:
            raise ValueError(
                f"Mismatch between factor score rows ({z_matrix.shape[0]}) and sample names ({len(sample_order)})."
            )

    scores = pd.DataFrame(z_matrix, index=sample_order, columns=factor_cols).reset_index().rename(columns={'index': 'latent_sample'})
    scores = sample_df.merge(scores, on='latent_sample', how='left')

    loading_frames = []
    for view_name, feature_names, w_exp in zip(ent.data_opts['views_names'], ent.data_opts['features_names'], exp['W']):
        load = pd.DataFrame(w_exp['E'], index=feature_names, columns=factor_cols).reset_index().rename(columns={'index': 'feature'})
        load['view'] = str(view_name)
        loading_frames.append(load)
    loadings = pd.concat(loading_frames, ignore_index=True)

    ve = ent.model.calculate_variance_explained()[0]
    variance = pd.DataFrame(ve, index=[str(v) for v in ent.data_opts['views_names']], columns=factor_cols).reset_index().rename(columns={'index': 'view'})
    variance = variance.melt(id_vars='view', var_name='factor', value_name='variance_explained')
    return scores, loadings, variance
