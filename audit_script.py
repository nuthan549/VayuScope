#!/usr/bin/env python
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

data_dir = Path('data/Data_SIH_2025')
train_files = sorted(data_dir.glob('site_*_train_data.csv'))
unseen_files = sorted(data_dir.glob('site_*_unseen_input_data.csv'))

results = {
    'inventory': {},
    'schema_consistency': [],
    'timestamp_continuity': {},
    'missingness': {},
    'outliers': {},
    'target_checks': {},
    'train_unseen_drift': {},
    'site_heterogeneity_risk': [],
    'correlation_issues': {}
}

# 1) Inventory and schema consistency
train_data = {}
unseen_data = {}
schemas = {}

for f in train_files:
    site = f.stem.split('_')[1]
    df = pd.read_csv(f)
    train_data[site] = df
    schemas[f'{site}_train'] = list(df.columns)
    results['inventory'][f'{site}_train'] = {'shape': list(df.shape), 'file': f.name}

for f in unseen_files:
    site = f.stem.split('_')[1]
    df = pd.read_csv(f)
    unseen_data[site] = df
    schemas[f'{site}_unseen'] = list(df.columns)
    results['inventory'][f'{site}_unseen'] = {'shape': list(df.shape), 'file': f.name}

# Schema consistency check
schema_issues = []
for site in train_data.keys():
    if site in unseen_data:
        train_cols = set(schemas.get(f'{site}_train', []))
        unseen_cols = set(schemas.get(f'{site}_unseen', []))
        if train_cols != unseen_cols:
            schema_issues.append(f'{site}: train cols {len(train_cols)}, unseen cols {len(unseen_cols)}')
results['schema_consistency'] = schema_issues if schema_issues else ['OK']

# 2) Timestamp continuity
timestamp_cols = ['timestamp', 'Date', 'DateTime', 'date', 'datetime']

for site, df in train_data.items():
    ts_col = next((c for c in df.columns if c in timestamp_cols), None)
    if ts_col:
        try:
            df[ts_col] = pd.to_datetime(df[ts_col])
            ts = df[ts_col].sort_values()
            diffs = ts.diff()[1:]
            missing_hrs = (diffs[diffs != pd.Timedelta(hours=1)]).shape[0]
            dups = df[ts_col].duplicated().sum()
            misordered = (ts.iloc[:-1].values > ts.iloc[1:].values).sum()
            results['timestamp_continuity'][f'{site}_train'] = {
                'missing_hour_gaps': int(missing_hrs),
                'duplicate_timestamps': int(dups),
                'misordered_rows': int(misordered)
            }
        except:
            pass

for site, df in unseen_data.items():
    ts_col = next((c for c in df.columns if c in timestamp_cols), None)
    if ts_col:
        try:
            df[ts_col] = pd.to_datetime(df[ts_col])
            ts = df[ts_col].sort_values()
            diffs = ts.diff()[1:]
            missing_hrs = (diffs[diffs != pd.Timedelta(hours=1)]).shape[0]
            dups = df[ts_col].duplicated().sum()
            misordered = (ts.iloc[:-1].values > ts.iloc[1:].values).sum()
            results['timestamp_continuity'][f'{site}_unseen'] = {
                'missing_hour_gaps': int(missing_hrs),
                'duplicate_timestamps': int(dups),
                'misordered_rows': int(misordered)
            }
        except:
            pass

# 3) Missingness overall + by site + month/hour hotspots
for site, df in {**train_data, **unseen_data}.items():
    dataset = 'train' if site in train_data else 'unseen'
    null_pct_overall = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    null_by_col = {}
    for col in df.columns:
        pct = (df[col].isnull().sum() / len(df)) * 100
        if pct > 0:
            null_by_col[col] = float(pct)
    
    ts_col = next((c for c in df.columns if c in timestamp_cols), None)
    hotspots = {}
    if ts_col:
        df_tmp = df.copy()
        df_tmp[ts_col] = pd.to_datetime(df_tmp[ts_col])
        df_tmp['month'] = df_tmp[ts_col].dt.month
        df_tmp['hour'] = df_tmp[ts_col].dt.hour
        monthly_null = df_tmp.groupby('month').apply(lambda x: (x.isnull().sum().sum() / (x.shape[0] * x.shape[1])) * 100).to_dict()
        hourly_null = df_tmp.groupby('hour').apply(lambda x: (x.isnull().sum().sum() / (x.shape[0] * x.shape[1])) * 100).to_dict()
        hotspots['monthly'] = {int(k): float(v) for k, v in monthly_null.items() if v > 0}
        hotspots['hourly'] = {int(k): float(v) for k, v in hourly_null.items() if v > 0}
    
    results['missingness'][f'{site}_{dataset}'] = {
        'overall_pct': float(null_pct_overall),
        'by_column': null_by_col,
        'hotspots': hotspots
    }

# 4) Outlier diagnostics
target_like = ['target', 'forecast', 'satellite', 'traffic']
for site, df in {**train_data, **unseen_data}.items():
    dataset = 'train' if site in train_data else 'unseen'
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    key_cols = [c for c in numeric_cols if any(tl in c.lower() for tl in target_like)]
    
    outlier_info = {}
    for col in key_cols:
        vals = df[col].dropna()
        if len(vals) > 0:
            z_robust = np.abs(stats.zscore(vals, nan_policy='omit'))
            z_outliers = (z_robust > 3).sum()
            
            q1, q3 = vals.quantile([0.25, 0.75])
            iqr = q3 - q1
            iqr_outliers = ((vals < q1 - 1.5*iqr) | (vals > q3 + 1.5*iqr)).sum()
            
            outlier_info[col] = {
                'robust_z_outliers_3sd': int(z_outliers),
                'iqr_outliers_1_5': int(iqr_outliers)
            }
    
    results['outliers'][f'{site}_{dataset}'] = outlier_info

# 5) Target checks
for site, df in {**train_data, **unseen_data}.items():
    dataset = 'train' if site in train_data else 'unseen'
    target_cols = [c for c in df.columns if 'target' in c.lower()]
    
    target_check = {}
    for tcol in target_cols:
        if tcol in df.columns:
            vals = df[tcol].dropna()
            if len(vals) > 0:
                neg_zero = ((vals <= 0).sum())
                p99 = vals.quantile(0.99)
                p01 = vals.quantile(0.01)
                target_check[tcol] = {
                    'zero_or_negative': int(neg_zero),
                    'p1': float(p01),
                    'p99': float(p99),
                    'mean': float(vals.mean()),
                    'std': float(vals.std())
                }
    
    results['target_checks'][f'{site}_{dataset}'] = target_check

# 6) Train-vs-unseen drift
drift_results = {}
for site in train_data.keys():
    if site in unseen_data:
        train_df = train_data[site]
        unseen_df = unseen_data[site]
        
        train_cols = set(train_df.columns)
        unseen_cols = set(unseen_df.columns)
        common_cols = [c for c in (train_cols & unseen_cols) if 'target' not in c.lower()]
        
        drifts = {}
        for col in common_cols:
            if train_df[col].dtype in [np.float64, np.int64]:
                train_vals = train_df[col].dropna()
                unseen_vals = unseen_df[col].dropna()
                
                if len(train_vals) > 0 and len(unseen_vals) > 0:
                    train_median = np.median(train_vals)
                    unseen_median = np.median(unseen_vals)
                    
                    ks_stat, ks_pval = stats.ks_2samp(train_vals, unseen_vals)
                    
                    # PSI with fallback for constant cols
                    try:
                        train_hist, bins = np.histogram(train_vals, bins=10)
                        unseen_hist, _ = np.histogram(unseen_vals, bins=bins)
                        train_hist = (train_hist + 1e-6) / (train_hist.sum() + 1e-5)
                        unseen_hist = (unseen_hist + 1e-6) / (unseen_hist.sum() + 1e-5)
                        psi = (unseen_hist * (np.log(unseen_hist / (train_hist + 1e-10)))).sum()
                    except:
                        psi = 0.0
                    
                    combined_score = float(abs(ks_stat) + abs(psi) / 100)
                    
                    if combined_score > 0.05:
                        drifts[col] = {
                            'median_shift': float(unseen_median - train_median),
                            'ks_stat': float(ks_stat),
                            'psi': float(psi),
                            'combined_score': combined_score
                        }
        
        top_drifted = sorted(drifts.items(), key=lambda x: x[1]['combined_score'], reverse=True)[:5]
        drift_results[site] = dict(top_drifted)
    
    results['train_unseen_drift'] = drift_results

# 7) Site-level heterogeneity risk ranking
het_ranking = []
for site, df in train_data.items():
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cv_scores = []
    for col in numeric_cols:
        vals = df[col].dropna()
        if len(vals) > 0 and vals.std() > 0:
            cv = vals.std() / (vals.mean() + 1e-6)
            cv_scores.append(cv)
    
    mean_cv = float(np.mean(cv_scores)) if cv_scores else 0.0
    het_ranking.append({'site': site, 'mean_cv': mean_cv})

het_ranking.sort(key=lambda x: x['mean_cv'], reverse=True)
results['site_heterogeneity_risk'] = het_ranking

# 8) Correlation sanity/leakage checks
for site, df in train_data.items():
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    target_cols = [c for c in corr_matrix.index if 'target' in c.lower()]
    high_corr_targets = {}
    for tcol in target_cols:
        if tcol in corr_matrix.columns:
            for feat in corr_matrix.columns:
                if feat != tcol and 'target' not in feat.lower():
                    corr_val = corr_matrix.loc[feat, tcol]
                    if abs(corr_val) >= 0.98:
                        high_corr_targets[f'{feat}_vs_{tcol}'] = float(corr_val)
    
    near_dups = {}
    for i, col1 in enumerate(corr_matrix.columns):
        for col2 in corr_matrix.columns[i+1:]:
            if 'target' not in col1.lower() and 'target' not in col2.lower():
                corr_val = corr_matrix.loc[col1, col2]
                if abs(corr_val) >= 0.995:
                    near_dups[f'{col1}_vs_{col2}'] = float(corr_val)
    
    results['correlation_issues'][site] = {
        'high_corr_with_targets': high_corr_targets,
        'near_duplicate_features': near_dups
    }

print(json.dumps(results, indent=2))

# Key issues note
issues = []
if schema_issues:
    issues.append('schema mismatch')
if any(v.get('missing_hour_gaps', 0) > 0 for v in results['timestamp_continuity'].values()):
    issues.append('timestamp gaps')
if any(v.get('overall_pct', 0) > 5 for v in results['missingness'].values()):
    issues.append('high missingness')
if any(any(v.get('zero_or_negative', 0) > 0 for v in t.values()) for t in results['target_checks'].values()):
    issues.append('invalid targets')
if any(len(d) > 0 for d in results['correlation_issues'].values()):
    issues.append('potential leakage')

note = 'NOTE: ' + ', '.join(issues) if issues else 'NOTE: No major issues detected'
print(note)
