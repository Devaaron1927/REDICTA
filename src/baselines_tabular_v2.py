from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    def make_gb():
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric='logloss', n_jobs=4, verbosity=0)
    GB_NAME = 'xgboost'
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier
    def make_gb():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300)
    GB_NAME = 'hist_gb'

N = 'household'
K = 5
SEEDS = [13, 17, 23, 29, 31]
BOOTSTRAP_RESAMPLES = 200
ROOT = Path(r'E:\my_Vs_projects\REDICTA')
DATA_ROOT = ROOT / 'data' / 'raw' / 'banerjee' / 'datav4.0' / 'Data'
PROCESSED_PATH = ROOT / 'data' / 'processed' / 'villages.pt'
REPORT_PATH = ROOT / 'reports' / 'baselines_tabular_v2.txt'
SENTINELS = {-999, -888, -99, -98, -97}
LEVEL_NAMES = ['A covariates', 'B + individual aggregates', 'C + degree', 'D + neighbor means']


def load_household_table() -> pd.DataFrame:
    df = pd.read_stata(DATA_ROOT / '2. Demographics and Outcomes' / 'household_characteristics.dta', convert_categoricals=False)
    return df.sort_values(['village', 'adjmatrix_key']).reset_index(drop=True)


def load_individual_table() -> pd.DataFrame:
    ind = pd.read_stata(DATA_ROOT / '2. Demographics and Outcomes' / 'individual_characteristics.dta', convert_categoricals=False)
    return ind.drop_duplicates(subset=['village', 'adjmatrix_key', 'pid'], keep='first').reset_index(drop=True)


def _clean_numeric(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors='coerce')
    return out.where(~out.isin(SENTINELS), np.nan)


def _mode_scalar(series: pd.Series) -> float:
    vals = series.dropna()
    if vals.empty:
        return np.nan
    mode = vals.mode()
    return float(mode.iloc[0]) if len(mode) else np.nan


def build_household_aggregates(include_proxy_features: bool) -> pd.DataFrame:
    hh = load_household_table()
    ind = load_individual_table()
    person = ind[[
        'village', 'adjmatrix_key', 'pid', 'age', 'educ', 'resp_gend', 'workflag',
        'work_outside', 'occupation', 'religion', 'caste', 'savings', 'shgparticipate',
        'shg_no', 'savings_no'
    ]].copy()

    for c in ['age', 'educ', 'resp_gend', 'workflag', 'work_outside', 'religion', 'caste']:
        person[f'{c}_clean'] = _clean_numeric(person[c])
    if include_proxy_features:
        for c in ['savings', 'shgparticipate', 'shg_no', 'savings_no']:
            person[f'{c}_clean'] = _clean_numeric(person[c])
    else:
        for c in ['savings', 'shgparticipate', 'shg_no', 'savings_no']:
            person[f'{c}_clean'] = np.nan

    agg = person.groupby(['village', 'adjmatrix_key'], as_index=False).agg(
        household_size=('pid', 'count'),
        mean_age=('age_clean', 'mean'),
        max_age=('age_clean', 'max'),
        max_educ=('educ_clean', 'max'),
        frac_female=('resp_gend_clean', lambda s: float((s == 2).mean())),
        any_workflag=('workflag_clean', lambda s: float((s == 1).any())),
        n_distinct_occupations=('occupation', lambda s: s.dropna().nunique()),
        any_work_outside=('work_outside_clean', lambda s: float((s > 0).any())),
    )

    mode_map = person.groupby(['village', 'adjmatrix_key']).apply(
        lambda g: pd.Series({
            'religion_mode': _mode_scalar(g['religion_clean']),
            'caste_mode': _mode_scalar(g['caste_clean']),
        })
    ).reset_index()
    agg = agg.merge(mode_map, on=['village', 'adjmatrix_key'], how='left')

    for c in ['household_size', 'mean_age', 'max_age', 'max_educ', 'frac_female',
              'any_workflag', 'n_distinct_occupations', 'any_work_outside',
              'religion_mode', 'caste_mode']:
        agg[f'{c}_missing'] = agg[c].isna().astype(float)

    if include_proxy_features:
        proxy = person.groupby(['village', 'adjmatrix_key'], as_index=False).agg(
            savings_mean=('savings_clean', 'mean'),
            shgparticipate_any=('shgparticipate_clean', lambda s: float((s == 1).any())),
            shg_no_mean=('shg_no_clean', 'mean'),
            savings_no_mean=('savings_no_clean', 'mean'),
        )
        for c in ['savings_mean', 'shgparticipate_any', 'shg_no_mean', 'savings_no_mean']:
            proxy[f'{c}_missing'] = proxy[c].isna().astype(float)
        agg = agg.merge(proxy, on=['village', 'adjmatrix_key'], how='left')

    full = hh[['village', 'adjmatrix_key']].merge(agg, on=['village', 'adjmatrix_key'], how='left')
    assert full.duplicated(subset=['village', 'adjmatrix_key']).sum() == 0

    num_cols = [
        'household_size', 'mean_age', 'max_age', 'max_educ', 'frac_female', 'any_workflag',
        'n_distinct_occupations', 'any_work_outside', 'religion_mode', 'caste_mode'
    ]
    if include_proxy_features:
        num_cols += ['savings_mean', 'shgparticipate_any', 'shg_no_mean', 'savings_no_mean']
    for c in num_cols:
        full[c] = pd.to_numeric(full[c], errors='coerce').fillna(0.0)
    return full


def make_folds(villages: Iterable[int], k: int, seed: int):
    rng = np.random.RandomState(seed)
    vs = np.array(sorted(villages), dtype=int)
    rng.shuffle(vs)
    return [vs[i::k] for i in range(k)]


def per_village_auroc(y, p, vid):
    vals = []
    for v in np.unique(vid):
        m = vid == v
        if 0 < y[m].sum() < m.sum():
            vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals)) if vals else np.nan


def degree_plus_neighbor_features(g, X):
    n = X.shape[0]
    rels = sorted({et[1] for et in g.edge_types})
    deg_blocks = []
    neigh_blocks = []
    for rel in rels:
        ei = g[N, rel, N].edge_index.numpy()
        A = np.zeros((n, n), dtype=np.float32)
        A[ei[0], ei[1]] = 1.0
        deg_blocks.append(A.sum(axis=1, keepdims=True))
        S = A @ X
        deg = A.sum(axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            M = S / deg
        M[deg[:, 0] == 0] = 0.0
        neigh_blocks.append(M)
    deg = np.hstack(deg_blocks) if deg_blocks else np.zeros((n, 0), dtype=np.float32)
    neigh = np.hstack(neigh_blocks) if neigh_blocks else np.zeros((n, 0), dtype=np.float32)
    total = deg.sum(axis=1, keepdims=True)
    return np.hstack([deg, total, total / max(n, 1)]), neigh


def make_model(name: str):
    if name == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return make_gb()


def evaluate_model(X, y, vid, model_name, seed):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    oof = np.zeros(len(y), dtype=np.float64)
    for test_v in make_folds(np.unique(vid), K, seed):
        te = np.isin(vid, test_v)
        model = make_model(model_name)
        model.fit(X[~te], y[~te])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return oof, roc_auc_score(y, oof), average_precision_score(y, oof), per_village_auroc(y, oof, vid)


def bootstrap_auc_diff(pred_a, pred_b, y, vid, n_boot=BOOTSTRAP_RESAMPLES, seed=0):
    rng = np.random.RandomState(seed)
    villages = np.unique(vid)
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(villages, size=len(villages), replace=True)
        keep = np.isin(vid, sampled)
        diffs.append(roc_auc_score(y[keep], pred_b[keep]) - roc_auc_score(y[keep], pred_a[keep]))
    diffs = np.asarray(diffs, dtype=np.float64)
    return float(np.mean(diffs)), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def run_experiment():
    data = torch.load(PROCESSED_PATH, weights_only=False)
    graphs = data['graphs']
    labeled = {v: g for v, g in graphs.items() if bool(g[N].has_label.all())}

    results = []
    oof_lookup = {}
    for include_proxy in [False, True]:
        hh_agg = build_household_aggregates(include_proxy)
        y_blocks = []
        vid_blocks = []
        per_village_X = {}
        for v in sorted(labeled):
            g = labeled[v]
            row = hh_agg[hh_agg['village'] == v].sort_values('adjmatrix_key').reset_index(drop=True)
            hh_mat = row[[c for c in row.columns if c not in {'village', 'adjmatrix_key'}]].to_numpy(dtype=np.float64)
            if hh_mat.size == 0:
                hh_mat = np.zeros((g[N].x.shape[0], 0), dtype=np.float64)
            assert hh_mat.shape[0] == g[N].x.shape[0], f'Village {v}: aggregate length mismatch'
            base = g[N].x.numpy()
            X_A = base
            X_B = np.hstack([base, hh_mat])
            deg, neigh = degree_plus_neighbor_features(g, X_B)
            X_C = np.hstack([X_B, deg])
            X_D = np.hstack([X_C, neigh])
            per_village_X[v] = {'A covariates': X_A, 'B + individual aggregates': X_B, 'C + degree': X_C, 'D + neighbor means': X_D}
            y_blocks.append(g[N].y.numpy().astype(np.float64))
            vid_blocks.append(np.full(len(g[N].y), v, dtype=int))
        Y = np.concatenate(y_blocks)
        VID = np.concatenate(vid_blocks)
        for level_name in LEVEL_NAMES:
            X_blocks = [per_village_X[v][level_name] for v in sorted(labeled)]
            X = np.vstack(X_blocks)
            for model_name in ['logreg', GB_NAME]:
                seed_preds = []
                seed_stats = []
                for seed in SEEDS:
                    oof, aur, apr, pva = evaluate_model(X, Y, VID, model_name, seed)
                    seed_preds.append(oof)
                    seed_stats.append((aur, apr, pva))
                oof_lookup[(level_name, model_name, include_proxy)] = np.mean(np.stack(seed_preds), axis=0)
                results.append({
                    'features': level_name,
                    'model': model_name,
                    'proxy': 'with proxy' if include_proxy else 'without proxy',
                    'AUROC_mean': float(np.mean([s[0] for s in seed_stats])),
                    'AUROC_std': float(np.std([s[0] for s in seed_stats], ddof=0)),
                    'AUPRC_mean': float(np.mean([s[1] for s in seed_stats])),
                    'AUPRC_std': float(np.std([s[1] for s in seed_stats], ddof=0)),
                    'PVA_mean': float(np.mean([s[2] for s in seed_stats])),
                    'PVA_std': float(np.std([s[2] for s in seed_stats], ddof=0)),
                })

    print(f'labeled households: {len(Y)}, villages: {len(np.unique(VID))}, prevalence: {Y.mean():.3f}')
    print(f'split: village-level {K}-fold, seeds {SEEDS}; gradient boosting = {GB_NAME}')
    print(f'(random-ranking reference: AUROC 0.500, AUPRC {Y.mean():.3f})\n')
    print(f"{'features':18s} {'model':10s} {'proxy':16s} {'AUROC':>14s} {'AUPRC':>14s} {'per-village AUROC':>18s}")
    for level_name in LEVEL_NAMES:
        for model_name in ['logreg', GB_NAME]:
            for r in [rr for rr in results if rr['features'] == level_name and rr['model'] == model_name]:
                print(f"{r['features']:18s} {r['model']:10s} {str(r['proxy']):16s} {r['AUROC_mean']:.3f}±{r['AUROC_std']:.3f}  {r['AUPRC_mean']:.3f}±{r['AUPRC_std']:.3f}  {r['PVA_mean']:.3f}±{r['PVA_std']:.3f}")

    print(f'\nbootstrap AUROC difference (consecutive ladder steps, {BOOTSTRAP_RESAMPLES} village resamples, 95% CI):')
    print(f"{'model':10s} {'proxy':16s} {'step':>16s} {'mean diff':>12s} {'95% CI':>20s}")
    for model_name in ['logreg', GB_NAME]:
        for include_proxy in [False, True]:
            for left, right in zip(LEVEL_NAMES[:-1], LEVEL_NAMES[1:]):
                mean_diff, ci = bootstrap_auc_diff(oof_lookup[(left, model_name, include_proxy)], oof_lookup[(right, model_name, include_proxy)], Y, VID)
                print(f"{model_name:10s} {('with proxy' if include_proxy else 'without proxy'):16s} {left[:10] + '->' + right[:10]:>16s} {mean_diff:>12.4f} {ci[0]:>8.4f}, {ci[1]:>8.4f}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open('w', encoding='utf-8') as handle:
        handle.write(f'labeled households: {len(Y)}, villages: {len(np.unique(VID))}, prevalence: {Y.mean():.3f}\n')
        handle.write(f'split: village-level {K}-fold, seeds {SEEDS}; gradient boosting = {GB_NAME}\n')
        handle.write(f'(random-ranking reference: AUROC 0.500, AUPRC {Y.mean():.3f})\n\n')
        handle.write(f"{'features':18s} {'model':10s} {'proxy':16s} {'AUROC':>14s} {'AUPRC':>14s} {'per-village AUROC':>18s}\n")
        for level_name in LEVEL_NAMES:
            for model_name in ['logreg', GB_NAME]:
                for r in [rr for rr in results if rr['features'] == level_name and rr['model'] == model_name]:
                    handle.write(f"{r['features']:18s} {r['model']:10s} {str(r['proxy']):16s} {r['AUROC_mean']:.3f}±{r['AUROC_std']:.3f}  {r['AUPRC_mean']:.3f}±{r['AUPRC_std']:.3f}  {r['PVA_mean']:.3f}±{r['PVA_std']:.3f}\n")
        handle.write(f'\nbootstrap AUROC difference (consecutive ladder steps, {BOOTSTRAP_RESAMPLES} village resamples, 95% CI):\n')
        handle.write(f"{'model':10s} {'proxy':16s} {'step':>16s} {'mean diff':>12s} {'95% CI':>20s}\n")
        for model_name in ['logreg', GB_NAME]:
            for include_proxy in [False, True]:
                for left, right in zip(LEVEL_NAMES[:-1], LEVEL_NAMES[1:]):
                    mean_diff, ci = bootstrap_auc_diff(oof_lookup[(left, model_name, include_proxy)], oof_lookup[(right, model_name, include_proxy)], Y, VID)
                    handle.write(f"{model_name:10s} {('with proxy' if include_proxy else 'without proxy'):16s} {left[:10] + '->' + right[:10]:>16s} {mean_diff:>12.4f} {ci[0]:>8.4f}, {ci[1]:>8.4f}\n")

if __name__ == '__main__':
    run_experiment()
