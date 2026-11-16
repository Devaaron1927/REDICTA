import sys
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    from xgboost import XGBClassifier

    def make_gb():
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss", n_jobs=4, verbosity=0)
    GB_NAME = "xgboost"
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier

    def make_gb():
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300)
    GB_NAME = "hist_gb"

N = "household"
CAP = 10.0
SEEDS = [13, 17, 23, 29, 31]
K = 5

D = torch.load("data/processed/villages.pt", weights_only=False)
graphs, cols = D["graphs"], D["feature_cols"]
labeled = {v: g for v, g in graphs.items() if bool(g[N].has_label.all())}
LI = cols.index("leader")


def village_features(g):
    x = g[N].x.numpy()
    n = x.shape[0]
    leader = x[:, LI]
    rels = sorted({et[1] for et in g.edge_types})
    deg, nbr_leader = [], []
    union = np.zeros((n, n), dtype=np.float32)
    for r in rels:
        ei = g[N, r, N].edge_index.numpy()
        A = np.zeros((n, n), dtype=np.float32)
        A[ei[0], ei[1]] = 1.0
        deg.append(A.sum(1))
        nbr_leader.append(A @ leader)
        union = np.maximum(union, A)
    deg = np.stack(deg, 1)                       # n x 12
    nbr_leader = np.stack(nbr_leader, 1)         # n x 12
    tot_deg = deg.sum(1, keepdims=True)

    lead_idx = np.where(leader == 1)[0]
    if len(lead_idx) == 0:
        dist = np.full(n, CAP)
    else:
        Dm = shortest_path(csr_matrix(union), method="D", unweighted=True, indices=lead_idx)
        dist = Dm.min(0)
        dist[~np.isfinite(dist)] = CAP
        dist = np.minimum(dist, CAP)

    f_deg = np.hstack([deg, tot_deg, tot_deg / n])
    f_lead = np.hstack([nbr_leader, nbr_leader.sum(1, keepdims=True), dist[:, None]])
    return x, f_deg, f_lead


X_cov, X_deg, X_lead, Y, VID = [], [], [], [], []
for v, g in labeled.items():
    a, b, c = village_features(g)
    X_cov.append(a); X_deg.append(b); X_lead.append(c)
    Y.append(g[N].y.numpy()); VID.append(np.full(len(a), v))
X_cov, X_deg, X_lead = map(np.vstack, (X_cov, X_deg, X_lead))
Y, VID = np.concatenate(Y), np.concatenate(VID)

FEATURE_SETS = {
    "A covariates": X_cov,
    "B + degree": np.hstack([X_cov, X_deg]),
    "C + leader-graph": np.hstack([X_cov, X_deg, X_lead]),
    "D graph only": np.hstack([X_deg, X_lead, X_cov[:, [LI]]]),
}
MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    GB_NAME: make_gb,
}


def make_folds(villages, k, seed):
    rng = np.random.RandomState(seed)
    vs = np.array(sorted(villages))
    rng.shuffle(vs)
    return [vs[i::k] for i in range(k)]


def per_village_auroc(y, p, vid):
    out = []
    for v in np.unique(vid):
        m = vid == v
        if 0 < y[m].sum() < m.sum():
            out.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(out))


print(f"labeled households: {len(Y)}, villages: {len(labeled)}, prevalence: {Y.mean():.3f}")
print(f"split: village-level {K}-fold, seeds {SEEDS}; gradient boosting = {GB_NAME}")
print(f"(random-ranking reference: AUROC 0.500, AUPRC {Y.mean():.3f})\n")
print(f"{'features':18s} {'model':9s} {'AUROC':>14s} {'AUPRC':>14s} {'per-village AUROC':>18s}")

for fs_name, X in FEATURE_SETS.items():
    for m_name, mk in MODELS.items():
        aur, apr, pva = [], [], []
        for seed in SEEDS:
            oof = np.zeros(len(Y))
            for test_v in make_folds(labeled.keys(), K, seed):
                te = np.isin(VID, test_v)
                model = mk()
                model.fit(X[~te], Y[~te])
                oof[te] = model.predict_proba(X[te])[:, 1]
            aur.append(roc_auc_score(Y, oof))
            apr.append(average_precision_score(Y, oof))
            pva.append(per_village_auroc(Y, oof, VID))
        print(f"{fs_name:18s} {m_name:9s} "
              f"{np.mean(aur):.3f}±{np.std(aur):.3f}  "
              f"{np.mean(apr):.3f}±{np.std(apr):.3f}  "
              f"{np.mean(pva):.3f}±{np.std(pva):.3f}")
        