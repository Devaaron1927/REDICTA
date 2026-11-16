import numpy as np
import torch
from collections import defaultdict

D = torch.load("data/processed/villages.pt", weights_only=False)
graphs, cols = D["graphs"], D["feature_cols"]
N = "household"
labeled = {v: g for v, g in graphs.items() if bool(g[N].has_label.all())}

print(f"villages: {len(graphs)} total, {len(labeled)} labeled")
print(f"households: {sum(g[N].x.shape[0] for g in graphs.values())} total, "
      f"{sum(g[N].x.shape[0] for g in labeled.values())} labeled")
print(f"feature dim: {len(cols)}")

# 1. edges per relation (undirected count = entries / 2), over all villages
rels = sorted({et[1] for g in graphs.values() for et in g.edge_types})
print("\n== edges per relation (undirected, all villages) ==")
for r in rels:
    e = sum(g[N, r, N].edge_index.shape[1] for g in graphs.values()) // 2
    print(f"{r:15s} {e}")

# 2. take-up overall + leader effect
y = torch.cat([g[N].y for g in labeled.values()]).numpy()
li = cols.index("leader")
lead = torch.cat([g[N].x[:, li] for g in labeled.values()]).numpy()
print(f"\n== take-up ==\noverall rate: {y.mean():.3f}  (n={len(y)})")
print(f"leader households: {int(lead.sum())}  take-up leaders={y[lead==1].mean():.3f}  "
      f"non-leaders={y[lead==0].mean():.3f}")

# 3. homophily per relation: P(neighbor label == my label), and
#    P(neighbor adopted | I adopted) vs base rate
print("\n== label homophily per relation (labeled villages) ==")
print(f"{'relation':15s} {'edges':>7s} {'same-label':>11s} {'P(nbr=1|me=1)':>14s} {'P(nbr=1|me=0)':>14s}")
for r in rels:
    same = tot = a11 = a1 = a01 = a0 = 0
    for g in labeled.values():
        ei = g[N, r, N].edge_index
        if ei.shape[1] == 0:
            continue
        yy = g[N].y
        ys, yd = yy[ei[0]], yy[ei[1]]
        tot += ei.shape[1]
        same += int((ys == yd).sum())
        a1 += int((ys == 1).sum()); a11 += int(((ys == 1) & (yd == 1)).sum())
        a0 += int((ys == 0).sum()); a01 += int(((ys == 0) & (yd == 1)).sum())
    print(f"{r:15s} {tot//2:7d} {same/max(tot,1):11.3f} {a11/max(a1,1):14.3f} {a01/max(a0,1):14.3f}")

# 4. relation overlap (Jaccard of edge sets), pooled over villages
print("\n== relation overlap (Jaccard) ==")
sets = {r: set() for r in rels}
for v, g in graphs.items():
    for r in rels:
        ei = g[N, r, N].edge_index
        for a, b in ei.t().tolist():
            if a < b:
                sets[r].add((v, a, b))
print(" " * 15 + " ".join(f"{r[:6]:>6s}" for r in rels))
for r1 in rels:
    row = []
    for r2 in rels:
        u = len(sets[r1] | sets[r2])
        row.append(f"{len(sets[r1] & sets[r2]) / u if u else 0:6.2f}")
    print(f"{r1:15s}" + " ".join(row))

# 5. degree vs take-up (all relations pooled)
print("\n== degree vs take-up ==")
deg_all, y_all = [], []
for g in labeled.values():
    n = g[N].x.shape[0]
    d = torch.zeros(n)
    for et in g.edge_types:
        ei = g[et].edge_index
        d.scatter_add_(0, ei[1], torch.ones(ei.shape[1]))
    deg_all.append(d); y_all.append(g[N].y)
d = torch.cat(deg_all).numpy(); yy = torch.cat(y_all).numpy()
qs = np.quantile(d, [0, .25, .5, .75, 1.0])
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (d >= lo) & (d <= hi)
    print(f"degree [{lo:5.1f},{hi:5.1f}]  n={m.sum():5d}  take-up={yy[m].mean():.3f}")

# 6. per-village rate spread
rates = np.array([g[N].y.float().mean().item() for g in labeled.values()])
print(f"\nper-village take-up: min={rates.min():.3f} median={np.median(rates):.3f} max={rates.max():.3f}")