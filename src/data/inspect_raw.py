import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("reports/raw_inspection_v2.txt")
out_path.parent.mkdir(parents=True, exist_ok=True)
out = open(out_path, "w", encoding="utf-8")
t0 = time.time()


def log(*a):
    print(*a, file=out, flush=True)
    print(*a)


# index every file once by name (fast, no reading)
index = {}
for p in root.rglob("*"):
    if p.is_file():
        index.setdefault(p.name, p)


def raw_head(p, n=4):
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    return len(lines), lines[:n]


def section(title):
    log(f"\n=== {title}  (t={time.time()-t0:.1f}s) ===")


# ---------- 1. household_characteristics ----------
section("household_characteristics.dta")
try:
    hh = pd.read_stata(index["household_characteristics.dta"], convert_categoricals=False)
    log("shape:", hh.shape)
    log("columns:", list(hh.columns))
    with pd.option_context("display.width", 220, "display.max_columns", 14):
        log(hh.iloc[:3, :14].to_string())
    vcol = next((c for c in hh.columns if c.lower() in {"village", "vilno", "village_id"}), None)
    if vcol:
        vc = hh[vcol].value_counts().sort_index()
        log(f"\nvillage column = {vcol!r}: {vc.size} villages, households per village min/median/max = "
            f"{vc.min()}/{int(vc.median())}/{vc.max()}")
    miss = hh.isna().mean().sort_values(ascending=False).head(12)
    log("\ntop missing fractions:\n" + miss.to_string())
except Exception as e:
    log("FAILED:", repr(e))

# ---------- 2. individual_characteristics (columns only) ----------
section("individual_characteristics.dta (columns only)")
try:
    ind = pd.read_stata(index["individual_characteristics.dta"], convert_categoricals=False)
    log("shape:", ind.shape)
    log("columns:", list(ind.columns))
    del ind
except Exception as e:
    log("FAILED:", repr(e))

# ---------- 3. one village in detail ----------
V = 1
section(f"village {V}: key, labels, covariates, leader")
for name in [f"key_HH_vilno_{V}.csv", f"MF{V}.csv", f"hhcovariates{V}.csv",
             f"HHhasALeader{V}.csv", f"inGiant{V}.csv"]:
    p = index.get(name)
    if p is None:
        log(f"{name}: NOT FOUND")
        continue
    n, head = raw_head(p)
    log(f"{name}: {n} lines; first lines: {head}")

section(f"village {V}: HH adjacency matrices")
rels = ["borrowmoney", "giveadvice", "helpdecision", "keroricecome", "keroricego",
        "lendmoney", "medic", "nonrel", "rel", "templecompany", "visitcome", "visitgo",
        "allVillageRelationships", "andRelationships"]
for r in rels:
    p = index.get(f"adj_{r}_HH_vilno_{V}.csv")
    if p is None:
        log(f"{r}: NOT FOUND")
        continue
    try:
        A = np.loadtxt(p, delimiter=",")
        log(f"{r:26s} shape={A.shape} density={np.count_nonzero(A)/A.size:.4f} "
            f"symmetric={np.allclose(A, A.T)} diag_nonzero={int(np.count_nonzero(np.diag(A)))} "
            f"binary={bool(np.isin(A, [0, 1]).all())} edges={int(np.count_nonzero(A))}")
    except Exception as e:
        log(f"{r}: FAILED {e!r}")

# ---------- 4. which villages have what ----------
section("coverage")
def vills(prefix, suffix=".csv"):
    out = []
    for name in index:
        if name.startswith(prefix) and name.endswith(suffix):
            core = name[len(prefix):-len(suffix)]
            if core.isdigit():
                out.append(int(core))
    return sorted(out)

mf = vills("MF")
log(f"villages with MF*.csv labels: {len(mf)} -> {mf}")
log(f"villages with HH adjacency (borrowmoney): {len(vills('adj_borrowmoney_HH_vilno_'))}")
log(f"villages with hhcovariates*.csv: {len(vills('hhcovariates'))}")

out.close()
print("\nWrote", out_path)