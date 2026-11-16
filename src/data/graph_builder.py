from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

NODE = "household"
RELATIONS = ["borrowmoney", "giveadvice", "helpdecision", "keroricecome",
             "keroricego", "lendmoney", "medic", "nonrel", "rel",
             "templecompany", "visitcome", "visitgo"]
# 12 single relations. (allVillageRelationships = union of these; andRelationships = empty/broken)

NUM_COLS = ["rooftype1", "rooftype2", "rooftype3", "rooftype4", "rooftype5",
            "room_no", "bed_no", "electricity", "latrine", "ownrent",
            "hhSurveyed", "leader"]
CAT_COLS = ["hohreligion", "castesubcaste"]


def index_files(root: Path) -> dict:
    idx = {}
    for p in root.rglob("*"):
        if p.is_file():
            idx.setdefault(p.name, p)
    return idx


def load_households(idx: dict) -> pd.DataFrame:
    return pd.read_stata(idx["household_characteristics.dta"], convert_categoricals=False)


def load_labels(idx: dict, v: int):
    p = idx.get(f"MF{v}.csv")
    if p is None:
        return None
    return np.loadtxt(p, delimiter=",").astype(int).ravel()


def _clean_cat(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().replace({"": "UNK", "nan": "UNK"})


def build_features(hh: pd.DataFrame, cat_levels: dict) -> pd.DataFrame:
    X = hh[NUM_COLS].apply(pd.to_numeric, errors="coerce")
    miss = X.isna().astype(float).add_suffix("_missing")   # keep ALL flags -> constant width
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    cats = []
    for c in CAT_COLS:
        s = pd.Categorical(_clean_cat(hh[c]), categories=cat_levels[c])
        cats.append(pd.get_dummies(s, prefix=c).astype(float))
    return pd.concat([X.reset_index(drop=True)] + cats + [miss.reset_index(drop=True)], axis=1)


def global_cat_levels(hh_all: pd.DataFrame, min_count: int = 30) -> dict:
    levels = {}
    for c in CAT_COLS:
        vc = _clean_cat(hh_all[c]).value_counts()
        keep = list(vc[vc >= min_count].index)
        if "UNK" not in keep:
            keep.append("UNK")
        levels[c] = keep + ["OTHER"]
    return levels


def build_village_graph(v: int, idx: dict, hh_all: pd.DataFrame, cat_levels: dict):
    hh = hh_all[hh_all["village"] == v].sort_values("adjmatrix_key").reset_index(drop=True)
    n = len(hh)

    # alignment check 1: adjmatrix_key is the matrix row index (1..n)
    assert (hh["adjmatrix_key"].to_numpy() == np.arange(1, n + 1)).all(), \
        f"village {v}: adjmatrix_key is not 1..n"

    # alignment check 2: key file lists HHnum_in_village in matrix order
    key_p = idx.get(f"key_HH_vilno_{v}.csv")
    if key_p is not None and key_p.stat().st_size > 0:
        key = np.loadtxt(key_p, delimiter=",").astype(int).ravel()
        assert len(key) == n, f"village {v}: key length {len(key)} vs {n} households"
        assert (key == hh["HHnum_in_village"].to_numpy()).all(), \
            f"village {v}: key file disagrees with HHnum_in_village order"

    hh2 = hh.copy()
    for c in CAT_COLS:
        s = _clean_cat(hh2[c])
        hh2[c] = s.where(s.isin(cat_levels[c]), "OTHER")
    feats = build_features(hh2, cat_levels)

    data = HeteroData()
    data[NODE].x = torch.tensor(feats.to_numpy(dtype=np.float32))
    data[NODE].village = torch.full((n,), v, dtype=torch.long)
    data[NODE].hhid = torch.tensor(hh["hhid"].to_numpy(dtype=np.int64))

    y = load_labels(idx, v)
    if y is not None:
        assert len(y) == n, f"village {v}: {len(y)} labels vs {n} households"
        data[NODE].y = torch.tensor(y)
        data[NODE].has_label = torch.ones(n, dtype=torch.bool)
    else:
        data[NODE].y = torch.full((n,), -1, dtype=torch.long)
        data[NODE].has_label = torch.zeros(n, dtype=torch.bool)

    for rel in RELATIONS:
        A = np.loadtxt(idx[f"adj_{rel}_HH_vilno_{v}.csv"], delimiter=",")
        assert A.shape == (n, n), f"village {v} {rel}: {A.shape} vs {n}"
        src, dst = np.nonzero(A)
        keep = src != dst
        data[NODE, rel, NODE].edge_index = torch.tensor(
            np.stack([src[keep], dst[keep]]), dtype=torch.long)
    return data, list(feats.columns)


def build_all(root: str, out_dir: str = "data/processed"):
    root = Path(root)
    idx = index_files(root)
    hh_all = load_households(idx)
    levels = global_cat_levels(hh_all)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    graphs, cols = {}, None
    for v in sorted(hh_all["village"].unique()):
        g, cols_v = build_village_graph(int(v), idx, hh_all, levels)
        if cols is None:
            cols = cols_v
        assert cols_v == cols, f"village {v}: feature columns differ"
        graphs[int(v)] = g
    torch.save({"graphs": graphs, "feature_cols": cols, "cat_levels": levels},
               out / "villages.pt")

    # quick label summary
    rates = []
    for v, g in graphs.items():
        h = g[NODE]
        if bool(h.has_label.all()):
            rates.append((v, int(h.y.numel()), float(h.y.float().mean())))
    if rates:
        r = np.array([x[2] for x in rates])
        print(f"labeled villages: {len(rates)}; take-up rate min/mean/max = "
              f"{r.min():.3f}/{r.mean():.3f}/{r.max():.3f}")
        print("unique label values:",
              sorted({int(u) for g in graphs.values() if bool(g[NODE].has_label.all())
                      for u in g[NODE].y.unique().tolist()}))
    return graphs


if __name__ == "__main__":
    import sys
    g = build_all(sys.argv[1])
    print(f"built {len(g)} villages")