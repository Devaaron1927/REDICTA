import sys
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(sys.argv[1])
idx = {p.name: p for p in root.rglob("*") if p.is_file()}

hh = pd.read_stata(idx["household_characteristics.dta"], convert_categoricals=False)
h1 = hh[hh["village"] == 1].sort_values("adjmatrix_key")
print("hh rows:", len(h1))
print("adjmatrix_key first/last:", h1["adjmatrix_key"].iloc[0], h1["adjmatrix_key"].iloc[-1])
print("HHnum_in_village first/last:", h1["HHnum_in_village"].iloc[0], h1["HHnum_in_village"].iloc[-1])
print("hhid first 5:", h1["hhid"].head().tolist())

p = idx["key_HH_vilno_1.csv"]
raw = p.read_text().splitlines()
print("\nkey file lines:", len(raw))
print("first 8:", raw[:8])
print("last 8:", raw[-8:])

    key_p = idx.get(f"key_HH_vilno_{v}.csv")
    if key_p is not None and key_p.stat().st_size > 0:
        key = np.loadtxt(key_p, delimiter=",").astype(int).ravel()
        assert len(key) == n, f"village {v}: key length {len(key)} vs {n} households"
        assert (key == hh["HHnum_in_village"].to_numpy()).all(), \
            f"village {v}: key file disagrees with HHnum_in_village order"