"""Writes splats_v1.npz (and the decode Orrun FX expects) for test_splatfile.py. Run from the main repo:
python experimental/orrun-render/tests/data/make_splats_v1.py experimental/orrun-render/tests/data"""
import numpy as np, sys
from orrunfx.core.splatstore import SplatStore, save
rng = np.random.default_rng(42)
n = 240
p = rng.uniform(-0.3, 0.3, (n, 3)).astype(np.float32) + np.float32([0, 0, 1])
s = np.exp(rng.uniform(np.log(1e-3), np.log(2e-2), (n, 3))).astype(np.float32)
kind = np.where(np.arange(n) % 6 == 0, 3, 0)
s[kind == 0, 2] = 0  # surfels
r = rng.normal(size=(n, 4)).astype(np.float32)
c = rng.uniform(0, 1, (n, 3)).astype(np.float32)
o = rng.uniform(0, 1, n).astype(np.float32)
shell = rng.integers(0, 2, n)
mat = rng.integers(0, 3, n)
hair = np.full((n, 5), np.nan, np.float32)
hair[kind == 3] = rng.uniform([0, 0, 0.2, 0.2, 2], [1, 1, 0.5, 0.5, 3], ((kind == 3).sum(), 5))
store = SplatStore.pack(p, s, r, c, o, mat, shell, kind, hair=hair, positions="q16", chunk=64)
out = sys.argv[1]
save(store, out + "/splats_v1.npz")
exp = {}
for name, b in (("surface", store.surface), ("hair", store.hair)):
    u = b.unpack()
    for k, v in u.items():
        exp[f"{name}.{k}"] = v
np.savez_compressed(out + "/splats_v1_expected.npz", **exp)
