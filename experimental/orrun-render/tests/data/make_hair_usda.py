"""Writes hair_small.usda for test_strands.py: a small groom exported by the hair tool's own USD writer
(``orrunfx.hair.usd.write_hair_usda``): 60 curly hairs of 9 points with two pigments (cubic Catmull-Rom
BasisCurves, widths per point, melanin per curve) and 2 feathers (a ribbon mesh, which strands leave out).
Run from the main repo:

    PYTHONPATH=src python experimental/orrun-render/tests/data/make_hair_usda.py experimental/orrun-render/tests/data
"""
import sys
from pathlib import Path

import numpy as np
from orrunfx.hair.strands import Strands
from orrunfx.hair.usd import write_hair_usda

rng = np.random.default_rng(3)
pts, counts, width, kind = [], [], [], []
for i in range(62):
    feather = i >= 60
    n = 9
    root = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 1.0])
    t = np.linspace(0.0, 1.0, n)[:, None]
    ph = rng.uniform(0, 2 * np.pi)
    curl = 0.006 * np.column_stack([np.cos(ph + 9 * t[:, 0]), np.sin(ph + 9 * t[:, 0]), np.zeros(n)])
    pts.append(root + t * np.array([0.0, 0.02, 0.12]) + curl * t)
    counts.append(n)
    r0, r1 = (1e-3, 0.2e-3) if feather else (60e-6, 30e-6)
    width.append(np.linspace(r0, r1, n))
    kind.append("feather" if feather else "hair")
P = np.concatenate(pts).astype(np.float32)
S = len(counts)
st = Strands(P, np.array(counts, np.int32), np.concatenate(width).astype(np.float32),
             np.tile([[1.0, 0.0, 0.0]], (len(P), 1)).astype(np.float32), np.array(kind, dtype=object),
             np.full((S, 3), -1, np.int64), np.zeros((S, 3), np.float32), np.arange(S, dtype=np.int64),
             prim_extra={"melanin": np.where(np.arange(S) < 30, 0.3, 0.7), "melanin_redness": np.full(S, 0.4)})
out = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / "hair_small.usda"
print(write_hair_usda(out, [(1.0, st)], name="groom"))
