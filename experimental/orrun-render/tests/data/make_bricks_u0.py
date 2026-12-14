"""Writes bricks_u0.npz for test_field.py: the U0 reference objects (``orrunfx.unified.baseline.reference_field``,
``hard`` and ``smooth``) as brick sets at 64 cells along the longest side, plus probe rays with their true hits on
the exact field. Run from the main repo (needs orrunfx and its character core, ``pip install ./packages/splatchar``):

    PYTHONPATH=src:experimental/orrun-render/src python experimental/orrun-render/tests/data/make_bricks_u0.py \
        experimental/orrun-render/tests/data

The bricks come from ``orrunrender.field.from_sdf`` (the stand-in for the U1 writer); FR3 replaces them with a
store written by U1 itself. True hits: sphere tracing on the exact field with steps of distance / Lipschitz, then
bisection to 1e-9 m; true normals by central differences (1e-5 m)."""
import sys
from pathlib import Path

import numpy as np
from orrunfx.unified.baseline import reference_field
from orrunrender import field as F

CELLS = 64
RES = 32
VIEWS = {"hard": ([1.3, -1.1, 0.9], [0.0, 0.0, 0.0]), "smooth": ([0.9, -1.2, 0.8], [0.05, 0.0, 0.0])}


def true_hits(f, o, d, tmax=5.0):
    lip = max(f.lipschitz(), 1.0)
    t = np.zeros(len(o))
    alive = np.ones(len(o), bool)
    hit = np.zeros(len(o), bool)
    for _ in range(4000):
        if not alive.any():
            break
        i = np.nonzero(alive)[0]
        dist = f.distance(o[i] + d[i] * t[i, None])
        close = dist < 1e-7
        hit[i[close]] = True
        alive[i[close]] = False
        t[i[~close]] += np.maximum(dist[~close] / lip, 1e-7)
        gone = t > tmax
        alive &= ~gone
    t = np.where(hit, t, np.inf)
    # refine: bracket [t - 1e-5, t + 1e-5] and bisect on the sign
    i = np.nonzero(hit)[0]
    lo, hi = t[i] - 2e-5, t[i] + 2e-5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        inside = f.distance(o[i] + d[i] * mid[:, None]) < 0
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid)
    t[i] = 0.5 * (lo + hi)
    n = np.zeros_like(o)
    p = o[i] + d[i] * t[i, None]
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1e-5
        n[i, k] = (f.distance(p + e) - f.distance(p - e)) / 2e-5
    n[i] /= np.linalg.norm(n[i], axis=1, keepdims=True)
    return t, n


def main(out: Path):
    arrays = {}
    for name in ("hard", "smooth"):
        f = reference_field(name)
        lo, hi = f.bounds()
        cell = float((hi - lo).max() / CELLS)
        bs = F.from_sdf(f.distance, lo, hi, cell, lipschitz=f.lipschitz())
        arrays.update(F.to_arrays(bs, f"{name}/"))
        eye, target = VIEWS[name]
        o, d = F.camera_rays(eye, target, RES)
        t, n = true_hits(f, o, d)
        arrays[f"{name}/rays.o"] = o
        arrays[f"{name}/rays.d"] = d
        arrays[f"{name}/true.t"] = t
        arrays[f"{name}/true.n"] = n
        print(name, "cell", cell, "bricks", [len(lv) for lv in bs.levels], "bytes", bs.nbytes(),
              "true hits", int(np.isfinite(t).sum()))
    np.savez_compressed(out / "bricks_u0.npz", **arrays)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
