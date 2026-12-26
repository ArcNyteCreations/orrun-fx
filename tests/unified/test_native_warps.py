# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled deforms, sweeps, welds and NURBS surfaces against their numpy code (docs/plans/modeling-round-two.md
part E): the same distances, and at least three times as fast on a million points."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core import native
from orrunfx.fields import curves as CV
from orrunfx.unified import sdf_native as SN
from orrunfx.fields.core import deform as DF
from orrunfx.fields.core import nurbs as NB
from orrunfx.fields.core.band import BandStore
from orrunfx.fields.core.recipe import Recipe

pytestmark = pytest.mark.skipif(not native.has("SdfProgram"), reason="needs the compiled core")

BOX = {"kind": "box", "size": [0.3, 0.1, 0.12], "round": 0.01}
CURVE = CV.sample(CV.recalc([CV.point(p) for p in ([-0.2, 0, 0], [0, 0.05, 0.1], [0.1, -0.1, 0.05], [0.2, 0, 0])]),
                  resolution=8)[0].tolist()  # fmt: skip
rng = np.random.default_rng(5)
DEFORMS = {
    "bend": {"op": "bend", "angle": 70.0, "length": 0.3, "axis": 0, "toward": 2},
    "bend back": {"op": "bend", "angle": -40.0, "length": 0.3, "axis": 0, "toward": 1},
    "no bend": {"op": "bend", "angle": 0.0, "length": 0.3, "axis": 0},
    "twist": {"op": "twist", "angle": 400.0, "axis": 0},
    "taper": {"op": "taper", "amount": 2.0, "axis": 0},
    "stretch": {"op": "stretch", "factor": 1.7, "axis": 1},
    "stretch plain": {"op": "stretch", "factor": 0.6, "axis": 2, "volume": False},
    "wave": {"op": "wave", "amplitude": 0.01, "wavelength": 0.1, "axis": 0, "phase": 30.0},
    "lattice": {"op": "lattice", "lo": [-0.2] * 3, "hi": [0.2] * 3, "counts": [2, 3, 4],
                "offsets": rng.uniform(-0.03, 0.03, (24, 3)).tolist()},
    "curve": {"op": "curve", "points": CURVE, "axis": 0},
    "noise": {"op": "noise", "amplitude": 0.004, "scale": 0.05, "octaves": 4, "seed": 3},
    "image": {"op": "image", "amplitude": 0.004, "pixels": rng.uniform(0, 1, (9, 13)).tolist(), "extent": 0.4},
}  # fmt: skip
M = len(CURVE)
SWEEPS = {
    "pipe": {"radius": 0.02},
    "taper": {"radius": 0.03, "radii": np.linspace(1, 0.2, M).tolist()},
    "flat pipe": {"radius": 0.02, "caps": "flat"},
    "rail": {"profile": "rect", "width": 0.04, "height": 0.02, "round": 0.004, "tilts": np.linspace(0, 200, M).tolist()},
    "loop": {"profile": "rect", "width": 0.02, "height": 0.02, "cyclic": True, "points": CURVE + [CURVE[0]]},
    "trim": {"profile": "custom", "shape": [[0, 0], [0.03, 0], [0.02, 0.02], [0, 0.03]]},
}  # fmt: skip
WAVY = {**NB.sheet(0.3, 0.3, 5, 6), "thickness": 0.01}
WAVY["points"] = [[x, y, 0.05 * np.sin(9 * x) * np.cos(8 * y), 1 + 0.5 * (i % 3)]
                  for i, (x, y, _z, _w) in enumerate(WAVY["points"])]  # fmt: skip
SURFACES = {"sphere": NB.sphere(0.12), "torus": NB.torus(0.12, 0.04), "tube": {**NB.tube(0.1, 0.2), "thickness": 0.01},
            "sheet": WAVY}  # fmt: skip


def _model(kind, spec):
    r = Recipe()
    if kind == "band":
        r.nodes = {"b": BOX, "d": {"kind": "band", "child": "b", "band": BAND.register()}}
        r.root = "d"
    elif kind == "deform":
        r.nodes = {"b": BOX, "d": {"kind": "deform", "child": "b", **spec}}
        r.root = "d"
    elif kind == "weld":
        r.nodes = {"a": {"kind": "box", "size": [0.4, 0.4, 0.02], "transform": {"translate": [0, 0, -0.01]}},
                   "b": {"kind": "box", "size": [0.4, 0.02, 0.2], "transform": {"translate": [0, -0.01, 0.1]}},
                   "w": {"kind": "weld", "children": ["a", "b"], **spec}}  # fmt: skip
        r.root = "w"
    else:
        r.nodes = {"s": {"kind": kind, "transform": {"translate": [0.01, 0, 0], "rotate": [10, 20, 0]}, **spec}}
        r.root = "s"
    return r


WELD = {"seam": [[x, 0.0, 0.0] for x in np.linspace(-0.18, 0.18, 60)], "leg": 0.02, "convexity": 0.002, "pitch": 0.006,
        "ripple": 0.0006, "crater": 0.002, "ramp": 0.02}  # fmt: skip
_KEYS = rng.integers(-3, 4, (60, 3))
BAND = BandStore(0.01, {tuple(int(v) for v in k): rng.normal(0, 0.003, (8, 8, 8)).astype(np.float32) for k in _KEYS})
CASES = ([("band", "tiles", {})] + [("deform", k, v) for k, v in DEFORMS.items()] + [("sweep", k, {"points": CURVE, **v}) for k, v in SWEEPS.items()]
         + [("nurbs", k, v) for k, v in SURFACES.items()] + [("weld", "bead", WELD)])  # fmt: skip


def _compiled(r):
    if any(n["kind"] == "band" for n in r.nodes.values()):  # built into bricks by the core, read by the recipe
        assert SN.warped(r) is None
        return native._core.SdfProgram(SN.compile_model(r), None).eval
    fast = SN.warped(r)
    assert fast is not None
    return fast


def _points(n, seed=0):
    return np.random.default_rng(seed).uniform(-0.3, 0.3, (n, 3))


def _curve_answers(p):
    """What the curve deform gives through each point's nearest and second nearest segment, where the two are as near
    (outside a corner, a point is nearest to the corner both share): which one is used there is down to the last bit
    of rounding, so either is right."""
    a, b = np.array(CURVE[:-1]), np.array(CURVE[1:])
    n = np.linalg.norm(b - a, axis=1)
    t = (b - a) / n[:, None]
    rel = p[:, None] - a
    lo, hi = np.zeros(len(n)), n.copy()
    lo[0], hi[-1] = -np.inf, np.inf
    off = rel - np.clip((rel * t).sum(2), lo, hi)[..., None] * t
    d = (off * off).sum(2)
    near = np.argsort(d, axis=1)[:, :2]
    row = np.arange(len(p))
    d0, d1 = d[row, near[:, 0]], d[row, near[:, 1]]
    near[d1 - d0 > 1e-14 * d0, 1] = near[d1 - d0 > 1e-14 * d0, 0]
    _T, N, B, s0 = DF.curve_frames(np.array(CURVE))
    child = Recipe()
    child.nodes, child.root = {"b": BOX}, "b"
    out = []
    for j in near.T:
        o = off[row, j]
        along = np.clip((rel * t).sum(2), lo, hi)[row, j]
        q = np.stack([s0[j] + along, (o * N[j]).sum(1), (o * B[j]).sum(1)], 1)
        by = 1.0 / np.maximum(1.0 - DF.curve_curvature(np.array(CURVE)) * np.sqrt(d[row, j]), 0.1)
        out.append(child.distance(q) / by)
    return out


@pytest.mark.parametrize("kind,name,spec", CASES, ids=[f"{k}-{n}" for k, n, _ in CASES])
def test_the_core_gives_the_recipes_distances(kind, name, spec):
    r = _model(kind, spec)
    fast = _compiled(r)
    p = _points(100_000 if kind != "nurbs" else 20_000)
    err = np.abs(fast(p) - r.distance(p))
    if (kind, name) == ("deform", "curve"):
        err = np.min([err] + [np.abs(fast(p) - a) for a in _curve_answers(p)], axis=0)
    tol = 1e-7 if kind == "nurbs" or name == "lattice" else 1e-9  # worked out by iterating
    assert err.max() <= tol, f"{err.max():.2e} at {p[err.argmax()]}"


SPEED = [c for c in CASES if c[1] in ("twist", "lattice", "curve", "noise", "pipe", "rail", "bead", "sphere")]


@pytest.mark.parametrize("kind,name,spec", SPEED, ids=[c[1] for c in SPEED])
def test_a_million_points_are_three_times_as_fast(kind, name, spec):
    r = _model(kind, spec)
    fast = SN.warped(r)
    p = _points(1_000_000)
    t0 = time.perf_counter()
    fast(p)
    t1 = time.perf_counter()
    n = 100_000 if kind in ("nurbs", "sweep") else 1_000_000  # the slow ones in numpy: a tenth of the points
    r.distance(p[:n])
    old = (time.perf_counter() - t1) * len(p) / n
    print(f"{name}: {old:.2f} s -> {t1 - t0:.2f} s, {old / (t1 - t0):.1f}x")
    check_speed(old >= 3.0 * (t1 - t0), f"{name}: {old:.2f} s in numpy, {t1 - t0:.2f} s compiled")
