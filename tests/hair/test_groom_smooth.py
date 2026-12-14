# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H8b: the Smooth groom brush evens out fibre shapes under the stroke and nothing else."""

import numpy as np

from orrunfx.core.commands import Engine
from orrunfx.hair import Strands
from orrunfx.hair.field import Stroke
from orrunfx.hair.smooth import smooth_paths


def _groom(e: Engine) -> None:
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 0]})
    e.create_node("hair_roots", "roots", {"count": 1500, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.08})
    e.create_node("groom_strokes", "gs")
    e.connect("head", "geometry", "roots", "skin")
    e.connect("roots", "roots", "groom", "roots")
    e.connect("head", "geometry", "groom", "skin")
    e.connect("gs", "strokes", "groom", "strokes")


def _arc(a0, a1, n=10, y=0.0):
    a = np.linspace(a0, a1, n)
    return [[0.1 * np.sin(t), y, 0.1 * np.cos(t)] for t in a]


def _roughness(st: Strands, near: np.ndarray) -> float:
    """Mean angle (deg) between each fibre's tip direction and its 8 nearest neighbours', for fibres in near."""
    from scipy.spatial import cKDTree

    G = st.grid()
    roots = G[:, 0]
    tip = G[:, -1] - roots
    tip /= np.linalg.norm(tip, axis=1, keepdims=True)
    _, nb = cKDTree(roots).query(roots[near], k=9)
    c = np.clip(np.einsum("mc,mkc->mk", tip[near], tip[nb[:, 1:]]), -1, 1)
    return float(np.degrees(np.arccos(c)).mean())


def test_smooth_paths_unit():
    rng = np.random.default_rng(0)
    S, n = 400, 9
    pos = np.c_[rng.uniform(-0.05, 0.05, (S, 2)), np.zeros(S)]
    nrm = np.tile([0.0, 0.0, 1.0], (S, 1))
    d = np.c_[rng.normal(0, 0.6, (S, 2)), np.ones(S)]  # messy directions
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    P = pos[:, None] + np.linspace(0, 0.04, n)[None, :, None] * d[:, None]
    stroke = Stroke(np.array([[-0.05, 0, 0], [0.0, 0, 0]]), 0.02, 1.0, brush="smooth")
    out, touched = smooth_paths(P, pos, nrm, [stroke])
    assert 0 < touched.sum() < S
    assert np.array_equal(out[~touched], P[~touched])  # outside the brush: untouched, bit for bit
    L0 = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)
    L1 = np.linalg.norm(np.diff(out, axis=1), axis=2).sum(1)
    assert np.allclose(L0, L1, rtol=1e-9)  # lengths kept exactly
    assert np.array_equal(out[:, 0], P[:, 0])  # roots stay
    core = np.linalg.norm(pos[:, :2] - [-0.025, 0.0], axis=1) < 0.01  # well inside the brush
    spread = lambda Q: np.var((Q[core, -1] - Q[core, 0])[:, :2], axis=0).sum()
    assert spread(out) < 0.5 * spread(P)
    # chunked (bounded memory) gives the same result; a negative strength smooths the same as a positive one
    import orrunfx.hair.smooth as SM

    old, SM.CHUNK = SM.CHUNK, 7
    try:
        chunked, _ = smooth_paths(P, pos, nrm, [stroke])
    finally:
        SM.CHUNK = old
    assert np.allclose(chunked, out, atol=1e-12)
    neg, _ = smooth_paths(P, pos, nrm, [Stroke(stroke.points, 0.02, -1.0, brush="smooth")])
    assert np.allclose(neg, out, atol=1e-12)
    # a smooth stroke with no strength, or another brush, changes nothing
    same, t0 = smooth_paths(P, pos, nrm, [Stroke(stroke.points, 0.02, 0.0, brush="smooth"),
                                          Stroke(stroke.points, 0.02, 1.0, brush="comb")])
    assert same is P and not t0.any()


def test_smooth_brush_in_the_graph():
    e = Engine()
    _groom(e)
    # two crossing comb strokes make a messy patch; smooth it
    e.groom_stroke("gs", _arc(-0.5, 0.5), brush="comb", radius=0.05, strength=1.0)
    e.groom_stroke("gs", _arc(-0.5, 0.5, y=0.0)[::-1][:5] + _arc(0.0, 0.3, 5, y=0.03), brush="part",
                   radius=0.04, strength=1.0)
    before = Strands.from_geometry(e.geometry("groom"))
    near = np.flatnonzero(np.linalg.norm(before.grid()[:, 0] - np.array([0.0, 0.0, 0.1]), axis=1) < 0.03)
    far = np.linalg.norm(before.grid()[:, 0] - np.array([0.0, 0.0, 0.1]), axis=1) > 0.09
    r0 = _roughness(before, near)
    e.groom_stroke("gs", _arc(-0.25, 0.25, 6), brush="smooth", radius=0.05, strength=1.0)
    after = Strands.from_geometry(e.geometry("groom"))
    assert len(after.counts) == len(before.counts)
    r1 = _roughness(after, near)
    assert r1 < 0.8 * r0, (r0, r1)
    assert np.allclose(after.arc_lengths(), before.arc_lengths(), rtol=0.02, atol=1e-4)
    assert np.array_equal(after.grid()[far],
                          before.grid()[far])
    lowest = lambda st: np.linalg.norm(st.grid()[:, 1:], axis=2).min()
    assert lowest(after) > lowest(before) - 2e-4  # nothing sank into the head (pushed back out of the skin)
    e.undo()
    again = Strands.from_geometry(e.geometry("groom"))
    assert np.array_equal(again.points, before.points)
