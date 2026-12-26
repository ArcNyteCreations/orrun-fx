# SPDX-License-Identifier: GPL-3.0-or-later
"""The sixteen brushes added in the modeling build (docs/plans/modeling-build.md part A): what each one must and
must not do, on the compiled kernel (their numpy references are checked dab for dab in test_sculpt_bricks.py),
plus tiling symmetry and the per-dab speed limit."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.sculpt import gens as GS
from orrunfx.sculpt.brushes import BRUSHES, GROUPS, Stroke, StrokeError

R = 0.1
CELL = 0.004
Q = 2 * GS.BAND * CELL / 255  # one 8-bit step
NEW = ("draw_sharp", "blob", "fill", "scrape", "multiplane_scrape", "thumb", "clay_thumb", "nudge", "rotate", "twist",
       "pose", "edge", "relax", "fillet", "erase", "randomize")  # fmt: skip


def _ball(p):
    return np.linalg.norm(np.asarray(p, np.float64).reshape(-1, 3), axis=1) - R


def _bumpy(p):
    """A ball with bumps (so turning and smoothing have something to act on)."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    return _ball(p) + 0.004 * np.sin(p[:, 0] * 180) * np.sin(p[:, 1] * 170)


def _corner(p):
    """An inside corner: the union of a floor slab and a wall (a 90 degree concave edge along y at x = z = 0)."""
    p = np.asarray(p, np.float64).reshape(-1, 3)

    def box(c, h):
        q = np.abs(p - c) - h
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)

    return np.minimum(box(np.array([0.1, 0.0, -0.05]), np.array([0.1, 0.1, 0.05])),
                      box(np.array([-0.05, 0.0, 0.1]), np.array([0.05, 0.1, 0.1])))


def _arc(n=13, half=0.03):
    return [[x, 0.0, float(np.sqrt(R * R - x * x)), 1.0] for x in np.linspace(-half, half, n)]


def _run(field, strokes, near=(0.0, 0.0, R)):
    lg = GS.LayerGens.start(CELL, near)
    for d in strokes:
        GS.replay(lg, None, Stroke.from_dict(d), field)
    return lg


def _corr(lg, p):
    return lg.grids()[None].sample(p) if None in lg.works else np.zeros(len(p))


def _cap(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n * 3, 3))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * R * (1 + rng.uniform(-0.15, 0.15, (n * 3, 1)))
    return p[p[:, 2] > 0.06][:n]


def test_every_new_brush_is_listed_once_in_a_group():
    grouped = [b for _, bs in GROUPS for b in bs]
    assert sorted(grouped) == sorted(BRUSHES) and len(set(grouped)) == len(grouped)
    assert all(b in BRUSHES for b in NEW)


@pytest.mark.parametrize("brush", NEW)
def test_each_new_brush_changes_the_surface(brush):
    field = _bumpy if brush in ("relax", "edge", "fillet", "rotate", "twist") else _ball
    strokes = [{"brush": "draw", "radius": 0.03, "strength": 1.0, "dabs": _arc()}] if brush == "erase" else []
    lg0 = _run(field, strokes)
    lg = _run(field, strokes + [{"brush": brush, "radius": 0.03, "strength": 1.0, "dabs": _arc(),
                                 "invert": brush == "fillet"}])
    p = _cap()
    moved = np.abs(_corr(lg, p) - _corr(lg0, p)).max()
    assert moved > 2 * Q, f"{brush} moved the surface by only {moved * 1e3:.3f} mm"


def test_fill_only_adds_and_scrape_only_removes():
    p = _cap()
    for brush, sign in (("fill", -1), ("scrape", 1)):
        c = _corr(_run(_bumpy, [{"brush": brush, "radius": 0.04, "strength": 1.0, "dabs": _arc()}]), p)
        assert np.abs(c).max() > 2 * Q
        c = c[np.abs(_bumpy(p)) < CELL / 4]  # at the surface: further off, the re-measured distances change both ways
        assert (c * sign).min() >= -1.5 * Q, f"{brush} went the wrong way by {(c * sign).min() * 1e3:.3f} mm"


def _volume(field_fn, lg, lo, hi, n=48):
    ax = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return float((field_fn(P) + _corr(lg, P) < 0).mean())


@pytest.mark.parametrize("brush", ["rotate", "twist"])
def test_turning_keeps_the_volume(brush):
    d = {"brush": brush, "radius": 0.03, "strength": 1.0, "dabs": _arc(n=5, half=0.02)}
    lo, hi = np.array([-0.04, -0.04, 0.06]), np.array([0.04, 0.04, 0.11])
    before = _volume(_bumpy, _run(_bumpy, []), lo, hi)
    after = _volume(_bumpy, _run(_bumpy, [d]), lo, hi)
    assert abs(after - before) <= 0.02 * before, f"{brush}: volume {before:.4f} -> {after:.4f}"


def test_fillet_fills_the_inside_corner_and_leaves_outer_edges():
    dabs = [[0.0, y, 0.0, 1.0] for y in np.linspace(-0.03, 0.03, 9)]
    lg = _run(_corner, [{"brush": "fillet", "radius": 0.03, "strength": 1.0, "dabs": dabs}], near=(0.0, 0.0, 0.0))
    # on the bisector of the inside corner, 4 mm out: material was added (distance went down)
    corner = np.array([[0.003, 0.0, 0.003]])
    assert _corr(lg, corner)[0] < -2 * Q
    # flat floor and wall far from the corner within the brush: barely moved (no curvature there)
    flat = np.array([[0.025, 0.0, 0.0005], [0.0005, 0.0, 0.025]])
    assert np.abs(_corr(lg, flat)).max() <= 0.1 * CELL + Q


def test_erase_takes_a_stroke_back():
    d = {"brush": "draw", "radius": 0.03, "strength": 1.0, "dabs": _arc()}
    e = {"brush": "erase", "radius": 0.04, "strength": 1.0, "dabs": _arc()}
    p = _cap()
    drawn = np.abs(_corr(_run(_ball, [d]), p)).max()
    left = np.abs(_corr(_run(_ball, [d, e]), p))[np.abs(_ball(p)) < CELL / 4].max()  # at the surface
    assert drawn > 5 * Q and left <= 2 * Q, f"{drawn * 1e3:.3f} mm drawn, {left * 1e3:.3f} mm left"


def test_relax_evens_out_bumps():
    p = _cap()
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * R  # on the plain ball's surface
    rough = np.std(_bumpy(p))
    lg = _run(_bumpy, [{"brush": "relax", "radius": 0.05, "strength": 1.0, "dabs": _arc(n=25, half=0.04)}])
    near = np.linalg.norm(p - [0, 0, R], axis=1) < 0.02
    assert np.std((_bumpy(p) + _corr(lg, p))[near]) < 0.8 * np.std(_bumpy(p)[near]), rough


def test_tiling_repeats_a_stroke_along_its_offset():
    one = {"brush": "draw", "radius": 0.02, "strength": 1.0, "dabs": [[0.0, -0.03, float(np.sqrt(R * R - 0.0009)), 1]]}
    tiled = dict(one, tile_count=3, tile_offset=[0.0, 0.03, 0.0])
    st = Stroke.from_dict(tiled)
    assert st.to_dict()["tile_count"] == 3
    lg = _run(_ball, [tiled])
    # three bumps at y = -0.03, 0, 0.03 (each dab is brought onto the ball)
    for y in (-0.03, 0.0, 0.03):
        q = np.array([[0.0, y, np.sqrt(R * R - y * y) - 0.001]])
        assert _corr(lg, q)[0] < -2 * Q
    with pytest.raises(StrokeError):
        Stroke.from_dict(dict(one, tile_offset=[1, 2]))


def test_new_brushes_are_at_most_twice_as_slow_as_draw_per_dab():
    def timed(brush):
        d = {"brush": brush, "radius": 0.03, "strength": 1.0, "dabs": _arc(n=25)}
        _run(_bumpy, [d])  # warm the field's bricks
        t = time.perf_counter()
        _run(_bumpy, [d])
        return time.perf_counter() - t

    base = timed("draw")
    for b in NEW:
        check_speed(timed(b) <= 2.0 * base + 0.05, f"{b} brush is over twice Draw's time per dab")
