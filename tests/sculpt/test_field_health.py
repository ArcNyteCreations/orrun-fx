# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt strokes leave a true distance field behind (docs/plans/modeling-round-two.md part A), radial copies land
where they should (part B) and the Project brush reaches its target (part C)."""

from __future__ import annotations

import contextlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import test_brushes_new as T
from orrunfx_testing import check_speed
from scipy.spatial import cKDTree

from orrunfx.core.commands import CommandError, Engine
from orrunfx.sculpt import gens
from orrunfx.sculpt import health as H
from orrunfx.sculpt import layer as LY
from orrunfx.sculpt.brushes import BRUSHES

C = T.CELL
GOLDEN = Path(__file__).parents[1] / "data" / "sculpt_strokes_golden.json"
ON_BUMPS = ("relax", "edge", "fillet", "rotate", "twist")


def _stroke(brush, **kw):
    return {"brush": brush, "radius": 0.03, "strength": 1.0, "dabs": T._arc(), **kw}


@contextlib.contextmanager
def _as_the_dabs_left_it():
    """Strokes without the re-measure at their end, to compare with."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(gens, "_remeasure", lambda s, base_fn: None)
        yield


def _surface(f, lo, hi, n):
    """A dense cloud of points on f = 0 in the box."""
    q = np.random.default_rng(3).uniform(lo, hi, (n, 3))
    q = q[np.abs(f(q)) < C]
    e = np.eye(3) * 0.25 * C
    for _ in range(5):
        g = np.stack([f(q + e[k]) - f(q - e[k]) for k in range(3)], 1) / (0.5 * C)
        q = q - (np.clip(f(q), -C, C) / np.maximum((g**2).sum(1), 0.05))[:, None] * g
    return q[np.abs(f(q)) < 0.02 * C]


def _changed(f, under, n=1500):
    p = np.random.default_rng(1).uniform((-0.03, -0.03, 0.05), (0.03, 0.03, 0.14), (60000, 3))
    v = f(p)
    return p[(np.abs(v) < 3 * C) & (np.abs(v - under(p)) > 0.02 * C)][:n]


@pytest.mark.parametrize("brush", [b for b in BRUSHES if b not in ("mask", "erase", "thickness", "project")])
def test_five_strokes_leave_true_distances(brush):
    """Against the surface itself (a dense cloud on it), not only the slope: a field can have a slope of one and
    still measure to a surface that is gone."""
    under = T._bumpy if brush in ON_BUMPS else T._ball
    f = T._run(under, [_stroke(brush)] * 5).field(None, under)
    p = _changed(f, under)
    assert len(p) > 100
    cloud = _surface(f, p.min(0) - 4 * C, p.max(0) + 4 * C, 500_000)
    off = (np.abs(f(p)) - cKDTree(cloud).query(p)[0]) / C
    lo, hi = np.percentile(off, [1, 99])
    assert -0.6 <= lo and hi <= 0.6, f"{brush}: {lo:.2f} to {hi:.2f} cells from the true distance"
    slope, _turn = H.gradient(f, p[np.abs(f(p)) < C], C)
    assert np.percentile(slope, 99) <= H.GOOD_STEEP, f"{brush}: slope {np.percentile(slope, 99):.2f}"


@pytest.mark.parametrize("brush", ["draw", "clay", "clay_strips", "crease", "pinch", "smooth", "inflate", "grab"])
def test_remeasuring_keeps_the_stroke_where_it_was(brush):
    f = T._run(T._ball, [_stroke(brush)]).field(None, T._ball)
    with _as_the_dabs_left_it():
        old = T._run(T._ball, [_stroke(brush)]).field(None, T._ball)
    p = _surface(old, (-0.04, -0.04, 0.06), (0.04, 0.04, 0.13), 60_000)
    p = p[np.abs(old(p) - T._ball(p)) > 0.02 * C]
    assert np.percentile(np.abs(f(p)), 99) <= 0.1 * C


@pytest.mark.skipif(sys.platform != "linux" or platform.machine() != "x86_64", reason="hashes of one libm")
def test_saved_strokes_replay_as_they_did():
    for brush, (work, base) in json.loads(GOLDEN.read_text()).items():
        d = {"brush": brush, "radius": 0.03, "strength": 0.8, "dabs": T._arc(), "symmetry": "y", "radial": 3,
             "radial_axis": "z"}
        lg = T._run(T._bumpy, [d, d])
        assert (lg.works[None].hash(), lg.base.hash()) == (work, base), brush


def test_a_snake_hook_does_not_grow_rounding():
    """The older pull was measured between points on the surface it had just moved, so a last-bit difference (another
    CPU's matrix code) in a mirror copy ended up centimetres away. The hand's own moves have no such loop."""
    p = np.random.default_rng(1).uniform(-0.14, 0.14, (100_000, 3))
    p = p[np.abs(T._bumpy(p)) < 0.02]

    def run(nudge):
        dabs = [[x + nudge, y + nudge, z + nudge, pr] for x, y, z, pr in T._arc()]
        d = {"brush": "snake_hook", "radius": 0.03, "strength": 0.8, "dabs": dabs, "symmetry": "y"}
        return T._run(T._bumpy, [d, d]).field(None, T._bumpy)(p)

    assert np.abs(run(0.0) - run(1e-15)).max() < 0.01 * C


def test_a_tall_build_up_is_all_there():
    """A pull far past the 8 cells a page holds: the bounds reach its tip and the field finds it from outside."""
    pull = {"brush": "snake_hook", "radius": 0.03, "strength": 1.0,
            "dabs": [[0.0, 0.0, T.R + 0.004 * i, 1.0] for i in range(26)]}  # fmt: skip
    lg = T._run(T._ball, [pull])
    f = lg.field(None, T._ball)
    z = np.linspace(T.R, T.R + 0.12, 600)
    inside = z[f(np.c_[np.zeros((600, 2)), z]) < 0]
    tip = float(inside.max())
    assert tip > T.R + 10 * C  # and the pull goes out with the hand (before re-measuring it went in)
    node, _hold = LY.band_node("ball", lg)
    assert node["box"][1][2] >= tip
    out = np.array([[0.0, 0.0, tip + d] for d in (0.02, 0.05, 0.1)])  # farther than the band from the tip
    assert (f(out) <= np.array([0.02, 0.05, 0.1]) + 0.5 * C).all()


def test_remeasure_costs_less_than_the_stroke():
    import time

    d = {"brush": "clay", "radius": 0.1, "strength": 1.0, "dabs": T._arc(60, 0.05)}  # 25 cells: a usual brush

    def run():
        t = time.perf_counter()
        T._run(T._ball, [d])
        return time.perf_counter() - t

    run()
    with _as_the_dabs_left_it():
        plain = min(run() for _ in range(3))
    both = min(run() for _ in range(3))
    check_speed(both < 2.0 * plain, f"a stroke took {plain:.2f} s, re-measured {both:.2f} s")


@pytest.mark.parametrize("n", [3, 6, 8])
def test_radial_copies_are_the_same_stroke_turned(n):
    d = {"brush": "draw", "radius": 0.02, "strength": 1.0, "radial": n, "radial_axis": "z",
         "dabs": [[0.07, y, float(np.sqrt(T.R**2 - 0.07**2 - y * y)), 1.0] for y in np.linspace(-0.01, 0.01, 5)]}
    f = T._run(T._ball, [d], near=(0.0, 0.0, 0.0)).field(None, T._ball)
    p = np.random.default_rng(0).normal(size=(4000, 3))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * T.R
    a = 2 * np.pi / n
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    here, there = f(p), f(p @ turn.T)
    assert np.abs(here).max() > 5 * T.Q  # the stroke is there
    assert np.percentile(np.abs(here - there), 99) <= 2 * T.Q  # one 8-bit step each side


# -- the commands ----------------------------------------------------------------------------------------------------
def _engine():
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.1})
    e.create_node("field_box", "slab", {"size": [0.3, 0.3, 0.12], "center": [0.0, 0.0, 0.06]})
    e.set_node_flag("ball", "display")
    return e


def test_strokes_are_healthy():
    e = _engine()
    d = {"brush": "clay", "radius": 0.03, "strength": 1.0, "dabs": T._arc()}
    layer = e.sculpt_stroke("ball", d)["layer"]
    for _ in range(3):
        e.sculpt_stroke(layer, d)
    h = e.sculpt_health(layer, 3000)
    assert h["healthy"], h


def test_a_partial_erase_leaves_true_distances():
    clay, erase = _stroke("clay"), {"brush": "erase", "radius": 0.04, "dabs": T._arc()}
    for s in (0.15, 0.3, 0.6):
        f = T._run(T._ball, [clay, clay, {**erase, "strength": s}]).field(None, T._ball)
        p = _changed(f, T._ball)
        off = (np.abs(f(p)) - cKDTree(_surface(f, p.min(0) - 4 * C, p.max(0) + 4 * C, 500_000)).query(p)[0]) / C
        assert np.abs(np.percentile(off, [1, 99])).max() <= 0.6, s


def _block(p):
    q = np.abs(np.asarray(p, np.float64).reshape(-1, 3)) - [0.06, 0.06, 0.1]
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


@pytest.mark.parametrize("brush", ["draw", "clay", "smooth", "multiplane_scrape", "crease"])
def test_along_a_sharp_edge(brush):
    """True distances there too. The edge itself moves by part of a cell: a grid holds no edge sharper than one."""
    s = _stroke(brush, dabs=[[0.06, y, 0.1, 1.0] for y in np.linspace(-0.03, 0.03, 13)])
    with _as_the_dabs_left_it():
        was = T._run(_block, [s]).field(None, _block)
    now = T._run(_block, [s]).field(None, _block)
    lo, hi = [0.02, -0.05, 0.05], [0.12, 0.05, 0.16]
    a, b = _surface(was, lo, hi, 400_000), cKDTree(_surface(now, lo, hi, 400_000))
    a = a[(np.abs(a[:, 1]) < 0.045) & (a[:, 0] > 0.03) & (a[:, 2] > 0.06)]
    assert np.percentile(b.query(a)[0], 99) < 0.7 * C
    p = np.random.default_rng(1).uniform([0.03, -0.03, 0.07], [0.1, 0.03, 0.15], (60_000, 3))
    p = p[(np.abs(now(p)) < 3 * C) & (np.abs(now(p) - _block(p)) > 0.02 * C)][:2000]
    off = (np.abs(now(p)) - b.query(p)[0]) / C
    assert np.abs(np.percentile(off, [1, 99])).max() <= 0.6


def test_a_trim_stays_healthy():
    e = _engine()
    top = [[10.0, 0, 0, 0], [0, 10.0, 0, 0], [0, 0, -1.0, 0], [0, 0, 0, 1.0]]
    n = e.sculpt_trim("ball", "box", [[-0.1, -1], [1, 1]], top, "cut")["boolean"]
    h = e.sculpt_health(n, 4000)
    assert h["healthy"] and h["steepest"] <= 1.05, h


def test_a_deleted_project_target_is_said():
    e = _engine()
    d = {"brush": "project", "radius": 0.04, "strength": 1.0, "dabs": [[0.0, 0.0, 0.1, 1.0]] * 4}
    layer = e.sculpt_stroke("ball", d, project_onto=["slab"])["layer"]
    e.delete_node("slab")
    assert "Project strokes" in e.node_status()["nodes"][layer]["error"]


def test_project_reaches_the_other_field_and_follows_it():
    e = _engine()
    d = {"brush": "project", "radius": 0.04, "strength": 1.0, "dabs": [[0.0, 0.0, 0.1, 1.0]] * 12}
    with pytest.raises(CommandError, match="project onto"):
        e.sculpt_stroke("ball", d)
    layer = e.sculpt_stroke("ball", d, project_onto=["slab"])["layer"]
    cell = e.sculpt_health(layer, 1000)["cell"]

    def top():
        z = np.linspace(0.09, 0.14, 5001)
        v = e.field(layer).distance(np.c_[np.zeros((5001, 2)), z])
        return z[v < 0].max()

    assert abs(top() - 0.12) <= 0.25 * cell  # the slab's top
    e.set_node_param("slab", "center", [0.0, 0.0, 0.055])
    assert abs(top() - 0.115) <= 0.25 * cell  # it moved: the strokes go to where it is now
    assert e.sculpt_health(layer, 3000)["steepest"] <= H.GOOD_STEEP


def test_project_outward_only_never_digs():
    e = _engine()
    e.set_node_param("slab", "center", [0.0, 0.0, 0.03])  # under the ball's top
    d = {"brush": "project", "radius": 0.04, "strength": 1.0, "invert": True, "dabs": [[0.0, 0.0, 0.1, 1.0]] * 6}
    layer = e.sculpt_stroke("ball", d, project_onto=["slab"])["layer"]
    p = T._cap()
    assert e.field(layer).distance(p).max() <= e.field("ball").distance(p).max() + T.Q
    assert (e.field(layer).distance(p) <= e.field("ball").distance(p) + T.Q).all()


def test_extract_and_slices_stay_healthy():
    e = _engine()
    pts = T._cap()[:400]
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 0.1
    region = json.dumps(pts[np.linalg.norm(pts - [0, 0, 0.1], axis=1) < 0.05].round(5).tolist())
    for mode in ("extract", "slice_out", "slice_rest"):
        n = f"part_{mode}"
        e.create_node("sculpt_extract", n, {"mode": mode, "region": region, "spacing": 0.01})
        e.connect("ball", "field", n, "field")
        h = e.sculpt_health(n, 4000)
        assert h["steepest"] <= 1.05, (mode, h)
