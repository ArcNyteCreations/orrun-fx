# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H3: Groom Strokes node, groom_stroke/groom_clear commands, root brushes, preview colour, viewport shading."""

import time

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.hair import Strands
from orrunfx.hair.nodes import preview_colour


def _groom(e: Engine) -> None:
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 0]})
    e.create_node("hair_roots", "roots", {"count": 1500, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.08})
    e.create_node("groom_strokes", "gs")
    e.connect("head", "geometry", "roots", "skin")
    e.connect("roots", "roots", "groom", "roots")
    e.connect("head", "geometry", "groom", "skin")
    e.connect("gs", "strokes", "groom", "strokes")


def _across_top(n=8):
    a = np.linspace(-0.6, 0.6, n)
    return [[0.1 * np.sin(t), 0.0, 0.1 * np.cos(t)] for t in a]


def test_strokes_are_undoable_and_checked():
    e = Engine()
    _groom(e)
    base = Strands.from_geometry(e.geometry("groom"))
    e.groom_stroke("gs", _across_top(), brush="length", radius=0.06, strength=1.0)
    longer = Strands.from_geometry(e.geometry("groom"))
    assert len(longer.counts) == len(base.counts)
    assert longer.arc_lengths().max() > 1.5 * base.arc_lengths().max()
    assert e.geometry("gs").count("prim") == 1
    e.undo()
    assert e.geometry("gs").count("prim") == 0
    e.groom_stroke("gs", _across_top(), brush="density", radius=0.06, strength=1.0)
    thin = Strands.from_geometry(e.geometry("groom"))
    assert len(thin.counts) < len(base.counts)
    e.groom_clear("gs")
    assert len(Strands.from_geometry(e.geometry("groom")).counts) == len(base.counts)
    with pytest.raises(CommandError, match="brush"):
        e.groom_stroke("gs", _across_top(), brush="scissors")
    with pytest.raises(CommandError, match="2 finite"):
        e.groom_stroke("gs", [[0, 0, 0.1]])
    with pytest.raises(CommandError, match="Groom Strokes"):
        e.groom_stroke("groom", _across_top())


def test_puff_lifts_fibres_off_the_skin():
    e = Engine()
    _groom(e)

    def mean_height():
        st = Strands.from_geometry(e.geometry("groom"))
        off = st.offsets
        roots, tips = st.points[off[:-1]], st.points[off[1:] - 1]
        under = (np.abs(roots[:, 1]) < 0.02) & (roots[:, 2] > 0.085)  # roots under the stroke
        return float(np.linalg.norm(tips[under], axis=1).mean())

    flat = mean_height()
    e.groom_stroke("gs", _across_top(), brush="puff", radius=0.08, strength=1.0)
    assert mean_height() > flat + 0.01


def test_preview_colour_follows_melanin():
    u = np.linspace(0, 1, 5)
    blond, black = preview_colour(0.2, 0.2, u), preview_colour(0.95, 0.1, u)
    red = preview_colour(0.6, 0.9, u)
    assert blond.shape == (5, 3) and (blond >= 0).all() and (blond <= 1).all()
    assert blond.mean() > 3 * black.mean()
    assert red[0, 0] > red[0, 2]  # pheomelanin reads red, not blue
    assert blond[-1].mean() >= blond[0].mean()  # tips a little lighter


def test_groom_writes_pigment_and_colour():
    e = Engine()
    _groom(e)
    e.set_node_param("groom", "melanin", 0.9)
    geo = e.geometry("groom")
    names = {a["name"] for a in e.describe_geometry("groom")["attributes"]}
    assert {"melanin", "melanin_redness", "Cd"} <= names
    assert geo.count("prim") == 1500


def test_shade_fibres_bands_and_highlight():
    from orrunfx.app.geo_overlay import shade_fibres

    seg = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0], [1, 0, 0]], np.float32)
    rgb = np.array([[0.5, 0.4, 0.3], [0.5, 0.4, 0.3]], np.float32)
    bands = shade_fibres(seg, rgb, eye=np.array([0, -5.0, 0.5]), light=np.array([0, -5.0, 0.5]))
    assert bands and sum(len(p) for p, _ in bands) == 4
    for _pairs, c in bands:
        assert all(0.0 <= v <= 1.0 for v in c)
    assert shade_fibres(np.zeros((0, 3), np.float32), rgb[:0], np.zeros(3), np.ones(3)) == []
    # strands keep their own pigment: a blond and a black strand are not averaged together
    two = np.array([[0.8, 0.6, 0.3], [0.05, 0.04, 0.03]], np.float32)
    seg2 = np.array([[0, 0, 0], [0, 0, 1], [0.1, 0, 0], [0.1, 0, 1]], np.float32)
    cols = [c for _p, c in shade_fibres(seg2, two, np.array([0, -5.0, 0.5]), np.array([0, -5.0, 0.5]))]
    assert len(cols) == 2 and max(cols)[0] > 2 * min(cols)[0]


def test_ray_triangles():
    from orrunfx.app.picking import ray_triangles

    P = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
    T = np.array([[0, 1, 2]])
    assert ray_triangles([0, 0, 2], [0, 0, -1], P, T) == pytest.approx(2.0)
    assert ray_triangles([5, 0, 2], [0, 0, -1], P, T) is None
    assert ray_triangles([0, 0, 2], [0, 0, 1], P, T) is None


def test_a_stroke_regrows_only_what_it_reaches_and_matches_a_full_regrow():
    import sys

    nodes = sys.modules["orrunfx.hair.nodes"]
    grow_mod = sys.modules["orrunfx.hair.grow"]
    e = Engine()
    _groom(e)
    e.set_node_param("groom", "length", 0.15)  # longer than the head is wide: fibres cross strokes far away
    e.geometry("groom")
    seen = []
    real = grow_mod.grow_paths

    def spy(*a, **k):
        o = k.get("only")
        seen.append(len(a[0]) if o is None else int(np.sum(o)))
        return real(*a, **k)

    nodes.grow_paths = spy
    try:
        for i, b in enumerate(["comb", "part", "length", "puff", "clump", "density", "comb"]):
            a = np.linspace(-0.2, 0.2, 6) + 0.25 * i - 0.75
            e.groom_stroke("gs", [[0.1 * np.sin(t), 0.02 * i - 0.06, 0.1 * np.cos(t)] for t in a], brush=b,
                           radius=0.025)
            e.geometry("groom")
        e.undo()  # taking a stroke away regrows its fibres too
        fast = Strands.from_geometry(e.geometry("groom"))
    finally:
        nodes.grow_paths = real
    assert all(n < 1500 for n in seen) and seen[-1] > 0  # never the whole groom
    nodes._GROW_CACHE.clear()
    full = Strands.from_geometry(e.geometry("groom"))
    assert np.array_equal(fast.counts, full.counts)
    assert np.abs(fast.points - full.points).max() < 1e-9


def test_clump_brush_gathers_tips():
    e = Engine()
    _groom(e)

    def spread():
        st = Strands.from_geometry(e.geometry("groom"))
        off = st.offsets
        roots, tips = st.points[off[:-1]], st.points[off[1:] - 1]
        under = (np.abs(roots[:, 1]) < 0.03) & (roots[:, 2] > 0.08)
        from scipy.spatial import cKDTree

        return float(cKDTree(tips[under]).query(tips[under], k=4)[0][:, 1:].mean())

    loose = spread()
    e.groom_stroke("gs", _across_top(), brush="clump", radius=0.06, strength=1.0)
    assert spread() < 0.7 * loose


def test_many_strokes_stay_fast():
    from orrunfx_testing import assert_fast

    from orrunfx.hair import Stroke

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 3)) * 0.1
    strokes = [Stroke(rng.normal(size=(5, 3)) * 0.01 + rng.normal(size=3) * 0.1, 0.01) for _ in range(500)]
    t = time.perf_counter()
    hits = sum(len(s.near(x)) for s in strokes)
    assert_fast(time.perf_counter() - t, 1.0, "500 strokes' reach tests over 20k points")
    assert hits > 0
