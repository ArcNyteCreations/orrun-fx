# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that shape many curves at once, each cooked in a graph and checked by numbers."""

from __future__ import annotations

import json

import numpy as np
import pytest

import orrunfx.core.nodegraph as N
from orrunfx.core import strand_nodes as SN
from orrunfx.core import strand_ops as O
from orrunfx.core.geometry import Geometry


def grass(side=6, points=12, gap=0.02, length=0.3, seed=0) -> Geometry:
    """Curves that stand up and lean a little, no two alike."""
    r = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(side) * gap, np.arange(side) * gap)
    root = np.column_stack([x.ravel(), y.ravel(), np.zeros(side * side)])
    u = np.linspace(0, 1, points)[None, :, None]
    lean = r.normal(size=(len(root), 1, 3)) * [0.05, 0.05, 0.0]
    P = root[:, None] + u * [0.0, 0.0, length] + u**2 * lean
    g = Geometry.from_polys(P.reshape(-1, 3), np.arange(P.shape[0] * points).reshape(-1, points), closed=False)
    g.set_attrib("point", "width", np.full(len(g.P), 0.001))
    g.set_attrib("prim", "id", np.arange(len(root)), type="int")
    return g


def cook(type_: str, g: Geometry, out="geometry", wires=None, final=False, **p):
    t = N.NODE_TYPES[type_]
    ctx = N.Ctx("n", 1, 24.0, 1 / 24, 0, None, final)
    return t.cook(ctx, {"geometry": g, **(wires or {})}, {**t.defaults, **p})[out]


def lines(g) -> O.Lines:
    return O.Lines(np.asarray(g.P), g.prim_start)


def ball(r=0.1, at=(0, 0, 0)) -> Geometry:
    from orrunfx.hair.gate import icosphere

    P, F = icosphere(r, 4, at)[:2]
    return Geometry.from_polys(np.asarray(P), np.asarray(F))


EXTRA = {"curves_shrinkwrap": {"surface": 1}, "curves_surface": {"surface": 1}}


@pytest.mark.parametrize("kind", SN.NAMES)
def test_every_node_takes_curves_that_have_not_grown_and_does_the_same_twice(kind):
    wires = {"surface": ball()} if kind in EXTRA else {}
    assert cook(kind, Geometry(), wires=wires).count("point") == 0
    g = grass()
    before = np.array(g.P)
    a, b = cook(kind, g, wires=wires), cook(kind, g, wires=wires)
    assert np.array_equal(a.P, b.P) and np.isfinite(a.P).all()
    assert np.array_equal(g.P, before)  # what came in is left alone
    assert a.has_attrib("point", "width") and a.has_attrib("prim", "id")


@pytest.mark.parametrize("kind", [k for k in SN.NAMES if "factor" in N.NODE_TYPES[k].params])
def test_a_factor_of_nothing_changes_nothing(kind):
    wires = {"surface": ball()} if kind in EXTRA else {}
    g = grass()
    assert np.allclose(cook(kind, g, wires=wires, factor=0.0).P, g.P, atol=1e-9)


@pytest.mark.parametrize("kind", ["curves_blend", "curves_clump", "curves_noise", "curves_frizz", "curves_straighten"])
def test_length_is_kept(kind):
    g = grass()
    assert np.allclose(lines(cook(kind, g)).length, lines(g).length, rtol=1e-9)
    assert np.allclose(lines(cook(kind, g)).root, lines(g).root, atol=1e-9)


def test_clump_gathers_tips_to_leaders_far_apart():
    g = cook("curves_tufts", grass(), guide_distance=0.05)
    lead = np.asarray(g.read("prim", "tuft"))
    L = lines(g)
    who = np.unique(lead)
    d = np.linalg.norm(L.root[who][:, None] - L.root[who][None], axis=2) + np.eye(len(who))
    assert 1 < len(who) < L.count and d.min() >= 0.05
    c = lines(cook("curves_clump", g, guide_index="tuft", keep_length=False))
    on = L.sample(L.P, lead, np.minimum(L.length, L.length[lead]))  # as far along the leader
    assert np.allclose(c.tip, on, atol=1e-9)
    half = lines(cook("curves_clump", g, guide_index="tuft", keep_length=False, factor=0.5))
    assert np.allclose(half.tip, 0.5 * (L.tip + on), atol=1e-9)


def test_braid_has_three_locks_that_cross_and_a_tie():
    r = np.random.default_rng(1)
    P = np.zeros((90, 200, 3))
    P[..., :2] = r.normal(size=(90, 1, 2)) * 0.003
    P[..., 2] = np.linspace(0, 1, 200)
    g = Geometry.from_polys(P.reshape(-1, 3), np.arange(90 * 200).reshape(90, 200), closed=False)
    args = {"guide_distance": 1.0, "frequency": 4.0, "radius": 0.02, "narrow": 0.0, "thickness": 0.2, "start": 0.1, "flare": 0.1, "tie": "ring"}
    b = cook("curves_braid", g, **args)
    L = lines(b)
    mid = L.P.reshape(90, 200, 3)[:, 90:140]
    # three locks: at one height the curves stand in three groups, each smaller than the plait
    from scipy.cluster.vq import kmeans2

    c, who = kmeans2(mid[:, 5, :2], 3, seed=2, minit="++")
    assert sorted(np.bincount(who)) == [30, 30, 30]
    assert np.linalg.norm(mid[:, 5, :2] - c[who], axis=1).max() < 0.0045
    lock = np.stack([mid[who == k].mean(0) for k in range(3)])
    x = lock[..., 0] - lock[..., 0].mean(0)
    y = lock[..., 1] - lock[..., 1].mean(0)
    spread = np.hypot(x[0] - x[1], y[0] - y[1])
    assert spread.min() < 0.8 * spread.max() and spread.min() > 0.005  # they pass each other and never run into each other
    ring = cook("curves_braid", g, out="tie", **args)
    assert ring.count("prim") == 1 and abs(np.asarray(ring.P)[:, 2].mean() - 0.9) < 0.02


def test_curl_turns_as_often_as_asked():
    P = np.zeros((1, 400, 3))
    P[0, :, 2] = np.linspace(0, 1, 400)
    g = Geometry.from_polys(P.reshape(-1, 3), np.arange(400)[None], closed=False)
    c = np.asarray(cook("curves_curl", g, guide_distance=0.0, frequency=3.0, radius=0.05).P)[80:]
    turn = np.unwrap(np.arctan2(c[:, 1], c[:, 0]))
    assert abs(abs(turn[-1] - turn[0]) / (2 * np.pi) - 3.0 * 320 / 400) < 0.03
    assert np.allclose(np.hypot(c[:, 0], c[:, 1]), 0.05, atol=1e-6)


def test_roll_winds_the_end_to_the_radius_asked():
    P = np.zeros((1, 500, 3))
    P[0, :, 2] = np.linspace(0, 1, 500)
    g = Geometry.from_polys(P.reshape(-1, 3), np.arange(500)[None], closed=False)
    Q = np.asarray(cook("curves_roll", g, length=0.3, radius=0.04, taper=0.0).P)
    assert np.allclose(Q[:345], P[0, :345], atol=1e-9)
    end = Q[365:]
    a = end - end.mean(0)
    _u, _s, v = np.linalg.svd(a, full_matrices=False)
    flat = a @ v[:2].T  # the circle's own plane; fit it
    A = np.column_stack([2 * flat, np.ones(len(flat))])
    cx, cy, k = np.linalg.lstsq(A, (flat**2).sum(1), rcond=None)[0]
    assert abs(np.sqrt(k + cx**2 + cy**2) - 0.04) < 4e-4
    assert abs(lines(cook("curves_roll", g, length=0.3, radius=0.04)).length[0] - 1.0) < 1e-6


def test_trim_scales_or_cuts():
    g = grass()
    L = lines(g)
    a = lines(cook("curves_length", g, times=0.5))
    assert np.allclose(a.length, 0.5 * L.length) and np.allclose(a.P - a.root[a.curve], 0.5 * (L.P - L.root[L.curve]))
    b = lines(cook("curves_length", g, times=0.5, scale=False))
    assert np.allclose(b.length, 0.5 * L.length, rtol=1e-2)
    assert np.allclose(b.tip, L.sample(L.P, np.arange(L.count), 0.5 * L.length))
    c = lines(cook("curves_length", g, replace=True, length=0.5, scale=False))
    assert np.allclose(c.length, 0.5, rtol=1e-3)
    tip = lines(cook("curves_length", g, times=0.5, pin=1.0))
    assert np.allclose(tip.tip, L.tip)
    assert cook("curves_length", g, times=0.0).count("prim") == 0


def test_thickness_from_root_to_tip():
    w = np.asarray(cook("curves_profile", grass(), radius=0.002, root=1.0, tip=0.25).read("point", "width")).reshape(36, -1)
    assert np.allclose(w[:, 0], 0.002) and np.allclose(w[:, -1], 0.0005) and (np.diff(w, axis=1) < 0).all()
    w = np.asarray(cook("curves_profile", grass(), replace=False, root=2.0, tip=2.0).read("point", "width"))
    assert np.allclose(w, 0.002)


def test_duplicate_makes_tufts_and_all_of_them_for_the_final_picture():
    g = grass()
    d = cook("curves_duplicate", g, amount=20, radius=0.004)
    assert d.count("prim") == 36 * 20 and len(np.unique(d.read("prim", "id"))) == 36 * 20
    src = np.asarray(d.read("prim", "source"))
    L, D = lines(g), lines(d)
    assert np.linalg.norm(D.root - L.root[src], axis=1).max() <= 0.004 + 1e-9
    assert cook("curves_duplicate", g, amount=20, shown=0.25).count("prim") == 36 * 5
    assert cook("curves_duplicate", g, amount=20, shown=0.25, final=True).count("prim") == 36 * 20


def test_laid_on_a_surface_and_pushed_out_of_it():
    from orrunfx.hair.field import MeshSurface

    s = ball(0.2, (0.05, 0.05, 0.1))
    skin = MeshSurface(np.asarray(s.P), s.triangles()[0])
    on = cook("curves_shrinkwrap", grass(), wires={"surface": s}, offset=0.01, lock_roots=False)
    assert np.abs(skin.query(np.asarray(on.P))[0] - 0.01).max() < 2e-3
    out = np.asarray(cook("curves_shrinkwrap", grass(), wires={"surface": s}, above=True, lock_roots=False, smoothing=3).P)
    was = skin.query(np.asarray(grass().P))[0]
    assert was.min() < -0.05 and skin.query(out)[0].min() > -2e-3
    with pytest.raises(N.GraphError, match="surface"):
        cook("curves_shrinkwrap", grass())


def test_the_surface_gives_its_values():
    s = ball(0.2)
    s.set_attrib("point", "wet", np.asarray(s.P)[:, 2])
    s.set_attrib("point", "Cd", np.tile([0.1, 0.5, 0.2], (len(s.P), 1)))
    g = grass()
    g.set_attrib("point", "P", np.asarray(g.P) + [0, 0, 0.2])
    a = cook("curves_surface", g, wires={"surface": s})
    at = np.asarray(a.read("prim", "surface_point"))
    assert np.allclose(np.linalg.norm(at, axis=1), 0.2, atol=2e-3)
    assert np.allclose(a.read("prim", "surface_wet"), at[:, 2], atol=4e-3)
    assert np.allclose(a.read("point", "Cd"), [0.1, 0.5, 0.2])


def test_smoother_and_straighter():
    g = cook("curves_frizz", grass(points=30), distance=0.01)

    def bends(h):
        L = lines(h)
        T = L.steps(L.P)
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        d = (T[2:] * T[1:-1]).sum(1)
        return np.degrees(np.arccos(np.clip(d[(L.curve[2:] == L.curve[:-2]) & (L.s[1:-1] > 0)], -1, 1))).mean()

    assert bends(cook("curves_smooth", g, iterations=20)) < 0.4 * bends(g)
    assert bends(cook("curves_straighten", g, keep_length=False)) < 1e-3
    held = lines(cook("curves_smooth", g, iterations=20, lock_tips=True))
    assert np.allclose(held.tip, lines(g).tip)


@pytest.mark.parametrize("kind", O.KINKS)
def test_every_kink_is_the_size_asked_or_winds_in(kind):
    P = np.zeros((9, 60, 3))
    P[..., 0] = np.arange(9)[:, None]
    P[..., 2] = np.linspace(0, 1, 60)
    g = Geometry.from_polys(P.reshape(-1, 3), np.arange(9 * 60).reshape(9, 60), closed=False)
    k = cook("curves_kink", g, kind=kind, amplitude=0.05, frequency=3.0 if kind != "spiral" else 0.8, shape=1.0, extra=40)
    assert k.count("point") == 9 * 100
    L = lines(k)
    off = np.linalg.norm((L.P - np.column_stack([np.arange(9), np.zeros(9), np.zeros(9)])[L.curve])[:, :2], axis=1)
    if kind == "spiral":
        assert np.allclose(L.length, 1.0, rtol=1e-3) and L.tip[:, 2].max() < 0.85
    else:
        assert 0.045 < off.max() < 0.0561


def test_the_same_tuft_twists_and_turns_together():
    g = grass()
    L = lines(g)
    t = lines(cook("curves_twist", g, angle=90.0, guide_distance=1.0, shape=1.0))
    lead = O.guides(L, 1.0, 0)
    assert np.allclose(np.linalg.norm(t.root - t.root[lead], axis=1), np.linalg.norm(L.root - L.root[lead], axis=1), atol=2e-3)
    r = lines(cook("curves_rotate", g, about="axis", axis=(0, 0, 1), angle=90.0))
    want = L.tip - L.root
    assert np.allclose(r.tip - r.root, np.column_stack([-want[:, 1], want[:, 0], want[:, 2]]), atol=1e-9)
    held = lines(cook("curves_rotate", g, lock_ends=True, angle=77.0))
    assert np.allclose(held.tip, L.tip)


def test_a_wired_value_says_where():
    from orrunfx.core import values as V

    g = grass()
    f = V.attr("side", 1)
    g.set_attrib("prim", "side", (np.arange(36) % 6 >= 3).astype(float))
    a = lines(cook("curves_displace", g, vector=(0.1, 0.0, 0.0), wires={"factor": f}))
    d = np.linalg.norm(a.tip - lines(g).tip, axis=1)
    assert np.allclose(d[np.arange(36) % 6 >= 3], 0.1) and np.allclose(d[np.arange(36) % 6 < 3], 0.0)


# -- by hand --------------------------------------------------------------------------------------------------------
def stroke(brush, pts, radius=0.05, strength=1.0):
    return json.dumps([{"brush": brush, "radius": radius, "strength": strength, "points": pts}])


ACROSS = [[-0.02, 0.05, 0.0], [0.05, 0.05, 0.0], [0.12, 0.05, 0.0]]
HIGH = [[-0.02, 0.05, 0.28], [0.05, 0.05, 0.28], [0.12, 0.05, 0.28]]


def test_brushes_do_what_they_say():
    g = grass()
    L = lines(g)

    def after(brush, path=ACROSS, **k):
        return lines(cook("curves_brush", g, strokes=stroke(brush, path, **k)))

    assert (after("comb", HIGH, radius=0.1).tip - L.tip)[:, 0].mean() > 0.002
    assert np.allclose(after("comb", HIGH).length, L.length)
    hook = after("hook", [[0.05, 0.05, 0.3], [0.15, 0.05, 0.3]], radius=0.08)
    assert (hook.tip - L.tip)[:, 0].max() > 0.05 and np.allclose(hook.length, L.length)
    assert after("grow").length.max() > 1.5 * L.length.max() and after("shrink").length.min() < 0.6 * L.length.min()
    assert after("delete").count < 36 and after("density", strength=0.6).count < 36
    more = cook("curves_brush", g, strokes=stroke("add", ACROSS))
    assert more.count("prim") > 36 and len(np.unique(more.read("prim", "id"))) == more.count("prim")
    assert np.abs(lines(more).root[:, 2]).max() < 1e-9  # new ones stand on the same ground
    slid = after("slide", [[0.05, 0.05, 0.0], [0.08, 0.05, 0.0]])
    assert (slid.root - L.root)[:, 0].max() > 0.02 and np.allclose(slid.length, L.length)
    pinch = after("pinch", HIGH, radius=0.1)
    assert np.abs(pinch.tip[:, 1] - 0.05).mean() < np.abs(L.tip[:, 1] - 0.05).mean()
    assert np.allclose(after("puff").root, L.root)
    away = lines(cook("curves_brush", g, strokes=stroke("comb", [[9, 9, 9], [9, 9, 10]])))
    assert np.allclose(away.P, L.P, atol=1e-9)


def test_bad_strokes_are_refused_in_words():
    for bad in ("nonsense", '[{"brush": "chainsaw", "radius": 1, "points": [[0,0,0]]}]', '[{"brush": "comb", "radius": 0, "points": [[0,0,0]]}]'):
        with pytest.raises(N.GraphError, match="stroke"):
            cook("curves_brush", grass(), strokes=bad)
    with pytest.raises(N.GraphError, match="open curves"):
        cook("curves_smooth", ball())
