# SPDX-License-Identifier: GPL-3.0-or-later
"""Forests in the working view: things at a few levels of detail, and which copies a camera gets (core/copies_draw)."""

import numpy as np
import pytest

from orrunfx.core import copies_draw as CD
from orrunfx.core import copies_view as CV
from orrunfx.core.geometry import Geometry
from orrunfx.core.instances import Many


def _tree(leaves=2000, seed=1):
    """(points, triangles, how many are the trunk's): a post with pointed leaves around its top."""
    rng = np.random.default_rng(seed)
    a = np.arange(8) * np.pi / 4
    ring = np.column_stack([0.1 * np.cos(a), 0.1 * np.sin(a), 0 * a])
    P = [ring + [0, 0, z] for z in np.linspace(0, 6, 13)]
    T = [[8 * k + i, 8 * k + (i + 1) % 8, 8 * k + 8 + i] for k in range(12) for i in range(8)]
    T += [[8 * k + (i + 1) % 8, 8 * k + 8 + (i + 1) % 8, 8 * k + 8 + i] for k in range(12) for i in range(8)]
    c = rng.normal(0, 1.0, (leaves, 3)) + [0, 0, 5]
    x, y = rng.normal(0, 0.05, (2, leaves, 3))
    P.append(np.stack([c - x, c - y, c + x, c + y], 1).reshape(-1, 3))
    j = 104 + 4 * np.arange(leaves)[:, None]
    return np.concatenate(P), np.concatenate([np.array(T), j + [0, 1, 2], j + [0, 2, 3]]), len(T)


def _area(P, T):
    q = np.asarray(P, float)[T]
    return 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)


def _forest(n=400, side=100.0):
    P, T, trunk = _tree()
    g = Geometry.from_polys(P, T)
    M = np.zeros((n, 3, 4))
    M[:, 0, 0] = M[:, 1, 1] = M[:, 2, 2] = 1.0
    M[:, :2, 3] = np.random.default_rng(4).uniform(-side / 2, side / 2, (n, 2))
    colours = lambda one: (np.where((np.arange(one.geo.count("prim")) < trunk)[:, None], [0.4, 0.2, 0.1], [0.1, 0.5, 0.1]), None)  # noqa: E731
    normals = lambda P, T: np.tile([0.0, 0.0, 1.0], (len(P), 1))  # noqa: E731
    return CD.make([Many(g, M, {})], colours, normals)


WAY = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def test_lighter_levels_cover_as_much():
    P, T, trunk = _tree()
    leaf = _area(P, T)[trunk:].sum()
    whole = CV.levels(P, T, [2000, 500, 120, 30])
    for (p, t, src, _), most in zip(whole, (2000, 500, 120, 30), strict=True):
        assert 2 <= len(t) <= 1.1 * most
        assert _area(p, t)[src >= trunk].sum() == pytest.approx(leaf, rel=0.02)  # fewer, larger leaves
        assert (src < trunk).any()  # and still a trunk
        assert np.ptp(p[t[src < trunk]].reshape(-1, 3), axis=0)[2] > 5.0


def test_every_copy_is_drawn_as_finely_as_it_is_seen():
    c = _forest()
    p = c.pick((0.0, -60.0, 2.0), WAY, 0.8, 1.6, 900)
    far = np.linalg.norm(c.M[p.rows][:, :, 3] - [0, -60, 2], axis=1)
    fine = np.repeat([d[1] for d in p.draws], [d[3] for d in p.draws])
    assert p.share == 1.0 and p.tris == fine.sum()
    assert fine[np.argmin(far)] >= 4 * fine[np.argmax(far)]
    assert len(np.unique(p.rows)) == len(p.rows)


def test_the_budget_is_kept_and_shared():
    c = _forest()
    p = c.pick((0.0, -60.0, 2.0), WAY, 0.8, 1.6, 900, budget=40_000)
    assert 20_000 < p.tris <= 41_000 and p.share < 0.5
    few = c.pick((0.0, -60.0, 2.0), WAY, 0.8, 1.6, 900, budget=1000)
    assert few.tris <= 1100 and 0 < len(few.rows) < 200 and few.grown.max() > 1.5  # some stand for the others


def test_what_the_camera_cannot_see_is_left_out():
    c = _forest()
    p = c.pick((0.0, 0.0, 2.0), WAY, 0.8, 1.6, 900)
    at = c.M[p.rows][:, :, 3]
    assert len(p.rows) < len(c.M) / 2 and at[:, 1].min() > -10.0  # (a tree reaches 5 m)
    assert len(c.pick((0.0, 0.0, 2.0), WAY, 0.8, 1.6, 900, outside=0.1).rows) == len(c.M)  # (their shadows fall into it)
    assert not c.pick((0.0, 900.0, 2.0), WAY, 0.8, 1.6, 900).draws


def test_colours_go_with_their_parts():
    c = _forest()
    trunk, leaf = 102 + 256 * 51 + 65536 * 26, 26 + 256 * 128 + 65536 * 26
    for first, n in c.steps[0]:
        assert set(np.unique(c.rgb[c.T[first:first + n]])) == {trunk, leaf}


def test_a_thin_slab_that_became_one_sheet_is_shaded_by_its_faces():
    """The two sides of a shingle far away share their points: their mean normal says nothing and drew black."""
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    up = np.array([[0, 1, 2], [0, 2, 3]])
    assert CD._folded(P, np.concatenate([up, up[:, ::-1]])).all()
    assert not CD._folded(P, up).any()
    box = Geometry.box((1.0, 1.0, 1.0)) if hasattr(Geometry, "box") else None
    if box is not None:
        assert not CD._folded(box.P, box.triangles()[0]).any()


def test_each_copy_has_its_own_tone():
    from orrunfx.app import geo_overlay as O
    from orrunfx.core.commands import Engine
    from orrunfx.core.instances import light

    e = Engine()
    r = e.building_add("cottage", seed=3)
    _base, many = light(e.geometry(r["building"] if "building" in r else r["nodes"]["building"]), CD.closed)
    tones = [t for _f, t in map(O._copies_colours, many) if t is not None]
    assert tones and all(np.isfinite(t).all() and np.ptp(t) > 0.01 for t in tones)
    seen = {tuple(np.round(O._copies_colours(m)[0][0], 1)) for m in many}
    assert len(seen) > 2  # timber, stone and thatch, not one grey


def test_a_ray_finds_the_copy_it_meets_and_what_stands_with_it():
    """A click on one of many copies (Arc, 2026-12-27: 192 pods and none could be picked)."""
    def cube(half):
        lo, hi = -half, half
        P = np.array([[x, y, z] for x in (lo, hi) for y in (lo, hi) for z in (lo, hi)], float)
        T = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        return Geometry.from_polys(P, np.array(T))

    M = np.zeros((12, 3, 4))
    M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = 2.0, 1.0, 0.5  # stretched: the ray goes into each copy's own space
    M[:, 0, 3] = 5.0 * np.arange(12)
    white = lambda one: (np.ones((one.geo.count("prim"), 3)), None)  # noqa: E731
    up = lambda P, T: np.tile([0.0, 0.0, 1.0], (len(P), 1))  # noqa: E731
    c = CD.make([Many(cube(1.0), M, {}), Many(cube(0.2), M[3:5], {})], white, up)
    dist, row = c.hit((15.3, -10.0, 0.1), (0.0, 1.0, 0.0))
    assert row == 3 and dist == pytest.approx(9.0)
    assert c.hit((17.5, -10.0, 0.0), (0.0, 1.0, 0.0)) is None  # between two
    dist, row = c.hit((-30.0, 0.0, 0.1), (1.0, 0.0, 0.0))
    assert row == 0 and dist == pytest.approx(28.0)  # the first of a whole row of them
    assert list(c.beside(3)) == [3, 12] and list(c.beside(5)) == [5]
    p = c.alone([3, 12])
    assert p.tris == 24 and [d[3] for d in p.draws] == [1, 1] and list(p.rows) == [3, 12]


def _machine(n=48):
    """(points, triangles): a fine ball with sixty round-headed bolts on it, whose caps are open below, and a thin plate beside it."""
    def ball(r, at, n, rows):
        a, b = np.meshgrid(np.linspace(0, np.pi, 2 * rows + 1)[:rows + 1 if rows < n // 2 else None], np.arange(n) * 2 * np.pi / n, indexing="ij")
        P = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3) * r + at
        j, i = (x.ravel()[:, None] for x in np.meshgrid(np.arange(len(a) - 1), np.arange(n), indexing="ij"))
        k = (i + 1) % n
        return P, np.concatenate([np.hstack([j * n + i, j * n + n + i, j * n + n + k]), np.hstack([j * n + i, j * n + n + k, j * n + k])])

    way = np.random.default_rng(2).normal(size=(60, 3))
    parts = [ball(1.0, 0.0, n, n // 2)] + [ball(0.03, w / np.linalg.norm(w), 12, 4) for w in way]
    x, y = np.meshgrid(np.linspace(0, 1, 30), np.linspace(0, 1, 30), indexing="ij")
    j = (np.arange(29)[:, None] * 30 + np.arange(29)).ravel()[:, None]
    face = np.concatenate([j + [0, 30, 31], j + [0, 31, 1]])
    for z in (0.0, 0.01):
        parts.append((np.stack([1.5 + x, y, 0 * x + z], -1).reshape(-1, 3), face if z else face[:, ::-1]))
    at = np.cumsum([0, *(len(p) for p, _ in parts)])
    return np.concatenate([p for p, _ in parts]), np.concatenate([t + a for (_, t), a in zip(parts, at, strict=False)])


def _on(P, T, n=40_000):
    rng, q = np.random.default_rng(0), np.asarray(P, float)[T]
    a = _area(P, T)
    q = q[rng.choice(len(T), n, p=a / a.sum())]
    u = np.sort(rng.random((n, 2)), axis=1)
    return q[:, 0] * u[:, :1] + q[:, 1] * (u[:, 1:] - u[:, :1]) + q[:, 2] * (1 - u[:, 1:])


def test_a_machine_keeps_its_shape_in_every_level():
    """Bolts and panels are no leaves (Arc, 2026-12-27: "why do the copies look deformed when I move away from them")."""
    from scipy.spatial import cKDTree

    P, T = _machine()
    real = _on(P, T)
    whole = CV.levels(P, T, [len(T) // k for k in (4, 16, 64)])
    assert len(whole) == 3 and all(off is not None for *_, off in whole)
    for p, t, src, off in whole:
        assert np.array_equal(np.unique(t), np.arange(len(p))) and len(src) == len(t)
        q = _on(p, t)
        gap = 0.02  # (between the samples)
        assert np.percentile(cKDTree(real).query(q)[0], 99) < 3 * off + gap  # nothing sticks out
        assert np.percentile(cKDTree(q).query(real)[0], 99) < 3 * off + 0.03 + gap  # nothing but a bolt goes missing
    assert [off for *_, off in whole] == sorted(off for *_, off in whole) and whole[0][3] < 0.01


def test_colours_keep_their_borders_and_a_box_its_edges():
    x, y = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 41), indexing="ij")
    j = (np.arange(40)[:, None] * 41 + np.arange(40)).ravel()[:, None]
    P, T = np.stack([x, y, 0 * x], -1).reshape(-1, 3), np.concatenate([j + [0, 41, 42], j + [0, 42, 1]])
    red = P[T].mean(1)[:, 0] > 0.5
    ((p, t, src, off),) = CV.levels(P, T, [12], red)
    a = _area(p, t)
    assert len(t) <= 12 and off < 1e-6 and a.sum() == pytest.approx(1.0) and a[red[src]].sum() == pytest.approx(0.5)


def test_a_hard_thing_gets_lighter_only_where_nobody_can_see_it():
    P, T = _machine()
    M = np.zeros((40, 3, 4))
    M[:, 0, 0] = M[:, 1, 1] = M[:, 2, 2] = 0.5
    M[:, 1, 3] = np.linspace(3, 200, 40)
    white, up = lambda one: (np.ones((one.geo.count("prim"), 3)), None), lambda P, T: np.tile([0.0, 0.0, 1.0], (len(P), 1))
    c = CD.make([Many(Geometry.from_polys(P, T), M, {})], white, up)
    off = {n: o for (_at, n), o in zip(c.steps[0], c.off[0], strict=True)}
    p = c.pick((0.0, 0.0, 0.0), WAY, 0.8, 1.6, 1000)
    fine = np.repeat([d[1] for d in p.draws], [d[3] for d in p.draws])
    away = M[p.rows][:, 1, 3]
    assert len(p.rows) == 40 and p.grown.max() == 1.0 and p.share == 1.0  # all of them, as large as they are
    assert max(0.5 * off[n] * 500 / np.tan(0.4) / (d - 1.5) for n, d in zip(fine, away, strict=True)) < 1.0  # px
    assert fine[np.argmin(away)] > 20 * fine[np.argmax(away)]
    flat = np.zeros((1, 3, 4))
    flat[0, 0, 0], flat[0, 2, 2], flat[0, 1, 3] = 10.0, 10.0, 60.0  # pressed flat, and ten times as wide
    wide = CD.make([Many(Geometry.from_polys(P, T), flat, {})], white, up).pick((0.0, 0.0, 0.0), WAY, 0.8, 1.6, 1000)
    assert 0.5 * 10.0 * off[wide.draws[0][1]] * 500 / np.tan(0.4) / 60.0 < 1.0
    few = c.pick((0.0, 0.0, 0.0), WAY, 0.8, 1.6, 1000, budget=2000)
    assert few.tris <= 2000 and few.share < 1.0
