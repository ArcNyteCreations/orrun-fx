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
    for (p, t, src), most in zip(whole, (2000, 500, 120, 30), strict=True):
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
    assert fine[np.argmin(far)] > 4 * fine[np.argmax(far)]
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
