# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Outline version 2: a whole cutter in one node, against closed forms (docs/plans/live-cutter.md gates 5, 6)."""

import numpy as np
import pytest

pytest.importorskip("splatchar")

from orrunfx.core.commands import Engine
from orrunfx.fields import cutter as CT

Q = np.random.default_rng(3).uniform([-0.1, -0.1, -0.03], [0.1, 0.1, 0.03], (40000, 3))


def _field(**params):
    e = Engine()
    e.create_node("field_outline", "c", {"shape": "box", "size": [0.08, 0.06, 0.02], **params})
    return e.field("c")


def _same(f, inside, q=Q, tol=1e-6):
    d = f.distance(q)
    wrong = (d < 0) != (inside < 0)
    assert np.abs(inside[wrong]).max(initial=0.0) <= tol


def _box2(q, w, h):
    return np.maximum(np.abs(q[:, 0]) - 0.5 * w, np.abs(q[:, 1]) - 0.5 * h)


def _round2(q, w, h, r):
    a = np.abs(q[:, :2]) - [0.5 * w - r, 0.5 * h - r]
    return np.linalg.norm(np.maximum(a, 0), axis=1) + np.minimum(a.max(1), 0) - r


SLAB = np.abs(Q[:, 2]) - 0.01


def test_a_plain_outline_is_the_same_shape_as_before():
    from orrunfx.core.nodegraph import NODE_TYPES

    e = Engine()
    e.create_node("field_outline", "c", {"shape": "ngon", "sides": 5, "size": [0.08, 0.08, 0.02], "corner_radius": 0.002})
    assert NODE_TYPES["field_outline"].version == 2
    r = e.field("c").recipe().nodes
    assert list(r) == ["c"] and r["c"]["kind"] == "profile" and r["c"]["round"] == 0.002


def test_corners_round_and_flat():
    _same(_field(corner=0.01), np.maximum(_round2(Q, 0.08, 0.06, 0.01), SLAB))
    cut = (np.abs(Q[:, 0]) + np.abs(Q[:, 1]) - 0.07 + 0.01) / np.sqrt(2)
    _same(_field(corner=0.01, corner_style="flat"), np.maximum(np.maximum(_box2(Q, 0.08, 0.06), cut), SLAB))


def test_floor_bevel_is_on_the_end_asked_for():
    flat = np.maximum(_box2(Q, 0.08, 0.06), SLAB)
    for end, s in (("bottom", -1.0), ("top", 1.0)):
        c = (_box2(Q, 0.08, 0.06) + s * Q[:, 2] - 0.01 + 0.004) / np.sqrt(2)
        _same(_field(cap=0.004, cap_end=end), np.maximum(flat, c))


def test_wall_keeps_the_corner_shape():
    out, hole = _round2(Q, 0.08, 0.06, 0.01), _round2(Q, 0.08 - 0.01, 0.06 - 0.01, 0.005)
    _same(_field(corner=0.01, wall=0.005), np.maximum(np.maximum(out, -hole), SLAB))
    r = np.linalg.norm(Q[:, :2], axis=1)
    _same(_field(shape="circle", wall=0.005), np.maximum(np.maximum(r - 0.04, 0.035 - r), SLAB))


def test_copies_and_mirror_land_where_they_should():
    small = {"size": [0.02, 0.01, 0.02]}

    def at(x, y, turn=0.0):
        a = np.radians(turn)
        p = (Q[:, :2] - [x, y]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return np.maximum(_box2(p, 0.02, 0.01), SLAB)

    line = np.min([at(0, 0), at(0.03, 0.01), at(0.06, 0.02)], 0)
    _same(_field(**small, copies="line", count=3, step=[0.03, 0.01, 0]), line)
    ring = np.min([at(0, 0), at(-0.05, 0.05, 90), at(-0.1, 0, 180), at(-0.05, -0.05, 270)], 0)
    _same(_field(**small, copies="ring", count=4, ring_at=[-0.05, 0, 0]), ring)
    four = np.min([at(0, 0, 20), at(-0.06, 0, -20), at(0, 0.04, -20), at(-0.06, 0.04, 20)], 0)
    _same(_field(**small, turn=20, mirror="xy", mirror_at=[-0.03, 0.02, 0]), four)


def test_a_mirrored_lasso_is_flipped():
    tri = "[[-0.02, -0.01], [0.02, -0.01], [0.02, 0.02]]"
    f = _field(shape="lasso", points=tri, mirror="x", mirror_at=[-0.03, 0, 0])
    m = Q * [-1, 1, 1] + [-0.06, 0, 0]
    g = _field(shape="lasso", points=tri)
    assert np.array_equal(f.distance(Q) < 0, np.minimum(g.distance(Q), g.distance(m)) < 0)


def test_corners_too_big_stop_where_a_side_is_used_up():
    f = _field(corner=1.0)
    _same(f, np.maximum(_round2(Q, 0.08, 0.06, 0.02997), SLAB), tol=2e-5)
    assert CT.corner_limit(CT.base_points({"shape": "box", "size": [0.08, 0.06, 1]}, None), "flat") == pytest.approx(0.03, rel=2e-3)


def test_the_compiled_core_runs_a_whole_cutter():
    from orrunfx.unified import sdf_native as SN

    f = _field(corner=0.008, cap=0.003, wall=0.006, copies="ring", count=6, ring_at=[-0.04, 0, 0], mirror="y")
    fast = SN.compiled(f)
    if fast is None:
        pytest.skip("no compiled core here")
    np.testing.assert_allclose(fast(Q), f.recipe().distance(Q), atol=1e-12)
