# SPDX-License-Identifier: GPL-3.0-or-later
"""Bevel by angle, bevel the corner points alone, inset outwards (docs/plans/parts-tab.md: Blender's settings)."""

import numpy as np

from orrunfx.core.commands import Engine

W = 0.012


def bevelled(shape, params, **how):
    e = Engine()
    e.new_scene()
    e.create_node(shape, "part", params)
    e.set_node_flag("part", "display")
    n = e.field_bevel_all("part", W, **how)["node"]
    e.set_node_param(n, "cell", 0.004)
    return e.field("part"), e.field(n)


def test_only_edges_that_turn_enough_are_bevelled():
    # a six-sided bar: its long edges turn by 60 degrees, its rims by 90
    bar = {"shape": "ngon", "sides": 6, "size": [0.2, 0.2, 0.1]}
    was, now = bevelled("field_outline", bar, angle=75.0)
    _, all_ = bevelled("field_outline", bar)
    rng = np.random.default_rng(3)
    p = rng.uniform([-0.11, -0.11, -0.12], [0.11, 0.11, 0.12], (40000, 3))
    inside = was.distance(p) < 0
    gone, gone_all = (inside & (f.distance(p) > 0) for f in (now, all_))
    middle = np.abs(p[:, 2] - np.mean([b[2] for b in was.bounds()])) < 0.02
    assert gone.sum() > 50 and not (gone & middle).any(), "the rims are cut, the long edges are not"
    assert (gone_all & middle).any()


def test_corner_points_alone_are_cut_and_the_edges_stay_sharp():
    size = np.array([0.4, 0.3, 0.1])
    was, now = bevelled("field_box", {"size": size.tolist()}, kind="chamfer_corners")
    p = np.random.default_rng(1).uniform(-0.5, 0.5, (60000, 3)) * size
    p = np.concatenate([p, 0.5 * size - np.random.default_rng(2).uniform(0, 1.2 * W, (20000, 3))])
    in_corner = (0.5 * size - np.abs(p)).sum(1) < W  # the plane through the points W along each of the three edges
    assert np.array_equal(now.distance(p) < 0, (was.distance(p) < 0) & ~in_corner)
    assert in_corner.sum() > 500


def test_an_inset_goes_outwards():
    e = Engine()
    e.new_scene()
    e.create_node("field_box", "hull", {"size": [0.1, 0.1, 0.05]})
    e.set_node_flag("hull", "display")
    n = e.field_edit_op("hull", "inset", "hull.+z", 0.02, thickness=-0.01)["node"]
    f = e.field(n)
    top = 0.025 + 0.0199
    assert f.distance(np.array([[0.059, 0, top], [0.061, 0, top], [0.055, 0, 0.0]])).tolist()[0] < 0
    assert (f.distance(np.array([[0.061, 0, top], [0.055, 0, 0.0]])) > 0).all()


def test_a_cage_face_inset_outwards_is_a_closed_lip():
    from orrunfx.fields.core import cage_edit as CE
    from orrunfx.fields.core.cage import Cage

    b = Cage.cube((0.1, 0.1, 0.05))
    out = CE.inset(b, [0], -0.01, "i:1", depth=0.02)
    assert np.isclose(np.ptp(out.verts[out.faces[0]], axis=0).max(), 0.12) and out.signed_volume() > b.signed_volume()
