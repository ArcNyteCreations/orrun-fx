# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on objects that are turned or scaled: the edits go in under the object's transform, so the shape is the one
that the same edits make on the object at rest, carried along."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import features as F
from orrunfx.fields.settle import frame_of, settled

PLACE = {"location": [0.3, -0.2, 0.5], "rotation": [20.0, -35.0, 50.0], "scale": 2.0}
XZ, YZ, XY = "crate.+x|crate.+z", "crate.+y|crate.+z", "crate.+x|crate.+y"


def crate(placed=True):
    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.4, 0.6, 0.2]})
    e.set_node_flag("crate", "display")
    if placed:
        e.place_object("crate", **PLACE)
    return e, e.scene.graph["display"]


def way(e, node):
    f = e.field(node)
    return frame_of(f.nodes[f.root]["transform"])


def point(e, node, name):
    return np.array(next(f for f in e.field_features(node)["features"] if f["name"] == name)["point"])


def test_every_feature_has_its_name_and_place():
    e, node = crate()
    e0, _ = crate(placed=False)
    R, t, s = way(e, node)
    a = {f["name"]: f for f in e.field_features(node)["features"]}
    b = {f["name"]: f for f in e0.field_features("crate")["features"]}
    assert set(a) == set(b) and len(a) == 6 + 12 + 8 + 1
    for k, f in a.items():
        np.testing.assert_allclose(f["point"], t + s * R @ np.array(b[k]["point"]), atol=1e-9)


def test_settling_changes_no_distance():
    e = Engine()
    e.create_node("field_box", "a", {"size": [0.4, 0.4, 0.4]})
    e.create_node("field_cylinder", "b", {"radius": 0.1, "height": 1.0})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.03})
    e.connect("a", "field", "cut", "a")
    e.connect("b", "field", "cut", "b")
    last = e.field_edit_op("cut", "bevel", "a.+x|a.+z", 0.02)["node"]
    last = e.field_edit_op(last, "extrude", "a.+y", 0.1)["node"]
    last = e.field_edit_op(last, "bevel", "a.+z|b.wall", 0.01)["node"]
    e.create_node("field_transform", "turn", {"rotate": [10.0, 20.0, 30.0], "scale": 1.7, "translate": [1.0, 2.0, 3.0]})
    e.connect(last, "field", "turn", "field")
    f = e.field("turn")
    g = settled(f)
    assert g is not f and settled(g) is g
    p = np.random.default_rng(2).uniform(-1.2, 1.2, (5000, 3)) + [1.0, 2.0, 3.0]
    a, b = g.distance(p), f.distance(p)
    near = np.abs(b) < 0.08  # farther out a big batch answers with a cheaper lower bound
    assert near.sum() > 100
    np.testing.assert_allclose(a[near], b[near], atol=1e-9)


@pytest.mark.parametrize("op,target,value,more", [
    ("bevel", XZ, 0.02, {}),
    ("bevel", XZ, 0.02, {"segments": 3}),
    ("extrude", "crate.+z", 0.1, {}),
    ("extrude", "crate.+y", -0.05, {}),
    ("move", "crate.-x", 0.07, {}),
    ("inset", "crate.+z", 0.03, {"thickness": 0.05}),
    ("loopcut", XZ, None, {"count": 2}),
])  # fmt: skip
def test_an_edit_is_the_one_at_rest_carried_along(op, target, value, more):
    e, node = crate()
    e0, _ = crate(placed=False)
    s = PLACE["scale"]
    made = e.field_edit_op(node, op, target, None if value is None else value * s,
                           **{k: v * s if k == "thickness" else v for k, v in more.items()})  # fmt: skip
    rest = e0.field_edit_op("crate", op, target, value, **more)
    assert e.scene.graph["display"] == node and e.edit_step(node) == made["node"]
    R, t, s = way(e, node)
    q = np.random.default_rng(1).uniform(-0.6, 0.6, (4000, 3))
    np.testing.assert_allclose(e.field(node).distance(t + s * q @ R.T), s * e0.field(rest["node"]).distance(q), atol=1e-9)


def test_moves_and_turns_are_along_the_worlds_axes():
    e, node = crate()
    c = point(e, node, "crate")
    e.field_edit_op(node, "move", "crate", [0.1, 0.0, 0.0])
    now = point(e, node, "crate")
    np.testing.assert_allclose(now - c, [0.1, 0.0, 0.0], atol=1e-7)
    arm = point(e, node, "crate.+x") - now
    e.field_edit_op(node, "rotate", "crate", [0.0, 0.0, 90.0])
    np.testing.assert_allclose(point(e, node, "crate.+x") - now, [-arm[1], arm[0], arm[2]], atol=1e-6)


def test_the_knife_cuts_where_it_was_drawn():
    e, node = crate()
    face = F.resolve(settled(e.field(node)).recipe(), "crate.+z")
    c, u, v = face.point, face.info["u"], face.info["v"]
    loop = [c + 0.5 * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    got = e.field_edit_op(node, "knife", "crate.+z", None, path=[[float(x) for x in q] for q in loop])
    np.testing.assert_allclose(point(e, node, got["selection"][0]), c, atol=1e-7)


def test_a_cage_moves_its_corner_where_the_mouse_did():
    e, node = crate()
    e.field_edit_op(node, "cage", "crate")
    was = point(e, node, "crate.+x+y+z")
    e.field_edit_op(node, "move", "crate.+x+y+z", [0.0, 0.0, 0.1])
    np.testing.assert_allclose(point(e, node, "crate.+x+y+z") - was, [0.0, 0.0, 0.1], atol=1e-6)


def test_the_object_keeps_its_rotation_and_scale():
    e, node = crate()
    before = e.object_place("crate")
    e.field_edit_op(node, "bevel", XZ, 0.02)
    after = e.object_place("crate")
    for k in ("location", "rotation", "scale"):
        np.testing.assert_allclose(after[k], before[k], atol=1e-9)
    e.undo()
    assert e.edit_step(node) is None


def test_a_bevel_of_several_edges_is_one_edit_with_one_width():
    e, node = crate(placed=False)
    r = e.field_edit_op(node, "bevel", [XZ, YZ, XY], 0.02)
    ops = e.field_edit_ops(r["node"])["ops"]
    assert len(ops) == 1 and [ops[0]["target"], *ops[0]["with"]] == [XZ, YZ, XY]
    one, n = crate(placed=False)
    for k in (XZ, YZ, XY):
        n = one.field_edit_op(n, "bevel", k, 0.02)["node"]
    p = np.random.default_rng(3).uniform(-0.4, 0.4, (3000, 3))
    np.testing.assert_allclose(e.field(r["node"]).distance(p), one.field(n).distance(p), atol=1e-12)
    e.field_edit_set(r["node"], 0, {"value": 0.03})
    assert all(x["status"] == "ok" for x in e.field_edit_ops(r["node"])["report"])


@pytest.mark.parametrize("profile,style", [("round", "round"), ("chamfer", "flat")])
def test_a_bevel_on_every_edge_of_a_box_has_whole_corners(profile, style):
    e, node = crate(placed=False)
    names = [f["name"] for f in e.field_features(node, "edge")["features"]]
    r = e.field_edit_op(node, "bevel", names, 0.02, profile=profile)
    want = Engine()
    want.create_node("field_box", "crate", {"size": [0.4, 0.6, 0.2], "corner_radius": 0.02, "corner_style": style})
    p = np.random.default_rng(4).uniform(-0.4, 0.4, (3000, 3))
    np.testing.assert_allclose(e.field(r["node"]).distance(p), want.field("crate").distance(p), atol=1e-9)


def test_a_mirrored_shape_still_says_no():
    e, _ = crate(placed=False)
    e.create_node("field_mirror", "m", {})
    e.connect("crate", "field", "m", "field")
    with pytest.raises(CommandError):
        e.field_edit_op("m", "bevel", XZ, 0.02)


def test_a_bevel_finds_each_of_its_edges_again():
    """The second edge of a bevel is gone: Rebind takes the nearest one for it and leaves the first."""
    import json

    e, node = crate()
    r = e.field_edit_op(node, "bevel", [XZ, YZ], 0.02)
    host = r["node"]
    ops = json.loads(e.scene.graph["nodes"][host]["params"]["ops"])
    assert len(ops[0]["with_anchors"]) == 1
    ops[0]["with"] = ["gone.+x|gone.+z"]
    ops[0]["with_anchors"][0]["p"][0] += 0.05  # too far off to be taken without asking
    ops[0]["with_anchors"][0]["p"][2] += 0.05
    e.set_node_param(host, "ops", json.dumps(ops))
    assert e.field_edit_ops(host)["report"][0]["status"] == "red"
    e.field_edit_repair(host, 0, "rebind")
    got = e.field_edit_ops(host)
    assert got["report"][0]["status"] == "ok" and got["ops"][0]["target"] == XZ and got["ops"][0]["with"] == [YZ]


def test_a_scale_of_a_part_goes_along_the_nearest_axis():
    from orrunfx.fields.edit_commands import _own_axes
    from orrunfx.fields.core.sdf import rotation_matrix

    for turn, want in ((89.0, [1.0, 2.0, 1.0]), (90.0, [1.0, 2.0, 1.0]), (10.0, [2.0, 1.0, 1.0])):
        assert _own_axes("scale", [2.0, 1.0, 1.0], {}, (rotation_matrix([0.0, 0.0, turn]), np.zeros(3), 1.0))[0] == want
