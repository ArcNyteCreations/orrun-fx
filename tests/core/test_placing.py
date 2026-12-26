# SPDX-License-Identifier: GPL-3.0-or-later
"""Dropping and settling, reference pictures, cables (docs/PLACING.md; acceptance in docs/plans/placing-things.md)."""

import numpy as np
import pytest

from orrunfx.core import attach as AT
from orrunfx.core import instances as I
from orrunfx.core import nodegraph as G
from orrunfx.core import placing_nodes as PN
from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine


def box(e, name, at, size):
    return e.add_shape("box_mesh", name, {"center": list(at), "size": list(size)})["id"]


def matrix(e, key, frame=0.0):
    return np.array(e.object_attachment(key, frame)["matrix"])


def bounds(e, key, frame=0.0):
    return e.object_box(key, frame)


def crate(e, wide=0.5, high=0.3, t=0.02):
    """An open box of five boards."""
    r = 0.5 * (wide + t)
    out = [box(e, "Bottom", (0, 0, 0.5 * t), (wide + 2 * t, wide + 2 * t, t))]
    for k, (x, y, sx, sy) in enumerate(((r, 0, t, wide + 2 * t), (-r, 0, t, wide + 2 * t), (0, r, wide, t), (0, -r, wide, t))):
        out.append(box(e, f"Wall {k}", (x, y, t + 0.5 * high), (sx, sy, high)))
    return out


# -- falling ------------------------------------------------------------------------------------------
def test_two_things_fall_onto_each_other_and_undo_is_one_step():
    e = Engine()
    table = box(e, "Table", (0, 0, 0.45), (1.0, 1.0, 0.1))
    a, b = box(e, "Book", (0, 0, 0.6), (0.3, 0.2, 0.05)), box(e, "Cup", (0.02, 0.01, 0.9), (0.08, 0.08, 0.1))
    before, undo = {k: matrix(e, k) for k in (table, a, b)}, len(e._undo)
    got = e.settle_objects([a, b])
    assert got["still"] and got["gap"] < 1e-3 and got["overlap"] < 1e-3 and len(e._undo) == undo + 1
    assert bounds(e, a)[0][2] == pytest.approx(0.5, abs=1e-3)  # on the table
    assert bounds(e, b)[0][2] == pytest.approx(0.55, abs=2e-3)  # on the book
    np.testing.assert_allclose(matrix(e, table), before[table])
    e.undo()
    for k, M in before.items():
        np.testing.assert_allclose(matrix(e, k), M, atol=1e-12)


def test_what_starts_inside_something_is_raised_out_of_it():
    e = Engine()
    box(e, "Slab", (0, 0, 0.0), (2.0, 2.0, 0.4))
    a = box(e, "Brick", (0, 0, 0.15), (0.2, 0.1, 0.06))  # wholly in the slab
    got = e.settle_objects([a])
    assert got["still"] and bounds(e, a)[0][2] == pytest.approx(0.2, abs=1e-3)


def test_a_thing_rests_flat_on_a_slope_and_slides_when_it_is_smooth():
    moved = {}
    for grip in (1.0, 0.0):
        e = Engine()
        s = box(e, "Slope", (0, 0, 0), (4.0, 2.0, 0.2))
        e.place_object(s, rotation=[0.0, 15.0, 0.0])
        a = box(e, "Crate", (0, 0, 0.35), (0.2, 0.2, 0.2))
        e.settle_objects([a], friction=grip, seconds=1.5)
        M = matrix(e, a)
        moved[grip] = float(np.linalg.norm(M[:2, 3]))
        up = matrix(e, s)[:3, 2]
        if grip:
            assert M[:3, 2] @ up == pytest.approx(1.0, abs=2e-3)  # it lies along the slope
            assert (M[:3, 3] - matrix(e, s)[:3, 3]) @ up == pytest.approx(0.2, abs=2e-3)
    assert moved[1.0] < 0.15 < moved[0.0]


@pytest.mark.slow  # half a minute on a processor
def test_a_pile_of_balls_in_a_crate_all_inside_and_touching():
    e = Engine()
    boards = crate(e)
    e.group_objects(boards, "Crate")
    ball = e.add_shape("sphere_mesh", "Apple", {"radius": 0.045, "rows": 16, "columns": 24, "center": [2.0, 0.0, 0.045]})["id"]
    undo = len(e._undo)
    got = e.drop_copies([ball], count=12, at=[0.0, 0.0, 0.33], spread=0.12, random_size=0.1)
    assert got["still"] and len(got["objects"]) == 12 and got["gap"] < 2e-3 and got["overlap"] < 2e-3 and len(e._undo) == undo + 1
    for k in got["objects"]:
        lo, hi = bounds(e, k)
        assert (lo[:2] > -0.252).all() and (hi[:2] < 0.252).all() and lo[2] > 0.018 and hi[2] < 0.4
    C = np.array([matrix(e, k)[:3, 3] for k in got["objects"]])
    apart = np.linalg.norm(C[:, None] - C[None], axis=2) + np.eye(12)
    assert apart.min() > 0.079  # two of the smallest, touching
    assert got["group"] and matrix(e, ball)[0, 3] == pytest.approx(2.0)


def test_the_fall_can_be_kept_as_keys():
    e = Engine()
    a = box(e, "Box", (0, 0, 1.05), (0.1, 0.1, 0.1))
    got = e.settle_objects([a], frame=10.0, bake_to_keyframes=True)
    assert got["still"]
    z = [matrix(e, a, f)[2, 3] for f in (0, 10, 15, 60)]
    fps = e.scene.settings.fps
    assert z[0] == pytest.approx(1.05, abs=1e-6) and z[1] == pytest.approx(1.05, abs=1e-6)
    assert z[2] == pytest.approx(1.05 - 0.5 * 9.81 * (5 / fps) ** 2, abs=0.03) and z[3] == pytest.approx(0.05, abs=2e-3)


def test_copies_are_the_same_with_the_same_seed():
    places = []
    for seed in (3, 3, 4):
        e = Engine()
        a = box(e, "Brick", (3, 0, 0.05), (0.2, 0.1, 0.06))
        got = e.drop_copies([a], count=3, at=[0, 0, 0.0], seed=seed)
        places.append(np.array([matrix(e, k) for k in got["objects"]]))
    np.testing.assert_allclose(places[0], places[1])
    assert not np.allclose(places[0], places[2], atol=1e-3)


def test_what_cannot_fall_says_why():
    e = Engine()
    a = box(e, "Box", (0, 0, 1), (0.1, 0.1, 0.1))
    e.create_object("rigid_box", "Block")
    for bad, why in ((dict(objects=["Block"]), "simulated"), (dict(objects=[a], shape="ball"), "shape is one of"), (dict(objects=[a], friction=-1), "friction"),
                     (dict(objects=[a], seconds=0), "seconds"), (dict(objects=["nobody"]), "nobody")):  # fmt: skip
        with pytest.raises(CommandError, match=why):
            e.settle_objects(**bad)
    with pytest.raises(CommandError, match="what to drop them on"):
        e.drop_copies([a])
    e.set_settings(gravity=[0.0, 0.0, 0.0])
    with pytest.raises(CommandError, match="no gravity"):
        e.settle_objects([a])


# -- falling among other things -----------------------------------------------------------------------
def rests_at(e, key):
    e.settle_objects([key])
    return bounds(e, key)[0][2]


def test_a_sheet_facing_up_does_not_take_the_ground_away():
    e = Engine()
    e.add_shape("grid", "Rug", {"center": [0.0, 0.0, 0.3], "size": [1.0, 1.0, 0.0]})
    assert rests_at(e, box(e, "On", (0, 0, 0.6), (0.1, 0.1, 0.1))) == pytest.approx(0.3, abs=2e-3)
    assert rests_at(e, box(e, "Beside", (3, 0, 0.6), (0.1, 0.1, 0.1))) == pytest.approx(0.0, abs=2e-3)


def test_nothing_lands_on_what_does_not_show():
    e = Engine()
    a, b = box(e, "Shelf", (0, 0, 0.5), (1, 1, 0.1)), box(e, "Cup", (0, 0, 0.8), (0.1, 0.1, 0.1))
    e.group_objects([a], "Away")
    e.set_group("Away", view=False)
    assert rests_at(e, b) == pytest.approx(0.0, abs=2e-3)
    e = Engine()
    e.create_object("rigid_box", "Block")
    top = e.object_box("Block", 0.0)[1][2]
    mid = [0.5 * (x + y) for x, y in zip(*e.object_box("Block", 0.0), strict=True)]
    c = box(e, "Cup", (mid[0], mid[1], top + 0.3), (0.05, 0.05, 0.05))
    e.show_object("Block", view=False)
    assert rests_at(e, c) == pytest.approx(0.0, abs=2e-3)
    e.show_object("Block", view=True)
    e.transform_object(c, move=[0.0, 0.0, top + 0.3])
    assert rests_at(e, c) == pytest.approx(top, abs=3e-3)


def test_an_animated_box_holds_things_up_and_a_thing_with_an_expression_does_not_fall():
    from orrunfx.scene.scene import AnimatedBox, Keyframe

    e = Engine()
    e.scene.animated_boxes.append(AnimatedBox("Lift", (0.5, 0.5, 0.1), [Keyframe(0.0, (0.0, 0.0, 0.5))]))
    c = box(e, "Cup", (0, 0, 0.8), (0.1, 0.1, 0.1))
    assert rests_at(e, c) == pytest.approx(0.6, abs=3e-3)
    d = box(e, "Fan", (3, 0, 0.8), (0.1, 0.1, 0.1))
    e.set_expression(AT.base_of(e.scene.graph, SO.end_of(e.scene.graph, d)), "center", "F", "z")
    with pytest.raises(CommandError, match="animated"):
        e.settle_objects([d])


def test_what_hangs_two_steps_down_goes_with_the_first():
    e = Engine()
    a, b, c = (box(e, n, (0.0, 0.0, z), (0.2, 0.2, 0.1)) for n, z in (("Tray", 0.5), ("Plate", 0.65), ("Cup", 0.8)))
    e.attach_object([b], a)
    e.attach_object([c], b)
    got = e.settle_objects([a, c])
    assert list(got["objects"]) == [a]
    assert bounds(e, c)[0][2] - bounds(e, a)[0][2] == pytest.approx(0.3, abs=1e-6)


def test_a_falling_thing_is_not_pushed_by_its_own_rope():
    e = Engine()
    a = box(e, "Bucket", (0, 0, 1.0), (0.2, 0.2, 0.2))
    r = e.hang_cable(start_on=a, end=[0.0, 0.0, 3.0], kind="rope", sag=0.05)
    e.hang_on_cable(r["id"], hang="bulbs", count=3)
    assert rests_at(e, a) == pytest.approx(0.0, abs=2e-3) and np.allclose(bounds(e, a)[0][:2], -0.1, atol=2e-3)


@pytest.mark.parametrize("both", [True, False])
def test_copies_in_the_very_same_place_come_to_rest_on_each_other(both):
    e = Engine()
    a = box(e, "Box", (0, 0, 0.1), (0.2, 0.2, 0.2))
    b = e.duplicate_object(a)["id"]
    got = e.settle_objects([a, b] if both else [b])
    assert got["still"] and got["overlap"] < 1e-3
    lows = sorted(bounds(e, k)[0][2] for k in (a, b))
    assert lows == pytest.approx([0.0, 0.2], abs=3e-3)
    assert np.abs(matrix(e, b)[:2, 3] - matrix(e, a)[:2, 3]).max() < 0.05  # nothing shot away


def test_a_fall_that_runs_out_of_time_says_what_is_left():
    e = Engine()
    a = box(e, "Box", (0, 0, 5.0), (0.2, 0.2, 0.2))
    got = e.settle_objects([a], seconds=0.5)
    assert not got["still"] and got["gap"] > 0.005


def test_small_things_far_apart_on_a_wide_floor():
    e = Engine()
    e.add_shape("grid", "Floor", {"center": [0.0, 0.0, 0.5], "size": [10.0, 10.0, 0.0], "rows": 2, "columns": 2})
    keys = [box(e, f"Die {i}", (3.0 * x, 3.0 * y, 0.8), (0.05, 0.05, 0.05)) for i, (x, y) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]
    got = e.settle_objects(keys)
    assert got["still"] and [bounds(e, k)[0][2] for k in keys] == pytest.approx([0.5] * 4, abs=2e-3)


def test_things_rest_on_a_field_shape():
    e = Engine()
    e.add_shape("field_sphere", "Boulder", {"center": [0.0, 0.0, 0.0], "radius": 0.5})
    a = box(e, "Brick", (0.0, 0.0, 0.6), (0.1, 0.1, 0.05))
    assert rests_at(e, a) == pytest.approx(0.5, abs=2e-3)


def test_the_land_stays_where_it_is():
    e = Engine()
    e.create_node("terrain_macro", "hills")
    e.create_node("terrain_to_field", "land")
    e.connect("hills", "terrain", "land", "terrain")
    e.set_node_flag("land", "display")
    with pytest.raises(CommandError, match="land stays"):
        e.settle_objects(["land"])


@pytest.mark.slow  # half a minute on a processor
def test_a_cluttered_bench_in_three_steps():
    """Long and flat things laid roughly over a bench, some over others, settled; then small ones dropped between them."""
    e = Engine()
    box(e, "Bench", (0, 0, 0.45), (1.4, 0.7, 0.1))
    tools = []
    for i in range(6):
        k = box(e, f"Tool {i}", (0, 0, 0), (0.3 + 0.03 * i, 0.04, 0.02))
        e.transform_object(k, move=[-0.4 + 0.16 * i, 0.03 * (i % 3), 0.52 + 0.04 * i], turn=[0.0, 0.0, 50.0 * i])
        tools.append(k)
    got = e.settle_objects(tools)
    assert got["still"] and got["gap"] < 2e-3 and got["overlap"] < 2e-3
    assert max(bounds(e, k)[0][2] for k in tools) < 0.55 and max(bounds(e, k)[1][2] for k in tools) > 0.535  # some lie across others
    ball = e.add_shape("sphere_mesh", "Apple", {"radius": 0.04, "rows": 12, "columns": 18, "center": [2.0, 0.0, 0.04]})["id"]
    got = e.drop_copies([ball], count=6, at=[0.0, 0.0, 0.7], spread=0.15, seed=1)
    assert got["still"] and got["gap"] < 2e-3 and got["overlap"] < 2e-3


def test_a_pile_of_something_with_a_long_name_with_commas():
    e = Engine()
    a = box(e, "Brick, red, " + "very " * 9 + "old", (3, 0, 0.05), (0.2, 0.1, 0.06))
    got = e.drop_copies([a], count=2, at=[0, 0, 0.0])
    assert got["group"].endswith("pile") and len(got["group"]) <= 64 and "," not in got["group"]


# -- cables -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h, v, sag", [(4, 0, 0.4), (3, 2, 0.7), (0.01, 1, 0.5), (10, -3, 0.05), (5, 1, 8)])
def test_the_curve_is_the_catenary_with_the_sag_asked_for(h, v, sag):
    length = PN.length_for(h, v, sag)
    P = PN.hang((0, 0, 0), (h, 0, v), length, np.linspace(0, 1, 20001))
    assert np.linalg.norm(np.diff(P, axis=0), axis=1).sum() == pytest.approx(length, abs=1e-5)
    assert (P[:, 0] / h * v - P[:, 2]).max() == pytest.approx(sag, abs=1e-5)
    np.testing.assert_allclose(P[[0, -1]], [[0, 0, 0], [h, 0, v]], atol=1e-9)
    if h > 1:  # y'' = sqrt(1 + y'^2) / a holds along all of it
        mid = P[1000:-1000]
        d = np.gradient(mid[:, 2], mid[:, 0])
        k = np.gradient(d, mid[:, 0])[2:-2] / np.sqrt(1 + d[2:-2] ** 2)
        assert np.ptp(k) < 1e-3 * abs(k.mean())


def test_a_cable_follows_what_holds_it_and_keeps_its_length():
    e = Engine()
    a, b = box(e, "Post", (-2, 0, 1), (0.1, 0.1, 2)), box(e, "Pole", (2, 0, 1), (0.1, 0.1, 2))
    r = e.hang_cable(start_on=a, end_on=b, kind="cable", sag=0.3)

    def ends():
        P = PN.held(e.scene.graph, e.scene, 0.0, e.motion)["nodes"][SO.end_of(e.scene.graph, r["id"])]["params"]
        return np.array([P["start"], P["end"]], float), e.geometry(r["node"])

    at, _g = ends()
    np.testing.assert_allclose(at, [[-2, 0, 2], [2, 0, 2]], atol=1e-6)
    lo = bounds(e, r["id"])[0][2]
    assert lo == pytest.approx(2.0 - 0.3, abs=0.02)
    e.transform_object(b, move=[-1.0, 0.0, 0.0])
    lo2, hi2 = bounds(e, r["id"])
    assert hi2[0] == pytest.approx(1.0, abs=0.03) and lo2[2] < lo - 0.3  # the same cable over a shorter way hangs lower


def test_chain_links_have_their_size_and_touch():
    e = Engine()
    r = e.hang_cable([0, 0, 2], [2, 0, 2], kind="chain", sag=0.2, thickness=0.01)
    g = e.geometry(r["node"])
    C = np.array(g.P)
    n = len(C)
    assert n > 20
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    assert np.ptp(step) < 0.02 * step.mean()  # evenly linked
    p = e.get_node(r["node"])["params"]
    long, wide = PN.link_size(p)
    assert step.mean() == pytest.approx(long, rel=1e-3)  # as far as the hole of a link is long: the wires meet there
    assert wide - 2 * 0.01 > 0.01  # and the next link's wire fits through it
    lo, hi = I.box_of(g)
    assert lo[0] < 0.02 and hi[0] > 1.98


def test_hung_things_are_even_and_straight_down():
    e = Engine()
    r = e.hang_cable([0, 0, 3], [4, 0, 3], kind="cable", sag=0.4)
    lamp = e.add_shape("sphere_mesh", "Lamp", {"radius": 0.1, "center": [0.0, 5.0, 0.0]})["id"]
    undo = len(e._undo)
    h = e.hang_on_cable(r["id"], [lamp], count=5, drop=0.2)
    assert len(e._undo) == undo + 1 and h["cable"] == r["id"]
    g = e.geometry(h["node"])
    lo, hi = I.box_of(g)
    x = np.array(g.P)[:, 0]
    assert len(x) == 5 and np.allclose(x + x[::-1], 4.0, atol=1e-3) and lo[1] == pytest.approx(-0.1, abs=0.01)
    assert lo[2] == pytest.approx(3.0 - 0.4 - 0.2 - 0.2, abs=0.02) and hi[1] == pytest.approx(0.1, abs=0.01)
    assert not next(o for o in e.list_objects()["objects"] if o["id"] == lamp)["view"]


def line(e, kind="rope"):
    """Two posts and a cable between them."""
    a, b = box(e, "Post", (-2, 0, 1), (0.1, 0.1, 2)), box(e, "Pole", (2, 0, 1), (0.1, 0.1, 2))
    return a, b, e.hang_cable(start_on=a, end_on=b, kind=kind, sag=0.3)["id"]


def params(e, key):
    return e.scene.graph["nodes"][AT.base_of(e.scene.graph, SO.end_of(e.scene.graph, key))]["params"]


def test_the_cable_and_the_thing_still_show_as_objects_of_their_own():
    e = Engine()
    _a, _b, r = line(e)
    lamp = e.add_shape("sphere_mesh", "Lamp", {"radius": 0.1})["id"]
    h = e.hang_on_cable(r, [lamp], count=3, hide=False)["id"]
    rows = {o["id"]: o for o in e.list_objects()["objects"]}
    assert all(rows[k]["view"] and rows[k]["inside"] is None for k in (r, lamp, h))
    assert not {r, lamp, h} & set(SO.parents(e.scene.graph))


def test_things_hang_on_a_cable_that_was_moved_first():
    e = Engine()
    r = e.hang_cable([0, 0, 3], [4, 0, 3], kind="cable", sag=0.4)["id"]
    e.transform_object(r, move=[0.0, 2.0, 0.0])
    h = e.hang_on_cable(r, hang="bulbs", count=5)["id"]
    lo, hi = bounds(e, h)
    assert 0.5 * (lo[1] + hi[1]) == pytest.approx(2.0, abs=0.02)
    e.transform_object(r, move=[0.0, 1.0, 0.0])
    assert 0.5 * sum(x[1] for x in bounds(e, h)) == pytest.approx(3.0, abs=0.02)


def test_a_cable_follows_a_keyed_post_and_its_box_is_where_things_hang():
    e = Engine()
    _a, b, r = line(e)
    lamp = e.add_shape("sphere_mesh", "Lamp", {"radius": 0.1, "center": [5.0, 5.0, 0.0]})["id"]
    h = e.hang_on_cable(r, [lamp], count=5)["id"]
    lo, hi = bounds(e, h)
    assert lo[1] == pytest.approx(-0.1, abs=0.02) and hi[1] == pytest.approx(0.1, abs=0.02)
    e.key_object(b, 0)
    e.transform_object(b, move=[0.0, 2.0, 0.0], frame=24)
    e.key_object(b, 24)
    assert bounds(e, r, 0.0)[1][1] < 0.05 and bounds(e, r, 24.0)[1][1] == pytest.approx(2.0, abs=0.05)
    assert bounds(e, h, 24.0)[1][1] > 1.0


def test_what_holds_a_cable_cannot_hang_on_it():
    e = Engine()
    a, _b, r = line(e)
    with pytest.raises(CommandError):
        e.attach_object([a], r)
    g = e.scene.graph
    g.setdefault("props", {}).setdefault(a, {})["parent"] = r  # a file made by hand
    assert PN.holder_moves(G.Graph(g), AT.base_of(g, SO.end_of(g, r))) in (True, False)


def test_a_copied_rope_hangs_on_the_copied_posts():
    e = Engine()
    a, b, r = line(e)
    h = e.hang_on_cable(r, hang="bulbs", count=3)["id"]
    was = params(e, r)
    made = e.duplicate_objects([a, b, r, h], move=[0.0, 5.0, 0.0])["copies"]
    p = params(e, made[r])
    assert [AT.parents_of(e.scene.graph, p[on]) for on in ("start_on", "end_on")] == [[made[a]], [made[b]]] and params(e, r) == was
    for k in (r, h):
        for new, old in zip(bounds(e, made[k]), bounds(e, k), strict=True):
            np.testing.assert_allclose(new, np.add(old, [0, 5, 0]), atol=1e-3)
    alone = e.duplicate_objects([r], move=[0.0, 1.0, 0.0])["copies"][r]
    p = params(e, alone)
    assert not p["start_on"] and not p["end_on"]
    np.testing.assert_allclose(bounds(e, alone)[0], np.add(bounds(e, r)[0], [0, 1, 0]), atol=1e-3)


@pytest.mark.parametrize("what", ["post", "empty"])
@pytest.mark.parametrize("how", ["remove_object", "remove_objects", "delete_node"])
def test_a_rope_stays_when_what_holds_it_is_deleted(how, what):
    e = Engine()
    _a, b, r = line(e)
    if how != "delete_node":  # (deleting the last step of a moved post takes back the move)
        e.transform_object(b, move=[0.0, 1.0, 0.0])
    if what == "empty":
        b = params(e, r)["end_on"]
    before, undo = bounds(e, r), len(e._undo)
    node = SO.end_of(e.scene.graph, b)
    getattr(e, how)({"remove_object": b, "remove_objects": [b], "delete_node": node}[how])
    assert len(e._undo) == undo + 1
    assert bool(params(e, r)["end_on"]) == (what == "post")
    np.testing.assert_allclose(bounds(e, r), before, atol=1e-6)


def test_hung_things_have_their_own_colours_and_no_wires_over_them():
    from orrunfx.app import geo_overlay as O
    from orrunfx.render.look_scene import shown_colours

    e = Engine()
    r = e.hang_cable([0, 0, 3], [4, 0, 3], kind="rope")
    assert not len(O.build(e.geometry(r["node"])).edges)
    for hang, kinds in (("flags", 5), ("cloths", 3), ("bulbs", 2)):
        g = I.real(e.geometry(e.hang_on_cable(r["id"], hang=hang, count=10)["node"]))
        assert len({tuple(np.round(c, 3)) for c in shown_colours(g).values()}) >= kinds
        assert not len(O.build(g).edges)


def test_wind_leans_a_cable_and_leaves_its_ends():
    e = Engine()
    r = e.hang_cable([0, 0, 3], [4, 0, 3], kind="rope", sag=0.6)
    still = bounds(e, r["id"])
    e.set_node_param(r["node"], "wind", 12.0)
    e.set_node_param(r["node"], "wind_way", 90.0)
    blown = bounds(e, r["id"])
    assert blown[1][1] > still[1][1] + 0.05 and blown[0][2] > still[0][2]
    assert blown[0][0] == pytest.approx(still[0][0], abs=0.02)


def test_cable_refusals():
    e = Engine()
    for bad, why in ((dict(start=[0, 0, 1]), "two ends"), (dict(start=[0, 0, 1], end=[0, 0, 1]), "same place"), (dict(kind="string"), "kind is one of"),
                     (dict(start=[0, 0, 1], end=[2, 0, 1], length=1.0), "length"), (dict(sag=0.1, length=5.0), "not both")):  # fmt: skip
        with pytest.raises(CommandError, match=why):
            e.hang_cable(**bad)
    a = box(e, "Box", (0, 0, 1), (0.1, 0.1, 0.1))
    with pytest.raises(CommandError, match="is not a cable"):
        e.hang_on_cable(a, hang="bulbs")


# -- reference pictures -------------------------------------------------------------------------------
def picture(path, w, h, colour=(200, 30, 30)):
    import av

    f = av.VideoFrame.from_ndarray(np.full((h, w, 3), colour, np.uint8), format="rgb24")
    with av.open(str(path), "w", format="image2") as box:
        s = box.add_stream("png", rate=1)
        s.width, s.height, s.pix_fmt = w, h, "rgb24"
        for p in (*s.encode(f), *s.encode()):
            box.mux(p)
    return str(path)


def corners(e, key):
    from orrunfx.app.reference_view import ReferencePictures
    from orrunfx.core import attach as AT

    p = e.scene.graph["nodes"][AT.base_of(e.scene.graph, SO.end_of(e.scene.graph, key))]["params"]
    return ReferencePictures().shown(key, p, 0.0, 24.0).placed(matrix(e, key))


def test_front_and_side_stand_square_the_same_height_on_the_ground(tmp_path):
    pytest.importorskip("PySide6")
    e = Engine()
    undo = len(e._undo)
    r = e.add_reference_pictures({"front": picture(tmp_path / "f.png", 60, 120), "side": picture(tmp_path / "s.png", 240, 120)}, height=1.8)
    assert len(e._undo) == undo + 1 and set(r["objects"]) == {"front", "right"}
    F, S = corners(e, r["objects"]["front"]), corners(e, r["objects"]["right"])
    for P, wide in ((F, 0.9), (S, 3.6)):
        assert np.ptp(P[:, 2]) == pytest.approx(1.8) and P[:, 2].min() == pytest.approx(0.0, abs=1e-9)
        assert np.linalg.norm(P[1] - P[0]) == pytest.approx(wide) and P[0][2] < P[3][2]
    assert np.ptp(F[:, 1]) < 1e-9 and np.ptp(S[:, 0]) < 1e-9  # square to each other
    assert F[1][0] > F[0][0] and S[1][1] > S[0][1]  # neither is mirrored: seen from -Y and from +X, right is right
    assert F[0][1] > 0 and S[0][0] < 0  # behind what is modelled


def test_no_render_has_a_reference_picture(tmp_path):
    e = Engine()
    r = e.add_reference_pictures({"front": picture(tmp_path / "f.png", 60, 120)})
    g = e.geometry(SO.end_of(e.scene.graph, r["objects"]["front"]))
    assert g.count("point") == 0 and g.count("prim") == 0


def test_which_picture_of_a_sequence_shows():
    p = {"frames": 4, "start_frame": 10, "frame_offset": 2, "cyclic": False}
    assert [PN.picture_number(p, f) for f in (0, 10, 12.9, 13, 40)] == [2, 2, 4, 5, 5]
    assert [PN.picture_number({**p, "cyclic": True}, f) for f in (9, 10, 14, 15)] == [5, 2, 2, 3]


def test_picture_refusals(tmp_path):
    e = Engine()
    (tmp_path / "words.png").write_text("not a picture")
    for bad, why in (({}, "pictures is"), ({"front": str(tmp_path / "none.png")}, "there is no picture"), ({"front": str(tmp_path / "words.png")}, "not a picture"),
                     ({"inside": "x.png"}, "a view is one of")):  # fmt: skip
        with pytest.raises(CommandError, match=why):
            e.add_reference_pictures(bad)
