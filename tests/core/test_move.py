# SPDX-License-Identifier: GPL-3.0-or-later
"""Move: from here to there without keys (core/move_nodes.py, core/move_commands.py)."""

import numpy as np
import pytest

from orrunfx.core import move_nodes as M
from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine


def _p(**k):
    return {**M.DEFAULTS, "end": (4.0, 0.0, 0.0), **k}


def _box(e, name="ship", at=(1.0, 2.0, 3.0)):
    e.create_node("box_mesh", name=name, params={"center": list(at), "size": [1.0, 1.0, 1.0]})
    e.set_node_flag(name, "display")


def _mid(e, node, frame):
    P = e.geometry(node, frame=frame).P
    return (P.min(0) + P.max(0)) / 2


def test_the_ends_are_exact_and_it_stays_there():
    for ease in M.EASES:
        p = _p(ease=ease, bend=(0.0, 1.0, 0.0))
        for f, want in ((-10, 0.0), (0, 0.0), (48, 4.0), (500, 4.0)):
            assert np.allclose(M.at(p, f, 24)[1], [want, 0, 0], atol=1e-12), (ease, f)


def test_a_bent_way_keeps_its_speed_and_passes_the_bend():
    p = _p(ease="steady", bend=(0.0, 2.0, 0.0))
    P = np.array([M.at(p, f, 24)[1] for f in np.linspace(0, 48, 97)])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    assert d.max() / d.min() < 1.01
    assert np.allclose(P[48], [2.0, 2.0, 0.0], atol=1e-6)


def test_there_and_back_and_again():
    p = _p(ease="steady", repeat="there and back")
    assert np.allclose([M.at(p, f, 24)[1][0] for f in (24, 48, 72, 96, 120)], [2, 4, 2, 0, 2])
    p["repeat"] = "again and again"
    assert np.allclose([M.at(p, f, 24)[1][0] for f in (24, 72)], [2, 2])


@pytest.mark.parametrize("front, v", [("-Y", (0, -1, 0)), ("+X", (1, 0, 0)), ("+Y", (0, 1, 0)), ("-X", (-1, 0, 0))])
def test_its_front_points_the_way_it_goes(front, v):
    end = np.array([3.0, 2.0, 1.0])
    R, _ = M.at(_p(end=end, face="turn and tilt", front=front), 10, 24)
    assert np.allclose(R @ v, end / np.linalg.norm(end), atol=1e-9)
    R, _ = M.at(_p(end=end, face="turn", front=front), 10, 24)
    assert np.allclose(R @ v, np.array([3, 2, 0]) / np.sqrt(13), atol=1e-9)


def test_move_a_mesh_then_change_it_in_one_undo_step_each():
    e = Engine()
    _box(e)
    r = e.animate_move("ship", to=[5, 2, 3], seconds=2)
    fps, node = e.scene.settings.fps, r["node"]
    assert e.scene.graph["display"] == node and r["frames"] == [0, 2 * fps]
    assert np.allclose(_mid(e, node, 0), [1, 2, 3]) and np.allclose(_mid(e, node, 2 * fps), [5, 2, 3])
    n = len(e.scene.graph["nodes"])
    again = e.animate_move("ship", by=[0, 0, 2], seconds=1)
    assert again["node"] == node and len(e.scene.graph["nodes"]) == n
    assert np.allclose(_mid(e, node, fps), [1, 2, 5])
    e.undo()
    assert np.allclose(_mid(e, node, 2 * fps), [5, 2, 3])
    e.undo()
    assert node not in e.scene.graph["nodes"] and e.scene.graph["display"] == "ship"


def test_it_goes_after_what_shapes_the_object():
    e = Engine()
    _box(e)
    e.create_node("transform_geometry", name="lift", params={"translate": [0, 0, 1]})
    e.connect("ship", "geometry", "lift", "geometry")
    r = e.animate_move("ship", by=[1, 0, 0])
    assert {"from": "lift", "to": r["node"]}.items() <= {k: v for x in e.scene.graph["links"] if x["to"] == r["node"] for k, v in x.items()}.items()
    assert np.allclose(r["start"], [1, 2, 4])


def test_move_a_field_bakes_it_once():
    from orrunfx.render.orrun import field_items

    e = Engine()
    e.create_node("field_box", name="hull", params={"size": [1.0, 0.5, 0.5], "center": [1.0, 0.0, 0.0]})
    r = e.animate_move("hull", to=[1, 0, 4], turn=[0, 0, 90])
    end = r["frames"][1]
    lo, hi = e.field(r["node"], frame=end).bounds()
    assert np.allclose((np.array(lo) + hi) / 2, [1, 0, 4], atol=1e-6)
    a, b = (field_items(e, r["node"], f, 32)[0] for f in (0.0, end))
    assert a.store is b.store
    assert np.allclose(b.matrix @ [1, 0, 0, 1], [1, 0, 4, 1]) and np.allclose(b.matrix[:3, 0], [0, 1, 0], atol=1e-9)


def test_a_camera_and_an_animated_box():
    e = Engine()
    cam = e.create_camera("cam")
    r = e.animate_move("cam", to=[0, -9, 2], seconds=1)
    assert cam and np.allclose(e.list_cameras(frame=r["frames"][1])["cameras"][0]["at"]["eye"], [0, -9, 2], atol=1e-6)
    with pytest.raises(CommandError, match="camera"):
        e.animate_move("cam", to=[0, 0, 0], bob=1.0)


def test_bad_asks_say_why():
    e = Engine()
    _box(e)
    for kw, words in (({}, "where it goes"), ({"to": [1, 2]}, "x, y, z"), ({"to": [0, 0, 0], "by": [0, 0, 0]}, "not both"),
                      ({"to": [0, 0, 0], "ease": "zoom"}, "ease"), ({"to": [0, 0, float("nan")]}, "to")):
        with pytest.raises(CommandError, match=words):
            e.animate_move("ship", **kw)
    with pytest.raises(CommandError, match="nothing in the scene"):
        e.animate_move("ghost", to=[0, 0, 0])


def test_the_bend_handle_sits_in_the_middle_of_the_way():
    from orrunfx.core import handles as H

    s, p = H.spec("geometry_move", "bend"), _p()
    assert np.allclose(H.describe(s, p)["origin"], [2, 0, 0])
    assert np.allclose(H.drag(s, p, "center", to=[2, 1, 0])["bend"], [0, 1, 0])


def test_an_older_moonlit_scene_keeps_its_own_lamp_and_gets_no_moon():
    from pathlib import Path

    e = Engine()
    e.load_scene(str(Path(__file__).parents[1] / "data" / "scenes" / "format35-moonlit-before-moons.orrun"))
    assert [x["name"] for x in e.scene.lighting["lights"]][0] == "moon" and not e.scene.lighting.get("night")


def test_a_ready_effect_moves_once():
    e = Engine()
    for kind in ("force_field", "shockwave"):
        e.create_effect(kind, name=kind)
        r = e.animate_move(kind, by=[30, 0, 0])
        out = [k for k in e.effect_outputs() if k.startswith(kind)]
        assert len(out) == 1 and any(x["from"] == r["node"] and x["to"] == out[0] for x in e.scene.graph["links"])


def test_a_subnet_that_makes_two_things_asks_which():
    from orrunfx.core import nets as N

    e = Engine()
    _box(e, "a")
    _box(e, "b", (5, 0, 0))
    e._edit("net", lambda g: (N.editable(g).__setitem__("pair", {"label": "pair", "pos": [0, 0], "params": []}),
                              [g.edit_node(k).__setitem__(N.KEY, "pair") for k in ("a", "b")]))
    e.set_node_flag("b", "display", False)
    with pytest.raises(CommandError, match="a, b"):
        e.animate_move("pair", by=[1, 0, 0])


def test_a_shorter_second_move_takes_the_place_of_the_first():
    e = Engine()
    e.create_camera("cam")
    e.animate_move("cam", to=[9, 9, 9], seconds=4)
    r = e.animate_move("cam", to=[5, -5, 2], seconds=1)
    assert np.allclose(e.list_cameras(frame=r["frames"][1] + 60)["cameras"][0]["at"]["eye"], [5, -5, 2], atol=1e-6)


def test_an_animated_box_keeps_its_turn_and_goes_on_from_where_it_is():
    from orrunfx.solvers.animated import sample

    e = Engine()
    e.create_object("animated_box", "box", half_extents=[1, 1, 1], keys=[{"time": 0.0, "position": [0, 0, 1], "rotation": [0, 0, 45]}])
    e.animate_move("box", to=[1, 0, 1], seconds=1)
    fps = e.scene.settings.fps
    e.animate_move("box", to=[1, 5, 1], seconds=1, start_frame=2 * fps)
    box = e.scene.find("box")
    for t, want in ((0, (0, 0, 1)), (1, (1, 0, 1)), (2, (1, 0, 1)), (3, (1, 5, 1))):
        assert np.allclose(sample(box, t)[0], want, atol=1e-6), t
    assert all(np.allclose(k.rotation, (0, 0, 45), atol=1e-6) for k in box.keys)


def test_a_moving_mesh_carries_its_speed_for_motion_blur():
    e = Engine()
    _box(e, at=(0, 0, 0))
    r = e.animate_move("ship", to=[10, 0, 0], seconds=1, ease="steady")
    speed = e.geometry(r["node"], frame=e.scene.settings.fps / 2).read("point", "velocity")
    assert np.allclose(speed, [10, 0, 0], atol=1e-6)


def _place(e, name, frame):
    return np.array(e.object_place(name, frame)["location"])


@pytest.mark.parametrize("type_", ["field_box", "box_mesh"])
def test_an_object_of_the_scene_moves_and_is_still_that_object(type_):
    e = Engine()
    a, b = e.add_shape(type_, name="Ship")["id"], e.add_shape("field_sphere", name="Moon")["id"]
    fps = e.scene.settings.fps
    r = e.animate_move(a, by=[4, 0, 0], seconds=1, ease="steady")
    assert next(o for o in e.list_objects()["objects"] if o["id"] == a)["node"] == r["node"] and e.list_objects()["active"] == b
    c = _place(e, a, 0)
    assert np.allclose(_place(e, a, fps) - c, [4, 0, 0], atol=1e-6)
    # dragged half way along: the whole way goes with it, and it stays one Move
    e.transform_object(a, move=[0, 2, 0], frame=fps / 2)
    assert np.allclose(_place(e, a, 0), c + [0, 2, 0], atol=1e-6) and np.allclose(_place(e, a, fps), c + [4, 2, 0], atol=1e-6)
    # a turn and an even scale about its middle leave the way where it is
    e.transform_object(a, turn=[0, 0, 30], scale=2.0, frame=fps / 2)
    p = e.object_place(a, fps / 2)
    assert np.allclose(p["location"], c + [2, 2, 0], atol=1e-6) and np.allclose(p["rotation"], [0, 0, 30]) and np.allclose(p["scale"], 2)
    assert np.allclose(e.object_middle(a, fps / 2), c + [2, 2, 0], atol=1e-3)
    e.place_object(a, location=[0, 0, 5], frame=fps)
    assert np.allclose(_place(e, a, fps), [0, 0, 5], atol=1e-6) and np.allclose(_place(e, a, 0), [-4, 0, 5], atol=1e-6)
    e.place_object(a, rotation=[0, 0, 90], frame=fps)
    p = e.object_place(a, fps)
    assert np.allclose(p["location"], [0, 0, 5], atol=1e-6) and np.allclose(p["rotation"], [0, 0, 90])
    again = e.animate_move(a, to=[9, 0, 0])
    assert again["node"] == r["node"] and np.allclose(_place(e, a, fps), [9, 0, 0], atol=1e-6)
    with pytest.raises(CommandError, match="already animated to a point"):
        e.key_object(a, 3)


def test_a_turned_moving_object_scales_and_turns_about_a_far_point():
    e = Engine()
    a = e.add_shape("field_box")["id"]
    e.animate_move(a, start=[0, 0, 0], to=[6, 0, 0], seconds=1, ease="steady", turn=[0, 0, 90])
    f = e.scene.settings.fps
    e.transform_object(a, turn=[0, 0, 90], pivot=[0, 0, 0], frame=f)
    assert np.allclose(e.object_middle(a, f), [0, 6, 0], atol=1e-3)
    e.transform_object(a, scale=0.5, pivot=[0, 0, 0], frame=f)
    assert np.allclose(e.object_middle(a, f), [0, 3, 0], atol=1e-3)


def test_taking_a_move_away_keeps_what_was_done_with_the_thing():
    e = Engine()
    box, ball = e.add_shape("field_box", name="Box")["id"], e.add_shape("field_sphere", name="Ball")["id"]
    e.combine_objects(box, ball, "cut")
    before = {(k["from"], k["to"], k["in"]) for k in e.scene.graph["links"]}
    records = {k: dict(r) for k, r in SO.records(e.scene.graph).items()}
    move = e.animate_move(ball, by=[1, 0, 0])["node"]
    assert e.stop_moving(ball)["removed"] == move
    assert {(k["from"], k["to"], k["in"]) for k in e.scene.graph["links"]} == before
    assert {k: dict(r) for k, r in SO.records(e.scene.graph).items()} == records
    e.undo()
    assert move in e.scene.graph["nodes"], "one undo step"
    e.redo()
    with pytest.raises(CommandError, match="no Animate to Point"):
        e.stop_moving(ball)


def test_a_rock_moves_and_the_land_does_not():
    e = Engine()
    rock = e.add_shape("rock")["id"]
    a = _place(e, rock, 0)
    e.animate_move(rock, by=[3, 0, 0], seconds=1)
    assert np.allclose(_place(e, rock, e.scene.settings.fps) - a, [3, 0, 0], atol=1e-6)


def _hung(turn=(0.0, 0.0, 30.0)):
    e = Engine()
    _box(e, "table", (0.0, 0.0, 0.0))
    _box(e, "cup", (2.0, 0.0, 1.0))
    e.attach_object("cup", to="table")
    e.place_object("table", location=[0.0, 0.0, 1.0], rotation=list(turn))
    return e


def test_something_attached_ends_at_the_point_in_the_world():
    e = _hung()
    fps = e.scene.settings.fps
    was = _mid(e, "cup", 0)
    r = e.animate_move("cup", to=[0, 3, 0], seconds=1)
    assert np.allclose(_mid(e, r["node"], 0), was, atol=1e-6) and np.allclose(r["start"], was, atol=1e-6)
    assert np.allclose(_mid(e, r["node"], fps), [0, 3, 0], atol=1e-6) and np.allclose(r["end"], [0, 3, 0], atol=1e-6)
    r = e.animate_move("cup", to=[5, 1, 2], start=[1, 1, 1])  # the same move, changed
    assert np.allclose(_mid(e, r["node"], 0), [1, 1, 1], atol=1e-6) and np.allclose(_mid(e, r["node"], fps), [5, 1, 2], atol=1e-6)
    r = e.animate_move("cup", by=[0, 0, 2], bend=[1, 0, 0], ease="steady")
    assert np.allclose(_mid(e, r["node"], fps), [1, 1, 3], atol=1e-6)
    assert np.allclose(_mid(e, r["node"], fps / 2), [2, 1, 2], atol=1e-3)


def test_what_hangs_on_a_moving_thing_goes_along_and_still_arrives():
    e = _hung()
    fps = e.scene.settings.fps
    was = _mid(e, "cup", 0)
    e.animate_move("table", by=[4, 0, 0], turn=[0, 0, 90], seconds=1)
    assert e.scene.graph["objects"]["table"]["node"] == "table_move"
    assert np.allclose(_mid(e, "cup", 0), was, atol=1e-6)
    turned = np.array([-was[1], was[0], was[2]]) + [4, 0, 0]
    assert np.allclose(_mid(e, "cup", fps), turned, atol=1e-6)
    r = e.animate_move("cup", to=[0, 3, 0], seconds=1)
    assert np.allclose(_mid(e, r["node"], fps), [0, 3, 0], atol=1e-6)


def test_an_attached_camera_and_box_arrive_too():
    from orrunfx.core.render_camera import camera_at

    e = _hung()
    fps = e.scene.settings.fps
    cam = e.create_camera("Cam", eye=[2, -4, 1], target=[0, 0, 1])["camera"]
    e.attach_object(cam, to="table", keep=False)
    r = e.animate_move(cam, to=[1, -5, 2], seconds=1)
    assert np.allclose(camera_at(e.scene, fps, cam)["eye"], [1, -5, 2], atol=1e-6) and np.allclose(r["end"], [1, -5, 2], atol=1e-6)
    e.create_object("animated_box", "lift", half_extents=[0.1, 0.1, 0.1], keys=[{"time": 0.0, "position": [0, 0, 2]}])
    e.attach_object("lift", to="table")
    r = e.animate_move("lift", to=[3, 0, 0], seconds=1)
    from orrunfx.core.attach import Places

    assert np.allclose(Places(e.scene.graph, e.scene, fps).place("lift")[:3, 3], [3, 0, 0], atol=1e-6)


def test_something_on_a_simulated_body_waits_until_the_simulation_is_known():
    e = Engine()
    _box(e, "flag")
    e.create_object("rigid_box", "crate", half_extents=[0.5, 0.5, 0.5], position=[0, 0, 3])
    e.attach_object("flag", to="crate")
    with pytest.raises(CommandError, match="not known yet"):
        e.animate_move("flag", to=[0, 0, 5], seconds=1)


def test_several_objects_travel_as_one():
    e = Engine()
    a, b, hung = (e.add_shape(t, pos=p)["id"] for t, p in (("field_box", [0, 0, 0]), ("field_sphere", [3, 0, 0]), ("field_box", [0, 0, 4])))
    e.attach_object([hung], a)
    fps = e.scene.settings.fps
    e.animate_move(b, by=[0, 1, 0], seconds=1, bob=1.0, bob_seconds=4)  # this one has a way already
    was = {k: np.array(e.object_middle(k, fps)) for k in (a, b, hung)}
    n = len(e.get_history()["undo"])
    assert len(e.animate_objects([a, b, hung], [5, 0, 0], frame=fps, seconds=1)["moved"]) == 2, "what hangs on one of them rides along"
    assert len(e.get_history()["undo"]) == n + 1
    for k in (a, hung):
        assert np.allclose(e.object_middle(k, fps), was[k], atol=1e-3), "nothing jumps"
        assert np.allclose(e.object_middle(k, 2 * fps), was[k] + [5, 0, 0], atol=1e-3)
    p = e.get_node(SO.end_of(e.scene.graph, b))["params"]
    assert np.allclose(p["end"], was[b] + [5, 0, -1], atol=1e-3), "to the place, without the bob of that frame"
    e.undo()
    assert np.allclose(e.object_middle(a, 2 * fps), was[a], atol=1e-3)


def test_when_one_of_several_cannot_travel_none_does():
    e = Engine()
    a = e.add_shape("field_box")["id"]
    e.create_object("rigid_box", "Crate", half_extents=[0.5, 0.5, 0.5], position=[4, 0, 2])
    before = e.scene.graph
    with pytest.raises(CommandError, match="simulated"):
        e.animate_objects([a, "Crate"], [1, 0, 0])
    assert e.scene.graph == before
