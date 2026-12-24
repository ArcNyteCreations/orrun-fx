# SPDX-License-Identifier: GPL-3.0-or-later
"""Move: from here to there without keys (core/move_nodes.py, core/move_commands.py)."""

import numpy as np
import pytest

from orrunfx.core import move_nodes as M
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
