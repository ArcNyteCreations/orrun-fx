# SPDX-License-Identifier: GPL-3.0-or-later
"""What a lamp can have on it, blockers and light portals (docs/plans/light-and-render.md): commands, files, and what the
renderer is given."""

import math

import numpy as np
import pytest

from orrunfx import look as L
from orrunfx.core.commands import CommandError, Engine

R = pytest.importorskip("orrunrender.look")


@pytest.fixture
def e():
    e = Engine()
    e.create_object("rigid_box", name="box")
    e.set_lighting(world={"kind": "const"})
    e.add_light(kind="spot", name="lamp1", position=[2.0, 0.0, 3.0], target=[0.0, 0.0, 0.0], power=100.0)
    return e


def drawn(e):
    from orrunfx.core.lighting_commands import scene_look
    from orrunrender.scene import Scene

    sc = Scene()
    d, _ = L.lighting.render_dict(scene_look(e.scene))
    _, notes = R.apply_look(sc, d, names=[])
    return sc, [n for n in notes if "exposure" not in n]


def light(e, name):
    return next(x for x in e.get_lighting()["lights"] if x["name"] == name)


def test_names_match_the_renderer():
    from orrunrender import lampfx

    assert lampfx.PATTERNS == L.PATTERNS and lampfx.BLOCKER_KINDS == L.BLOCKER_KINDS


def test_a_plain_lamp_is_written_as_before(e):
    row = light(e, "lamp1")
    assert not set(row) & set(L.LIGHT_LATER) and "blockers" not in e.scene.lighting
    sc, notes = drawn(e)
    lamp = next(x for x in sc.lamps if x.name == "lamp1")
    assert lamp.fx is None and lamp.seen is None and not notes


def test_what_a_lamp_has_on_it_reaches_the_renderer(e):
    e.set_light("lamp1", gel=[1.0, 0.5, 0.25], pattern="leaves", pattern_size=[2, 1], pattern_rotation=90, flap_length=0.2, flap_top=30.0,
                glossy=0.0, cast_shadow=False, visible_camera=True)
    assert light(e, "lamp1")["pattern"] == "leaves" and "ies" not in light(e, "lamp1")
    sc, notes = drawn(e)
    lamp = next(x for x in sc.lamps if x.name == "lamp1")
    assert not notes
    assert lamp.color[1] / lamp.color[0] == pytest.approx(0.5)
    assert lamp.fx.pattern.size == (2.0, 1.0) and lamp.fx.pattern.rotation == pytest.approx(math.pi / 2)
    assert lamp.fx.flaps[2] == (30.0, 0.2) and lamp.fx.factors == (1.0, 0.0, 1.0)
    assert not lamp.seen.cast_shadow and lamp.seen.shown
    up = lamp.matrix() @ np.array([0.0, 1.0, 0.0])
    assert up[2] > 0.5 and abs(up[1]) < 1e-9  # its picture stands upright
    e.undo()
    assert "pattern" not in light(e, "lamp1")


def test_what_cannot_be_read_is_told(e, tmp_path):
    (tmp_path / "a.ies").write_text("nothing")
    e.set_light("lamp1", pattern=str(tmp_path / "gone.png"), ies=str(tmp_path / "a.ies"))
    sc, notes = drawn(e)
    assert len(notes) == 2 and next(x for x in sc.lamps if x.name == "lamp1").fx is None


@pytest.mark.parametrize("bad", [{"gel": [2, 0, 0]}, {"gel": [1, 1]}, {"pattern_softness": 2}, {"pattern_size": [1, 2, 3]}, {"flap_left": 120},
                                 {"portal": True}, {"pattern": 3}, {"visible_camera": 1}, {"glossy": float("nan")}])
def test_wrong_settings_are_refused(e, bad):
    before = e.scene.lighting
    with pytest.raises(CommandError):
        e.set_light("lamp1", **bad)
    assert e.scene.lighting == before


def test_blockers(e):
    e.add_blocker(light="lamp1", density=0.5)
    b = e.get_lighting()["blockers"][0]
    assert b["name"] == "blocker1" and list(b["lights"]) == ["lamp1"]
    sc, _ = drawn(e)
    got = sc.blockers[0]
    w, v = got.rotation[0], np.array(got.rotation[1:])
    facing = np.array([0.0, 0.0, 1.0])
    facing = facing + 2 * np.cross(v, np.cross(v, facing) + w * facing)
    assert abs(facing @ np.array(light(e, "lamp1")["direction"])) == pytest.approx(1.0, abs=1e-6)
    e.set_light("lamp1", rename="main")
    assert e.get_lighting()["blockers"][0]["lights"] == ("main",)
    e.set_light("main", enabled=False)
    assert not drawn(e)[0].blockers  # nothing left for it to hold back; it must not fall on the other lamps
    e.set_blocker("blocker1", kind="sphere", lights=[], size=[1, 1, 1], rename="ball")
    assert drawn(e)[0].blockers[0].kind == "sphere"
    for bad in ({"kind": "star"}, {"size": [0, 1, 1]}, {"density": 2}, {"lights": ["nope"]}, {"nope": 1}):
        with pytest.raises(CommandError):
            e.set_blocker("ball", **bad)
    e.remove_blocker("ball")
    assert "blockers" not in e.get_lighting()
    e.undo()  # each command is one step
    assert [b["name"] for b in e.get_lighting()["blockers"]] == ["ball"]
    e.undo()
    assert e.get_lighting()["blockers"][0]["name"] == "blocker1"


def test_older_scenes_keep_their_shadows():
    from orrunfx.scene.fileformat import _v44_to_v45

    d = _v44_to_v45({"lighting": {"lights": [{"name": "a", "cast_shadow": False}, {"name": "b"}]}})
    assert d["lighting"]["lights"] == [{"name": "a", "cast_shadow": True}, {"name": "b"}]
    assert _v44_to_v45({}) == {} and _v44_to_v45({"lighting": None}) == {"lighting": None}


def test_a_saved_scene_keeps_them(e, tmp_path):
    e.set_light("lamp1", pattern="blinds", gel=[1, 0, 0])
    e.add_blocker("sphere", lights=["lamp1"])
    was = e.get_lighting()
    e.save_scene(str(tmp_path / "a.orrun"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "a.orrun"))
    assert e2.get_lighting() == was


def test_portals_stand_in_the_windows(e):
    node = e.building_add(kind="cottage", at=[5.0, 3.0, 0.0], turn=30.0, detail="far")["nodes"]["building"]
    e.add_portals(node, most=6)
    rows = [x for x in e.get_lighting()["lights"] if x.get("portal")]
    assert 1 <= len(rows) <= 6
    assert rows[0]["size"] * rows[0]["size_y"] >= rows[-1]["size"] * rows[-1]["size_y"]
    mid = np.array([5.0, 3.0])
    for r in rows:  # each looks into the house, and lies level with the wall's outside
        assert (mid - np.array(r["position"][:2])) @ np.array(r["direction"][:2]) > 0.5
        assert 0.3 < r["position"][2] < 6.0
    e.undo()
    assert not any(x.get("portal") for x in e.get_lighting()["lights"])
    e.redo()
    e.add_portals(node, most=2)  # again: the old ones go
    assert sum(bool(x.get("portal")) for x in e.get_lighting()["lights"]) == 2
    sc, _ = drawn(e)
    assert len(sc.light_portals) == 2 and not any(x.name.startswith("portal") for x in sc.lamps)
    from orrunrender.lampfx import _matrix

    m = _matrix(np.array(sc.light_portals[0].rotation))
    assert abs(m[2, 0]) < 1e-9 and m[2, 1] == pytest.approx(1.0)  # its width runs level, its height up
