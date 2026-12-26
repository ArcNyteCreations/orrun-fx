# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects as nodes, commands and files (docs/FORCES.md, gate 12 of docs/plans/force-objects.md)."""

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.coupling.force_presets import FORCE_PRESETS


@pytest.mark.parametrize("preset", list(FORCE_PRESETS))
def test_every_preset_is_made_moved_saved_and_undone(preset, tmp_path):
    e = Engine()
    before = e.scene.to_dict()
    got = e.create_force(preset, "f", position=[1.0, 2.0, 3.0])
    assert got["kind"] == "force" and got["type"] == FORCE_PRESETS[preset].force.type
    e.translate_object("f", [0.0, 0.0, 1.0])
    e.set_param("f", "radius", 0.3)
    e.move_handle("f", "position", "x", by=[1.0, 0.0, 0.0])
    f = e.scene.forces[0]
    assert np.allclose(f.position, (2.0, 2.0, 4.0)) and f.radius == 0.3
    e.save_scene(str(tmp_path / "a.orrun"))
    b = Engine()
    b.load_scene(str(tmp_path / "a.orrun"))
    assert b.scene.forces == e.scene.forces
    e.delete_object("f")
    assert not e.scene.forces
    for _ in range(5):
        e.undo()
    assert e.scene.to_dict()["forces"] == before["forces"] == []


@pytest.mark.usefixtures("vulkan")
def test_keyframes_travel_with_the_force_into_the_simulation():
    e = Engine()
    e.create_force("wind", "w")
    e.set_keyframe("w", "speed", 0, 2.0)
    e.set_keyframe("w", "speed", 10, 12.0)
    e.set_keyframe("w", "position.x", 10, 5.0)
    f = e.scene.forces[0]
    assert set(f.anim) == {"speed", "position.x"} and f.speed == 2.0
    e.create_object("rigid_box", "b", position=[0, 0, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.step(5)
    assert 2.0 < e.sim.solvers["force"].field.recs[0, 12] < 12.0
    g = G.graph_from_scene(e.scene)  # a scene without a network gets the keys back on its node
    assert set(g["nodes"]["w"]["anim"]) == {"speed", "position.x"}


def test_a_moved_force_keeps_its_keys_but_those_of_its_place():
    e = Engine()
    e.create_force("fan", "w", position=[0, 0, 1])
    e.set_keyframe("w", "speed", 10, 12.0)
    e.set_keyframe("w", "position.x", 10, 5.0)
    e.create_node("transform", "up", params={"translate": [0, 0, 1.0], "scale": 2.0})
    solver = G.Graph(e.scene.graph).solver_node("force")
    e.disconnect("w", "objects", solver, "objects")
    e.connect("w", "objects", "up", "objects")
    e.connect("up", "objects", solver, "objects")
    f = e.scene.forces[0]
    assert set(f.anim) == {"speed"} and f.position[2] == 4.0 / 2 + 1.0 and f.radius == 2 * FORCE_PRESETS["fan"].force.radius


def test_an_array_copies_forces():
    b = G.NODE_TYPES["array"]
    assert b  # copies are named like every other object's
    e = Engine()
    e.create_force("fan", "w", position=[0, 0, 1])
    e.create_node("array", "row", params={"count": 3, "offset": [1.0, 0, 0]})
    solver = G.Graph(e.scene.graph).solver_node("force")
    e.disconnect("w", "objects", solver, "objects")
    e.connect("w", "objects", "row", "objects")
    e.connect("row", "objects", solver, "objects")
    assert [(f.name, f.position[0]) for f in e.scene.forces] == [("w", 0.0), ("w.001", 1.0), ("w.002", 2.0)]


def test_what_cannot_be_is_refused():
    e = Engine()
    with pytest.raises(CommandError):
        e.create_force("gale")
    with pytest.raises(CommandError):
        e.create_force("wind", "w", position=[0, 0, float("nan")])
    with pytest.raises(CommandError, match="rides on"):
        e.create_force("magnet", "m", attach_to="nobody")
        e.build()


def test_handles_hide_while_it_rides_on_a_box():
    e = Engine()
    e.create_object("rigid_box", "b", position=[0, 0, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.create_force("magnet", "m", attach_to="b")
    assert e.get_handles("m")["handles"] == []
    e.set_param("m", "attach_to", "")
    assert {h["name"] for h in e.get_handles("m")["handles"]} == {"position", "rotation", "radius"}


def test_particles_feel_the_same_forces():
    e = Engine()
    e.create_force("wind", "w")
    e.set_param("w", "gusts", 0.0)
    for kind, name, params in (("line", "drops", {}), ("sim_begin", "sim", {}), ("force_objects", "feel", {"drag": 5.0}),
                               ("particle_step", "fall", {}), ("sim_end", "state", {})):
        e.create_node(kind, name, params=params)
    for a, out, b, into in (("drops", "geometry", "sim", "geometry"), ("sim", "geometry", "feel", "geometry"), ("w", "objects", "feel", "forces"),
                            ("feel", "geometry", "fall", "geometry"), ("fall", "geometry", "state", "geometry"), ("sim", "zone", "state", "zone")):
        e.connect(a, out, b, into)
    v = np.asarray(e.geometry("state", frame=24).read("point", "v"))
    assert np.allclose(v[:, 0], 6.0 * (1.0 - np.exp(-5.0 * 24 / 24)), rtol=0.05)


def test_the_outline_points_where_the_force_does():
    from orrunfx.app.force_view import lines

    e = Engine()
    for k in FORCE_PRESETS:
        e.create_force(k, k, position=[0, 0, 1.0])
    seen = {n: pts for n, _on, pts in lines(e.scene, 0.0)}
    assert set(seen) == set(FORCE_PRESETS) and all(len(p) % 2 == 0 and np.isfinite(p).all() for p in seen.values())
    assert seen["fan"][:, 0].max() > 1.0 and seen["fan"][:, 0].min() > -0.01  # along +X from where it stands
    assert not lines(e.scene, 0.0, hidden=set(FORCE_PRESETS))


def test_a_force_is_picked_where_it_stands_or_rides():
    from orrunfx.app.picking import pick

    e = Engine()
    e.create_object("rigid_box", "b", position=[0, 0, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.create_force("fan", "f", position=[2.0, 0, 1.0])
    e.create_force("magnet", "m", position=[0.0, 0, 1.0], attach_to="b")
    down = np.array([0, 0, -1.0])
    assert pick(e.scene, None, np.array([2.0, 0, 5.0]), down) == "f"
    assert pick(e.scene, None, np.array([0.0, 0, 5.0]), down) == "m"  # 1 m over the box
    assert pick(e.scene, None, np.array([0.0, 0, 5.0]), down, hidden={"m"}) == "b"


def test_keyframed_sizes_scale_with_a_later_transform():
    e = Engine()
    e.create_force("whirlwind", "v")
    e.set_param("v", "radius", 0.5)
    e.set_keyframe("v", "radius", 0, 0.5)
    e.set_keyframe("v", "radius", 10, 1.0)
    e.create_node("transform", "t", params={"scale": 10.0})
    solver = next(n for n, d in e.scene.graph["nodes"].items() if d["type"] == "force_solver")
    e.disconnect("v", "objects", solver, "objects")
    e.connect("v", "objects", "t", "objects")
    e.connect("t", "objects", solver, "objects")
    f = e.scene.forces[0]
    from orrunfx.coupling.forces import at_frame

    assert at_frame(f, 0)["radius"] == pytest.approx(5.0) and at_frame(f, 10)["radius"] == pytest.approx(10.0)


def test_moving_a_riding_force_goes_the_way_it_is_told():
    from orrunfx.coupling.forces import pose

    e = Engine()
    e.create_object("animated_box", "crane", half_extents=[0.1, 0.1, 0.1], keys=[{"time": 0.0, "position": [1, 0, 1], "rotation": [0, 0, 90]}])
    e.create_force("magnet", "m", position=[0.0, 0.0, -0.2], attach_to="crane")
    e.translate_object("m", [1.0, 0.0, 0.0])
    from orrunfx.solvers.animated import sample

    x, _ = pose(vars(e.scene.forces[0]), {"crane": sample(e.scene.animated_boxes[0], 0.0)})
    assert np.allclose(x, [2.0, 0.0, 0.8])


def test_a_referenced_magnet_keeps_what_it_rides_on_and_pulls():
    from orrunfx.scene.compose import _namespace

    nodes = {"hook": {"type": "rigid_box", "params": {}}, "sand": {"type": "mpm_body", "params": {}},
             "m": {"type": "force", "params": {"attach_to": "hook", "pulls": "sand, else"}}}
    p = _namespace({"graph": {"nodes": nodes, "links": []}}, "ref")["graph"]["nodes"]["ref:m"]["params"]
    assert p == {"attach_to": "ref:hook", "pulls": "ref:sand, else"}


def test_an_arrays_copies_play_the_keyframes_too():
    e = Engine()
    e.create_force("wind", "w")
    e.set_keyframe("w", "speed", 0, 0.0)
    e.set_keyframe("w", "speed", 10, 20.0)
    e.create_node("array", "a", params={"count": 3, "offset": [0.0, 1.0, 0.0]})
    solver = next(n for n, d in e.scene.graph["nodes"].items() if d["type"] == "force_solver")
    e.disconnect("w", "objects", solver, "objects")
    e.connect("w", "objects", "a", "objects")
    e.connect("a", "objects", solver, "objects")
    from orrunfx.coupling.forces import at_frame

    assert [at_frame(f, 10)["speed"] for f in e.scene.forces] == [20.0] * 3


@pytest.mark.parametrize("preset", list(FORCE_PRESETS))
def test_a_force_alone_in_a_scene_plays(preset):
    e = Engine()
    e.create_force(preset, "f")
    e.step(2)
    assert e.sim.frame == 2


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("change", [{"type": "magnet"}, {"solids": False}])
def test_solids_that_feel_no_force_move_as_without_it(change):
    ends = []
    for forced in (False, True):
        e = Engine()
        e.create_object("rigid_box", "b", position=[0, 0, 0.5], half_extents=[0.1] * 3, density=20.0, sound_material="wood")
        if forced:
            e.create_force("magnet" if "type" in change else "wind", "f")
            for k, v in change.items():
                e.set_param("f", k, v)
        e.step(5)
        ends.append(e.sim.solvers["rigid"].body_transforms())
    assert np.array_equal(*ends)


def test_code_mode_makes_keys_and_removes_a_force():
    pytest.importorskip("pydantic_monty")
    e = Engine()
    e.run_script("""create_force("wind", "w")
set_param("w", "speed", 4.0)
set_keyframe("w", "speed", 10, 9.0)""")
    assert e.scene.forces[0].anim
    e.run_script('delete_object("w")')
    assert not e.scene.forces
