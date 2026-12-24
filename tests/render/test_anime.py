# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawn look (core/anime_nodes.py), from the nodes to the renderer's scene (docs/CAMERAS.md "The anime look")."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import anime_nodes as A
from orrunfx.core import looks as L
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.look_nodes import looks_on
from orrunfx.render import orrun as O


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def drawn(e, ball="ball", out="look", **lines):
    e.create_node("sphere_mesh", ball, {})
    e.create_node("look_cel", f"{out}_cel", {})
    e.create_node("look_lines", f"{out}_ink", lines)
    e.create_node("look_output", out, {})
    e.connect(f"{out}_cel", "shader", f"{out}_ink", "shader")
    e.connect(f"{out}_ink", "shader", out, "shader")
    e.connect(ball, "geometry", out, "geometry")
    e.set_node_flag(out, "display", True)


def scene_of(e, h=32):
    return O.build_scene(O.shot_from_engine(e, camera=O.ShotCamera((0, -4, 1), (0, 0, 0))), 48, h)


def look_of(sc):
    (m,) = [m for m in sc.materials if m.graph is not None]
    return m


def test_ink_reaches_the_renderer_and_scales_with_the_picture(engine):
    drawn(engine, width=3.0, crease=50.0, inner=0.2)
    m = look_of(scene_of(engine, 540)[0])
    assert m.line.width == pytest.approx(1.5) and m.line.crease == 50.0 and m.line.fold == pytest.approx(0.2) and m.line.outline
    assert m.line.group == 0  # a number of the object's own


def test_two_objects_with_the_same_drawn_look_have_lines_between_them(engine):
    drawn(engine)
    shot = O.shot_from_engine(engine, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)))
    (m,) = shot.meshes
    shot.meshes = [replace(m, name=n) for n in ("one.a", "one.b", "two.a")]
    sc = O.build_scene(shot, 48, 32)[0]
    group = {m.name: sc.materials[m.material].line.group for m in sc.meshes if m.name != "floor"}
    assert group["one.a"] == group["one.b"] != group["two.a"]


@pytest.mark.parametrize("light", ["one lamp", "a direction", "all lamps"])
def test_every_way_of_lighting_compiles_to_code(engine, light):
    drawn(engine)
    engine.set_node_param("look_cel", "light", light)
    engine.set_node_param("look_cel", "rim_width", 0.2)
    engine.set_node_param("look_cel", "shine_size", 0.2)
    engine.set_node_param("look_cel", "deep_edge", 0.2)
    sc, notes = scene_of(engine)
    assert look_of(sc).graph.code and not notes


def test_seen_by_and_lines_survive_a_save(engine):
    drawn(engine)
    engine.create_node("look_seen", "seen", {"ray_shadow": False, "holdout": True, "lit_by": "key"})
    engine.connect("look_ink", "shader", "seen", "shader")
    engine.connect("seen", "shader", "look", "shader")
    (text,) = looks_on(engine.geometry("look")).values()
    s, _ = L.load(text)
    assert s.seen == {"ray_shadow": False, "holdout": True, "lit_by": "key"} and s.lines["width"] == 2.5
    m = look_of(scene_of(engine)[0])
    assert not m.seen.shadow and m.seen.holdout and m.seen.camera


def test_a_ball_of_normals(engine):
    engine.create_node("box_mesh", "box", {})
    engine.create_node("shading_normals", "round", {"how": "round"})
    engine.connect("box", "geometry", "round", "geometry")
    g = engine.geometry("round")
    x = np.asarray(g.P, float)
    d = x - 0.5 * (x.min(0) + x.max(0))
    e = d / (0.5 * (x.max(0) - x.min(0))) ** 2
    assert np.allclose(g.attribs["point"]["N"], e / np.linalg.norm(e, axis=1, keepdims=True), atol=1e-5)


@pytest.mark.parametrize("how", ["smooth", "flat", "copy"])
def test_other_normals_are_unit_and_leave_the_shape(engine, how):
    engine.create_node("sphere_mesh", "ball", {})
    engine.create_node("box_mesh", "box", {})
    engine.create_node("shading_normals", "n", {"how": how})
    engine.connect("ball", "geometry", "n", "geometry")
    engine.connect("box", "geometry", "n", "from")
    g, was = engine.geometry("n"), engine.geometry("ball")
    n = np.asarray(g.attribs["point"]["N"], float)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5) and np.allclose(g.P, was.P)
    if how == "flat":
        assert np.allclose(n, (0, -1, 0))


def test_copy_says_what_is_missing(engine):
    engine.create_node("sphere_mesh", "ball", {})
    engine.create_node("shading_normals", "n", {"how": "copy"})
    engine.connect("ball", "geometry", "n", "geometry")
    with pytest.raises(CommandError, match="wire the geometry to copy from"):
        engine.geometry("n")


def test_a_held_node_steps(engine):
    engine.create_node("sphere_mesh", "ball", {})
    engine.create_node("transform_geometry", "move", {})
    engine.create_node("hold_frames", "hold", {"step": 3.0})
    engine.connect("ball", "geometry", "move", "geometry")
    engine.connect("move", "geometry", "hold", "geometry")
    engine.set_expression("move", "translate", "F", component="x")
    at = lambda n, f: float(np.asarray(engine.geometry(n, frame=f).P)[:, 0].mean())  # noqa: E731
    assert at("move", 5) - at("move", 3) == pytest.approx(2.0, abs=1e-4)
    assert [round(at("hold", f) - at("move", 0)) for f in range(8)] == [0, 0, 0, 3, 3, 3, 6, 6]


def test_held():
    assert [A.held(f, 2) for f in range(5)] == [0, 0, 2, 2, 4] and A.held(7, 3, 1) == 7 and A.held(6, 3, 1) == 4


def test_drawn_colours_stay_as_picked_at_any_exposure(engine):
    from dataclasses import replace

    from orrunfx.render import orrun as R

    engine.create_node("sphere_mesh", "ball", {})
    engine.create_node("look_cel", "cel", {})
    engine.create_node("look_lines", "ink", {"colour": [0.1, 0.2, 0.4], "width": 10.8})
    engine.create_node("look_output", "look", {})
    for a, i, b, j in (("cel", "shader", "ink", "shader"), ("ink", "shader", "look", "shader"), ("ball", "geometry", "look", "geometry")):
        engine.connect(a, i, b, j)
    engine.set_node_flag("look", "display", True)
    shot = R.shot_from_engine(engine)

    def drawn(stops):
        sc, _notes = R.build_scene(replace(shot, look=replace(shot.look, exposure=stops)), 192, 108)
        return next(m for m in sc.materials if m.line)

    plain, bright = drawn(0.0), drawn(2.0)
    assert plain.line.colour == pytest.approx((0.1, 0.2, 0.4)) and bright.line.colour == pytest.approx((0.025, 0.05, 0.1))
    assert not np.array_equal(plain.graph.uniforms, bright.graph.uniforms)  # its light too
    engine.set_node_param("cel", "steady", False)
    engine.set_node_param("ink", "steady", False)
    shot = R.shot_from_engine(engine)
    assert drawn(0.0).line == drawn(2.0).line and np.array_equal(drawn(0.0).graph.uniforms, drawn(2.0).graph.uniforms)
    part = {"region": True, "region_x1": 0.5, "region_y1": 0.5}
    engine.set_render_settings(**part)
    shot = R.shot_from_engine(engine)
    assert drawn(0.0).line.width == plain.line.width  # a region is part of the same picture
