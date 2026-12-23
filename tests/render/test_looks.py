# SPDX-License-Identifier: GPL-3.0-or-later
"""Looks made of nodes, from the graph to the renderer's scene (docs/VALUES.md "Materials")."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import looks as L
from orrunfx.core import nodegraph as N
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.core.look_nodes import looks_on
from orrunfx.render import look_scene
from orrunfx.render import orrun as O
from orrunfx.render.look_code import matgraph


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def ball_with_look(e, out="look", **params):
    e.create_node("sphere_mesh", "ball", {})
    e.create_node("value_noise", "noise", {"scale": 4.0})
    e.create_node("look_surface", "paint", {"metallic": 0.5, **params})
    e.create_node("look_output", out, {})
    e.connect("noise", "colour", "paint", "colour")
    e.connect("ball", "geometry", out, "geometry")
    e.connect("paint", "shader", out, "shader")
    e.set_node_flag(out, "display", True)


def scene_of(e, **kw):
    s = O.shot_from_engine(e, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)))
    return O.build_scene(s, 48, 32)


def graph_of(sc):
    (m,) = [m for m in sc.materials if m.graph is not None]
    return m


def test_a_look_goes_from_the_nodes_to_the_renderer(engine):
    ball_with_look(engine)
    sc, notes = scene_of(engine)
    m = graph_of(sc)
    assert "tx_noise" in m.graph.code and m.graph.lobes == 1 and not notes
    assert m.bsdf.metallic == pytest.approx(0.5)  # what the other views show
    assert any(sc.materials[x.material] is m for x in sc.meshes)


def test_a_slider_changes_numbers_only(engine):
    ball_with_look(engine)
    a = graph_of(scene_of(engine)[0]).graph
    engine.set_node_param("paint", "roughness", 0.9)
    engine.set_node_param("noise", "scale", 9.0)
    b = graph_of(scene_of(engine)[0]).graph
    assert a.key == b.key and a.uniforms != b.uniforms


def test_a_named_look_dresses_what_uses_that_material(engine):
    engine.create_node("look_lobe", "glow", {"kind": "glow", "colour": [1.0, 0.5, 0.0], "strength": 3.0})
    engine.create_node("look_output", "out", {"name": O.BOX_MATERIAL})
    engine.connect("glow", "shader", "out", "shader")
    s = O.shot_from_engine(engine, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)))
    assert list(s.looks) == [O.BOX_MATERIAL]
    b = O._Builder(s, 32, 32)
    b.sc.materials = []
    b.mesh("crate", O._CUBE_V, O._CUBE_T, b.material(O.BOX_MATERIAL))
    b.sc.camera = O.render_camera(s.camera, 32, 32)
    look_scene.finish(b)
    m = graph_of(b.sc)
    assert m.emission == pytest.approx((3.0, 1.5, 0.0)) and b.sc.materials[b.sc.meshes[0].material] is m


def test_a_look_survives_merge_and_save(engine, tmp_path):
    ball_with_look(engine)
    engine.create_node("box_mesh", "box", {})
    engine.create_node("merge_geometry", "both", {})
    engine.connect("look", "geometry", "both", "geometry")
    engine.connect("box", "geometry", "both", "geometry")
    g = engine.geometry("both")
    keys = set(map(str, g.read("prim", "look")))
    assert len(keys) == 2 and "" in keys and set(looks_on(g)) == keys - {""}
    sc, _ = O.build_scene(O.Shot(scene=engine.scene, camera=O.ShotCamera((0, -4, 1), (0, 0, 0)), meshes=look_scene.meshes("m", g, O.MeshItem)), 32, 32)
    sc.save(tmp_path / "s")
    back = type(sc).load(tmp_path / "s")
    assert graph_of(back).graph.code == graph_of(sc).graph.code


def test_every_material_node_cooks_and_its_look_can_be_written_down():
    seen = 0
    for name, t in N.NODE_TYPES.items():
        if t.category != "material" or name == "look_output":
            continue
        ctx = SimpleNamespace(node_id="n", frame=0, fps=24.0, dt=None, step=1 / 24, time=0.0, iteration=0)
        out = t.cook(ctx, dict.fromkeys(s.name for s in t.inputs), dict(t.defaults))
        for v in out.values() if isinstance(out, dict) else [out]:
            s = v if isinstance(v, L.Shader) else L.Shader([L.Lobe(V.to(v, 3))])
            text = L.dump(s)
            assert L.dump(L.load(text)[0]) == text
            assert matgraph(s, {}).code
            seen += 1
        assert t.help and t.summary
    assert seen > 40


def test_a_bump_stands_up_where_the_height_grows():
    from orrunfx.core.look_nodes import N as NORMAL
    from orrunfx.core.look_nodes import bumped

    h = V.attr("P", 3).x * 1.0
    n = V.evaluate([bumped(h, V.const(1.0), V.const(1.0), NORMAL())], 1, {"P": np.zeros((1, 3)), "N": np.array([[0.0, 0.0, 1.0]])})[0][0]
    assert n == pytest.approx(np.array([-1, 0, 1]) / np.sqrt(2), abs=1e-3)


def test_edges_are_more_pointed_than_faces():
    from orrunrender.scene import uv_sphere

    v, t = uv_sphere((0, 0, 0), 1.0, 12, 24)
    assert (look_scene.pointiness(v, t) > 0.5).mean() > 0.95  # a ball is pointed everywhere, a hollow nowhere
    assert (look_scene.pointiness(v, t[:, ::-1]) < 0.5).mean() > 0.95
    part = look_scene.islands(6, np.array([[0, 1, 2], [3, 4, 5]]))
    assert len(set(part.tolist())) == 2 and part[0] == part[2]
