# SPDX-License-Identifier: GPL-3.0-or-later
"""Filling inside closed shapes, and Holdout's hole in the picture's alpha (docs/VALUES.md "Materials")."""

import math

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import looks as L
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.render import look_scene
from orrunfx.render import orrun as O


def shot(shape, wires, *nodes, look=0.0, **params):
    e = Engine()
    e.new_scene()
    e.create_node(shape, "shape", params)
    e.create_node("look_output", "out", {})
    for kind, name, p in nodes:
        e.create_node(kind, name, p)
    for w in ("shape.geometry out.geometry", *wires):
        a, b = w.split()
        e.connect(*a.split("."), *b.split("."))
    e.set_node_flag("out", "display", True)
    return O.shot_from_engine(e, camera=O.ShotCamera((0, -8, look), (0, 0, look), fov=math.radians(20)))


def scene_of(s, size=24):
    sc, notes = O.build_scene(s, size, size)
    return sc, notes


def white(sc, spp=512):
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    sc.environment, sc.env_map, sc.sky, sc.lamps = (1.0, 1.0, 1.0), None, None, []
    sc.meshes = [m for m in sc.meshes if not m.name.startswith("floor")]
    with FilmRenderer(sc, "vulkan") as r:
        r.render(spp, seed=2)
        return np.asarray(r.image("srgb"), float)


DARK = {"colour": [0.0, 0.0, 0.0], "absorb": [0.0, 0.0, 0.0]}


def test_a_filled_box_darkens_what_is_behind_it_by_the_law():
    sc, notes = scene_of(shot("box_mesh", ["f.shader out.shader"], ("look_volume", "f", {"density": 1.5, **DARK})))
    assert not notes and len(sc.volumes) == 1 and not any("shape" in m.name for m in sc.meshes)
    part = sc.volumes[0].density
    deep = part.blocks.sum() * part.voxel_size / 1.5
    size = np.cbrt(deep * part.voxel_size**2)  # the box is a cube
    img = white(sc)
    assert img[10:14, 10:14].mean() == pytest.approx(math.exp(-1.5 * size), rel=0.03)
    assert img[0, 0].mean() == pytest.approx(1.0, abs=1e-3)


def test_a_wire_changes_the_filling_from_place_to_place():
    nodes = (("look_volume", "f", DARK), ("value_position", "at", {}), ("value_separate", "parts", {}))
    s = shot("sphere_mesh", ["at.position parts.value", "parts.z f.density", "f.shader out.shader"], *nodes, center=[0.0, 0.0, 0.0])
    v = scene_of(s)[0].volumes[0].density
    z = (v.tiles[:, 2, None] * 8 + np.arange(8)) * v.voxel_size
    rho = v.blocks.mean((1, 2))
    assert rho[z < -v.voxel_size].max() == 0.0 and rho[z > 0.3 * z.max()].max() > 0.0


def test_a_jar_keeps_its_glass_and_an_open_shape_says_why_it_is_empty():
    jar = (("look_volume", "f", {}), ("look_lobe", "glass", {"kind": "glass"}), ("look_mix", "both", {"mode": "add"}))
    wires = ["f.shader both.a", "glass.shader both.b", "both.shader out.shader"]
    sc, notes = scene_of(shot("box_mesh", wires, *jar))
    assert len(sc.volumes) == 1 and any(m.graph is not None for m in sc.materials) and not notes
    sc, notes = scene_of(shot("grid", wires, *jar))
    assert not sc.volumes and any("closed shape" in n for n in notes)


def test_a_hole_mixes_like_any_look():
    s = L.mix(L.Shader(hole=V.const(1.0)), L.Shader(emit=V.const((1.0, 1.0, 1.0))), V.const(0.25))
    s = L.load(L.dump(s))[0]
    assert V.constant(s.hole)[0] == pytest.approx(0.75)


@pytest.mark.parametrize("t", [0.0, 0.5])
def test_holdout_cuts_the_alpha(t, tmp_path, monkeypatch):
    pytest.importorskip("slangpy")
    import orrunrender.aov as aov

    got = {}
    monkeypatch.setattr(aov, "write_blender_exr", lambda path, layers: got.update(layers.passes))
    nodes = (("look_lobe", "gone", {"kind": "holdout"}), ("look_lobe", "paint", {}), ("look_mix", "both", {"factor": t}))
    sc, _ = scene_of(shot("sphere_mesh", ["gone.shader both.a", "paint.shader both.b", "both.shader out.shader"], *nodes, look=0.5))
    O.render_scene(sc, O.Settings(spp=32, denoise=False), exr=tmp_path / "h.exr")
    alpha = got["Combined"][0][..., 3]
    assert alpha[11:13, 11:13].mean() == pytest.approx(t, abs=0.02) and alpha[0, 0] == pytest.approx(1.0)
    assert look_scene.HOLE not in got
