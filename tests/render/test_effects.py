# SPDX-License-Identifier: GPL-3.0-or-later
"""The gate for "everything shows up in the renderer" (docs/plans/energy-effects.md): one scene that holds one of each
effect, read the way final renders read it."""

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core.commands import CommandError, Engine
from orrunfx.render import orrun as O


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def wire(e, *chain, out=None):
    """Nodes one after another by their geometry sockets (each ``(type, id, params)``), the last into an Effect Output."""
    prev = None
    for kind, name, params in chain:
        e.create_node(kind, name, params)
        if prev is not None:
            e.connect(prev, out or "geometry", name, "geometry")
            out = None
        prev = name
    e.create_node("effect_output", f"{prev}_out")
    e.connect(prev, "geometry", f"{prev}_out", "geometry")


def everything(e):
    wire(e, ("black_hole", "hole", {"position": [0, 6, 3]}))
    wire(e, ("star_sky", "stars", {}))
    wire(e, ("grid", "dots", {}), ("scatter", "loose", {}), ("glow_look", "sparks", {"radius": 0.01}))
    wire(e, ("line", "wire", {}), ("glow_look", "beam", {"radius": 0.02, "strength": 5.0}))
    wire(e, ("sphere_mesh", "ball", {}), ("energy_surface", "shield", {}))
    wire(e, ("portal", "door", {"position": [2, 0, 1]}))


def scene_of(e):
    return O.build_scene(O.shot_from_engine(e), 64, 48)


def test_one_of_each_reaches_the_render(engine):
    everything(engine)
    sc, notes = scene_of(engine)
    assert sc.hole is not None and np.allclose(sc.hole.position, (0, 6, 3), atol=1e-5) and sc.hole.radius == pytest.approx(0.5)
    assert sc.stars is not None
    names = {g.name for g in sc.glows}
    assert {"sparks_out", "beam_out"} <= names, (names, notes)
    assert len(sc.energy) == 1 and len(sc.portals) == 1
    assert not any(m.name.startswith(("ball", "shield", "door")) for m in sc.meshes)  # effects are not surfaces too


def test_a_portal_goes_where_it_says(engine):
    wire(engine, ("portal", "door", {"position": [2, 0, 1], "to_position": [7, 3, 1], "to_size": 1.8, "size": 0.9}))
    sc, _ = scene_of(engine)
    p = sc.portals[0]
    assert np.allclose(p.here[:, 3], (2, 0, 1), atol=1e-6) and np.allclose(p.there[:, 3], (7, 3, 1), atol=1e-6)
    assert np.linalg.norm(p.here[:, 0]) == pytest.approx(0.9) and np.linalg.norm(p.there[:, 0]) == pytest.approx(1.8)
    assert np.allclose(p.here[:, 2] / 0.9, (0, -1, 0), atol=1e-6)


@pytest.mark.parametrize("socket", ["edge", "surface"])
def test_what_goes_on_a_portal_is_chosen_with_nodes(engine, socket):
    look = ("glow_look", "look", {"radius": 0.02}) if socket == "edge" else ("energy_surface", "look", {})
    engine.create_node("portal", "door", {})
    engine.create_node(*look)
    engine.connect("door", socket, "look", "geometry")
    for n in ("door", "look"):
        engine.create_node("effect_output", f"{n}_out")
        engine.connect(n, "geometry", f"{n}_out", "geometry")
    sc, _ = scene_of(engine)
    assert len(sc.portals) == 1
    assert len(sc.glows) == (socket == "edge") and len(sc.energy) == (socket == "surface")
    if socket == "surface":  # just in front of the opening, on the side it faces
        assert np.all(np.asarray(sc.energy[0].vertices)[:, 1] < 0.0)
    engine.delete_node("look")
    sc, _ = scene_of(engine)
    assert len(sc.portals) == 1 and not sc.glows and not sc.energy  # bare, it still shows the other place


def test_an_unwired_or_bypassed_output_draws_nothing(engine):
    engine.create_node("effect_output", "empty")
    engine.create_node("star_sky", "stars")
    assert engine.effect_outputs() == []
    engine.connect("stars", "geometry", "empty", "geometry")
    assert engine.effect_outputs() == ["empty"]


def test_messages_say_what_to_wire(engine):
    engine.create_node("grid", "dots")
    engine.create_node("gas_node_glow", "g")
    engine.connect("dots", "geometry", "g", "geometry")
    with pytest.raises(CommandError, match="Gas Volume"):
        engine.geometry("g")


def test_moving_effects_follow_the_frame_without_a_simulation(engine):
    wire(engine, ("sphere_mesh", "ball", {}), ("energy_surface", "shield", {"flow": [0, 0, 2.4]}))
    a, b = (O.build_scene(O.shot_from_engine(engine, frame=f), 64, 48)[0].energy[0].offset for f in (0, 10))
    assert np.allclose(np.asarray(b) - np.asarray(a), (0, 0, -1.0), atol=1e-6)  # 10 frames at 24 a second


@pytest.mark.usefixtures("vulkan")
def test_effects_draw_beside_simulated_things_and_the_displayed_node(engine):
    engine.create_object("rigid_box", "crate", position=[0.0, 0.0, 0.4], half_extents=[0.1, 0.2, 0.1])
    wire(engine, ("line", "wire", {}), ("glow_look", "beam", {"radius": 0.02}))
    engine.build()
    sc, _ = scene_of(engine)
    assert any(m.name == "crate" for m in sc.meshes) and len(sc.glows) == 1


@pytest.mark.usefixtures("vulkan")
def test_smoke_node_gas_hair_and_grains_reach_the_same_picture(engine, monkeypatch):
    """The rest of the gate: simulated smoke beside gas built with nodes, simulated hair, and loose grains of sand."""
    from orrunfx.core import snapshot as S

    engine.create_pyro(preset="smoke_column", name="smoke", scale=0.1, detail=0.5)
    engine.create_node("gas_volume", "air", {"size": [0.8, 0.8, 0.8], "voxel": 0.05})
    wire_tail = (("gas_emit", "puff", {"center": [0.0, 0.0, 0.4], "size": [0.3, 0.3, 0.3]}), ("gas_node_glow", "aura", {"strength": 3.0}))
    prev = "air"
    for kind, name, params in wire_tail:
        engine.create_node(kind, name, params)
        engine.connect(prev, "geometry", name, "geometry")
        prev = name
    engine.create_node("effect_output", "shown")
    engine.connect(prev, "geometry", "shown", "geometry")
    engine.step(2)
    real = S.snapshot

    def with_more(*a, **k):
        snap = real(*a, **k)
        segs = np.array([[0, 0, 0], [0, 0, 0.1], [0, 0, 0.1], [0, 0, 0.2]], np.float32)
        snap.hair = {"mane": (segs, np.ones((2, 3), np.float32))}
        snap.mpm_grains = {"dune": (np.random.default_rng(0).random((50, 3)).astype(np.float32), np.zeros(50, np.float32), 0.002)}
        return snap

    monkeypatch.setattr(S, "snapshot", with_more)
    sc, notes = scene_of(engine)
    assert len(sc.volumes) == 2, notes
    assert [s.name for s in sc.strands] == ["mane"] and "dune.grains" in {g.name for g in sc.glows}


def test_a_displayed_node_that_goes_into_an_effect_is_drawn_once(engine):
    wire(engine, ("sphere_mesh", "ball", {}), ("energy_surface", "shield", {}))
    engine.set_node_flag("ball", "display", True)
    sc, _ = scene_of(engine)
    assert len(sc.energy) == 1 and not any(m.name.startswith("ball") for m in sc.meshes)


def test_a_displayed_shape_that_sheds_sparks_stays(engine):
    wire(engine, ("sphere_mesh", "ball", {}), ("scatter", "loose", {}), ("glow_look", "sparks", {"radius": 0.01}))
    engine.set_node_flag("ball", "display", True)
    sc, _ = scene_of(engine)
    assert sc.glows and any(m.name.startswith("ball") for m in sc.meshes)


def test_one_volume_too_many_is_a_note():
    from orrunrender.fog import fog_volume
    from orrunrender.scene import MAX_VOLUMES

    b = O._Builder(O.Shot(scene=None), 64, 48)
    for _ in range(MAX_VOLUMES):
        assert b.room()
        b.sc.add_volume(fog_volume([0, 0, 0], [1, 1, 1], 30.0))
    assert not b.room() and "left out" in b.notes[-1]


def test_the_viewport_outlines_a_black_holes_disk(engine):
    from orrunfx.app.geo_overlay import build

    wire(engine, ("black_hole", "hole", {"position": [0, 0, 0], "radius": 0.5, "inner": 3.0, "outer": 10.0}))
    far = np.linalg.norm(build(engine.geometry("hole", frame=1.0), "hole").lines, axis=1)
    assert np.allclose(np.unique(np.round(far, 3)), (0.5, 1.5, 5.0))


def test_a_broken_effect_is_reported(engine):
    wire(engine, ("grid", "dots", {}), ("point_code", "bad", {"code": "@v = nothing"}))
    _, notes = scene_of(engine)
    assert any("bad_out" in n and "missing from the picture" in n for n in notes), notes


@pytest.mark.usefixtures("vulkan")
def test_simulated_smoke_glows_in_the_colour_asked_for(engine):
    engine.create_pyro(preset="smoke_column", name="smoke", scale=0.1, detail=0.5)
    engine.step(2)
    d = engine.scene.gas_domains[0]
    d.glow = {"strength": 4.0, "source": "density", "colour": [0.0, 1.0, 0.2], "colour2": [0.5, 1.0, 0.5]}
    sc, notes = scene_of(engine)
    assert sc.volumes[0].glow == 4.0 and tuple(sc.volumes[0].glow_color) == (0.0, 1.0, 0.2), notes


def test_every_effect_changes_the_picture(engine):
    """The whole gate in one scene: take any one thing out of it (far away, so the same program runs) and the pixels change."""
    pytest.importorskip("slangpy")
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan here")
    from orrunrender.slang import FilmRenderer
    from orrunrender.strands import Strands

    everything(engine)
    engine.create_node("gas_volume", "air", {"size": [0.8, 0.8, 0.8], "voxel": 0.1})
    engine.create_node("gas_emit", "puff", {"center": [0.0, 0.0, 1.0], "size": [0.3, 0.3, 0.3]})
    engine.connect("air", "geometry", "puff", "geometry")
    engine.create_node("effect_output", "puff_out")
    engine.connect("puff", "geometry", "puff_out", "geometry")

    def shot():
        s = O.shot_from_engine(engine, camera=O.ShotCamera((0, -5, 1.5), (0.4, 0, 0.8)))
        s.strands.append(Strands(np.array([[-1.0, 0, 0], [-1.0, 0, 1.5]]), np.array([2]), np.full(2, 0.05), basis="linear", name="mane"))
        s.snap.mpm_grains = {"dune": (np.random.default_rng(0).random((200, 3)).astype(np.float32) * 0.5, np.zeros(200, np.float32), 0.03)}
        return s

    def picture(s):
        sc, _notes = O.build_scene(s, 40, 24)
        r = FilmRenderer(sc, "vulkan")
        r.render(4, seed=1)
        return np.array(r.image("srgb"))

    whole = picture(shot())
    assert np.array_equal(picture(shot()), whole)  # so a difference below is the thing left out
    names = [k for k, _g in shot().effects]
    assert {"stars_out", "sparks_out", "beam_out", "shield_out", "door_out", "puff_out"} <= set(names)
    away = np.array([0.0, 5000.0, 0.0])
    for name in [*names, "mane", "dune"]:
        s = shot()
        if name == "mane":
            s.strands[0].points = s.strands[0].points + away
        elif name == "dune":
            pos, *look = s.snap.mpm_grains["dune"]
            s.snap.mpm_grains = {"dune": (pos + away.astype(np.float32), *look)}
        elif name == "stars_out":
            engine.set_node_param("stars", "brightness", 0.0)
            s = shot()
            engine.set_node_param("stars", "brightness", 1.0)
        else:
            s.effects = [(k, moved(g, away) if k == name else g) for k, g in s.effects]
        assert not np.array_equal(picture(s), whole), f"{name} doesn't show in the render"


def moved(geo, by):
    out = geo.copy()
    out.set_attrib("point", "P", np.asarray(geo.P) + by)
    if out.has_attrib("detail", "gas_origin"):
        out.set_attrib("detail", "gas_origin", np.asarray(geo.read("detail", "gas_origin")) + by)
    return out
