# SPDX-License-Identifier: GPL-3.0-or-later
"""Pyro presets, the gas nodes in the graph, and the agent commands that make and export smoke and fire."""

from dataclasses import replace

import pytest
import warp as wp

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.validate import validate_scene
from orrunfx.gas.presets import PYRO_PRESETS, build, describe, flame_brightness
from orrunfx.gas.vdb import read_vdb
from orrunfx.scene.scene import Scene, Settings

wp.config.quiet = True


@pytest.mark.parametrize("name", list(PYRO_PRESETS))
def test_every_preset_builds_a_valid_scene(name):
    dom, sources = build(name, "fx")
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(dom)
    for s in sources:
        sc.add(s)
    validate_scene(sc)
    assert sources and all(s.name.startswith("fx.") for s in sources)
    assert all(dom.lo[i] <= s.center[i] <= dom.hi[i] for s in sources for i in range(3) if not s.attach_to)


def test_scale_keeps_the_look():
    base, (src, *_) = build("campfire", "a")
    big, (bsrc, *_) = build("campfire", "a", position=(1.0, 2.0, 0.0), scale=4.0)
    assert big.voxel_size == pytest.approx(base.voxel_size * 4)  # same voxel count
    assert bsrc.size == pytest.approx(tuple(c * 4 for c in src.size))
    assert bsrc.velocity == pytest.approx(tuple(c * 2 for c in src.velocity))  # Froude: speed ~ sqrt(size)
    assert bsrc.center[:2] == pytest.approx((src.center[0] * 4 + 1.0, src.center[1] * 4 + 2.0))
    fine, _ = build("campfire", "a", detail=2.0)
    assert fine.voxel_size == pytest.approx(base.voxel_size / 2)


def _cook_graph(version, params):
    g = G.Graph()
    g.add_node("pyro_preset", "fx", params)
    g.data["nodes"]["fx"]["version"] = version
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    g.connect("fx", "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    return g.cook()


@pytest.mark.parametrize("name", list(PYRO_PRESETS))
def test_only_small_flames_are_brightened(name):
    """Version 4 differs from version 3 in the glow alone, and only for flames too thin to show."""
    for scale in (0.5, 1.0, 12.0):
        old, new = (_cook_graph(v, {"preset": name, "scale": scale}) for v in (3, 4))
        (a,), (b,) = old.gas_domains, new.gas_domains
        assert a.flame_brightness == 1.0 and b.flame_brightness >= 1.0
        assert replace(b, flame_brightness=1.0) == a and new.gas_sources == old.gas_sources
        burns = any(s.fuel > 0 for s in new.gas_sources)
        if not burns or (scale >= 1.0 and name not in ("candle", "torch")):
            assert b.flame_brightness == 1.0
        elif name not in ("candle", "torch"):
            assert b.flame_brightness == pytest.approx(1.0 / scale)  # half as deep, twice the glow


def test_a_small_flame_looks_the_same_at_any_size():
    assert flame_brightness("candle", 2.0) == pytest.approx(flame_brightness("candle") / 2.0)
    assert flame_brightness("candle") > flame_brightness("torch") > flame_brightness("campfire") == 1.0


def test_bad_preset_values_are_refused():
    with pytest.raises(ValueError, match="unknown pyro preset"):
        build("volcano", "a")
    with pytest.raises(ValueError, match="above 0"):
        build("campfire", "a", scale=0.0)


def test_describe_lists_every_preset():
    assert [d["name"] for d in describe()] == list(PYRO_PRESETS)
    assert all(d["help"] and d["voxel_size"] > 0 for d in describe())


def graph():
    g = G.Graph()
    g.add_node("pyro_preset", "torch", {"preset": "torch", "scale": 0.5})
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    g.connect("torch", "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    return g


def test_preset_node_cooks_and_round_trips():
    sc = Scene()
    graph().cook().apply(sc)
    assert [d.name for d in sc.gas_domains] == ["torch"]
    assert {s.name for s in sc.gas_sources} == {s.name for s in build("torch", "torch", scale=0.5)[1]}
    back = Scene()
    G.Graph(G.graph_from_scene(sc)).cook().apply(back)
    assert back.gas_domains == sc.gas_domains and back.gas_sources == sc.gas_sources


def test_two_gas_domains_are_a_clear_error():
    g = graph()
    g.add_node("gas_domain", "air", {"lo": (-1, -1, 0), "hi": (1, 1, 2), "sides": "open"})
    g.connect("air", "objects", "gas_solver", "objects")
    with pytest.raises(G.GraphError, match="gas domain"):
        g.cook()


def test_gas_domain_sides_map_to_closed_walls():
    g = G.Graph()
    g.add_node("gas_domain", "air", {"sides": "walls"})
    g.add_node("gas_source", "puff", {"center": (0, 0, 0.3)})
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    for n in ("air", "puff"):
        g.connect(n, "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    sc = g.cook()
    assert set(sc.gas_domains[0].closed) == {"-z", "-x", "+x", "-y", "+y"}
    assert [s.name for s in sc.gas_sources] == ["puff"]


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    return e


def test_create_pyro_steps_and_exports_vdb(engine, tmp_path):
    assert {p["name"] for p in engine.list_pyro_presets()} == set(PYRO_PRESETS)
    made = engine.create_pyro(preset="smoke_column", name="smoke", scale=0.25, detail=0.5)
    assert made["domain"]["name"] == "smoke" and made["sources"]
    engine.create_object(kind="rigid_box", name="lid", position=[0.0, 0.0, 0.5], half_extents=[0.05, 0.05, 0.05])
    engine.set_coupling(source="rigid", target="gas", mode="lagged")
    engine.step(frames=3)
    stats = engine.get_scene_stats()
    assert "gas" in str(stats)
    out = engine.export_gas_vdb(path=str(tmp_path / "smoke.vdb"))
    grids = read_vdb(tmp_path / "smoke.vdb")
    assert {"density", "temperature", "velocity"} <= set(grids) and out
    with pytest.raises(CommandError, match=r"\.vdb"):
        engine.export_gas_vdb(path=str(tmp_path / "smoke.exr"))


def test_create_pyro_refuses_clashes(engine):
    engine.create_pyro(preset="candle", name="c")
    with pytest.raises(CommandError, match="already exists"):
        engine.create_pyro(preset="torch", name="c")
    with pytest.raises(CommandError, match="one gas domain"):
        engine.create_pyro(preset="torch", name="t")
    with pytest.raises(CommandError, match="pyro preset"):
        engine.create_pyro(preset="volcano", name="v")


def test_gas_objects_take_params_and_undo(engine):
    engine.create_object(kind="gas_domain", name="air", lo=[-0.5, -0.5, 0], hi=[0.5, 0.5, 1], sides="open")
    engine.create_object(kind="gas_source", name="puff", center=[0, 0, 0.2], fuel=1.0)
    engine.set_param("puff", "temperature", 900.0)
    assert engine.get_param("puff", "temperature") == 900.0
    with pytest.raises(CommandError):
        engine.set_param("puff", "attach_to", "ghost")
    engine.translate_object("puff", [0.1, 0.0, 0.0])
    assert engine.get_param("puff", "center")[0] == pytest.approx(0.1)
    engine.undo()
    assert engine.get_param("puff", "center")[0] == pytest.approx(0.0)


def test_without_gas_export_is_refused(engine):
    engine.create_object(kind="rigid_box", name="b", position=[0, 0, 0.5], half_extents=[0.05, 0.05, 0.05])
    with pytest.raises(CommandError, match="no gas domain"):
        engine.export_gas_vdb(path="x.vdb")


def test_viewport_preview_shows_smoky_and_hot_voxels(engine):
    engine.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    engine.step(frames=10)
    gas = engine.sim.solvers["gas"]
    vol = gas.volume()  # soot at its own temperature, for the viewport and the renderers (without Vulkan it burns the older way)
    assert vol["fire"] == ("soot" if gas.oxygen else "flame") and gas.oxygen == gas.vk
    assert vol["flame"].max() > 0.05 and vol["temperature"].max() > 900.0
    assert vol["flame_brightness"] == engine.scene.gas_domains[0].flame_brightness
    pts, dens, heat = engine.sim.solvers["gas"].preview(max_points=500)
    assert 0 < len(pts) <= 500 and len(pts) == len(dens) == len(heat)
    assert heat.max() > 0.1 and 0.0 <= heat.min() and heat.max() <= 1.0
    lo, hi = engine.scene.gas_domains[0].lo, engine.scene.gas_domains[0].hi
    assert (pts >= lo).all() and (pts <= hi).all()


def test_gas_sequence_for_blender(engine, tmp_path):
    import json

    engine.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    r = engine.export_gas_sequence(folder=str(tmp_path / "gas"), end=6, every=3)
    assert r["frames"] == [3, 6]
    man = json.loads((tmp_path / "gas" / "pyro.json").read_text())
    assert man["flame_brightness"] == engine.scene.gas_domains[0].flame_brightness
    grids = read_vdb(tmp_path / "gas" / "gas_0006.vdb")
    assert man["fire"] == grids["density"]["metadata"]["orrunfx_fire"]  # as simulated (simpler without Vulkan)
    assert man["format"] == "orrunfx-pyro-1" and man["burns"] and man["ambient"] == pytest.approx(293.15)
    assert {"flame", "temperature"} <= set(grids)
    with pytest.raises(CommandError, match="after the current frame"):
        engine.export_gas_sequence(folder=str(tmp_path / "gas"), end=6)
    r = engine.export_gas_sequence(folder=str(tmp_path / "picked"), end=10, frames=[7, 9])
    assert r["frames"] == [7, 9]
    assert sorted(p.name for p in (tmp_path / "picked").glob("*.vdb")) == ["gas_0007.vdb", "gas_0009.vdb"]
    with pytest.raises(CommandError, match="frames"):
        engine.export_gas_sequence(folder=str(tmp_path / "bad"), end=12, frames=[20])


def test_a_ready_made_fire_can_be_changed_without_taking_it_apart():
    """Smoke, strength, turbulence, speed, wind, colours and brightness sit on the Pyro Preset node itself; untouched
    they leave the preset as it was made."""
    from orrunfx.gas.presets import REAL_FIRES, adjust

    for preset in PYRO_PRESETS:
        dom, sources = build(preset, "fire", real=preset in REAL_FIRES)
        assert adjust(dom, sources) == (dom, tuple(sources))
    c = Engine()
    c.create_pyro(preset="campfire", name="fire")
    made, fed = c.scene.gas_domains[0], c.scene.gas_sources[0]
    for k, v in {"smoke": 3.0, "strength": 2.0, "turbulence": 0.5, "speed": 0.25, "wind": [1.0, 0.0, 0.0], "brightness": 2.0,
                 "flame_tint": [0.2, 0.4, 1.0], "smoke_color": [0.5, 0.5, 0.5]}.items():
        c.set_node_param("fire", k, v)
    d, s = c.scene.gas_domains[0], c.scene.gas_sources[0]
    assert d.soot == pytest.approx(3 * made.soot) and s.fire_power == pytest.approx(2 * fed.fire_power)
    assert d.turbulence == made.turbulence / 2 and d.time_scale == 0.25 and tuple(d.wind) == (1.0, 0.0, 0.0)
    assert d.flame_brightness == 2 * made.flame_brightness and tuple(d.flame_tint) == (0.2, 0.4, 1.0)
    assert tuple(d.smoke_color) == (0.5, 0.5, 0.5)
    c.set_node_param("fire", "preset", "candle")
    assert c.scene.gas_domains[0].soot == pytest.approx(0.1)  # clean at 1
    c.set_node_param("fire", "smoke", 1.0)
    assert c.scene.gas_domains[0].soot == 0.0
    c.set_node_param("fire", "preset", "smoke_column")
    c.set_node_param("fire", "smoke", 0.5)
    assert c.scene.gas_domains[0].smoke_opacity == 0.5
