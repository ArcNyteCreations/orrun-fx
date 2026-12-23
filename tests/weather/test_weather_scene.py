# SPDX-License-Identifier: GPL-3.0-or-later
"""Weather as a scene object: command, node, solver, saving, checkpoints, what the snapshot carries, bad values."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.snapshot import snapshot
from orrunfx.scene.scene import Scene, Weather
from orrunfx.weather import scene as WS
from orrunfx.weather.presets import WEATHER_PRESETS

vulkan = pytest.mark.skipif("not __import__('orrunfx.core.vulkan_backend', fromlist=['pick']).pick().usable",
                            reason="no Vulkan device (GPU or lavapipe)")
SMALL_SKY = dict(lo=[-1600, -1600, 0], hi=[1600, 1600, 6400], cell=400.0, head_start=6.0, trigger_radius=1200.0,
                 trigger_height=1200.0, trigger_warm=4.0, trigger_count=1, cover="none", lightning=0.0)  # one small storm cloud


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    yield e
    if e.sim is not None:
        e.sim.close()


def _set(e, name, **kw):
    for k, v in kw.items():
        e.set_param(name, k, v)


def test_every_preset_makes_weather(engine):
    assert {p["name"] for p in engine.list_weather_presets()} == set(WEATHER_PRESETS)
    for k in WEATHER_PRESETS:
        engine.new_scene()
        w = engine.create_weather(preset=k)
        assert w["name"] == "weather" and engine.scene.weathers[0].sky == WEATHER_PRESETS[k].weather.sky
        g = engine.scene.graph["nodes"]
        assert {n["type"] for n in g.values()} == {"weather", "weather_solver", "output"}


def test_a_scene_has_one_weather(engine):
    engine.create_weather(preset="rain")
    with pytest.raises(CommandError, match="already has weather"):
        engine.create_weather(preset="fair", name="other")


def test_it_saves_and_loads(engine, tmp_path):
    engine.create_weather(preset="blizzard", name="storm wind", center=[1.0, 2.0, 0.5], size=12.0)
    engine.save_scene(str(tmp_path / "w.orrun"))
    s = Scene.load(tmp_path / "w.orrun")
    assert s.weathers == engine.scene.weathers and s.weathers[0].ground_size == 12.0
    assert s.to_dict() == engine.scene.to_dict()


def test_a_scene_without_a_graph_gets_a_weather_node():
    from orrunfx.core.nodegraph import Graph, graph_from_scene

    s = Scene()
    s.add(Weather("sky", humidity=0.8, wind=7.0))
    cooked = Graph(graph_from_scene(s)).cook()
    assert cooked.weathers == s.weathers


@pytest.mark.parametrize("bad, say", [
    (dict(clouds=False, fall="clouds"), "nothing can fall"), (dict(ground_cell=0.005), "limit is 1024"),
    (dict(hi=(100.0, 3200.0, 4800.0), lo=(0.0, 0.0, 0.0)), "8 voxels"), (dict(altitude=5000.0, hi=(1e4, 1e4, 2e4)), "24 km"),
    (dict(fall_rate=float("nan")), "finite")])
def test_bad_weather_is_refused(bad, say):
    from orrunfx.core.validate import validate_scene

    s = Scene()
    s.weathers.append(Weather("w", **bad))
    with pytest.raises(ValueError, match=say):
        validate_scene(s)


def test_rain_and_snow_without_clouds(engine):
    engine.create_weather(preset="rain", size=6.0)
    engine.step(3)
    s = snapshot(engine)
    assert s.weather["rain"] == 8.0 and s.weather["snow"] == 0.0 and s.weather["wet"].min() > 0.5 and s.weather["wet"].max() > 1.9
    assert not s.liquid_surfaces and s.cloud_volume is None  # puddles on a flat floor are in the wet map

    engine.new_scene()
    engine.create_weather(preset="snowfall", size=6.0)
    engine.step(1)
    a = engine.sim.stats()["weather"]["snow_depth"]
    engine.step(23)
    b = engine.sim.stats()["weather"]["snow_depth"]
    # 3 mm/h of water for 23 frames at 24 fps and 60 x time, as snow of 110 kg/m^3
    assert b - a == pytest.approx(3.0 / 3600 * 23 / 24 * 60 / 110, rel=0.02)
    s = snapshot(engine)
    assert "weather.snow" in s.mpm_surfaces and "weather.snow" in s.mpm


@vulkan
def test_clouds_grow_and_resume_the_same(engine):
    from orrunfx.core import checkpoint
    from orrunfx.core.simulation import Simulation

    engine.create_weather(preset="storm")
    _set(engine, "weather", **SMALL_SKY, time_scale=60.0, ground=True, ground_size=5.0, fall="clouds")
    engine.step(4)
    s = snapshot(engine)
    assert s.cloud_volume is not None and s.cloud_volume["look"] == "cloud" and s.gas_volume is None
    v = s.cloud_volume
    row = v["tiles"][:, 2, None] * 8 + np.arange(8)  # heights of the voxels, tile by tile
    lit = np.asarray(v["density"]).reshape(-1, 8, 8, 8).max(axis=(1, 2)) > 1e-4
    base = v["translation"][2] + v["voxel_size"] * row[lit].min()
    assert base > 300.0
    arrays, scalars = checkpoint.snapshot(engine.sim)
    engine.step(3)
    want, _ = checkpoint.snapshot(engine.sim)
    other = Simulation(engine.scene)
    checkpoint.resume(other, arrays, scalars)
    other.step(3)
    got, _ = checkpoint.snapshot(other)
    assert set(got) == set(want)
    for k in want:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    other.close()


@vulkan
def test_clouds_export_as_vdb(engine, tmp_path):
    from orrunfx.gas.vdb import read_vdb

    engine.create_weather(preset="storm")
    _set(engine, "weather", **SMALL_SKY)
    engine.step(1)
    engine.export_clouds_vdb(str(tmp_path / "c.vdb"))
    g = read_vdb(tmp_path / "c.vdb")
    vol = engine.sim.solvers["weather"].volume(full=True)
    assert set(g) == {"density"}
    assert np.asarray(g["density"]["blocks"]).sum() == pytest.approx(vol["density"].sum(), rel=1e-3)


# -- the ground seen from above ------------------------------------------------------------------------------------
def test_height_map_of_a_ball_on_a_floor():
    r, c = 0.5, np.array([0.1, -0.2, 0.5])
    h = WS.height_map(lambda p: np.linalg.norm(p - c, axis=1) - r, (c - r, c + r), (-1.0, -1.0), 0.05, (40, 40), 0.0)
    x = -1.0 + (np.arange(40) + 0.5) * 0.05
    X, Y = np.meshgrid(x, x)
    d2 = r * r - (X - c[0]) ** 2 - (Y - c[1]) ** 2
    want = np.where(d2 > 0, c[2] + np.sqrt(np.maximum(d2, 0)), 0.0)
    ok = np.abs(d2) > 0.02  # the rim is half a column either way
    np.testing.assert_allclose(h[ok], want[ok], atol=2e-3)


def test_a_field_models_top_gets_the_snow_and_its_overhang_shelters(engine):
    engine.create_node("field_box", "slab", {"size": [2.0, 2.0, 0.2], "center": [0.0, 0.0, 1.5]})
    engine.create_weather(preset="snowfall", surface="slab", center=[0.0, 0.0, 0.0], size=6.0)
    _set(engine, "weather", start_snow=0.1, wind=0.0)
    engine.step(1)
    w = engine.sim.solvers["weather"]
    n = len(w.height)
    assert w.height[n // 2, n // 2] == pytest.approx(1.6, abs=0.01) and w.height[2, 2] == 0.0
    d = w.g.depth()
    assert d[n // 2, n // 2] > 0.09 and d[2, 2] > 0.09


def test_old_files_have_no_weather():
    from orrunfx.scene import fileformat

    d, notes = fileformat.migrate({"format": {"name": "orrun-scene", "version": 21}, "settings": {}})
    assert d["weathers"] == [] and fileformat.FORMAT_VERSION >= 23


def test_moving_and_scaling_weather_takes_its_ground_along(engine):
    engine.create_weather(preset="storm", center=[1.0, 0.0, 0.0], size=8.0)
    engine.translate_object("weather", [2.0, 3.0, 0.5])
    assert engine.get_object("weather")["ground_center"] == pytest.approx([3.0, 3.0, 0.5])
    before = engine.get_object("weather")
    engine.create_node("transform", "half", {"scale": 0.5})
    wire = next(k for k in engine.scene.graph["links"] if k["from"] == "weather")
    engine.disconnect(wire["from"], wire["out"], wire["to"], wire["in"])
    engine.connect("weather", wire["out"], "half", "objects")
    engine.connect("half", "objects", wire["to"], wire["in"])
    w = engine.scene.weathers[0]
    for k in ("cell", "ground_size", "patch_size", "trigger_radius", "trigger_height"):
        assert getattr(w, k) == pytest.approx(0.5 * before[k])


def test_the_map_shows_the_ground_and_not_the_sky(engine):
    from orrunfx.scene.scene_map import bounds, proxies

    engine.create_weather(preset="storm", size=8.0)
    lo, hi = bounds(proxies(engine.scene))
    assert (hi - lo).max() == pytest.approx(8.0)


def test_editing_the_surface_under_the_weather_restarts_it(engine):
    from orrunfx.core.commands import _sim_changed, _sim_part
    from orrunfx.scene.scene import Scene

    engine.create_weather(preset="rain", size=6.0)
    a = Scene.from_dict(engine.scene.to_dict())
    b = Scene.from_dict(engine.scene.to_dict())
    b.graph["nodes"]["ball"] = {"type": "sphere", "params": {"radius": 2.0}}
    assert not _sim_changed(a, b) and "graph" not in _sim_part(a.to_dict())
    for s in (a, b):
        s.weathers[0].surface = "ball"
    assert _sim_changed(a, b) and "graph" in _sim_part(a.to_dict())


def test_a_cluster_of_triggers_is_one_big_one_with_smaller_ones_round_it():
    from orrunfx.weather.presets import build
    from orrunfx.weather.scene import settings_of

    w = build("storm", "w")
    b = settings_of(w).bubbles
    assert len(b) == w.trigger_count > 1
    x, y = b[0].centre[:2]  # upwind, by as far as the storm sails while it grows
    assert x == pytest.approx(-0.4 * 12.0 * 2400.0, abs=w.cell) and y == pytest.approx(0.0)
    for q in b[1:]:
        assert q.radius[0] < b[0].radius[0] and q.warm < b[0].warm
        assert w.trigger_radius <= np.hypot(q.centre[0] - x, q.centre[1] - y) <= 2.4 * w.trigger_radius
    w.trigger_count = 1
    assert settings_of(w).bubbles == b[:1]
