# SPDX-License-Identifier: GPL-3.0-or-later
"""The lighting commands (docs/plans/lighting.md): presets, lamps, world, sweep and fog on scene.lighting."""

import json

import pytest

from orrunfx.core.commands import CommandError, Engine


@pytest.fixture
def e():
    e = Engine()
    e.create_object("rigid_box", name="box")
    return e


def test_preset_lamps_and_undo(e):
    assert e.get_lighting()["stored"] is False  # the viewport studio until a preset is picked
    e.apply_light_preset(name="portrait", subject="box")
    g = e.get_lighting()
    assert g["preset"] == "portrait" and [x["name"] for x in g["lights"]] == ["key", "fill", "rim"]
    assert g["view"] == "Standard" and g["backdrop"]
    e.add_light(kind="spot", name="s1", power=200.0)
    e.set_light(name="s1", spot_angle=20.0, temperature=3200.0, use_temperature=True)
    s1 = next(x for x in e.get_lighting()["lights"] if x["name"] == "s1")
    assert s1["spot_angle"] == 20.0 and s1["use_temperature"] is True
    e.remove_light(name="s1")
    assert "s1" not in [x["name"] for x in e.get_lighting()["lights"]]
    e.undo()
    assert "s1" in [x["name"] for x in e.get_lighting()["lights"]]
    with pytest.raises(CommandError):
        e.set_light(name="nope", power=1.0)
    with pytest.raises(CommandError):
        e.add_light(kind="laser")
    with pytest.raises(CommandError):
        e.apply_light_preset(name="no_such_preset")


def test_fog_and_sweep_settings(e):
    e.apply_light_preset(name="portrait", subject="box")
    e.set_lighting(atmosphere={})
    a = e.get_lighting()["atmosphere"]
    assert a["visibility"] > 0 and a["lo"] and a["hi"]  # default fog around the subject
    e.set_lighting(atmosphere={"visibility": 12.0, "height": 1.0})
    a = e.get_lighting()["atmosphere"]
    assert (a["visibility"], a["height"]) == (12.0, 1.0)
    for bad in ({"visibility": -3.0}, {"anisotropy": 2.0}, {"bogus": 1}):
        with pytest.raises(CommandError):
            e.set_lighting(atmosphere=bad)
    e.set_lighting(no_atmosphere=True)
    assert e.get_lighting()["atmosphere"] is None
    e.set_lighting(no_backdrop=True)
    assert not e.get_lighting()["backdrop"]
    e.set_lighting(backdrop={})
    assert e.get_lighting()["backdrop"]
    e.set_lighting(exposure=1.5, world={"kind": "sky", "sun_elevation": 10.0})
    g = e.get_lighting()
    assert g["exposure"] == 1.5 and g["world"]["kind"] == "sky"


def test_lighting_saves_and_loads(e, tmp_path):
    e.apply_light_preset(name="god_rays", subject="box")
    before = e.get_lighting()
    p = str(tmp_path / "lit.orrun")
    e.save_scene(p)
    f = Engine()
    f.load_scene(p)
    assert f.get_lighting() == before


def test_bad_boxes_and_colours_are_refused(e):
    """Values that would crash a render later are refused when set (code review)."""
    e.apply_light_preset(name="portrait", subject="box")
    for bad in ({"atmosphere": {"lo": [0, 0, 0], "hi": [0, 0, 0]}}, {"atmosphere": {"lo": [0, 0], "hi": [1, 1, 1]}},
                {"backdrop": {"centre": [0, 0]}}, {"backdrop": {"width": -1.0}}, {"world": {"zenith": [0.1, 0.2]}}):
        with pytest.raises(CommandError):
            e.set_lighting(**bad)


def test_preset_view_change_is_one_undo_step(e):
    e.apply_light_preset(name="rembrandt", subject="box")
    assert e.scene.render.view == "Standard"
    e.set_render_settings(view="AgX")
    e.apply_light_preset(name="rembrandt", subject="box")  # same light, view back to Standard: still undoable
    assert e.scene.render.view == "Standard"
    e.undo()
    assert e.scene.render.view == "AgX"


def test_final_renders_use_the_scene_lighting(e):
    """Acceptance 3: render_final builds its shot with the scene's lighting (the old studio without one)."""
    from orrunfx.render.orrun import shot_from_engine

    assert shot_from_engine(e).look.preset in ("", None, "studio")
    e.apply_light_preset(name="window", subject="box")
    assert shot_from_engine(e).look.preset == "window"


@pytest.mark.parametrize("where", [("floor", "base_color"), ("exposure",), ("world", "altitude")])
def test_a_file_with_an_infinite_number_in_its_lighting_is_refused(tmp_path, where):
    """It used to load, and then the scene could not be saved."""
    e = Engine()
    e.apply_light_preset("golden_hour")
    e.save_scene(str(tmp_path / "a.orrun"))
    data = json.loads((tmp_path / "a.orrun").read_text())
    at = data["lighting"]
    for k in where[:-1]:
        at = at[k]
    at[where[-1]] = [float("inf")] * 3 if isinstance(at[where[-1]], list) else float("inf")
    (tmp_path / "b.orrun").write_text(json.dumps(data))
    with pytest.raises(CommandError, match="finite number"):
        e.load_scene(str(tmp_path / "b.orrun"))
    e.save_scene(str(tmp_path / "a.orrun"))


def test_night_and_moons(e, tmp_path):
    e.set_lighting(night={"seed": 5, "milky_way": 2})
    n = e.get_lighting()["night"]
    assert n["seed"] == 5 and n["milky_way"] == 2.0 and not n["moons"]
    e.add_moon(size=6, phase=0.3, surface="ice", color=[0.6, 0.8, 1.0])
    e.add_moon(name="Red", elevation=40.0, light=0.4)
    m = {x["name"]: x for x in e.get_lighting()["night"]["moons"]}
    assert set(m) == {"Moon", "Red"} and m["Moon"]["size"] == 6.0 and m["Moon"]["surface"] == "ice"
    assert m["Moon"]["azimuth"] == pytest.approx(0.0)  # ahead of a camera on the -Y side
    e.set_moon(name="Red", rename="Rust", phase=0.75)
    e.remove_moon(name="Moon")
    assert [(x["name"], x["phase"]) for x in e.get_lighting()["night"]["moons"]] == [("Rust", 0.75)]
    e.undo()
    assert len(e.get_lighting()["night"]["moons"]) == 2
    before = e.get_lighting()
    e.save_scene(str(tmp_path / "n.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "n.orrun"))
    assert f.get_lighting() == before
    for bad in ({"seed": 1.5}, {"faintest": 9.0}, {"catalog": "mars"}, {"moons": []}, {"bogus": 1}, {"stars": 3}, {"brightness": float("nan")}):
        with pytest.raises(CommandError):
            e.set_lighting(night=bad)
    for bad in ({"phase": 2.0}, {"surface": "cheese"}, {"color": [1, 2]}, {"size": 0.0}, {"bogus": 1}, {"rename": "Moon"}):
        with pytest.raises(CommandError):
            e.set_moon(name="Rust", **bad)
    with pytest.raises(CommandError, match="no moon"):
        e.set_moon(name="nope", phase=0.1)
    for i in range(6):
        e.add_moon()
    with pytest.raises(CommandError, match="at most 8"):
        e.add_moon()
    e.set_lighting(no_night=True)
    assert e.get_lighting()["night"] is None


def test_the_real_sky_of_a_place_and_time(e):
    """Seattle, 2026-12-23 9:44 PM Pacific: a nearly full Moon high in the south, the sun far down (PyEphem 4.2.1)."""
    g = e.set_sky_time(latitude=47.6, longitude=-122.3, date="2026-12-23", time="21:44", utc_offset=-8.0)
    at, (m,) = g["sky_time"], g["night"]["moons"]
    assert at["moon"]["elevation"] == pytest.approx(52.72, abs=0.05) and at["moon"]["lit"] > 0.99
    assert m["elevation"] == pytest.approx(at["moon"]["elevation"], abs=1e-3) and 2.0 < m["light"] <= 3.0
    assert g["night"]["catalog"] == "earth" and g["world"]["sun_elevation"] < -40.0
    e.set_moon(name="Moon", size=5.0, color=[1.0, 0.5, 0.4])
    noon = e.set_sky_time(latitude=47.6, longitude=-122.3, date="2026-06-21", time="13:10", utc_offset=-7.0)
    assert noon["world"]["sun_elevation"] == pytest.approx(65.8, abs=0.2) and noon["night"]["moons"][0]["light"] == 0.0
    assert tuple(noon["night"]["moons"][0]["color"]) == (1.0, 0.5, 0.4) and noon["exposure"] < g["exposure"] - 3.0
    for bad in ({"date": "June"}, {"time": "25:00"}, {"latitude": 99.0}, {"time": "10:00+02:00"}):
        with pytest.raises(CommandError):
            e.set_sky_time(**{"latitude": 1.0, "longitude": 2.0, "date": "2026-06-21", "time": "10:00", **bad})


def test_night_settings_and_the_renderers_are_the_same(monkeypatch):
    from dataclasses import asdict
    from pathlib import Path

    from orrunfx.look import MOON_SURFACES, STAR_CATALOGS, Moon, Night

    # its settings need numpy alone, so this runs where the renderer isn't installed
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "experimental" / "orrun-render" / "src"))
    import orrunrender.night as R

    ours = asdict(Night())
    assert {k: v for k, v in R.DEFAULTS.items() if k != "time"} == {k: v for k, v in ours.items() if k in R.DEFAULTS}
    assert set(ours) - set(R.DEFAULTS) == {"enabled", "fade_in_daylight"}
    assert asdict(Moon()) == R.MOON and MOON_SURFACES == R.SURFACES and STAR_CATALOGS == R.CATALOGS


def test_night_presets_turn_with_the_camera_and_stars_fade_by_day():
    from dataclasses import replace

    from orrunfx.look import Night, World
    from orrunfx.look import lighting as LT

    for name in ("moonlit", "starry_night", "giant_moon", "two_moons", "deep_space"):
        assert LT.build(name).night is not None
    a, b = LT.build("moonlit"), LT.build("moonlit", eye=(-5.0, 0.0, 1.0))  # a camera that looks along +X
    assert (b.night.moons[0].azimuth - a.night.moons[0].azimuth) == pytest.approx(90.0)
    d = [replace(a, night=Night(), world=World(kind="sky", sun_elevation=x)) for x in (10.0, -9.0, -20.0)]
    assert LT.star_fade(d[0]) == 0.0 and LT.star_fade(d[1]) == pytest.approx(0.5) and LT.star_fade(d[2]) == 1.0
