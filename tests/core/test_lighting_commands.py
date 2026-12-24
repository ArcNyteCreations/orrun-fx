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
