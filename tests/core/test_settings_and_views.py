# SPDX-License-Identifier: GPL-3.0-or-later
"""Defaults, presets of the user's own and saved views (docs/plans/everyday-interface.md, B1, B3 and C2)."""


import pytest

from orrunfx.core import setting_commands as S
from orrunfx.core.commands import CommandError, Engine


@pytest.fixture
def e(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "assets"))
    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.5, 0.6, 0.7], "corner_radius": 0.05, "center": [1.0, 2.0, 3.0]})
    return e


def params(e, n="crate"):
    return e.get_node(n)["params"]


def test_every_setting_of_every_node_has_a_default():
    from orrunfx.core import nodegraph as G

    e = Engine()
    for t in G.NODE_TYPES.values():
        assert set(t.params) == set(t.defaults), t.name
    assert S.default_of(e, "", "fps") == 24.0 and S.default_of(e, "", "gravity") is not S.MISSING


def test_reset_puts_settings_back_in_one_undo_step(e):
    was = params(e)
    n = len(e.get_history()["undo"])
    assert e.reset_params("crate", ["corner_radius"])["reset"] == ["corner_radius"]
    assert params(e)["corner_radius"] == S.default_of(e, "crate", "corner_radius") and params(e)["size"] == [0.5, 0.6, 0.7]
    e.undo()
    e.set_keyframe("crate", "corner_radius", 4.0, 0.01)
    assert set(e.reset_params("crate")["reset"]) >= {"size", "corner_radius"}
    now = params(e)
    assert now["center"] == [1.0, 2.0, 3.0], "it stays where it is"
    assert S.same(now["size"], S.default_of(e, "crate", "size")) and not e.get_node("crate").get("anim")
    e.undo()
    e.undo()
    assert params(e) == was and len(e.get_history()["undo"]) == n
    with pytest.raises(CommandError, match="no setting 'sizes'"):
        e.reset_params("crate", ["sizes"])


def test_a_preset_carries_settings_to_another_scene_but_not_the_place(e):
    e.save_setting_preset("Small crate", "crate")
    with pytest.raises(CommandError, match="already"):
        e.save_setting_preset("Small crate", "crate")
    e.new_scene()
    e.create_node("field_box", "other", {"center": [5.0, 0.0, 0.0]})
    e.create_node("field_sphere", "ball", {})
    e.apply_setting_preset("Small crate", "other")
    assert params(e, "other")["size"] == [0.5, 0.6, 0.7] and params(e, "other")["center"] == [5.0, 0.0, 0.0]
    e.undo()
    assert params(e, "other")["size"] != [0.5, 0.6, 0.7]
    with pytest.raises(CommandError, match="no preset"):
        e.apply_setting_preset("Small crate", "ball")
    assert e.list_setting_presets("field_box")["presets"] == [{"name": "Small crate", "kind": "field_box"}]
    e.delete_setting_preset("Small crate", "field_box")
    assert e.list_setting_presets()["presets"] == []


def test_what_the_user_made_is_no_setting():
    """Reset All and presets keep a cage, a net, plants set by hand: only their undo step could bring them back."""
    from orrunfx.core import nodegraph as G

    for node, key in (("field_cage", "cage"), ("field_retopo", "cage"), ("field_nurbs_surface", "net"), ("field_lattice_deform", "offsets"),
                      ("scatter_things", "by_hand"), ("field_quad_remesh", "seams"), ("paint_strokes", "strokes"), ("rig", "rig"),
                      ("camera_rig", "follow"), ("library_model", "item"), ("field_edit", "ops")):  # fmt: skip
        assert S.stays(G.NODE_TYPES[node], key), f"{node}.{key}"
    for node, key in (("field_box", "size"), ("plant", "settings"), ("text_shape", "font"), ("gas_volume", "channels")):
        assert not S.stays(G.NODE_TYPES[node], key), f"{node}.{key}"


def test_presets_of_an_asset_are_kept_and_listed(e):
    assert S.SettingCommands._preset_file("A", "asset.lamp-post").parent.name == "asset.lamp-post"
    f = S.SettingCommands._preset_file("A", "asset.my:lamp")
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    assert [p["name"] for p in e.list_setting_presets("asset.my:lamp")["presets"]] == ["A"]
    with pytest.raises(CommandError, match="not a kind"):
        S.SettingCommands._preset_file("A", "../x")


def test_saving_a_view_keeps_the_cooked_frames():
    from orrunfx.app.agent_panel import changes_scene

    assert not any(changes_scene(c) for c in ("save_view", "rename_view", "remove_view", "save_setting_preset", "delete_setting_preset"))
    assert changes_scene("apply_setting_preset") and changes_scene("reset_params")


def test_my_evening_light(e):
    e.apply_light_preset("three_point") if any(p["name"] == "three_point" for p in e.list_light_presets()["presets"]) else None
    e.add_light("area", "window", position=[2.0, 0.0, 2.0], power=123.0)
    e.set_lighting(exposure=-1.5)
    want = e.get_lighting()
    e.save_setting_preset("My evening light")
    e.new_scene()
    n = len(e.get_history()["undo"])
    e.apply_setting_preset("My evening light")
    assert e.get_lighting() == want and len(e.get_history()["undo"]) == n + 1


@pytest.mark.parametrize("text,says", [
    ("{", "damaged"), ('{"format": 99, "settings": {}}', "newer"), ('{"format": 1, "settings": []}', "damaged"),
    ('{"format": 1, "settings": {"size": "big"}}', "size")])
def test_a_preset_that_cannot_be_used_is_refused_in_words(e, text, says):
    e.save_setting_preset("P", "crate")
    (S.presets_dir() / "field_box" / "P.json").write_text(text)
    before = params(e)
    with pytest.raises(CommandError, match=says):
        e.apply_setting_preset("P", "crate")
    assert params(e) == before


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hid", "x" * 65, "a\\b", "trail."])
def test_a_preset_name_never_leaves_its_folder(e, name):
    with pytest.raises(CommandError, match="name"):
        e.save_setting_preset(name, "crate")


def test_saved_views_stay_with_the_scene(e, tmp_path):
    e.save_view("Door", [0, 0, 1], 3.0, 1.0, 0.4)
    e.save_view("Roof", [0, 0, 4], 6.0, 2.0, 1.2, 0.5)
    e.save_view("Door", [0, 1, 1], 3.5, 1.0, 0.4)  # looked at again: replaced where it is
    assert [v["name"] for v in e.list_views()] == ["Door", "Roof"] and e.list_views()[0]["distance"] == 3.5
    e.save_scene(str(tmp_path / "a.orrun"))
    e.rename_view("Roof", "Top")
    e.remove_view("Door")
    assert [v["name"] for v in e.list_views()] == ["Top"]
    e.undo()
    e.undo()
    want = e.list_views()
    e.new_scene()
    assert e.list_views() == []
    e.load_scene(str(tmp_path / "a.orrun"))
    assert e.list_views() == want
    for bad in ({"distance": 0.0}, {"pitch": 9.0}, {"target": [0, 0]}, {"yaw": float("nan")}):
        with pytest.raises(CommandError):
            e.save_view("Bad", **{"target": [0, 0, 0], "distance": 1.0, "yaw": 0.0, "pitch": 0.0, **bad})
    with pytest.raises(CommandError, match="two saved views"):
        e.rename_view("Door", "Roof")


def test_reset_takes_a_modifier_with_its_keys_and_the_scene_opens_again(e, tmp_path):
    e.set_keyframe("crate", "corner_radius", 4.0, 0.01)
    e._edit("curve", lambda g: g.set_curve("crate", "corner_radius", "linear", [{"type": "noise"}]))
    assert e.scene.graph["nodes"]["crate"]["curves"]
    e.reset_params("crate", ["corner_radius"])
    assert not e.scene.graph["nodes"]["crate"].get("curves")
    e.save_scene(str(tmp_path / "a.orrun"))
    e.load_scene(str(tmp_path / "a.orrun"))


def test_a_saved_view_is_no_part_of_a_bake(e):
    from orrunfx.core import simcache

    was = simcache.sim_key(e.scene)
    e.save_view("Front", [0.0, 0.0, 0.0], 3.0, 0.0, 0.0)
    assert e.scene.views and simcache.sim_key(e.scene) == was
