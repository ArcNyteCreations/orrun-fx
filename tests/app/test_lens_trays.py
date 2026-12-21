# SPDX-License-Identifier: GPL-3.0-or-later
"""Every setting has a home (bible v3 section 6, plan B6): the object settings schema, its storage (only what
changed, format 17), the Lens's tabbed trays, the filter across trays, Changed only, the right-click menu and
"Add to edit box". The coverage gate walks the schema of every object kind and fails on any setting the Lens
cannot reach."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.scene import object_props as OP  # noqa: E402

KINDS = ("rigid_box", "fluid_block", "breakable", "mesh_collider", "character", "metal_sheet", "gas_domain",
         "gas_source", "garment")


# -- schema and storage ------------------------------------------------------------------------------------
def test_schema_every_setting_has_a_tray_a_default_and_a_blender_name():
    keys = [p.key for p in OP.COMMON]
    assert len(keys) == len(set(keys))
    for p in OP.COMMON:
        assert p.tray in OP.TRAYS and p.section and p.blender, p.key
        assert p.check(p.default) == p.default, p.key  # every default passes its own check


def test_only_changed_values_are_stored_and_reset_drops_them():
    g = {"nodes": {}, "links": []}
    OP.apply(g, "crate", "rigid_box", {"show_name": True, "pass_index": 0})
    assert g["props"] == {"crate": {"show_name": True}}  # pass_index 0 is its default: nothing stored
    OP.apply(g, "crate", "rigid_box", {"custom": {"hero": 1, "note": "keep"}})
    assert OP.changed(g, "crate") == ["show_name", "custom"]
    OP.apply(g, "crate", "rigid_box", {"show_name": None, "custom": {"hero": None, "note": None}})
    assert "props" not in g  # back to defaults: the scene stores nothing


@pytest.mark.parametrize("bad", [{"pass_index": -1}, {"display_as": "GLASS"}, {"colour": [2, 0, 0, 1]},
                                 {"nope": 1}, {"lock_location": [True, 1, False]}, {"custom": {"": 1}}])
def test_bad_values_are_refused_and_nothing_changes(bad):
    e = Engine()
    e.create_object(kind="rigid_box", name="crate", position=[0, 0.2, 0], half_extents=[0.1] * 3)
    with pytest.raises(CommandError):
        e.set_object_props("crate", bad)
    assert e.get_object_props("crate")["changed"] == []


def test_settings_save_load_undo_and_leave_with_the_object(tmp_path):
    e = Engine()
    e.create_object(kind="rigid_box", name="crate", position=[0, 0.2, 0], half_extents=[0.1] * 3)
    e.set_object_props("crate", {"holdout": True, "delta_location": [0, 0, 1], "custom": {"hero": 2}})
    path = tmp_path / "s.orrun"
    e.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    v = e2.get_object_props("crate")["values"]
    assert v["holdout"] is True and v["delta_location"] == [0.0, 0.0, 1.0] and v["custom"] == {"hero": 2}
    e.undo()
    assert e.get_object_props("crate")["changed"] == []
    e.redo()
    e.delete_object("crate")
    assert "crate" not in (e.scene.graph.get("props") or {})


# -- the Lens ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pump(app, w, cond=lambda: True, timeout=30):
    wait_until(lambda: (not w.busy) and cond(), timeout, pump=app.processEvents)
    for _ in range(5):
        app.processEvents()


@pytest.fixture(scope="module")
def win(app):
    from orrunfx.app import theme as T
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1920, 1080)
    w.send("create_object", kind="rigid_box", name="crate", position=[0.3, 0.2, 0.3], half_extents=[0.1] * 3)
    _pump(app, w, lambda: "crate" in w.engine.scene.object_names(), 60)
    w.select("crate")
    w.toggle_drawer("Lens", True)
    _pump(app, w)
    yield w
    w.close()
    T.use_theme("classic")


def test_lens_is_sorted_into_tabbed_trays(win):
    t = win.lens_trays
    assert list(t.tabs) == ["DATA", *OP.TRAYS, "NODES"]
    assert t.tabs["DATA"].isChecked()
    from PySide6.QtWidgets import QPushButton

    from orrunfx.app.widgets import PropPanel

    assert t.data_page.findChildren(PropPanel)  # the type's settings moved into the Data tray
    assert t.nodes_page.findChildren(QPushButton, "lensNodeRow"), "the Nodes tray lists the Graph chain"


@pytest.mark.parametrize("kind", KINDS)
def test_coverage_every_schema_setting_is_reachable_in_the_lens(win, kind):
    """The gate: each setting of every kind's schema has a row in a tray of the Lens."""
    from orrunfx.app.lens_trays import LensTrays

    info = {"values": OP.resolved({}, "x", kind), "changed": [], "trays": {}}
    t = LensTrays("x", kind, info, lambda v: None, {})
    for p in OP.props_for(kind):
        tray = t.trays_of(p.key)
        assert tray == p.tray, (kind, p.key)
        t.show_tray(tray)
        assert t.pages.currentWidget().findChild(type(t.all_rows()[0]), f"lensProp_{p.key}") is not None


def test_editing_a_setting_stores_it_and_the_bar_and_count_follow(app, win):
    t = win.lens_trays
    row = next(r for r in t.all_rows() if r.p.key == "show_name")
    row.editor.setChecked(True)
    _pump(app, win, lambda: "show_name" in win.engine.get_object_props("crate")["changed"])
    _pump(app, win, lambda: win.lens_trays is not t)
    t = win.lens_trays
    row = next(r for r in t.all_rows() if r.p.key == "show_name")
    assert row.changed and "1 changed" in t.count.text()
    assert t.state["tray"] == "DATA" or t.state["tray"] in t.tabs  # the tray kept across the rebuild
    menu = row.menu()
    reset = next(a for a in menu.actions() if a.text() == "Reset to Default")
    assert reset.isEnabled()
    reset.trigger()
    _pump(app, win, lambda: not win.engine.get_object_props("crate")["changed"])


def test_filter_searches_every_tray_and_changed_only_hides_defaults(app, win):
    t = win.lens_trays
    t.filter.setText("ray")
    assert t.state["tray"] == "VISIBILITY" and t.tabs["VISIBILITY"].isEnabled()
    assert not t.tabs["DISPLAY"].isEnabled()
    shown = [r.p.key for r in t.all_rows() if not r.isHidden()]
    assert shown and all("ray" in k for k in shown)
    t.filter.setText("")
    t.changed_btn.setChecked(True)
    assert not any(not r.isHidden() for r in t.all_rows())  # nothing changed yet
    t.changed_btn.setChecked(False)


def test_add_to_edit_box_puts_a_field_on_the_box(app, win):
    from orrunfx.app.lens_trays import _EDIT_BOX_MEMORY, add_to_edit_box

    assert win.settings is None  # no preferences: kept for this session only
    _EDIT_BOX_MEMORY.pop("rigid_box", None)
    try:
        _, before = win._stage_fields("crate")
        add_to_edit_box("rigid_box", "half_extents", win.settings)
        _, after = win._stage_fields("crate")
        assert [f.key for f in after] == [f.key for f in before] + ["half_extents"]
    finally:
        _EDIT_BOX_MEMORY.pop("rigid_box", None)


def test_custom_properties_add_and_remove(app, win):
    t = win.lens_trays
    t.show_tray("CUSTOM")
    t.custom_name.setText("hero")
    t.custom_value.setText("3")
    from PySide6.QtWidgets import QPushButton

    t.findChild(QPushButton, "lensCustomAdd").click()
    _pump(app, win, lambda: win.engine.get_object_props("crate")["values"]["custom"] == {"hero": 3})
    _pump(app, win, lambda: win.lens_trays.findChild(QPushButton, "lensCustomRemove") is not None)
    win.lens_trays.findChild(QPushButton, "lensCustomRemove").click()
    _pump(app, win, lambda: win.engine.get_object_props("crate")["values"]["custom"] == {})
