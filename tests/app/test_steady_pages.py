# SPDX-License-Identifier: GPL-3.0-or-later
"""What testers tripped on, 2026-12-28: page icons that came and went, typed values that were lost, numbers that stood still."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from test_object_ops import add, app, settle, w  # noqa: E402,F401


def test_the_page_icons_stay_and_object_opens_object(app, w):  # noqa: F811
    add(app, w, "field_box")
    sb = w.stage.sidebar
    shown = lambda: [k for k, b in (*sb.tabs.items(), *sb.tray_tabs.items()) if not b.isHidden()]  # noqa: E731
    first = shown()
    assert "MATERIAL" in first and not {"Person", "Pose", "Muscles", "Terrain"} & set(first)
    for page in ("Scene", "Render", "World"):
        sb.tabs[page].click()
        settle(app, w)
        assert shown() == first, page
    sb.tray_tabs["MATERIAL"].click()
    settle(app, w)
    assert sb.page == "Lens" and w.object_tabs.shown == "MATERIAL"
    sb.tabs["Render"].click()
    sb.tabs["Lens"].click()
    settle(app, w)
    assert w.object_tabs.shown == "DATA"


def test_tab_in_a_node_keeps_the_number_and_goes_on(app, w):  # noqa: F811
    add(app, w, "field_cylinder")
    w._set_drawer("Graph", True)
    settle(app, w)
    v = w.node_view
    it = next(i for i in v.items_by_id.values() if i.node["type"] == "field_cylinder")
    names = [p[0] for p in it.lay.params]
    ed = v.start_typing(it, names[0])
    ed.setText("0.7")
    QTest.keyClick(ed, Qt.Key.Key_Tab)
    settle(app, w)
    assert w.engine.scene.graph["nodes"][it.node["id"]]["params"][names[0]] == 0.7
    assert v._typing is not None and v._typing.property("param") == names[1]


def test_the_location_counts_along_with_a_move(app, w):  # noqa: F811
    key = add(app, w, "field_box")
    x = w._lens_spins[(key, "location", "x")]
    w.ops.start("move")
    w.ops.axis, w.ops.typed = 0, "1.5"
    w.ops._update()
    assert x.value() == 1.5
    w.ops.cancel()
    assert x.value() == 0.0


def test_an_old_age_is_shown_as_it_is(app, w):  # noqa: F811
    w.send("create_node", type="terrain_macro", name="land")
    w.send("set_node_param", name="land", param="years", value=1.5e6)
    settle(app, w)
    w._node_in_lens("land")
    settle(app, w)
    assert next(s.value() for (_n, k, _a), s in w._lens_spins.items() if k == "years") == 1.5e6


def test_deleting_a_rigged_object_ends_rig_mode(app, w):  # noqa: F811
    add(app, w, "field_capsule")
    w.edit_mode.set_mode("rig")
    settle(app, w)
    settle(app, w)
    w.delete_selected()
    settle(app, w)
    assert not w.rig_mode.active
