# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Right-click menus that fit what was clicked, and lamps and cameras as things in the scene."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF
from orrunfx.app.context_menus import MOST
from orrunfx.app.loose_objects import LOOSE_ROW, near
from orrunfx.core import attach as AT
from test_object_ops import add, app, settle, w  # noqa: F401 - the fixtures too
from test_quick_menus import letters, no_menu_left, right_click, rows, shown  # noqa: F401
from test_several_objects import two


def lamp(app, w, name="Key", kind="area", at=(0.0, -2.0, 3.0)):
    w.send("add_light", kind=kind, name=name, position=list(at), target=[0.0, 0.0, 0.0])
    settle(app, w)
    return AT.LIGHT + name


def on_screen(w, points):
    v = w.viewport
    xy, _z = v.camera.project(np.asarray(points, float), v.width(), v.view_height())
    return QPoint(*(int(round(float(c))) for c in np.asarray(xy)[0]))


def few(w):
    assert len([a for a in w.menus.menu.actions() if not a.isSeparator()]) - 1 <= MOST, rows(w)


def test_a_lamp_is_clicked_and_has_its_own_menu(app, w):
    key = lamp(app, w)
    w.viewport.camera.distance = 15.0
    mark = next(pts for k, pts, _on in w.viewport.lamp_marks if k == key)
    assert w.loose.at(QPointF(on_screen(w, mark[:1]))) == key
    right_click(app, w, on_screen(w, mark[:1]))
    assert w.loose.picked() == key and shown(w)[0] == "Key"
    few(w)
    assert {"Power…", "Color…", "Aim At", "Duplicate", "Delete"} <= set(rows(w)) and "Edit Mode" not in rows(w)


def test_a_spots_menu_has_its_cone_and_a_suns_an_angle(app, w):
    for kind, word in (("spot", "Spot Size…"), ("sun", "Angle…"), ("point", "Radius…")):
        w.menus.loose(lamp(app, w, kind, kind), QPoint(300, 200))
        assert word in rows(w)
        few(w)


def test_lamps_are_in_the_list_renamed_switched_and_deleted(app, w):
    a, _b = two(app, w)
    key = lamp(app, w)
    w.outliner.setCurrentItem(w.loose.row(key))
    assert w.loose.picked() == key and not w.ops.several()
    w.toggle_selected_hidden()
    settle(app, w)
    assert w.loose.lamp(key)["enabled"] is False
    w.loose.rename(key, "Rim")
    settle(app, w)
    assert w.loose.picked() == AT.LIGHT + "Rim" and w.loose.row(AT.LIGHT + "Rim").text(0) == "Rim" and w.loose.row(key) is None
    other = lamp(app, w)
    w.loose.pick(AT.LIGHT + "Rim")
    w.loose.rename(AT.LIGHT + "Rim", w.loose.name(other))  # taken: nothing changes, and the picked lamp stays picked
    settle(app, w)
    assert w.loose.picked() == AT.LIGHT + "Rim" and w.loose.lamp(other) is not None
    w.delete_selected()
    settle(app, w)
    assert w.loose.lamp(other) is not None and "Rim" not in [x["name"] for x in w.loose.lamps()] and w.loose.picked() is None
    w.ops.set_picked([a])
    assert w.ops.several() == [a], "the shapes are untouched"


def test_picking_something_else_lets_the_lamp_go(app, w):
    a, _b = two(app, w)
    key = lamp(app, w)
    w.loose.pick(key)
    w.ops.set_picked([a])
    assert w.loose.picked() is None and not w.loose.row(key).isSelected()


def test_a_copied_lamp_keeps_its_settings(app, w):
    key = lamp(app, w, kind="spot")
    w.send("set_light", name="Key", spot_angle=20.0, power=77.0, gel=[1.0, 0.5, 0.2])
    settle(app, w)
    w.loose.duplicate_lamp(key)
    settle(app, w)
    li, was = w.loose.lamp(AT.LIGHT + "Key 2"), w.loose.lamp(key)
    assert li["spot_angle"] == 20.0 and li["power"] == pytest.approx(77.0) and list(li["gel"]) == [1.0, 0.5, 0.2]
    assert np.allclose(li["direction"], was["direction"], atol=1e-6)


def test_a_cameras_menu_and_its_delete_take_the_whole_camera(app, w):
    w.send("create_camera", name="Shot", eye=[3.0, -4.0, 2.0], target=[0.0, 0.0, 1.0])
    settle(app, w)
    w.camera_view.look(None)
    key = next(iter(w.loose.cameras()))
    before = set(w.engine.scene.graph["nodes"])
    w.loose.pick(key)
    assert w.loose.picked() == key and w.loose.row(key).data(0, LOOSE_ROW) == key
    w.menus.picked(QPoint(300, 200))
    assert {"Look Through", "Align Camera to View", "Focal Length…", "Focus On", "Delete"} <= set(rows(w))
    few(w)
    w.menus.menu.close()
    w.loose.rename(key, "Wide")
    settle(app, w)
    assert w.loose.name(key) == "Wide"
    gone = set(w.loose.chain(key))
    w.loose.delete(key)
    settle(app, w)
    assert not w.loose.cameras() and before - set(w.engine.scene.graph["nodes"]) == gone and len(gone) > 1


def test_a_shape_and_several_have_short_menus(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a])
    w.menus.picked(QPoint(300, 200))
    assert {"Edit Mode", "Duplicate", "Delete", "All Object Actions", w.modifier_menu.title()} <= set(rows(w))
    few(w)
    w.ops.set_picked([a, b])
    w.menus.picked(QPoint(300, 200))
    assert w.menus.menu.title() == "2 Objects" and "Join" in rows(w) and "Edit Mode" not in rows(w)
    few(w)


def test_edit_mode_menus_fit_the_kind_that_is_picked(app, w):
    a, _b = two(app, w)  # moved, and still open to editing
    w.ops.set_picked([a])
    settle(app, w)
    assert w.edit_mode.set_mode("edit")
    settle(app, w)
    e = w.edit_mode
    e.set_select_mode("face")
    face = next(s for s in e.pickable() if s.visible)
    e.select([face.name])
    e.feature_at = lambda pos, kind=None: face.name
    w.menus.view(QPointF(300, 200))
    assert "Extrude" in rows(w) and "Bevel" not in rows(w)
    few(w)
    e.set_select_mode("edge")
    edge = next(s for s in e.pickable() if s.visible and s.name not in e.selection)  # (the face's own edges are selected now)
    e.feature_at = lambda pos, kind=None: edge.name
    w.menus.view(QPointF(300, 200))
    assert e.selection == [edge.name] and "Bevel" in rows(w) and "Extrude" not in rows(w), "the one clicked is picked"
    few(w)
    e.feature_at = lambda pos, kind=None: None
    w.menus.view(QPointF(300, 200))
    assert w.menus.menu.title() == "Edit Mode" and "Leave Edit Mode" in rows(w)
    few(w)


def test_the_node_editor_answers_a_right_click(app, w):
    add(app, w, "field_box")
    v = w.node_view
    one = next(i for i in v.items_by_id.values() if "flags" in i.node)
    v.centerOn(one)
    v.on_context(v.mapFromScene(one.sceneBoundingRect().center()))
    assert v.selected_nodes() == [one.node["id"]] and {"Display", "Bypass", "Replace With…", "Delete"} <= set(rows(w))
    few(w)
    v.on_context(v.mapFromScene(v.items_rect().topLeft() - QPointF(300, 300)))
    assert {"Add Node…", "Paste", "Find Node…"} <= set(rows(w))
    few(w)


def test_nearest_line_wins_and_a_far_click_takes_none(w):
    pane = (0, 0, 400, 300, w.viewport.camera)
    t = np.asarray(w.viewport.camera.target, float)
    a, b = np.array([t, t + (0, 0, 0.5)]), np.array([t + (0.5, 0, 0), t + (0.5, 0, 0.5)])
    xy, _z = w.viewport.camera.project(a, 400, 300)
    assert near([("b", b), ("a", a)], pane, QPointF(*map(float, np.asarray(xy)[0])))[0] == "a"
    assert near([("a", a)], pane, QPointF(2, 2))[0] is None
