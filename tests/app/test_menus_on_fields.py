# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""The menus with a shape made of fields picked: what can't work on one is gray and says why, and what is added is seen and picked."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from test_object_ops import add, app, settle, w  # noqa: E402,F401 - fixtures


def rows(menu):
    return {a.text(): a for a in menu.actions() if a.text()}


def test_the_views_add_menu_has_curves_and_terrain_and_no_loose_nodes(app, w):
    top = rows(w.add_menu)
    assert "Node" not in top and {"Shape", "Curve", "Terrain"} <= set(top)
    for kind, *_ in w.CURVES:
        w.add_curve(kind)
        settle(app, w)
    made = {o["name"]: o for o in w.engine.list_objects()["objects"]}
    assert {"Bézier", "Circle", "NURBS Curve", "Path"} <= set(made)
    lo, hi = w.engine.object_box(made["Circle"]["id"], 0.0)
    assert np.allclose(np.subtract(hi, lo)[:2], 2.08, atol=0.03)


def test_the_node_menu_grays_out_what_needs_a_mesh_and_puts_what_fits_first(app, w):
    add(app, w, "field_box")
    node = w.engine.scene.graph["display"]
    w.node_view.select_node(node)
    m = w.node_view.add_menu()
    m.search.setText("curve")
    shown = [a for a in m.actions() if a.isVisible() and "   ·  " in a.text()]
    gray = [not a.isEnabled() for a in shown]
    assert any(gray) and gray == sorted(gray)  # the ones that can't come last
    assert all("needs a mesh" in a.text() and "Shape to Mesh" in a.toolTip() for a in shown if not a.isEnabled())
    w.node_view.select_node(None)
    m = w.node_view.add_menu()
    m.search.setText("curve")
    assert all(a.isEnabled() for a in m.actions() if a.isVisible() and "   ·  " in a.text())


def test_a_node_added_after_the_shown_shape_is_shown_and_picked_and_the_view_keeps_its_zoom(app, w):
    add(app, w, "field_box")
    node = w.engine.scene.graph["display"]
    w.node_view.select_node(node)
    zoom = w.node_view.transform().m11()
    w.add_node("field_shell")
    settle(app, w)
    new = w.engine.scene.graph["display"]
    assert w.engine.scene.graph["nodes"][new]["type"] == "field_shell"
    assert w.node_view.selected_nodes() == [new] and w.selected_node == new
    assert w.node_view.transform().m11() == pytest.approx(zoom)
    assert len(w.engine.list_objects()["objects"]) == 1


def test_simulate_says_why_nothing_can_run_and_a_plain_shape_can_fall(app, w):
    add(app, w, "field_box")
    w.simulate_menu.aboutToShow.emit()
    assert not w.act_cook.isEnabled() and "Quick Effects" in w.act_cook.toolTip()
    assert w.convert_menu.isEnabled()
    w.simulate_menu.aboutToHide.emit()
    assert w.act_cook.isEnabled()
    w.selected_node = w.engine.scene.graph["display"]
    w.field_to_physical()
    end = time.time() + 60
    while not w.engine.scene.breakables and time.time() < end:
        app.processEvents()
    assert w.engine.scene.breakables
    w.simulate_menu.aboutToShow.emit()
    assert w.act_bake.isEnabled() and not w.act_cancel.isEnabled()
    w.simulate_menu.aboutToHide.emit()


def test_move_in_the_object_menu_takes_hold_of_the_shape(app, w):
    add(app, w, "field_box")
    w.act_move.trigger()
    assert w.ops.moving
    w.ops.cancel()



def said(w):
    out = []
    was = w.notice
    w.notice = lambda text, ms=5000: (out.append(w.in_words(text)), was(text, ms))
    return out


def test_what_a_menu_did_or_why_it_could_not_is_always_said(app, w):
    key = add(app, w, "field_box")
    told = said(w)
    w.act_vehicle.trigger()
    settle(app, w)
    assert any("no wheels found" in t for t in told)
    w.effect_at_hits("sparks")
    settle(app, w)
    assert any("nothing hits" in t for t in told)
    w.ops.constrain([key], "limit_location")
    settle(app, w)
    assert told[-1].startswith("Limit Location")
    w.clear_transform("location")
    settle(app, w)
    assert told[-1].startswith("Cleared the location of")
    w._object_can()
    assert not w.act_join_shapes.isEnabled() and "two shapes" in w.act_join_shapes.toolTip()
    w._render_can()
    assert not w.act_stop_render.isEnabled()


def test_undoing_an_added_empty_picks_what_was_picked_before_it(app, w):
    key = add(app, w, "field_box")
    w.ops.select(key)
    settle(app, w)
    w.act_add_empty.trigger()
    settle(app, w)
    assert w.ops.current()[0] != key
    w.act_undo.trigger()
    settle(app, w)
    assert w.ops.current() == (key, True)


def test_a_collider_made_from_a_shape_is_called_after_it(app, w):
    key = add(app, w, "field_box")
    w.engine.place_object(key, location=[0.5, 0, 0])
    settle(app, w)
    assert w.in_words(f"{key}_place_collider") == f"{w.ops.label(key)} Collider"


def test_edit_mode_grays_what_only_a_cage_can_do(app, w):
    add(app, w, "field_box")
    e = w.edit_mode
    e.set_mode("edit")
    settle(app, w)
    assert not [g for g in w.viewport.handles if getattr(g, "node_type", "") != "joint"]  # the whole object's handle would mislead here
    for mode, menu, gray, live in (("edge", "Edge", {"Edge Slide", "Edge Crease", "Dissolve Edges", "Rip"}, {"Bevel Edges"}),
                                   ("vertex", "Vertex", {"Move", "Merge Vertices…", "Dissolve Vertices"}, set()),
                                   ("face", "Face", {"Dissolve Faces"}, {"Extrude Faces", "Inset Faces"})):
        e.set_select_mode(mode)
        e.select([next(s.name for s in e.pickable() if e._kind_of(s.name) == {"vertex": "corner"}.get(mode, mode))])
        m = w.edit_menus.menus[menu]
        m.aboutToShow.emit()
        got = {a.text().split("\t")[0]: a for a in m.actions() if a.text()}
        assert all(not got[k].isEnabled() for k in gray) and all(got[k].isEnabled() for k in live)
        assert all("Convert to Cage" in got[k].toolTip() for k in gray - {"Rip"})
    told = said(w)
    e.set_select_mode("vertex")
    e.select([next(s.name for s in e.pickable() if e._kind_of(s.name) == "corner")])
    e.start("move")
    assert e.modal is None and "Convert to Cage" in told[-1]


def test_make_vehicle_takes_the_picked_wheels(app, w):
    told = said(w)
    keys = []
    for x in (1.3, -1.3):
        keys.append(add(app, w, "field_sphere"))
        w.engine.place_object(keys[-1], location=[x, 0, 0.3], scale=0.6)
    keys.insert(0, add(app, w, "field_box"))
    w.engine.place_object(keys[0], location=[0, 0, 1.0], scale=2.0)
    settle(app, w)
    w.ops.set_picked(keys[:2], keys[1])
    w.act_vehicle.trigger()
    settle(app, w)
    assert "two wheels or more" in told[-1]
    w.ops.set_picked(keys, keys[-1])  # the body first: the order doesn't matter
    w.act_vehicle.trigger()
    settle(app, w)
    assert any("It has 2 wheels" in t for t in told)
    assert w.ops.current() == (keys[0], True)


def test_the_scene_map_has_the_shapes_too(app, w):
    key = add(app, w, "field_box")
    w.engine.place_object(key, location=[3, 0, 1])
    settle(app, w)
    w._on_graph_node(None)
    (p,) = w._map_proxies()
    assert abs(p.corners.mean(0)[0] - 3) < 1e-3
    w.map_select(p.name)
    assert w.ops.current() == (key, True) and w._map_selected() == p.name


def test_a_modifier_from_the_menu_shows_its_settings_and_goes_again(app, w):
    """Object > Modifiers > Array: two cubes in a row, its settings on the Object page, and × takes it away."""
    from PySide6.QtWidgets import QToolButton, QWidget

    key = add(app, w, "field_box")
    w.modifier_menu.aboutToShow.emit()
    next(a for a in w.modifier_menu.actions() if a.text() == "Array").trigger()
    settle(app, w)
    node = w.engine.object_modifiers(key)["modifiers"][0]["node"]
    assert w.ops.current() == (key, True)
    box = w.findChild(QWidget, f"modifier_{node}")
    assert box is not None
    next(b for b in box.findChildren(QToolButton) if b.text() == "×").click()
    settle(app, w)
    assert w.engine.object_modifiers(key)["modifiers"] == [] and w.ops.current() == (key, True)


def test_modifiers_move_copy_fold_and_turn_off_as_blenders_do(app, w):
    from PySide6.QtWidgets import QCheckBox, QLabel, QToolButton

    from orrunfx.app.widgets import PropPanel

    ball, key = add(app, w, "field_sphere"), add(app, w, "field_box")
    menu = w.modifier_menu
    menu.aboutToShow.emit()
    for word in ("Array", "Bevel"):
        next(a for a in menu.actions() if a.text() == word).trigger()
        settle(app, w)
    cut = next(a for a in menu.actions() if a.text() == "Boolean").menu()
    assert [a.text() for a in cut.actions()] == [f"With {w.ops.label(ball)}"]
    cut.actions()[0].trigger()
    settle(app, w)

    def rows():
        return [(m["label"], m["on"]) for m in w.engine.object_modifiers(key)["modifiers"]]

    def box(i):
        return w.findChild(PropPanel, f"modifier_{w.engine.object_modifiers(key)['modifiers'][i]['node']}")

    def pick(i, word):
        more = next(b for b in box(i).findChildren(QToolButton) if b.accessibleName().endswith(" Menu"))
        next(a for a in more.menu().actions() if a.text() == word).trigger()
        settle(app, w)

    assert rows() == [("Array", True), ("Bevel", True), ("Boolean", True)]
    pick(1, "Move Up")
    assert rows()[:2] == [("Bevel", True), ("Array", True)]
    pick(0, "Duplicate")
    assert [r[0] for r in rows()] == ["Bevel", "Bevel", "Array", "Boolean"]
    said = [lab.text() for lab in box(0).body.findChildren(QLabel)]
    assert "Profile" in said and "Width" in said and "Limit Angle" in said and "Cell Size" not in said, said
    box(0).toggle.click()
    next(b for b in box(1).findChildren(QCheckBox) if b.accessibleName() == "Bevel On").click()
    settle(app, w)
    assert [r[1] for r in rows()] == [True, False, True, True]
    assert not box(0).is_open and box(1).is_open  # the page was built again: the folded one stays folded


def test_a_shapes_ray_visibility_is_on_its_page(app, w):
    from PySide6.QtWidgets import QCheckBox

    key = add(app, w, "field_box")
    tick = next(b for b in w.findChildren(QCheckBox) if b.text() == "Shadow Catcher" and b.toolTip().startswith("Only the shadow"))
    assert not tick.isChecked()
    tick.click()
    settle(app, w)
    assert w.engine.scene.graph["props"][key] == {"shadow_catcher": True}


def test_the_object_menu_is_gray_with_nothing_selected(app, w):
    w.object_menu.aboutToShow.emit()
    assert not w.act_duplicate.isEnabled() and w.act_duplicate.toolTip() == "Select an object first"
    w.object_menu.aboutToHide.emit()
    assert w.act_duplicate.isEnabled()  # its key goes on working
    add(app, w, "field_box")
    w.object_menu.aboutToShow.emit()
    assert w.act_duplicate.isEnabled() and w.act_delete.isEnabled()
    w.object_menu.aboutToHide.emit()
