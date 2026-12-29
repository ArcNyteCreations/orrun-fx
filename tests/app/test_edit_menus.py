# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""The menus of Edit Mode: a row that can't run on what is selected is gray and says what to select, and the others work.
A bevelled edge is drawn as the two lines the bevel left."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from test_object_ops import add, app, settle, w  # noqa: E402,F401 - fixtures


def rows(menus, name):
    menus.fit()
    return {a.text().split("\t")[0]: a for a in menus.menus[name].actions() if a.text()}


def test_the_menus_follow_the_selection_and_bevel_leaves_two_lines(app, w):
    add(app, w, "field_box")
    m = w.edit_mode
    assert m.set_mode("edit")
    try:
        menus = w.edit_menus
        m.select([])
        edge = rows(menus, "Edge")
        assert not edge["Bevel Edges"].isEnabled() and "Select edges" in edge["Bevel Edges"].toolTip()
        assert edge["Loop Cut and Slide"].isEnabled()

        rows(menus, "Select")["Face Select"].trigger()
        rows(menus, "Select")["All"].trigger()
        assert len(m.selection) == 6 and m._sel_kind() == "face"
        face = rows(menus, "Face")
        assert face["Inset Faces"].isEnabled() and not face["Bridge Faces"].isEnabled()
        assert not rows(menus, "Edge")["Bevel Edges"].isEnabled()
        rows(menus, "Select")["None"].trigger()
        assert not m.selection

        m.set_select_mode("edge")
        edges = [s for s in m._features() if s.kind == "edge" and s.name.endswith("+z")]
        before = {s.name: np.asarray(s.pts, float) for s in edges}
        m.select([edges[0].name])
        assert rows(menus, "Edge")["Bevel Edges"].isEnabled()
        m._send_op("bevel", [edges[0].name], 0.1, profile="round", segments=0)
        settle(app, w)
        two = m._bevel_lines(m._features(), m._bevel_widths())[edges[0].name]
        assert len(two) == 2
        for line in two:  # each lies 0.1 from where the sharp edge was, along one of its faces
            assert np.linalg.norm(line.mean(0) - before[edges[0].name].mean(0)) == pytest.approx(0.1, abs=1e-6)
        np.testing.assert_allclose(w.engine.field(m.node()).distance(np.concatenate(two)), 0.0, atol=1e-4)
    finally:
        m.set_mode("object")


def test_the_bevel_lines_lie_on_a_scaled_shape_too(app, w):
    key = add(app, w, "field_box")
    w.engine.place_object(key, scale=2.0)
    w._refresh_scene()
    settle(app, w)
    m = w.edit_mode
    assert m.set_mode("edit")
    try:
        m.set_select_mode("edge")
        name = next(s.name for s in m._features() if s.kind == "edge" and s.name.endswith("+z"))
        m._send_op("bevel", [name], 0.2, profile="round", segments=0)
        settle(app, w)
        two = m._bevel_lines(m._features(), m._bevel_widths())[name]
        np.testing.assert_allclose(w.engine.field(m.node()).distance(np.concatenate(two)), 0.0, atol=1e-4)
    finally:
        m.set_mode("object")


def test_a_beveled_cube_counts_measures_and_marks_what_is_left(app, w):
    """Edit mode went on showing the cube from before the bevel, and picked edges through the shape (judges, 2026-12-28)."""
    import numpy as np
    from PySide6.QtCore import QPointF

    add(app, w, "field_box")
    m = w.edit_mode
    m.set_mode("edit")
    m.set_select_mode("edge")
    settle(app, w)
    box = next(s.owner for s in m._features() if s.kind == "part")
    top_edges = [s.name for s in m._features() if s.kind == "edge" and "+z" in s.name]
    assert len(top_edges) == 4
    behind = m.behind()
    assert len([n for n in behind if "|" in n]) >= 3 and len(m.pickable()) == 12 - sum("|" in n and n.count("|") == 1 for n in behind)
    far = next(s for s in m._features() if s.name in behind and s.kind == "edge")
    xy, _ = m._project(far.centre[None])
    assert m.feature_at(QPointF(*map(float, xy[0]))) != far.name
    m._send_op("bevel", top_edges, 0.1, profile="round", segments=0)
    settle(app, w)
    m.refresh()
    assert m._how_many(m._features()) == {"corner": 12, "edge": 20, "face": 10, "part": 1}, ([(s.name, s.visible) for s in m._features()], m._bevel_widths(), m._bevel_ends)
    top = next(s for s in m._features() if s.name == f"{box}.+z")
    assert np.allclose(np.ptp(top.pts, axis=0)[:2], 0.8)
    side = next(s for s in m._features() if s.name == f"{box}.+x")
    assert np.isclose(np.ptp(side.pts, axis=0)[2], 0.9)


def test_the_edit_header_has_buttons_for_what_a_click_picks(app, w):
    buttons = w.stage.select_buttons
    assert not any(b.isVisibleTo(w.stage.hud_left) for b in buttons.values())
    add(app, w, "field_box")
    assert w.edit_mode.set_mode("edit")
    settle(app, w)
    assert all(b.isVisibleTo(w.stage.hud_left) for b in buttons.values())
    buttons["edge"].click()
    assert w.edit_mode.select_mode == "edge" and [k for k, b in buttons.items() if b.isChecked()] == ["edge"]
    w.edit_mode.set_select_mode("vertex")
    assert [k for k, b in buttons.items() if b.isChecked()] == ["vertex"]


def test_another_scene_opens_in_object_mode_with_nothing_picked(app, w):
    add(app, w, "field_box")
    assert w.edit_mode.set_mode("edit")
    settle(app, w)
    w.edit_mode.run_select("all")
    assert w.edit_mode.selection
    w.send("new_scene")
    settle(app, w)
    assert w.edit_mode.mode == "object" and not w.edit_mode.selection and not w.edit_mode.hidden
