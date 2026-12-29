# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""Edit mode on a turned, scaled box, by its keys: everything can be picked, and one bevel holds the whole selection."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF  # noqa: E402
from test_object_ops import add, app, settle, w  # noqa: E402,F401 - fixtures


def test_a_turned_box_is_edited_like_any_other(app, w):
    key = add(app, w, "field_box")
    w.engine.place_object(key, rotation=[0.0, 0.0, 30.0], scale=2.0)
    w._refresh_scene()
    settle(app, w)
    m = w.edit_mode
    assert m.set_mode("edit")
    try:
        assert {k: sum(s.kind == k for s in m._features()) for k in ("face", "edge", "corner")} == {"face": 6, "edge": 12, "corner": 8}
        m.set_select_mode("edge")
        edges = [s for s in m._features() if s.kind == "edge" and s.name.endswith("+z")]
        for s in edges:  # drawn where the box is seen
            np.testing.assert_allclose(w.engine.field(m.node()).distance(s.pts), 0.0, atol=1e-6)
            assert m.feature_at(QPointF(*m._project(s.pts.mean(0)[None])[0][0])) == s.name
        m.selection = [s.name for s in edges]
        m._send_op("bevel", m.selection, 0.05, profile="round", segments=0)
        settle(app, w)
        ops = w.engine.field_edit_ops(m.edit_node())
        assert len(ops["ops"]) == 1 and ops["report"][0]["status"] == "ok"
        m.active_op = 0
        w.edit_mode._sync_ui()
        box = w.edit_panel
        assert box.scrub.value == pytest.approx(0.05) and len(m.edit_report()) == 1  # the size seen, not the one before Scale
        box._commit(0.08)
        settle(app, w)
        assert w.engine.field_edit_ops(m.edit_node())["ops"][0]["value"] == pytest.approx(0.04)
        np.testing.assert_allclose(w.engine.object_place(key)["rotation"], [0.0, 0.0, 30.0], atol=1e-9)
    finally:
        m.set_mode("object")


def test_a_cages_far_edges_are_hidden_like_a_boxes(w, app):  # noqa: F811
    """After Convert to Cage the edges at the back were drawn over the front (tester, round nine)."""
    key = add(app, w, "field_box")
    e = w.edit_mode
    e.set_mode("edit")
    settle(app, w)
    before = {n for n in e.behind() if "|" in n}
    e.selection = [key]
    e.to_cage()
    settle(app, w)
    assert e._cage_parts() and len(before) == 3 and {n for n in e.behind() if "|" in n} == before
