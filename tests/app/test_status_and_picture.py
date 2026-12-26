# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""The status never says Ready over an old picture, and an edit does not empty the water out of the view while the simulation
is built again (ten judges, 2026-12-24)."""

from __future__ import annotations

from dataclasses import replace

from test_object_ops import app, settle, w  # noqa: F401 - fixtures

import pytest


@pytest.mark.usefixtures("vulkan")
def test_an_edit_keeps_the_water_on_screen(app, w):
    w.load_preset("fluid_tank_gate", spacing=0.12)
    settle(app, w)
    assert w.viewport.snapshot.liquid_surfaces
    seen, was = [], w.viewport.set_snapshot
    w.viewport.set_snapshot = lambda s: (seen.append(bool(s is not None and s.liquid_surfaces)), was(s))
    w._graph_edit("set_node_param", node="heavy", param="density", value=4000.0)
    settle(app, w)
    assert seen and all(seen), seen
    w._resim = {}
    start = replace(w.viewport.snapshot, liquid_surfaces={})
    assert w._keep_flowing(start).liquid_surfaces is w.viewport.snapshot.liquid_surfaces


def test_ready_waits_for_the_picture(app, w, monkeypatch):
    settle(app, w)
    late = [True]
    monkeypatch.setattr(w.viewport, "behind", lambda: late[0], raising=False)
    w._stage_sync()
    assert w.stage._status[2] == "Drawing the view…"
    late[0] = False
    w._stage_sync()
    assert w.stage._status[2] == "Ready"


def test_a_view_drawn_by_the_graphics_card_knows_when_it_is_behind(app, monkeypatch):
    from orrunfx.app.vk import surface as S

    v = S.VkSurfaceWidget()
    clock, busy, state = [10.0], [False], [("a", 1.0)]
    monkeypatch.setattr(v, "isVisible", lambda: True)
    monkeypatch.setattr(v, "gpu_busy", lambda: busy[0])
    monkeypatch.setattr(v, "picture_of", lambda: state[0])
    monkeypatch.setattr(S.time, "monotonic", lambda: clock[0])
    v._drawing = state[0]
    assert not v.behind()
    state[0] = ("a", 2.0)
    assert not v.behind(), "a moment is not late"
    clock[0] += 1.0
    assert v.behind()
    v._drawing, busy[0] = state[0], True
    assert v.behind(), "asked of the card, not on screen yet"
    busy[0] = False
    assert not v.behind()


def test_a_changed_mesh_or_other_object_is_a_changed_picture(app, w):
    from orrunfx.app.vk.surface import _same

    settle(app, w)
    v = w.viewport
    was = v.picture_of()
    assert _same(v.picture_of(), was)
    for name, new in (("overlay_display", object()), ("overlay_effects", (object(),)), ("overlay_object_fields", (object(),)), ("overlay_templates", [object()])):
        old = getattr(v, name)
        setattr(v, name, new)
        try:
            assert not _same(v.picture_of(), was), name
        finally:
            setattr(v, name, old)
    assert _same(v.picture_of(), was)
