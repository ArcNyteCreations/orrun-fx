# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""The sidebar's Constraints and Object > Constraints (docs/CONSTRAINTS.md), through the window's own widgets."""

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QMenu, QPushButton, QToolButton, QWidget
from test_object_ops import add, app, settle, w  # noqa: F401 - the fixtures too

from orrunfx.app.widgets import PropPanel


def two(app, w):
    a = add(app, w, "field_box")
    w.engine.transform_object(a, move=[-1.5, 0, 0])
    b = add(app, w, "field_sphere")
    w.engine.transform_object(b, move=[1.5, 1, 0])
    w._refresh_scene()
    w._refresh_flags()
    settle(app, w)
    return a, b


def item(m: QMenu, *words):
    for word in words:
        act = next(a for a in m.actions() if a.text() == word)
        m = act.menu()
    return act


def named(w, name, kind=QWidget):
    box = [x for x in w.findChildren(PropPanel) if x.accessibleName() == "Constraints" and x.isVisible()][-1]
    return next(x for x in box.findChildren(kind) if x.accessibleName() == name or getattr(x, "text", str)() == name)


def front(w, a):
    return -np.array(w.engine.object_attachment(a, float(w.slider.value()))["matrix"])[:3, 1]


def test_the_menu_aims_and_the_sidebar_changes_keys_and_applies(app, w):
    a, b = two(app, w)
    w.ops.set_picked([a, b])
    settle(app, w)
    m = QMenu()
    w.ops.fill_constraints(m)
    item(m, "Track To", w.ops._word(b)).trigger()  # the active one is the target
    settle(app, w)
    want = np.subtract(w.engine.object_middle(b), w.engine.object_middle(a))
    assert np.allclose(front(w, a), want / np.linalg.norm(want), atol=1e-5)
    w.ops.set_picked([a])
    settle(app, w)
    assert named(w, "Track To", QCheckBox).isChecked()
    assert named(w, "Target", QComboBox).currentData() == b
    side = named(w, "Track Axis", QComboBox)
    side.setCurrentIndex(side.findText("X"))
    settle(app, w)
    assert np.allclose(front(w, a) @ want, 0, atol=1e-5)
    w.slider.setValue(5)
    settle(app, w)
    named(w, "Key Influence", QToolButton).click()
    settle(app, w)
    assert w.engine.object_constraints(a)["constraints"][0]["keyed"] == ["influence"]
    assert named(w, "Key Influence", QToolButton).isChecked()
    w.slider.setValue(15)
    settle(app, w)
    box = named(w, "Influence", QDoubleSpinBox)
    box.setValue(0.0)
    box.editingFinished.emit()
    settle(app, w)
    at = {f: w.engine._places(f).number(a, {**w.engine.scene.graph["props"][a]["constraints"][0]}, "influence") for f in (5.0, 15.0)}
    assert at == {5.0: 1.0, 15.0: 0.0}
    was = np.array(w.engine.object_attachment(a, 15.0)["matrix"])
    named(w, "Apply", QPushButton).click()
    settle(app, w)
    assert not w.engine.object_constraints(a)["constraints"] and np.allclose(w.engine.object_attachment(a, 15.0)["matrix"], was, atol=1e-6)


def test_a_path_a_trail_and_a_refusal(app, w):
    a, b = two(app, w)
    m = QMenu()
    w.ops.fill_constraints(m, [a])
    assert not item(m, "Follow Path").menu().actions()[0].isEnabled()  # nothing here is a curve
    road = w.engine.curve_new("Road", [[0, 0, 0], [3, 0, 0], [3, 3, 0]])["node"]
    w.engine.activate_object(road)
    w._refresh_scene()
    settle(app, w)
    m = QMenu()
    w.ops.fill_constraints(m, [a])
    assert len(item(m, "Follow Path").menu().actions()) == 1
    item(m, "Follow Path").menu().actions()[0].trigger()
    settle(app, w)
    w.ops.set_picked([a])
    settle(app, w)
    m = QMenu()
    w.ops.fill_constraints(m, [a])
    item(m, "Spring").trigger()
    settle(app, w)
    assert [c["type"] for c in w.engine.object_constraints(a)["constraints"]] == ["follow_path", "spring"]
    named(w, "More", QToolButton).click()
    settle(app, w)
    assert named(w, "Fixed Position", QCheckBox).isVisible()
    said = []
    show, w.notice = w.notice, lambda text, *x, **k: (said.append(text), show(text, *x, **k))[1]
    w.ops.constrain([b], "track_to", b)
    settle(app, w)
    assert any("itself" in s for s in said) and not any("Track To" in s for s in said)
    w.notice = show
    w.ops.fill_constraints(m, [a])
    item(m, "Clear Constraints").trigger()
    settle(app, w)
    assert not w.engine.object_constraints(a)["constraints"]


def test_a_lamp_in_the_lighting_card(app, w):
    a, _ = two(app, w)
    w.engine.add_light("spot", "Key", position=[0, -4, 3])
    p = w.lighting_panel
    p.light_name = "Key"
    p.reload()
    w.send("add_constraint", objects=["light:Key"], type="track_to", target=a)
    settle(app, w)
    p.reload()
    box = [x for x in p.findChildren(PropPanel) if x.accessibleName() == "Constraints"][-1]
    assert any(c.text() == "Track To" and c.isChecked() for c in box.findChildren(QCheckBox))


def test_a_hinge_from_the_menu_is_dragged_by_its_ring(app, w):
    from orrunfx.app.handles_view import Drag

    a, b = two(app, w)
    w.ops.set_picked([a, b])
    settle(app, w)
    m = QMenu()
    w.ops.fill_constraints(m)
    item(m, "Joint", f"To {w.ops._word(b)}", "Hinge").trigger()
    settle(app, w)
    assert w.engine.object_attachment(a)["to"] == b
    w.ops.set_picked([a])
    settle(app, w)
    named(w, "Limits", QCheckBox).click()
    settle(app, w)
    assert named(w, "Upper Limit", QDoubleSpinBox).value() == 90.0
    joint = lambda: w.engine.object_constraints(a)["constraints"][0]["values"]  # noqa: E731
    w._refresh_handles()
    g = next(g for g in w.viewport.handles if getattr(g, "object_joint", False))
    cam, h = w.viewport.camera, w.viewport.height()
    ring = next(s for s in g.shapes(cam, h) if s.part == "value").lines
    eye = cam.eye()
    ray = lambda p: (eye, (p - eye) / np.linalg.norm(p - eye))  # noqa: E731
    at = lambda p: cam.project(p[None], w.viewport.width(), h)[0][0]  # noqa: E731
    drag = Drag(g, "value", cam, h, ray(ring[0]), at(ring[0]))
    args = drag.args(ray(ring[20]), at(ring[20]))
    w._on_handle(g, "value", args, False)
    w._on_handle(g, "value", args, True)
    settle(app, w)
    assert abs(joint()["value"]) == 0.0 or 40 < joint()["value"] < 75
    w._on_handle(g, "value", {"by": 200.0}, True)
    settle(app, w)
    assert joint()["value"] == 90.0
    named(w, "Joint", QComboBox).setCurrentIndex(1)
    settle(app, w)
    assert joint()["moves"] == "slider" and named(w, "Along", QDoubleSpinBox) is not None
