# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D cloth tools on the shelf's Cloth tab: one list of tools (cloth.tools) drives the shelf, and a click on
the cloth in the 3D view becomes a pattern or scene command at the point clicked."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import cloth_view as CV  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.cloth import tools as CT  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, timeout=60):
    wait_until(lambda: not w.pending, timeout, pump=app.processEvents, step=0.005, what="the window never went idle")
    app.processEvents()


@pytest.fixture
def window(app):
    e = Engine()
    e.new_scene("cloth_gate")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1920, 1080)
    w.show()
    w._refresh_scene()
    w.set_workspace("Cloth")
    w.go_to(0)
    w.cancel_cook()
    w.send("describe_pattern", garment="tunic")  # a command brings the unsimulated cloth into the view
    settle(app, w)
    wait_until(w.viewport.cloth, 30, pump=app.processEvents, what="the cloth never showed in the 3D view")
    w.viewport.set_view("front")
    w.viewport.frame_all()
    app.processEvents()
    yield w
    w.close()


def garment(w):
    return w.engine.scene.garments[0]


def click_vertex(app, w, v: int) -> None:
    """Click the 3D view where cloth point ``v`` of the tunic shows (a hair inside its panel)."""
    vp = w.viewport
    gm = CV.garment_mesh(garment(w))
    tri = int(np.flatnonzero((gm.triangles == v).any(1))[0])
    target = gm.positions[gm.triangles[tri]].mean(0) * 0.25 + gm.positions[v] * 0.75
    xy, _ = vp.camera.project(target[None], vp.width(), vp.height())
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(int(round(xy[0][0])), int(round(xy[0][1]))))
    settle(app, w)


def test_the_cloth_tab_lists_every_cloth_tool_once_favourites_first(window):
    order = window.shelf.order("Cloth")
    assert sorted(order) == sorted(CT.TOOL_KEYS)
    pinned = [t.key for t in CT.CLOTH_TOOLS if t.pinned]
    assert order[: len(pinned)] == pinned
    assert set(order) <= set(window.stage.tool_buttons) and window.SHELF_TAB["Cloth"] == "Cloth"


def test_a_tool_shows_only_its_own_settings_in_properties(app, window):
    from PySide6.QtWidgets import QAbstractButton, QLabel

    w = window

    def labels():  # what Properties shows now (panels being replaced are already scheduled for deletion)
        app.processEvents()
        from PySide6.QtCore import QCoreApplication, QEvent

        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        kids = w.params.findChildren(QLabel) + w.params.findChildren(QAbstractButton)
        return [k.text() for k in kids]

    w.set_cloth_tool("cloth_fold")
    assert w.viewport.tool == "cloth" and w.cloth_tool == "cloth_fold"
    assert "Tool: Fold Line" in str(labels()) and "Fold angle" in labels() and "Stiffness" not in labels()
    w.set_cloth_tool("cloth_tack")  # no settings: says so in one line
    assert "Tack has no settings yet." in labels() and "Fold angle" not in labels()
    w.set_tool("select")
    assert w.cloth_tool is None and w.viewport.tool == "select"
    assert not any(t.startswith("Tool:") for t in labels())


def test_tool_settings_are_kept_per_tool(window):
    w = window
    w.set_cloth_tool("cloth_fold")
    w._edit("__tool__:cloth_fold", "angle", None, 120.0)
    w.set_cloth_tool("cloth_pin")
    w._edit("__tool__:cloth_pin", "stiffness", None, 500.0)
    assert w.cloth_settings["cloth_fold"]["angle"] == 120.0 and w.cloth_settings["cloth_pin"]["stiffness"] == 500.0


def test_seam_rip_pin_tack_and_fold_by_clicking_the_cloth(app, window):
    w = window
    gm = CV.garment_mesh(garment(w))
    side = gm.panel_edges[0][1]  # front edge 1: the side seam (seam 2)
    n_seams = len(garment(w).seams)
    w.set_cloth_tool("cloth_rip")
    click_vertex(app, w, side[len(side) // 2])
    assert len(garment(w).seams) == n_seams - 1
    assert {f.panel for f in garment(w).frays} == {"front", "back"}  # both ripped edges keep loose threads
    w.undo()
    settle(app, w)
    assert len(garment(w).seams) == n_seams and not garment(w).frays  # Ctrl+Z sews it again
    w.set_cloth_tool("cloth_pin")
    click_vertex(app, w, side[3])
    pins = [a for a in w.engine.scene.attachments if a.object == "tunic"]
    assert pins and pins[-1].where.startswith("front:")  # on the edge: the edge's point
    mid = np.flatnonzero(gm.vertex_panel == 0)
    click_vertex(app, w, int(mid[len(mid) // 2]))
    pins = [a for a in w.engine.scene.attachments if a.object == "tunic"]
    assert pins[-1].where.startswith("front@")  # anywhere inside the panel: the point itself
    hem = gm.panel_edges[0][0]
    w.set_cloth_tool("cloth_tack")
    click_vertex(app, w, hem[2])
    assert not garment(w).tacks and w.viewport.cloth_mark is not None  # the first click only marks
    assert len(w.viewport.cloth_preview()) == 6  # a cross on it
    click_vertex(app, w, hem[-3])
    assert w.viewport.cloth_mark is None
    (t,) = garment(w).tacks
    assert t.a.startswith("front:") and t.b.startswith("front:") and t.a != t.b
    w.set_cloth_tool("cloth_fold")
    w._edit("__tool__:cloth_fold", "angle", None, 150.0)
    w._edit("__tool__:cloth_fold", "end_angle", None, 30.0)
    click_vertex(app, w, int(mid[len(mid) // 3]))
    click_vertex(app, w, int(mid[2 * len(mid) // 3]))
    (fold,) = garment(w).panels[0].folds
    assert fold[4:] == pytest.approx((150.0, 30.0))  # a fold that opens out along its length


def drag_mouse(app, w, pts, steps=6):
    """Press on the first 3D point, move through the rest, release (screen points from the camera)."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    vp = w.viewport
    xy, _ = vp.camera.project(np.asarray(pts, float), vp.width(), vp.height())
    q = [QPointF(float(x), float(y)) for x, y in xy]

    def send(kind, at, buttons):
        ev = QMouseEvent(kind, at, vp.mapToGlobal(at), Qt.LeftButton, buttons, Qt.NoModifier)
        QApplication.sendEvent(vp, ev)

    send(QMouseEvent.MouseButtonPress, q[0], Qt.LeftButton)
    for a, b in zip(q, q[1:], strict=False):
        for k in range(1, steps + 1):
            send(QMouseEvent.MouseMove, a + (b - a) * (k / steps), Qt.LeftButton)
            time.sleep(0.01)
    send(QMouseEvent.MouseButtonRelease, q[-1], Qt.NoButton)
    settle(app, w)


def test_pinch_stroke_and_drag(app, window):
    w = window
    gm = CV.garment_mesh(garment(w))
    mid = np.flatnonzero(gm.vertex_panel == 0)
    n_tacks = len(garment(w).tacks)
    w.set_cloth_tool("cloth_pinch")
    assert w.viewport.cloth_kind == "stroke"
    a, b = gm.positions[mid[len(mid) // 3]], gm.positions[mid[2 * len(mid) // 3]]
    drag_mouse(app, w, [a, b])
    added = garment(w).tacks[n_tacks:]
    assert len(added) >= 1 and all("@" in t.a and "@" in t.b for t in added)  # caught point to point
    w.undo()
    settle(app, w)
    assert len(garment(w).tacks) == n_tacks  # the whole stroke is one undo step
    w.set_cloth_tool("cloth_drag")
    assert w.viewport.cloth_kind == "drag"
    p0 = gm.positions[mid[len(mid) // 2]]
    drag_mouse(app, w, [p0, p0 + [0.0, 0.0, 0.15]])
    (dr,) = [a for a in w.engine.scene.attachments if a.path]
    assert dr.object == "tunic" and len(dr.path) >= 2
    assert dr.path[-1][3] - dr.path[0][3] > 0.05  # pulled up


def test_locate_finds_the_panel_point_and_the_seam_under_a_hit():
    from orrunfx.cloth.pattern import build_garment

    e = Engine()
    e.new_scene("cloth_gate")
    g = e.scene.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    v = gm.panel_edges[0][1][4]
    tri = int(np.flatnonzero((gm.triangles == v).any(1))[0])
    bary = (gm.triangles[tri] == v).astype(float)  # exactly on the point
    loc = CT.locate(g, gm, tri, bary)
    assert loc["panel"] == "front" and loc["edge_distance"] == pytest.approx(0.0, abs=1e-9)
    assert loc["seam"] == 2 and loc["where"] == f"front:1:{loc['k']}"
    assert loc["uv"] == pytest.approx(list(gm.rest[v]))


def test_cloth_tool_keys_are_the_keymap_rows_and_live_only_in_cloth(app, window):
    from orrunfx.app import keymap as KM

    rows = {k.keys for k in KM.KEYMAP if k.context == "viewport.cloth" and k.action.endswith(("Tool", "Brush"))}
    assert rows == {t.shortcut for t in CT.CLOTH_TOOLS if t.shortcut}  # one list: the tools' own shortcuts
    w = window
    w.set_tool("select")
    w.viewport.setFocus()
    QTest.keyClick(w.viewport, Qt.Key_P)
    assert w.cloth_tool == "cloth_pin"  # the Cloth workspace: P picks Pin
    QTest.keyClick(w.viewport, Qt.Key_C)
    assert w.cloth_tool == "cloth_pinch" and w.viewport.cloth_kind == "stroke"
    w.set_tool("select")
    w.set_workspace("Layout")
    QTest.keyClick(w.viewport, Qt.Key_P)
    assert w.cloth_tool is None  # elsewhere the letters stay free


def test_pins_and_tacks_show_on_the_flat_pattern(app, window):
    w = window
    w.send("add_tack", garment="tunic", a="front@0.2,0.3", b="front@0.4,0.3")
    w.send("attach", object="tunic", where="back@0.3,0.2")
    settle(app, w)
    w.pattern.update()
    app.processEvents()
    pts = w.pattern.pattern_points(garment(w))
    (a, b), = pts["tacks"]
    assert abs((b - a)[0] - 0.2) < 0.03 and abs((b - a)[1]) < 0.03  # the two tacked points, 20 cm apart
    assert len(pts["pins"]) == 1 and not pts["pins"][0][1]
    w.pattern.grab()  # draws without raising


def test_size_picker_adds_and_switches_sizes(app, window):
    w = window
    assert w.pattern_size.currentText() == "One size"
    w.pattern_size.setCurrentText(w.SIZE_UP)
    w._set_pattern_size()
    settle(app, w)
    w._refresh_pattern()
    g = garment(w)
    assert g.sizes == ["M", "L"] and g.size == "L" and w.pattern_size.currentText() == "L"
    w.pattern_size.setCurrentText("M")
    w._set_pattern_size()
    settle(app, w)
    assert garment(w).size == "M"


def test_hardware_tool_puts_a_field_piece_on_the_cloth(app, window):
    pytest.importorskip("splatchar")
    from PySide6.QtWidgets import QComboBox

    w = window
    w.send("create_node", type="field_box", name="plate",
           params={"size": [0.05, 0.004, 0.04], "center": [0, 0, 1.0], "corner_radius": 0.002})
    w.send("create_node", type="field_material", name="badge", params={"material": "aluminium"})
    w.send("connect", source="plate", output="field", target="badge", input="field")
    settle(app, w)
    w.set_cloth_tool("cloth_hardware")
    box = w.params.findChild(QComboBox, "tool_choice_node")
    assert box is not None and "badge" in [box.itemText(i) for i in range(box.count())]
    box.setCurrentText("badge")
    assert w.cloth_settings["cloth_hardware"]["node"] == "badge"
    assert w.cloth_settings["cloth_hardware"]["attach"] == "back"
    gm = CV.garment_mesh(garment(w))
    mid = np.flatnonzero(gm.vertex_panel == 0)
    click_vertex(app, w, int(mid[len(mid) // 2]))
    hw = [o for o in w.engine.scene.object_names() if o.startswith("badge_")]
    assert hw and any(a.target == hw[0] for a in w.engine.scene.attachments)


def test_auto_sew_and_trace_buttons(app, window, tmp_path, monkeypatch):
    """C4: Auto sew sews the tunic again after its seams are gone; Trace makes panels from a picture."""
    from PySide6.QtGui import QColor, QImage, QPainter

    w = window
    n = len(garment(w).seams)
    for i in range(n - 1, -1, -1):
        w.send("remove_seam", garment="tunic", index=i)
    settle(app, w)
    w.pattern_autosew.click()
    settle(app, w)
    assert len(garment(w).seams) == n and "Sewed" in w.notice_label.text()
    img = QImage(400, 200, QImage.Format_RGB32)
    img.fill(QColor(250, 250, 250))
    p = QPainter(img)
    p.fillRect(40, 40, 120, 120, QColor(30, 30, 30))
    p.end()
    img.save(str(tmp_path / "piece.png"))
    import orrunfx.app.main_window as MW

    asked = []
    monkeypatch.setattr(MW.QFileDialog, "getOpenFileName", lambda *a, **k: (asked.append("file"), (str(tmp_path / "piece.png"), ""))[1])
    monkeypatch.setattr(MW.QInputDialog, "getDouble", lambda *a, **k: (asked.append("width"), (1.0, True))[1])
    w.pattern_trace.click()  # the button asks for the picture and its width
    settle(app, w)
    assert asked == ["file", "width"]
    assert [p.name for p in garment(w).panels][-1] == "traced1"
    assert "Traced 1 panels" in w.notice_label.text()


def test_pattern_bar_never_cuts_its_fields():
    """At 1366 px the pattern bar cut Size and Fabric to a few letters (after C4 added two buttons): its buttons
    drop to a second row when the fields would not fit, and come back when there is room."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])  # kept alive for the window
    w = MainWindow(end_frame=4)
    bar = w.pattern_bar
    bar.resize(400, 60)
    bar.reflow()  # a hidden dock gets no resize events
    assert bar.two_rows
    bar.resize(bar.needed() + 20, 60)
    bar.reflow()
    assert not bar.two_rows
    bar.resize(bar.needed() - 20, 60)
    bar.reflow()
    assert bar.two_rows and bar.rows[1].count() == len(bar.actions) + 1  # the buttons and a stretch
    assert bar.split == 0
    bar.resize(300, 90)  # narrower than the fields at their smallest: the last ones wrap, none is cut
    bar.reflow()
    assert bar.split > 0 and bar.field_rows[1].count() == bar.split + 1
    first = bar.fields[: len(bar.fields) - bar.split]
    assert sum(f.minimumSizeHint().width() for f in first) + 4 * (len(first) - 1) + 16 <= 300 or len(first) == 1
    bar.resize(bar.needed() + 20, 60)
    bar.reflow()
    assert bar.split == 0 and not bar.two_rows
    w.close()


def test_material_views_show_a_fabric_in_the_colour_it_renders_in(window):
    from orrunfx.core.cloth_view import shade_rgb
    from orrunfx.look import LIBRARY

    v, was = window.viewport, window.viewport.shading
    try:
        v.shading = "solid"
        assert v.fabric_rgb("wool") == shade_rgb("wool")
        v.shading = "lit"
        assert np.allclose(np.power(v.fabric_rgb("wool"), 2.2), LIBRARY["wool"].base_color)
        assert np.allclose(np.power(v.fabric_rgb("mail"), 2.2), LIBRARY["steel"].base_color)
    finally:
        v.shading = was
