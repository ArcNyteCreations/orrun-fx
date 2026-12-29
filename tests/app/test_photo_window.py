# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Camera Match in the real window, with real clicks: points in the photo and on the land, solve, trace by colour, lay on the land,
undo, lines, and what it says when something is missing (docs/PHOTO.md)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx_photo_scene import BOX, SPOT, TRUE, hills, shoot  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.photo import land as L  # noqa: E402
from orrunfx.terrain.images import write_png  # noqa: E402

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    img, at, hit = shoot()
    return str(write_png(tmp_path_factory.mktemp("photo") / "hills.png", img)), at, hit


def settle(app, w):
    for _ in range(3):  # a command's answer may start a picture, and a picture's end nothing more
        wait_until(lambda: not w.pending and not w.photo_window.busy, 240.0, pump=app.processEvents)
        app.processEvents()


@pytest.fixture
def win(app, shot, monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_PHOTO_MODELS", str(tmp_path / "none"))
    monkeypatch.setattr(Engine, "_photo_land", lambda self, needed=False: (L.Land(hills, BOX), "hills"))
    w = MainWindow(layout="stage")
    w.resize(1200, 700)
    w.show()
    w.act_match_photo.trigger()
    pw = w.photo_window
    pw.resize(1400, 800)
    pw.open_photo(shot[0])
    settle(app, w)
    e = w.engine
    e.aim_camera(e.photo_info()["camera"], (TRUE.eye + [4, -3, 1]).tolist(), (TRUE.eye + 50 * TRUE.turn[2]).tolist(), TRUE.fov() * 1.1)
    pw.reload()
    settle(app, w)
    yield w
    w.close()


def click(app, w, sheet, x, y, button=LEFT, mod=Qt.KeyboardModifier.NoModifier):
    QTest.mouseClick(sheet, button, mod, sheet.to_screen(x, y).toPoint())
    settle(app, w)


def drag(app, w, sheet, a, b):
    a, b = sheet.to_screen(*a).toPoint(), sheet.to_screen(*b).toPoint()
    QTest.mousePress(sheet, LEFT, pos=a)
    QTest.mouseMove(sheet, (a + b) / 2)
    QTest.mouseMove(sheet, b)
    QTest.mouseRelease(sheet, LEFT, pos=b)
    settle(app, w)


def test_pairs_find_the_camera(app, win, shot):
    pw, e, at = win.photo_window, win.engine, shot[1]
    pw.tools["point"].click()
    for x, y in ((60, 200), (430, 210), (240, 280), (150, 150), (330, 170), (400, 290)):
        click(app, win, pw.sheet, x, y)
        p = at[int(y), int(x)]
        q, z = e._photo_view(pw.photo, pw.data()).project([p])
        assert z[0] > 0
        click(app, win, pw.land, *q[0])
    pts = e.photo_info()["points"]
    assert len(pts) == 6 and pw.known.count() == 6
    off = [np.linalg.norm(np.subtract(p["at"], at[int(p["px"][1]), int(p["px"][0])])) for p in pts]
    assert np.median(off) < 3.0  # clicked to a screen pixel, looked at slantwise
    pw.solve_btn.click()
    settle(app, win)
    assert "Camera found" in pw.said.text()
    assert np.linalg.norm(np.subtract(e.photo_info()["at"]["eye"], TRUE.eye)) < 4.0
    win.act_undo.trigger()  # the solve is one step
    settle(app, win)
    assert len(e.photo_info()["points"]) == 6
    # move one, take one away
    x, y = e.photo_info()["points"][0]["px"]
    drag(app, win, pw.sheet, (x, y), (x + 40, y + 30))
    assert np.allclose(e.photo_info()["points"][0]["px"], [x + 40, y + 30], atol=1.5)
    click(app, win, pw.sheet, x + 40, y + 30, RIGHT)
    assert len(e.photo_info()["points"]) == 5
    pw.known.setCurrentRow(1)
    pw.weight.setValue(0.5)
    settle(app, win)
    assert [p["weight"] for p in e.photo_info()["points"]] == [1.0, 0.5, 1.0, 1.0, 1.0] and pw.weight.value() == 0.5
    pw.known.setCurrentRow(0)
    assert pw.weight.value() == 1.0
    pw.findChild(type(pw.solve_btn), "photoForget").click()
    settle(app, win)
    assert len(e.photo_info()["points"]) == 4


def test_trace_by_colour_and_lay_on_the_land(app, win):
    pw, e = win.photo_window, win.engine
    e.aim_camera(e.photo_info()["camera"], TRUE.eye.tolist(), (TRUE.eye + 50 * TRUE.turn[2]).tolist(), TRUE.fov(), roll=1.5)
    pw.tabs.setCurrentIndex(1)
    q, _z = TRUE.project([[*SPOT, float(hills(*SPOT))]])
    click(app, win, pw.sheet, *q[0])
    assert "Name" in pw.said.text() and not e.photo_info()["outlines"]
    pw.ways["colour"].click()
    pw.outline_name.setText("Patch")
    click(app, win, pw.sheet, *q[0])
    assert [o["name"] for o in e.photo_info()["outlines"]] == ["Patch"] and pw.outlines.count() == 1
    assert pw.sheet.clicks and pw.sheet.rings
    pw.findChild(type(pw.paint_btn), "photoClicksOver").click()
    pw.ways["colour"].click()  # a redraw doesn't bring them back
    assert not pw.sheet.clicks
    click(app, win, pw.sheet, *q[0])
    assert len(pw.sheet.clicks) == 1 == len(pw.data()["outlines"][0]["how"]["clicks"])
    first = pw.photo  # a trace belongs to the photo it was begun on
    pw.trace_again()
    pw.photo = ""
    pw.show_photo(first)
    settle(app, win)
    assert [o["name"] for o in e.photo_info()["outlines"]] == ["Patch"]
    pw.pick_outline("Patch")
    pw.paint_btn.click()
    settle(app, win)
    assert "painted on the map Patch" in pw.said.text()
    marks = e.scene.graph["nodes"]
    assert any("Patch" in str(n["params"]) for n in marks.values())
    pw.findChild(type(pw.paint_btn), "photoRemoveOutline").click()
    settle(app, win)
    assert not e.photo_info()["outlines"] and pw.outlines.count() == 0
    win.act_undo.trigger()
    settle(app, win)
    assert pw.outlines.count() == 1


def test_one_outline_is_left_out_of_another(app, win, shot):
    pw, e = win.photo_window, win.engine
    q, _z = TRUE.project([[*SPOT, float(hills(*SPOT))]])
    x = float(q[0, 0]) + 8  # the patch's right part
    e.photo_outline("Bushes", rings=[[[x, 100], [470, 100], [470, 310], [x, 310]]])
    pw.reload()
    pw.tabs.setCurrentIndex(1)
    pw.new_outline()
    pw.ways["colour"].click()
    pw.outline_name.setText("Patch")
    click(app, win, pw.sheet, *q[0])
    whole = e.photo_info()["outlines"][-1]
    assert [a.text() for a in pw.cut_btn.menu().actions()] == ["Bushes"] and "without" not in whole["how"]
    pw.cut_btn.menu().actions()[0].trigger()
    settle(app, win)
    made = {o["name"]: o for o in pw.data()["outlines"]}
    assert "Bushes" in pw.cut_btn.text()
    assert made["Patch"]["how"]["without"] == ["Bushes"]
    assert max(p[0] for r in made["Patch"]["rings"] for p in r) < x + 1.5
    pw.cut_btn.menu().actions()[0].trigger()
    settle(app, win)
    assert max(p[0] for r in pw.data()["outlines"][-1]["rings"] for p in r) > x + 5


def test_a_photo_that_cannot_be_shown_comes_back(app, win):
    pw, e = win.photo_window, win.engine
    assert pw.land._image is not None
    was = e._photo_view
    e._photo_view = lambda *a: (_ for _ in ()).throw(ValueError("no"))
    pw.reload()
    assert pw.land._image is None and pw.land.message == "no"
    e._photo_view = was
    pw.reload()
    settle(app, win)
    assert pw.land._image is not None


def test_lines_length_and_what_it_says(app, win):
    pw, e = win.photo_window, win.engine
    pw.tools["x"].click()
    drag(app, win, pw.sheet, (50, 60), (200, 80))
    pw.tools["z"].click()
    drag(app, win, pw.sheet, (300, 200), (305, 100))
    assert [k["axis"] for k in e.photo_info()["lines"]] == ["x", "z"]
    pw.tools["origin"].click()
    click(app, win, pw.sheet, 220, 170)
    assert np.allclose(e.photo_info()["origin"], [220, 170], atol=1.5)
    pw.tools["length"].click()
    pw.metres.setValue(2.5)
    drag(app, win, pw.sheet, (220, 170), (260, 172))
    assert e.photo_info()["length"]["metres"] == 2.5
    pw.findChild(type(pw.solve_btn), "photoClear").click()
    settle(app, win)
    info = e.photo_info()
    assert not info["lines"] and not info["origin"] and not info["length"]
    pw.solve_btn.click()
    settle(app, win)
    assert "pair 4 points" in pw.said.text()  # why not, in the window
    pw.tools["point"].click()
    pw.view_btn.click()
    spot = win.viewport.on_spot
    assert spot is not None
    spot(np.array([1.0, 2.0, 3.0]), "box")
    assert win.viewport.on_spot is None and pw.pending_at == [1.0, 2.0, 3.0]
    assert "in the photo" in pw.prompt.text()
    pw.tools["look"].click()
    assert pw.pending_at is None
    before = pw.sheet.to_photo(QPoint(100, 100))
    drag(app, win, pw.sheet, (100, 100), (160, 130))
    assert pw.sheet.to_photo(QPoint(100, 100)) != before and np.allclose(pw.sheet.middle, pw.land.middle)
    assert not pw.models_btn.isHidden()  # the models aren't installed here
    win.new_scene() if hasattr(win, "new_scene") else win.send("new_scene")
    settle(app, win)
    assert not pw.photo and not pw.solve_btn.isEnabled()
