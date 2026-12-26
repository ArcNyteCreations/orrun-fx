# SPDX-License-Identifier: GPL-3.0-or-later
"""The breathing window (docs/RIG_MODE.md): every slider, switch and button, by click."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("breath"), look=False)[0]


@pytest.fixture
def h(app, package):
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far", output="mesh")
    win = MainWindow(engine=e, end_frame=240)
    win.autocook_btn.setChecked(False)
    win.show()
    win._refresh_scene()
    win._scene_changed = lambda *_a: None  # the window is tested here, not the character's simulation
    win.select("Ann")
    win.show_breath()
    yield win.breath_window
    win.cancel_cook()
    win.close()


def test_breathing_by_click(h, app):
    e, w = h.win.engine, h.win
    now = lambda f=None: e.breathing_at("Ann", float(w.slider.value()) if f is None else f)  # noqa: E731

    def click(name, cond):
        b = h.findChild(QPushButton, f"breath_{name}") or h.findChild(QCheckBox, f"breath_{name}")
        assert b is not None and b.isEnabled(), name
        QTest.mouseClick(b, Qt.MouseButton.LeftButton, pos=b.rect().center() if isinstance(b, QPushButton) else b.rect().topLeft() + b.rect().center() * 0.05 + b.rect().bottomLeft() * 0.5)
        settle(cond)

    def settle(cond):
        wait_until(lambda: not w.busy and cond(), 30, pump=app.processEvents)
        app.processEvents()

    assert not now()["on"] and len(h.lungs.v) == 0
    click("on", lambda: now()["on"])
    assert now()["word"] == "Calm" and len(h.lungs.v) and "14" in h.says.text()
    click("winded", lambda: now()["word"] == "Winded")
    assert h.sliders["effort"].value() == 75

    # a keyed effort changes through the shot
    click("key_effort", lambda: now()["keyed"].get("effort") == [0.0])
    w.slider.setValue(120)
    app.processEvents()
    h.sliders["effort"].setValue(25)
    settle(lambda: len(now()["keyed"]["effort"]) == 2)
    assert now(0)["effort"] == pytest.approx(0.75) and now(120)["effort"] == pytest.approx(0.25) and 0.3 < now(60)["effort"] < 0.7

    for k, v, want in (("speed", 200, 2.0), ("depth", 150, 1.5), ("chest", -50, -0.5), ("uneven", 10, 0.1), ("body", 200, 2.0), ("face", 50, 0.5)):
        h.sliders[k].setValue(v)
        settle(lambda k=k, want=want: now()["settings"][k] == pytest.approx(want))
    click("usual", lambda: now()["settings"]["speed"] == 1.0)
    assert now()["settings"]["body"] == 1.0 and len(now()["keyed"]["effort"]) == 2

    # hold, make it end here, sigh, take off
    click("hold", lambda: now()["settings"]["holds"] == [[120.0, 192.0, "full"]])
    w.slider.setValue(150)
    app.processEvents()
    click("until", lambda: now()["settings"]["holds"] == [[120.0, 150.0, "full"]])
    a, b = now(125)["litres"], now(148)["litres"]
    assert a == pytest.approx(b, abs=1e-3) and a > 0.4
    click("take_off", lambda: now()["settings"]["holds"] == [])
    click("sigh", lambda: now()["settings"]["sighs"] == [150.0])
    click("take_off", lambda: now()["settings"]["sighs"] == [])
    click("hold_empty", lambda: now()["settings"]["holds"][0][2] == "empty")

    click("running", lambda: now()["settings"]["running"])
    h.sliders["tiring"].setValue(100)
    settle(lambda: now()["settings"]["tiring"] == pytest.approx(20.0))
    click("hands", lambda: now()["settings"]["hands"])
    click("on", lambda: not now()["on"])
    assert now()["settings"]["holds"]  # what was set up is kept for when it goes on again
    w.undo()
    settle(lambda: now()["on"])
    assert h.on.isChecked()
