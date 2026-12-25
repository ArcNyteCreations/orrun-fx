# SPDX-License-Identifier: GPL-3.0-or-later
"""Values typed while the app works all land, and the field says that they wait (judges, 2026-12-24: numbers and clicks
vanished under load without a sign)."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def w(app):
    w = MainWindow(layout="stage")
    w.resize(1920, 1080)
    w.show()
    w.set_shading("solid")
    rest(app, w)
    yield w
    w.ops.cancel()
    w.close()


def rest(app, w):
    calm = [0]

    def still():
        calm[0] = calm[0] + 1 if w.pending == 0 and w.geo_jobs.idle else 0
        return calm[0] > 5

    wait_until(still, 120, pump=app.processEvents, what="the window at rest")


def slow(w, seconds, *commands):
    """Every one of ``commands`` takes this long in the worker."""
    for name in commands:
        real = getattr(w.engine, name)
        setattr(w.engine, name, lambda *a, real=real, **k: (time.sleep(seconds), real(*a, **k))[1])


def field(w, name):
    return next(f for f in w._fields(w._params_scroll.widget()) if f.accessibleName() == name and f.isVisible())


def type_into(app, w, name, text, turns=2):
    f = field(w, name)
    QTest.mouseDClick(f.lineEdit(), Qt.MouseButton.LeftButton)
    for _ in range(turns):
        app.processEvents()
    for ch in text:  # the keys go where the keyboard is, as a person's do
        QTest.keyClick(QApplication.focusWidget() or w, ch)
        app.processEvents()
        time.sleep(0.02)
    QTest.keyClick(QApplication.focusWidget() or w, Qt.Key.Key_Return)
    for _ in range(turns):
        app.processEvents()


def test_twenty_values_typed_during_slow_work_all_land(app, w):
    w.add_shape("field_box")
    rest(app, w)
    key = w.ops.current()[0]
    slow(w, 0.25, "place_object")
    want = {}
    for n in range(20):
        what, i = (("location", 0), ("location", 1), ("location", 2), ("rotation", 0), ("rotation", 2))[n % 5]
        v = round(0.1 * (n + 1), 2) if what == "location" else float(3 * n + 1)
        type_into(app, w, f"{what} {'XYZ'[i]}", f"{v:g}")
        want[(what, i)] = v
        assert field(w, f"{what} {'XYZ'[i]}").value() == pytest.approx(v), (n, what, i)
    rest(app, w)
    at = w.engine.object_place(key)
    for (what, i), v in want.items():
        assert np.isclose(at[what][i], v, atol=1e-4), (what, i, at[what], v)


def test_the_status_never_says_ready_while_work_runs(app, w, monkeypatch):
    assert w.stage.status_text == "Ready", "nothing to simulate: there is nothing to cook"
    w.add_shape("field_box")
    rest(app, w)
    slow(w, 1.5, "place_object")
    said = set()
    w.send("place_object", object=w.ops.current()[0], location=[1.0, 0.0, 0.5])
    while w.pending:
        app.processEvents()
        if w.pending:
            said.add(w.stage.status_text)
        time.sleep(0.02)
    assert said and not any("Ready" in s or "Not simulated" in s for s in said), said
    go = [False]

    def work():
        while not go[0]:
            time.sleep(0.02)

    monkeypatch.setattr(w.geo_jobs, "sync", False)  # the shapes are drawn on their own thread, as in the app
    w.geo_jobs.submit("a slow shape", work, lambda _r: None)
    w._stage_sync()
    says = w.stage.status_text
    go[0] = True
    assert says == "Drawing the shapes…"
    wait_until(lambda: w.stage.status_text == "Ready", 60, pump=app.processEvents, what="Ready once all of it is drawn")


def test_a_whole_number_stays_whole_while_the_last_one_is_on_its_way(app, w):
    slow(w, 0.3, "set_settings")
    for v in (8.0, 9.0, 9.0):
        w._edit("__settings__", "rigid_substeps", None, v)
        w._sent[("__settings__", "rigid_substeps", None)] = v
    rest(app, w)
    assert w.engine.scene.settings.rigid_substeps == 9 and isinstance(w.engine.scene.settings.rigid_substeps, int)


def test_the_settings_follow_again_after_return_and_when_the_object_goes(app, w):
    w.add_shape("field_box")
    rest(app, w)
    key = w.ops.current()[0]
    type_into(app, w, "location X", "1.5")
    rest(app, w)
    w.send("place_object", object=key, location=[2.5, 0.0, 0.5])
    rest(app, w)
    assert field(w, "location X").value() == pytest.approx(2.5)
    f = field(w, "location X")
    QTest.mouseDClick(f.lineEdit(), Qt.MouseButton.LeftButton)
    QTest.keyClick(QApplication.focusWidget() or w, "7")
    w.send("remove_object", object=key)
    rest(app, w)
    assert not [x for x in w._fields(w._params_scroll.widget()) if x.accessibleName() == "location X"]
