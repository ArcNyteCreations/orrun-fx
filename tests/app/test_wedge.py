# SPDX-License-Identifier: GPL-3.0-or-later
"""One-click wedging: several values of one field, cooked and captured, then the original value comes back."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import wedge as WG  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents)


def test_values_between():
    assert WG.values_between(0, 1, 3) == [0.0, 0.5, 1.0]
    assert WG.values_between(1, 3, 5, integer=True) == [1, 2, 3]


def test_contact_sheet_labels_each_value(app):
    img = QImage(200, 100, QImage.Format_RGB32)
    img.fill(0x336699)
    sheet = WG.contact_sheet("box.mass", [(1.0, img), (2.0, img), (3.0, img)])
    assert sheet.width() == 10 + 3 * (WG.TILE_W + 10)
    assert sheet.height() > WG.TILE_W // 2


@pytest.mark.usefixtures("undrawn_water")
def test_wedge_cooks_each_value_and_restores_the_original(app, tmp_path):
    w = MainWindow(end_frame=12)
    w.resize(1200, 800)
    w.show()
    try:
        w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
        wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
        name = w.engine.scene.rigid_boxes[0].name
        before = w.engine.get_object(name)["density"]
        done = []
        run = w.wedge(name, "density", None, [before * 0.5, before * 2.0], frame=3, folder=str(tmp_path), show=False)
        run.finished.connect(done.append)
        wait(app, lambda: done and not w.busy)
        assert done[0].endswith(".png") and os.path.getsize(done[0]) > 1000
        assert len(run.plan.shots) == 2
        assert w.engine.get_object(name)["density"] == pytest.approx(before)
        assert w.wedge_run is None
    finally:
        w.close()


@pytest.mark.usefixtures("undrawn_water")
def test_escape_stops_a_wedge_and_restores(app, tmp_path):
    w = MainWindow(end_frame=12)
    w.show()
    try:
        w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
        wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
        name = w.engine.scene.rigid_boxes[0].name
        before = w.engine.get_object(name)["density"]
        done = []
        run = w.wedge(name, "density", None, [1.0, 2.0, 3.0], frame=6, folder=str(tmp_path), show=False)
        run.finished.connect(done.append)
        w.escape()
        wait(app, lambda: done and not w.busy)
        assert done == [""] and w.engine.get_object(name)["density"] == pytest.approx(before)
    finally:
        w.close()
