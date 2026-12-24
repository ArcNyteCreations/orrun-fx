# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate > Ground Fissure from This Frame."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.destruction import fissure  # noqa: E402


def test_the_menu_makes_a_crack_that_starts_on_the_frame_on_screen():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=48)
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        w.send("create_object", kind="breakable", name="street", position=[0, 0, -0.2], half_extents=[2, 3, 0.2])
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        w.select("street")
        w.slider.setValue(17)
        w.act_fissure.trigger()
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        (b,) = w.engine.scene.breakables
        f = fissure.parse(b.fissure)
        assert b.name == "street" and f.start == w.slider.value()
        assert f.path[0] == pytest.approx((0, -2.1, 0), abs=1e-3) and f.path[-1] == pytest.approx((0, 2.1, 0), abs=1e-3)
    finally:
        w.close()
