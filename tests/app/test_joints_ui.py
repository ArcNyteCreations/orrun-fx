# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate > Join to Nearest Solid, and the Joints section of a solid's Lens."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton  # noqa: E402

from orrunfx.app.main_window import JOINT_OWNER, MainWindow, PropPanel  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


def test_join_from_the_menu_then_set_it_in_the_lens():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=48)

    def settle():
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)

    def panel():
        return [p for p in w.findChildren(PropPanel) if any(b.text() == "Remove joint" for b in p.findChildren(QPushButton))]

    try:
        w.show()
        w.autocook_btn.setChecked(False)
        for name, x in (("door", 0.0), ("frame", 0.2)):
            w.send("create_object", kind="rigid_box", name=name, position=[x, 0, 1], half_extents=[0.1] * 3)
        settle()
        w.select("door")
        w.act_join.trigger()
        settle()
        (j,) = w.engine.scene.joints
        assert (j.a, j.b, j.kind) == ("door", "frame", "fixed")
        w._edit(JOINT_OWNER + j.name, "kind", None, "hinge")
        settle()
        w._edit(JOINT_OWNER + j.name, "limited", None, True)
        settle()
        w._edit(JOINT_OWNER + j.name, "upper", None, 45.0)
        settle()
        (j,) = w.engine.scene.joints
        assert j.kind == "hinge" and j.limited and j.upper == 45.0
        w.select("door")
        app.processEvents()
        (p, *_) = panel()
        assert len(p.findChildren(QCheckBox)) >= 3
        next(b for b in p.findChildren(QPushButton) if b.text() == "Remove joint").click()
        settle()
        assert not w.engine.scene.joints
    finally:
        w.close()


def test_a_modeled_solid_is_set_in_the_lens_too():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=48)
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        points = [[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]]
        w.send("create_object", kind="breakable", name="rock", shape="mesh", points=points,
               triangles=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], pieces=3)
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        w.select("rock")
        w._edit("rock", "asleep", None, "on")
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        w._edit("rock", "bounce", None, 0.5)
        wait_until(lambda: not w.busy, 60, pump=app.processEvents)
        got = w.engine.get_object("rock")
        assert got["asleep"] is True and got["bounce"] == 0.5
    finally:
        w.close()
