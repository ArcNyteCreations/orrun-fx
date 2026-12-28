# SPDX-License-Identifier: GPL-3.0-or-later
"""Posing a person whose joint limits are still being worked out: nothing reaches the one posed before, and what was asked for
happens when they are ready (app/main_window.py limits_ready, when_posable)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


def test_the_next_person_is_waited_for_and_the_last_one_left_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    for name in ("Ann", "Bob"):
        w.send("new_character", name=name)
    wait_until(lambda: not (w.pending or w.busy), 300, pump=app.processEvents)
    w.pose_character("Ann")
    assert w.rig.name == "Ann" and w.rig.lim is not None
    ready = {"now": False}
    monkeypatch.setattr(w, "limits_ready", lambda package: ready["now"])
    w.paint_weights("Bob")
    w._refresh_handles()
    assert w.rig.name is None and w.rig.lim is None and not w.weights.on
    sent = []
    monkeypatch.setattr(w, "send", lambda name, **k: sent.append(name))
    w.rig.reset()
    w.rig.key()
    assert not sent  # Ann keeps her pose
    ready["now"] = True
    w._refresh_handles()
    w._run_when_posable()
    assert w.rig.name == "Bob" and w.weights.on and not w._limits_then
    monkeypatch.undo()
    w.close()
