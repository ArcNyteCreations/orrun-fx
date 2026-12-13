# SPDX-License-Identifier: GPL-3.0-or-later
"""The Bake control: a bake runs in a separate process, the status names the frame, and the result is said in
plain words (done, stopped for memory, crashed: bake again to carry on)."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.02)


def test_bake_button_bakes_and_says_so(app, tmp_path, monkeypatch):
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=4)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    seen = []
    w.worker.progressed.connect(lambda name, d, t, m: seen.append((name, d, t)))
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake_btn.click()
    assert w._baking is not None and not w.bake_btn.isEnabled()
    w.bake_btn.click()  # a second press while baking is refused, not queued
    assert w.pending == 1
    wait(app, lambda: w._baking is None and not w.busy)
    assert "Baked" in w.notice_label.text(), w.notice_label.text()
    assert seen and seen[-1][0] == "bake" and seen[-1][1] == seen[-1][2]
    assert w.bake_btn.isEnabled()
    w.close()


def test_bake_result_words(app):
    w = MainWindow(end_frame=4)
    w._baking = {"end": 4, "done": 2}
    w._bake_finished({"status": "stopped", "reason": "only 1.2 GB of RAM left", "frames": 2, "checkpoint": 2})
    assert "only 1.2 GB" in w.notice_label.text() and "carry on from frame 2" in w.notice_label.text()
    w._bake_finished({"status": "crashed", "frames": 37, "checkpoint": 37})
    assert "crashed" in w.notice_label.text() and "frame 37" in w.notice_label.text()
    w.close()


def test_baking_an_empty_scene_says_why(app):
    w = MainWindow(end_frame=4)
    w.bake()
    assert w._baking is None and "Nothing to bake" in w.notice_label.text()
    w.close()
