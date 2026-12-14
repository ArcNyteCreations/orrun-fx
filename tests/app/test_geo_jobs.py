# SPDX-License-Identifier: GPL-3.0-or-later
"""B16: scrub, flag toggles and handle drags never wait on the engine's geometry lock. Node status and overlay
meshes cook on the geometry thread (app/geo_jobs.py); the newest request wins."""

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import assert_fast, wait_until  # noqa: E402
from orrunfx.app.geo_jobs import GeoJobs
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine

pytestmark = pytest.mark.shipped_defaults


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


def test_the_newest_job_of_a_kind_wins(app):
    jobs = GeoJobs(sync=False)
    gate = threading.Event()
    got = []
    jobs.submit("flags", lambda: gate.wait(10) and "first", got.append)  # running: its result is stale
    time.sleep(0.05)
    for k in range(5):
        jobs.submit("flags", lambda k=k: f"later {k}", got.append)  # only the last waiting one runs
    jobs.submit("handle", lambda: "other kind", got.append)
    gate.set()
    wait(app, lambda: jobs.idle)
    assert got.count("later 4") == 1 and "first" not in got and "other kind" in got
    assert not any(g in got for g in ("later 0", "later 1", "later 2", "later 3"))
    jobs.close()


def test_a_failing_job_keeps_what_is_shown(app):
    jobs = GeoJobs(sync=False)
    got = []
    jobs.submit("flags", lambda: 1 / 0, got.append)
    wait(app, lambda: jobs.idle)
    assert got == []
    jobs.close()


@pytest.fixture
def window(app):
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 4, "columns": 4})
    e.create_node("transform_geometry", "t", {"translate": [0, 0, 0.5]})
    e.connect("g", "geometry", "t", "geometry")
    w = MainWindow(engine=e, end_frame=24)
    assert not w.geo_jobs.sync  # the shipped default
    w.autocook_btn.setChecked(False)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    w.toggle_flag("t", "display")
    wait(app, lambda: w.geo_jobs.idle and not w.busy and w.viewport.overlay_display is not None)
    yield w
    w.close()


def test_a_flag_toggle_returns_while_a_cook_holds_the_geometry_lock(app, window):
    w = window
    held, release = threading.Event(), threading.Event()

    def cook():  # what a long node cook on the command thread does
        with w.engine._geo_lock:
            held.set()
            release.wait(30)

    w.viewport.overlay_display = None
    t = threading.Thread(target=cook)
    t.start()
    held.wait(5)
    try:
        t0 = time.perf_counter()
        w._refresh_flags()  # a flag toggle, a scrub over an animated node or a cancelled handle drag end here
        app.processEvents()
        assert_fast(time.perf_counter() - t0, 0.25, "refreshing the flags while a cook holds the lock")
        assert not w.geo_jobs.idle  # still cooking on the geometry thread, not on the UI thread
    finally:
        release.set()
        t.join()
    wait(app, lambda: w.geo_jobs.idle)
    assert w.viewport.overlay_display is not None  # the displayed node arrived once the lock was free
    assert w.node_view.status
