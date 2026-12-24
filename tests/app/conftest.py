# SPDX-License-Identifier: GPL-3.0-or-later
"""Free every window a test made (and the two defaults below). Closing a window only hides it; without this each MainWindow (and its GL
framebuffers) stayed alive, ~10 MB a test offscreen and ~120 MB under xcb, which is how one tests/app
process reached 12-13 GB. Windows that existed before the test (module fixtures) stay until their module is done."""

from __future__ import annotations

import gc

import pytest


@pytest.fixture(autouse=True, scope="module")
def _in_process_defaults(request):
    """The app tests look at the engine's own sim and at overlays right after the call that made them, so here
    sims play in the app's process and node geometry cooks inline. The shipped defaults (a sim process, geometry
    on its own thread) are covered by test_sim_process_ui.py, test_geo_jobs.py (which opt out with the
    ``shipped_defaults`` marker), tests/crash and the UI monkey test (tests/stress)."""
    if request.node.get_closest_marker("shipped_defaults"):
        yield
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ORRUNFX_SIM_PROCESS", "0")
        mp.setenv("ORRUNFX_UI_GEO_SYNC", "1")
        yield


def _free_windows_made_here():
    """Fixture body: close and delete every top-level window made between the setup and the teardown."""
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication
        from shiboken6 import isValid
    except ImportError:  # pragma: no cover - app tests skip without Qt anyway
        yield
        return
    app = QApplication.instance()
    before = {id(w) for w in app.topLevelWidgets()} if app else set()
    was = gc.isenabled()
    # Python collects on whichever thread allocates: a node preview or a flesh worker would take a dropped window's Qt
    # objects apart off the GUI thread, which segfaults now and then. So nothing is collected on its own from before the
    # test: turning it off only at the teardown came too late for a collection a worker had already begun, and then
    # gc.collect() here returns at once and does nothing (test_node_look, 2026-12-23 and 24).
    gc.disable()
    try:
        yield
        app = QApplication.instance()
        if app is None:
            return
        new = [w for w in app.topLevelWidgets() if id(w) not in before]
        for w in new:
            timer = getattr(w, "play_timer", None)
            if timer is not None:
                timer.stop()
            w.close()
        for _ in range(3 if new else 0):  # (one timer may start the next)
            # PySide never lets go of QTimer.singleShot(0, widget, slot) when the widget is deleted before it fires, and
            # through the slot the whole window stays, about 60 MB each: fire what a closed window left waiting first
            app.processEvents()
        for w in new:
            if isValid(w):  # (a popup may have deleted itself just now)
                w.deleteLater()
        if new:
            w = None
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        del new
        gc.collect()
    finally:
        if was:
            gc.enable()


@pytest.fixture(autouse=True, scope="module")
def _free_module_windows(_in_process_defaults):
    """The same for windows a module's own fixtures made, once the module is done (autouse, so it is set up before
    them and torn down after them). They used to stay for the worker's whole life, and every theme switch restyles
    every window there is: late in a run one switch took over 100 s (issue 634)."""
    yield from _free_windows_made_here()


@pytest.fixture(autouse=True)
def _free_new_windows():
    yield from _free_windows_made_here()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """A failed test's traceback keeps its frames, and with them its windows, models and engines, alive in
    ``sys.last_exc`` until pytest drops it at the start of the next test. Freed there, after
    ``_free_new_windows`` already deleted their C++ halves, Qt objects segfaulted the worker (#377). The report
    is built by now, so the frames' locals are cleared here and everything dies in the teardown below."""
    report = yield
    if call.when == "call" and call.excinfo is not None:
        _drop_locals(call.excinfo.tb)
    return report


def _drop_locals(tb) -> None:
    """Clear the locals of every finished frame in ``tb``. Python 3.12 keeps a dict snapshot of a frame's locals
    once anything has read ``f_locals`` (pytest's failure report does), and ``frame.clear()`` leaves that dict
    and everything in it alive, so it is emptied here too. 3.13's ``f_locals`` is a live view: nothing to empty."""
    while tb is not None:
        frame = tb.tb_frame
        try:
            frame.clear()
        except RuntimeError:  # still running: pytest's own frames
            pass
        else:
            snapshot = frame.f_locals
            if isinstance(snapshot, dict) and snapshot is not frame.f_globals:  # a module's frame: keep its globals
                snapshot.clear()
        tb = tb.tb_next


def pytest_configure(config):
    config.addinivalue_line("markers", "shipped_defaults: an app test that keeps the shipped sim-process and "
                            "geometry-thread defaults (see _in_process_defaults)")
