# SPDX-License-Identifier: GPL-3.0-or-later
"""Free every window a test made (and the two defaults below). Closing a window only hides it; without this each MainWindow (and its GL
framebuffers) stayed alive, ~10 MB a test offscreen and ~120 MB under xcb, which is how one tests/app
process reached 12-13 GB. Windows that existed before the test (module fixtures) stay until their module is done."""

from __future__ import annotations

import pytest
from orrunfx_windows import free_windows_made_here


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


@pytest.fixture(autouse=True, scope="session")
def _no_start_notice():
    """These jobs have no renderer, so every window says "Simple view: the renderer couldn't start here" 1.5 s after its start.
    On a slow machine that took the place of the message a test was waiting for (issues 742, 746, 748, 751, 759, 762)."""
    try:
        from orrunfx.app.main_window import MainWindow
    except ImportError:  # no PySide6: the tests skip themselves
        yield
        return
    real = MainWindow._notice_when_quiet

    def quiet(self, text: str, ms: int) -> None:
        if not text.startswith("Simple view: the renderer couldn't start"):
            real(self, text, ms)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_notice_when_quiet", quiet)
        yield


@pytest.fixture(autouse=True, scope="module")
def _free_module_windows(_in_process_defaults):
    """The same for windows a module's own fixtures made, once the module is done (autouse, so it is set up before
    them and torn down after them). They used to stay for the worker's whole life, and every theme switch restyles
    every window there is: late in a run one switch took over 100 s (issue 634)."""
    yield from free_windows_made_here()


@pytest.fixture(autouse=True)
def _free_new_windows():
    yield from free_windows_made_here()


@pytest.fixture(autouse=True)
def _let_go_of_the_mouse():
    """Qt remembers the buttons and keys test clicks hold down, for the whole process: ``QTest.mouseDClick`` never lets go of its
    button, and a key pressed with Shift leaves Shift held. The next test then clicks in the middle of a drag."""
    yield
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    if QApplication.instance() is None:
        return
    held, keys = QApplication.mouseButtons(), QApplication.keyboardModifiers()
    if held == Qt.MouseButton.NoButton and keys == Qt.KeyboardModifier.NoModifier:
        return
    w = QWidget()
    for b in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
        if held & b or b == Qt.MouseButton.LeftButton:  # (a release says that no key is held either)
            QTest.mouseRelease(w, b, Qt.KeyboardModifier.NoModifier)
    w.deleteLater()


@pytest.fixture
def undrawn_water(vulkan, monkeypatch):
    """For window tests that load a tank but look at the window, not the water: it is simulated, without the surface the
    viewport would draw. On a processor each picture with water takes 2 s instead of 0.3 s, and a window draws all the time.
    (Water in the viewport: test_vk_viewport, test_final_render, test_status_and_picture, test_snapshot_view.)"""
    from orrunfx.solvers.liquid import LiquidSolver

    monkeypatch.setattr(LiquidSolver, "surface_stores", lambda self: {})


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


@pytest.fixture
def software_view(monkeypatch):
    """Windows made in this test draw with the simple software view. (Set while the test runs, never when a file is
    imported: that reached every other test of the process, whose windows then had no Vulkan view.)"""
    monkeypatch.setenv("ORRUNFX_VIEWPORT", "software")


@pytest.fixture(autouse=True)
def _forget_folded_boxes():
    """The app keeps the boxes the user folded for as long as it runs; a test starts with none."""
    from orrunfx.app.widgets import PropPanel

    PropPanel.kept.clear()
