# SPDX-License-Identifier: GPL-3.0-or-later
"""Worker results reach the window only through UiResults (issue 388's pattern, app-wide): on the GUI thread,
never after the window is gone, and never when a newer job of the same kind was started."""

import ast
import threading
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from orrunfx.app.ui_results import UiResults, on_gui_thread  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "src" / "orrunfx" / "app"

# Modules of orrunfx.app that start threads but where the UI thread polls the result itself (nothing is
# delivered from the worker), with why. Everything else must use UiResults.
POLLED = {
    "geo_overlay.py": "the stream pick is a Future the paint checks with .done() on the UI thread",
    "land_draw.py": "MapLook keeps the finished picture and heights under a lock, and the next paint reads them there",
    "land_shot_gpu.py": "a picture script: its thread only notes where the window's thread is, and hands nothing back",
    "vk/night_view.py": "the sky made is taken by the next paint, which a QTimer asks for on the UI thread",
}
# QThread + moveToThread workers, and threads that only emit the window's own signals (main_window's update check,
# final_render's pipe reader: FinalRender._line): Qt queues those signals to the GUI-thread QObjects they are
# connected to.
QTHREAD_WORKERS = {"main_window.py", "components_dialog.py", "final_render.py"}


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def pump(app, n=30):
    for _ in range(n):
        app.processEvents()


def from_worker(fn):
    t = threading.Thread(target=fn)
    t.start()
    t.join(5)


def test_a_result_posted_from_a_worker_runs_on_the_gui_thread(app):
    r = UiResults()
    seen = []
    from_worker(lambda: r.post(lambda x: seen.append((x, on_gui_thread(), threading.current_thread().name)), 7))
    assert seen == []  # queued, not run on the worker
    pump(app)
    assert seen == [(7, True, threading.main_thread().name)] and r.delivered == 1


def test_a_post_from_the_gui_thread_is_queued_too(app):
    r = UiResults()
    seen = []
    r.post(seen.append, 1)
    assert seen == []
    pump(app)
    assert seen == [1]


def test_an_older_job_is_dropped_when_a_newer_one_started(app):
    r = UiResults()
    seen = []
    old = r.job("pick")
    from_worker(lambda: r.post(seen.append, "old", kind="pick", job=old))
    new = r.job("pick")  # a newer request came in before the old result arrived
    from_worker(lambda: r.post(seen.append, "new", kind="pick", job=new))
    from_worker(lambda: r.post(seen.append, "other kind", kind="flags", job=r.job("flags")))
    pump(app)
    assert seen == ["new", "other kind"] and r.dropped == 1


def test_close_drops_what_is_queued_and_refuses_new_posts(app):
    r = UiResults()
    seen = []
    from_worker(lambda: r.post(seen.append, 1))
    r.close()
    ok = []
    from_worker(lambda: ok.append(r.post(seen.append, 2)))
    pump(app)
    assert seen == [] and ok == [False]


def test_nothing_reaches_a_deleted_window(app):
    """The #388 shape: the owner is deleted (no closeEvent) while a worker is still finishing."""
    import shiboken6

    win = QWidget()
    r = UiResults(win)
    seen = []
    go = threading.Event()
    res = []

    def work():
        go.wait(5)
        res.append(r.post(seen.append, "late"))

    t = threading.Thread(target=work)
    t.start()
    shiboken6.delete(win)  # the window goes; its child UiResults with it
    go.set()
    t.join(5)
    pump(app)
    assert seen == [] and res == [False]


def test_it_must_be_made_on_the_gui_thread(app):
    err = []

    def make():
        try:
            UiResults()
        except RuntimeError as e:
            err.append(e)

    from_worker(make)
    assert err


def _starts_threads(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            owner = getattr(f.value, "id", "") if isinstance(f, ast.Attribute) else ""
            if (name == "Thread" and owner == "threading") or name in ("ThreadPoolExecutor", "QThreadPool"):
                return True
    return False


def test_every_app_module_that_starts_threads_delivers_through_ui_results():
    """The lint half: a new worker in orrunfx.app either uses UiResults or says why the UI thread polls it."""
    bad = []
    for p in sorted(APP.rglob("*.py")):
        rel = p.relative_to(APP).as_posix()
        src = p.read_text(encoding="utf-8")
        if rel in POLLED or rel in QTHREAD_WORKERS or rel == "ui_results.py":
            continue
        if _starts_threads(ast.parse(src)) and "UiResults" not in src:
            bad.append(rel)
    assert not bad, f"start threads but don't deliver through UiResults: {bad} (or add to POLLED with the reason)"
    for rel in POLLED:
        assert _starts_threads(ast.parse((APP / rel).read_text(encoding="utf-8"))), f"{rel}: no thread left, drop it"


def test_the_pose_tools_results_belong_to_the_window(app):
    """RigControls is not a QObject (rig_controls.py): its UiResults is a child of the window, so Qt drops the live
    flesh's queued meshes with the window, and a new LiveSkin supersedes the old one's."""
    from orrunfx.app import rig_controls as RC

    win = QWidget()
    win.selected = None
    rc = RC.RigControls(win)
    assert isinstance(rc.results, QObject) and rc.results.parent() is win
    rc.shutdown()
    assert rc.results.closed
