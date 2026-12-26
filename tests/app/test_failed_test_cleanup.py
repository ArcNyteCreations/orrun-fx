# SPDX-License-Identifier: GPL-3.0-or-later
"""A failed app test must not keep its Qt objects alive past its own teardown (#377)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

APP_CONFTEST = Path(__file__).with_name("conftest.py")


def _env() -> dict[str, str]:
    """This run's environment without its own settings; the copied conftest imports helpers that lie beside tests/app."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORRUNFX_") and k != "PYTEST_ADDOPTS"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(APP_CONFTEST.parents[1]), env.get("PYTHONPATH", "")) if p)
    return env


def test_a_failed_tests_widgets_are_freed_in_its_own_teardown(tmp_path):
    (tmp_path / "conftest.py").write_text(APP_CONFTEST.read_text())
    (tmp_path / "test_two.py").write_text(
        "import gc, weakref\n"
        "import pytest\n"
        "from PySide6.QtWidgets import QApplication, QWidget\n"
        "app = QApplication.instance() or QApplication([])\n"
        "refs, alive_after_teardown = [], []\n\n"
        "class Engine:\n"
        "    pass\n\n"
        "@pytest.fixture\n"
        "def watch():\n"
        "    yield\n"
        "    gc.collect()\n"
        "    alive_after_teardown.append(refs[-1]() is not None)\n\n"
        "def test_fails_holding_a_window(watch):\n"
        "    engine = Engine()\n"
        "    refs.append(weakref.ref(engine))\n"
        "    w = QWidget()\n"
        "    w.show()\n"
        "    assert False\n\n"
        "def test_next_sees_it_freed_in_the_failed_tests_teardown():\n"
        "    assert alive_after_teardown == [False]\n")
    env = _env()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "-p", "no:rerunfailures", "test_two.py"], capture_output=True, text=True,
                         cwd=tmp_path, env=env)
    assert "1 failed, 1 passed" in out.stdout, out.stdout + out.stderr


def test_closed_windows_are_taken_apart_on_the_gui_thread(tmp_path):
    """A worker that allocates while a test's windows close must not run their collection (a segfault in the queue)."""
    (tmp_path / "conftest.py").write_text(APP_CONFTEST.read_text())
    (tmp_path / "test_two.py").write_text(
        "import gc, threading, time\n"
        "from PySide6.QtWidgets import QApplication, QWidget\n"
        "app = QApplication.instance() or QApplication([])\n"
        "freed_here, held, stop = [], [], threading.Event()\n\n"
        "class Window(QWidget):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.me = self  # only the collector frees it\n"
        "    def closeEvent(self, e):\n"
        "        held.clear()  # in use until the clean-up closes it\n"
        "        self.destroyed.connect(lambda: time.sleep(0.05))  # Qt lets other threads run while it closes\n"
        "    def __del__(self):\n"
        "        freed_here.append(threading.current_thread() is threading.main_thread())\n\n"
        "def work():\n"
        "    while not stop.is_set():\n"
        "        keep = [[i] for i in range(1500)]\n"
        "        time.sleep(0.0005)\n\n"
        "def test_makes_windows():\n"
        "    gc.set_threshold(700, 2, 2)\n"
        "    threading.Thread(target=work, daemon=True).start()\n"
        "    for _ in range(5):\n"
        "        held.append(Window())\n"
        "        held[-1].show()\n\n"
        "def test_they_went_on_this_thread():\n"
        "    stop.set()\n"
        "    assert freed_here == [True] * 5\n")
    env = _env()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "-p", "no:rerunfailures", "test_two.py"], capture_output=True, text=True,
                         cwd=tmp_path, env=env)
    assert "2 passed" in out.stdout, out.stdout + out.stderr


def test_a_worker_never_collects_a_window_the_test_dropped(tmp_path):
    """The window is garbage before the clean-up starts, and a worker is allocating (a segfault on PR 699)."""
    (tmp_path / "conftest.py").write_text(
        APP_CONFTEST.read_text()
        + "\n\ndef pytest_sessionfinish():\n    import gc\n\n    assert gc.isenabled(), 'collection stays off after the app tests'\n")
    (tmp_path / "test_two.py").write_text(
        "import gc, threading, time\n"
        "from PySide6.QtWidgets import QApplication, QWidget\n"
        "app = QApplication.instance() or QApplication([])\n"
        "freed_here, stop = [], threading.Event()\n\n"
        "class Window(QWidget):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.me = self  # only the collector frees it\n"
        "    def __del__(self):\n"
        "        freed_here.append(threading.current_thread() is threading.main_thread())\n\n"
        "def work():\n"
        "    while not stop.is_set():\n"
        "        keep = [[i] for i in range(1500)]\n"
        "        time.sleep(0.0005)\n\n"
        "def test_drops_windows():\n"
        "    gc.set_threshold(700, 2, 2)\n"
        "    threading.Thread(target=work, daemon=True).start()\n"
        "    for _ in range(5):\n"
        "        Window()\n"
        "        time.sleep(0.05)\n\n"
        "def test_they_went_on_this_thread():\n"
        "    stop.set()\n"
        "    assert freed_here == [True] * 5\n")
    env = _env()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "-p", "no:rerunfailures", "test_two.py"], capture_output=True, text=True,
                         cwd=tmp_path, env=env)
    assert "2 passed" in out.stdout and out.returncode == 0, out.stdout + out.stderr
