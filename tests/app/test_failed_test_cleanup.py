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
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORRUNFX_") and k != "PYTEST_ADDOPTS"}
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "-p", "no:rerunfailures", "test_two.py"], capture_output=True, text=True,
                         cwd=tmp_path, env=env)
    assert "1 failed, 1 passed" in out.stdout, out.stdout + out.stderr
