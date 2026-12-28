# SPDX-License-Identifier: GPL-3.0-or-later
"""The window draws only finished things (app/ready.py): what is slow is made in the background and comes when it is done."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.ready import Ready  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture
def made():
    app = QApplication.instance() or QApplication([])
    changes: list = []
    r = Ready(None, lambda: changes.append(1), sync=False)
    yield r, changes, app.processEvents
    r.close()


def test_a_slow_value_is_made_off_the_window_and_then_shown(made):
    r, changes, pump = made
    go, where = threading.Event(), []

    def make():
        where.append(threading.current_thread())
        go.wait(30)
        return "colours"

    assert r.get("skin", 1, make) is None and r.get("skin", 1, make) is None  # asked twice while it is made: made once
    go.set()
    wait_until(lambda: changes, 30, pump=pump)
    assert r.get("skin", 1, make) == "colours" and len(where) == 1 and where[0] is not threading.main_thread()


def test_the_last_value_stays_until_the_new_one_is_done(made):
    r, changes, pump = made
    assert r.get("skin", 1, lambda: "old", now=True) == "old"
    go = threading.Event()
    assert r.get("skin", 2, lambda: go.wait(30) and "new") == "old"
    go.set()
    wait_until(lambda: changes, 30, pump=pump)
    assert r.get("skin", 2, lambda: "again") == "new"


def test_what_changed_twice_meanwhile_ends_at_the_last(made):
    r, changes, pump = made
    go = threading.Event()
    r.get("skin", 1, lambda: go.wait(30) and "one")
    r.get("skin", 2, lambda: "two")
    go.set()
    wait_until(lambda: r.get("skin", 3, lambda: "three") == "three", 30, pump=pump)


def test_one_that_cannot_be_made_is_left_out_and_not_tried_each_frame(made):
    r, _, _ = made
    tried = []

    def broken():
        tried.append(1)
        raise ValueError("no")

    assert r.get("skin", 1, broken, now=True) is None and r.get("skin", 1, broken) is None and len(tried) == 1
    assert r.failed == {"skin": "no"}  # and the page that asks can say why
    r.keep([])
    assert r.get("skin", 1, lambda: "fine", now=True) == "fine"


def test_a_frame_counts_what_is_packed_for_the_card():
    import numpy as np

    from orrunfx.app.prefs_apply import snapshot_bytes

    class Live:
        packed = {"atlas": np.zeros(1000, np.uint8), "count": 3}

    assert snapshot_bytes({"sand": Live()}) == 1000
