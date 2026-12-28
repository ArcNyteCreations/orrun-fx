# SPDX-License-Identifier: GPL-3.0-or-later
"""After an edit the window does only the work that edit asks for (docs/plans/app-freezes.md, part 4)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def window():
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    w.new_scene()
    wait_until(lambda: not (w.pending or w.busy), 120, pump=app.processEvents)
    yield w
    w.close()


def _settle(w):
    wait_until(lambda: not (w.pending or w.busy or w._refresh_soon.isActive() or w._windows_timer.isActive()), 120,
               pump=QApplication.processEvents)


def _counted(monkeypatch, w, name) -> list:
    calls, real = [], getattr(w, name)
    monkeypatch.setattr(w, name, lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return calls


def test_many_edits_at_once_fill_the_panels_a_few_times_and_end_up_right(window, monkeypatch):
    w = window
    calls = _counted(monkeypatch, w, "_refresh_all")
    for k in range(25):
        w._graph_edit("create_node", type="field_sphere", name=f"n{k}")
    _settle(w)
    assert 1 <= len(calls) <= 13  # one an edit before: 25 fills of every panel
    assert {f"n{k}" for k in range(25)} <= set(w.node_view.items_by_id)


def test_the_window_shows_the_scene_as_soon_as_nothing_is_waited_for(window):
    w = window
    for k in range(5):
        w._graph_edit("create_node", type="field_sphere", name=f"m{k}")
    wait_until(lambda: not w.pending, 120, pump=QApplication.processEvents)
    assert {f"m{k}" for k in range(5)} <= set(w.node_view.items_by_id) and not w._refresh_soon.isActive()


def test_a_single_edit_shows(window):
    w = window
    _settle(w)
    w._graph_edit("create_node", type="field_box", name="alone")
    wait_until(lambda: "alone" in w.node_view.items_by_id, 60, pump=QApplication.processEvents)


def test_an_open_side_window_is_filled_once_for_a_burst(window):
    w = window
    _settle(w)
    fills = []
    w.pending += 5  # more edits wait
    try:
        for k in range(5):
            w._window_soon("driver", lambda k=k: fills.append(k))
        assert not fills
        wait_until(lambda: fills, 10, pump=QApplication.processEvents)
    finally:
        w.pending -= 5
    assert fills == [4]


# -- one reading of a person for everyone who looks ------------------------------------------------------------------------
def test_a_person_is_read_once_however_many_ask(tmp_path, monkeypatch):
    from orrunfx.character.core import package as P
    from orrunfx.character.core.full_body import zanatomy_body

    path = P.publish(zanatomy_body(name="Ann", ligaments=False), tmp_path).path
    reads, real = [], P.read_character
    monkeypatch.setattr(P, "read_character", lambda p: (reads.append(1), real(p))[1])
    got: list = []
    asking = [threading.Thread(target=lambda: got.append(P.held_character(path))) for _ in range(6)]
    for t in asking:
        t.start()
    for t in asking:
        t.join(120)
    assert len(got) == 6 and len({id(c) for c in got}) == 1 and len(reads) == 1
    os.utime(path, ns=(1, 1))  # written again: read again
    assert P.held_character(path) is not got[0] and len(reads) == 2
