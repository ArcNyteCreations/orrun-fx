# SPDX-License-Identifier: GPL-3.0-or-later
"""B17: a big scene's (over AUTOSAVE_SYNC_BYTES) recovery copy is written on the autosave thread (newest first), so an edit never waits on
the disk; a small scene's is still written before the edit returns (test_crash_safety "edit" kills)."""

from __future__ import annotations

import json
import threading

import orrunfx.core.commands as C
from orrunfx.core.commands import Engine


def _boxes(e: Engine, n: int, tag: str = "b") -> None:
    for i in range(n):
        e.create_object("rigid_box", f"{tag}{i}", position=[i * 0.01, 0, 1], half_extents=[0.005] * 3)


def test_a_small_scene_is_written_before_the_edit_returns(tmp_path):
    e = Engine()
    e.enable_autosave(tmp_path / "s.json")
    _boxes(e, 3)
    assert e._autosave_writer is None  # never needed the thread
    assert len(json.loads((tmp_path / "s.json").read_text())["scene"]["rigid_boxes"]) == 3


def test_a_slow_copy_moves_to_the_autosave_thread_and_the_newest_lands(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "AUTOSAVE_SYNC_BYTES", -1)  # every copy counts as slow, as a big scene's does
    e = Engine()
    path = tmp_path / "s.json"
    e.enable_autosave(path)
    gate = threading.Event()
    real = e._write_autosave_doc
    calls = []

    def slow(p, doc):  # a slow disk: the first write blocks until released
        calls.append(len(doc["scene"].get("rigid_boxes", [])))
        if len(calls) == 1:
            gate.wait(10)
        real(p, doc)

    e._write_autosave_doc = slow
    e.create_object("rigid_box", "first", position=[0, 0, 1], half_extents=[0.005] * 3)  # returns at once
    _boxes(e, 5)  # queued behind the blocked write: only the newest is kept
    gate.set()
    assert e.flush_autosave(10)
    saved = json.loads(path.read_text())["scene"]["rigid_boxes"]
    assert len(saved) == 6
    assert len(calls) <= 3  # the five later edits did not each wait for a write


def test_disable_never_lets_a_queued_write_bring_the_file_back(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "AUTOSAVE_SYNC_BYTES", -1)
    e = Engine()
    path = tmp_path / "s.json"
    e.enable_autosave(path)
    _boxes(e, 4)
    e.disable_autosave(delete=True)
    assert e.flush_autosave(10) and not path.exists()
