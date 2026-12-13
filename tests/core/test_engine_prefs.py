# SPDX-License-Identifier: GPL-3.0-or-later
"""Engine settings the Preferences drive: undo limits, save versions, autosave interval, recovery, device."""

import json

import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import default_device


def test_undo_steps_and_memory_limits():
    e = Engine()
    for i in range(6):
        e.create_object("rigid_box", name=f"box{i}")
    assert len(e._undo) == 6
    out = e.set_undo_limits(steps=3)
    assert out["held"] == 3 and e.undo_limit == 3
    e.create_object("rigid_box", name="more")
    assert len(e._undo) == 3  # the oldest step went
    one = len(e._undo[-1][1])
    e.set_undo_limits(steps=100, memory_mb=(one * 1.5) / 2**20)
    assert len(e._undo) == 1  # only what fits, and never less than the newest step
    e.set_undo_limits(memory_mb=0)
    assert e.undo_memory == 0
    with pytest.raises(CommandError):
        e.set_undo_limits(steps=0)
    with pytest.raises(CommandError):
        e.set_undo_limits(memory_mb=-1)


def test_save_versions_keep_older_copies(tmp_path):
    e = Engine()
    p = tmp_path / "shot.orrun"
    e.save_scene(str(p))
    e.save_versions = 2
    for name in ("a", "b", "c"):
        e.create_object("rigid_box", name=name)
        e.save_scene(str(p))
    names = lambda f: {o["name"] for o in json.loads(f.read_text())["rigid_boxes"]}  # noqa: E731
    assert names(p) == {"a", "b", "c"}
    assert names(tmp_path / "shot.orrun1") == {"a", "b"}  # the save before
    assert names(tmp_path / "shot.orrun2") == {"a"}  # and the one before that
    assert not (tmp_path / "shot.orrun3").exists()


def test_recover_autosave_brings_the_scene_back(tmp_path):
    a = Engine()
    a.create_object("rigid_box", name="keepme")
    a.enable_autosave(tmp_path / "autosave-1.json")
    b = Engine()
    out = b.recover_autosave(str(tmp_path / "autosave-1.json"))
    assert "keepme" in b.scene.object_names() and out["recovered_frame"] == 0
    b.undo()
    assert "keepme" not in b.scene.object_names()  # undo goes back to what was open
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(CommandError):
        b.recover_autosave(str(tmp_path / "bad.json"))


def test_autosave_interval_is_a_setting():
    e = Engine()
    assert e.autosave_seconds == 5.0
    e.autosave_seconds = 30.0  # what Preferences > Save & Load sets


def test_device_preference(monkeypatch):
    monkeypatch.setenv("ORRUNFX_DEVICE", "cpu")
    assert default_device() == "cpu"
    assert default_device("cuda:0") == "cuda:0"  # a scene's own device wins
    monkeypatch.setenv("ORRUNFX_DEVICE", "cuda:99")  # a GPU that is not there: the best one instead
    assert default_device() in ("cpu", "cuda:0")
