# SPDX-License-Identifier: GPL-3.0-or-later
"""Autosave on by default and recovery after a crash (Tora's rule: never lose hours of work)."""

import json
import os

import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app import recovery as R
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _dead_pid():
    pid = 2**22 - 7
    while R.pid_alive(pid):
        pid -= 1
    return pid


def _crashed_session(folder, preset="cloth_gate"):
    """An autosave left by an app that died: written by a real engine, under a pid that is not running."""
    e = Engine()
    e.new_scene(preset=preset)
    p = R.session_file(folder, _dead_pid())
    e.enable_autosave(p)
    e.autosave_path = None  # "crash": the file stays
    return e, p


def test_autosave_folder_and_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_AUTOSAVE_DIR", str(tmp_path))
    assert R.autosave_dir() == tmp_path
    assert R.session_file().name == f"session-{os.getpid()}.json"
    monkeypatch.delenv("ORRUNFX_AUTOSAVE_DIR")
    monkeypatch.setenv("ORRUNFX_LOG_DIR", str(tmp_path / "logs"))
    assert R.autosave_dir() == tmp_path / "autosave"
    assert R.enabled()
    monkeypatch.setenv("ORRUNFX_AUTOSAVE", "0")
    assert not R.enabled()


def test_pid_alive():
    assert R.pid_alive(os.getpid())
    assert not R.pid_alive(_dead_pid())
    assert not R.pid_alive(0)


def test_only_dead_sessions_are_leftovers(tmp_path):
    e, dead = _crashed_session(tmp_path)
    live = R.session_file(tmp_path)  # this process: running, never offered
    live.write_text(dead.read_text("utf-8"), "utf-8")
    (tmp_path / "session-12x.json").write_text(
        "{}", "utf-8"
    )  # junk names and contents are skipped
    (tmp_path / f"session-{_dead_pid() - 1}.json").write_text("not json", "utf-8")
    found = R.leftovers(tmp_path)
    assert [f.path for f in found] == [dead]
    assert found[0].objects == len(e.scene.object_names())
    assert "object" in found[0].describe()


def test_recovered_scene_matches_and_needs_no_migration(tmp_path):
    e, _ = _crashed_session(tmp_path)
    left = R.leftovers(tmp_path)[0]
    out = R.write_recovered(left)
    assert out.suffix == ".orrun" and not left.path.exists()
    back = Engine()
    back.load_scene(str(out))
    assert back.scene.to_dict() == e.scene.to_dict()


def test_engine_recover_round_trips_current_scene(tmp_path):
    """The autosave carries the format header, so recovering never re-runs old-format migrations."""
    e = Engine()
    e.new_scene(preset="cloth_gate")
    p = tmp_path / "a.json"
    e.enable_autosave(p)
    assert json.loads(p.read_text("utf-8"))["scene"]["format"]
    assert Engine.recover(p).scene.to_dict() == e.scene.to_dict()


def test_window_autosaves_and_offers_recovery(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    crashed, _ = _crashed_session(tmp_path, preset="destruction_gate")
    w = MainWindow(settings=None)
    path = w.start_autosave(tmp_path)
    assert path is not None and path.exists() and w.autosave_path == path
    asked = []
    assert (
        w.offer_recovery(tmp_path, ask=lambda t: asked.append(t) or "later") == "later"
    )
    assert asked and "closed unexpectedly" in asked[0]
    assert len(R.leftovers(tmp_path)) == 1  # later: kept, asked again next launch
    assert w.offer_recovery(tmp_path, ask=lambda t: "recover") == "recover"
    from orrunfx_testing import wait_until

    wait_until(lambda: not w.pending, 60, pump=app.processEvents, what="the recovered scene never loaded")
    assert w.recovered_from and w.scene_path is None
    assert w.engine.scene.object_names() == crashed.scene.object_names()
    assert not R.leftovers(tmp_path)
    w.close()
    assert not path.exists()  # clean exit: nothing to recover next time


def test_a_window_opened_on_a_scene_is_not_stopped_by_the_question(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    _crashed_session(tmp_path)
    w = MainWindow(settings=None)
    said = []
    w.notice = lambda text, ms=0: said.append(text)
    assert w.recovery_at_start(True, tmp_path, ask=lambda t: pytest.fail("asked in front of the scene")) == "kept"
    assert len(said) == 1 and "kept" in said[0]
    assert len(R.leftovers(tmp_path)) == 1  # still there for the next start without a scene
    assert w.recovery_at_start(False, tmp_path, ask=lambda t: "later") == "later"
    w.close()


def test_discard_and_nothing_to_offer(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(settings=None)
    assert (
        w.offer_recovery(tmp_path, ask=lambda t: pytest.fail("nothing to ask"))
        == "none"
    )
    _crashed_session(tmp_path)
    assert w.offer_recovery(tmp_path, ask=lambda t: "discard") == "discard"
    assert not R.leftovers(tmp_path)
    w.close()


def test_a_clean_exit_deletes_this_sessions_frames_and_nothing_else(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    # another session's crash, with its bake
    _crashed_session(tmp_path)
    other = R.leftovers(tmp_path)[0].path.with_suffix(".orc")
    other.write_bytes(b"frames")
    w = MainWindow(settings=None)
    path = w.start_autosave(tmp_path)
    w.engine.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    assert w.engine.bake(end=2)["status"] == "done"
    orc, scene, gas = R.cache_files(path)
    gas.mkdir()
    (gas / "gas_0001.vdb").write_bytes(b"smoke")
    assert orc.exists() and scene.exists()
    w.close()
    assert not path.exists() and not orc.exists() and not gas.exists()
    assert scene.exists()  # small, and the only copy of a scene that was never saved
    assert other.exists() and len(R.leftovers(tmp_path)) == 1  # a crashed session can still carry on from its bake


def test_a_clean_exit_keeps_a_cache_the_user_named(app, tmp_path):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(settings=None)
    w.start_autosave(tmp_path / "autosave")
    w.engine.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    mine = tmp_path / "shot.orc"
    assert w.engine.bake(end=2, path=str(mine))["status"] == "done"
    w.close()
    assert mine.exists()


def test_frames_go_too_after_the_autosave_folder_changed_or_autosave_is_off(tmp_path):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    from pathlib import Path

    off = Path(e.bake(end=2)["path"])  # autosave off: a temp file of this process
    assert off.exists()
    R.drop_frames(e, None)
    assert not off.exists() and e.recorder is None
    e.enable_autosave(R.session_file(tmp_path / "old"))
    moved = Path(e.bake(end=2)["path"])
    e.disable_autosave()
    e.enable_autosave(R.session_file(tmp_path / "new"))
    R.drop_frames(e, e.autosave_path)
    assert not moved.exists()
