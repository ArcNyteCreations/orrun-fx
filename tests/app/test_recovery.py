# SPDX-License-Identifier: GPL-3.0-or-later
"""Autosave on by default and recovery after a crash (Tora's rule: never lose hours of work)."""

import json
import os
import shutil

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


@pytest.mark.usefixtures("vulkan")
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


@pytest.mark.usefixtures("vulkan")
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


def _box_window(folder, app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(settings=None)
    w.start_autosave(folder)
    return w


def _settle(w, app):
    from orrunfx_testing import wait_until

    wait_until(lambda: not w.pending, 120, pump=app.processEvents, what="the window never settled")


def _baked_and_saved(folder, scene, app, process=False):
    w = _box_window(folder, app)
    w.worker.sim_process = process
    w.engine.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    assert w.engine.bake(end=4)["frames"] == 5
    w._save_to(str(scene))
    _settle(w, app)
    return w


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("process", [False, True])
def test_a_saved_scenes_bake_is_there_when_it_is_opened_again(app, tmp_path, process):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    _baked_and_saved(auto, scene, app, process).close()
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()
    w = _box_window(auto, app)
    w.worker.sim_process = process
    w.open_path(str(scene))
    _settle(w, app)
    assert w._baked_frames == 5
    assert w.engine.export_cache(str(tmp_path / "out.usda")) and (tmp_path / "out.usda").exists()
    w.send("step", frames=1)  # playing must not empty the bake
    _settle(w, app)
    w.new_scene()  # leaving the scene puts it away again
    _settle(w, app)
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()
    w.open_path(str(scene))
    _settle(w, app)
    assert w._baked_frames >= 5
    w.close()
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()


@pytest.mark.usefixtures("vulkan")
def test_a_bake_the_saved_file_no_longer_matches_is_deleted_on_close(app, tmp_path):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    w = _baked_and_saved(auto, scene, app)
    w.engine.set_param(name="box1", param="position", value=[0.0, 0.0, 1.0])
    w._save_to(str(scene))
    _settle(w, app)
    w.close()
    assert not list(auto.glob("*.orc"))


@pytest.mark.usefixtures("vulkan")
def test_unsaved_edits_do_not_cost_the_saved_scene_its_bake(app, tmp_path):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    w = _baked_and_saved(auto, scene, app)
    w.engine.set_param(name="box1", param="position", value=[0.0, 0.0, 1.0])
    w.close()  # not saved: the file still matches the bake
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()


@pytest.mark.usefixtures("vulkan")
def test_a_scene_that_cannot_be_opened_leaves_the_open_one_its_bake(app, tmp_path):
    auto, scene, bad = tmp_path / "autosave", tmp_path / "shot.orrun", tmp_path / "bad.orrun"
    bad.write_text("not json")
    w = _baked_and_saved(auto, scene, app)
    with pytest.raises(Exception, match="not a valid scene"):
        w.worker._run("load_scene", {"path": str(bad)})
    assert len(w.engine.recorder.frames) == 5
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_an_opening_cancelled_while_its_nodes_cook_leaves_the_open_scene_its_bake(app, tmp_path):
    from orrunfx.core import progress
    from orrunfx.core.commands import Engine

    auto, scene, other = tmp_path / "autosave", tmp_path / "shot.orrun", tmp_path / "other.orrun"
    e = Engine()
    for k in range(3):
        e.create_object(kind="rigid_box", name=f"crate{k}", position=[float(k), 0.0, 1.0])
    e.save_scene(str(other))
    w = _baked_and_saved(auto, scene, app)
    cooking = []
    with progress.reporting(lambda *_: cooking.append(progress.where()), lambda: any(cooking), nodes=True), pytest.raises(progress.Stopped):
        w.engine.load_scene(str(other))
    assert w.engine.scene_path == scene and w.engine.scene.object_names() == ["box1"]
    assert len(w.engine.recorder.frames) == 5 and w.engine.recorder.path.exists()
    assert w.engine.export_cache(str(tmp_path / "out.usda"))
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_kept_bakes_go_with_their_scene_file(app, tmp_path):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    _baked_and_saved(auto, scene, app).close()
    R.prune_kept(auto)
    assert list(auto.glob("kept-*.orc"))
    scene.unlink()
    R.prune_kept(auto)
    assert not list(auto.glob("kept-*"))


def test_closing_with_changes_asks_to_save(app, tmp_path, monkeypatch):
    from orrunfx_testing import wait_until

    scene = tmp_path / "shot.orrun"
    w = _box_window(tmp_path / "autosave", app)
    w.ask_to_save = True
    asked = []
    answer = ["cancel"]
    monkeypatch.setattr(w, "_ask_save", lambda: asked.append(1) or answer[0])
    w.show()
    w.send("create_object", kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    _settle(w, app)
    assert w.unsaved() and not w.close() and w.isVisible()  # Cancel: still open
    monkeypatch.setattr(w, "save_scene", lambda: None)
    answer[0] = "save"
    assert not w.close() and not w._close_when_saved  # Save, then no file picked: still open
    w._close_when_saved = True
    w.worker.failed.emit("save_scene: could not save shot.orrun: disk full")
    _settle(w, app)
    assert w.isVisible() and not w._close_when_saved  # nothing was written: still open
    w.scene_path = str(scene)
    assert not w.close()  # Save: closes once the file is written
    wait_until(lambda: not w.isVisible(), 60, pump=app.processEvents, what="the window never closed after saving")
    assert scene.exists() and len(asked) == 3


def test_an_edit_still_waiting_counts_as_unsaved(app, tmp_path):
    w = _box_window(tmp_path, app)
    w.send("create_object", kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    assert w.unsaved()  # the worker has not run it yet
    _settle(w, app)
    w._save_to(str(tmp_path / "shot.orrun"))
    _settle(w, app)
    assert not w.unsaved()
    w.close()


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("answer", ["discard", "recover"])
def test_a_crash_with_a_saved_scenes_bake_open_does_not_lose_it(app, tmp_path, answer):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    _baked_and_saved(auto, scene, app).close()
    w = _box_window(auto, app)
    w.open_path(str(scene))
    _settle(w, app)
    w.engine.recorder.close()  # as if it died here: its files, under a process that is gone
    dead = _dead_pid()
    for f in list(auto.glob(f"session-{os.getpid()}.*")):
        shutil.copy(f, f.with_name(f.name.replace(str(os.getpid()), str(dead))))
    w.engine.recorder = None
    for f in auto.glob(f"session-{os.getpid()}.*"):
        f.unlink()
    w.autosave_path = None
    w.close()
    assert not list(auto.glob("kept-*.orc"))
    w = _box_window(auto, app)
    assert w.offer_recovery(auto, ask=lambda t: answer) == answer
    _settle(w, app)
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()
    w.open_path(str(scene))
    _settle(w, app)
    assert w._baked_frames == 5
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_a_script_that_starts_another_scene_keeps_the_bake(app, tmp_path):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    w = _baked_and_saved(auto, scene, app)
    w.engine.new_scene()  # as a script calls it: on the engine, not through the window's command
    w.close()
    assert R.kept_file(scene, auto).with_suffix(".orc").exists()


@pytest.mark.usefixtures("vulkan")
def test_building_the_sim_in_the_app_keeps_a_restored_bake(app, tmp_path):
    auto, scene = tmp_path / "autosave", tmp_path / "shot.orrun"
    _baked_and_saved(auto, scene, app, process=True).close()
    w = _box_window(auto, app)
    w.worker.sim_process = True
    w.open_path(str(scene))
    _settle(w, app)
    assert w.worker.sim_frame == 0  # an opened scene shows its start
    w.engine._ensure_sim()  # what a contact sheet does
    assert len(w.engine.recorder.frames) == 5
    w.close()


def test_an_untouched_scene_closes_without_a_question(app, tmp_path, monkeypatch):
    w = _box_window(tmp_path, app)
    w.ask_to_save = True
    monkeypatch.setattr(w, "_ask_save", lambda: pytest.fail("asked with nothing to save"))
    w.load_preset("destruction_gate")
    _settle(w, app)
    assert w.close()


def test_a_scene_with_nothing_in_it_is_not_offered_and_shapes_are_counted(tmp_path):
    def left(pid, nodes, links=()):
        (tmp_path / f"session-{pid}.json").write_text(json.dumps(
            {"orrunfx_autosave": 1, "scene": {"rigid_boxes": [], "graph": {"nodes": nodes, "links": list(links)}}}))

    left(99999991, {})
    assert R.leftovers(tmp_path) == []
    left(99999992, {"a": {"type": "field_box"}, "b": {"type": "field_sphere"}, "cut": {"type": "field_boolean"},
                    "m": {"type": "field_to_mesh"}, "ball": {"type": "field_sphere"}},
         [{"from": "a", "to": "cut"}, {"from": "b", "to": "cut"}, {"from": "cut", "to": "m"}])
    assert [x.objects for x in R.leftovers(tmp_path)] == [2]


def test_a_newer_file_is_offered_before_the_older_autosave(app, tmp_path):
    from orrunfx.app.main_window import MainWindow
    from orrunfx_testing import wait_until

    folder = tmp_path / "auto"
    folder.mkdir()
    e, p = _crashed_session(folder)
    file = tmp_path / "castle.orrun"
    e.save_scene(str(file))
    data = json.loads(p.read_text("utf-8"))
    p.write_text(json.dumps({**data, "scene_path": str(file)}), "utf-8")
    left = R.leftovers(folder)[0]
    os.utime(file, (left.saved_at - 60, left.saved_at - 60))
    assert left.newer_file() is None and "castle.orrun" in left.describe()
    os.utime(file, (left.saved_at + 60, left.saved_at + 60))
    w = MainWindow(settings=None)
    asked = []
    assert w.offer_recovery(folder, ask=lambda t: asked.append(t) or "open") == "open"
    assert "OLDER" in asked[0] and "castle.orrun" in asked[0]
    wait_until(lambda: not w.pending, 60, pump=app.processEvents, what="the file never opened")
    assert w.scene_path == str(file) and not R.leftovers(folder) and list(folder.glob("old-*.json"))
    w.close()


def test_the_autosave_says_which_file_it_is_of(tmp_path):
    e = Engine()
    e.new_scene(preset="cloth_gate")
    e.save_scene(str(tmp_path / "a.orrun"))
    e.enable_autosave(tmp_path / "s.json")
    assert json.loads((tmp_path / "s.json").read_text("utf-8"))["scene_path"] == str(tmp_path / "a.orrun")


def test_a_first_save_is_in_the_autosave_too(tmp_path):
    folder = tmp_path / "auto"
    folder.mkdir()
    e, p = _crashed_session(folder)
    e.autosave_path = p
    e.save_scene(str(tmp_path / "castle.orrun"))
    assert R.leftovers(folder)[0].newer_file() == tmp_path / "castle.orrun"


def test_setting_an_autosave_aside_twice_is_fine(tmp_path):
    for _ in range(2):
        _crashed_session(tmp_path)
        R.set_aside(R.leftovers(tmp_path)[0])
    assert not R.leftovers(tmp_path)
