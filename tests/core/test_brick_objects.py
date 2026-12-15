# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick objects in the engine (docs/BRICK_EDITS.md): bake, CSG and sculpt are undo steps that keep their
copy-on-write generations, the undo history pays for the pages each step changed, and scenes save their stores
by content hash next to the file (scene format 9)."""

from __future__ import annotations

import json

import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import fileformat

pytest.importorskip("splatchar")

DAB = {"kind": "sphere", "centre": [0.5, 0.5, 0.5], "radius": 0.3}


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHECK_FORKS", "1")
    e = Engine()
    e.create_node("field_box", "box")
    e.bricks_from_field("box", "rock", resolution=48)
    return e


def _store(e: Engine) -> str:
    return e.list_bricks()[0]["store"]


def test_edits_are_undo_steps_that_give_back_the_exact_bricks(engine):
    baked = _store(engine)
    out = engine.brick_edit("rock", DAB, "subtract", blend=0.05)
    assert sum(out["changed"]) > 0 and out["store"] != baked
    carved = _store(engine)
    stroke = engine.brick_stroke("rock", [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0]], radius=0.1, strength=0.03)
    assert stroke["dabs"] > 4 and sum(stroke["changed"]) > 0
    assert engine.get_history()["undo"][-3:] == ["bricks from box", "subtract on rock", "stroke on rock"]
    engine.undo()
    assert _store(engine) == carved
    engine.undo()
    assert _store(engine) == baked
    assert engine.brick_gen("rock").hash() == baked
    engine.redo()
    engine.redo()
    assert _store(engine) == stroke["store"]
    engine.undo()
    engine.undo()
    engine.undo()
    assert engine.list_bricks() == []


def test_a_refused_edit_changes_nothing(engine):
    before, steps = _store(engine), len(engine.get_history()["undo"])
    for call in (lambda: engine.brick_edit("rock", {"kind": "cone"}),
                 lambda: engine.brick_edit("rock", DAB, "melt"),
                 lambda: engine.brick_edit("nope", DAB),
                 lambda: engine.brick_stroke("rock", [[0, 0, 0]], radius=-1, strength=0.01),
                 lambda: engine.brick_stroke("rock", [[0, 0, 0], [10, 0, 0]], radius=0.1, strength=0.01, spacing=1e-9),
                 lambda: engine.brick_stroke("rock", [[0, 0, 0], [1, 0, 0]], radius=0.1, strength=0.01,
                                             spacing=1e-310),
                 lambda: engine.bricks_from_field("box", "rock"),
                 lambda: engine.bricks_from_field("nope", "other")):
        with pytest.raises(CommandError):
            call()
    assert _store(engine) == before and len(engine.get_history()["undo"]) == steps


def test_undo_pays_only_for_the_pages_a_step_changed(engine):
    whole = engine.brick_gen("rock").nbytes()
    engine.add_marker(5, "unrelated")  # the oldest step holding the baked store pays for it, once
    engine.add_marker(6, "unrelated")
    assert engine._undo[-2][1].brick_bytes == 0 == engine._undo[-1][1].brick_bytes  # the live scene holds it
    engine.brick_stroke("rock", [[0.0, 0.5, 0.0]], radius=0.08, strength=0.02)
    engine.brick_stroke("rock", [[0.0, -0.5, 0.0]], radius=0.08, strength=0.02)
    steps = [d for _, d in engine._undo]
    assert 0 < steps[-1].brick_bytes < whole / 4  # the first stroke's pages
    assert steps[-2].brick_bytes == 0  # it holds the baked store, which an older step pays for
    # pages the live scene still holds cost the history nothing: the whole history is the two strokes' pages
    assert sum(d.brick_bytes for d in steps) < whole / 2
    # a memory limit drops the oldest steps, never the newest, and the generations they alone held go too
    engine.set_undo_limits(memory_mb=(steps[-1].brick_bytes + 4096) / 2**20)
    assert len(engine._undo) == 1
    assert len(engine._gens) == 2  # the live store and the newest step's


def test_scenes_save_stores_by_hash_beside_the_file(engine, tmp_path):
    engine.brick_edit("rock", DAB, "subtract")
    p = tmp_path / "shot.orrun"
    engine.save_scene(str(p))
    data = json.loads(p.read_text())
    assert data["format"]["version"] == fileformat.FORMAT_VERSION
    assert data["bricks"] == engine.list_bricks()
    folder = tmp_path / "shot.orrun.bricks"
    assert (folder / (_store(engine)[7:] + ".json")).exists()
    n = len(list((folder / "chunks").iterdir()))
    # a stroke then a save writes only the chunks the stroke changed, and drops the store no file uses
    engine.brick_stroke("rock", [[0.0, 0.5, 0.0]], radius=0.06, strength=0.02)
    engine.save_scene(str(p))
    assert len(list(folder.glob("*.json"))) == 1
    assert len(list((folder / "chunks").iterdir())) < 2 * n
    other = Engine()
    out = other.load_scene(str(p))
    assert out["upgraded"] == [] and other.list_bricks() == engine.list_bricks()
    assert other.brick_gen("rock").hash() == _store(engine)
    next((folder / "chunks").iterdir()).unlink()
    with pytest.raises(CommandError, match="rock"):
        Engine().load_scene(str(p))


def test_older_versions_of_a_file_keep_their_stores(engine, tmp_path):
    engine.save_versions = 2
    p = tmp_path / "shot.orrun"
    engine.save_scene(str(p))
    first = _store(engine)
    engine.brick_edit("rock", DAB, "subtract")
    engine.save_scene(str(p))
    assert (tmp_path / "shot.orrun.bricks" / (first[7:] + ".json")).exists()
    old = Engine()
    old.load_scene(str(tmp_path / "shot.orrun1"))  # an older version opens with the stores it saved
    assert old.brick_gen("rock").hash() == first


def test_a_crash_recovers_the_bricks(engine, tmp_path):
    rec = tmp_path / "recover.json"
    engine.enable_autosave(rec)
    engine.brick_edit("rock", DAB, "subtract")
    assert engine.flush_autosave()
    back = Engine.recover(rec)
    assert back.list_bricks() == engine.list_bricks()
    assert back.brick_gen("rock").hash() == _store(engine)
    back.disable_autosave(delete=False)
    engine.disable_autosave()
    assert not (tmp_path / "recover.json.bricks").exists()


def test_a_format_8_scene_opens_with_no_brick_objects(tmp_path):
    old = {"format": {"name": "orrun-scene", "version": 8, "app": "0.1.0"}, "settings": {}}
    p = tmp_path / "old.orrun"
    p.write_text(json.dumps(old))
    e = Engine()
    out = e.load_scene(str(p))
    assert any("brick objects" in s for s in out["upgraded"])
    assert e.list_bricks() == []


def test_a_hand_edited_brick_list_is_refused(tmp_path):
    p = tmp_path / "bad.orrun"
    for bricks in ([{"name": "a", "store": "../x"}], [{"name": "a"}],
                   [{"name": "a", "store": "sha256:" + "0" * 64}] * 2):
        p.write_text(json.dumps({"format": fileformat.header("0.1.0"), "bricks": bricks}))
        with pytest.raises(CommandError):
            Engine().load_scene(str(p))
