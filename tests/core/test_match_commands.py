# SPDX-License-Identifier: GPL-3.0-or-later
"""The Match Points commands and their place in the scene file (docs/plans/match-points.md)."""

import json
from pathlib import Path

import orrunfx_match_bodies as B
import pytest

from orrunfx.core.commands import CommandError, Engine

OLD = Path(__file__).resolve().parents[1] / "data" / "scenes" / "format21-before-matches.orrun"


@pytest.fixture
def files(tmp_path):
    return (B.write(tmp_path / "keep.obj", *B.torso(0.012, **B.KEEP)),
            B.write(tmp_path / "take.obj", *B.torso(0.010, **B.TAKE)))


@pytest.fixture
def engine(files):
    e = Engine()
    e.match_start("m", str(files[0]), str(files[1]))
    return e


def test_points_are_undo_steps_and_survive_the_file(engine, tmp_path):
    e = engine
    first = e.get_match("m")["next"]
    assert first == {"name": "neck_notch", "side": "a"}
    e.match_set_point("m", "neck_notch", "a", [0, 1.38, 0.1])
    e.match_set_point("m", "neck_notch", "b", [0, 1.39, 0.1])
    assert e.get_match("m")["next"] == {"name": "left_shoulder", "side": "a"}
    e.undo()
    assert e.get_match("m")["next"] == {"name": "neck_notch", "side": "b"}
    e.redo()
    held = json.loads(json.dumps(e.scene.matches))
    e.save_scene(str(tmp_path / "s.orrun"))
    other = Engine()
    other.load_scene(str(tmp_path / "s.orrun"))
    assert other.scene.matches == held
    e.match_remove_point("m", "neck_notch", "b")
    assert set(e.scene.matches[0]["points"]["neck_notch"]) == {"a"}
    e.match_remove("m")
    assert e.get_match() == {"matches": [], "lists": {"chest": "Breasts", "mouth": "Lips"}}


def test_a_file_from_before_matches_opens():
    e = Engine()
    e.load_scene(str(OLD))
    assert e.scene.matches == [] and "crate" in e.scene.object_names()


@pytest.mark.parametrize("version", [22, 28])
def test_a_file_from_before_lips_keeps_its_match(version):
    e = Engine()
    e.load_scene(str(OLD.with_name(f"format{version}-chest-match.orrun")))
    m = e.scene.matches[0]
    assert m["list"] == "chest" and set(m["points"]["left_nipple"]) == {"a", "b"}


def test_height_sets_the_scale(engine):
    engine.match_set_height("m", "b", 1.75)
    m = engine.scene.matches[0]
    assert m["b"]["scale"] == pytest.approx(1.75 / 1.7) and m["a"]["scale"] == 1.0


@pytest.mark.parametrize("call, why", [
    (lambda e: e.match_set_point("m", "tail", "a", [0, 0, 0]), "no point"),
    (lambda e: e.match_set_point("m", "navel", "c", [0, 0, 0]), "side"),
    (lambda e: e.match_set_point("m", "navel", "a", [0, 0]), "three numbers"),
    (lambda e: e.match_set_point("other", "navel", "a", [0, 0, 0]), "no match named"),
    (lambda e: e.match_check("m"), "not every point is placed"),
    (lambda e: e.match_transfer("m", "out.txt"), "obj"),
    (lambda e: e.match_transfer("m", "out.obj", part="ears"), "part is one of"),
    (lambda e: e.match_transfer("m", "out.obj", part="nipples", size=3.0), "size is"),
    (lambda e: e.match_transfer("m", "out.obj", size=0.8), "size is"),
    (lambda e: e.match_transfer("m", "out.obj", smooth=9), "smooth is"),
    (lambda e: e.match_set_height("m", "a", 0), "height"),
    (lambda e: e.match_start("m", "x.obj", "y.obj"), "already exists"),
    (lambda e: e.match_start("n", "missing.obj", "y.obj"), "could not read")])
def test_mistakes_are_refused_in_words(engine, call, why):
    before = json.dumps(engine.scene.matches)
    with pytest.raises(CommandError, match=why):
        call(engine)
    assert json.dumps(engine.scene.matches) == before


def test_a_changed_body_file_is_refused(engine, files):
    for k, p in B.places(**B.KEEP).items():
        engine.match_set_point("m", k, "a", p.tolist())
        engine.match_set_point("m", k, "b", p.tolist())
    files[1].write_text(files[1].read_text() + "# edited\n")
    with pytest.raises(CommandError, match="has changed"):
        engine.match_check("m")


def test_a_failed_check_blocks_the_transfer_unless_asked(engine, tmp_path):
    a, b = B.places(**B.KEEP), B.places(**B.TAKE)
    b["left_nipple"] = b["left_nipple"] + [0.03, 0, 0]
    for k in a:
        engine.match_set_point("m", k, "a", a[k].tolist())
        engine.match_set_point("m", k, "b", b[k].tolist())
    r = engine.match_check("m")
    assert not r["passed"] and r["fold_guides"] >= 6
    assert any(x["name"].startswith("left") for x in r["points"] if not x["passed"]) and r["doubts"]
    out = tmp_path / "out.obj"
    with pytest.raises(CommandError, match="check failed"):
        engine.match_transfer("m", str(out))
    assert not out.exists()
    got = engine.match_transfer("m", str(out), even_if_off=True)
    assert out.is_file() and got["check"]["passed"] is False
    keep = Path(engine.scene.matches[0]["a"]["path"])
    keep.write_text(keep.read_text() + "# edited after the check\n")
    with pytest.raises(CommandError, match="has changed"):
        engine.match_transfer("m", str(tmp_path / "again.obj"), even_if_off=True)


def test_lips_are_matched_checked_and_moved(tmp_path):
    keep = B.write(tmp_path / "keep.obj", *B.face(0.004, **B.FACE_KEEP))
    take = B.write(tmp_path / "take.obj", *B.face(0.003, **B.FACE_TAKE))
    e = Engine()
    e.match_start("lips", str(keep), str(take), points="mouth")
    for side, shape in (("a", B.FACE_KEEP), ("b", B.FACE_TAKE)):
        for k, p in B.face_places(**shape).items():
            e.match_set_point("lips", k, side, p.tolist())
    r = e.match_check("lips")
    assert r["passed"] and r["list"] == "mouth"
    with pytest.raises(CommandError, match="chest match"):
        e.match_transfer("lips", str(tmp_path / "x.obj"), part="nipples")
    got = e.match_transfer("lips", str(tmp_path / "out.obj"))
    assert Path(got["path"]).is_file() and got["report"]["points_in_region"] > 0
    e.save_scene(str(tmp_path / "s.orrun"))
    other = Engine()
    other.load_scene(str(tmp_path / "s.orrun"))
    assert other.scene.matches == e.scene.matches
