# SPDX-License-Identifier: GPL-3.0-or-later
"""What the review of the story found, each kept from coming back."""

import json
import shutil

import numpy as np
import pytest
from orrunfx_story import number

from orrunfx.core.commands import CommandError, Engine
from orrunfx.render import picture as P
from orrunfx.story import captions, export, shots
from orrunfx.story import model as M
from orrunfx.story.compose import Composer


def test_files_of_the_person_are_never_written_over(engine, files):
    e = engine
    e.story_add("a.png", seconds=0.5)
    shutil.copy(files / "tone.wav", files / "film.wav")
    (files / "film.srt").write_text("1\n00:00:00,000 --> 00:00:00,400\nmine\n", "utf-8")
    e.story_sound("film.wav")
    e.story_read_subtitles("film.srt")
    before = (files / "film.wav").read_bytes(), (files / "film.srt").read_bytes()
    got = e.story_export("film_####.png")
    assert ((files / "film.wav").read_bytes(), (files / "film.srt").read_bytes()) == before
    assert got["sound"].endswith("film_story.wav") and got["subtitles"].endswith("film_story.srt")
    assert e.story_export("film_####.png")["subtitles"] == got["subtitles"]  # its own it does write over
    e.story_add("film_####.png")
    with pytest.raises(CommandError, match="own files"):
        e.story_export("film_####.png")


def test_a_scenes_own_samples_render_it_again(engine, scene):
    e = engine
    e.story_add(str(scene.path), last=1)

    def folder(**kw):
        s = shots.Shots(e.story.story, e.story.path)
        return s.folder(e.story.story.cards[0])

    a = folder()
    data = json.loads(scene.path.read_text())
    data["render"]["spp"] = 7
    scene.path.write_text(json.dumps(data))
    b = folder()
    assert a != b
    e.story_set(samples=32)  # the story's own number: the scene's doesn't matter
    c = folder()
    data["render"]["spp"] = 9
    scene.path.write_text(json.dumps(data))
    assert folder() == c


def test_a_layer_under_a_layer_counts(files):
    inner = Engine()
    inner.create_node("box_mesh", "b", {})
    inner.save_scene(str(files / "c.orrun"))
    for up, low in (("b", "c"), ("a", "b")):
        d = json.loads((files / "c.orrun").read_text())
        d["compose"] = {"sublayers": [f"{low}.orrun"], "references": []}
        (files / f"{up}.orrun").write_text(json.dumps(d))
    was = shots.scene_mark(files / "a.orrun")
    inner.set_node_param("b", "size", [2.0, 1.0, 1.0])
    inner.save_scene(str(files / "c.orrun"))
    assert shots.scene_mark(files / "a.orrun") != was


def test_a_card_has_the_size_of_its_own_camera(engine, files):
    s = Engine()
    s.create_node("box_mesh", "b", {})
    s.create_camera(name="wide")
    s.create_camera(name="tall", use=False)
    s.set_node_param("tall", "width", 1080)
    s.set_node_param("tall", "height", 1920)
    s.save_scene(str(files / "two.orrun"))
    e = engine
    with pytest.raises(CommandError, match="no camera 'nobody'"):
        e.story_add("two.orrun", camera="nobody")
    e.story_add("two.orrun", camera="tall")
    size = lambda: tuple(e.story.story.cards[0]["facts"][k] for k in ("width", "height"))  # noqa: E731
    assert size() == (1080, 1920)
    e.story_change("card1", camera="wide")
    assert size() == (s.scene.render.width, s.scene.render.height)


def test_a_text_goes_on_over_a_cut(engine):
    e = engine
    e.story_add("a.png", seconds=4)
    e.story_text("Hello", card="card1", start=0, seconds=4, size=40)
    with Composer(e.story.copy(), e.story.base) as c:
        before = [c.frame(i) for i in (10, 47, 48, 60, 95)]
    e.story_split("card1", 2.0)
    with Composer(e.story.copy(), e.story.base) as c:
        for a, i in zip(before, (10, 47, 48, 60, 95), strict=True):
            assert np.array_equal(a, c.frame(i)), i


def test_a_font_that_is_not_there_is_refused_at_once(engine, scene):
    e = engine
    with pytest.raises(CommandError, match="Nope"):
        e.story_add(text="x", font="Nope")
    e.story_add(str(scene.path), last=2)
    e.story_add(text="x")
    e.story.story.cards[1]["settings"]["font"] = "Gone.ttf"
    with pytest.raises(CommandError, match="card2.*Gone.ttf"):
        e.story_export()
    assert scene.calls == []
    with pytest.raises(CommandError):
        e.story_text("x" * 2001)


def test_a_font_file_goes_by_the_storys_folder(engine, files, monkeypatch, tmp_path_factory):
    from orrunfx.core import letters as L

    (files / "fonts").mkdir()
    shutil.copy(L.own_files("Inter")[0], files / "fonts" / "Title.ttf")
    e = engine
    e.story_add(text="x", font="fonts/Title.ttf", seconds=0.25)
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    monkeypatch.chdir(elsewhere)
    assert e.story_export()["frames"] == 6
    e.story_save(str(files / "fonts" / "moved"))
    assert e.story.story.cards[0]["settings"]["font"] == "Title.ttf"
    assert e.story_export()["frames"] == 6


def test_a_repeating_sound_is_trimmed_from_where_it_ends(engine):
    e = engine
    e.story_add("a.png", seconds=20)
    e.story_sound("tone.wav", repeat=True)
    e.story.trim("sound1", "end", -1.0)
    assert M.full(e.story.story.sounds[0])["seconds"] == 19.0


def test_frames_that_did_not_cook_are_not_kept_when_it_is_stopped(engine, scene, monkeypatch):
    monkeypatch.setattr(Engine, "_not_cooked", lambda self, f: "broken" if f < 2 else "")

    def render_final(self, frames="", output="", spp=0, width=0, height=0, camera=""):
        from orrunfx.core import progress
        from orrunfx.render.orrun import frame_path

        for i, f in enumerate(map(int, frames.split(","))):
            P.write_png(frame_path(output, f), np.zeros((height, width, 3), np.uint8))
            progress.report(i + 1, 9, f"frame {f}: x")

    monkeypatch.setattr(Engine, "render_final", render_final)
    engine.story_add(str(scene.path), last=5)
    s = shots.Shots(engine.story.story, engine.story.path)
    seen = []
    with pytest.raises(shots.Stopped):
        s.render(s.missing(), lambda *a: seen.append(a), lambda: len(seen) > 4)
    kept = sorted(int(p.stem) for p in s.folder(engine.story.story.cards[0]).glob("*.png"))
    assert kept == [2, 3]


def test_a_crop_that_closes_leaves_a_pixel(engine):
    engine.story_add("a.png", seconds=2)
    engine.story_change("card1", keys={"crop_left": "0:0 1:1", "crop_right": "0:0 1:0.7"})
    with Composer(engine.story.copy(), engine.story.base) as c:
        assert c.frame(40).max() > 0.5


def test_a_missing_number_is_said_before_anything_renders(engine, files, scene):
    engine.story_add(str(scene.path), last=2)
    engine.story_add("row_####.png")
    (files / "row_0020.png").unlink()
    with pytest.raises(CommandError, match="row_0020.png"):
        engine.story_export()
    assert scene.calls == []


def test_a_story_written_by_hand_may_leave_things_out(files):
    d = M.Story().to_dict()
    d["cards"] = [{"id": "card1", "kind": "title"}]
    d["texts"], d["sounds"] = [{"id": "text1"}], [{"id": "sound1", "file": "tone.wav"}]
    d["subtitles"] = [{"id": "subtitle1", "start": 0, "seconds": 1, "text": "x"}]
    (files / "hand.orrstory").write_text(json.dumps(d))
    e = Engine()
    assert e.story_open(str(files / "hand.orrstory"))["texts"][0]["card"] == ""
    e.story_remove("card1")


def test_a_failed_script_takes_its_story_changes_back(engine):
    pytest.importorskip("pydantic_monty")
    e = engine
    e.story_add(text="first")
    before, steps = e.story.copy(), len(e.story.done)
    with pytest.raises(CommandError, match="undone"):
        e.run_script("story_add(text='a')\ncreate_node('no such thing')")
    assert e.story.story == before and len(e.story.done) == steps
    e.run_script("story_add(text='a')\nstory_add(text='b')", label="two")
    assert len(e.story.done) == steps + 1 and len(e.story.story.cards) == 3
    e.story_undo()
    assert e.story.story == before


def test_new_facts_are_true_of_the_steps_back_too(engine, files):
    e = engine
    e.story_add("a.png")
    e.story_set(volume=0.5)
    P.write_png(files / "a.png", np.repeat(number(3), 2, 1))
    s = e.story.copy()
    ids = export.refresh(s, files)
    e.story.learn({i: (s.find(i)[1]["file"], s.find(i)[1]["facts"]) for i in ids})
    e.story_undo()
    assert e.story.story.cards[0]["facts"]["width"] == 128


def test_captions_still_read_back(engine, files):
    rows = [(0.0, 1.0, "a"), (1.0, 2.0, "b")]
    assert captions.read(captions.write(files / "x.srt", rows)) == rows


def test_what_is_left_out_may_be_gone(engine, files):
    e = engine
    e.story_add("a.png", seconds=0.25)
    e.story_add("b.png")
    e.story_change("card2", mute=True)
    (files / "b.png").unlink()
    assert e.story_export()["frames"] == 6


def test_a_film_nobody_named_leaves_other_files_alone(engine, files):
    (files / "film.mp4").write_bytes(b"mine")
    engine.story_add("a.png", seconds=0.25)
    assert engine.story_export()["output"].endswith("film_story.mp4") and (files / "film.mp4").read_bytes() == b"mine"
    assert engine.story_export()["output"].endswith("film_story.mp4")
    assert engine.story_export("film.mp4")["output"].endswith("film.mp4")  # asked for by name


def test_webm_needs_no_setting(engine, files):
    engine.story_add("a.png", seconds=0.25)
    assert engine.story_export("x.webm")["frames"] == 6


def test_a_split_within_a_change_is_refused(engine):
    e = engine
    e.story_add("a.png", seconds=2)
    e.story_add("b.png", seconds=2, change="crossfade", change_seconds=0.8)
    for card, at in (("card1", 1.7), ("card2", 0.4)):
        with pytest.raises(CommandError, match="changing with the card"):
            e.story_split(card, at)
    frames = e.story_info()["frames"]
    e.story_split("card1", 0.9)
    e.story_split("card2", 1.0)
    assert e.story_info()["frames"] == frames


def test_words_in_angle_brackets_are_no_marks(files):
    rows = [(0.0, 1.0, "<sigh> Hello [i]you[/i]")]
    for name in ("x.srt", "x.vtt"):
        assert captions.read(captions.write(files / name, rows)) == rows


def test_a_locked_card_stays_where_it_is(engine):
    engine.story_add("a.png", lock=True)
    engine.story_add("b.png")
    with pytest.raises(CommandError, match="locked"):
        engine.story_move("card1", 1)
