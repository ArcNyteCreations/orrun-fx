# SPDX-License-Identifier: GPL-3.0-or-later
"""The story as a file and as a film: which frames get rendered, what comes out, stopping and going on, damaged files."""

from __future__ import annotations

import json
import os

import av
import pytest
from hypothesis import given
from hypothesis import settings as few
from hypothesis import strategies as st

from orrunfx.core.commands import CommandError, Engine, InternalError
from orrunfx.render import picture as P
from orrunfx.story import export as EX
from orrunfx.story import model as M
from orrunfx.story import shots as S


def rendered(scene):
    out = [f for c in scene.calls for f in c["frames"]]
    scene.calls.clear()
    return out


def test_scenes_render_once(engine, scene):
    e = engine
    e.story_add(str(scene.path), first=0, last=9)
    e.story_add(str(scene.path), first=20, last=24)
    assert e.story_export()["rendered"] == 15
    assert len(scene.calls) == 1, "one simulation for both"
    assert rendered(scene) == [*range(10), *range(20, 25)]
    e.story_move("card2", 0)
    e.story_change("card1", last=6, brightness=0.5, speed=0.5)
    e.story_text("Hi")
    e.story_add(seconds=0.5, text="Title")
    assert e.story_export()["rendered"] == 0
    e.story_change("card1", last=12)
    e.story_export()
    assert rendered(scene) == [10, 11, 12]
    e.story_change("card1", camera="", fit="stretch")
    assert e.story_export()["rendered"] == 0
    s = Engine()
    s.load_scene(str(scene.path))
    s.set_node_param("b", "size", [2.0, 1.0, 1.0])
    s.save_scene(str(scene.path))
    assert e.story_export()["rendered"] == 18


def test_how_a_scene_is_rendered(engine, scene, files):
    s = Engine()
    s.load_scene(str(scene.path))
    s.set_render_settings(width=128, height=54, percent=50, frame_step=3, burn_in=True, spp=77)
    s.save_scene(str(scene.path))
    e = engine
    e.story_add(str(scene.path), first=0, last=1)
    e.story_export()
    assert scene.calls[-1]["size"] == (64, 27)
    assert scene.calls[-1]["frames"] == [0, 1]
    assert scene.calls[-1]["spp"] == 0, "the scene's own"
    e.story_change("card1", fit="fill")
    e.story_set(samples=5, bits="16", video_codec="ffv1", output="deep.mkv")
    e.story_export()
    assert scene.calls[-1] == {"frames": [0, 1], "size": (86, 36), "spp": 5, "camera": "", "bits": "16"}
    e.story_set(draft_height=64, height=360, width=640)
    e.story_export(draft=True)
    assert scene.calls[-1]["size"][1] == 64
    assert scene.calls[-1]["spp"] == 16


def test_a_film_is_as_long_as_the_story_and_so_is_its_sound(engine, scene, files):
    e = engine
    e.story_add(text="One", seconds=1)
    e.story_add(str(scene.path), first=0, last=11, change="crossfade", change_seconds=0.25)
    e.story_add("v.mkv", change="wipe", change_seconds=0.5)
    e.story_add("a.png", seconds=0.5)
    e.story_subtitle("Hello", 0.2)
    got = e.story_export()
    assert got["frames"] == 24 + 12 - 6 + 48 - 5 + 12  # (the short shot keeps a frame to itself)
    for name in ("film.mp4", "film.srt"):
        assert (files / name).is_file()
    with av.open(got["output"]) as f:
        assert sum(1 for _ in f.decode(video=0)) == got["frames"]
    with av.open(got["output"]) as f:
        n = sum(a.samples for a in f.decode(audio=0))
    assert abs(n / 48_000 - got["seconds"]) <= 1 / 24
    assert not [p for p in os.listdir(files) if p.startswith(".")], "nothing half done is left"


def test_numbered_pictures_and_a_wav(engine, files):
    from orrunfx.audio import wav

    engine.story_add("v.mkv")
    got = engine.story_export("out/f_###.png")
    assert sorted(os.listdir(files / "out"))[:2] == ["f.wav", "f_000.png"]
    assert len(os.listdir(files / "out")) == 49
    assert len(wav.read(got["sound"])[0]) == 96_000
    assert P.whole_numbers(P.read_png(files / "out/f_010.png"), 8)[0, 0, 0] == 40


def test_stopping_keeps_what_is_done(engine, scene):
    e = engine
    e.story_add(str(scene.path), first=0, last=9)
    seen = []

    def stop():
        return len(seen) > 4

    with pytest.raises(S.Stopped):
        EX.export(e.story.story, e.story.path, progress=lambda d, n, m: seen.append(d), stopped=stop)
    rendered(scene)
    done = len(list((e.story.path.parent / "film.orrstory.frames").rglob("*.png")))
    assert 0 < done < 10
    assert not (e.story.path.parent / "film.mp4").exists()
    e.story_export()
    assert rendered(scene) == list(range(done, 10))


def test_progress_reaches_whoever_listens(engine, scene):
    from orrunfx.core import progress

    engine.story_add(str(scene.path), first=0, last=3)
    seen = []
    with progress.reporting(lambda d, n, m: seen.append((d, n))):
        engine.story_export()
    assert seen[0] == (0, 8)
    assert seen[-1] == (8, 8)
    assert sorted({d for d, _ in seen}) == list(range(9))


def test_without_the_app(engine, scene, files, capfd):
    from orrunfx.interchange.cli import main

    engine.story_add(text="Hi", seconds=0.5)
    engine.story_save()
    assert main(["story", str(files / "film.orrstory"), "--draft", "--out", str(files / "x.mp4")]) == 0
    assert json.loads(capfd.readouterr().out)["frames"] == 12
    (files / "stop").touch()
    assert main(["story", str(files / "film.orrstory"), "--stop-file", str(files / "stop")]) == 1
    assert "stopped" in capfd.readouterr().out


def test_unused_frames_can_go(engine, scene):
    e = engine
    e.story_add(str(scene.path), first=0, last=3)
    e.story_export()
    e.story_set(samples=9)
    e.story_export()
    assert S.Shots(e.story.story, e.story.path).clear() == 4
    assert e.story_export()["rendered"] == 0


def test_stills_and_a_look(engine, scene, files):
    e = engine
    e.story_add(str(scene.path), first=0, last=8)
    e.story_add(text="Hi", seconds=1)
    got = EX.stills(e.story.story, e.story.path)
    assert rendered(scene) == [4]
    assert all(p.is_file() for p in got.values())
    out = e.story_picture(0.0, str(files / "p.png"))
    assert out["rendered"] == 1
    with pytest.raises(CommandError, match="seconds long"):
        e.story_picture(99.0, str(files / "p.png"))


def test_the_file_moves_with_what_it_names(engine, files, tmp_path_factory):
    e = engine
    e.story_add("a.png")
    e.story_sound("tone.wav")
    far = tmp_path_factory.mktemp("far")
    e.story_save(str(far / "copy"))
    again = Engine()
    info = again.story_open(str(far / "copy.orrstory"))
    assert "missing_files" not in info
    assert info["cards"][0]["settings"] == {}
    e.story_undo()
    e.story_undo()
    e.story_redo()
    assert "missing_files" not in e.story_info()
    os.rename(files / "a.png", files / "z.png")
    assert e.story_info()["missing_files"] == ["card1"]
    with pytest.raises(CommandError, match=r"card1.*a\.png"):
        e.story_export()


def test_a_film_never_lands_on_what_it_is_made_of(engine):
    engine.story_add("v.mkv")
    with pytest.raises(CommandError, match="own files"):
        engine.story_export("v.mkv")
    with pytest.raises(CommandError, match="numbered pictures"):
        engine.story_export("film.txt")


def test_every_setting_of_the_story_is_kept(engine):
    from orrunfx.story import options as O

    e = engine
    want = {}
    for k, o in O.STORY.items():
        s = o.spec
        want[k] = "x.mp4" if k == "output" else (not o.default) if s.toggle else next(c for c in s.choices if c != o.default) if s.choices else type(o.default)(s.min + 1)
    e.story_set(**want)
    e.story_save()
    b = Engine().story_open(str(e.story.path))
    assert b["settings"] == want


JSON = st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5), lambda x: st.lists(x, max_size=3) | st.dictionaries(st.text(max_size=5), x, max_size=3), max_leaves=6)


@few(max_examples=150, deadline=None)
@given(st.data())
def test_damaged_stories_are_refused_with_a_reason(data):
    s = M.Story()
    s.cards = [{"id": "card1", "kind": "title", "name": "", "file": "", "settings": {"text": "Hi"}, "keys": {"size": "0:1 2:3"}, "facts": {}},
               {"id": "card2", "kind": "video", "name": "v", "file": "v.mp4", "settings": {"speed": 2.0}, "keys": {}, "facts": {"fps": 24.0, "seconds": 2.0}}]  # fmt: skip
    s.texts = [{"id": "text1", "card": "card1", "settings": {"text": "x"}, "keys": {}}]
    s.subtitles = [{"id": "subtitle1", "card": "", "start": 0.0, "seconds": 1.0, "text": "x"}]
    d = json.loads(json.dumps(s.to_dict()))
    at = d
    while True:
        keys = list(at) if isinstance(at, dict) else list(range(len(at)))
        k = data.draw(st.sampled_from(keys))
        if isinstance(at[k], (dict, list)) and at[k] and data.draw(st.booleans()):
            at = at[k]
            continue
        at[k] = data.draw(JSON)
        break
    try:
        got = M.Story.from_dict(d)
    except M.StoryError as e:
        assert str(e)
    else:
        M.subtitles(got)
        json.dumps(got.to_dict(), allow_nan=False)


ARGS = st.none() | st.booleans() | st.integers(-3, 10**9) | st.floats() | st.text(max_size=8) | st.sampled_from(["card1", "text1", "0:0 1:1", "#ffffff", "wipe"]) | st.dictionaries(st.sampled_from(["zoom", "fit", "size"]), st.text(max_size=5), max_size=2)


@few(max_examples=200, deadline=None)
@given(st.data())
def test_commands_with_any_arguments(data):
    import inspect

    from orrunfx.story.options import CARDS

    e = Engine()
    e.story_new()
    e.story_add(text="Hi")
    e.story_text("Ho", card="card1")
    names = ["story_new", "story_info", "story_options", "story_add", "story_text", "story_subtitle", "story_set", "story_change", "story_move", "story_split", "story_duplicate", "story_remove",
             "story_undo", "story_redo", "story_export", "story_picture", "story_open", "story_exchange"]  # fmt: skip
    for _ in range(data.draw(st.integers(1, 5))):
        name = data.draw(st.sampled_from(names))
        p = [k for k, v in inspect.signature(getattr(Engine, name)).parameters.items() if k != "self" and v.kind != v.VAR_KEYWORD and k not in ("path", "output")]
        kw = {k: data.draw(ARGS) for k in p if data.draw(st.booleans())}
        if name in ("story_add", "story_change", "story_text"):
            kw.update(data.draw(st.dictionaries(st.sampled_from(sorted(CARDS["title"])), ARGS, max_size=2)))
        before = e.story.story.to_dict()
        try:
            getattr(e, name)(**kw)
        except CommandError as err:
            assert not isinstance(err, InternalError), f"{name}({kw}): {err}"
            assert e.story.story.to_dict() == before
        e.story.story.check()
