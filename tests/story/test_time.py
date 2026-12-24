# SPDX-License-Identifier: GPL-3.0-or-later
"""When each card shows what: lengths, changes, speed, holds, splitting."""

from __future__ import annotations

import math

import pytest

from orrunfx.core.commands import CommandError
from orrunfx.story import model as M


def order(e) -> list[int]:
    """The number of the source picture at each of the story's frames."""
    lay = M.layout(e.story.story)
    return [M.picked(s, i - s.at, lay.fps)[0] for i in range(lay.frames) for s in lay.showing(i)[-1:]]


def test_a_story_is_as_long_as_its_cards_less_what_overlaps(engine):
    e = engine
    e.story_add("a.png", seconds=2)
    e.story_add("v.mkv", change="crossfade", change_seconds=0.5)
    e.story_add("row_####.png")
    got = e.story_info()
    assert got["frames"] == 48 + 48 - 12 + 30
    assert [c["start"] for c in got["cards"]] == [0.0, 1.5, 3.5]


def test_never_three_cards_at_once(engine):
    e = engine
    for _ in range(4):
        e.story_add("a.png", seconds=1, change="crossfade", change_seconds=5)
    lay = M.layout(e.story.story)
    assert max(len(lay.showing(i)) for i in range(lay.frames)) == 2
    assert all(lay.showing(i) for i in range(lay.frames))


@pytest.mark.parametrize(("settings", "want"), [
    ({}, list(range(10, 40))),
    ({"first": 12, "last": 15}, [12, 13, 14, 15]),
    ({"speed": 2.0}, list(range(10, 40, 2))),
    ({"last": 12, "speed": 0.5}, [10, 10, 11, 11, 12, 12]),
    ({"last": 13, "reverse": True}, [13, 12, 11, 10]),
    ({"last": 12, "hold_start": 2 / 24, "hold_end": 3 / 24}, [10, 10, 10, 11, 12, 12, 12, 12]),
    ({"last": 17, "strobe": 4}, [10] * 4 + [14] * 4),
    ({"last": 15, "pictures_a_second": 12}, [10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15]),
    ({"retime": "0:0 0.25:0.25 0.5:0.25 0.75:0.5"}, [*range(10, 16), *[16] * 6, *range(16, 22)]),
])  # fmt: skip
def test_which_picture_shows_when(engine, settings, want):
    engine.story_add("row_####.png", **settings)
    assert order(engine) == want


def test_blending_mixes_the_two_pictures_it_is_between(engine):
    engine.story_add("row_####.png", speed=0.25, blend_frames=True)
    lay = M.layout(engine.story.story)
    got = [M.picked(lay.slots[0], j, 24) for j in range(5)]
    assert [(a, b, round(m, 6)) for a, b, m in got] == [(10, 11, 0), (10, 11, 0.25), (10, 11, 0.5), (10, 11, 0.75), (11, 12, 0)]


@pytest.mark.parametrize("settings", [
    {}, {"speed": 0.5}, {"speed": 3.0}, {"reverse": True}, {"hold_start": 0.3, "hold_end": 0.4}, {"retime": "0:0 0.5:0.2 1.5:1.2"},
    {"retime": "0:0 0.5:0.2 1.5:1.2", "retime_smooth": True}, {"reverse": True, "speed": 0.7, "hold_end": 0.5}])  # fmt: skip
@pytest.mark.parametrize("part", [0.1, 0.37, 0.5, 0.93])
def test_a_split_card_plays_as_it_did(engine, settings, part):
    e = engine
    e.story_add("row_####.png", **settings)
    before = order(e)
    at = round(part * len(before))
    if not 0 < at < len(before):
        return
    new = e.story_split("card1", at / 24)
    assert new["id"] == "card2"
    assert order(e) == before
    assert M.layout(e.story.story).slots[0].n == at


def test_split_carries_what_is_on_the_card_and_its_keys(engine):
    e = engine
    e.story_add("a.png", seconds=4)
    e.story_change("card1", keys={"zoom": "0:1 4:3"})
    e.story_text("early", card="card1", start=0.5, seconds=1.5)
    e.story_text("late", card="card1", start=3)
    e.story_sound("tone.wav", card="card1", start=3.5)
    e.story_subtitle("said", 2.5, card="card1")
    starts = [x["starts_at"] for k in ("texts", "sounds", "subtitles") for x in e.story_info()[k]]
    e.story_split("card1", 2.0)
    s = e.story_info()
    assert [x["card"] for x in s["texts"]] == ["card1", "card2"]
    assert [x["starts_at"] for k in ("texts", "sounds", "subtitles") for x in s[k]] == starts
    a, b = e.story.story.cards
    k = M.value(a["keys"]["zoom"], 3.0)
    assert math.isclose(k, M.value(b["keys"]["zoom"], 1.0), rel_tol=1e-9)


def test_order_undo_copy_and_locks(engine):
    e = engine
    for n in ("one", "two", "three"):
        e.story_add("a.png", name=n)
    assert e.story_move("one", -1)["order"] == ["card2", "card3", "card1"]
    e.story_undo()
    assert [c["id"] for c in e.story_info()["cards"]] == ["card1", "card2", "card3"]
    e.story_redo()
    assert e.story_info()["cards"][-1]["name"] == "one"
    e.story_change("one", lock=True)
    with pytest.raises(CommandError, match="locked"):
        e.story_change("one", zoom=2.0)
    with pytest.raises(CommandError, match="locked"):
        e.story_remove("one")
    e.story_change("one", lock=False)
    e.story_text("hi", card="one")
    new = e.story_duplicate("one")["id"]
    assert [t["card"] for t in e.story_info()["texts"]] == ["card1", new]
    assert set(e.story_remove(new)["removed"]) == {new, "text2"}
    e.story_change("one", mute=True)
    assert e.story_info()["seconds"] == 8.0


def test_a_refused_change_leaves_the_story_alone(engine):
    e = engine
    e.story_add("row_####.png")
    before = e.story.story.to_dict()
    for f in (lambda: e.story_change("card1", first=20, last=12), lambda: e.story_change("card1", nonsense=1), lambda: e.story_change("card1", zoom=float("nan")),
              lambda: e.story_change("card1", keys={"fit": "0:1"}), lambda: e.story_change("card1", crop_left=0.6, crop_right=0.6), lambda: e.story_add("nowhere.png"),
              lambda: e.story_add("notes.txt"), lambda: e.story_split("card1", 0.0), lambda: e.story_change("card1", background="red"), lambda: e.story_text("x", card="card9")):  # fmt: skip
        with pytest.raises(CommandError):
            f()
    assert e.story.story.to_dict() == before


@pytest.mark.parametrize(("file", "settings", "side", "by", "want"), [
    ("row_####.png", {}, "start", 0.25, {"first": 16}),
    ("row_####.png", {}, "end", -0.25, {"last": 33}),
    ("row_####.png", {}, "end", 9.0, {"last": 39}),
    ("row_####.png", {}, "start", -9.0, {"first": 10}),
    ("row_####.png", {"speed": 2.0}, "end", -0.25, {"last": 27}),
    ("row_####.png", {"reverse": True}, "start", 0.25, {"last": 33}),
    ("v.mkv", {}, "start", 0.5, {"from": 0.5}),
    ("v.mkv", {}, "end", -0.5, {"to": 1.5}),
    ("v.mkv", {"to": 1.0}, "end", 5.0, {"to": 0.0}),
    ("a.png", {"seconds": 2.0}, "end", 1.0, {"seconds": 3.0}),
    ("a.png", {"seconds": 2.0}, "start", 9.0, {"seconds": round(1 / 24, 6)}),
])  # fmt: skip
def test_pulling_an_edge(engine, file, settings, side, by, want):
    engine.story_add(file, **settings)
    engine.story.trim("card1", side, by)
    s = M.full(engine.story.story.cards[0])
    assert {k: s[k] for k in want} == pytest.approx(want, abs=0.01)  # (the file is 8 ms longer than its pictures)


def test_pulling_the_start_of_a_sound_keeps_it_in_step(engine):
    e = engine
    e.story_add(seconds=4)
    e.story_sound("tone.wav", start=1.0)
    e.story.trim("sound1", "start", 0.5)
    s = M.full(e.story.story.sounds[0])
    assert (s["start"], s["from"], s["seconds"]) == (1.5, 0.5, 1.5)
