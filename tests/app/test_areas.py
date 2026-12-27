"""Split areas as plain data: cutting, joining, swapping and sizing (app/areas.py)."""

import random

from orrunfx.app.areas import GAP, MIN_H, MIN_W, VIEW, Areas

ROOM = (100, 50, 1400, 800)
EDITORS = ("Timeline", "Graph", "Curves")


def filled(a: Areas, room=ROOM) -> None:
    """The areas and the borders between them cover the room exactly, with no overlap."""
    rects = list(a.rects(room).values()) + [r for _, r in a.borders(room).values()]
    assert sum(w * h for _, _, w, h in rects) == room[2] * room[3]
    for x, y, w, h in rects:
        assert x >= room[0] and y >= room[1] and x + w <= room[0] + room[2] and y + h <= room[1] + room[3]


def test_a_split_copies_the_view_and_a_close_gives_the_room_back():
    a = Areas()
    a.root.look = {"shading": "solid"}
    new = a.split(1, "x")
    assert [n.kind for n in a.leaves()] == [VIEW, VIEW] and new.look == {"shading": "solid"}
    new.look["shading"] = "lit"
    assert a.leaf(1).look == {"shading": "solid"}
    filled(a)
    assert a.close(new.id) and a.rects(ROOM) == {1: ROOM}
    assert not a.close(1)  # the last view stays


def test_an_editor_is_open_once_and_swaps_places():
    a = Areas()
    graph = a.split(1, "x", kind="Graph").id
    view = a.split(graph, "y").id
    assert a.split(1, "y", kind="Graph") is None
    assert a.show(view, "Graph")
    assert a.leaf(graph).kind == "Graph" and [n.id for n in a.leaves()] == [1, view, graph], "each keeps its id"
    a.close(view)
    assert not a.show(1, "Curves")  # it would leave no view


def test_join_needs_a_whole_shared_edge():
    a = Areas()
    right = a.split(1, "x").id
    low = a.split(right, "y").id
    assert a.beside(1, "right") is None and not a.join(1, right)
    assert a.beside(right, "down") == low and a.join(right, low)
    assert a.join(1, right) and a.single()


def test_join_across_two_cuts_keeps_the_right_one():
    a = Areas()  # a 2 x 2 grid cut into columns first
    b = a.split(1, "x").id
    c = a.split(1, "y").id
    d = a.split(b, "y").id
    a.leaf(1).look = {"me": 1}
    assert a.beside(1, "right") == b
    assert a.join(1, b)
    assert {n.id for n in a.leaves()} == {1, c, d} and a.leaf(1).look == {"me": 1}
    filled(a)


def test_a_border_drags_no_further_than_the_smallest_area():
    a = Areas()
    b = a.split(1, "x").id
    assert a.resize("", ROOM, 0)
    assert a.rects(ROOM)[1][2] == MIN_W
    a.resize("", ROOM, 9999)
    assert a.rects(ROOM)[b][2] == MIN_W
    a.resize("", ROOM, ROOM[0] + 500)
    assert a.rects(ROOM)[1][2] == 500
    assert a.at(ROOM, ROOM[0] + 500 + GAP, 60) == b and a.at(ROOM, ROOM[0] + 500, 60) is None


def test_random_edits_always_leave_a_whole_layout_that_saves():
    r = random.Random(4)
    for _ in range(60):
        a = Areas()
        for _ in range(25):
            ids = [n.id for n in a.leaves()]
            i, j = r.choice(ids), r.choice(ids)
            r.choice([lambda: a.split(i, r.choice("xy"), r.random(), r.choice([None, *EDITORS]), r.random() < 0.5),
                      lambda: a.close(i), lambda: a.join(i, j), lambda: a.swap(i, j),
                      lambda: a.show(i, r.choice([VIEW, *EDITORS])),
                      lambda: a.resize(r.choice(["", "a", "b", "ab"]), ROOM, r.uniform(0, 1500))])()
            assert a.views() and len(set(a.editors())) == len(a.editors())
            assert len({n.id for n in a.leaves()}) == len(a.leaves())
            filled(a)
            filled(a, (0, 0, 300, 160))  # smaller than its areas want
            back = Areas.from_json(a.to_json(), EDITORS)
            assert back is not None and back.to_json() == a.to_json()


def test_a_broken_save_reads_as_none():
    for text in ("", "[]", "{}", '{"id": 1, "kind": "Graph"}', '{"way": "z"}', '{"id": 1, "kind": "Gone"}'):
        assert Areas.from_json(text, EDITORS) is None
    assert MIN_H < MIN_W
