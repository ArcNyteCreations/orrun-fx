# SPDX-License-Identifier: GPL-3.0-or-later
"""The quick picture of a whole-object change beside the fine cook (docs/plans/painter-instant.md)."""

import copy
import threading

import numpy as np
import pytest

from orrunfx.core.commands import Engine

pytest.importorskip("slangpy")

HUE = {"kind": "filter", "filter": {"op": "hue", "hue": 120.0}}
BLUR = {"kind": "filter", "filter": {"op": "blur", "size": 0.004}}


def _dab(x, y, r=0.012):
    return {"dabs": [[x, y, 0.05, r, 0.6, 1.0]], "channels": {"albedo": [0.9, 0.1, 0.1], "roughness": 0.2}}


@pytest.fixture
def box(monkeypatch):
    """(paint, picture, stack): both cook a stack on one box at 16 texels a tile; what is kept is empty."""
    from orrunfx.paint import node as PN
    from orrunfx.paint import quick
    from orrunfx.paint.gpu import gpu

    try:
        gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))
    monkeypatch.setattr(quick, "WORTH", 1)
    monkeypatch.setattr(PN, "BATCH", 1 << 12)
    PN._DONE.clear()
    quick._DONE.clear()
    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1], "corner_radius": 0.01})
    f = e.field("b")
    stack = [{"channels": {"albedo": {"value": [0.2, 0.5, 0.2]}}}, {"kind": "paint", "name": "p", "strokes": [_dab(0, 0)]}]
    return (lambda s: PN.paint_field(f, PN.parse(s), 64, 16, s)), (lambda s: quick.picture(f, PN.parse(s), 64, 16, s)), stack


def _same(a, b) -> None:
    for la, lb in zip(a.levels, b.levels, strict=True):
        assert set(la.tiles) == set(lb.tiles)
        for n in la.tiles:
            assert np.array_equal(la.tiles[n], lb.tiles[n]), n


def _fresh(paint, stack):
    from orrunfx.paint import node as PN

    PN._DONE.clear()
    PN._SAMPLES.clear()
    return paint(stack)


def test_the_picture_has_the_fine_ones_tiles_at_8_texels(box):
    from orrunfx.paint.quick import NotNeeded

    paint, picture, stack = box
    with pytest.raises(NotNeeded):
        picture(stack)  # nothing cooked before
    paint(stack)
    with pytest.raises(NotNeeded):  # a brush stroke cooks its few tiles only
        picture([stack[0], {**stack[1], "strokes": [_dab(0, 0), _dab(0.05, 0.03)]}])
    more = [*stack, HUE]
    q, fine = picture(more), paint(more)
    assert (q.tile_channels["colour"].r, fine.tile_channels["colour"].r) == (8, 16)
    for a, b in zip(q.levels, fine.levels, strict=True):
        assert np.array_equal(a.facing, b.facing) and np.array_equal(a.tile_first, b.tile_first)
    _same(fine, _fresh(paint, more))


@pytest.mark.parametrize("extra", [HUE, BLUR], ids=["in batches", "all at once"])
def test_another_change_stops_the_cook_and_an_unrelated_one_does_not(box, extra):
    from orrunfx.paint import quick

    paint, picture, stack = box
    paint(stack)
    one, two = [*stack, extra], [*stack, {**extra, "opacity": 0.5}]
    stroked = copy.deepcopy(one)
    stroked[1]["strokes"].append(_dab(0.05, 0.03))
    todo, shown = [], []

    def ask():
        if not todo:
            return False
        s = todo.pop()
        if s is not None:
            shown.append(picture(s))
        return True

    todo.append(None)  # a change that has nothing to do with this object's paint
    with quick.giving_way(ask):
        first = paint(one)
    assert not todo and not shown
    paint(stack)
    if extra is HUE:  # strokes are patched in afterwards
        todo.append(stroked)
        with quick.giving_way(ask):
            _same(paint(one), first)
        assert len(shown) == 1
        paint(stack)
    todo.append(two)
    with quick.giving_way(ask), pytest.raises(quick.Superseded):
        paint(one)
    _same(paint(two), _fresh(paint, two))


def test_a_picture_goes_between_the_steps_of_another_threads_cook(box, monkeypatch):
    """A script's fine cook has nobody to ask: the view's thread is let in all the same."""
    from orrunfx.paint import node as PN

    paint, picture, stack = box
    paint(stack)
    one, two = [*stack, HUE], [*stack, {**HUE, "opacity": 0.5}]
    order, begun, run = [], threading.Event(), PN._run_batches

    def noted(field, s, *a):
        if s.parts[0].r == 16:
            begun.set()
            assert waits.wait(30)
        run(field, s, *a)
        order.append(s.parts[0].r)

    monkeypatch.setattr(PN, "_run_batches", noted)
    waits, got = threading.Event(), []
    t = threading.Thread(target=lambda: got.append(paint(one)))
    t.start()
    assert begun.wait(30)
    u = threading.Thread(target=lambda: got.append(picture(two)))
    u.start()
    from orrunfx.paint import quick

    while not quick._queue:
        assert u.is_alive()
    waits.set()
    t.join(120)
    u.join(120)
    assert order == [8, 16] and len(got) == 2
    fine = next(g for g in got if g.tile_channels["colour"].r == 16)
    _same(fine, _fresh(paint, one))


def test_quick_field_cooks_nothing_but_paint(monkeypatch):
    """Nothing under the paint is worked out for a quick picture, and an unpainted field asks for none."""
    from orrunfx.core import nodegraph as G

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1]})
    g = e.scene.graph
    assert not e.paints("b", g)
    n = e.paint_smart_material("b", "chipped_paint")["node"]
    g = e.scene.graph
    assert e.paints(n, g) and not e.paints("b", g)
    cooked, one = [], G._Run.cook_one
    monkeypatch.setattr(G._Run, "cook_one", lambda self, k, v: (cooked.append(k), one(self, k, v))[1])
    assert e.quick_field(n) is None and not cooked  # the box isn't cooked yet: its own cook comes first
    e.node_status()
    cooked.clear()
    e.quick_field(n, ready=True)
    assert "b" not in cooked and n in cooked


def test_status_keeps_what_was_done_when_the_paint_is_stopped(monkeypatch):
    from orrunfx.paint import node as PN
    from orrunfx.paint.quick import Superseded

    e = Engine()
    e.create_node("field_box", name="b", params={"size": [0.2, 0.16, 0.1]})
    e.paint_smart_material("b", "chipped_paint")

    def stop(*_a, **_k):
        raise Superseded

    monkeypatch.setattr(PN, "paint_field", stop)
    e._geo_cache.clear()
    with pytest.raises(Superseded):
        e.node_status()
    assert any("field" in v for v in e._geo_cache.values())


def test_a_stroke_under_a_blur_is_not_a_change_of_the_whole(box):
    """The fine cook patches it, so there is no coarse picture to flash up first."""
    from orrunfx.paint.quick import NotNeeded

    paint, picture, stack = box
    paint([*stack, BLUR])
    more = [stack[0], {**stack[1], "strokes": [_dab(0, 0), _dab(0.05, 0.03)]}, BLUR]
    with pytest.raises(NotNeeded):
        picture(more)


def test_an_undone_change_stops_its_cook(box):
    """The undone state has its paint already, so it makes no picture; what cooks is wanted no more all the same."""
    from orrunfx.paint import quick

    paint, _picture, stack = box
    paint(stack)
    with quick.giving_way(lambda: True, lambda node: node != "p"):
        paint(stack)
        quick.at_node("p")
        with pytest.raises(quick.Superseded):
            paint([*stack, HUE])
    _same(paint([*stack, HUE]), _fresh(paint, [*stack, HUE]))


def test_a_smudge_that_misses_the_object_changes_nothing(box):
    paint, _picture, stack = box
    off = {"dabs": [[3.0, 3.0, 3.0, 0.01, 0.6, 1.0]], "op": "smudge", "strength": 0.8}
    want = paint(stack)
    _same(_fresh(paint, [stack[0], {**stack[1], "strokes": [_dab(0, 0), off]}]), want)
