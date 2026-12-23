# SPDX-License-Identifier: GPL-3.0-or-later
"""How Rendered takes a quick picture of the paint (docs/plans/painter-instant.md): without a GPU, on stand-ins."""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("orrunrender.slang.viewport")

R = pytest.importorskip("orrunfx.app.vk.rendered")


class Paint:
    def __init__(self, ref):
        self.ref, self.unpainted = ref, object()


class Up:
    """A renderer that is up; ``takes``: whether painted tiles fit in it."""

    def __init__(self, takes):
        self.takes, self.got, self.rf, self.cut, self.released = takes, [], type("F", (), {})(), (), False

    def retile(self, sc, plan=None, film=True):
        self.got.append((sc, plan, film))
        return self.takes

    def release(self):
        self.released = True


def _rendered(takes):
    cls = next(c for c in vars(R).values() if isinstance(c, type) and hasattr(c, "_adopt"))
    got = cls(None)
    got.sv, got.key = Up(takes), ("fields", "store", Paint("a"), None, None)
    return got


def test_a_quick_picture_goes_in_with_its_own_plan():
    r = _rendered(True)
    up, key = r.sv, ("fields", "store", Paint("b-quick"), None, None)
    r._adopt(key, "scene", [], None, 0.0, ("ahead", "tiles"), soon=True)
    assert up.got == [("scene", ("ahead", "tiles"), False)], "and the film preview waits for the fine paint"
    r._adopt(("fields", "store", Paint("b"), None, None), "fine", [], None)
    assert up.got[-1] == ("fine", None, True) and r.retiled == 2


def test_a_quick_picture_that_does_not_fit_is_passed_over():
    r = _rendered(False)
    up, key = r.sv, ("shot", "frame", None, Paint("b-quick"))
    r._adopt(key, "scene", [], None, soon=True)
    assert r.sv is up and not up.released and r.key is key and r.failed is None


def test_a_dropped_scene_takes_its_plan_with_it():
    r = _rendered(True)
    r._ready = ("key", "scene", [], None, 0.0, ("old", "tiles"))
    r.cancel()
    r._adopt(("fields", "store", Paint("c"), None, None), "newer", [], None)
    assert r.sv.got == [("newer", None, True)]


def test_paint_is_seen_inside_a_shot(monkeypatch):
    live = type("Live", (), {"field": object()})
    a, b = live(), live()
    paint = {id(a): Paint("a"), id(b): Paint("b-quick")}
    monkeypatch.setattr(R, "painted", lambda x: paint.get(id(x)))
    old, new = ("shot", "snap", a, None, "look", frozenset("x")), ("shot", "snap", b, None, "look", frozenset("x"))
    assert R._only_paint(old, new) and R._quick(new) and not R._quick(old)
    assert not R._only_paint(old, ("shot", "other", b, None, "look", frozenset("x")))


def test_a_final_render_says_so_when_the_fine_paint_fails():
    from orrunfx.app.final_render import shot_from_view

    live = type("Live", (), {"finer": staticmethod(lambda: None)})()
    view = type("View", (), {"scene": None, "overlay_field": live, "snapshot": None, "camera": None})()
    with pytest.raises(ValueError, match="full detail"):
        shot_from_view(view, camera=object())
