# SPDX-License-Identifier: GPL-3.0-or-later
"""What a story's frames look like: every setting, every change from card to card, texts and subtitles."""

from __future__ import annotations

import math

import numpy as np
import pytest
from orrunfx_story import H, W, number, which

from orrunfx.render import picture as P
from orrunfx.story import draw as D
from orrunfx.story import model as M
from orrunfx.story import options as O
from orrunfx.story.compose import Composer


def film(e, i=0, **kw):
    with Composer(e.story.story, e.story.base, **kw) as c:
        return c.frame(i)


def test_a_card_at_rest_is_the_picture_itself(engine, files):
    engine.story_add("a.png")
    img = film(engine)
    assert np.array_equal(P.whole_numbers(img, 8), number(200))


def test_a_video_at_rest_is_its_own_pictures(engine):
    engine.story_add("v.mkv")
    with Composer(engine.story.story, engine.story.base) as c:
        got = [P.whole_numbers(c.frame(i), 8)[5, 5, 0] for i in (*range(48), 3, 40, 2)]
    assert np.abs(np.array(got, int) - np.array([4 * i for i in (*range(48), 3, 40, 2)])).max() <= 1


def test_resizing_a_flat_picture_keeps_it_flat_and_a_ramp_straight():
    s = {**O.defaults(O.PICTURE), "zoom": 1.7}
    flat = np.full((36, 64, 3), 0.37, np.float32)
    for kind in O.FILTERS:
        img, cover = D.place(flat, 100, 80, {**s, "filter": kind, "fit": "fill"})
        assert cover is None
        assert np.allclose(img, 0.37, atol=1e-5)
    ramp = np.repeat(np.linspace(0, 1, 64, dtype=np.float32)[None, :, None], 36, 0).repeat(3, 2)
    big, _ = D.place(ramp, 640, 360, O.defaults(O.PICTURE))
    want = np.interp((np.arange(640) + 0.5) / 10 - 0.5, np.arange(64), np.linspace(0, 1, 64))
    assert np.abs(big[180, 30:-30, 0] - want[30:-30]).max() < 2e-3
    small, _ = D.place(big, 64, 36, O.defaults(O.PICTURE))
    assert np.abs(small - ramp)[:, 2:-2].max() < 5e-3


def test_fit_fill_stretch_and_own_size():
    wide = np.ones((20, 80, 3), np.float32)
    s = O.defaults(O.PICTURE)
    _, cover = D.place(wide, 64, 36, s)
    assert cover is not None
    assert cover.sum() == pytest.approx(64 * 16)
    assert D.place(wide, 64, 36, {**s, "fit": "fill"})[1] is None
    assert D.place(wide, 64, 36, {**s, "fit": "stretch"})[1] is None
    _, own = D.place(wide[:, :30], 64, 36, {**s, "fit": "original"})
    assert own is not None
    assert own.sum() == 30 * 20


def test_a_quarter_turn_is_the_picture_turned():
    img = number(0)[:, :36].astype(np.float32) / 255
    out, cover = D.place(img, 36, 36, {**O.defaults(O.PICTURE), "turn": 90.0})
    assert np.abs(out[2:-2, 2:-2] - np.rot90(img)[2:-2, 2:-2]).max() < 5e-3
    assert cover is not None
    assert cover[1:-1, 1:-1].min() > 0.99


# -- changes ---------------------------------------------------------------------------------------------------------
def pair():
    r = np.random.default_rng(0)
    return r.random((H, W, 3), np.float32), r.random((H, W, 3), np.float32)


def setting(**kw):
    return {**O.defaults(O.PICTURE), **kw}


@pytest.mark.parametrize("kind", O.CHANGES[1:])
@pytest.mark.parametrize("angle", [0.0, 37.0, 90.0, 200.0])
def test_a_change_starts_as_one_picture_and_ends_as_the_other(kind, angle):
    a, b = pair()
    s = setting(change=kind, change_angle=angle)
    assert D.change(a, b, 0.0, s) is a
    assert D.change(a, b, 1.0, s) is b
    if "wipe" in kind or kind in ("iris", "clock"):
        for inward in (False, True):
            assert not D.wipe(kind, W, H, 0.0, angle, 0.1, inward).any()
            assert (D.wipe(kind, W, H, 1.0, angle, 0.1, inward) == 1).all()
            m = [D.wipe(kind, W, H, f, angle, 0.1, inward).mean() for f in np.linspace(0, 1, 9)]
            assert (np.diff(m) >= -1e-6).all()


def test_the_middle_of_a_crossfade_is_the_mean():
    a, b = pair()
    assert np.allclose(D.change(a, b, 0.5, setting(change="crossfade")), (a + b) / 2, atol=1e-6)
    light = D.change(a, b, 0.5, setting(change="light crossfade"))
    assert np.allclose(D.to_light(light), (D.to_light(a) + D.to_light(b)) / 2, atol=1e-4)
    dip = D.change(a, b, 0.5, setting(change="dip", change_colour="#ff0000"))
    assert np.allclose(dip, [1, 0, 0])


def test_wipes_are_what_a_pixel_by_pixel_reckoning_says():
    def side(kind, x, y, f, angle):
        """Whether the new picture shows at (x, y), y up, both from the middle, the height being 1."""
        half = 0.5 * W / H
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        far = max(abs(px * c + py * s) for px in (-half, half) for py in (-0.5, 0.5))
        if kind == "wipe":
            return x * c + y * s < -far + 2 * far * f
        if kind == "double wipe":
            return abs(x * c + y * s) < far * f
        if kind == "iris":
            return math.hypot(x, y) < math.hypot(half, 0.5) * f
        return (angle - math.degrees(math.atan2(y, x))) % 360 < 360 * f

    for kind in ("wipe", "double wipe", "iris", "clock"):
        for f, angle in ((0.31, 0.0), (0.62, 25.0), (0.5, -110.0)):
            got = D.wipe(kind, W, H, f, angle, 0.0, False)
            want = np.array([[side(kind, (x + 0.5 - W / 2) / H, (H / 2 - y - 0.5) / H, f, angle) for x in range(W)] for y in range(H)])
            assert (got != want).mean() < 0.002, (kind, f, angle)


def test_a_change_in_the_film(engine):
    e = engine
    e.story_add("a.png", seconds=1)
    e.story_add("b.png", seconds=1, change="crossfade", change_seconds=3 / 24)
    a, b = film(e, 0), film(e, 40)
    with Composer(e.story.story, e.story.base) as c:
        got = [c.frame(21 + k) for k in range(3)]
    for k, img in enumerate(got):
        assert np.allclose(img, a + (b - a) * (k + 1) / 4, atol=1e-6)


# -- every setting does something ------------------------------------------------------------------------------------
OTHER = {"filter": "nearest", "fit": "stretch", "background": "#40ff20", "background_low": "#40ff20", "fade_colour": "#ffffff", "change_colour": "#ff00ff", "colour": "#ff0000",
         "shadow_colour": "#00ff00", "outline_colour": "#00ff00", "box_colour": "#00ff00", "align": "left", "anchor_x": "left", "anchor_y": "top", "appear": "typed", "font": "Cinzel",
         "text": "Other", "curve": "0:0.2 1:0.7", "curve_red": "0:0.2 1:0.7", "curve_green": "0:0.2 1:0.7", "curve_blue": "0:0.2 1:0.7", "temperature": 3000.0,
         "change": "wipe"}  # fmt: skip
NEEDS = {"filter": {"zoom": 1.3}, "origin_x": {"zoom": 0.5}, "origin_y": {"zoom": 0.5}, "fit": {"zoom": 1.0}, "background": {"zoom": 0.5}, "fade_colour": {"fade_in": 1.0},
         "change_colour": {"change": "dip"}, "change_angle": {"change": "wipe"}, "change_soft": {"change": "wipe"}, "change_inward": {"change": "iris"},
         "change_seconds": {"change": "crossfade"}, "fade_out": {}}  # fmt: skip
WORDS = {**{k: {"shadow": True, "shadow_far": 0.3} for k in ("shadow_colour", "shadow_opacity", "shadow_angle", "shadow_far", "shadow_blur")}, "outline_colour": {"outline": 0.1},
         **{k: {"box": True} for k in ("box_colour", "box_opacity", "box_margin", "box_round")}, "appear_seconds": {"appear": "fade"}}  # fmt: skip


def another(o: O.Option, k: str):
    if k in OTHER:
        return OTHER[k]
    if o.spec.toggle:
        return not o.default
    lo, hi = o.spec.soft_min, o.spec.soft_max
    v = o.default + 0.3 * (hi - o.default)
    return v if v != o.default else lo + 0.3 * (hi - lo)


LOOKS = [k for k, o in O.PICTURE.items() if o.group in ("Picture", "Colour", "Colour balance", "Change")]


@pytest.mark.parametrize("name", LOOKS)
def test_every_setting_of_the_picture_changes_it(engine, files, name):
    if name in ("temperature", "tint"):
        pytest.importorskip("orrunrender")  # the colours of light are the renderer's (simkit-tests.yml has it)
    tall = np.concatenate([number(90), number(180)])[:, :, ::-1]
    P.write_png(files / "tall.png", tall)
    e = engine
    e.story_add("b.png", seconds=3)
    e.story_add("tall.png", seconds=2, **NEEDS.get(name, {}))
    before = _middle(e)
    e.story_change("card2", **{name: another(O.PICTURE[name], name)})
    after = _middle(e)
    assert any(np.abs(a - b).max() > 0.01 for a, b in zip(before, after, strict=False)) or len(before) != len(after), name


def _middle(e):
    lay = M.layout(e.story.story)
    s = lay.slots[1]
    with Composer(e.story.story, e.story.base) as c:
        return [c.frame(i) for i in (s.at + 4, s.at + s.n // 2, lay.frames - 3)]


@pytest.mark.parametrize("name", [k for k, o in O.TITLE.items() if o.group in ("Text", "Text look")])
def test_every_setting_of_a_title_changes_it(engine, name):
    e = engine
    e.story_set(width=256, height=144)
    e.story_add(text="Two words\nand more of them", seconds=2, size=16, background="#404060", **WORDS.get(name, {}))
    if name == "wrap":
        value = 0.2
    elif name == "text_opacity":
        value = 0.4
    else:
        value = another(O.TITLE[name], name)
    with Composer(e.story.story, e.story.base) as c:
        a = [c.frame(i) for i in (3, 24, 46)]
    e.story_change("card1", **{name: value})
    with Composer(e.story.story, e.story.base) as c:
        b = [c.frame(i) for i in (3, 24, 46)]
    assert any(np.abs(x - y).max() > 0.02 for x, y in zip(a, b, strict=True)), name


def test_a_number_moves_over_time(engine):
    e = engine
    e.story_add("a.png", seconds=2)
    e.story_change("card1", keys={"opacity": "0:0 1:1"})
    assert film(e, 0).max() == 0.0
    assert film(e, 12)[..., 0].max() == pytest.approx(0.5 * 200 / 255, abs=0.01)
    assert which(film(e, 30)) == 200


# -- texts -----------------------------------------------------------------------------------------------------------
def lit(img):
    ys, xs = np.nonzero(img.max(2) > 0.5)
    return xs.min(), xs.max(), ys.min(), ys.max()


def test_a_text_is_where_it_was_put(engine):
    e = engine
    e.story_set(width=640, height=360)
    e.story_add(text="HHHH", seconds=1, x=0.25, y=0.75, size=10)
    x0, x1, y0, y1 = lit(film(e))
    assert (x0 + x1) / 2 == pytest.approx(160, abs=3)
    assert (y0 + y1) / 2 == pytest.approx(90, abs=6)
    e.story_change("card1", anchor_x="left", anchor_y="bottom")
    x0, _, _, y1 = lit(film(e))
    assert 159 <= x0 <= 164
    assert 80 <= y1 <= 91


def test_letters_lie_where_the_3d_text_puts_them():
    from orrunfx.core import letters as L
    from orrunfx.story import words

    s = {**O.defaults(O.TITLE), "text": "Waffle To", "size": 40.0, "wrap": 0.0}
    patch = words.draw(s, 640, 360)
    assert patch is not None
    f = L.face("")
    page = L.lay_out(f, "Waffle To", 144.0)
    rings = [np.asarray(p) / L.SCALE * 144.0 * f.unit_ratio(f) + page.at[i] for i, c in enumerate(page.letters) if not c.isspace()
             for p in L.outlines(f, c, 12, 0.0, 0.0).to_polygons()]  # fmt: skip
    area = abs(sum(0.5 * np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]) for r in rings))
    assert patch.alpha.sum() == pytest.approx(area, rel=0.01)
    xs = np.flatnonzero(patch.alpha.sum(0) > 0.5)
    every = np.concatenate(rings)
    assert xs[-1] - xs[0] + 1 == pytest.approx(np.ptp(every[:, 0]), abs=2)


def test_the_box_holds_every_line(engine):
    e = engine
    e.story_set(width=640, height=360)
    e.story_add(text="gypsy\njumping", seconds=1, size=12, box=True, box_colour="#00ff00", box_opacity=1.0, box_margin=0.0, colour="#ff0000")
    img = film(e)
    red = img[..., 0] > 0.3
    green = img[..., 1] > 0.5
    assert np.nonzero(red)[0].max() <= np.nonzero(green)[0].max()
    assert np.nonzero(red)[0].min() >= np.nonzero(green)[0].min()


def test_a_text_on_a_card_comes_and_goes_with_it(engine):
    e = engine
    e.story_set(width=320, height=180)
    e.story_add(seconds=1)
    e.story_add(seconds=1)
    e.story_text("HELLO", card="card2", seconds=9)
    e.story_add(seconds=1)
    shown = [film(e, i).max() > 0.5 for i in (0, 23, 24, 47, 48)]
    assert shown == [False, False, True, True, False]
    e.story_move("card2", 0)
    assert [film(e, i).max() > 0.5 for i in (0, 23, 24)] == [True, True, False]


def test_subtitles_show_while_they_last_and_can_be_kept_out_of_the_picture(engine):
    e = engine
    e.story_set(width=320, height=180)
    e.story_add(seconds=2)
    e.story_subtitle("Good evening", 0.5, 1.0)
    assert [bool(film(e, i).max() > 0.5) for i in (11, 12, 35, 36)] == [False, True, True, False]
    plain = film(e, 20)
    e.story_set(look={"colour": "#ff0000", "size": 9.0})
    assert not np.array_equal(plain, film(e, 20))
    e.story_set(subtitles_shown=False)
    assert film(e, 20).max() == 0.0
