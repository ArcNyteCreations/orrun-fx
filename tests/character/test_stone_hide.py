# SPDX-License-Identifier: GPL-3.0-or-later
"""Stones on skin and marble in it (docs/plans/stone-hide.md): patterns read from a made-up picture, stones grown and copied on a body,
each one rigid in a bent pose, and the scene, the views and the exports have them. Bodies are checked by numbers; no pictures."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.character import embers as E
from orrunfx.character import hide as H
from orrunfx.character import hide_copy as C
from orrunfx.character import hide_make as M
from orrunfx.character import marble
from orrunfx.character import pattern as PT
from orrunfx.character import pattern_tools as T
from orrunfx.character import person as P
from orrunfx.character import stone_field as F
from orrunfx.character import stones as S
from orrunfx.character.skin_surface import MeshDistance
from orrunfx.core import character_view as CV
from orrunfx.core.commands import CommandError, Engine
from orrunfx.photo import stones as Q
from orrunfx.terrain.images import write_png

LIMBS = {k: {} for k in ("forearms", "upper arms", "thighs", "shins")}


@pytest.fixture(scope="module", autouse=True)
def folders(tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setenv("ORRUNFX_PATTERNS", str(tmp_path_factory.mktemp("patterns")))
        m.setenv("ORRUNFX_PHOTO_MODELS", str(tmp_path_factory.mktemp("none")))
        yield


@pytest.fixture(scope="module")
def ana(tmp_path_factory):
    return P.build("Ana", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("hide"), look=False)[0]


@pytest.fixture(scope="module")
def strips(ana):
    return M.make(ana, {"pattern": "pebbles", "areas": LIMBS})


@pytest.fixture
def scene(ana):
    e = Engine()
    e.create_object("character", "Ana", package=ana, tier="far")
    return e


def drawn(size=(300, 360), step=44, gap=7.0, seed=4):
    """(picture, stones as they were drawn): light stones on dark seams, each of its own size and tint."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), (52, 40, 34), np.uint8)
    y, x = np.mgrid[0:h, 0:w]
    stones = []
    for j, cy in enumerate(np.arange(0, h + step, step)):
        for cx in np.arange(step * 0.5 * (j % 2), w + step, step):
            a, b = (step - gap) / 2 * rng.uniform(0.86, 1.0, 2)
            on = (np.abs(x - cx) / a) ** 3 + (np.abs(y - cy) / b) ** 3 < 1
            img[on] = np.array([205, 180, 150]) + rng.integers(-22, 22, 3)
            stones.append((cx, cy, int(on.sum())))
    return img, stones


def pose(package, **turns):
    from orrunfx.character.core.package import read_character
    from orrunfx.character.core.skinning import PlainSkin, world_from_spec

    ch = read_character(package)
    sk = PlainSkin(ch)
    sk.set_pose(world_from_spec(ch, turns))
    sk.step_frame()
    return np.asarray(sk.points())


# -- patterns ---------------------------------------------------------------------------------------------------------------
def test_a_made_up_picture_is_read_by_its_seams_and_put_right(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "_ask", lambda *a: [])  # without SAM: what the dark borders alone show
    img, truth = drawn()
    path = str(write_png(tmp_path / "wall.png", img))
    e = Engine()
    got = e.pattern_read(path, "wall", area=[[20, 20], [340, 20], [340, 280], [20, 280]])
    d = PT.find("wall")
    at = np.array([s["at"] for s in d["stones"]])
    area = S.area_of(np.array([s["r"] for s in d["stones"]]))
    found = 0
    truth = [t for t in truth if 40 < t[0] < 320 and 40 < t[1] < 260]  # whole ones inside the circle
    for x, y, n in truth:
        k = np.linalg.norm(at - [x, y], axis=1).argmin()
        found += np.linalg.norm(at[k] - [x, y]) < 6 and abs(area[k] / n - 1) < 0.35  # (outlines by SAM are closer: docs/PATTERNS.md)
    assert found >= 0.9 * len(truth) and ((at > 40) & (at < [320, 260])).all(1).sum() <= 1.1 * len(truth)
    assert got["wants_a_look"] == got["stones"]  # guesses, and said to be
    assert e.pattern_edit("wall", "keep all")["wants_a_look"] == 0
    a, b = truth[0][:2], truth[1][:2]
    n = got["stones"]
    assert e.pattern_edit("wall", "join", places=[a, b])["stones"] == n - 1
    middle = [(a[0] + b[0]) / 2, a[1]]
    assert e.pattern_edit("wall", "split", start=[middle[0], a[1] - 40], end=[middle[0], a[1] + 40])["stones"] == n
    assert e.pattern_edit("wall", "remove", at=list(a))["stones"] == n - 1
    ring = [[a[0] + 14 * np.cos(t), a[1] + 14 * np.sin(t)] for t in np.linspace(0, 6, 12)]
    assert e.pattern_edit("wall", "draw", ring=ring)["stones"] == n
    assert e.pattern_set("wall", across=0.02)["across"] == 0.02
    with pytest.raises(CommandError, match="there is no stone there"):
        e.pattern_edit("wall", "remove", at=[1, 1])
    assert e.pattern_remove("wall") == {"removed": "wall"} and "wall" not in e.list_patterns()["patterns"]


def test_an_outline_keeps_a_polygons_straight_sides():
    box = C._polygon(np.array([[-3.0, -1], [3, -1], [3, 1], [-3, 1]]))
    a = np.linspace(0, 2 * np.pi, 400)
    true = 1 / np.maximum(np.abs(np.cos(a)) / 3, np.abs(np.sin(a)))
    got = S.radius_at(np.repeat(box[None], len(a), 0), np.cos(a), np.sin(a))
    assert np.quantile(np.abs(got / true - 1), 0.9) < 0.06


# -- growing ----------------------------------------------------------------------------------------------------------------
def test_grown_stones_are_as_large_and_as_long_as_the_patterns(ana):
    pat = PT.find("pebbles")
    h = M.make(ana, {"pattern": "pebbles", "areas": {"thighs": {"small_edge": 1.0}}})
    want = PT.measures(pat)
    r = 2000 * np.sqrt(np.median(h.stones.area) / np.pi)
    assert r == pytest.approx(want["across_mm"][1], rel=0.1)
    assert np.median(S.shape_of(h.stones.outline)[0]) == pytest.approx(want["long"], rel=0.12)


def test_the_soft_parts_stay_bare(ana, strips):
    b, s = T.body(ana), strips.stones
    assert len(s) > 200
    head, neck, root = b.at("c_head"), b.at("c_neck"), b.at("root")
    front = (s.centre[:, 1] < neck[1]) & (np.abs(s.centre[:, 0]) < 0.6 * b.at("l_uparm")[0])
    assert not (front & (s.centre[:, 2] > root[2]) & (s.centre[:, 2] < head[2])).any()
    # inner sides of the thighs: nothing looks at the other leg
    thigh = s.layer == list(LIMBS).index("thighs")
    inward = s.frame[thigh, 2, 0] * np.sign(s.centre[thigh, 0])
    assert thigh.sum() > 40 and (inward < -0.75).mean() < 0.02


def test_the_same_settings_give_the_same_stones(ana, strips):
    full = strips.full
    again = M.lay(T.body(ana), full, PT.find("pebbles"))
    assert np.array_equal(again.centre, strips.stones.centre) and np.array_equal(again.outline, strips.stones.outline)
    other = M.lay(T.body(ana), H.settings_of({"pattern": "pebbles", "areas": LIMBS, "seed": 3}), PT.find("pebbles"))
    assert not np.array_equal(other.centre[:5], strips.stones.centre[:5])


def cutting(s: S.Stones, full: float) -> int:
    k, q, _n = F._skin_of(s, 0.0012, full)
    p = np.einsum("mji,mj->mi", s.frame[k], q) + s.centre[k]
    near = F.Distance(s, full).tree.query(np.c_[p, np.zeros(len(p))], 6)[1]
    worst = np.full(len(p), np.inf)
    for j in range(6):
        o = near[:, j]
        on = o != k
        worst[on] = np.minimum(worst[on], F._solid(s, o[on], F.local(s, o[on], p[on]), full))
    return len(np.unique(k[worst < -3e-4]))


def test_stones_stay_rigid_seated_and_apart_when_limbs_bend(ana, strips):
    h = strips
    bent = pose(ana, l_lowarm=[120, 0, 0], r_lowleg=[0, -110, 0])
    assert np.abs(bent - pose(ana)).max() > 0.1
    for points in (pose(ana), bent):
        turn, _at = h.carried.moves(points)
        assert np.abs(np.einsum("nij,nkj->nik", turn, turn) - np.eye(3)).max() < 1e-9
        s = h.carried.posed(points)
        assert cutting(s, h.full["full"]) <= 0.02 * len(s)
        c, _f, _w = MeshDistance(points, h.tris).closest(s.centre)
        assert (np.linalg.norm(c - s.centre, axis=1) > s.height + s.deep).mean() < 0.02


def test_a_long_stone_on_coarse_skin_turns_with_it():
    """All that lies under it can be one large triangle, whose nearest corner alone says nothing of a turn."""
    x, y = (v.ravel().astype(float) for v in np.meshgrid(np.arange(6), np.arange(6)))
    skin = 0.03 * np.stack([x, y, 0.02 * x * y], 1)
    a = (np.arange(5)[:, None] * 6 + np.arange(5)).ravel()
    tris = np.concatenate([np.stack([a, a + 1, a + 7], 1), np.stack([a, a + 7, a + 6], 1)])
    line = 1 / np.sqrt((S.AROUND[:, 0] / 0.007) ** 2 + (S.AROUND[:, 1] / 0.0015) ** 2)
    at = np.array([[0.068, 0.066, 0.0], [0.075, 0.069, 0.0]])
    one = np.repeat(line[None], 2, 0)
    s = S.Stones(at, np.repeat(np.eye(3)[None], 2, 0), one, 1.1 * one, np.full(2, 0.001), np.zeros((2, 3)), np.zeros((2, 3, 3)), np.arange(2), np.zeros(2, int))
    assert (s.outline.max(1) > F.LONG * np.sqrt(s.area / np.pi)).all()
    held = F.Carried.on(s, skin, tris)
    assert np.allclose(held.moves(skin)[0], np.eye(3), atol=1e-9)
    turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    assert np.allclose(held.moves(skin @ turn.T)[0], turn, atol=1e-9)


def test_the_field_holds_all_of_every_stone(ana):
    """Small stones round a long plate: its ends are nearer to their middles than to its own."""
    h = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {}, "face": {}}})
    s, full = h.stones, h.full["full"]
    k, q, _n = F._skin_of(s, 0.002, full)
    p = np.einsum("mji,mj->mi", s.frame[k], q) + s.centre[k]
    d = F.Distance(s, full)(p)
    seen = d > -3e-4  # not where another stone goes over it
    assert np.abs(d[seen]).max() < 2e-4 and seen.mean() > 0.99
    plate = s.layer[k] == 0
    assert plate.any() and seen[plate].mean() > 0.97


def test_vivid_stones_are_richer_and_ridges_have_stones_right_up_to_them(ana):
    h = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {}, "face": {}, "crown": {}}})
    s = h.stones
    full = lambda c: (c.max(-1) - c.min(-1)).mean() / c.mean()  # noqa: E731
    assert full(F.rich(s, 0.6)[:, 0]) > 1.25 * full(s.colour[:, 0]) and (F.rich(s, 0.0) == s.colour).all()
    one = s.take(slice(None))
    one.colour = np.full_like(s.colour, 0.4)
    assert np.ptp(F.rich(one, 0.6)[one.crisp <= 1][:, 0], axis=1).max() > 0.05  # a few are amber, rose or slate
    for r in s.take(s.crisp > 1).centre[:, None] * [1.0]:  # over the middle of a ridge the next stone is near
        up = s.centre[s.crisp <= 1] - r
        over = up[(up[:, 2] > 0.005) & (np.abs(up[:, 0]) < 0.012)]
        assert np.linalg.norm(over, axis=1).min() < 0.03


def test_stones_cost_little_beside_the_skin(ana, strips):
    b = T.body(ana)
    st = strips.field()
    # the skin of a body made here is kept at 1 mm, in blocks of 8 cells: those the skin goes through (its hidden part is left out)
    p = S.spread(b.points, b.tris, 1e-6, 0)[0]
    bare = len(np.unique(np.floor(p / 0.008).astype(int), axis=0))
    assert 0 < len(st.levels[0].coord) < 0.25 * bare


# -- a face -----------------------------------------------------------------------------------------------------------------
def test_ridges_and_copies_are_on_both_sides(ana):
    s = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {}}}).stones
    assert len(s) == 2 and np.allclose(s.centre[0] * [-1, 1, 1], s.centre[1], atol=2e-3)


def test_a_pictures_stones_land_on_the_same_places_of_a_face(ana):
    b = T.body(ana)
    marks = C.landmarks(b)
    assert marks["left eye"][0] > marks["right eye"][0] and marks["brow"][2] > marks["nose tip"][2] > marks["chin"][2]
    px = lambda p: [500 + 3000 * p[0], 500 - 3000 * (p[2] - marks["nose tip"][2])]  # noqa: E731
    spots = [marks["brow"] + [x, 0, z] for x in (-0.02, 0.0, 0.02) for z in (0.0, 0.016)]
    stone = [{"at": px(p), "r": [18.0] * S.SIDES, "by": "hand", "colour": [[0.6, 0.5, 0.4]] * 3} for p in spots]
    d = PT.made("face", stone, np.array([s["colour"] for s in stone]), (1000, 1000), 4.0, 0.012)
    PT.save(d)
    pins = T.pins_for(ana, {k: px(marks[k]) for k in marks})
    h = M.make(ana, {"pattern": "face", "copies": {"pins": pins, "mirror": False}})
    got = h.stones.centre
    assert len(got) == len(spots)
    miss = [np.linalg.norm((got - p)[:, [0, 2]], axis=1).min() for p in spots]
    head = marks["brow"][2] - marks["chin"][2]
    assert max(miss) < 0.05 * 1.6 * head


def sculpted(b, name="sculpt"):
    """A pattern with stones placed on the back of ``b``'s head and a blue patch of skin over its nose; (places, blue place)."""
    marks = C.marks(b)
    mesh = MeshDistance(b.points, b.tris)
    x, z = (a.ravel() for a in np.meshgrid([-0.03, -0.01, 0.01, 0.03], [0.0, 0.02, 0.04]))
    o = np.stack([x, 0 * x + 0.5, marks["brow"][2] + z], 1)
    t, f, w = mesh.ray(o, np.tile([0, -1.0, 0], (len(o), 1)), 1.0)
    at, out = o - np.asarray(t)[:, None] * [0, 1.0, 0], M._smooth_normals(b, np.asarray(f), np.asarray(w, float))
    rows = [{"at": a, "out": n, "along": [1.0, 0, 0], "r": [0.008] * S.SIDES, "height": 0.003, "lean": [0.0, -0.8], "colour": [[0.6, 0.5, 0.4]] * 3} for a, n in zip(at.tolist(), out.tolist(), strict=True)]
    skin = [[*(marks["nose tip"] + [d, 0, 0]), 0.02, 0.05, 0.8] for d in (-0.003, 0, 0.003)]
    PT.save({**PT.find("pebbles"), "name": name, "placed": rows, "marks": {k: v.tolist() for k, v in marks.items()}, "skin": skin})
    return at, marks["nose tip"]


def test_a_sculpts_stones_and_colours_keep_their_places(ana, tmp_path):
    b = T.body(ana)
    at, nose = sculpted(b)
    hide = {"pattern": "sculpt", "copies": {"placed": True}, "marble": {"amount": 1.0}}
    h = M.make(ana, hide)
    assert len(h.stones) == len(at)
    assert max(np.linalg.norm(h.stones.centre - p, axis=1).min() for p in at) < 0.002
    # raised below, as each was: across is up on this side of the head, or down
    top = lambda y: F._high(h.stones, np.arange(len(at)), np.zeros(len(at)), np.full(len(at), y), 0.0)  # noqa: E731
    assert (top(-0.006) > 1.5 * top(0.006)).all()
    rgb = M.worn(ana, hide).skin_rgb(None).astype(int)
    near = np.linalg.norm(b.points - nose, axis=1)
    on, off = rgb[near < 0.004], rgb[near > 0.05]
    assert len(on) and (on[:, 2] - on[:, 0]).min() > 60 and (off[:, 2] - off[:, 0]).max() < 20
    # on a larger person they lie at the same places of the head
    big = P.build("Big", P.Spec(age=30, sex="male", height_m=1.95), tmp_path, look=False)[0]
    other = M.make(big, hide)
    m0, m1 = (C.landmarks(x) for x in (b, T.body(big)))
    size = np.linalg.norm(m1["brow"] - m1["chin"]) / np.linalg.norm(m0["brow"] - m0["chin"])
    assert len(other.stones) >= 0.8 * len(at)
    assert np.abs(other.stones.centre.mean(0) - m1["brow"] - size * (at.mean(0) - m0["brow"])).max() < 0.03


def test_a_sculpted_ridge_stays_whole_beside_grown_and_changed_stones(ana):
    b = T.body(ana)
    at, _nose = sculpted(b, "ridged")
    d = PT.find("ridged")
    long = [float(0.02 * 0.006 / np.hypot(0.006 * np.cos(a), 0.02 * np.sin(a))) for a in S.ANGLES]
    d["placed"][5] |= {"r": long, "bend": [-5.0, 0.0, 0.0]}
    PT.save(d)
    hide = {"pattern": "ridged", "copies": {"placed": True}}
    plain = M.make(ana, hide).stones
    far = at[np.linalg.norm(at - at[5], axis=1).argmax()].tolist()
    for more in ({"areas": {"crown": {}}}, {"edits": [{"at": far, "do": "change", "size": 1.1}]}):
        s = M.make(ana, {**hide, **more}).stones
        k = np.linalg.norm(s.centre - at[5], axis=1).argmin()
        assert np.allclose(s.centre[k], plain.centre[0]) and np.allclose(s.outline[k], plain.outline[0], rtol=0.02)
        assert s.outline[k].max() > 0.019


def test_a_sculpts_colours_show_without_marble_and_are_painted_again_when_they_change(ana):
    sculpted(T.body(ana), "coloured")
    hide = {"pattern": "coloured", "copies": {"placed": True}}
    w = M.worn(ana, hide)
    assert w.marbled and not M.worn(ana, {**hide, "marble": {"own": 0.0}}).marbled
    was, d = w._own().key, PT.find("coloured")
    PT.save({**d, "skin": [[*x[:3], 0.8, 0.05, 0.02] for x in d["skin"]]})
    assert M.worn(ana, hide)._own().key != was


def test_changing_a_patterns_stones_keeps_its_sculpted_ones(tmp_path):
    grey = np.full((200, 200, 3), 128, np.uint8)
    write_png(tmp_path / "a.png", grey)
    two = [{"at": [x, 100.0], "r": [20.0] * S.SIDES, "by": "hand"} for x in (60.0, 140.0)]
    d = {**T.finished(grey, two, "two", str(tmp_path / "a.png"), 0.01), "placed": [1], "marks": {"a": [0, 0, 0]}, "skin": [[0] * 6]}
    got = T.edited(d, "remove", at=[60, 100])
    assert len(got["stones"]) == 1 and all(got[k] == d[k] for k in ("placed", "marks", "skin"))


def test_placed_stones_and_pins_take_each_others_place(ana, scene):
    sculpted(T.body(ana), "either")
    scene.character_hide("Ana", "either", copies={"placed": True})
    pins = {"places": {"left eye": [612, 325], "right eye": [285, 325], "nose tip": [449, 445], "chin": [447, 715]}}
    got = scene.character_hide("Ana", areas={"forearms": {}}, copies=pins)
    assert "placed" not in got["hide"]["copies"] and "pins" in got["hide"]["copies"]
    got = scene.character_hide("Ana", copies={"placed": True})
    assert got["hide"]["copies"] == {"placed": True}


def test_grooves_take_their_colour_but_leave_what_is_darker():
    p, under = np.zeros((2, 3)), np.full((2, 3), 0.3)

    class Near:
        def between(self, p, _far):
            return np.zeros(len(p))

    m = H.settings_of({"marble": {"amount": 1.0, "veins": 0.0, "grooves": 1.0, "colour": [0.2, 0.2, 0.2], "groove_colour": [0.9, 0.85, 0.8]}})["marble"]
    assert np.allclose(marble.paint(p, under, m, stones=Near()), marble._to_linear(np.array(m["groove_colour"])))
    black = marble.Own(p[:1], np.full((1, 3), 0.001))
    m = {**m, "colour": [0.9, 0.9, 0.9], "groove_colour": [0.4, 0.3, 0.2]}
    assert marble.paint(p, under, m, stones=Near(), own=black).max() < 0.01


def test_the_shell_a_stone_is_drawn_through_holds_all_of_it(ana):
    """What reaches out of its prism is cut off in the renders: also of a long ridge with pointed ends, and of outlines as wide as their cells."""
    s = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {}, "forearms": {}}}).stones
    s = s.take(slice(None))
    s.outline = np.minimum(1.2 * s.outline, 0.99 * s.cell)
    k, q, _n = F._skin_of(s, 0.0015, 2.6)
    shell, c = F.prisms(s), F.CORNERS
    b = np.einsum("nij,nkj->nki", s.frame, shell["rest"].reshape(len(s), c + 1, 3) - s.centre[:, None])
    high = b[..., 2] + shell["h_out"].reshape(len(s), c + 1)
    i = (np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi) / (2 * np.pi) * c).astype(int) % c
    a, d = b[k, 1 + i, :2], b[k, 1 + (i + 1) % c, :2]
    area = a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]
    u, v = (q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0]) / area, (a[:, 0] * q[:, 1] - a[:, 1] * q[:, 0]) / area
    assert (u + v).max() < 1.001
    assert (q[:, 2] < (1 - u - v) * high[k, 0] + u * high[k, 1 + i] + v * high[k, 1 + (i + 1) % c]).all()


def test_no_stones_grow_on_a_shirt(ana):
    from dataclasses import replace

    b = T.body(ana)
    full = H.settings_of({"pattern": "pebbles", "areas": {"forearms": {}}})
    left = b.points[:, 0] > b.at("c_neck")[0]
    assert (M.lay(b, full, PT.find("pebbles")).centre[:, 0] > 0).any()
    assert (M.lay(replace(b, cloth=left), full, PT.find("pebbles")).centre[:, 0] < 0).all()


def test_grown_stones_lie_like_scales(ana, strips):
    level = M.make(ana, {"pattern": "pebbles", "areas": {"forearms": {"tilt": 0.0}}}).stones
    s = strips.stones
    s = s.take(s.layer == list(LIMBS).index("forearms"))
    b = T.body(ana)
    assert np.abs(level.lean).max() == 0
    side = np.where(s.centre[:, 0] > b.at("c_neck")[0], "l", "r")
    way = np.array([b.at(f"{k}_wrist") - b.at(f"{k}_lowarm") for k in side])
    way /= np.linalg.norm(way, axis=1)[:, None]
    up = np.einsum("ni,nij->nj", s.lean, s.frame[:, :2])
    assert np.median(np.einsum("ni,ni->n", up, way)) > 0.5  # raised toward the hand


def test_brow_ridges_are_one_hard_plate_a_side_over_the_eyes(ana):
    h = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {}}})
    s, f = h.stones, C.landmarks(T.body(ana))
    assert len(s) == 2 and sorted(np.sign(s.centre[:, 0])) == [-1, 1]
    assert (s.centre[:, 2] > f["left eye"][2]).all() and (S.shape_of(s.outline)[0] > 2).all()
    down = F._high(s, np.array([0]), np.array([0.0]), np.array([-0.006]), 0.0)
    assert down[0] > 1.5 * F._high(s, np.array([0]), np.array([0.0]), np.array([0.006]), 0.0)[0]  # its lower edge stands out
    one = M.make(ana, {"pattern": "pebbles", "areas": {"brows": {"side": "left"}}}).stones
    assert len(one) == 1 and one.centre[0, 0] * f["left eye"][0] > 0


# -- marble -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("who", [{"age": 34, "sex": "male"}, {"age": 8, "sex": "female", "face": {"asian": 1}}])
def test_a_head_without_ears_is_smooth_there_and_the_same_elsewhere(who):
    a, b = (P.shape(P.Spec(**who, ears=e)) for e in (True, False))
    ids = P._ears()[0]
    rest = np.setdiff1d(np.arange(len(a)), ids)
    assert (a[rest] == b[rest]).all()
    size = np.ptp(a[P.part_points("eye"), 0]) / 0.085
    assert np.abs(a[ids, 0]).max() - np.abs(b[ids, 0]).max() > 0.006 * size  # they stood out
    side = b[ids][b[ids, 0] > 0]
    x = np.c_[np.ones(len(side)), side[:, 1:], side[:, 1] ** 2, side[:, 2] ** 2, side[:, 1] * side[:, 2]]
    assert np.abs(x @ np.linalg.lstsq(x, side[:, 0], rcond=None)[0] - side[:, 0]).max() < 0.004 * size  # one gentle curve


def test_marble_is_the_skin_as_it_was_at_none_and_veins_are_faint():
    p = np.random.default_rng(1).random((4000, 3)) * 0.4
    under = np.full((len(p), 3), 0.4)
    usual = H.settings_of({"marble": {"amount": 1.0}})["marble"]
    assert np.allclose(marble.paint(p, under, {**usual, "amount": 0.0}), under)
    plain = marble.paint(p, under, {**usual, "veins": 0.0})
    veined = marble.paint(p, under, usual)
    assert plain.std(0).max() < 1e-6 and plain.min() > 0.7  # clean and white, no streaks
    darker = (plain - veined).max(1)
    assert darker.min() > -1e-6 and 0 < darker.max() < 0.25
    many = marble.paint(p, under, {**usual, "vein_places": 1.0})
    assert (darker > 1e-3).mean() < 0.5 * ((plain - many).max(1) > 1e-3).mean() and (darker > 0.02).mean() < 0.05  # in some places only


def test_only_the_skin_between_stones_is_dark(strips):
    D = F.Distance(strips.stones, strips.full["full"])
    s, usual = strips.stones, H.settings_of({"marble": {"amount": 1.0}})["marble"]
    near = D.tree.query(D.tree.data, 2)[1][:, 1]
    apart = np.linalg.norm(s.centre - s.centre[near], axis=1) < 1.3 * (s.outline.mean(1) + s.outline[near].mean(1))
    ends = np.linspace(0, 1, 41)[:, None, None]
    way = (1 - ends) * s.centre[apart] + ends * s.centre[near[apart]]
    wide = np.stack([D.between(p, 0.01) for p in way])
    assert np.median(np.where(wide > 0, wide, np.nan)[~np.isnan(np.where(wide > 0, wide, np.nan))]) < 0.005
    far = s.centre + 0.05 * s.frame[:, 2]  # well off the skin
    p = np.concatenate([way.reshape(-1, 3), far])
    under = np.full((len(p), 3), 0.4)
    drop = (marble.paint(p, under, {**usual, "veins": 0.0}) - marble.paint(p, under, {**usual, "veins": 0.0}, stones=D)).max(1)
    assert (drop[: way.shape[0] * way.shape[1]].reshape(41, -1).max(0) > 0.4).mean() > 0.9 and np.abs(drop[-len(far) :]).max() < 0.05


def test_colour_round_the_eyes_stays_round_the_eyes():
    eyes = np.array([[0.03, -0.15, 1.66], [-0.03, -0.15, 1.66]])
    m = H.settings_of({"marble": {"amount": 1.0, "eyes": 1.0}})["marble"]
    p = np.array([[0.035, -0.148, 1.645], [-0.035, -0.148, 1.645], [0.0, -0.16, 1.66], [0.03, -0.14, 1.56], [0.03, 0.07, 1.66]])
    plain, bright = (marble.paint(p, np.full((5, 3), 0.4), {**m, "eyes": k}, eyes=eyes) for k in (0.0, 1.0))
    assert (bright[:2, 0] > 4 * bright[:2, 2]).all()  # under each eye it is red or orange
    assert (bright[2] > 0.8 * plain[2]).all()  # hardly a tint on the bridge of the nose
    assert np.allclose(bright[3:], plain[3:])  # and none on the chin or the back of the head


def test_ember_eyes_glow_in_the_iris_and_turn_with_the_eye(ana):
    b = T.body(ana)
    balls = E.eyeballs(b)
    assert len(balls) == 2 and all(0.01 < r < 0.02 for _ids, _mid, r in balls)
    middle, iris, white = E.heat(np.array([[0, 0, 1.0], *[[np.sin(a) * 0.3, np.cos(a) * 0.3, 0.954] for a in np.linspace(0, 6, 40)], [0.98, 0, 0.2]]), 0)[[0, 5, -1]]
    assert middle > 0.4 and iris > 0.3 and white == 0  # molten all the way through, no pupil
    for (ids, mid, _r), (over, _t, _a) in zip(balls, E.meshes([E.placed(b.points, b.points, x) for x in balls], 1.0, 0, [E.stands(b.points, x) for x in balls]), strict=True):
        far = {}  # nothing of the painted eye comes through: the embers lie outside it wherever they glow
        for k, pts in (("eye", b.points[ids] - mid), ("embers", over - mid)):
            tilt = np.arccos(np.clip(-pts[:, 1] / np.linalg.norm(pts, axis=1), -1, 1))
            far[k] = [np.linalg.norm(pts[np.abs(tilt - a) < 0.06], axis=1) for a in np.linspace(0, 0.7, 8)]
        assert all(x.min() > y.max() for x, y in zip(far["embers"], far["eye"], strict=True) if len(y))
    turn = np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 1]])
    at = [E.placed(b.points, b.points @ turn.T + 0.3, x) for x in balls]
    for (_ids, mid, r), m in zip(balls, at, strict=True):
        assert np.allclose(m[:, 3], turn @ mid + 0.3, atol=1e-4) and np.allclose(m[:, 2] / r, turn @ [0, -1, 0], atol=1e-3)
    from orrunfx.character import skin_eyes
    from orrunfx.character.stores import EYE_R

    for radius in (EYE_R, 0.0118):  # over the cornea of the eyes a look draws itself, everywhere
        cap = skin_eyes.cornea(radius)[0]
        p, t, a = E.meshes([np.c_[radius * np.eye(3), np.zeros(3)]], 1.0, 0, [E.form(cap, radius)])[0]
        tilt, far = (lambda x: np.arctan2(np.linalg.norm(x[:, :2], axis=1), x[:, 2])), (lambda x: np.linalg.norm(x, axis=1))
        i = np.argsort(tilt(p))
        assert (np.interp(tilt(cap), tilt(p)[i], far(p)[i]) > far(cap)).all() and far(p).min() > radius
    assert len(p) == len(a["glow"]) and a["glow"].max() > 1 and (a["glow"][:, 0] >= a["glow"][:, 2]).all() and t.max() < len(p)


# -- in a scene -------------------------------------------------------------------------------------------------------------
def test_a_render_has_the_stones_the_marble_and_the_eyes(scene):
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    scene.character_hide("Ana", "pebbles", areas={"hands": {}}, marble={"amount": 1.0, "ember": 1.0})
    scene.build()
    sc, said = O.build_scene(O.shot_from_engine(scene), 64, 48)
    stones = next(f for f in sc.fields if f.name == "Ana.stones")
    assert stones.shell is not None and stones.bricks is not None and not any("without" in n for n in said)
    assert {"Ana", "Ana.ember0", "Ana.ember1"} <= {m.name for m in sc.meshes}  # a body without a look: the marble is on its mesh


def test_the_scene_keeps_a_hide_and_the_views_show_it(scene, tmp_path):
    got = scene.character_hide("Ana", "pebbles", areas={"forearms": {}}, marble={"amount": 0.8})
    n = got["stones"]
    assert n > 40 and got["areas"]["forearms"]["stones"] == n
    at = scene.hide_info("Ana")["at"][3]
    assert scene.hide_stone("Ana", at, do="remove")["stones"] == n - 1
    scene.undo()
    assert scene.hide_info("Ana")["stones"] == n
    scene.build()
    e = CV.gather(scene)["Ana"]
    assert "hide_error" not in e
    p, t, rgb = e["hide"].tops(e["mesh"]["points"])
    assert len(p) == len(rgb) and t.max() < len(p) and np.isfinite(p).all()
    skin = e["mesh"]["points"]
    assert e["hide"].skin_rgb(None).shape == (len(skin), 3)
    path = tmp_path / "a.orrun"
    scene.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    assert e2.scene.characters[0].hide == json.loads(json.dumps(scene.scene.characters[0].hide))
    scene.character_hide("Ana", "none")
    assert scene.scene.characters[0].hide == {}


def test_files_for_other_programs_get_the_stones_moving_with_the_arm(scene, tmp_path):
    n = scene.character_hide("Ana", "pebbles", areas={"forearms": {}})["stones"]
    scene.pose_key("Ana", 0, pose={})
    scene.pose_key("Ana", 2, pose={"l_lowarm": {"flexion": 90}})
    scene.bake(2, path=str(tmp_path / "b.orc"))
    path = tmp_path / "a.glb"
    scene.export_scene(str(path))
    raw = path.read_bytes()
    doc = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
    mesh = next(m for m in doc["meshes"] if m["name"] == "Ana_stones")
    count = sum(doc["accessors"][p["attributes"]["POSITION"]]["count"] for p in mesh["primitives"])
    assert count % n == 0 and len(mesh["primitives"]) > 2  # whole stones, sorted by colour
    assert len(mesh["primitives"][0]["targets"]) >= 2 and any(c["target"]["path"] == "weights" for a in doc["animations"] for c in a["channels"])


def test_each_area_keeps_its_own_gap_and_rubbed_places_stay_bare(ana):
    def room(gap):  # how much of each area is stone
        h = M.make(ana, {"pattern": "pebbles", "areas": {"forearms": {"gap": gap}, "shins": {}}})
        return [float(h.stones.area[h.stones.layer == i].sum()) for i in (0, 1)]

    (arm, shin), (arm_wide, shin_wide) = room(1.0), room(4.0)
    assert arm_wide < 0.9 * arm and abs(shin_wide - shin) < 0.05 * shin
    pins = T.pins_for(ana, {"left eye": [330, 200], "right eye": [170, 200], "nose tip": [250, 270], "chin": [250, 380]})
    hide = {"pattern": "pebbles", "copies": {"pins": pins}}
    at = M.make(ana, hide).stones.centre[0]
    bare = M.make(ana, {**hide, "rubbed": [[*at.tolist(), 0.03]]}).stones
    assert len(bare) and np.linalg.norm(bare.centre - at, axis=1).min() > 0.025


def test_what_was_said_of_a_hide_holds_until_it_is_said_otherwise(scene):
    now = lambda: scene.scene.characters[0].hide  # noqa: E731
    scene.character_hide("Ana", "pebbles", areas={"forearms": {}, "hands": {"size": 0.7}}, settings={"size": 1.2})
    assert now()["areas"]["hands"] == {"size": 0.7}
    at = scene.hide_info("Ana")["at"][3]
    n = len(scene.hide_info("Ana")["at"])
    was = np.array(scene.hide_info("Ana")["at"])
    scene.hide_stone("Ana", at, move=[0.004, 0.0])
    there = np.array(scene.hide_info("Ana")["at"])
    new = there[np.argmax(np.linalg.norm(there[:, None] - was, axis=2).min(1))]  # where the moved one is now
    scene.hide_stone("Ana", new.tolist(), do="remove")
    assert len(now()["edits"]) == 1 and len(scene.hide_info("Ana")["at"]) == n - 1
    scene.character_hide("Ana", " Pebbles ".strip())  # the same pattern by another spelling
    assert now()["edits"]
    scene.character_hide("Ana", painted=[[*at, 0.02]])
    assert "painted" in now()["areas"]
    scene.character_hide("Ana", areas={})
    assert not now().get("areas")
    scene.character_hide("Ana", "none")
    scene.character_hide("Ana", marble={"ember": 1.0})  # glowing eyes alone leave the skin as it is
    assert "amount" not in now()["marble"]


def test_a_hide_follows_its_person_into_another_age(ana, tmp_path):
    child = P.build("Ana", P.Spec(age=8, sex="female"), tmp_path, look=False)[0]
    pins = T.pins_for(ana, {"left eye": [330, 200], "right eye": [170, 200], "nose tip": [250, 270], "chin": [250, 380]})
    hide = {"pattern": "pebbles", "copies": {"pins": pins}, "rubbed": [[*pins[2][2:], 0.02]], "edits": [{"at": pins[0][2:], "do": "remove"}]}
    got = M.on_another_body(hide, ana, child)
    want = T.pins_for(child, {"left eye": [330, 200], "right eye": [170, 200], "nose tip": [250, 270], "chin": [250, 380]})
    assert np.abs(np.array(got["copies"]["pins"]) - np.array(want)).max() < 0.012 and "edits" not in got
    assert len(M.make(child, got).stones) > 10


def test_covered_stones_stay_out_of_files(ana, strips):
    from orrunfx.core.cache import uncovered
    from orrunfx.core.character_view import unused

    n = len(strips.carried.rest)
    hidden = strips.carried.rest[:, 0] > 0  # all of one side is under clothes
    counts = np.full(len(strips.tris), 3)
    left = uncovered((counts, strips.tris.ravel()), hidden)
    bare = strips.bare(unused(left, n))
    assert 0.3 < bare.mean() < 0.7 and (strips.stones.centre[bare, 0] < 0.05).all()
    _looks, parts = strips.palette(bare)
    _p, tris = strips.posed_mesh(strips.carried.rest, bare)
    assert sum(len(x) for x in parts.values()) == len(tris) and max(x.max() for x in parts.values()) < len(tris)
    assert unused((counts, strips.tris.ravel()), n) is None or unused((counts, strips.tris.ravel()), n).sum() < 0.01 * n


@pytest.mark.parametrize(("what", "why"), [
    ({"areas": {"nose": {}}}, "no area"), ({"whole": {"gloss": 3}}, "gloss"), ({"pattern": "zz"}, "zz"),
    ({"settings": {"size": 99}}, "size"), ({"copies": {"places": {"left eye": [1, 2]}}}, "4 pins"), ({"copies": {"placed": True}}, "no placed stones"), ({"painted": [[0, 0, 0, -1]]}, "painted")])  # fmt: skip
def test_what_cant_be_worn_is_said_and_changes_nothing(scene, what, why):
    scene.character_hide("Ana", "pebbles", areas={"hands": {}})
    before = json.dumps(scene.scene.characters[0].hide)
    with pytest.raises(CommandError, match=why):
        scene.character_hide("Ana", **what)
    assert json.dumps(scene.scene.characters[0].hide) == before
