# SPDX-License-Identifier: GPL-3.0-or-later
"""Match Points on lips (docs/plans/match-points.md). The faces are made up; the source's lips are modelled shut, the
kept face has two real lips with a pocket behind them."""

import numpy as np
import orrunfx_match_bodies as B
import pytest

from orrunfx.character.match import mesh as MM
from orrunfx.character.match import mouth as MO
from orrunfx.character.match import points as PT
from orrunfx.character.match import surface as S
from orrunfx.character.match import transfer as TR


def body(V, F):
    return MM.BodyMesh("", V, np.zeros((0, 2)), F, np.full_like(F, -1), np.full(len(F), -1), [], [])


@pytest.fixture(scope="module")
def pair():
    a, b = body(*B.face(0.003, **B.FACE_KEEP)), body(*B.face(0.0018, **B.FACE_TAKE))
    m = B.match(B.face_places(**B.FACE_KEEP), B.face_places(**B.FACE_TAKE), "mouth")
    return a, b, m, MO.lay_mouth(a, b, m)


@pytest.fixture(scope="module")
def moved(pair):
    a, _, m, mp = pair
    return MO.transfer(a, mp, m, detail=0.001)


def front(mesh, x, y):
    """How far forward the skin is there."""
    o = np.array([[x, y, 0.3]])
    t, f, _ = S.query(mesh.V, mesh.F).ray(o, np.array([[0, 0, -1.0]]), 0.5)
    assert f[0] >= 0
    return 0.3 - t[0]


def test_seven_points_are_asked_and_the_line_is_found(pair):
    _, _, m, mp = pair
    PT.check_matches([m])
    assert len(PT.spots("mouth")) == 7 and PT.next_point(m) is None
    for f in (mp.a, mp.b):
        assert np.abs(f.line[:, 1] - B.LINE).max() < 1.2e-3 and f.depth.min() > 1e-3
    r = MO.check(mp)
    assert r["passed"] and len(r["points"]) == 8 and r["worst_mm"] <= r["limit_mm"] == 3.0 and not r["unchecked"]


def test_lips_come_from_the_source(pair, moved):
    a, b, _, mp = pair
    got, rep = moved
    for t in (0.5, -0.5):  # halfway up each lip, a little off the middle where no edge lies
        before = front(a, 0.0031, B.LINE + t * B.FACE_KEEP["tall"])
        after = front(got, 0.0031, B.LINE + t * B.FACE_KEEP["tall"])
        want = (B.FACE_TAKE["full"] / mp.scale - B.FACE_KEEP["full"]) * 0.8
        assert after - before == pytest.approx(want, abs=0.0012)
    assert rep["open_edges_added"] == 0 and rep["turned_over"] == 0 and rep["look"]["passed"]
    assert rep["through_each_other_after_mm"]["deepest"] < 0.3
    far = np.linalg.norm(a.V - [0, B.LINE, 0.095], axis=1) > 0.09
    np.testing.assert_array_equal(got.V[:len(a.V)][far], a.V[far])


def test_the_mouth_can_still_open(pair, moved):
    """The two lips stay two sheets joined only at the corners and behind, with the pocket's end where it was."""
    a, _, _, _ = pair
    got = moved[0]
    assert TR._open_edges(MM.weld(got.V)[1][got.F]) == TR._open_edges(MM.weld(a.V)[1][a.F])
    r = moved[1]
    assert r["points_that_follow"] > 100
    end = np.flatnonzero((np.abs(a.V[:, 1] - B.LINE) < 1e-9) & (np.abs(a.V[:, 0]) < 0.01) & (a.V[:, 2] < 0.08)
                         & (a.V[:, 2] > 0.05))
    assert len(end) and np.linalg.norm(got.V[end] - a.V[end], axis=1).max() < 0.0035


def test_another_unit_and_winding_and_a_smoothed_face(pair):
    a, b, m, mp = pair
    cm = MM.BodyMesh("", 100 * a.V, a.VT, a.F[:, ::-1], a.FT, a.M, [], [])
    m2 = {**m, "a": {**m["a"], "scale": 0.01},
          "points": {k: {"a": [100 * x for x in p["a"]], "b": p["b"]} for k, p in m["points"].items()}}
    mp2 = MO.lay_mouth(cm, b, m2)
    assert MO.check(mp2)["worst_mm"] == pytest.approx(MO.check(mp)["worst_mm"], abs=0.02)
    got, rep = MO.transfer(cm, mp2, m2, detail=0.0015, smooth=1)
    assert rep["open_edges_added"] == 0 and rep["turned_over"] == 0 and len(got.F) > 2 * len(a.F)
    plain = MM.smoother(a, 1)  # thin parts are found by their size in metres, whatever the unit and winding
    assert abs(len(MM.smoother(cm, 1, 100.0).F) - len(plain.F)) < 0.01 * len(plain.F)
    assert abs(rep["triangles"][1] - len(MO.transfer(a, mp, m, detail=0.0015, smooth=1)[0].F)) < 0.02 * len(got.F)
    assert front(MM.BodyMesh("", got.V / 100, got.VT, got.F, got.FT, got.M, [], []), 0.0031, B.LINE + 0.0045) > front(
        a, 0.0031, B.LINE + 0.0045) + 0.0008


def test_a_flat_face_and_a_wrong_line_do_not_pass(pair):
    a, _, m, mp = pair
    flat = {**B.FACE_TAKE, "full": 0.0}
    m2 = B.match(B.face_places(**B.FACE_KEEP), B.face_places(**flat), "mouth")
    r = MO.check(MO.lay_mouth(a, body(*B.face(0.002, **flat)), m2))
    assert not r["passed"] and r["unchecked"] == ["mouth"]
    off = MO.MouthMap(mp.a, mp.b, lambda p: mp.warp(p) + [0, 0.006, 0], mp.plain, mp.scale, mp.guides, mp.stats)
    assert not MO.check(off)["passed"]


def test_the_crease_under_the_lower_lip_is_not_taken_for_the_mouth(pair):
    """What made Arc's first lips a mess (2026-12-23): the source's points sat round a crease lower down, whose line held
    together to 0.6 mm, so the check passed while the mouth itself was a deeper groove above it."""
    a, _, m, _ = pair
    V, F = B.face(0.0018, **B.FACE_TAKE)
    front_ = V[:, 2] > 0.05
    low = B.LINE - 0.020
    V[front_, 2] -= 0.0012 * np.exp(-(((V[front_, 1] - low) / 0.0015) ** 2))
    pts = {k: dict(p) for k, p in m["points"].items()}
    for k in ("left_corner", "right_corner", "upper_lip", "lower_lip"):
        x, y, z = pts[k]["b"]
        pts[k]["b"] = S.query(V, F).closest(np.array([[x, y - 0.020, z]]))[0][0].tolist()
    mp = MO.lay_mouth(a, body(V, F), {**m, "points": pts})
    assert np.abs(mp.b.line[:, 1] - low).max() < 1.5e-3  # the wrong line is found, and is a line
    assert abs(mp.b.deepest()[0] - 0.020) < 1.5e-3
    r = MO.check(mp)
    assert not r["passed"] and r["unchecked"] == ["mouth"]


def test_creased_lips_do_not_look_like_lips(pair, moved):
    a, _, m, mp = pair
    at = {k: p["a"] for k, p in m["points"].items()}
    assert moved[1]["look"]["passed"]
    got = moved[0]
    f = MO.Front(got, 1.0, at)
    r = np.random.default_rng(0)
    V = got.V.copy()
    lips = MO.Front(got, 1.0, at).out(V) < 0.8
    V[lips] += r.normal(0, 0.0004, (int(lips.sum()), 3))  # each point moved by itself, less than a hair's breadth or so
    bad = MO.look(mp.a, MO.Front(MM.BodyMesh("", V, got.VT, got.F, got.FT, got.M, [], []), 1.0, at), mp.b)
    assert not bad["passed"] and bad["creased"][1] > 5 > f.creased()[0]


def test_polygons_round_the_mouth_stay_whole(pair):
    a, _, m, mp = pair
    quads = MM.BodyMesh("", a.V, a.VT, a.F, a.FT, a.M, [], [], poly=np.arange(len(a.F)))
    got, _ = MO.transfer(quads, mp, m, detail=0.0015)
    far = np.linalg.norm(a.V[a.F].mean(1) - [0, B.LINE, 0.095], axis=1) > 0.09
    assert np.isin(np.flatnonzero(far), got.poly).all() and (got.poly < 0).any()


def test_a_lip_line_is_found_through_a_crack():
    """A ray right along the middle edge of a dense mesh slips through and sees the back of the head."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("nl", Path(__file__).parents[2] / "scripts" / "match_nipples_lips.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    V, F = B.face(0.0018, **B.FACE_TAKE)
    V[:, 2] += np.where(V[:, 2] > 0.05, 0.014 * np.exp(-(((V[:, 1] - 1.6) / 0.012) ** 2)), 0)  # a nose before the chin
    q = S.query(V, F)

    class Cracked:
        def ray(self, o, d, reach):
            t, f, n = q.ray(o, d, reach)
            slip = (np.abs(o[:, 0]) < 1e-6) & (np.abs(o[:, 1] - (B.LINE - 0.016)) < 0.004)
            return np.where(slip, reach, t), np.where(slip, -1, f), n

    p = nl.find_points(Cracked(), 0.0, 1.495, 1.635, 0.25)
    assert abs(p["_line"][1] - B.LINE) < 1.5e-3


def test_swapped_corners_are_doubted(pair):
    m = pair[2]
    assert PT.doubts(m) == []
    pts = {k: dict(p) for k, p in m["points"].items()}
    pts["left_corner"]["b"], pts["right_corner"]["b"] = pts["right_corner"]["b"], pts["left_corner"]["b"]
    d = PT.doubts({**m, "points": pts})
    assert d and d[0]["side"] == "b" and "swapped" in d[0]["why"]
    pts = {k: dict(p) for k, p in m["points"].items()}
    pts["upper_lip"]["a"] = [0.012, *pts["upper_lip"]["a"][1:]]
    assert [x["point"] for x in PT.doubts({**m, "points": pts})] == ["upper_lip"]


def test_a_weak_chin_is_not_taken_for_swapped_corners():
    """Points found on a free face: a nose well before the mouth over a chin far behind it."""
    mm = {"nose_tip": (0, 545.3, 142.9), "under_nose": (0, 535.4, 132.9), "upper_lip": (0, 528.8, 135.5),
          "lower_lip": (0, 505.7, 131.1), "chin": (0, 491.9, 108.2), "left_corner": (21.5, 516.9, 125.0),
          "right_corner": (-21.5, 516.9, 125.0)}
    at = {k: np.array(v) / 1e3 for k, v in mm.items()}
    assert PT.doubts(B.match(at, at, "mouth")) == []
    at["left_corner"], at["right_corner"] = at["right_corner"], at["left_corner"]
    assert [d["side"] for d in PT.doubts(B.match(at, at, "mouth"))] == ["a", "b"]
