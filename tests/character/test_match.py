# SPDX-License-Identifier: GPL-3.0-or-later
"""Match Points: the map, its check, the doubts and the transfer (docs/plans/match-points.md). The torsos are made up
here and easier than people: the measure on human shapes is scripts/match_points_check.py."""

import copy

import numpy as np
import orrunfx_match_bodies as B
import pytest

from orrunfx.character.match import mesh as MM
from orrunfx.character.match import points as PT
from orrunfx.character.match import surface as S
from orrunfx.character.match import transfer as TR
from orrunfx.character.match import wrap as W


def body(V, F):
    return MM.BodyMesh("", V, np.zeros((0, 2)), F, np.full_like(F, -1), np.full(len(F), -1), [], [])


@pytest.fixture(scope="module")
def pair():
    a, b = body(*B.torso(0.009, **B.KEEP)), body(*B.torso(0.006, **B.TAKE))
    m = B.match(B.places(**B.KEEP), B.places(**B.TAKE))
    return a, b, m, W.lay(a, b, 1.0, 1.0, *PT.pairs(m, PT.ANCHOR)[1:])


@pytest.fixture(scope="module")
def moved(pair):
    a, _, m, mp = pair
    return TR.transfer(a, mp, m)


def test_the_list_has_its_anchors_then_six_checks():
    roles = [s.role for s in PT.CHEST]
    assert roles == [PT.ANCHOR] * 13 + [PT.CHECK] * 6
    assert len({s.key for s in PT.CHEST}) == 19


def test_check_points_land_within_the_limit(pair):
    _, _, m, mp = pair
    r = W.check(mp, *PT.pairs(m, PT.CHECK))
    assert len(r["points"]) == 6 and r["passed"], r
    assert r["limit_mm"] == 5.0


def test_a_misplaced_check_point_fails(pair):
    _, _, m, mp = pair
    names, pa, pb = PT.pairs(m, PT.CHECK)
    pb = pb + [[0, 0.012, 0]] * (np.arange(6) == 2)[:, None]
    r = W.check(mp, names, pa, pb)
    assert not r["passed"] and [x["passed"] for x in r["points"]].count(False) == 1


def test_no_check_point_reaches_the_fit_or_the_transfer(pair, moved):
    """Throwing the check clicks far away changes neither the moved shape nor the region."""
    a, _, m, mp = pair
    far = copy.deepcopy(m)
    for s in PT.CHEST:
        if s.role == PT.CHECK:
            far["points"][s.key] = {"a": [9.0, 9.0, 9.0], "b": [-9.0, 0.0, 9.0]}
    for x, y in zip(PT.pairs(m, PT.ANCHOR), PT.pairs(far, PT.ANCHOR), strict=True):
        assert np.array_equal(x, y)
    got, _ = TR.transfer(a, mp, far)
    assert np.array_equal(got.V, moved[0].V) and np.array_equal(got.F, moved[0].F)


def test_doubts_point_at_a_misplaced_or_swapped_point(pair):
    m = pair[2]
    assert PT.doubts(m) == []
    off = copy.deepcopy(m)
    off["points"]["left_nipple"]["b"][0] += 0.03
    assert [(d["side"], d["point"]) for d in PT.doubts(off)] == [("b", "left_nipple")]
    swapped = copy.deepcopy(m)
    p = swapped["points"]
    p["left_side"]["a"], p["right_side"]["a"] = p["right_side"]["a"], p["left_side"]["a"]
    assert ("a", "left_side") in [(d["side"], d["point"]) for d in PT.doubts(swapped)]
    every = copy.deepcopy(m)
    p = every["points"]
    for k in [k for k in p if k.startswith("left_")]:
        r = k.replace("left_", "right_")
        p[k]["b"], p[r]["b"] = p[r]["b"], p[k]["b"]
    assert any("swapped" in d["why"] and d["side"] == "b" for d in PT.doubts(every))


def test_too_few_anchors_is_refused(pair):
    a, b, m, _ = pair
    _, pa, pb = PT.pairs(m, PT.ANCHOR)
    with pytest.raises(ValueError, match="at least 6"):
        W.lay(a, b, 1.0, 1.0, pa[:5], pb[:5])


def test_skin_outside_the_region_is_untouched(pair, moved):
    a, _, m, mp = pair
    got, rep = moved
    n = len(a.V)
    same = (got.V[:n] == a.V).all(1)
    far = np.linalg.norm(a.V - np.array(m["points"]["neck_notch"]["a"]), axis=1) > 0.45
    assert far.any() and same[far].all()
    assert same.sum() > 0.5 * n
    old = {tuple(f) for f in a.F.tolist()}
    whole = same[a.F].all(1)
    kept = {tuple(f) for f in got.F.tolist()} & old
    assert len(kept) > 0.5 * whole.sum()
    # every triangle of the new mesh that uses only untouched old vertices is one of the old ones
    out = (got.F < n).all(1)
    out[out] = same[got.F[out]].all(1)
    assert {tuple(f) for f in got.F[out].tolist()} <= old
    assert rep["points_in_region"] > 100


def test_the_mesh_stays_whole_and_the_edge_smooth(pair, moved):
    a, _, _, _ = pair
    got, rep = moved
    _, tri = S.edges_of(got.F)
    assert (np.bincount(tri.ravel()) == 2).all()  # closed before, closed after
    assert rep["open_edges_added"] == 0 and rep["turned_over"] == 0
    assert rep["edge_turn_after_deg"]["p95"] <= rep["edge_turn_before_deg"]["p95"] + 3.0


def test_the_shape_came_across(pair, moved):
    """The mound now stands out like the source's, not like the old one."""
    a, b, m, mp = pair
    tip = S.query(moved[0].V, moved[0].F).closest(np.array([m["points"]["left_nipple"]["b"]]) / 1.0)[0][0]
    front = lambda V: V[(abs(V[:, 1] - 1.2) < 0.05)][:, 2].max()  # noqa: E731
    gain = front(moved[0].V) - front(a.V)
    want = front(b.V) / mp.scale - front(a.V)
    assert np.isfinite(tip).all() and gain > 0.6 * want > 0.005


def test_a_small_bump_keeps_its_height(pair):
    """Same bodies, same points, plus a bump on the source: the two results differ by the bump the sources do."""
    a, _, m, mp = pair
    fine = [body(*B.torso(0.0025, **B.TAKE, lump=x)) for x in (0.0, 0.002)]
    out = []
    for b in fine:
        skin = W.Skin(b, 1.0, PT.pairs(m, PT.ANCHOR)[2])
        out.append(TR.transfer(a, W.BodyMap(mp.a, skin, mp.V, mp.F, mp.laid, mp.scale, mp.warp, mp.stats), m)[0])

    def height(flat, bumpy):
        return np.linalg.norm(S.query(flat.V, flat.F).closest(bumpy.V)[0] - bumpy.V, axis=1).max()

    want = height(*fine)
    assert want > 0.0015  # across the slope a 2 mm bump stands about 1.6 mm out
    assert abs(height(*out) * mp.scale - want) <= 0.0003


def test_write_never_overwrites_and_reads_back(tmp_path, moved):
    got = moved[0]
    p = MM.write_obj(tmp_path / "out.obj", got)
    back = MM.load_body(p)
    assert np.array_equal(back.V, got.V) and np.array_equal(back.F, got.F)
    with pytest.raises(FileExistsError):
        MM.write_obj(p, got)


@pytest.mark.parametrize("spoil", [
    lambda m: m.pop("a"), lambda m: m.update(list="legs"), lambda m: m["points"].update(tail={"a": [0, 0, 0]}),
    lambda m: m["points"].update(navel={"a": [0, float("nan"), 0]}), lambda m: m["a"].update(scale=0),
    lambda m: m.update(name="")])
def test_a_damaged_match_is_refused(pair, spoil):
    m = copy.deepcopy(pair[2])
    PT.check_matches([m])
    spoil(m)
    with pytest.raises(ValueError):
        PT.check_matches([m])
