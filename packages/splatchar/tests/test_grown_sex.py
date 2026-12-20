# SPDX-License-Identifier: GPL-3.0-or-later
"""Gates for the grown body's sex characteristics (docs/plans/grown-body-real-shape.md): sizes from adult data,
heritable traits, shapes placed on the member's own skin and joined to it (one closed surface)."""

from functools import cache

import numpy as np
import pytest

from splatchar.grown import sex as SX
from splatchar.grown import tissue as T
from splatchar.grown.creator import Genome

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@cache
def _member(sex: float, trait: tuple = ()):
    from splatchar.full_body import grown_skin

    g = Genome(sex, None, dict(trait))
    gs = g.skeleton()
    pts = np.asarray(grown_skin(gs, T.base_body(sex, 1, T.member_identity(gs))).points, np.float64)
    faces = T.mhr_shape()["lod1_faces"].astype(np.int64)
    st = float(gs.stature)
    return SX.build(sex, g.traits, pts, faces, st, T._lvl(sex, "chestheight") * st), pts, faces



def test_every_size_is_adult_published_data():
    d = SX.data()
    for sex in ("female", "male"):
        for name, row in d[sex].items():
            assert row["mean"] > 0 and row["sd"] > 0, name
            assert "src" in row and row["src"], name
    for name, row in d["modelled"].items():
        assert row["why"], name  # every value without a published source says why


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_average_member_has_the_mean_sizes_and_traits_move_them(sex):
    sh, _p, _f = _member(sex)
    key = "male" if sex >= 0.5 else "female"
    for name, row in SX.data()[key].items():
        if name in sh.measures:
            assert abs(sh.measures[name] - row["mean"]) <= 0.3 * row["sd"], name
    name = "penis_flaccid_length" if sex else "labia_majora_length"
    big, _p, _f = _member(sex, ((f"sex_{name}", 1.0),))
    assert big.measures[name] == pytest.approx(SX.data()[key][name]["mean"] + SX.data()[key][name]["sd"])


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_nipples_sit_on_the_breast_apex(sex):
    sh, _p, _f = _member(sex)
    left, right = sh.landmarks["nipple_l"], sh.landmarks["nipple_r"]
    half = 0.5 * abs(left[0] - right[0])
    if sex:  # a man's: the published internipple distance
        row = SX.data()["male"]["internipple_distance"]
        assert abs(2 * half - row["mean"]) <= 0.3 * row["sd"]
    else:  # a woman's: the base body's breast apex, out of the cleavage
        assert 0.06 <= half <= 0.15
    assert abs(left[2] - right[2]) < 0.01


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_shapes_join_the_skin(sex):
    """Every added shape touches the body: inside the merged surface all the way from its anchor to the skin
    (no floating pieces), so the skin field bakes one closed surface."""
    from scipy.spatial import cKDTree

    sh, pts, _f = _member(sex)
    tree = cKDTree(pts)
    for s in sh.shapes:
        if s.op != "add":
            continue
        a = np.asarray(s.p["a"] if s.kind == "capsule" else s.p["c"])
        _d, i = tree.query(a)
        seg = a + np.linspace(0.0, 1.0, 40)[:, None] * (pts[i] - a)
        own = s.distance(seg)
        assert (own[: len(own) // 4] < 0).any() or own.min() < s.k, s.name


def test_penis_length_measured_on_the_merged_shape():
    """Flaccid length (Veale 2015: pubic bone to glans tip, along the penis) measured along the hanging shaft's
    centreline, which ends where the merged glans does (the tip lies on the glans surface) and stays inside the
    merged shaft and glans throughout."""
    sh, pts, faces = _member(1.0)
    parts = [s for s in sh.shapes if s.op == "add" and s.name in ("penis_shaft", "glans")]
    ax = sh.axis["penis"]
    t = np.linspace(0.0, 1.0, 20)[1:-1, None]
    mids = np.concatenate([a + t * (b - a) for a, b in zip(ax[1:-1], ax[2:], strict=True)])
    assert (np.min([s.distance(mids) for s in parts], axis=0) < 0).all()
    tip = ax[-1:]
    assert abs(np.min([s.distance(tip) for s in parts])) < 0.001
    length = float(np.linalg.norm(np.diff(ax, axis=0), axis=1).sum())
    row = SX.data()["male"]["penis_flaccid_length"]
    assert abs(length - row["mean"]) <= 0.3 * row["sd"], length


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_nipples_at_ansur_bustpoint_height(sex):
    """ANSUR II's chest height is the bustpoint (nipple) height: women 1.1716 m of 1.6285 m stature (SD 5.6 cm),
    men 1.2911 of 1.7562 (SD 5.7 cm)."""
    sh, pts, _f = _member(sex)
    share, sd = (0.7194, 0.0555) if sex < 0.5 else (0.7352, 0.0569)
    st = float(np.ptp(pts[:, 2]))
    z = sh.landmarks["nipple_l"][2] - pts[:, 2].min()
    assert abs(z - share * st) <= 0.3 * sd


def _bust_projection(p: np.ndarray) -> float:
    """How far the chest's most forward point beside the midline (the bust) stands out over the chest wall 10 cm
    below it, straight down (m; rest skin, feet on Z = 0, -Y front)."""
    h = float(np.ptp(p[:, 2]))
    ch = p[(p[:, 2] > 0.66 * h) & (p[:, 2] < 0.82 * h) & (np.abs(p[:, 0]) > 0.04) & (np.abs(p[:, 0]) < 0.15)]
    a = ch[np.argmin(ch[:, 1])]
    b = p[(np.abs(p[:, 2] - (a[2] - 0.10)) < 0.008) & (np.abs(p[:, 0] - a[0]) < 0.02)]
    return float(b[:, 1].min() - a[1])


def test_breasts_come_from_the_real_form():
    """The woman's breasts are her real-scan form's own (no shape added): her bust stands out over the chest wall
    below it by the published projection within 2 SD (Coltman et al. 2022, 97 adult women, CC BY: 43.5 +- 10.3 mm),
    and at least 15 mm more than the man's."""
    woman, man = _bust_projection(T.base_points(0.0, 1)), _bust_projection(T.base_points(1.0, 1))
    assert abs(woman - 0.0435) < 2 * 0.0103, woman
    assert woman - man > 0.015, (woman, man)


@pytest.mark.xfail(strict=True, reason="owed: the female reference sets the nipples about 15 cm apart (scaled), "
                   "2.6 SD close; the breast-spacing slider (MakeHuman morph) moves the default into range")
def test_breasts_sit_at_the_published_spacing():
    """The nipples sit the published internipple distance apart (Saudi young-women study, CC BY 4.0: 20.3 +- 2.3
    cm at about 1.6 m stature, scaled to the member's), within 1.5 SD."""
    sh, pts, _f = _member(0.0)
    h = float(np.ptp(pts[:, 2])) / 1.6
    d = float(np.linalg.norm(sh.landmarks["nipple_l"] - sh.landmarks["nipple_r"])) / h
    assert abs(d - 0.203) < 1.5 * 0.023, d


def test_breast_sliders_move_a_womans_breasts_only():
    """The breast sliders (MakeHuman's CC0 targets carried onto the real-scan skin): size raises the bust's
    projection, spacing widens the apexes, each moves only the chest, a man's or a child's (adult=0) body never
    moves, and the slider value is the genome's own trait (solve and read round-trip)."""
    from splatchar.grown.creator import FORM, Genome, read, solve

    p = T.base_points(0.0, 1)
    st = float(np.ptp(p[:, 2]))
    big = T.breast_form(p, 0.0, {"breast_size": 2.0}, st)
    assert _bust_projection(big) > _bust_projection(p) + 0.01
    moved = np.linalg.norm(big - p, axis=1) > 1e-6
    assert np.all((p[moved, 2] > 0.55 * st) & (p[moved, 2] < 0.9 * st))  # the chest only
    wide = T.breast_form(p, 0.0, {"breast_spacing": 3.0}, st)

    def apex_gap(q):
        h = np.ptp(q[:, 2])
        xs = []
        for sx in (1.0, -1.0):
            k = (q[:, 2] > 0.66 * h) & (q[:, 2] < 0.8 * h) & (sx * q[:, 0] > 0.04) & (sx * q[:, 0] < 0.15)
            xs.append(q[k][np.argmin(q[k, 1]), 0])
        return abs(xs[0] - xs[1])

    assert apex_gap(wide) > apex_gap(p) + 0.005
    assert np.array_equal(T.breast_form(p, 1.0, {"breast_size": 3.0}, st), p)
    assert np.array_equal(T.breast_form(p, 0.0, {"breast_size": 3.0}, st, adult=0.0), p)
    g = solve(Genome(0.0), {"breast_size": 1.5, "breast_firmness": -2.0})["genome"]
    r = read(g)
    assert r["breast_size"] == 1.5 and r["breast_firmness"] == -2.0 and set(FORM) <= set(r)
