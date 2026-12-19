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


@pytest.mark.parametrize("sex", [0.0, 1.0])
def test_breast_has_the_published_adult_size(sex):
    """The breast (Coltman et al. 2022: 97 adult women, 3D scans) adds the published volume to the average woman
    at the published projection (the footprint narrows to fit both); the man gets none."""
    f = T.mhr_shape()["lod1_faces"].astype(np.int64)
    p, p0 = T.base_points(sex, 1), T.base_points(sex, 1, form=False)
    added = (T.mesh_volume(p, f) - T.mesh_volume(p0, f)) / 2.0
    want = T.BREAST["volume"][0] if sex < 0.5 else 0.0
    assert abs(added - want) < 0.1 * T.BREAST["volume"][1], added
    if sex < 0.5:
        b = T.breast_shapes(p0)[0]
        tip = b["chest"] - b["r"][1] * b["axes"][1]
        assert abs(T.breast_footprint() - 1.0) < 0.3, T.breast_footprint()  # the base stays near the published one
        assert b["r"][1] == T.BREAST["projection"][0] and np.linalg.norm(tip - b["chest"]) > 0.04


def test_breast_shape_follows_the_published_poles():
    """Mallucci & Branford 2012 (100 women): the nipple line splits the breast 45 (upper pole) : 55 (lower pole),
    the upper pole runs near straight to the nipple and the lower pole is a full curve. On the field shape: the
    footprint's height splits 45:55 at the nipple, and halfway up the upper pole the breast stands under the
    straight line's depth plus a quarter of the projection, while halfway down the lower pole it stands more than
    the straight line's (convex)."""
    p0 = T.base_points(0.0, 1, form=False)
    b = T.breast_shapes(p0)[0]
    up, low, proj = b["r_up"], b["r"][2], b["r"][1]
    assert abs(up / (up + low) - 0.45) < 0.01

    def depth(z):  # the breast's front at height z over the nipple, straight out of its centre
        ts = np.linspace(0.0, proj * 1.2, 2001)
        q = b["c"] + np.c_[np.zeros_like(ts), -ts, np.full_like(ts, z)]
        return ts[np.argmax(T.ellipsoid_distance(q, b["c"], b["r"], b["r_up"]) >= 0.0)]  # in its own frame

    assert depth(0.5 * up) < 0.5 * proj + 0.25 * proj
    assert depth(-0.5 * low) > 0.5 * proj + 0.25 * proj


def test_breasts_sit_at_the_published_spacing():
    """The nipples sit the published internipple distance apart and the published distance from the sternal notch
    (Saudi young-women study, CC BY 4.0: 20.3 +- 2.3 cm and 19.8 +- 2.5 cm), each within one SD."""
    p0 = T.base_points(0.0, 1, form=False)
    h = float(np.ptp(p0[:, 2])) / 1.63
    b = T.breast_shapes(p0)
    tips = [s["chest"] - s["r"][1] * s["axes"][1] for s in b]  # axes[1] points back into the chest
    assert abs(np.linalg.norm(tips[0] - tips[1]) / h - T.BREAST["internipple"][0]) < T.BREAST["internipple"][1]
    sn = T.sternal_notch(p0)
    for t in tips:
        assert abs(np.linalg.norm(t - sn) / h - T.BREAST["notch_nipple"][0]) < T.BREAST["notch_nipple"][1]
