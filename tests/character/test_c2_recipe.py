# SPDX-License-Identifier: GPL-3.0-or-later
"""C2: the detail recipe (fingerprints, minutiae, pores, Langer's lines, microrelief, creases) generated from a
family member, baked into its skin stores and read by Orrastra Render (the tests that read through Orrastra Render skip
where experimental/orrun-render is not installed)."""

import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("splatchar")

from orrunfx.character import recipe_maps as RM  # noqa: E402
from orrunfx.character import stores as S  # noqa: E402
from orrunfx.unified import bricks as B  # noqa: E402

COARSE = {"hero": 0.002, "nails": 0.001, "body": 0.008}


@pytest.fixture(scope="module")
def src():
    from orrunfx.character.c1_bench import founder

    return founder()


@pytest.fixture(scope="module")
def rs(src):
    return RM.recipe_source(src)


def _pad_points(src, f, m=4000, seed=0):
    """Skin points on a fingertip pad's centre (rays from the volar side) and their normals."""
    a, b = f.joints[-2], f.joints[-1]
    u = RM._unit(b - a)
    w = RM._unit(f.back - u * (f.back @ u))
    v = np.cross(w, u)
    g = np.random.default_rng(seed).uniform(-1, 1, (m, 2))
    c = a + (b - a) * 0.55
    org = c + g[:, :1] * v * 0.003 + g[:, 1:] * u * 0.004 - w * 0.03
    p, face, bary, ok = RM.ray_skin(src, org, np.tile(w, (m, 1)))
    return src.probe(p[ok], face[ok], bary[ok]), src.surface_normals(p[ok])


def test_recipe_source_is_the_members_own(src, rs):
    assert len(rs.fingers) == 10 and set(f.pattern for f in rs.fingers.values()) <= set(RM.PATTERNS)
    names = {c.name for c in rs.creases}
    for side in ("l", "r"):
        assert f"{side}_palm_thenar" in names and f"{side}_index_nail_fold" in names
        assert f"{side}_index_flex_distal" in names and f"{side}_thumb_flex_mcp" in names
    per_pad = len(rs.minutiae) / 10
    assert 10 < per_pad < 45 and set(np.unique(rs.minutiae[:, 6])) == {-1.0, 1.0}
    np.testing.assert_allclose(np.linalg.norm(rs.minutiae[:, 3:6], axis=1), 1.0, atol=1e-6)
    again = RM.recipe_source(src)  # the same member: the same recipe
    np.testing.assert_array_equal(again.minutiae, rs.minutiae)
    twin = RM.recipe_source(dataclasses.replace(src, seed=src.seed + 1))  # a twin: same tendencies, own detail
    assert not np.array_equal(twin.minutiae[:5], rs.minutiae[:5])


def test_pattern_tendencies_are_heritable_traits(src):
    whorly = dataclasses.replace(src, traits={**src.traits, "whorls": np.array([1.0]), "arches": np.array([0.0])})
    archy = dataclasses.replace(src, traits={**src.traits, "whorls": np.array([0.0]), "arches": np.array([0.6])})
    pw = [f.pattern for f in RM.recipe_source(whorly).fingers.values()]
    pa = [f.pattern for f in RM.recipe_source(archy).fingers.values()]
    assert pw.count("whorl") >= 6 and "arch" not in pw
    assert pa.count("arch") >= 4 and "whorl" not in pa


def test_generated_channels_by_region(src, rs):
    f = rs.fingers[("l", "index")]
    pr, n = _pad_points(src, f)
    v = RM.generate(src, rs, pr, n, np.zeros(len(n), np.int64))
    d = v["ridge_depth"][:, 0]
    assert np.median(d) > 0.04  # friction ridges on the pad
    assert d.std() > 0.15 * d.mean()  # not one even depth: patches and breaks, as real ridges
    assert np.median(v["pores"][:, 0]) == pytest.approx(RM.SWEAT["fingertip"][0])  # sweat pores, not follicles
    assert np.median(v["relief"][:, 0]) < 0.01  # no microrelief on friction skin
    ph = v["ridge_phase"][:, 0]
    assert ph.max() - ph.min() > 8  # about a ridge every 0.47 mm across the pad
    # the back of the hand: no ridges, follicles, microrelief across Langer's lines
    o, ax, palm, lp, wd = rs.hands["l"]
    org = o + ax[0] * 0.5 * lp - palm * 0.05 + (np.random.default_rng(1).uniform(-0.01, 0.01, (500, 3)))
    p, face, bary, ok = RM.ray_skin(src, org, np.tile(palm, (500, 1)))
    nb = src.surface_normals(p[ok])
    vb = RM.generate(src, rs, src.probe(p[ok], face[ok], bary[ok]), nb, np.zeros(int(ok.sum()), np.int64))
    assert vb["ridge_depth"].max() < 0.005 and np.median(vb["pores"][:, 0]) == pytest.approx(RM.FOLLICLES["hand"][0])
    assert np.median(vb["relief"][:, 0]) > 0.02
    t, a = RM.tension(src, p[ok], nb, RM.regions(src, src.probe(p[ok], face[ok], bary[ok]), nb))
    np.testing.assert_allclose(np.abs((t * nb).sum(1)), 0, atol=1e-6)  # in the skin's plane
    assert np.median(np.abs(t @ ax[0])) < 0.3  # across the hand's long axis


def test_hand_stores_carry_the_recipe(src, tmp_path):
    cs = S.build(src, parts=("hands",), cells=COARSE)
    st = cs.part("hand_l").store
    for name, (codec, scale, _off) in RM.RECIPE.items():
        ch = st.tile_channels[name]
        assert ch.codec == codec and ch.encoding == "recipe" and tuple(ch.scale) == pytest.approx(scale)
    sing, cr = st.recipe["singular"], st.recipe["creases"]
    lo, hi = cs.part("hand_l").cover
    assert len(sing) and ((sing[:, :3] > lo - 0.002) & (sing[:, :3] < hi + 0.002)).all()
    assert len(cr["start"]) > 30 and len(cr["points"]) == len(cr["depth_mm"]) == len(cr["width_mm"])
    B.save(st, tmp_path / "h")
    meta = json.loads((tmp_path / "h" / "meta.json").read_text())
    assert meta["version"] == 2 and meta["tile_channels"]["ridge_phase"]["codec"] == "r32f"
    assert meta["tile_channels"]["pores"]["scale"] == pytest.approx(list(RM.RECIPE["pores"][1]))
    back = B.open_store(tmp_path / "h")
    np.testing.assert_allclose(back.recipe["singular"], sing)
    # Orrastra Render reads it: physical values, singular points and creases
    pytest.importorskip("orrunrender")  # the renderer's reader (experimental/orrun-render; not in the main CI env)
    from orrunrender import field_store
    from orrunrender import recipe as R

    bs = field_store.open_store(tmp_path / "h").bricks
    assert bs.recipe_singular.shape == sing.shape and len(bs.recipe_creases["start"]) == len(cr["start"])
    f = RM._fingers(src, S.nails(src))[("l", "index")]
    pr, n = _pad_points(src, f, 600)
    lp = S._inverse(cs.part("hand_l").xf, pr.p)
    ln = S._inverse(cs.part("hand_l").xf, pr.p + n * 1e-3) - lp
    ln /= np.linalg.norm(ln, axis=1, keepdims=True)
    got = R.read_recipe(bs, lp, ln)
    want = RM.generate(src, RM.recipe_source(src), pr, n, np.argmax(np.abs(ln), 1) * 2 + (np.take_along_axis(
        ln, np.argmax(np.abs(ln), 1)[:, None], 1)[:, 0] < 0))
    # the 2 mm test cell gives an 8 x 8 texel tile of 2 mm bricks: 2 mm texels against a ~6 cycles/mm... phase is
    # smooth, so the bilinear read stays within a fraction of a cycle of the generator's
    assert np.median(np.abs(got["ridge_phase"][:, 0] - want["ridge_phase"][:, 0])) < 0.5
    assert np.median(np.abs(got["ridge_depth"][:, 0] - want["ridge_depth"][:, 0])) < 0.01
    assert (R.height(bs, lp, ln) <= 0).all()


def test_rebake_keeps_the_recipe(src):
    cs = S.build(src, parts=("hands",), cells=COARSE)
    st = cs.part("hand_r").store
    before = {k: np.asarray(st.levels[0].tiles[k]).copy() for k in RM.RECIPE}
    darker = dataclasses.replace(src, traits={**src.traits, "melanin": src.traits["melanin"] * 2},
                                 _surface=src.surface, _distance=src._distance, _vn=src._vn)
    cs.update(darker)
    for k in RM.RECIPE:  # a skin colour change re-fits the recipe from the same values
        assert k in st.levels[0].tiles
        np.testing.assert_allclose(st.levels[0].tiles[k].astype(int), before[k].astype(int), atol=2)
    wider = dataclasses.replace(src, traits={**src.traits, "ridge_breadth": np.array([0.55])},
                                _surface=src.surface, _distance=src._distance, _vn=src._vn)
    cs.update(wider)
    ph0 = np.frombuffer(before["ridge_phase"].tobytes(), "<f4")
    ph1 = np.frombuffer(np.asarray(st.levels[0].tiles["ridge_phase"]).tobytes(), "<f4")
    assert ph1.max() < 0.95 * ph0.max()  # broader ridges: fewer cycles over the same skin


def test_fingertip_relief_is_continuous_and_bounded(src, rs):
    """The plan's exit test, on the real hero cell: the relief has no seams across brick faces (no jump between
    samples 0.01 mm apart beyond what its slope allows) and stays inside each brick's depth and slope bounds."""
    pytest.importorskip("orrunrender")
    import tempfile
    from pathlib import Path

    from orrunrender.bench import c2_recipe as CB

    xf, box = CB.fingertip_box(src)
    st = CB.fingertip_store(src, rs, xf, box)
    with tempfile.TemporaryDirectory() as tmp:
        bs = CB.to_render(st, Path(tmp) / "f")
        c = CB.continuity(bs, box, n_lines=60)
        b = CB.bounds_check(bs, box, m=20_000)
    assert c["lines"] > 30 and c["jump_over_slope_bound"] <= 1.0, c
    assert b["outside_depth_bound"] == 0 and b["outside_slope_bound"] == 0, b
    assert b["deepest_over_bound"] > 0.3  # the bounds are not slack by orders of magnitude
