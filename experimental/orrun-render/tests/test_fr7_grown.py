"""FR7 grown-finger gate (bench.fr7_grown) on the CPU: the photo envelope passes the photo's own texture and fails
a blurred or flat one, the ridge period reads back, vellus carried through a posed shell stays rooted on the skin
and out of it, hair grows only on the back of the hand short of the knuckles, and the gate fails on missing rows."""

import numpy as np
import pytest

from orrunrender.bench import fr7_grown as G
from orrunrender.bench import scenes as S
from orrunrender.shell import ShellMap

pytest.importorskip("PIL.Image")
from scipy import ndimage  # noqa: E402


def _skin_texture(n=1024, seed=0):
    """A skin-like test photo: oriented furrows over fine isotropic grain and soft colour blotches (uint8 RGB)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    furrows = np.sin((x * 0.8 + y * 0.6) / 6.0) * 0.08 + np.sin((x * -0.5 + y * 0.9) / 9.0) * 0.05
    grain = ndimage.gaussian_filter(rng.standard_normal((n, n)), 1.2) * 0.12
    blotch = ndimage.gaussian_filter(rng.standard_normal((n, n)), 40.0) * 2.0
    lum = 0.6 + furrows + grain
    rgb = np.stack([lum * (0.85 + 0.05 * blotch), lum * 0.62, lum * (0.5 - 0.03 * blotch)], -1)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def test_envelope_passes_the_photo_and_fails_flat_or_blurred():
    photo = _skin_texture()
    shot = G.Shot("t", "x", 0.01, photo_frame=0.35)
    # a render that IS another patch of the photo (as display floats, as compare() hands it)
    render = photo[100:612, 300:812].astype(np.float64) / 255.0
    ok = G.compare_shot(render, photo, shot)
    assert ok["pass"], ok["best"]["out"]
    blurred = ndimage.gaussian_filter(render, (6, 6, 0))
    bad = G.compare_shot(blurred, photo, shot)
    assert not bad["pass"] and any(k.startswith("band") or k == "slope" for k in bad["best"]["out"])
    flat = np.full_like(render, render.mean((0, 1)))
    assert not G.compare_shot(flat, photo, shot)["pass"]


def test_ridge_period_reads_back():
    n = 800
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    lum = 0.5 + 0.2 * np.sin(2 * np.pi * (x * 0.94 + y * 0.34) / 11.0)
    img = (np.stack([lum] * 3, -1) * 255).astype(np.uint8)
    assert G.ridge_period_px(img) == pytest.approx(11.0, rel=0.12)


def test_photo_crops_stay_inside():
    photo = np.zeros((300, 500, 3), np.uint8)
    cs = G.photo_crops(photo, 100)
    assert len(cs) == G.CROPS and all(c.shape == (100, 100, 3) for c in cs)
    assert len(G.photo_crops(photo, 400)) == 1  # too big for the grid: one centred crop


def _finger_shell():
    half, r = 0.03, 0.008
    bs = S.field_capsule(half, r, 0.5e-3)
    v, t = S.capsule_mesh(half, r, segments=40, body_rings=40, cap_rings=8)
    return bs, ShellMap.build(v, t, inner=0.002, outer=0.002), v


def _sdf(bs):
    return lambda p: bs.sample(np.asarray(p, np.float64), 0)


def test_vellus_follows_a_rigid_pose_exactly():
    from orrunrender.strands import vellus

    bs, sh, v = _finger_shell()
    rest = vellus(bs, 300, seed=2, region=lambda p: p[:, 2] > 0.003)
    c, s_ = np.cos(0.5), np.sin(0.5)
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    t = np.array([0.01, -0.02, 0.005])
    sh.pose(v @ R.T + t)
    posed, keep = G.carry_strands(rest, sh)
    assert keep.all()
    assert np.allclose(posed.points, rest.points @ R.T + t, atol=2e-7)


def test_vellus_on_a_bent_finger_stays_rooted_and_outside():
    from orrunrender.strands import vellus

    bs, sh, v = _finger_shell()
    rest = vellus(bs, 400, seed=3, region=lambda p: p[:, 2] > 0.003)
    bent = v.copy()
    ang = np.radians(40.0) * np.clip(v[:, 0] / 0.03, 0.0, 1.0)  # the far half bends down about y
    x, z = v[:, 0].copy(), v[:, 2].copy()
    bent[:, 0] = np.where(x > 0, x * np.cos(ang) + z * np.sin(ang), x)
    bent[:, 2] = np.where(x > 0, -x * np.sin(ang) + z * np.cos(ang), z)
    sh.pose(bent)
    assert sh.check()["inverted"] == 0
    posed, keep = G.carry_strands(rest, sh)
    row = G.vellus_checks(rest, posed, sh, _sdf(bs))
    assert row["pass"], row
    assert row["hairs"] == int(keep.sum()) >= 380


class _Hand:
    """A flat test hand: wrist at x=0, knuckles at x=0.09, palm facing -z (palm normal (0, 0, -1)), thumb on +y."""

    J = {
        "l_wrist": (0.0, 0, 0),
        "l_index1": (0.09, 0.03, 0),
        "l_middle1": (0.09, 0.01, 0),
        "l_ring1": (0.09, -0.01, 0),
        "l_pinky1": (0.085, -0.03, 0),
        "l_index2": (0.13, 0.03, 0),
        "l_middle2": (0.135, 0.01, 0),
        "l_ring2": (0.13, -0.01, 0),
        "l_pinky2": (0.115, -0.03, 0),
        "l_thumb2": (0.04, 0.06, 0),
        "l_thumb_null": (0.07, 0.09, 0),
    }

    def joint(self, name):
        return np.array(self.J[name], np.float64)

    def palm_normal(self, side):
        return np.array([0.0, 0.0, -1.0])


def test_vellus_only_on_the_back_of_the_hand():
    reg = G.vellus_region(_Hand())
    p = np.array(
        [
            [0.05, 0.0, 0.01],  # back of the hand: hair
            [0.05, 0.0, -0.01],  # palm: none
            [0.10, 0.0, 0.01],  # past the knuckles (a finger): none
            [0.089, 0.0, 0.01],  # within 2 mm of the knuckle line: none
            [0.065, 0.085, 0.01],
        ]
    )  # the thumb's segments: none
    assert reg(p).tolist() == [True, False, False, False, False]
    with_phalanx = G.vellus_region(_Hand(), proximal_phalanx=True)
    assert with_phalanx(p[2:3]).tolist() == [True]  # the proximal segment, when the trait is on


def test_macro_lens_has_a_real_aperture():
    from orrunrender.scene import Camera

    for fov in (3.0, 7.0, 9.5):
        cam = Camera(
            position=(0, 0, 0.18), target=(0, 0, 0), fov_deg=fov, width=64, height=64, fstop=G.macro_fstop(fov)
        )
        assert cam.lens()[0] == pytest.approx(100.0 / 22.0 * 1e-3, rel=1e-6)  # 100 mm at f/11: 4.5 mm radius


def test_vellus_checks_fail_without_hair_or_with_a_tilted_pose():
    from orrunrender.strands import vellus

    bs, sh, v = _finger_shell()
    rest = vellus(bs, 200, seed=5, region=lambda p: p[:, 2] > 0.003)
    sh.pose(v)
    posed, _keep = G.carry_strands(rest, sh)
    assert G.vellus_checks(rest, posed, sh, _sdf(bs), requested=200)["pass"]
    assert not G.vellus_checks(rest, posed, sh, _sdf(bs), requested=400)["pass"]  # half the hair went missing
    tilted = posed.points.copy()
    counts = np.asarray(posed.counts)
    start = np.r_[0, np.cumsum(counts)[:-1]]
    tilted[start + 1] += np.array([0.0, 0.0, 3e-4])  # stand every hair up: the lift no longer matches the rest
    from orrunrender.strands import Strands

    bad = Strands(tilted, posed.counts, posed.widths, posed.hair)
    assert not G.vellus_checks(rest, bad, sh, _sdf(bs))["pass"]


def test_gate_fails_on_missing_rows():
    assert G.gate_rows(None)
    assert G.gate_rows({"error": "boom"})
    ok_shot = {"pass": True, "best": {"out": {}}}
    full = {"vellus": {"pass": True}, "photo": {s.name: ok_shot for s in G.SHOTS}}
    assert G.gate_rows(full) == []
    full["photo"]["fingertip_pad"] = {"pass": False, "best": {"out": {"band2": {}}}}
    assert any("fingertip_pad" in b for b in G.gate_rows(full))
    full["photo"]["fingertip_pad"] = ok_shot
    full["back_of_hand"] = {"denoised": False}
    assert any("not denoised" in b for b in G.gate_rows(full))


def test_photo_fetch_waits_out_rate_limits(tmp_path):
    import urllib.error

    calls, slept = [], []

    def fetch(url, dst):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 429, "Too many requests", None, None)
        return dst

    got = G._fetch_patiently(fetch, "https://x/a.jpg", tmp_path / "a.jpg", log=lambda _s: None, sleep=slept.append)
    assert got == tmp_path / "a.jpg" and len(calls) == 3 and slept == [30, 90]

    def gone(url, dst):
        raise urllib.error.HTTPError(url, 404, "Not found", None, None)

    with pytest.raises(urllib.error.HTTPError):
        G._fetch_patiently(gone, "https://x/b.jpg", tmp_path / "b.jpg", log=lambda _s: None, sleep=slept.append)
    assert slept == [30, 90]


def test_envelope_comes_from_skin_inside_the_roi():
    """Crops off the skin (background, cloth, edges) must not widen or shift the envelope: a photo that is skin only
    inside its ROI, flat grey elsewhere, still passes a patch of that skin and fails a flat render."""
    skin = _skin_texture(1024, seed=3)
    photo = np.full((2048, 2048, 3), 128, np.uint8)
    roi = (0.25, 0.25, 0.75, 0.75)
    photo[512:1536, 512:1536] = skin
    shot = G.Shot("t", "x", 0.01, photo_frame=0.35 / 2)  # the same skin scale as the full-skin test photo
    render = skin[100:612, 300:812].astype(np.float64) / 255.0
    ok = G.compare_shot(render, photo, shot, roi)
    assert ok["pass"], ok["best"]["out"]
    assert G.in_roi(photo, roi).shape[:2] == (1024, 1024)
    flat = np.full_like(render, render.mean((0, 1)))
    assert not G.compare_shot(flat, photo, shot, roi)["pass"]


def test_a_render_coarser_than_the_photo_fails():
    photo = _skin_texture()
    shot = G.Shot("t", "x", 0.01, photo_frame=0.35)
    render = photo[100:612, 300:812].astype(np.float64) / 255.0
    ok = G.compare_shot(render, photo, shot)
    assert ok["fine_enough"] and ok["render_crop_px"] >= 0.9 * ok["best"]["crop_px"]
    small = render[::3, ::3]  # the same skin seen with a third of the pixels
    bad = G.compare_shot(small, photo, shot)
    assert not bad["fine_enough"] and not bad["pass"]
    row = {"vellus": {"pass": True}, **{s.name: {"denoised": True} for s in G.SHOTS},
           "photo": {s.name: {**bad, "pass": False} for s in G.SHOTS}}
    assert any("coarser than the photo" in b for b in G.gate_rows(row))


def test_chroma_split_ignores_shading_and_sees_pigment():
    """Shading that tints the colour with the light is not colour unevenness; blotches of pigment are."""
    n = 512
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    shade = 0.5 + 0.25 * np.sin(x / 40.0) * np.cos(y / 55.0)  # low-frequency light
    base = np.array([0.85, 0.62, 0.5])
    lit = np.clip(shade[..., None] * base[None, None, :] * (1.0 + 0.2 * (0.5 - shade)[..., None] * np.array([1, 0, -1])), 0, 1)
    rng = np.random.default_rng(1)
    blot = ndimage.gaussian_filter(rng.standard_normal((n, n)), 12.0)
    blot /= blot.std()
    pig = np.clip(lit * np.stack([1 + 0.08 * blot, np.ones_like(blot), 1 - 0.08 * blot], -1), 0, 1)
    flat = G.chroma_split(lit)
    mottled = G.chroma_split(pig)
    assert all(mottled[s][i] > 3 * flat[s][i] for s in G.CHROMA_SPLIT_SCALES for i in (0, 1))
    row = G.compare_shot(pig, _skin_texture(), G.Shot("t", "x", 0.01, photo_frame=0.35))
    assert set(row["chroma_split"]) == {"render", "photo_mean_min_max"} and "rg16" in row["chroma_split"]["render"]
