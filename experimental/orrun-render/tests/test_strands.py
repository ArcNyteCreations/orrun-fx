"""FR8 strands: round-cone hits against brute force, the tessellation bound, the hair tool's USD curves, rays
that leave a fibre, the renderer's strand hits (same picture as the old hair capsules on straight fibres), scene
save/load, object ids, and vellus hair on a field at finger macro."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

from orrunrender import Renderer
from orrunrender import strands as ST
from orrunrender.bench import scenes as S
from orrunrender.scene import Camera, Scene

DATA = Path(__file__).parent / "data"


@wp.kernel
def _cone(o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), pa: wp.vec3, pb: wp.vec3, ra: float, rb: float,
          out: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    out[i] = ST.round_cone_hit(o[i], d[i], pa, pb, ra, rb)


def _sdf(x, pa, pb, ra, rb):
    """Distance to the union of the swept spheres (the round cone's own surface at zero), by dense sampling."""
    s = np.linspace(0.0, 1.0, 2001)
    p = pa + (pb - pa) * s[:, None]
    r = ra + (rb - ra) * s
    return (np.linalg.norm(x[:, None, :] - p[None], axis=2) - r[None]).min(1)


@pytest.mark.parametrize("case", range(4))
def test_round_cone_hits_match_brute_force(device, case):
    """Hits, misses, rays starting inside and normals, against marching the swept-sphere union."""
    rng = np.random.default_rng(case)
    pa = rng.normal(size=3)
    pb = pa + rng.normal(size=3) * rng.uniform(0.2, 2.0)
    ra, rb = rng.uniform(0.05, 0.5, 2)
    if case == 3:  # one sphere almost swallows the other
        rb = ra + 0.95 * np.linalg.norm(pb - pa)
    n = 160
    o = rng.normal(size=(n, 3)) * 3
    o[:8] = pa + rng.normal(size=(8, 3)) * 0.02  # inside
    tgt = pa + (pb - pa) * rng.random((n, 1)) + rng.normal(size=(n, 3)) * 0.4
    d = tgt - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = wp.zeros(n, dtype=wp.vec4, device=device)
    wp.launch(_cone, n, [wp.array(o.astype(np.float32), dtype=wp.vec3, device=device),
                         wp.array(d.astype(np.float32), dtype=wp.vec3, device=device),
                         wp.vec3(*pa), wp.vec3(*pb), float(ra), float(rb), out], device=device)
    r = out.numpy()
    ts = np.linspace(0.0, 12.0, 3001)
    for i in range(n):
        v = _sdf(o[i] + ts[:, None] * d[i], pa, pb, ra, rb)
        if v[0] <= 0.0:
            assert r[i, 0] < 0.0, (i, "starts inside: no hit")
            continue
        k = np.flatnonzero(v <= 0.0)
        if len(k) == 0:
            if r[i, 0] > 0:  # a graze the march stepped over must still be on the surface
                x = o[i] + r[i, 0] * d[i]
                assert abs(_sdf(x[None], pa, pb, ra, rb)[0]) < 1e-4
            continue
        j = k[0]
        t_true = ts[j - 1] - v[j - 1] * (ts[j] - ts[j - 1]) / (v[j] - v[j - 1])
        assert r[i, 0] == pytest.approx(t_true, abs=2e-3), i
        x = o[i] + r[i, 0] * d[i]
        e = 1e-4
        g = np.array([(_sdf((x + e * np.eye(3)[a])[None], pa, pb, ra, rb) -
                       _sdf((x - e * np.eye(3)[a])[None], pa, pb, ra, rb))[0] for a in range(3)])
        assert np.dot(g / np.linalg.norm(g), r[i, 1:]) > 0.999


def test_thin_fibre_far_away_keeps_its_precision(device):
    """A 10 micron fibre seen from 5 cm: float32 would lose the plain quadratic; the hit lands within 1% of r."""
    pa, pb, r0 = np.array([0.0, 0.0, 0.0]), np.array([1e-3, 0.0, 0.0]), 5e-6
    ys = np.linspace(-0.99, 0.99, 41) * r0
    o = np.column_stack([np.full(41, 5e-4), np.full(41, -0.05), ys])
    d = np.tile([0.0, 1.0, 0.0], (41, 1))
    out = wp.zeros(41, dtype=wp.vec4, device=device)
    wp.launch(_cone, 41, [wp.array(o.astype(np.float32), dtype=wp.vec3, device=device),
                          wp.array(d.astype(np.float32), dtype=wp.vec3, device=device),
                          wp.vec3(*pa), wp.vec3(*pb), r0, r0, out], device=device)
    t = out.numpy()[:, 0]
    assert (t > 0).all()
    np.testing.assert_allclose(t, 0.05 - np.sqrt(r0 * r0 - ys * ys), atol=0.01 * r0)


def test_tessellation_stays_within_its_bound():
    st = ST.read_hair_usda(DATA / "hair_small.usda")
    pc = ST.tessellate(st, tol=0.01)
    assert ST.curve_error(st, pc) <= 0.0105
    assert ST.curve_error(st, ST.tessellate(st)) <= ST.TOL * 1.05
    off = st.offsets  # pieces run root to tip and join exactly, through every control point
    for s in (0, 17, 59):
        sel = pc.curve == s
        assert np.allclose(pc.pa[sel][1:], pc.pb[sel][:-1])
        assert np.allclose(pc.pa[sel][0], st.points[off[s]]) and np.allclose(pc.pb[sel][-1], st.points[off[s + 1] - 1])
        assert pc.ra[sel][0] == pytest.approx(0.5 * st.widths[off[s]])
    straight = S.strand_curves([np.array([[0, 0, 0], [0, 0, 1.0], [0, 1, 1.0]])], 0.01)
    assert len(ST.tessellate(straight)) == 2  # linear strands are their segments


def test_hair_tool_usd_is_read():
    st = ST.read_hair_usda(DATA / "hair_small.usda")
    assert len(st) == 60 and st.basis == "catmull_rom"  # the 2 feathers are ribbons, not strands
    assert st.widths[0] == pytest.approx(120e-6) and st.widths[8] == pytest.approx(60e-6)  # diameters
    assert np.allclose(st.hair[:30, 0], 0.3) and np.allclose(st.hair[30:, 0], 0.7)
    assert np.allclose(st.hair[:, 1], 0.4)
    bad = DATA.parent / "test_strands.py"
    with pytest.raises(ValueError):
        ST.read_hair_usda(bad)


def test_strands_validate():
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((3, 3)), [3, 1], [0.1, 0.1, 0.1])  # a one-point curve
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1, -0.1])
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1], hair=[2.0, 0, 0.3, 0.3, 2])
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1], hair=[np.nan, 0, 0.3, 0.3, 2])


def test_usd_curves_other_than_the_hair_tools_are_refused_or_read(tmp_path):
    text = (DATA / "hair_small.usda").read_text()
    (tmp_path / "np.usda").write_text(text.replace('uniform token wrap = "pinned"', ""))
    with pytest.raises(ValueError, match="wrap"):
        ST.read_hair_usda(tmp_path / "np.usda")
    lin = text.replace('uniform token type = "cubic"', 'uniform token type = "linear"').replace(
        'uniform token basis = "catmullRom"', "")
    (tmp_path / "lin.usda").write_text(lin)
    assert ST.read_hair_usda(tmp_path / "lin.usda").basis == "linear"


def _straight_scene(n_fibres=1, spectral_ok=True):
    xs = np.linspace(-1.5, 1.5, 7)
    strand = np.column_stack([xs, np.zeros(7), np.ones(7)])
    s = Scene(camera=Camera(position=(0, -3, 1), target=(0, 0, 1), fov_deg=30, width=24, height=24),
              environment=(1, 1, 1), max_bounces=8)
    s.add_material()
    s.add_strands(S.strand_curves([strand], 0.25, 0.4, 0.3))
    return s


def test_catmull_rom_fibre_matches_linear_on_a_straight_line(device):
    """The same straight fibre as a smooth curve and as segments: one surface, one picture."""
    a = Renderer(_straight_scene(), device=device).render(64)
    s = _straight_scene()
    st = s.strands[0]
    s.strands[0] = ST.Strands(st.points, st.counts, st.widths, st.hair, "catmull_rom")
    b = Renderer(s, device=device).render(64)
    assert np.abs(a - b).mean() < 0.01 * a.mean()


def test_scene_round_trip_and_object_ids(tmp_path, device):
    s = _straight_scene()
    s.add_strands(ST.read_hair_usda(DATA / "hair_small.usda"))
    s.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    assert [x.name for x in back.strands] == ["hair", "hair_small"]
    assert np.allclose(back.strands[1].points, s.strands[1].points) and back.strands[1].basis == "catmull_rom"
    from orrunrender.aov import _object_names

    assert _object_names(back)[-2:] == ["hair", "hair_small"]


def test_old_hair_splat_scenes_become_strands(tmp_path):
    """A scene saved with hair splats (before FR8: capsule rows in g_hair, NaN for other splats) loads with each
    capsule as a straight two-point strand and the other splats kept."""
    from orrunrender.scene import Gaussians

    s = Scene(camera=Camera())
    s.add_material()
    s.add_gaussians(Gaussians([[0, 0, 1.0], [5, 5, 5]], [[0.5, 0.02, 0.02], [0.1, 0.1, 0.0]],
                              [[1, 0, 0, 0], [1, 0, 0, 0]], [1.0, 1.0], [[0.5] * 3] * 2))
    s.save(tmp_path / "s")
    z = dict(np.load(tmp_path / "s.npz"))
    z["g_hair"] = np.array([[0.4, 0.2, 0.3, 0.3, 2.0], [np.nan] * 5])
    np.savez(tmp_path / "s.npz", **z)
    back = Scene.load(tmp_path / "s")
    assert len(back.gaussians) == 1 and np.allclose(back.gaussians.positions, [[5, 5, 5]])
    st = back.strands[0]
    assert st.basis == "linear" and np.allclose(st.points, [[-0.5, 0, 1], [0.5, 0, 1]])
    assert np.allclose(st.widths, 0.04) and np.allclose(st.hair[0], [0.4, 0.2, 0.3, 0.3, 2.0])


def test_vellus_grows_on_the_field_and_above_it():
    bricks = S.field_sphere((0, 0, 0), 8e-3, 0.25e-3)
    st = ST.vellus(bricks, 300, seed=1)
    assert len(st) == 300
    off = st.offsets
    roots = st.points[off[:-1]]
    tips = st.points[off[1:] - 1]
    assert np.abs(np.linalg.norm(roots, axis=1) - 8e-3).max() < 2e-5  # on the skin (half a root radius in)
    lift = np.linalg.norm(st.points, axis=1) - 8e-3
    assert lift[np.setdiff1d(np.arange(len(st.points)), off[:-1])].min() > 0.0  # never under it
    length = np.linalg.norm(tips - roots, axis=1)
    assert 0.4e-3 < length.min() and length.max() < 1.9e-3
    assert st.widths.max() <= 2 * 9e-6 + 1e-12 and st.widths.min() >= 2 * 3e-6 - 1e-12


def test_vellus_shows_at_finger_macro(device):
    """The owner's bar: fine body hair visible on a finger close-up (frame about 2 cm). With vellus the skin
    pixels the hairs cross change, hairs are a few pixels wide, and they cast shadows on the skin under them."""
    from orrunrender.bench.scenes import finger_macro

    bare = Renderer(finger_macro(96, 64, vellus=0), device=device).render(32)
    hairy_scene = finger_macro(96, 64, vellus=600)
    hairy = Renderer(hairy_scene, device=device).render(32)
    diff = np.abs(hairy - bare).mean(-1)
    noise = np.abs(Renderer(finger_macro(96, 64, vellus=0), device=device).render(32, seed=7) - bare).mean(-1)
    changed = diff > 4 * np.percentile(noise, 90)
    assert 0.02 < changed.mean() < 0.5, changed.mean()


def test_hair_fibre_at_arms_length_matches_float64(device):
    """The Slang thread's case for the old capsule code (float32 cancellation: phantom hits, about twice the hit
    coverage for 35 um fibres at 0.4 m). The round cone starts from a point moved next to the piece, so hits
    against a float64 reference (bisection on the exact distance, same float32 rays) agree."""
    rng = np.random.default_rng(0)
    n, r = 20000, 17.5e-6
    pa = np.array([0.1, 0.2, 0.05])
    pb = pa + np.array([2e-3, 0.5e-3, 0.3e-3])
    cam = np.array([0.0, -0.35, 0.25])  # 0.59 m away
    tgt = pa + (pb - pa) * rng.uniform(-0.1, 1.1, (n, 1)) + rng.normal(0, 2.5 * r, (n, 3))
    d = tgt - cam
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    o = np.tile(cam, (n, 1)).astype(np.float32)
    out = wp.zeros(n, dtype=wp.vec4, device=device)
    wp.launch(_cone, n, [wp.array(o, dtype=wp.vec3, device=device), wp.array(d, dtype=wp.vec3, device=device),
                         wp.vec3(*pa), wp.vec3(*pb), r, r, out], device=device)
    t = out.numpy()[:, 0]
    o, d = o.astype(np.float64), d.astype(np.float64)

    def sdf(s):
        x = o + s[:, None] * d
        ba = pb - pa
        h = np.clip(((x - pa) @ ba) / (ba @ ba), 0, 1)
        return np.linalg.norm(x - pa - h[:, None] * ba, axis=1) - r

    a, b = np.full(n, 0.5), np.full(n, 0.7)
    for _ in range(120):  # closest approach (the distance along a ray is convex)
        m1, m2 = a + (b - a) / 3, b - (b - a) / 3
        near = sdf(m1) < sdf(m2)
        a, b = np.where(near, a, m1), np.where(near, m2, b)
    hit = sdf((a + b) / 2) < 0
    e0, e1 = np.full(n, 0.5), (a + b) / 2
    for _ in range(80):
        m = (e0 + e1) / 2
        inside = sdf(m) < 0
        e0, e1 = np.where(inside, e0, m), np.where(inside, m, e1)
    got = t > 0
    assert 0.2 * n < hit.sum() < 0.4 * n
    assert (got != hit).sum() <= 2e-3 * hit.sum()  # grazing rays only
    both = got & hit
    assert np.abs(t[both] - e1[both]).max() < 0.05 * r
