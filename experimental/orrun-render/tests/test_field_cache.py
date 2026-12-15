"""FR4: light caches glued to the unified field's brick facings, the N3b skin exit cache on them, motion of field
instances (cache, denoiser, Vector pass), the viewport firefly clamp and the AgX display transform.

References: the white furnace (exact), the uncached path trace of the same scene, and the mesh of the same ball
through the mesh cache (the bias the N3 cache already has)."""
import numpy as np
import pytest
import warp as wp

from orrunrender import Renderer
from orrunrender import display as D
from orrunrender import metrics as M
from orrunrender.aov import render_layers
from orrunrender.bench import scenes as S
from orrunrender.cache import FIELD_GAP, FieldCache
from orrunrender.denoise import Denoiser
from orrunrender.field import from_sdf
from orrunrender.field_gpu import FieldUpload
from orrunrender.scene import FieldInstance, Scene, uv_sphere

C, R = (0.35, -0.3, 0.3), 0.3


def cornell_ball(width, height, field: bool, mat=None) -> Scene:
    s = S.cornell(width, height, max_bounces=4)
    s.meshes = [m for m in s.meshes if m.name != "short_box"]
    m = s.meshes[0].material if mat is None else mat(s)
    if field:
        s.add_field("ball", S.field_sphere(C, R, R / 24), m)
    else:
        s.add_mesh("ball", *uv_sphere(C, R, 128, 256), m)
    return s


def ball_mask(scene_w, device):
    r = Renderer(cornell_ball(scene_w, scene_w, False), device=device, cache=True)
    r.render(1)
    pos = r.gbuf.pos.numpy().reshape(scene_w, scene_w, 3).copy()
    return np.linalg.norm(pos - np.array(C), axis=-1) < R + 0.01


def test_entries_glue_to_facings_and_split_sheets(device):
    """Every surface sample lands in an entry of its own brick and dominant facing; two sheets facing the same way
    inside one brick (two stacked slabs) get separate entries, so their light never mixes."""
    cell = 0.02

    def slabs(p):  # two slabs, tops at z = 0.06 and z = 0.14 (4 cells apart): both tops face +z
        z = p[:, 2]
        a = np.maximum(z - 0.06, 0.02 - z)
        b = np.maximum(z - 0.14, 0.10 - z)
        box = np.maximum(np.abs(p[:, 0]) - 0.2, np.abs(p[:, 1]) - 0.2)
        return np.maximum(np.minimum(a, b), box)

    bs = from_sdf(slabs, (-0.25, -0.25, -0.05), (0.25, 0.25, 0.2), cell)
    up = FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], 0)], device)
    fc = FieldCache(up, device, cells=1 << 16)
    assert fc.n_samples > 0 and fc.res in (1, 2, 4, 8)
    split = fc.arrays["f_split"].numpy()
    assert np.isfinite(split[split < 1e30]).all() and (split < 1e30).any(), "stacked tops must split"
    # entries of a split facing: the centroids of its two sheets lie more than FIELD_GAP cells apart
    slot = fc.arrays["f_slot"].numpy()
    rr = fc.res * fc.res
    k = np.nonzero(split < 1e30)[0][0]
    a = fc.cen[slot[k]:slot[k] + rr]
    b = fc.cen[slot[k] + rr:slot[k] + 2 * rr]
    za = np.nanmean(a[:, 2])
    zb = np.nanmean(b[:, 2])
    assert abs(zb - za) > FIELD_GAP


def test_cached_field_furnace(device):
    """A white-lit field ball through its facing entries shows exactly albedo x sky (0.8)."""
    sc = S.furnace("field", 0.8, 32, 32)
    r = Renderer(sc, device=device, cache=True)
    assert r.cache.field is not None and r.cache.field.n_sites > 0
    for _ in range(16):
        r.update_cache()
    r.reset()
    img = r.render(4).mean(-1)
    black = Renderer(S.furnace("field", 0.0, 32, 32), device=device).render(32, seed=1).mean(-1)
    m = black < 0.01  # pixels fully on the ball
    assert abs(float(img[m].mean()) - 0.8) < 0.008


@pytest.mark.parametrize("sss", [False, True])
def test_cached_field_ball_matches_path_trace(device, sss):
    """The cached viewport's field ball against the uncached path trace, next to the mesh ball through the mesh
    cache. Measured (48 px, 32 updates, 16 spp): diffuse field 1.04-1.06 vs mesh 1.03 (before FR4, with no field
    entries, the field ball read 2.05); subsurface (N3b exit cache on facings) field 1.05 vs mesh 1.02."""
    mat = None
    if sss:
        def mat(s):
            return s.add_material((0.8, 0.5, 0.4), subsurface=1.0, subsurface_radius=(0.06, 0.03, 0.015))
    ball = ball_mask(48, device)
    out = {}
    for field in (True, False):
        ref = Renderer(cornell_ball(48, 48, field, mat), device=device).render(128, seed=2)
        r = Renderer(cornell_ball(48, 48, field, mat), device=device, cache=True)
        if field and sss:
            assert r.cache.f_sss_threads > 0  # the skin entries on the facings walk
        for _ in range(32):
            r.update_cache()
        r.reset()
        c = r.render(16, seed=1)
        out[field] = float(c[ball].mean() / ref[ball].mean())
    assert abs(out[True] - 1) < 0.09, out
    assert abs(out[True] - out[False]) < 0.05, out


def test_moved_instance_keeps_its_light_and_history(device):
    """Entries are addressed through the brick: a moved field instance keeps its cached light with no update, the
    G-buffer names its pixels, and the denoiser reprojects them through the motion instead of dropping history."""
    sc = S.furnace("field", 0.8, 32, 32)
    r = Renderer(sc, device=device, cache=True)
    for _ in range(16):
        r.update_cache()
    r.reset()
    before = r.render(4)
    m = np.eye(4)
    m[0, 3] = 0.15
    r.move_field(0, m)
    np.testing.assert_allclose(r.motion_to_prev()[0][:3, 3], [-0.15, 0, 0], atol=1e-12)
    r.reset()
    after = r.render(4)
    assert abs(float(after.mean()) / float(before.mean()) - 1) < 0.01
    np.testing.assert_allclose(r.field_prev.numpy()[0][:3, 3], [-0.15, 0, 0], atol=1e-6)
    lens = {}
    for motion in (True, False):
        dn = Denoiser(r)
        r.reset()
        r.render(1)
        dn()
        m[0, 3] += 0.05
        r.move_field(0, m)
        r.reset()
        r.render(1)
        if not motion:
            r.field_prev.assign(np.tile(np.eye(4, dtype=np.float32), (1, 1, 1)))
        dn()
        ins = r.gbuf.ins.numpy()
        lens[motion] = float(dn.o_len.numpy()[ins >= 0].mean())
    assert lens[True] > 1.9 and lens[True] > lens[False] + 0.2, lens


def test_vector_pass_carries_instance_motion(device):
    """The Vector pass of a still camera shows a moving field instance's motion (raster px, XY to the previous
    frame) on its pixels and nothing elsewhere."""
    s = S.furnace("field", 0.8, 32, 32)
    f = s.fields[0]
    f.matrix_prev = np.array(f.matrix, float).copy()
    f.matrix_prev[0, 3] -= 0.1
    L = render_layers(s, 4, device=device)
    v = L["Vector"]
    cov = L["Depth"][..., 0] < 1e9
    assert np.abs(v[~cov]).max() == 0
    xy = v[cov][:, :2]
    assert (xy[:, 0] < -0.5).mean() > 0.95  # moved toward -x on screen (the furnace camera looks along +y)
    assert np.abs(v[cov][:, 2:]).max() == 0  # no matrix_next: no motion from the next frame


def test_firefly_clamp_only_cuts_indirect_in_the_viewport(device):
    """clamp_indirect cuts light found past the first hit in the cached frame only; 0 turns it off. One warmed cache
    serves every clamp value (CUDA's atomic adds make two caches' updates differ in the last bits)."""
    s = cornell_ball(32, 32, True)
    imgs = {}
    r = Renderer(s, device=device, cache=True, young_cnt=64)
    r.update_cache()
    for clamp in (0.0, 1e9, 0.02):
        r.clamp_indirect = clamp
        r.reset()
        imgs[clamp] = r.render(8, seed=3)
    np.testing.assert_array_equal(imgs[0.0], imgs[1e9])
    assert imgs[0.02].mean() < imgs[0.0].mean()
    plain = [Renderer(s, device=device, clamp_indirect=c).render(4, seed=1) for c in (0.0, 0.02)]
    np.testing.assert_array_equal(plain[0], plain[1])  # film / path-traced renders are never clamped


def test_agx_display_transform(device):
    v = np.array([[0.0] * 3, [0.18] * 3, [1.0] * 3, [16.0] * 3, [4.0, 0.2, 0.05]])
    a = D.agx(v)
    assert a[0].max() == 0 and 0.48 < a[1, 0] < 0.52 and 0.75 < a[2, 0] < 0.83 and a[3, 0] > 0.98
    assert a[4, 0] > a[4, 1] > a[4, 2] and a[4, 1] > 0.5  # bright red bleaches toward white, keeps its hue order
    ramp = D.agx(np.geomspace(1e-4, 64, 200)[:, None].repeat(3, 1))[:, 0]
    assert (np.diff(ramp) >= 0).all()
    np.testing.assert_array_equal(D.to_display8(v, "standard"), M.to_srgb8(v))
    dev = D.display_device(wp.array(v.astype(np.float32), dtype=wp.vec3, device=device)).numpy().reshape(-1, 3)
    assert np.abs(dev.astype(int) - D.to_display8(v).astype(int)).max() <= 1
    with pytest.raises(ValueError):
        D.to_display(v, "filmic")
