"""N3: surface-glued radiance cache (orrunrender.cache)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from orrunrender.bench import scenes as S
from orrunrender.cache import GluedCache, tri_cell
from orrunrender.render import Renderer

DEV = "cpu"


@wp.kernel
def _cells(x: wp.array(dtype=wp.vec3), res: int, out: wp.array(dtype=int)):
    t = wp.tid()
    out[t] = tri_cell(x[t], wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), res)


def test_cells_cover_the_triangle():
    """Every point of a triangle maps to one of its res (res + 1) / 2 cells, as the update walks them."""
    res = 5
    rng = np.random.default_rng(1)
    uv = rng.random((4000, 2))
    uv = np.where(uv.sum(1, keepdims=True) > 1, 1 - uv, uv)
    pts = np.c_[uv, np.zeros(len(uv))].astype(np.float32)
    out = wp.zeros(len(pts), dtype=int, device=DEV)
    wp.launch(_cells, dim=len(pts), inputs=[wp.array(pts, dtype=wp.vec3, device=DEV), res, out], device=DEV)
    cells = out.numpy()
    i, j = cells // res, cells % res
    assert ((i + j) <= res - 1).all()
    assert len(np.unique(cells)) == res * (res + 1) // 2


def test_layout_sizes_cells_by_area():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [4, 0, 0], [0, 4, 0]], float)
    t = np.array([[0, 1, 2], [3, 4, 5]])
    c = GluedCache(v, t, 2, 3, np.array([1, 2, 0]), wp.get_device(DEV), cells=1000)
    res = c.data.tri_res.numpy()
    assert res[1] == pytest.approx(4 * res[0], abs=1)  # 16x the area, 4x the resolution
    # both sides of every valid cell, plus Gaussians: two-sided surfel and blob 2, closed shell 1
    expect = 2 * sum(r * (r + 1) // 2 for r in res) + 2 + 1 + 2
    assert c.n_threads == expect


def test_cached_render_matches_path_tracing():
    """Paths that end in the cache give the same image as full paths (cornell box after 64 cache frames,
    within 5%: the cache stores each cell's light at one point, and since N3c the camera's own hit reads
    its indirect light and shadow ratio from the cache too)."""
    s = S.cornell(32, 32)
    ref = Renderer(s, device=DEV).render(512, seed=3)
    r = Renderer(s, device=DEV, cache=True)
    for _ in range(64):
        r.update_cache(rays=2)
    img = r.render(256, seed=4)
    np.testing.assert_allclose(img.mean((0, 1)), ref.mean((0, 1)), rtol=0.05)


def test_cache_needs_cache_flag_and_rgb():
    s = S.cornell(8, 8)
    with pytest.raises(RuntimeError):
        Renderer(s, device=DEV).update_cache()
    with pytest.raises(NotImplementedError):
        Renderer(s, device=DEV, spectral=True, cache=True)


def test_skin_reads_walked_light_from_the_cache():
    """N3b: skin entries hold the light leaving them (a walk per entry, the irradiance cache at its exit);
    camera rays that hit skin read it instead of walking. Within 4% of full path tracing, and a single
    frame is far less noisy."""
    s = S.skin(width=24, height=24, kind="mesh")
    ref = Renderer(s, device=DEV).render(512, seed=3)
    r = Renderer(s, device=DEV, cache=True)
    assert r.cache.sss_threads > 0
    for _ in range(48):
        r.update_cache(rays=2)
    assert (r.cache.data.lcnt.numpy() > 0).sum() == r.cache.sss_threads
    img = r.render(128, seed=4)
    np.testing.assert_allclose(img.mean((0, 1)), ref.mean((0, 1)), rtol=0.04)
    r.reset()
    one = r.render(1, seed=9)
    one_plain = Renderer(s, device=DEV).render(1, seed=9)
    assert np.abs(one - ref).mean() < 0.7 * np.abs(one_plain - ref).mean()


def test_still_camera_hands_over_to_unbiased_paths():
    """Still view: cached frames first, then full paths that never read the cache; the blend
    converges to the uncached image."""
    from orrunrender.render import STILL_CACHE_WEIGHT

    sc = S.cornell(32, 24)
    plain = Renderer(sc, device=DEV).render(256, seed=3)
    r = Renderer(sc, device=DEV, cache=True)
    for _ in range(32):
        r.update_cache(1)
    r.reset()
    cached = r.render(STILL_CACHE_WEIGHT, seed=5, chunk=1)
    img = r.render_unbiased(256, seed=7)
    u = r.u_sum.numpy().reshape(img.shape) / r.u_samples
    k = STILL_CACHE_WEIGHT
    assert np.allclose(img, (cached * k + u * 256) / (k + 256), atol=1e-5)
    assert abs(float(u.mean()) / float(plain.mean()) - 1) < 0.02
    assert abs(float(img.mean()) / float(plain.mean()) - 1) < 0.02
    r.reset()
    assert r.u_samples == 0
    with pytest.raises(RuntimeError):
        Renderer(sc, device=DEV).render_unbiased(1)


def test_splat_peeling_cuts_coverage_noise():
    """N3d: the camera ray composites translucent splats by coverage instead of picking one at random,
    so the cached 1-spp frame of the hybrid scene (translucent splat sheet) is less noisy, and the
    converged cached image doesn't move."""
    from orrunrender import metrics as M

    s = S.hybrid(48, 32)
    ref = Renderer(s, device=DEV).render(512, seed=99)
    r = Renderer(s, device=DEV, cache=True)
    for _ in range(32):
        r.update_cache(1)
    errs = []
    for k in range(3):
        r.reset()
        errs.append(M.flip(r.render(1, seed=20 + k, chunk=1), ref))
    plain = [M.flip(Renderer(s, device=DEV).render(1, seed=40 + k, chunk=1), ref) for k in range(3)]
    assert np.mean(errs) < 0.8 * np.mean(plain)
    r.reset()
    conv = r.render(128, seed=5)
    assert abs(float(conv.mean()) / float(ref.mean()) - 1) < 0.03  # was -8% before surfel updates started above


def test_young_cache_is_not_dark():
    """N9: bounces used to arrive one cache update at a time, and the running mean kept the early dark
    reads, so a cache only 8 updates old read the cornell box ~10% dark (the moving camera's frame 0).
    Update paths now trace on past entries younger than YOUNG_CNT."""
    s = S.cornell(32, 32)
    ref = Renderer(s, device=DEV).render(512, seed=3)
    out = {}
    for young in (0, 8):
        r = Renderer(s, device=DEV, cache=True, young_cnt=young)
        for _ in range(8):
            r.update_cache()
        out[young] = float(r.render(128, seed=4).mean()) / float(ref.mean())
    assert out[0] < 0.95  # the old young cache: the reason for the fix
    assert abs(out[8] - 1) < 0.04 and abs(out[8] - 1) < 0.5 * abs(out[0] - 1)


def _sphere_mask(s, centre, radius):
    import math

    pos, right, up, fwd = s.camera.basis()
    w, h = s.camera.width, s.camera.height
    th = math.tan(math.radians(s.camera.fov_deg) / 2)
    ys, xs = np.mgrid[0:h, 0:w]
    sx, sy = (xs + 0.5) / w * 2 - 1, 1 - (ys + 0.5) / h * 2
    d = fwd + right * (sx * th)[..., None] + up * (sy * th * h / w)[..., None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    oc = pos - np.asarray(centre)
    b = (d * oc).sum(-1)
    return b * b - (oc @ oc - (0.9 * radius) ** 2) > 0


def test_splat_sphere_is_lit_where_the_camera_sees_it():
    """N9: overlapping discs of an opaque splat sphere shade each other (the reference sees it 41% darker
    than a mesh sphere). The cache used to light each disc from a point lifted over its neighbours, so
    the hybrid scene's sphere read +7/+24/+28% (R/G/B) too bright. Entries are now lit where the camera
    sees them (view_weighted)."""
    s = S.hybrid(64, 36)
    ref = Renderer(s, device=DEV).render(512, seed=99)
    m = _sphere_mask(s, (-0.45, 0.0, 0.45), 0.42)
    out = {}
    for vw in (False, True):
        r = Renderer(s, device=DEV, cache=True, view_weighted=vw)
        for _ in range(40):
            r.update_cache()
        img = r.render(128, seed=5)
        out[vw] = img[m].sum(0) / ref[m].sum(0)
    assert out[False][1] > 1.12  # green, the old bias
    assert np.all(np.abs(out[True] - 1) < 0.06)  # N10: red was -12% (no normal past a splat, below)


def test_light_between_splat_layers_reaches_the_cache():
    """N10: cache update paths that go on past a splat (young entries, the gaps between the overlapping
    discs of a splat sphere) had no normal there (trace() gives one for triangles only), so they found no
    light. A lone bright splat sphere under a lamp gets ~20% of its light from bounces between its own
    discs (more for brighter albedo: the hybrid sphere's red read 12% low); the cache read it 21% dark."""
    from orrunrender.scene import Camera, Scene, quad

    s = Scene(camera=Camera(position=(0.0, -3.6, 1.1), target=(0.0, 0.0, 0.7), fov_deg=45, width=64, height=36),
              max_bounces=8)
    light = s.add_material((0.0, 0.0, 0.0), emission=(12.0, 11.0, 9.0))
    s.add_mesh("light", *quad((-0.4, -0.6, 2.4), (0, 0.8, 0), (0.8, 0, 0)), light)
    s.add_gaussians(S.sphere_surfels((-0.45, 0.0, 0.45), 0.42, 2500, (0.8, 0.8, 0.8)))
    ref = Renderer(s, device=DEV).render(256, seed=99)
    m = _sphere_mask(s, (-0.45, 0.0, 0.45), 0.42)
    r = Renderer(s, device=DEV, cache=True)
    for _ in range(40):
        r.update_cache()
    img = r.render(64, seed=5)
    assert abs(float(img[m].sum() / ref[m].sum()) - 1) < 0.05  # was 0.79
