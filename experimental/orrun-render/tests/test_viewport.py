"""FR5: the viewport straight from bricks: field levels of detail by footprint (dithered), level-0 shading of coarse
hits, the cached viewport frame with levels against the level-0 path trace, and the Viewport frame loop."""
import math

import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender import field as F
from orrunrender import field_gpu as G
from orrunrender import field_tiles as FT
from orrunrender.bench import field_materials as FM
from orrunrender.bench import scenes as S
from orrunrender.scene import Camera, FieldInstance
from orrunrender.viewport import RAYS_STEPS, Viewport

R, CELL = 0.8, 0.01  # 80 cells across the radius: 5 levels


@pytest.fixture(scope="module")
def sphere():
    return S.field_sphere((0.0, 0.0, 0.0), R, CELL)


def far_rays(dist=30.0, fov=4.0, res=64):
    o, d = F.camera_rays(np.array([0.0, -dist, 0.0]), (0.0, 0.0, 0.0), res, fov_deg=fov)
    return o, d, 2.0 * math.tan(math.radians(fov / 2)) / res


def test_levels_come_after_every_level_0(device, sphere):
    inst = [FieldInstance("a", sphere, np.eye(3, 4)), FieldInstance("b", sphere, np.eye(3, 4) * 2)]
    plain = G.FieldUpload(inst, device)
    up = G.FieldUpload(inst, device, lod=True)
    n0 = len(sphere.levels[0])
    assert plain.n_bricks == plain.n_rows == n0 == up.n_bricks  # the cache, tiles and edges index the same rows
    assert up.n_rows == sum(len(lv) for lv in sphere.levels[:G.MAX_LEVELS])  # one copy of the store's levels
    assert up.n_levels == [len(sphere.levels)] * 2
    lvl = up.tree.b_lvl.numpy()
    assert (lvl[:n0] == 0).all() and (np.diff(lvl) >= 0).all()


def test_camera_rays_pick_the_level_of_their_footprint(device, sphere):
    inst = [FieldInstance("s", sphere, np.eye(3, 4))]
    o, d, spread = far_rays()
    t0, k0, n0 = G.trace_rays(G.FieldUpload(inst, device), o, d, device=device)
    up = G.FieldUpload(inst, device, lod=True)
    t, k, n, lv = G.trace_rays(up, o, d, device=device, lod=(0.0, spread), levels=True)
    hit = (k0 >= 0) & (k >= 0)
    # where the rays enter the store's box (~29.15 m) a pixel is 3.2 level-0 cells: levels 1 and 2, dithered so the
    # mean level is log2(3.2) = 1.67
    lf = math.log2(spread * (30.0 - R - (F.BAND + 1) * CELL) / CELL)
    assert set(np.unique(lv[k >= 0])) == {1, 2} and abs(lv[k >= 0].mean() - lf) < 0.05
    assert abs(int((k >= 0).sum()) - int((k0 >= 0).sum())) <= 0.01 * (k0 >= 0).sum()  # silhouette pixels only
    assert np.abs(t[hit] - t0[hit]).max() < 4 * CELL  # within a level-2 cell (measured 0.7 level-0 cells)
    ang = np.degrees(np.arccos(np.clip((n[hit] * n0[hit]).sum(1), -1, 1)))
    assert ang.max() < 3.0  # measured 1.3 deg
    # no footprint, or a footprint below a cell: level 0, the same hits as without levels
    for lod in (None, (0.0, spread / 8)):
        t1, k1, _, l1 = G.trace_rays(up, o, d, device=device, lod=lod, levels=True)
        assert (l1 == 0).all() and np.array_equal(k1, k0) and np.allclose(t1[k1 >= 0], t0[k0 >= 0], atol=1e-5)
    # a ray leaving a coarse hit traces that instance at that level again (never a finer copy of its surface)
    _, k3, _, l3 = G.trace_rays(up, o, d, device=device, lod=(0.0, 0.0, 0.0, 0 * 64 + 3), levels=True)
    assert (l3[k3 >= 0] == 3).all()


def test_coarse_hits_shade_with_level_0_tiles(device):
    ball = S.field_sphere((0.0, 0.0, 0.0), 0.4, 1 / 40)
    p, n = FT.surface_samples(ball, 3)
    ch, fn = FM.CHANNELS["colour"]
    FT.bake(ball, FT.TileChannel(**ch.__dict__), fn, p, n)
    up = G.FieldUpload([FieldInstance("b", ball, np.eye(3, 4))], device, lod=True)
    o, d, spread = far_rays(dist=26.0, fov=4.0, res=48)  # ~1.5 cells a pixel: levels 0 and 1
    out = G.shade_rays(up, o, d, device=device, lod=(0.0, spread))
    _, k, _, lv = G.trace_rays(up, o, d, device=device, lod=(0.0, spread), levels=True)
    hit = np.isfinite(out["t"])
    assert (lv[hit] > 0).mean() > 0.2
    assert (out["ok"][hit] == 1).mean() > 0.99  # coarse rows have no tiles: they read the level-0 brick there
    x = o[hit] + d[hit] * out["t"][hit, None]
    nl = ball.gradient(x)
    nl /= np.linalg.norm(nl, axis=1, keepdims=True)
    ref = FT.read(ball, "colour", x, nl)
    assert np.median(np.abs(ref - out["colour"][hit][:, :3])) < 0.01


def hall(width, height):
    s = S.field_hall(width, height, max_bounces=3, props=6, cell=0.012)
    return s


def test_cached_frame_with_levels_matches_level_0(device):
    """The cached viewport frame with levels against the same frame at level 0: the props' light agrees (the
    levels move silhouettes by under a pixel; the shading reads level 0's caches and tiles)."""
    imgs = []
    for lod in (False, True):
        r = Renderer(hall(64, 36), device=device, cache=True, field_lod=lod)
        for _ in range(8):
            r.update_cache(4)
        r.reset()
        for k in range(48):
            r.render(1, seed=k, chunk=1, _image=False)
        imgs.append(r.image())
    a, b = imgs
    assert abs(a.mean() / b.mean() - 1.0) < 0.03
    assert np.median(np.abs(a - b)) < 0.05 * a.mean()


def test_full_paths_stay_at_level_0(device):
    s = hall(32, 18)
    a = Renderer(s, device=device, cache=True, field_lod=True)
    b = Renderer(s, device=device, cache=True)
    for r in (a, b):
        r.render_unbiased(2, seed=3)
    assert np.array_equal(a.image(), b.image())  # film and still frames: no levels, so the same samples


def test_viewport_frames_move_then_settle(device):
    s = hall(32, 18)
    vp = Viewport(s, device=device, warm=2)
    img = vp.frame()
    assert img.shape == (32 * 18 * 3,) and vp.info.moving and vp.info.still_n == 0
    for n in range(1, 5):
        vp.frame()
        assert not vp.info.moving and vp.info.still_n == n
    a = vp.image8()
    assert a.shape == (18, 32, 3) and a.max() > 0
    cam = Camera(position=(0.5, -2.2, 1.1), target=s.camera.target, fov_deg=s.camera.fov_deg, width=32, height=18)
    vp.set_camera(cam)
    vp.frame()
    assert vp.info.moving
    vp.move_field(0, np.array([[1, 0, 0, 0.1], [0, 1, 0, 0.3], [0, 0, 1, 0]], float))
    vp.frame()
    assert vp.info.moving
    with pytest.raises(ValueError):
        vp.set_camera(Camera(width=64, height=36))


def test_viewport_budget_steps_cache_rays_down(device):
    vp = Viewport(hall(32, 18), device=device, warm=0, target_fps=1.0e6)  # every frame is over budget
    for k in range(len(RAYS_STEPS) + 1):
        vp.move_field(0, np.eye(3, 4))
        vp.frame()
    assert vp.info.cache_rays == RAYS_STEPS[-1]
