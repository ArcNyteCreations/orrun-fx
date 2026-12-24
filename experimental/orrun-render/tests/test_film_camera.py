"""The film camera (orrunrender.lens, slang/lens.slang): every projection, the lens's character, the aperture's shape, the
pixel filter, the shutter and clipping, each against its formula or a second method.

Most checks look at a sky whose colour is the direction (``compass``), so a render reads back each pixel's ray."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from orrunrender import envmap
from orrunrender import lens as L
from orrunrender import motion as M
from orrunrender.scene import Camera, EnvMap, Material, Mesh, Scene

W, H = 48, 32
SHARP = {"filter_width": 1e-3}  # samples at the pixels' centres


def _film(scene, spp=1, **kw):
    from orrunrender.slang.film import FilmRenderer

    r = FilmRenderer(scene, **kw)
    try:
        return np.asarray(r.render(spp), float)
    finally:
        r.close()


def compass(h=512) -> EnvMap:
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(2 * h) + 0.5) / (2 * h), indexing="ij")
    d = np.asarray(envmap.uv_to_directions(np.stack([u, v], -1).reshape(-1, 2))).reshape(h, 2 * h, 3)
    return EnvMap(image=(d * 0.5 + 0.5).astype(np.float32)[::-1])


def rays(film: L.CameraFilm | None, w=W, h=H, fov=50.0, **cam) -> np.ndarray:
    """(h, w, 3) camera-space ray directions (x right, y up, z forward) the renderer made, rows from the top."""
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=w, height=h, fov_deg=fov, film=film, **cam),
              env_map=compass())
    d = _film(s) * 2 - 1
    return np.stack([d[..., 0], d[..., 2], d[..., 1]], -1)


def grid(w=W, h=H):
    x = (np.arange(w) + 0.5) / w
    y = 1 - (np.arange(h) + 0.5) / h
    return np.meshgrid(x, y)


def close(got, want, seen=None, tol=0.012):
    want = want / np.linalg.norm(want, axis=-1, keepdims=True)
    e = np.abs(got - want).max(-1)
    if seen is not None:
        assert np.allclose(got[~seen], -1.0, atol=1e-4)  # black outside the image circle
        e = e[seen]
    assert e.max() < tol, e.max()


def test_plain_film_is_the_plain_camera():
    assert L.CameraFilm().plain() and Camera(film=L.CameraFilm()).extra() is None
    for f in dataclasses.fields(L.CameraFilm):  # any one change turns it on
        other = {"kind": "fisheye", "region": (0, 0, 9, 9), "bokeh": np.ones((2, 2)), "filter": "gaussian",
                 "distortion_map": np.zeros((2, 2, 2)), "shutter_curve": ((0, 1), (1, 0)), "rolling": "top_bottom",
                 "pole_merge": (60, 75), "code": "x"}.get(f.name)
        if other is None:
            v = getattr(L.CameraFilm(), f.name)
            other = tuple(x + 0.5 for x in v) if isinstance(v, tuple) else v + 0.5 if not isinstance(v, int) else v + 5
        assert not L.CameraFilm(**{f.name: other}).plain(), f.name


def test_film_camera_agrees_with_the_plain_ray():
    """The new path with one harmless change gives the plain camera's directions."""
    x, y = grid()
    t = math.tan(math.radians(25))
    want = np.stack([(2 * x - 1) * t, (2 * y - 1) * t * H / W, np.ones_like(x)], -1)
    close(rays(L.CameraFilm(**SHARP)), want)


def test_shift_pixel_shape_and_region():
    x, y = grid()
    t = math.tan(math.radians(25))
    want = np.stack([(2 * x - 1 + 0.4) * t, ((2 * y - 1) * H / (W * 2.0) - 0.2) * t, np.ones_like(x)], -1)
    close(rays(L.CameraFilm(shift=(0.2, -0.1), pixel_aspect=2.0, **SHARP)), want)
    full = rays(L.CameraFilm(**SHARP))
    part = rays(L.CameraFilm(region=(10, 5, W, H), **SHARP), w=20, h=12)
    assert np.abs(part - full[5:17, 10:30]).max() < 1e-3


@pytest.mark.parametrize("kind", ["equirectangular", "cube_face", "mirror_ball", "fisheye", "fisheye_equisolid",
                                  "fisheye_polynomial", "cylindrical"])
def test_panoramas(kind):
    n = 40
    x, y = grid(n, n)
    px, py = 2 * x - 1, 2 * y - 1
    r = np.hypot(px, py)
    seen = None
    kw = {}
    if kind == "equirectangular":
        kw = {"latitude": (-60, 80), "longitude": (-100, 120)}
        lat, lon = np.radians(-60 + 140 * y), np.radians(-100 + 220 * x)
        want = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    elif kind == "cube_face":
        want = np.stack([np.tan(px * math.pi / 4), np.tan(py * math.pi / 4), np.ones_like(px)], -1)
    elif kind == "mirror_ball":
        seen = r < 1
        th = 2 * np.arcsin(np.clip(r, 0, 1))  # what a ball mirrors at sin(a) = r is 2a off its axis
        want = np.stack([np.sin(th) * px / r, np.sin(th) * py / r, np.cos(th)], -1)
    elif kind == "cylindrical":
        kw = {"cylinder": (-120, 90, -0.5, 1.5)}
        lon = np.radians(-120 + 210 * x)
        want = np.stack([np.sin(lon), -0.5 + 2 * y, np.cos(lon)], -1)
    else:
        if kind == "fisheye":
            kw = {"fisheye_fov": 200}
            th, lim = r * math.radians(100), math.radians(100)
        elif kind == "fisheye_equisolid":
            kw = {"fisheye_fov": 170, "fisheye_mm": 12.0}
            th, lim = 2 * np.arcsin(np.clip(r * 18 / 24, 0, 1)), math.radians(85)
        else:
            k = (0.0, -0.05, 1e-4, -1e-6, 0.0)
            kw = {"fisheye_fov": 140, "fisheye_poly": k}
            mm = r * 18
            th, lim = -sum(c * mm ** i for i, c in enumerate(k)), math.radians(70)
        seen = th < lim
        want = np.stack([np.sin(th) * px / r, np.sin(th) * py / r, np.cos(th)], -1)
    close(rays(L.CameraFilm(kind=kind, **kw, **SHARP), n, n), want, seen, tol=0.02)


def test_custom_camera():
    code = """struct Mine : ICamera {
        static CamRay ray(CamIn c) {
            CamRay r; r.o = float3(0.0); r.w = c.uv.x > 0.5 ? 1.0 : 0.0;
            r.d = float3(c.ndc.y, c.ndc.x, 1.0); return r; } };"""
    x, y = grid()
    got = rays(L.CameraFilm(kind="custom", code=code, **SHARP))
    close(got, np.stack([(2 * y - 1) * H / W, 2 * x - 1, np.ones_like(x)], -1), x > 0.5)


def test_distortion_matches_opencv():
    """Within half a pixel at 4K of OpenCV's own radial and tangential model."""
    cv2 = pytest.importorskip("cv2")
    f = L.CameraFilm(distortion=(-0.12, 0.03, -0.004), decentre=(0.002, -0.003))
    x, y = grid()
    p = np.stack([2 * x - 1, (2 * y - 1) * H / W], -1).reshape(-1, 2)
    dist = np.array([f.distortion[0], f.distortion[1], f.decentre[0], f.decentre[1], f.distortion[2]])
    ref = cv2.projectPoints(np.column_stack([p, np.ones(len(p))]), np.zeros(3), np.zeros(3), np.eye(3), dist)[0][:, 0]
    assert np.abs(L.distort(f, p) - ref).max() * 2048 < 0.5
    back = L.undistorted_to_frame(f, ref)
    assert np.abs(back - p).max() * 2048 < 0.01
    t = math.tan(math.radians(25))
    got = rays(dataclasses.replace(f, **SHARP))
    close(got, np.concatenate([ref * t, np.ones((len(ref), 1))], 1).reshape(H, W, 3))


def test_distortion_map_and_uneven():
    f = L.CameraFilm(uneven=(0.1, -0.2), distortion=(0.05, 0, 0))
    gx, gy = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-H / W, H / W, 43))
    p = np.stack([gx, gy], -1)
    m = L.CameraFilm(distortion_map=L.distort(f, p).reshape(43, 65, 2) - p, **SHARP)
    assert np.abs(rays(m) - rays(dataclasses.replace(f, **SHARP))).max() < 5e-3


def _dot(at=(0.0, 0.0), dist=8.0, r=0.004) -> Mesh:
    a = np.linspace(0, 2 * np.pi, 17)[:-1]
    v = np.stack([at[0] + r * np.cos(a), np.full(16, dist), at[1] + r * np.sin(a)], 1)
    return Mesh("dot", np.vstack([v, [[at[0], dist, at[1]]]]), np.stack([np.arange(16), np.roll(np.arange(16), -1),
                                                                         np.full(16, 16)], 1), 0)


def blur(film=None, at=(0.0, 0.0), w=96, h=96, spp=512, fov=20.0, fstop=0.5, focus=4.0, dist=8.0, **kw):
    """The picture of one bright point out of focus: the aperture's shape."""
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=w, height=h, fov_deg=fov, fstop=fstop,
                            focus_distance=focus, film=film),
              materials=[Material(emission=(1000.0,) * 3)], meshes=[_dot(at, dist, 0.02)], max_bounces=0)
    return _film(s, spp, **kw)[..., 0]


def extent(img):
    """Standard deviations (x, y) in pixels and the centre."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]] + 0.5
    m = img / img.sum()
    cx, cy = (m * xx).sum(), (m * yy).sum()
    return math.sqrt((m * (xx - cx) ** 2).sum()), math.sqrt((m * (yy - cy) ** 2).sum()), cx, cy


def coc_pixels(fov, fstop, focus, dist, w, sensor=36.0):
    """The blur disc's radius by the thin lens formula, in pixels."""
    focal = sensor / 2 / math.tan(math.radians(fov / 2)) * 1e-3
    radius = focal / (2 * fstop) * abs(dist - focus) / focus / dist
    return radius / (2 * math.tan(math.radians(fov / 2))) * w


@pytest.mark.parametrize("focus,dist", [(4.0, 8.0), (2.0, 1.2), (1.5, 6.0)])
def test_blur_size_follows_the_lens_formula(focus, dist):
    sx, sy, _, _ = extent(blur(L.CameraFilm(blades=0, **SHARP), focus=focus, dist=dist, fstop=0.7))
    want = coc_pixels(20.0, 0.7, focus, dist, 96)
    dot = 0.02 / dist / (2 * math.tan(math.radians(10))) * 96
    want = math.sqrt(want**2 + dot**2 + 4 / 12)  # with the point's own size and the pixel's
    assert 2 * sx == pytest.approx(want, rel=0.03) and 2 * sy == pytest.approx(want, rel=0.03)


def test_aperture_shape():
    sx, sy, _, _ = extent(blur(L.CameraFilm(ratio=2.0, **SHARP), fstop=0.1))
    assert sy / sx == pytest.approx(2.0, rel=0.06)  # twice as high as wide
    # three blades: a triangle; turned by 180 degrees it points the other way
    a = blur(L.CameraFilm(blades=3, blade_rotation=90, **SHARP), fstop=0.1)
    b = blur(L.CameraFilm(blades=3, blade_rotation=270, **SHARP), fstop=0.1)
    round_ = blur(L.CameraFilm(blades=3, blade_curvature=1.0, **SHARP), fstop=0.1)
    # an even triangle in a circle spreads sqrt(1/2) as far as the circle does
    assert extent(a)[0] / extent(round_)[0] == pytest.approx(math.sqrt(0.5), rel=0.04)
    assert a.sum() == pytest.approx(round_.sum(), rel=0.12)  # curved blades let the same light through
    ya, yb = (np.nonzero(i.sum(1) > 0)[0] for i in (a, b))
    assert (ya.max() - 48) - (48 - ya.min()) == pytest.approx(-((yb.max() - 48) - (48 - yb.min())), abs=3)
    assert abs((ya.max() - 48) - (48 - ya.min())) > 5


def test_picture_shapes_the_blur():
    pic = np.zeros((16, 16))
    pic[:8, 8:] = 1.0  # top right
    i = blur(L.CameraFilm(bokeh=pic, **SHARP), fstop=0.1)  # behind the focus it shows upright ...
    _, _, cx, cy = extent(i)
    j = blur(L.CameraFilm(bokeh=pic, **SHARP), fstop=0.2, focus=8.0, dist=3.0)  # ... in front of it, upside down
    _, _, ux, uy = extent(j)
    assert cx > 51 and cy < 45 and ux < 47 and uy > 49


def test_tilt_moves_the_focus_plane():
    """With the plane leaned 45 degrees back a point above the axis is in focus further away."""
    f = L.CameraFilm(tilt=45.0, **SHARP)
    up = 0.8
    sharp = extent(blur(f, at=(0, up), focus=4.0, dist=4.0 + up, fov=30, fstop=0.1))[0]
    flat = extent(blur(L.CameraFilm(**SHARP), at=(0, up), focus=4.0, dist=4.0 + up, fov=30, fstop=0.1))[0]
    assert sharp < 0.5 * flat
    side = extent(blur(dataclasses.replace(f, tilt_roll=90.0), at=(up, 0), focus=4.0, dist=4.0 + up, fov=30, fstop=0.1))[0]
    other = extent(blur(dataclasses.replace(f, tilt_roll=90.0), at=(-up, 0), focus=4.0, dist=4.0 + up, fov=30, fstop=0.1))[0]
    assert min(side, other) < 0.5 * max(side, other)


def test_fringing():
    s = lambda **k: Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=96, height=96, fov_deg=30, **k),  # noqa: E731
                          materials=[Material(emission=(1000.0,) * 3)], meshes=[_dot((1.6, 0.0), 8.0, 0.03)], max_bounces=0)
    img = _film(s(film=L.CameraFilm(fringe=0.05, **SHARP)), 256)
    x = [extent(img[..., c])[2] for c in range(3)]
    assert x[2] > x[1] > x[0]  # each colour sees a larger or smaller picture
    assert x[1] - 48 == pytest.approx((1.6 / 8) / math.tan(math.radians(15)) * 48, abs=0.6)
    deep = _film(s(film=L.CameraFilm(fringe_depth=0.2, **SHARP), fstop=0.15, focus_distance=8.0), 512)
    r = [extent(deep[..., c])[0] for c in range(3)]
    assert min(r[0], r[2]) > 1.3 * r[1]
    xs = _film(s(film=L.CameraFilm(fringe=0.05, **SHARP)), 256, spectral=True)
    assert xs.sum() == pytest.approx(img.sum(), rel=0.1)


def test_dark_corners():
    white = lambda f: _film(Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=32, height=32, fov_deg=60,  # noqa: E731
                                                fstop=2.0, film=f), environment=(1, 1, 1)), 256)[..., 0]
    x, y = grid(32, 32)
    t = math.tan(math.radians(30))
    cos4 = (1 + (2 * x - 1) ** 2 * t * t + (2 * y - 1) ** 2 * t * t) ** -2
    assert np.abs(white(L.CameraFilm(falloff=1.0, **SHARP)) - cos4).max() < 0.01
    # two unit discs a distance s apart share this much
    s = np.hypot(2 * x - 1, 2 * y - 1) / math.sqrt(2) * 0.9
    lens = (2 * np.arccos(s / 2) - s / 2 * np.sqrt(4 - s * s)) / math.pi
    assert np.abs(white(L.CameraFilm(cats_eye=0.9, **SHARP)) - lens).max() < 0.08


def test_orthographic_and_clip():
    wall = lambda y, m: Mesh("wall", np.array([[-9, y, -9], [9, y, -9], [9, y, 9], [-9, y, 9.0]]),  # noqa: E731
                             np.array([[0, 1, 2], [0, 2, 3]]), m)
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=64, height=64),
              materials=[Material(albedo=(0, 0, 0), emission=c) for c in ((1, 0, 0), (0, 1, 0), (1000.0,) * 3)],
              meshes=[wall(2, 0), wall(5, 1)], environment=(0, 0, 1), max_bounces=0)

    def mid(near, far, **k):
        s.camera.film = L.CameraFilm(clip=(near, far), **k)
        return _film(s)[32, 32].round(3).tolist()

    for k in ({}, {"kind": "orthographic"}):
        assert mid(0.1, 100, **k) == [1, 0, 0] and mid(3, 100, **k) == [0, 1, 0]
        assert mid(3, 4, **k) == [0, 0, 1] and mid(0.1, 1.5, **k) == [0, 0, 1]
    s.meshes = [dataclasses.replace(_dot((1.0, 0.5), d, 0.05), material=2) for d in (3.0,)]
    s.camera.film = L.CameraFilm(kind="orthographic", ortho_scale=4.0)
    _, _, x, y = extent(_film(s, 16)[..., 0])
    assert (x, y) == pytest.approx((32 + 16, 32 - 8), abs=0.3)


@pytest.mark.parametrize("kind,width", [("gaussian", 1.5), ("blackman_harris", 1.5), ("box", 2.0)])
def test_pixel_filter(kind, width):
    """An edge through the picture shows the filter's running sum."""
    x = np.linspace(-3, 3, 100001)
    reach = width / 2 * {"gaussian": 3, "blackman_harris": 2}.get(kind, 1)
    t = np.clip(np.abs(x) / reach, 0, 1)
    f = {"box": (t < 1) * 1.0, "gaussian": np.exp(-2 * (3 * t) ** 2) * (t < 1),
         "blackman_harris": (0.35875 + 0.48829 * np.cos(np.pi * t) + 0.14128 * np.cos(2 * np.pi * t)
                             + 0.01168 * np.cos(3 * np.pi * t)) * (t < 1)}[kind]
    u = L.filter_table(kind, width, 100001)
    assert u.std() == pytest.approx(math.sqrt((f * x * x).sum() / f.sum()), rel=0.01)
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=8, height=8, fov_deg=90,
                            film=L.CameraFilm(filter=kind, filter_width=width)),
              materials=[Material(emission=(1, 1, 1))], max_bounces=0,
              meshes=[Mesh("half", np.array([[0, 1, -9], [9, 1, -9], [9, 1, 9], [0, 1, 9.0]]), np.array([[0, 1, 2], [0, 2, 3]]), 0)])
    row = _film(s, 1024)[..., 0].mean(0)
    c = np.cumsum(f) / f.sum()
    want = [np.interp(px + 0.5 - 4, x, c) for px in range(8)]
    assert np.abs(row - want).max() < 0.02


def _moving(position=0.0, **film):
    v = np.array([[-0.1, 4, -9], [0.1, 4, -9], [0.1, 4, 9], [-0.1, 4, 9.0]])
    step = np.array([1.0, 0, 0])
    m = Mesh("bar", v, np.array([[0, 1, 2], [0, 2, 3]]), 0, vertices_prev=v - step, vertices_next=v + step)
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=64, height=32, fov_deg=53.13,
                            film=L.CameraFilm(**film) if film else None),
              materials=[Material(emission=(1, 1, 1))], meshes=[m], max_bounces=0, shutter=1.0, shutter_position=position)
    img = _film(s, 256)[..., 0]
    x = ((np.arange(64) + 0.5) / 64 * 2 - 1) * 2.0  # the frame is 4 m wide there
    return img, x


@pytest.mark.parametrize("position", [-1, 0, 1])
def test_shutter_position(position):
    img, x = _moving(position)
    row = img.mean(0)
    assert (row * x).sum() / row.sum() == pytest.approx(0.5 * position, abs=0.03)


def test_shutter_curve_and_rolling_shutter():
    img, x = _moving(shutter_curve=((0.0, 0.0), (1.0, 1.0)))  # opens slowly: most light late, mean at 2/3
    row = img.mean(0)
    assert (row * x).sum() / row.sum() == pytest.approx(2 / 3 - 0.5, abs=0.03)
    img, x = _moving(rolling="top_bottom", rolling_share=0.1)
    c = (img * x).sum(1) / img.sum(1)
    t = (np.arange(32) + 0.5) / 32
    assert np.abs(c - (t * 0.9 + 0.05 - 0.5)).max() < 0.05
    up, _ = _moving(rolling="bottom_top", rolling_share=0.1)
    assert np.abs(((up * x).sum(1) / up.sum(1))[::-1] - c).max() < 0.05


def test_shutter_moments():
    s = Scene(shutter=0.5, shutter_position=1.0)
    assert M.shutter_of(s).moments() == (0.0, 0.25, 0.5)
    k = M.vertex_keys([[0, 0, 0]], [[-1, 0, 0]], [[2, 0, 0]], M.shutter_of(s))
    assert k[:, 0, 0].tolist() == [0.0, 0.5, 1.0]
    k = M.vertex_keys([[0, 0, 0]], [[-1, 0, 0]], [[2, 0, 0]], 1.0)
    assert k[:, 0, 0].tolist() == [-0.5, 0.0, 1.0]


def test_spherical_3d():
    """A point ahead moves apart between the eyes by the spacing's angle, and not at the poles once merged."""
    def x_of(eye, pole=None, conv=0.0, up=0.0):
        d = 2.0
        s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=128, height=64,
                                film=L.CameraFilm(kind="equirectangular", eye_offset=eye, convergence=conv, pole_merge=pole)),
                  materials=[Material(emission=(1, 1, 1))], max_bounces=0,
                  meshes=[_dot((0.0, up), d, 0.15)])
        return extent(_film(s, 256)[..., 0])[2]

    shift = x_of(-0.2) - x_of(0.2)
    assert shift == pytest.approx(2 * math.degrees(math.asin(0.1)) / 360 * 128, rel=0.06)
    assert abs(x_of(-0.2, conv=2.0) - x_of(0.2, conv=2.0)) < 0.25  # the eyes meet at the point
    assert abs(x_of(-0.2, pole=(10, 40), up=2.0) - x_of(0.2, pole=(10, 40), up=2.0)) < 0.25


def test_passes_see_through_the_same_lens():
    from orrunrender.slang.aov import render_layers

    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=48, height=48, fov_deg=40,
                            film=L.CameraFilm(shift=(0.2, 0.0), distortion=(0.2, 0, 0))),
              materials=[Material(emission=(1, 1, 1))], meshes=[_dot((0.6, 0.4), 4.0, 0.3)], max_bounces=0)
    img = _film(s, 64)[..., 0]
    lay = render_layers(s, 64, transparent=True)
    alpha = np.asarray(lay.channels["ViewLayer.Combined.A"] if hasattr(lay, "channels") else lay["Combined"][..., 3])
    assert np.abs(alpha - img).max() < 0.25 and alpha.sum() == pytest.approx(img.sum(), rel=0.03)


@pytest.mark.parametrize("film,persp", [
    (L.CameraFilm(shift=(0.1, -0.05), distortion=(0.15, 0.02, 0), region=(6, 4, 60, 48)), True),
    (L.CameraFilm(kind="orthographic", ortho_scale=5.0), False), (L.CameraFilm(kind="equirectangular"), False),
    (L.CameraFilm(kind="fisheye", fisheye_fov=170), False), (L.CameraFilm(kind="fisheye_equisolid"), False),
    (L.CameraFilm(kind="cylindrical"), False), (L.CameraFilm(kind="mirror_ball"), False)])
def test_project_finds_what_the_ray_saw(film, persp):
    """lens.project is where the picture shows a world point: the same place the renderer draws it."""
    p = np.array([1.1, 4.0, 0.7])
    s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), width=48, height=36, fov_deg=60, film=film),
              materials=[Material(emission=(1, 1, 1))], meshes=[_dot((p[0], p[2]), p[1], 0.25)], max_bounces=0)
    _, _, cx, cy = extent(_film(s, 256)[..., 0])
    xy, ok = L.project(s.camera, p[None])
    assert ok.all() and (cx, 36 - cy) == pytest.approx(tuple(xy[0]), abs=0.6)


def test_bad_values():
    for bad in ({"kind": "nope"}, {"filter": "nope"}, {"rolling": "nope"}, {"kind": "custom"}, {"ratio": 0.0}):
        with pytest.raises(ValueError):
            L.CameraFilm(**bad).check()
    with pytest.raises(ValueError):
        L.shutter_table([(0, 0), (1, 0)])
