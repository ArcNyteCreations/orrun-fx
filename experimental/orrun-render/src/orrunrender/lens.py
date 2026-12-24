# SPDX-License-Identifier: GPL-3.0-or-later
"""The film camera beyond a pinhole or a round thin lens: what ``Camera.film`` holds and its rows for the GPU.

``CameraFilm()`` with nothing changed is the plain camera, and the renderer then compiles and runs exactly the kernel it
does without it. slang/lens.slang holds the maths; ``ray`` here is the same maths in numpy, for tests, guides and
overlays (the app draws clip limits, focus planes and distortion grids with it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

ROWS = 20
KINDS = ("perspective", "orthographic", "equirectangular", "cube_face", "mirror_ball", "fisheye", "fisheye_equisolid",
         "fisheye_polynomial", "cylindrical", "custom")
FILTERS = ("box", "gaussian", "blackman_harris")
ROLLING = ("off", "top_bottom", "bottom_top", "left_right", "right_left")
TABLE = 256


@dataclass
class CameraFilm:
    kind: str = "perspective"
    ortho_scale: float = 6.0  # the width an orthographic frame covers (scene units)
    shift: tuple[float, float] = (0.0, 0.0)  # of the frame's width
    clip: tuple[float, float] = (0.0, 0.0)  # near, far (scene units; far 0 = none)
    pixel_aspect: float = 1.0  # a pixel's width / its height
    region: tuple[int, int, int, int] | None = None  # x, y (from the top left), full width, full height
    # aperture
    blades: int = 0  # under 3 = round
    blade_rotation: float = 0.0  # degrees
    blade_curvature: float = 0.0  # 0 straight .. 1 round
    ratio: float = 1.0  # the blur's height / its width (an anamorphic lens: 2)
    bokeh: np.ndarray | None = None  # (h, w) brightness of the aperture, top row first; blur behind the focus shows it upright
    tilt: float = 0.0  # degrees between the focus plane and the sensor
    tilt_roll: float = 0.0  # degrees; 0 leans the plane back, 90 to the side
    # the lens's character
    distortion: tuple[float, float, float] = (0.0, 0.0, 0.0)  # k1 k2 k3 on the frame's half width; > 0 = barrel
    decentre: tuple[float, float] = (0.0, 0.0)
    uneven: tuple[float, float] = (0.0, 0.0)  # extra bending along x and along y
    distortion_map: np.ndarray | None = None  # (h, w, 2) offsets in half widths, bottom row first
    fringe: float = 0.0  # how much larger red is than green, as a share
    fringe_depth: float = 0.0  # how much further red focuses than green, as a share
    cats_eye: float = 0.0  # 0 none .. 1 strong, at the frame's corner
    falloff: float = 0.0  # 1 = the natural cos^4
    # panoramas (degrees)
    latitude: tuple[float, float] = (-90.0, 90.0)
    longitude: tuple[float, float] = (-180.0, 180.0)
    fisheye_fov: float = 180.0
    fisheye_mm: float = 10.5
    fisheye_poly: tuple[float, float, float, float, float] = (-1.1735143712967577e-05, -0.019988736953434998,
                                                              -3.3525322965709175e-06, 3.099275275886036e-06,
                                                              -2.6064646454854524e-08)
    cylinder: tuple[float, float, float, float] = (-180.0, 180.0, -1.0, 1.0)  # longitudes, heights at radius 1
    # spherical 3D
    eye_offset: float = 0.0  # +- half the eye spacing (scene units), right positive
    convergence: float = 0.0  # 0 = parallel
    pole_merge: tuple[float, float] | None = None  # degrees of latitude: where the spacing starts to shrink, where it is 0
    # frame and shutter
    filter: str = "box"
    filter_width: float = 1.0  # pixels
    shutter_curve: tuple[tuple[float, float], ...] = ()  # (time, how open) points over the shutter; () = open throughout
    rolling: str = "off"
    rolling_share: float = 0.1  # each line's own open time as a share of the shutter
    code: str = field(default="")  # kind "custom": Slang source of a struct named Mine with a function ray(CamIn)

    def plain(self) -> bool:
        """True when a thin lens says it all."""
        base = CameraFilm()
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(base, f.name)
            if (a is None) != (b is None) or isinstance(a, np.ndarray) or (a is not None and a != b):
                return False
        return True

    def check(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"camera kind is one of {', '.join(KINDS)}")
        if self.filter not in FILTERS:
            raise ValueError(f"pixel filter is one of {', '.join(FILTERS)}")
        if self.rolling not in ROLLING:
            raise ValueError(f"rolling shutter is one of {', '.join(ROLLING)}")
        if self.kind == "custom" and not self.code.strip():
            raise ValueError("a custom camera needs its code")
        if self.ratio <= 0 or self.pixel_aspect <= 0 or self.filter_width <= 0:
            raise ValueError("blur ratio, pixel shape and filter width are more than 0")


def frame_aspect(cam) -> float:
    """The full frame's height / width as seen (pixel shape included)."""
    f = getattr(cam, "film", None)
    w, h = (cam.width, cam.height) if f is None or f.region is None else f.region[2:]
    return h / (w * (1.0 if f is None else f.pixel_aspect))


def filter_table(kind: str, width: float, n: int = TABLE) -> np.ndarray:
    """Offsets (pixels) at even steps of a uniform number: the pixel filter's inverse running sum."""
    width = width * {"gaussian": 3.0, "blackman_harris": 2.0}.get(kind, 1.0)  # what Cycles' Width means for each
    x = np.linspace(-0.5 * width, 0.5 * width, 4097)
    if kind == "gaussian":
        y = np.exp(-2.0 * (6.0 * x / width) ** 2)
    elif kind == "blackman_harris":
        a = 2.0 * math.pi * (x / width + 0.5)
        y = 0.35875 - 0.48829 * np.cos(a) + 0.14128 * np.cos(2 * a) - 0.01168 * np.cos(3 * a)
    else:
        y = np.ones_like(x)
    return _inverse(x, y, n)


def shutter_table(points, n: int = TABLE) -> np.ndarray:
    """Moments at even steps of a uniform number, for a shutter open by ``points`` ((time, how open), ...)."""
    p = np.asarray(sorted(points), float)
    x = np.linspace(0.0, 1.0, 4097)
    y = np.interp(x, p[:, 0], np.clip(p[:, 1], 0.0, None))
    if y.max() <= 0.0:
        raise ValueError("the shutter never opens: some point of its curve must be over 0")
    return _inverse(x, y, n)


def _inverse(x, y, n):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    c /= c[-1]
    keep = np.concatenate([[True], np.diff(c) > 0])
    return np.interp(np.linspace(0.0, 1.0, n), c[keep], x[keep])


def tilt_slopes(f: CameraFilm) -> tuple[float, float]:
    t, r = math.tan(math.radians(f.tilt)), math.radians(f.tilt_roll)
    return t * math.sin(r), -t * math.cos(r)


def rows(cam) -> np.ndarray:
    """``R.g_cam``: ``ROWS`` rows and the tables behind them, float32 (n, 4)."""
    f = cam.film
    f.check()
    out = np.zeros((ROWS, 4))
    tail: list[np.ndarray] = []

    def table(v) -> int:
        v = np.asarray(v, float).reshape(-1)
        at = ROWS + sum(len(t) for t in tail)
        tail.append(np.concatenate([v, np.zeros(-len(v) % 4)]).reshape(-1, 4))
        return at

    asp = frame_aspect(cam)
    reg = f.region or (0, 0, cam.width, cam.height)
    out[0] = [KINDS.index(f.kind), 0.5 * f.ortho_scale, 2.0 * f.shift[0], 2.0 * f.shift[1]]
    out[1] = [f.clip[0], f.clip[1], f.pixel_aspect, asp]
    out[2] = reg
    out[3] = [*tilt_slopes(f), 0.0, f.blades if f.blades >= 3 else 0]
    mean = 1.0
    if f.blades >= 3 and f.blade_curvature > 0:
        half = math.pi / f.blades
        m = np.linspace(-half, half, 2049)
        edge = math.cos(half) / np.cos(m)
        mean = float(np.mean((edge + (1.0 - edge) * min(f.blade_curvature, 1.0)) ** 2))
    out[4] = [math.radians(f.blade_rotation + 180.0), f.blade_curvature, 1.0 / f.ratio, 1.0 / mean]
    bend = any(f.distortion) or any(f.decentre) or any(f.uneven)
    out[5] = [2 if f.distortion_map is not None else int(bend), f.cats_eye, f.fringe, f.fringe_depth]
    out[6, :3] = f.distortion
    out[7] = [*f.decentre, *f.uneven]
    out[8, 0] = f.falloff
    rad = np.radians
    out[9] = [*rad(f.latitude), *rad(f.longitude)]
    out[10] = [math.radians(f.fisheye_fov), f.fisheye_mm, 0.5 * cam.sensor_mm, f.fisheye_poly[4]]
    out[11] = f.fisheye_poly[:4]
    out[12] = [*rad(f.cylinder[:2]), *f.cylinder[2:]]
    out[13] = [f.eye_offset, f.convergence, *(rad(f.pole_merge) if f.pole_merge else (0.0, 0.0))]
    out[14] = [ROLLING.index(f.rolling), min(max(f.rolling_share, 0.0), 1.0), 0, 0]
    if f.filter != "box" or f.filter_width != 1.0:
        out[15, :2] = [table(filter_table(f.filter, f.filter_width)), TABLE]
    if f.shutter_curve:
        out[15, 2:] = [table(shutter_table(f.shutter_curve)), TABLE]
    if f.distortion_map is not None:
        m = np.asarray(f.distortion_map, float)
        if m.ndim != 3 or m.shape[2] != 2 or min(m.shape[:2]) < 2:
            raise ValueError("a distortion map is (height, width, 2) offsets, at least 2 by 2")
        out[16, :3] = [table(m), m.shape[1], m.shape[0]]
    if f.bokeh is not None:
        b = np.clip(np.nan_to_num(np.asarray(f.bokeh, float)), 0.0, None)
        if b.ndim != 2 or b.sum() <= 0:
            raise ValueError("the picture that shapes the blur has no bright place")
        out[17, :3] = [table(np.cumsum(b) / b.sum()), b.shape[1], b.shape[0]]
    return np.concatenate([out, *tail]).astype(np.float32)


def distort(f: CameraFilm, p) -> np.ndarray:
    """(n, 2) frame positions (half widths) -> where an undistorted lens would have them (as cam_undistort)."""
    p = np.asarray(p, float).reshape(-1, 2)
    x, y = p.T
    k1, k2, k3 = f.distortion
    p1, p2 = f.decentre
    r2 = x * x + y * y
    s = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    ox = x * s + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    oy = y * s + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([ox * (1 + f.uneven[0] * x * x), oy * (1 + f.uneven[1] * y * y)], 1)


def undistorted_to_frame(f: CameraFilm, q, steps: int = 20) -> np.ndarray:
    """The inverse of :func:`distort`, by Newton steps: where the picture shows what is at ``q``."""
    q = np.asarray(q, float).reshape(-1, 2)
    p = q.copy()
    e = 1e-5
    for _ in range(steps):
        g = distort(f, p) - q
        jx = (distort(f, p + [e, 0]) - distort(f, p - [e, 0])) / (2 * e)
        jy = (distort(f, p + [0, e]) - distort(f, p - [0, e])) / (2 * e)
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dx = (g[:, 0] * jy[:, 1] - g[:, 1] * jy[:, 0]) / det
        dy = (jx[:, 0] * g[:, 1] - jx[:, 1] * g[:, 0]) / det
        p -= np.stack([dx, dy], 1)
    return p


def project(cam, points) -> tuple[np.ndarray, np.ndarray]:
    """World points (n, 3) -> raster pixels (n, 2; x right, y up from the bottom edge of what is rendered) and whether
    the camera can see them there at all. A camera written by the user is taken for a plain one."""
    p = np.asarray(points, float).reshape(-1, 3)
    pos, right, up, fwd = cam.basis()
    q = p - pos
    c = np.stack([q @ right, q @ up, q @ fwd], 1)
    f = getattr(cam, "film", None) or CameraFilm()
    asp = frame_aspect(cam)
    t = math.tan(math.radians(cam.fov_deg) / 2)
    n = np.linalg.norm(c, axis=1)
    d = c / np.maximum(n, 1e-12)[:, None]
    ok = n > 1e-9
    uv = None
    if f.kind in ("perspective", "custom", "orthographic"):
        if f.kind == "orthographic":
            flat = c[:, :2] / (0.5 * f.ortho_scale)
        else:
            flat = c[:, :2] / (np.maximum(c[:, 2:], 1e-9) * t)
        ok = c[:, 2] > 1e-9
        ndc = flat - 2.0 * np.asarray(f.shift)
    elif f.kind == "equirectangular":
        la, lo = np.radians(f.latitude), np.radians(f.longitude)
        uv = np.stack([(np.arctan2(d[:, 0], d[:, 2]) - lo[0]) / (lo[1] - lo[0]),
                       (np.arcsin(np.clip(d[:, 1], -1, 1)) - la[0]) / (la[1] - la[0])], 1)
    elif f.kind == "cylindrical":
        lo = np.radians(f.cylinder[:2])
        r = np.maximum(np.hypot(d[:, 0], d[:, 2]), 1e-9)
        uv = np.stack([(np.arctan2(d[:, 0], d[:, 2]) - lo[0]) / (lo[1] - lo[0]),
                       (d[:, 1] / r - f.cylinder[2]) / (f.cylinder[3] - f.cylinder[2])], 1)
    elif f.kind == "cube_face":
        ok = d[:, 2] > 1e-6
        uv = np.arctan(d[:, :2] / np.maximum(d[:, 2:], 1e-6)) / (0.5 * math.pi) + 0.5
    else:
        th = np.arccos(np.clip(d[:, 2], -1, 1))
        side = d[:, :2] / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
        half = math.radians(f.fisheye_fov) / 2
        if f.kind == "mirror_ball":
            r = np.sin(0.5 * th) * min(1.0, asp)
        elif f.kind == "fisheye":
            r = th / half * min(1.0, asp)
        elif f.kind == "fisheye_equisolid":
            r = 2.0 * f.fisheye_mm * np.sin(0.5 * th) / (0.5 * cam.sensor_mm)
        else:  # the polynomial gives the angle from the radius: read it backwards
            mm = np.linspace(0.0, 4.0 * cam.sensor_mm, 20001)
            a = -sum(k * mm**i for i, k in enumerate(f.fisheye_poly))
            up_to = int(np.argmax(np.diff(a) <= 0)) or len(a) - 1
            r = np.interp(th, a[:up_to + 1], mm[:up_to + 1]) / (0.5 * cam.sensor_mm)
        if f.kind != "mirror_ball":
            ok &= th <= half
        ndc = side * r[:, None]
    if uv is None:
        if f.distortion_map is None:
            ndc = undistorted_to_frame(f, ndc)
        uv = np.stack([ndc[:, 0], ndc[:, 1] / asp], 1) * 0.5 + 0.5
    x0, y0, fw, fh = f.region or (0, 0, cam.width, cam.height)
    return np.stack([uv[:, 0] * fw - x0, cam.height - (fh - uv[:, 1] * fh - y0)], 1), ok


CUSTOM_WRAP = """import lens;
import res;
import sampler;
{code}

export struct CustomCamera : ICamera = Mine;
"""
