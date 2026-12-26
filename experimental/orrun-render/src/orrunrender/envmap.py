"""HDRI environment maps: read a Radiance .hdr (RGBE) or .exr-free float image, map directions to it the way
Blender/Cycles' Environment Texture (equirectangular) does, and build the piecewise-constant 2D distribution the film
renderer importance-samples it with.

Method (pbrt-v3/v4 ``ImageInfiniteLight`` on an equirectangular map, Pharr, Jakob & Humphreys, PBR 4th ed. 12.5.2 and
A.5): the sampling density over the image (u, v) is the texel's luminance times the sine of its polar angle, a
marginal CDF over rows and a conditional CDF per row; a sampled (u, v) has solid-angle pdf
p(u, v) / (2 pi^2 sin theta). Light samples and BSDF rays that escape are combined with the power heuristic.

Direction convention (Cycles ``direction_to_equirectangular``: u = (atan2(d.y, d.x) - pi) / -2pi, world Z up):
u = atan2(-d.y, d.x) / 2pi + 0.5, v = atan2(d.z, hypot(d.x, d.y)) / pi + 0.5, v = 1 at the image's top row: +X looks
at the image's centre, +Y a quarter to the left (measured in Blender 5.0 Cycles, tests/test_envmap_dof.py).
``rotation_deg`` is a Mapping node's Z rotation in front of the texture: the direction is turned by +rotation about Z
before the lookup.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

MAX_WIDTH = 2048  # the film renderer keeps at most a 2048 x 1024 map (a Poly Haven "2k"); bigger files are box-filtered


DEFAULT_HDRI = "kloofendal_overcast_puresky_2k.hdr"  # component hdri-overcast (Poly Haven, CC0)


def default_hdri() -> Path | None:
    """The installed default HDRI (component ``hdri-overcast``, ``ORRUNFX_HDRI_DIR``), or None."""
    d = os.environ.get("ORRUNFX_HDRI_DIR")
    p = Path(d) / DEFAULT_HDRI if d else None
    return p if p is not None and p.is_file() else None


def read_hdr(path: str | Path) -> np.ndarray:
    """A Radiance RGBE (.hdr) file as linear float32 (H, W, 3), top row first. Reads flat and new-style run-length
    encoded scanlines (what Poly Haven and most tools write); orientation must be ``-Y h +X w``."""
    data = Path(path).read_bytes()
    pos = 0
    header_end = data.find(b"\n\n")
    if not data.startswith(b"#?") or header_end < 0:
        raise ValueError(f"{path}: not a Radiance .hdr file")
    header = data[:header_end].decode("latin-1")
    if "FORMAT=32-bit_rle_rgbe" not in header and "FORMAT=" in header:
        raise ValueError(f"{path}: only 32-bit_rle_rgbe .hdr files are supported")
    pos = header_end + 2
    eol = data.index(b"\n", pos)
    res = data[pos:eol].decode("latin-1").split()
    pos = eol + 1
    if len(res) != 4 or res[0] != "-Y" or res[2] != "+X":
        raise ValueError(f"{path}: unsupported .hdr orientation {' '.join(res)}")
    h, w = int(res[1]), int(res[3])
    buf = np.frombuffer(data, np.uint8)
    out = np.empty((h, w, 4), np.uint8)
    for y in range(h):
        if 8 <= w < 32768 and buf[pos] == 2 and buf[pos + 1] == 2 and (int(buf[pos + 2]) << 8 | int(buf[pos + 3])) == w:
            pos += 4
            for c in range(4):
                x = 0
                row = out[y, :, c]
                while x < w:
                    n = int(buf[pos])
                    pos += 1
                    if n > 128:  # a run
                        n -= 128
                        row[x:x + n] = buf[pos]
                        pos += 1
                    else:
                        row[x:x + n] = buf[pos:pos + n]
                        pos += n
                    x += n
        else:  # flat (or old-style) scanline
            out[y] = buf[pos:pos + 4 * w].reshape(w, 4)
            pos += 4 * w
    e = out[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0).astype(np.float32)  # (m + 0.5) / 256 * 2^(e - 128)
    return (out[..., :3].astype(np.float32) + 0.5) * scale[..., None] * (e[..., None] > 0)


def load_image(path: str | Path) -> np.ndarray:
    """An environment image as float32 (H, W, 3): .hdr, or .npy holding (H, W, 3) linear radiance."""
    p = Path(path)
    if p.suffix.lower() == ".hdr":
        return read_hdr(p)
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(p), np.float32)[..., :3]
    raise ValueError(f"{path}: environment maps are .hdr (Radiance RGBE) or .npy")


def fit_width(img: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """Box-filter an equirectangular image down by whole factors until it is at most ``max_width`` wide."""
    img = np.asarray(img, np.float32)
    while img.shape[1] > max_width and img.shape[0] % 2 == 0 and img.shape[1] % 2 == 0:
        h, w = img.shape[:2]
        img = img.reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3))
    return img


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def of_world(scene):
    """The scene's gradient or constant world as a map, whose light can be sampled; None for a black one."""
    from .scene import EnvMap

    if scene.sky is None and max(scene.environment) <= 0.0:
        return None
    w, h = (1024, 512) if scene.sky is not None else (16, 8)
    v, u = np.meshgrid((np.arange(h)[::-1] + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    d = uv_to_directions(np.stack([u.ravel(), v.ravel()], 1))
    rgb = scene.sky.radiance(d) if scene.sky is not None else np.tile(np.asarray(scene.environment, np.float64), (w * h, 1))
    return EnvMap(rgb.reshape(h, w, 3).astype(np.float32))


def directions_to_uv(d, rotation_deg: float = 0.0) -> np.ndarray:
    """(n, 3) unit world directions -> (n, 2) equirectangular (u, v) in [0, 1] (Cycles' convention, v up)."""
    d = np.asarray(d, np.float64).reshape(-1, 3)
    a = math.radians(rotation_deg)
    x = d[:, 0] * math.cos(a) - d[:, 1] * math.sin(a)  # turn the direction by +rotation about Z (Mapping node)
    y = d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a)
    u = np.arctan2(-y, x) / (2 * math.pi) + 0.5
    v = np.arctan2(d[:, 2], np.hypot(x, y)) / math.pi + 0.5
    return np.stack([u, v], 1)


def uv_to_directions(uv, rotation_deg: float = 0.0) -> np.ndarray:
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    phi = (uv[:, 0] - 0.5) * 2 * math.pi
    lat = (uv[:, 1] - 0.5) * math.pi
    x, y, z = np.cos(lat) * np.cos(phi), -np.cos(lat) * np.sin(phi), np.sin(lat)
    a = math.radians(rotation_deg)  # undo the +rotation: turn by -rotation
    return np.stack([x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a), z], 1)


def distribution(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pbrt's PiecewiseConstant2D over the image (luminance, 3 x 3 max-filtered, times cos(latitude)), rows bottom-up (row j covers v in [j/H, (j+1)/H]).

    Returns (density (H, W) normalised so its mean over (u, v) is 1, marginal CDF (H + 1,), conditional CDFs
    (H, W + 1)). A texel's solid-angle pdf is density / (2 pi^2 cos(latitude))."""
    rows = np.asarray(img, np.float64)[::-1]
    h, w = rows.shape[:2]
    lat = ((np.arange(h) + 0.5) / h - 0.5) * math.pi
    # the shader reads the map bilinearly, so a texel's light reaches into its neighbours: sample each texel by the
    # brightest of its 3 x 3 neighbourhood (u wraps), or the fringe of a small hot source is found only by BSDF rays
    # and fireflies (pbrt-v4 builds its distribution from the filtered image for the same reason)
    lum = luminance(rows)
    pad = np.concatenate([lum[:, -1:], lum, lum[:, :1]], 1)
    pad = np.concatenate([pad[:1], pad, pad[-1:]], 0)
    lum = np.max([pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    f = lum * np.cos(lat)[:, None]
    f = np.maximum(f, 0.0)
    if f.sum() <= 0:
        f = np.ones_like(f) * np.cos(lat)[:, None]
    row_sum = f.sum(1)
    cond = np.zeros((h, w + 1))
    nz = row_sum > 0
    cond[nz, 1:] = np.cumsum(f[nz], 1) / row_sum[nz, None]
    cond[~nz, 1:] = np.arange(1, w + 1) / w  # an empty row samples uniformly (never picked: its marginal is 0)
    cond[:, -1] = 1.0
    marg = np.zeros(h + 1)
    marg[1:] = np.cumsum(row_sum) / row_sum.sum()
    marg[-1] = 1.0
    density = f / f.mean()
    return density.astype(np.float32), marg.astype(np.float32), cond.astype(np.float32)


def bilinear(img_rows: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The shader's lookup: bilinear over bottom-up rows, u wraps, v clamps (texel centres at (i + 0.5) / W)."""
    h, w = img_rows.shape[:2]
    x = uv[:, 0] * w - 0.5
    y = np.clip(uv[:, 1] * h - 0.5, 0.0, h - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.minimum(np.floor(y).astype(np.int64), h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x1, y1 = (x0 + 1) % w, np.minimum(y0 + 1, h - 1)
    x0 %= w
    return ((1 - fx) * (1 - fy) * img_rows[y0, x0] + fx * (1 - fy) * img_rows[y0, x1]
            + (1 - fx) * fy * img_rows[y1, x0] + fx * fy * img_rows[y1, x1])
