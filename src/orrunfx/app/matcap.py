# SPDX-License-Identifier: GPL-3.0-or-later
"""MatCaps: "material captures" for Solid shading, as Blender's Solid > MatCap offers them.

A matcap is a picture of a lit sphere. Each pixel of a surface takes the colour the sphere has where its normal
points the same way (seen from the camera), so form reads clearly from any angle and lighting never needs
setting up. That is what modellers, sculptors and our AI judges want while judging shape.

The matcaps are drawn here from a few numbers (no image files, so no licences to track): a base colour, a key
and a fill light, a wrap for soft or waxy materials, a highlight, a rim, a studio reflection for metals and
optional toon bands. ``image(name)`` gives the sphere picture for the GPU; ``shade(name, normals)`` gives the
same colours on the CPU for the software viewport and off-screen previews.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class MatCap:
    name: str
    base: tuple[float, float, float]  # linear RGB
    wrap: float = 0.0  # 0 = hard terminator, 1 = light wraps all the way round (wax, skin, jade)
    fill: float = 0.12  # strength of the cool fill light from the lower right
    ambient: float = 0.05
    spec: float = 0.15  # highlight strength
    gloss: float = 24.0  # highlight sharpness
    rim: float = 0.12
    mirror: float = 0.0  # 0..1: how much of the studio surroundings it reflects (chrome)
    bands: int = 0  # toon: number of flat light bands (0 = smooth)
    tint_subsurface: tuple[float, float, float] | None = None  # colour the wrapped light picks up (wax, skin)
    normals: bool = False  # debug: colour = view-space normal
    tip: str = ""


MATCAPS: dict[str, MatCap] = {m.name: m for m in (
    MatCap("Clay", (0.5, 0.42, 0.35), wrap=0.15, spec=0.08, gloss=12, rim=0.10,
           tip="Warm matte clay: the default for reading form"),
    MatCap("Studio Grey", (0.5, 0.51, 0.54), wrap=0.05, spec=0.22, gloss=32, rim=0.14,
           tip="Neutral grey plastic with a soft highlight"),
    MatCap("Red Wax", (0.45, 0.03, 0.02), wrap=0.3, spec=0.55, gloss=90, rim=0.06,
           tint_subsurface=(0.9, 0.18, 0.08), tip="Glossy red wax: small dents and bumps catch the light"),
    MatCap("Chrome", (0.55, 0.56, 0.58), wrap=0.0, fill=0.0, ambient=0.0, spec=0.9, gloss=200, rim=0.0, mirror=1.0,
           tip="Polished metal reflecting a studio: shows surface flow and kinks"),
    MatCap("Jade", (0.08, 0.3, 0.18), wrap=0.45, spec=0.45, gloss=70, rim=0.18, tint_subsurface=(0.35, 0.75, 0.45),
           tip="Translucent green stone"),
    MatCap("Ceramic", (0.72, 0.71, 0.68), wrap=0.1, spec=0.65, gloss=120, rim=0.08, mirror=0.18,
           tip="White glazed ceramic"),
    MatCap("Skin", (0.62, 0.36, 0.27), wrap=0.4, spec=0.18, gloss=20, rim=0.10, tint_subsurface=(0.8, 0.25, 0.15),
           tip="Soft skin tone for characters"),
    MatCap("Toon", (0.45, 0.47, 0.52), wrap=0.0, fill=0.0, ambient=0.18, spec=0.6, gloss=160, rim=0.0, bands=3,
           tip="Flat light bands, like a cel-shaded drawing"),
    MatCap("Normals", (0.5, 0.5, 0.5), normals=True, tip="Colour = surface direction: flipped faces stand out"),
)}
DEFAULT = "Clay"
NAMES = tuple(MATCAPS)

_KEY = np.array([-0.5, 0.55, 0.67])  # upper left, towards the viewer (view space: x right, y up, z to camera)
_KEY /= np.linalg.norm(_KEY)
_FILL = np.array([0.6, -0.35, 0.72])
_FILL /= np.linalg.norm(_FILL)


def _studio(r: np.ndarray) -> np.ndarray:
    """What a mirror sees in each direction (view space): a dark floor, a soft grey sky, two bright softboxes."""
    y = r[..., 1]
    sky = np.where(y[..., None] > 0, 0.25 + 0.35 * y[..., None], 0.05 + 0.08 * (1 + y[..., None]))
    col = np.broadcast_to(sky, r.shape).copy()
    horizon = np.exp(-(y / 0.06) ** 2)[..., None] * 0.35  # bright band at the horizon
    box1 = np.exp(-(((r[..., 0] + 0.55) / 0.22) ** 2 + ((y - 0.55) / 0.3) ** 2))[..., None] * 2.2
    box2 = np.exp(-(((r[..., 0] - 0.7) / 0.12) ** 2 + ((y - 0.1) / 0.45) ** 2))[..., None] * 0.9
    return col + horizon + box1 + box2


def shade(name: str, n: np.ndarray) -> np.ndarray:
    """Linear RGB for view-space unit normals ``n`` (..., 3), facing the camera (z >= 0)."""
    m = MATCAPS.get(name, MATCAPS[DEFAULT])
    n = np.asarray(n, float)
    if m.normals:
        return np.clip(n * 0.5 + 0.5, 0, 1) ** 2.2  # stored linear, shows as the familiar normal colours
    base = np.asarray(m.base)
    k = n @ _KEY
    diff = np.clip((k + m.wrap) / (1 + m.wrap), 0, 1)
    if m.bands:
        diff = np.floor(diff * m.bands + 0.5) / m.bands
    fill = np.clip(n @ _FILL, 0, 1) * m.fill + np.clip(n[..., 2], 0, 1) ** 2 * 0.22 * (1 - m.mirror)  # + a soft headlight
    hemi = 0.5 + 0.5 * n[..., 1]
    occl = 0.45 + 0.55 * hemi  # the underside sits in shadow, as on a real studio sphere
    light = ((diff + fill + m.ambient) * occl)[..., None] * base
    if m.tint_subsurface is not None:  # light that wrapped round the terminator picks up the inner colour
        through = np.clip((k + m.wrap) / (1 + m.wrap), 0, 1) - np.clip(k, 0, 1)
        light = light + np.clip(through, 0, 1)[..., None] * np.asarray(m.tint_subsurface) * 0.35
    v = np.array([0.0, 0.0, 1.0])
    h = (_KEY + v) / np.linalg.norm(_KEY + v)
    sp = np.clip(n @ h, 0, 1) ** m.gloss * m.spec
    if m.bands:
        sp = (sp > 0.25 * m.spec) * m.spec
    rim = (1 - np.clip(n[..., 2], 0, 1)) ** 3 * m.rim * np.clip(0.5 + n[..., 1], 0, 1)  # a top rim only
    out = light + (sp + rim)[..., None]
    if m.mirror:
        r = 2 * n[..., 2:3] * n - v  # reflect the view ray
        fres = 0.6 + 0.4 * (1 - np.clip(n[..., 2:3], 0, 1)) ** 5
        out = out * (1 - m.mirror) + m.mirror * base * _studio(r) * fres
    return np.clip(out, 0, None)


def to_srgb(c: np.ndarray) -> np.ndarray:
    """Linear to display sRGB with a soft shoulder, so highlights roll off instead of clipping flat."""
    c = c / (1 + 0.15 * c)
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


@lru_cache(maxsize=32)
def image(name: str, size: int = 256) -> np.ndarray:
    """The matcap sphere as an RGB uint8 image (size x size), row 0 at the top. Outside the disc the edge colour
    is continued, so texture filtering at the rim stays clean."""
    t = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(t, -t)  # y up
    r = np.sqrt(x * x + y * y)
    s = np.where(r > 0.999, 0.999 / np.maximum(r, 1e-9), 1.0)
    x, y = x * s, y * s
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    rgb = to_srgb(shade(name, np.stack([x, y, z], -1)))
    return np.ascontiguousarray((rgb * 255 + 0.5).astype(np.uint8))


def lookup(name: str, n_view: np.ndarray) -> np.ndarray:
    """Display sRGB (0..1) for view-space normals, read from the same image the GPU uses."""
    img = image(name)
    size = img.shape[0]
    n = np.asarray(n_view, float)
    n = np.where(n[..., 2:3] < 0, n * np.array([1, 1, -1]), n)  # back faces seen through: mirror to the front
    u = np.clip(((n[..., 0] * 0.5 + 0.5) * size).astype(int), 0, size - 1)
    v = np.clip(((0.5 - n[..., 1] * 0.5) * size).astype(int), 0, size - 1)
    return img[v, u].astype(float) / 255.0


def qimage(name: str, size: int = 64):
    """The sphere as a QImage with a round alpha mask, for menu thumbnails."""
    from PySide6.QtGui import QImage

    rgb = image(name, size)
    t = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(t, t)
    a = np.clip((1 - np.sqrt(x * x + y * y)) * size * 0.5, 0, 1)
    rgba = np.ascontiguousarray(np.dstack([rgb, (a * 255).astype(np.uint8)]))
    img = QImage(rgba.data, size, size, size * 4, QImage.Format_RGBA8888)
    return img.copy()
