# SPDX-License-Identifier: GPL-3.0-or-later
"""Image fills on the CPU: a picture laid on the field without UVs (paint.slang reads the result as per-texel
values, stack op 4). Sources (a fill layer's channel source dicts):

- ``{"triplanar": {"image", "scale" (metres a tile), "sharpness", "offset"}}``: the image along x, y and z,
  blended by how squarely each axis sees the surface; no seams, no stretch on any side.
- ``{"planar": {"image", "origin", "u", "v", "tile"}}``: the image on a plane: ``u`` and ``v`` are the image's
  width and height as world vectors from ``origin`` (its bottom-left corner); off the image is left alone unless
  ``tile``.
- ``{"cylindrical": {"image", "axis", "centre", "height", "turns", "tile"}}``: wrapped round an axis (a label on a
  bottle): u = angle, v = along the axis over ``height`` metres.
- ``{"text": {"text", "size_px", "colour" (sRGB), "font", "origin", "u", "v"}}``: Qt draws the words into an image
  (alpha where the letters are), laid on like ``planar``: decals, labels, serial numbers.

How a channel reads the image: albedo its colour (sRGB, into linear ACEScg); emission its colour in linear times
``strength``; normal a normal map (OpenGL green; ``"directx": true`` flips it) about the field's own normal;
roughness, metal, specular, anisotropy, opacity, coat and height its red between ``lo`` and ``hi`` (height in mm).
The image's alpha is the fill's alpha.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core import native

_CACHE: dict = {}


def _image(path) -> np.ndarray:
    from .surface import read_image

    p = os.fspath(path)
    try:
        st = os.stat(p)
        key = (p, st.st_mtime_ns, st.st_size)
    except OSError:
        raise ValueError(f"no image file {p!r}") from None
    if key not in _CACHE:
        if len(_CACHE) > 32:
            _CACHE.clear()
        _CACHE[key] = read_image(p)
    return _CACHE[key]


def read_ahead(layers: list) -> None:
    """Read the images the fills of ``layers`` lay on, side by side: a material brings a few, and reading them one after
    another was half of the wait for it."""
    found = {os.fspath(q["image"]) for ly in layers for spec in ly.channels.values() if isinstance(spec, dict)
             for q in (spec.get(k) for k in ("triplanar", "planar", "cylindrical"))
             if isinstance(q, dict) and isinstance(q.get("image"), (str, os.PathLike))}
    if len(found) < 2:
        return
    kept = {k[0] for k in _CACHE}
    new = [p for p in found if p not in kept]
    if len(new) < 2:
        return

    def read(p: str) -> None:
        try:
            _image(p)
        except (OSError, ValueError):
            pass  # the fill that needs it says so

    with ThreadPoolExecutor(min(4, len(new))) as pool:
        list(pool.map(read, new))


def sample(img: np.ndarray, u: np.ndarray, v: np.ndarray, tile: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear rgba at (u, v) (0..1 across the image, v up; row 0 is the top). Outside the image: alpha 0 unless
    ``tile``."""
    h, w = img.shape[:2]
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    uu = np.mod(u, 1.0) if tile else np.clip(u, 0, 1)
    vv = np.mod(v, 1.0) if tile else np.clip(v, 0, 1)
    x = uu * w - 0.5
    y = (1.0 - vv) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def px(xi, yi):
        xi = np.mod(xi, w) if tile else np.clip(xi, 0, w - 1)
        yi = np.mod(yi, h) if tile else np.clip(yi, 0, h - 1)
        return img[yi, xi]

    out = (px(x0, y0) * (1 - fx) * (1 - fy) + px(x0 + 1, y0) * fx * (1 - fy) + px(x0, y0 + 1) * (1 - fx) * fy
           + px(x0 + 1, y0 + 1) * fx * fy)
    a = out[:, 3] * (1.0 if tile else inside)
    return out, a


def _vec(x, what: str, default=None) -> np.ndarray:
    v = np.asarray(default if x is None else x, np.float64).ravel()
    if v.size != 3 or not np.isfinite(v).all():
        raise ValueError(f"{what} must be 3 numbers")
    return v


_APP = None


def _qt_app() -> None:
    """An offscreen Qt application for a headless engine (a script, an agent's server); the app has its own."""
    global _APP
    from PySide6.QtGui import QGuiApplication

    if QGuiApplication.instance() is None:
        from PySide6.QtWidgets import QApplication  # a QApplication, so later widget code can share it

        _APP = QApplication(["orrunfx", "-platform", "offscreen"])


def text_image(t: dict) -> str:
    """The words of a text fill drawn by Qt into a PNG in the cache (white letters, alpha where they are); the
    colour is applied when read. Returns its path."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter

    words = str(t.get("text", ""))
    if not words or len(words) > 500:
        raise ValueError("a text fill needs 1 to 500 characters of text")
    size = int(t.get("size_px", 128))
    if not 8 <= size <= 1024:
        raise ValueError("size_px must be 8 to 1024")
    _qt_app()  # fonts need one: without it Qt ends the process
    font = QFont(str(t.get("font", "Rajdhani")))
    font.setPixelSize(size)
    fm = QFontMetrics(font)
    lines = words.split("\n")
    w = max(fm.horizontalAdvance(s) for s in lines) + size // 2
    h = fm.height() * len(lines) + size // 4
    key = hashlib.sha256(f"{words}|{size}|{font.family()}".encode()).hexdigest()[:20]
    folder = Path(os.environ.get("ORRUNFX_PAINT_CACHE_DIR") or Path.home() / ".cache" / "orrunfx" / "paint")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"text-{key}.png"
    if not out.exists():
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setFont(font)
        p.setPen(QColor(255, 255, 255))
        for i, s in enumerate(lines):
            p.drawText(size // 4, size // 8 + fm.ascent() + i * fm.height(), s)
        p.end()
        if not img.save(str(out)):
            raise OSError(f"could not write {out}")
    return str(out)


def _triplanar(img: np.ndarray, q: np.ndarray, w: np.ndarray, slope: tuple[float, float] | None = None,
               use_native: bool | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """``img`` (h, w, 4) repeated along each axis at ``q`` (n, 3) (positions in tiles), mixed by ``w`` (n, 3): rgba, and
    with ``slope`` (x, y) how a normal map bends the surface (n, 3). An axis that shows next to nothing is not read."""
    if native.wants("triplanar_read", use_native):
        assert native._core is not None
        return native._core.triplanar_read(np.ascontiguousarray(img, np.float64), np.ascontiguousarray(q, np.float64),
                                           np.ascontiguousarray(w, np.float64), slope)
    rgba, bend = np.zeros((len(q), 4)), np.zeros((len(q), 3))
    for a, (u, v) in enumerate(((1, 2), (0, 2), (0, 1))):
        on = np.nonzero(w[:, a] > 1e-10)[0]
        got, _ = sample(img, q[on, u], q[on, v], True)
        rgba[on] += w[on, a:a + 1] * got
        if slope is not None:
            bend[on, u] += w[on, a] * ((got[:, 0] * 2.0 - 1.0) * slope[0])
            bend[on, v] += w[on, a] * ((got[:, 1] * 2.0 - 1.0) * slope[1])
    return rgba, bend if slope is not None else None


def evaluate(samples, ch: str, spec: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """(values (n, w), alpha (n,)) of an image fill for channel ``ch`` at the samples."""
    P, N = samples.positions, samples.normals
    if "triplanar" in spec:
        q = spec["triplanar"]
        img = _image(q["image"])
        scale = float(q.get("scale", 0.5))
        if not scale > 0:
            raise ValueError("triplanar scale (metres a tile) must be above 0")
        sharp = float(q.get("sharpness", 4.0))
        off = _vec(q.get("offset"), "offset", (0.0, 0.0, 0.0))
        w = np.abs(N) ** sharp
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        slope = None
        if ch == "normal":  # the image runs along +U on both sides
            up = float(spec.get("strength", 1.0))
            slope = (up, -up if spec.get("directx") else up)
        rgba, nrm = _triplanar(img, (P + off) / scale, w, slope)
        alpha = rgba[:, 3].copy()
        if ch == "normal":
            out = N + nrm
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), alpha
        return _channel(ch, rgba, spec), alpha
    if "planar" in spec or "text" in spec:
        q = dict(spec.get("planar") or spec["text"])
        if "text" in spec:
            q["image"] = text_image(spec["text"])
        img = _image(q["image"])
        o = _vec(q.get("origin"), "origin", (0.0, 0.0, 0.0))
        U = _vec(q.get("u"), "u", (0.1, 0.0, 0.0))
        V = _vec(q.get("v"), "v", (0.0, 0.0, 0.1))
        G = np.array([[U @ U, U @ V], [U @ V, V @ V]])
        if abs(np.linalg.det(G)) < 1e-18:
            raise ValueError("u and v must be two different directions, each longer than 0")
        rel = P - o
        uv = np.linalg.solve(G, np.stack([rel @ U, rel @ V])).T
        rgba, a = sample(img, uv[:, 0], uv[:, 1], bool(q.get("tile", False)))
        facing = np.cross(U, V)
        facing /= max(np.linalg.norm(facing), 1e-12)
        if not q.get("both_sides", False):  # a decal lands on the side that faces it, not through the object
            a = a * (N @ facing > 0.05)
        if "text" in spec:
            col = np.asarray(spec["text"].get("colour", (1.0, 1.0, 1.0)), np.float64)[:3]
            rgba = rgba.copy()
            rgba[:, :3] = col
        if ch == "normal":
            t = _tangent_normal(rgba, spec)
            Un, Vn = U / np.linalg.norm(U), V / np.linalg.norm(V)
            out = N + t[:, :1] * Un + t[:, 1:2] * Vn
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), a
        return _channel(ch, rgba, spec), a
    if "cylindrical" in spec:
        q = spec["cylindrical"]
        img = _image(q["image"])
        ax = _vec(q.get("axis"), "axis", (0.0, 0.0, 1.0))
        ax /= max(np.linalg.norm(ax), 1e-12)
        c = _vec(q.get("centre"), "centre", (0.0, 0.0, 0.0))
        height = float(q.get("height", 0.1))
        turns = float(q.get("turns", 1.0))
        if not (height > 0 and turns > 0):
            raise ValueError("height and turns must be above 0")
        e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        rel = P - c
        ang = np.arctan2(rel @ e2, rel @ e1)
        u = (ang / (2 * np.pi) + 0.5) * turns
        v = (rel @ ax) / height + 0.5
        rgba, a = sample(img, u, v, bool(q.get("tile", True)))
        if ch == "normal":
            radial = rel - (rel @ ax)[:, None] * ax
            radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
            tang = np.cross(ax, radial)
            t = _tangent_normal(rgba, spec)
            out = N + t[:, :1] * tang + t[:, 1:2] * ax
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), a
        return _channel(ch, rgba, spec), a
    raise ValueError(f"no image fill source in {sorted(spec)}")


def _tangent_normal(rgba: np.ndarray, spec: dict) -> np.ndarray:
    t = rgba[:, :3] * 2.0 - 1.0
    if spec.get("directx"):
        t[:, 1] = -t[:, 1]
    s = float(spec.get("strength", 1.0))
    t[:, :2] *= s
    return t


def _channel(ch: str, rgba: np.ndarray, spec: dict) -> np.ndarray:
    from splatchar.paint.colors import srgb_to_acescg

    if ch == "albedo":
        return srgb_to_acescg(np.clip(rgba[:, :3], 0, 1))
    if ch == "emission":
        x = np.clip(rgba[:, :3], 0, 1)
        lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        return lin * float(spec.get("strength", 1.0))
    lo = float(spec.get("lo", 0.0))
    hi = float(spec.get("hi", 1.0 if ch != "height" else 1.0))
    return lo + (hi - lo) * rgba[:, 0]


MAP_WORDS = {"albedo": ("basecolor", "base_color", "albedo", "diffuse", "diff", "color", "col"),
             "roughness": ("roughness", "rough"), "metal": ("metalness", "metallic", "metal"),
             "normal": ("normal_gl", "normalgl", "normal_dx", "normaldx", "normal", "nrm", "nor"),
             "height": ("displacement", "height", "disp"), "ao": ("ambientocclusion", "ao", "occlusion")}


def material_folder(folder, scale: float = 1.0, height_mm: float = 2.0) -> dict:
    """A fill layer dict from a folder of PBR maps (a CC0 material from ambientCG or Poly Haven: ``*_Color``,
    ``*_Roughness``, ``*_Metalness``, ``*_NormalGL`` / ``*_NormalDX``, ``*_Displacement``, ``*_AmbientOcclusion``),
    laid on triplanar ``scale`` metres a tile. An AO map is left out: the field's own AO is the generators' job."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"no folder {str(folder)!r}")
    files = [f for f in folder.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")]
    found: dict[str, Path] = {}
    for ch, words in MAP_WORDS.items():
        for w in words:
            hit = [f for f in files if f.stem.lower().replace("-", "_").endswith(w) or f"_{w}_" in f.stem.lower()]
            if hit:
                found[ch] = sorted(hit)[0]
                break
    if not found:
        raise ValueError(f"no maps in {str(folder)!r} (names ending in Color, Roughness, Metalness, NormalGL, ...)")
    tri = {"scale": float(scale), "sharpness": 4.0}
    chans: dict = {}
    for ch, f in found.items():
        if ch == "ao":
            continue
        s = {"triplanar": {**tri, "image": str(f)}}
        if ch == "normal" and "dx" in f.stem.lower():
            s["directx"] = True
        if ch == "height":
            s.update(lo=-0.5 * height_mm, hi=0.5 * height_mm)
        chans[ch] = s
    return {"name": folder.name, "channels": chans, "meta": {"material_folder": str(folder)}}
