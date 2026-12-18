# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural inputs: 3D fractal value noise and triplanar image sampling.

Splats have no UVs, so procedurals are evaluated at each splat's rest position
(3D noise) or projected along the three axes and blended by the normal
(triplanar), the usual way to put tiling textures on unwrapped geometry.
"""

from __future__ import annotations

import numpy as np

_M = np.uint64(0xFFFFFFFF)


def _hash3(ix, iy, iz, seed: int) -> np.ndarray:
    """Integer lattice -> uniform [0, 1). Vectorised, stable across platforms."""
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint64) * np.uint64(0x8DA6B343)
            ^ iy.astype(np.uint64) * np.uint64(0xD8163841)
            ^ iz.astype(np.uint64) * np.uint64(0xCB1AB31F)
            ^ np.uint64(seed * 0x9E3779B1 & 0xFFFFFFFF)
        ) & _M
        h ^= h >> np.uint64(15)
        h = (h * np.uint64(0x2C1B3C6D)) & _M
        h ^= h >> np.uint64(12)
        h = (h * np.uint64(0x297A2D39)) & _M
        h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(1 << 24)


def value_noise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [0, 1] at points p (N, 3), one lattice cell per unit."""
    p = np.asarray(p, np.float64)
    i = np.floor(p)
    f = p - i
    u = f * f * (3 - 2 * f)
    i = i.astype(np.int64)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                out += wx * wy * wz * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p: np.ndarray, scale: float = 0.05, octaves: int = 4, roughness: float = 0.5, seed: int = 0) -> np.ndarray:
    """Fractal noise in [0, 1]; ``scale`` is the size of the largest features in metres."""
    q = np.asarray(p, np.float64) / max(float(scale), 1e-9)
    total, amp, norm = np.zeros(len(q)), 1.0, 0.0
    for o in range(int(octaves)):
        total += amp * value_noise(q * (2.0**o) + 17.31 * o, seed + 101 * o)
        norm += amp
        amp *= roughness
    v = total / norm
    # value-noise fbm clusters around 0.5; stretch it back toward the full range
    return np.clip(0.5 + (v - 0.5) * (1.6 + 0.4 * min(octaves, 4)), 0.0, 1.0)


def fbm_gradient(p: np.ndarray, scale: float = 0.05, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Finite-difference gradient of ``fbm`` (per metre), for bump normals."""
    h = 0.05 * float(scale) / (2 ** max(int(octaves) - 1, 0))
    p = np.asarray(p, np.float64)
    g = np.empty_like(p)
    for a in range(3):
        d = np.zeros(3)
        d[a] = h
        g[:, a] = (fbm(p + d, scale, octaves, seed=seed) - fbm(p - d, scale, octaves, seed=seed)) / (2 * h)
    return g


def sample_image(img: np.ndarray, uv: np.ndarray, wrap: bool = True) -> np.ndarray:
    """Bilinear sample of img (H, W, C) at uv (N, 2) in [0, 1] (u right, v down: row 0 is the top)."""
    img = np.asarray(img, np.float64)
    if img.ndim == 2:
        img = img[..., None]
    H, W = img.shape[:2]
    x = np.asarray(uv[:, 0], np.float64) * W - 0.5
    y = np.asarray(uv[:, 1], np.float64) * H - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(xi, yi):
        if wrap:
            xi, yi = xi % W, yi % H
        else:
            xi, yi = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
        return img[yi, xi]

    return (
        at(x0, y0) * (1 - fx) * (1 - fy)
        + at(x0 + 1, y0) * fx * (1 - fy)
        + at(x0, y0 + 1) * (1 - fx) * fy
        + at(x0 + 1, y0 + 1) * fx * fy
    )


def triplanar(
    img: np.ndarray, positions: np.ndarray, normals: np.ndarray, scale: float = 0.1, sharpness: float = 4.0
) -> np.ndarray:
    """Tile an image over splats with no UVs: one projection per axis, blended by the normal.
    ``scale`` is the size of one tile in metres."""
    p = np.asarray(positions, np.float64) / max(float(scale), 1e-9)
    w = np.abs(np.asarray(normals, np.float64)) ** sharpness
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    out = 0.0
    for a, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        out = out + w[:, a : a + 1] * sample_image(img, np.stack([p[:, i], -p[:, j]], 1))
    return out


# ---------------------------------------------------------------- grooves (brushed, turned, milled, welds)
# Directional surface marks (Raymond et al. 2016, structured scratches: marks below the texel go into an anisotropic
# lobe whose tangent follows them; Lagae et al. 2009: the visible streaks are anisotropic noise, long along the
# marks and narrow across). A pattern gives each point a mark coordinate u (constant along one mark), the marks'
# tangent and a noise coordinate stretched along the marks. paint.slang (orrunfx.paint) evaluates the same maths.
GROOVE_PATTERNS = ("linear", "turned", "milled", "weld")
GROOVE_PROFILES = ("noise", "periodic")


def _perp_frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(h, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _vec3(v, what: str) -> np.ndarray:
    try:
        a = np.asarray(v, np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"grooves {what} must be 3 numbers") from None
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"grooves {what} must be 3 finite numbers, not {v!r}")
    return a


def groove_spec(p: dict) -> dict:
    """A grooves spec with its defaults filled in (metres): pattern, profile, axis (marks run along it: linear;
    the spin axis: turned, milled; the weld's travel: weld), feed (milled: the cutter's travel, made
    perpendicular to the axis), centre, radius (milled cutter or weld ripple radius), pitch (mark spacing),
    streak (how far one streak runs along the marks), jitter (periodic marks' wander, in pitches), seed, bands
    (0..1 share of coarse streak bands, ``band`` pitches wide, in the relief)."""
    pat = str(p.get("pattern", "linear"))
    if pat not in GROOVE_PATTERNS:
        raise ValueError(f"grooves pattern must be one of {GROOVE_PATTERNS}, not {pat!r}")
    prof = str(p.get("profile", "periodic" if pat in ("milled", "weld") else "noise"))
    if prof not in GROOVE_PROFILES:
        raise ValueError(f"grooves profile must be one of {GROOVE_PROFILES}, not {prof!r}")
    a = _vec3(p.get("axis", (1.0, 0.0, 0.0) if pat in ("linear", "weld") else (0.0, 0.0, 1.0)), "axis")
    if np.linalg.norm(a) < 1e-9:
        raise ValueError("grooves axis must not be zero")
    a = a / np.linalg.norm(a)
    f = _vec3(p.get("feed", (1.0, 0.0, 0.0)), "feed")
    f = f - (f @ a) * a
    if np.linalg.norm(f) < 1e-9:
        f = _perp_frame(a)[0]
    f = f / np.linalg.norm(f)
    for k in ("radius", "pitch", "streak", "jitter", "bands", "band"):
        if k in p and not np.isfinite(float(p[k])):
            raise ValueError(f"grooves {k} must be a finite number")
    return {"pattern": pat, "profile": prof, "axis": a, "feed": f,
            "centre": _vec3(p.get("centre", (0.0, 0.0, 0.0)), "centre"),
            "radius": max(float(p.get("radius", 0.05 if pat == "milled" else 0.004)), 1e-6),
            "pitch": max(float(p.get("pitch", 0.0008)), 1e-7), "streak": max(float(p.get("streak", 0.03)), 1e-7),
            "jitter": float(p.get("jitter", 0.15)), "seed": int(p.get("seed", 0)),
            "bands": min(max(float(p.get("bands", 0.0)), 0.0), 1.0),
            "band": max(float(p.get("band", 8.0)), 1.0)}  # fmt: skip


def groove_frame(s: dict, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: the mark coordinate u (m), the in-space gradient of u (a mark runs perpendicular to it) and the
    noise coordinate q (u / pitch across, slowly varying along the marks over ``streak``)."""
    rel = np.asarray(pos, np.float64) - s["centre"]
    a, pitch, streak = s["axis"], s["pitch"], s["streak"]
    if s["pattern"] == "linear":  # marks along the axis: across is any direction perpendicular to it
        e1, e2 = _perp_frame(a)
        u = rel @ e1
        g = np.broadcast_to(e1, rel.shape).copy()
        q = np.stack([u / pitch, (rel @ e2) / pitch, (rel @ a) / streak], 1)
        return u, g, q
    if s["pattern"] == "turned":  # rings about the spin axis: u is the radius (a face) and the height (a side)
        z = rel @ a
        rv = rel - z[:, None] * a
        rho = np.linalg.norm(rv, axis=1)
        rh = rv / np.maximum(rho, 1e-12)[:, None]
        q = np.stack([rho / pitch, z / pitch, np.zeros(len(rel))], 1) + rel / streak
        return rho + z, rh + a, q
    # milled and weld: arcs of ``radius`` about centres that step along the feed (milled) or the travel (weld)
    if s["pattern"] == "milled":
        f, lat = s["feed"], np.cross(a, s["feed"])
    else:
        f = a
        lat = _perp_frame(a)[0]
    x, w = rel @ f, rel @ lat
    R = s["radius"]
    root = np.sqrt(np.maximum(R * R - w * w, 0.0))
    u = x - root
    slope = np.where(root > 1e-9, w / np.maximum(root, 1e-9), 0.0)
    g = f[None, :] + slope[:, None] * lat[None, :]
    q = np.stack([u / pitch, w / streak, (rel @ np.cross(f, lat)) / streak], 1)
    return u, g, q


def groove_height(s: dict, q: np.ndarray) -> np.ndarray:
    """Mark height 0..1 at noise coordinates q: two octaves of value noise (``noise``: brushing) or a cosine per
    pitch that wanders by ``jitter`` pitches (``periodic``: turning, milling, weld ripples)."""
    if s["profile"] == "noise":
        return 0.65 * value_noise(q, s["seed"]) + 0.35 * value_noise(q * np.array([2.0, 2.0, 2.0]) + 7.1, s["seed"] + 1)
    wob = value_noise(q * np.array([0.25, 1.0, 1.0]), s["seed"]) - 0.5
    return 0.5 + 0.5 * np.cos(2.0 * np.pi * (q[:, 0] + s["jitter"] * wob))


def groove_band(s: dict, q: np.ndarray) -> np.ndarray:
    """0..1 coarse streak bands ``band`` pitches wide (deeper and shallower passes of the abrasive), the same
    length along the marks as the fine streaks: what still reads where single marks are below a pixel."""
    b = 1.0 / s["band"]
    return value_noise(q * np.array([b, b, 1.0]) + 3.3, s["seed"] + 2)


def groove_tangent(s: dict, g: np.ndarray, normals: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """The marks' unit tangent on the surface: perpendicular to the normal and to u's gradient; turned marks
    run round the spin axis (the circle's direction laid on the surface, so no latitude makes it degenerate)."""
    n = np.asarray(normals, np.float64)
    if s["pattern"] == "turned":
        t = np.cross(s["axis"], np.asarray(pos, np.float64) - s["centre"])
        t = t - (t * n).sum(1, keepdims=True) * n
    else:
        t = np.cross(n, g)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
