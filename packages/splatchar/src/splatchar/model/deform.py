# SPDX-License-Identifier: GPL-3.0-or-later
"""Deforms: a field bent, twisted, tapered, stretched, waved, moved by a lattice, laid along a curve or
displaced by a texture, as a domain warp (recipe kind ``deform``).

A deform reads its child at ``q = inverse(p)`` and scales the child's distance by the warp's local stretch, so the
result is still a distance bound (|grad| <= 1, so a ray never steps through the surface). Every op is the
identity at amount 0. Axes: ``axis`` is the long axis the deform runs along (0 x, 1 y, 2 z); ``bend`` bends that
axis toward ``toward`` (another axis). Each op also has a forward map, for bounds.

Ops and their keys (all lengths in metres, angles in degrees):

- bend: angle (whole bend over ``length``), length, axis, toward. The centre line keeps its length.
- twist: angle per metre along axis.
- taper: amount (scale change per metre along axis; 1 + amount * along, kept >= 0.05).
- stretch: factor along axis; ``volume`` true squashes the other two axes by 1/sqrt(factor).
- wave: amplitude, wavelength, axis (runs along), toward (moves along), phase (degrees).
- lattice: lo, hi (the lattice box), counts [a, b, c] (2..4 points per axis), offsets (a*b*c points, x fastest):
  a Bezier volume (free-form deformation, Sederberg & Parry 1986).
- curve: points (a polyline, 2+ points), axis: the child's axis that follows the curve, from its origin.
- noise: amplitude, scale (feature size), octaves (1..6), seed: fractal value noise pushed along the normal.
- image: amplitude, path or pixels (2D heights 0..1), extent (metres the image covers), axis (projected along).
"""

from __future__ import annotations

import numpy as np

OPS = ("bend", "twist", "taper", "stretch", "wave", "lattice", "curve", "noise", "image")
MAX_LATTICE = 4


def _other(axis: int, toward: int) -> int:
    return 3 - axis - toward


def check(n: dict) -> None:
    from .recipe import RecipeError

    op = n.get("op")
    if op not in OPS:
        raise RecipeError(f"deform op must be one of {OPS}, got {op!r}")
    ax = int(n.get("axis", 2))
    if ax not in (0, 1, 2):
        raise RecipeError("deform axis must be 0, 1 or 2")
    if op in ("bend", "wave") and int(n.get("toward", (ax + 1) % 3)) in (ax,):
        raise RecipeError(f"{op}: toward must differ from axis")
    if op == "bend" and float(n.get("length", 1.0)) <= 0:
        raise RecipeError("bend length must be > 0")
    if op == "wave" and float(n.get("wavelength", 1.0)) <= 0:
        raise RecipeError("wave wavelength must be > 0")
    if op == "stretch" and float(n.get("factor", 1.0)) <= 0:
        raise RecipeError("stretch factor must be > 0")
    if op == "lattice":
        c = [int(v) for v in n.get("counts", (2, 2, 2))]
        if len(c) != 3 or not all(2 <= v <= MAX_LATTICE for v in c):
            raise RecipeError(f"lattice counts must be 3 values in 2..{MAX_LATTICE}")
        off = np.asarray(n.get("offsets", np.zeros((int(np.prod(c)), 3))), np.float64)
        if off.shape != (int(np.prod(c)), 3):
            raise RecipeError(f"lattice offsets must be {int(np.prod(c))} points of 3 values")
        lo, hi = np.asarray(n.get("lo"), np.float64), np.asarray(n.get("hi"), np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
            raise RecipeError("lattice needs a box lo < hi")
    if op == "curve":
        pts = np.asarray(n.get("points", ()), np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or len(pts) > 4096:
            raise RecipeError("curve deform needs 2..4096 points of 3 values")
    if op == "noise" and not 1 <= int(n.get("octaves", 3)) <= 6:
        raise RecipeError("noise octaves must be 1..6")
    if op in ("noise", "image") and float(n.get("scale" if op == "noise" else "extent", 1.0)) <= 0:
        raise RecipeError(f"{op}: size must be > 0")


# -- inverse maps: world p -> child point q, and the local stretch (distance divisor) ---------------------------
def inverse(n: dict, p: np.ndarray, child_bounds) -> tuple[np.ndarray, np.ndarray]:
    op = n["op"]
    ax = int(n.get("axis", 2))
    N = len(p)
    if op == "bend":
        to = int(n.get("toward", (ax + 1) % 3))
        k = np.radians(float(n.get("angle", 0.0))) / float(n.get("length", 1.0))
        if abs(k) < 1e-12:
            return p.copy(), np.ones(N)
        R = 1.0 / k  # signed bend radius; the centre of curvature sits at toward = R
        a, t = p[:, ax], p[:, to]
        r = np.hypot(a, R - t)
        theta = np.arctan2(a * np.sign(R), (R - t) * np.sign(R))
        q = p.copy()
        q[:, ax] = theta * R
        q[:, to] = R - np.sign(R) * r
        stretch = np.maximum(abs(R) / np.maximum(r, 1e-12), 1.0)  # along the arc: |R| / r
        return q, stretch
    if op == "twist":
        rate = np.radians(float(n.get("angle", 0.0)))
        if rate == 0.0:
            return p.copy(), np.ones(N)
        u, v = (ax + 1) % 3, (ax + 2) % 3
        ang = -rate * p[:, ax]
        c, s = np.cos(ang), np.sin(ang)
        q = p.copy()
        q[:, u] = c * p[:, u] - s * p[:, v]
        q[:, v] = s * p[:, u] + c * p[:, v]
        rad = np.hypot(p[:, u], p[:, v])
        return q, _shear_norm(abs(rate) * rad)
    if op == "taper":
        t = float(n.get("amount", 0.0))
        if t == 0.0:
            return p.copy(), np.ones(N)
        s = np.maximum(1.0 + t * p[:, ax], 0.05)
        q = p / s[:, None]
        q[:, ax] = p[:, ax]
        rad = np.linalg.norm(np.delete(q, ax, axis=1), axis=1)
        # dq/dp: diag(1/s, 1/s, 1) plus a shear -q_r t / s along the axis column
        return q, np.maximum(_shear_norm(abs(t) * rad / s) * np.maximum(1.0 / s, 1.0), 1.0 / s)
    if op == "stretch":
        f = float(n.get("factor", 1.0))
        sc = np.full(3, 1.0 / np.sqrt(f) if n.get("volume", True) else 1.0)
        sc[ax] = f
        return p / sc, np.full(N, float(np.max(1.0 / sc)))
    if op == "wave":
        to = int(n.get("toward", (ax + 1) % 3))
        A, lam = float(n.get("amplitude", 0.0)), float(n.get("wavelength", 1.0))
        q = p.copy()
        w = 2 * np.pi / lam
        q[:, to] = p[:, to] - A * np.sin(w * p[:, ax] + np.radians(float(n.get("phase", 0.0))))
        return q, _shear_norm(abs(A) * w * np.ones(N))
    if op == "lattice":
        return _lattice_inverse(n, p)
    if op == "curve":
        return _curve_inverse(n, p)
    if op in ("noise", "image"):
        return p.copy(), np.ones(N)  # a displacement: handled after the child is read (see displace())
    raise ValueError(op)


def _shear_norm(c: np.ndarray) -> np.ndarray:
    """Largest singular value of [[1, 0], [c, 1]]."""
    c = np.abs(c)
    return 0.5 * (c + np.sqrt(c * c + 4.0))


def displace(n: dict, p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """noise / image: the distance pushed out by a height (``amplitude`` x height in -1..1 or 0..1) and divided
    by 1 + its slope bound, so it stays a distance bound."""
    A = float(n.get("amplitude", 0.0))
    if A == 0.0:
        return d
    h, slope = _height(n, p)
    return (d - A * h) / (1.0 + abs(A) * slope)


def _height(n: dict, p: np.ndarray) -> tuple[np.ndarray, float]:
    if n["op"] == "noise":
        sc = float(n.get("scale", 0.1))
        octs = int(n.get("octaves", 3))
        seed = int(n.get("seed", 0))
        h = np.zeros(len(p))
        amp, norm, slope = 1.0, 0.0, 0.0
        for o in range(octs):
            f = (2.0**o) / sc
            h += amp * _value_noise(p * f, seed + 17 * o)
            norm += amp
            slope += amp * f * 1.5 * np.sqrt(3.0)  # quintic fade's peak slope 1.875 x <= 0.8 of a unit lattice step
            amp *= 0.5
        return h / norm, slope / norm
    ax = int(n.get("axis", 2))
    img = _pixels(n)
    size = float(n.get("extent", 1.0))
    uv = np.delete(p, ax, axis=1) / size + 0.5
    hgt, wid = img.shape
    x = np.clip(uv[:, 0], 0.0, 1.0) * (wid - 1)
    y = np.clip(uv[:, 1], 0.0, 1.0) * (hgt - 1)
    x0, y0 = np.minimum(x.astype(np.int64), wid - 2), np.minimum(y.astype(np.int64), hgt - 2)
    fx, fy = x - x0, y - y0
    h = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy
         + img[y0 + 1, x0 + 1] * fx * fy)  # fmt: skip
    gx = np.abs(np.diff(img, axis=1)).max() * (wid - 1) / size
    gy = np.abs(np.diff(img, axis=0)).max() * (hgt - 1) / size
    return h, float(np.hypot(gx, gy))


_PIXELS: dict = {}


def _pixels(n: dict) -> np.ndarray:
    if "pixels" in n:
        a = np.asarray(n["pixels"], np.float64)
    else:
        key = str(n["path"])
        if key not in _PIXELS:
            from PIL import Image

            im = Image.open(key).convert("F")
            a = np.asarray(im, np.float64)
            _PIXELS[key] = a / max(float(a.max()), 1e-12)
        a = _PIXELS[key]
    if a.ndim != 2 or min(a.shape) < 2:
        raise ValueError("image heights must be a 2D array of at least 2 x 2")
    return a


def _hash(ix: np.ndarray, seed: int) -> np.ndarray:
    h = (ix[..., 0] * 73856093) ^ (ix[..., 1] * 19349663) ^ (ix[..., 2] * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF) * 2.0 - 1.0


def _value_noise(x: np.ndarray, seed: int) -> np.ndarray:
    i = np.floor(x).astype(np.int64)
    f = x - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(len(x))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (u[:, 0] if dx else 1 - u[:, 0])
                    * (u[:, 1] if dy else 1 - u[:, 1])
                    * (u[:, 2] if dz else 1 - u[:, 2])
                )
                out += w * _hash(i + np.array([dx, dy, dz]), seed)
    return out


# -- lattice (Bezier volume) ----------------------------------------------------------------------------------
def _bern(n: int, t: np.ndarray) -> np.ndarray:
    from math import comb

    t = np.clip(t, 0.0, 1.0)
    return np.stack([comb(n - 1, i) * t**i * (1 - t) ** (n - 1 - i) for i in range(n)], 1)


def _lattice_offset(n: dict, q: np.ndarray) -> np.ndarray:
    c = [int(v) for v in n.get("counts", (2, 2, 2))]
    lo, hi = np.asarray(n["lo"], np.float64), np.asarray(n["hi"], np.float64)
    off = np.asarray(n["offsets"], np.float64).reshape(c[2], c[1], c[0], 3)
    u = (q - lo) / (hi - lo)
    bu, bv, bw = _bern(c[0], u[:, 0]), _bern(c[1], u[:, 1]), _bern(c[2], u[:, 2])
    # one direction after the other: all three in one einsum takes a hundred times as long
    a = (bw @ off.reshape(c[2], -1)).reshape(len(q), c[1], -1)
    a = np.einsum("nj,njx->nx", bv, a).reshape(len(q), c[0], 3)
    return np.einsum("ni,nid->nd", bu, a)


def lattice_slope(n: dict) -> float:
    """Bound on |dD/dq| for the lattice's offset field D (Bezier derivative: (n-1) x control differences)."""
    c = [int(v) for v in n.get("counts", (2, 2, 2))]
    lo, hi = np.asarray(n["lo"], np.float64), np.asarray(n["hi"], np.float64)
    off = np.asarray(n["offsets"], np.float64).reshape(c[2], c[1], c[0], 3)
    g = 0.0
    for axis_arr, ax_q in ((2, 0), (1, 1), (0, 2)):
        d = np.abs(np.diff(off, axis=axis_arr)).max() if off.shape[axis_arr] > 1 else 0.0
        g += ((c[ax_q] - 1) * d / (hi[ax_q] - lo[ax_q])) ** 2
    return float(np.sqrt(g))


def _lattice_inverse(n: dict, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = min(lattice_slope(n), 0.9)
    q = p.copy()
    for _ in range(12 if g > 0.5 else 6):  # fixed point q = p - D(q): converges while |dD| < 1
        q = p - _lattice_offset(n, q)
    return q, np.full(len(p), 1.0 / (1.0 - g))


# -- curve deform ---------------------------------------------------------------------------------------------
def curve_frames(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per segment: unit tangent, parallel-transported normal and binormal, and the arc length at its start."""
    seg = np.diff(pts, axis=0)
    L = np.linalg.norm(seg, axis=1)
    T = seg / np.maximum(L, 1e-12)[:, None]
    Nn = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    Nn[0] = np.cross(ref, T[0])
    Nn[0] /= np.linalg.norm(Nn[0])
    for i in range(1, len(T)):
        v = Nn[i - 1] - (Nn[i - 1] @ T[i]) * T[i]
        nv = np.linalg.norm(v)
        Nn[i] = v / nv if nv > 1e-12 else Nn[i - 1]
    B = np.cross(T, Nn)
    s0 = np.concatenate([[0.0], np.cumsum(L)[:-1]])
    return T, Nn, B, s0


def curve_curvature(pts: np.ndarray) -> float:
    seg = np.diff(pts, axis=0)
    L = np.linalg.norm(seg, axis=1)
    if len(seg) < 2:
        return 0.0
    T = seg / np.maximum(L, 1e-12)[:, None]
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", T[:-1], T[1:]), -1, 1))
    return float(np.max(ang / np.maximum(0.5 * (L[:-1] + L[1:]), 1e-12)))


def _curve_inverse(n: dict, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(n["points"], np.float64)
    ax = int(n.get("axis", 0))
    u, v = (ax + 1) % 3, (ax + 2) % 3
    T, Nn, B, s0 = curve_frames(pts)
    seg = np.diff(pts, axis=0)
    L = np.linalg.norm(seg, axis=1)
    best = np.full(len(p), np.inf)
    q = np.zeros_like(p)
    last = len(seg) - 1
    for i in range(len(seg)):
        rel = p - pts[i]
        t = rel @ T[i]
        lo_t = -np.inf if i == 0 else 0.0  # the ends run on straight past the curve
        hi_t = np.inf if i == last else L[i]
        tc = np.clip(t, lo_t, hi_t)
        off = rel - tc[:, None] * T[i]
        d2 = np.einsum("ij,ij->i", off, off)
        m = d2 < best
        best[m] = d2[m]
        q[m, ax] = s0[i] + tc[m]
        q[m, u] = off[m] @ Nn[i]
        q[m, v] = off[m] @ B[i]
    k = curve_curvature(pts)  # the inner side of a bend squeezes by 1 / (1 - k x distance from the curve)
    return q, 1.0 / np.maximum(1.0 - k * np.sqrt(best), 0.1)


# -- forward maps (for bounds) --------------------------------------------------------------------------------
def forward(n: dict, q: np.ndarray) -> np.ndarray:
    op = n["op"]
    ax = int(n.get("axis", 2))
    if op == "bend":
        to = int(n.get("toward", (ax + 1) % 3))
        k = np.radians(float(n.get("angle", 0.0))) / float(n.get("length", 1.0))
        if abs(k) < 1e-12:
            return q.copy()
        R = 1.0 / k
        th = q[:, ax] / R
        r = R - q[:, to]
        p = q.copy()
        p[:, ax] = r * np.sin(th)
        p[:, to] = R - r * np.cos(th)
        return p
    if op == "twist":
        rate = np.radians(float(n.get("angle", 0.0)))
        u, v = (ax + 1) % 3, (ax + 2) % 3
        ang = rate * q[:, ax]
        c, s = np.cos(ang), np.sin(ang)
        p = q.copy()
        p[:, u] = c * q[:, u] - s * q[:, v]
        p[:, v] = s * q[:, u] + c * q[:, v]
        return p
    if op == "taper":
        s = np.maximum(1.0 + float(n.get("amount", 0.0)) * q[:, ax], 0.05)
        p = q * s[:, None]
        p[:, ax] = q[:, ax]
        return p
    if op == "stretch":
        f = float(n.get("factor", 1.0))
        sc = np.full(3, 1.0 / np.sqrt(f) if n.get("volume", True) else 1.0)
        sc[ax] = f
        return q * sc
    if op == "wave":
        to = int(n.get("toward", (ax + 1) % 3))
        A, lam = float(n.get("amplitude", 0.0)), float(n.get("wavelength", 1.0))
        p = q.copy()
        p[:, to] = q[:, to] + A * np.sin(2 * np.pi / lam * q[:, ax] + np.radians(float(n.get("phase", 0.0))))
        return p
    if op == "lattice":
        return q + _lattice_offset(n, q)
    if op == "curve":
        pts = np.asarray(n["points"], np.float64)
        T, Nn, B, s0 = curve_frames(pts)
        u, v = (int(n.get("axis", 0)) + 1) % 3, (int(n.get("axis", 0)) + 2) % 3
        s = q[:, int(n.get("axis", 0))]
        i = np.clip(np.searchsorted(s0, s, side="right") - 1, 0, len(T) - 1)
        return pts[i] + (s - s0[i])[:, None] * T[i] + q[:, u : u + 1] * Nn[i] + q[:, v : v + 1] * B[i]
    return q.copy()


def bounds(n: dict, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conservative bounds of the deformed child: its box's sampled surface mapped forward, padded."""
    if n["op"] in ("noise", "image"):
        a = abs(float(n.get("amplitude", 0.0)))
        return lo - a, hi + a
    g = np.linspace(0.0, 1.0, 17)
    pts = []
    for ax in range(3):
        for side in (0.0, 1.0):
            uu, vv = np.meshgrid(g, g, indexing="ij")
            f = np.zeros((uu.size, 3))
            f[:, ax] = side
            f[:, (ax + 1) % 3] = uu.ravel()
            f[:, (ax + 2) % 3] = vv.ravel()
            pts.append(lo + f * (hi - lo))
    w = forward(n, np.concatenate(pts))
    pad = 0.05 * float(np.max(hi - lo)) / 16 * 4  # the sampled faces miss at most a sag between samples
    if n["op"] == "lattice":
        pad += float(np.abs(np.asarray(n["offsets"], np.float64)).max())
    return w.min(0) - pad, w.max(0) + pad
