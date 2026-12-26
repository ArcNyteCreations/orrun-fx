# SPDX-License-Identifier: GPL-3.0-or-later
"""Signed distance primitives and operations, vectorised over points with numpy.

Every function takes points ``p`` of shape (N, 3) in metres and returns distances (N,):
negative inside, positive outside. Primitives are exact distances. Hard booleans keep the
zero set exact but interior distances become lower bounds, as in every SDF modeller.

Blend formulas follow the public-domain conventions of Inigo Quilez's articles and the
hg_sdf library (MIT): smooth = polynomial smin, round = quarter-circle fillet,
chamfer = 45 degree bevel, groove = a channel cut along another surface.
"""

from __future__ import annotations

import numpy as np

SQRT_HALF = np.sqrt(0.5)


def _len(v: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...i,...i->...", v, v))


# ---------------------------------------------------------------- primitives (local frame)


def box(p: np.ndarray, size, round_: float = 0.0, flat: bool = False) -> np.ndarray:
    """Box centred at the origin with full edge lengths ``size``; ``round_`` rounds every edge, or bevels it flat that
    far back along both faces (``flat``)."""
    half = 0.5 * np.asarray(size, np.float64)
    r = min(float(round_), float(half.min()))
    if flat:
        x, y, z = (np.abs(p) - half).T
        cut = (np.maximum(np.maximum(x + y, y + z), x + z) + r) * SQRT_HALF
        return np.maximum(np.maximum(np.maximum(x, y), z), cut) if r > 0 else box(p, size)
    q = np.abs(p) - (half - r)
    return _len(np.maximum(q, 0.0)) + np.minimum(q.max(axis=1), 0.0) - r


def sphere(p: np.ndarray, radius: float) -> np.ndarray:
    return _len(p) - radius


def cylinder(p: np.ndarray, radius: float, height: float, round_: float = 0.0, flat: bool = False) -> np.ndarray:
    """Capped cylinder along local z, centred at the origin; ``round_`` rounds both rims, or bevels them (``flat``)."""
    r = min(float(round_), radius, 0.5 * height)
    if flat and r > 0:
        a, b = _len(p[:, :2]) - radius, np.abs(p[:, 2]) - 0.5 * height
        return np.maximum(np.maximum(a, b), (a + b + r) * SQRT_HALF)
    d = np.stack([_len(p[:, :2]) - (radius - r), np.abs(p[:, 2]) - (0.5 * height - r)], 1)
    return np.minimum(d.max(axis=1), 0.0) + _len(np.maximum(d, 0.0)) - r


def torus(p: np.ndarray, major: float, minor: float) -> np.ndarray:
    """Ring in the local xy plane around z."""
    q = np.stack([_len(p[:, :2]) - major, p[:, 2]], 1)
    return _len(q) - minor


def capsule(p: np.ndarray, a, b, radius: float) -> np.ndarray:
    a = np.asarray(a, np.float64)
    ba = np.asarray(b, np.float64) - a
    pa = p - a
    h = np.clip((pa @ ba) / max(ba @ ba, 1e-18), 0.0, 1.0)
    return _len(pa - h[:, None] * ba) - radius


def cone(p: np.ndarray, radius1: float, radius2: float, height: float) -> np.ndarray:
    """Capped cone along local z from radius1 at z=-h/2 to radius2 at z=+h/2 (exact, after Quilez)."""
    h = 0.5 * height
    q = np.stack([_len(p[:, :2]), p[:, 2]], 1)
    k1 = np.array([radius2, h])
    k2 = np.array([radius2 - radius1, 2.0 * h])
    ca = np.stack([q[:, 0] - np.minimum(q[:, 0], np.where(q[:, 1] < 0, radius1, radius2)), np.abs(q[:, 1]) - h], 1)
    t = np.clip(((k1 - q) @ k2) / (k2 @ k2), 0.0, 1.0)
    cb = q - k1 + t[:, None] * k2
    s = np.where((cb[:, 0] < 0) & (ca[:, 1] < 0), -1.0, 1.0)
    return s * np.sqrt(np.minimum(np.einsum("ij,ij->i", ca, ca), np.einsum("ij,ij->i", cb, cb)))


def polygon2d(q: np.ndarray, verts) -> np.ndarray:
    """Exact signed distance to a closed 2D polygon (any winding, may be concave). q: (N, 2)."""
    v = np.asarray(verts, np.float64)
    d = np.einsum("ij,ij->i", q - v[0], q - v[0])
    s = np.ones(len(q))
    n = len(v)
    for i in range(n):
        a, b = v[i], v[i - 1]
        e = b - a
        w = q - a
        t = np.clip((w @ e) / (e @ e), 0.0, 1.0)
        bb = w - t[:, None] * e
        d = np.minimum(d, np.einsum("ij,ij->i", bb, bb))
        c1 = q[:, 1] >= a[1]
        c2 = q[:, 1] < b[1]
        c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def extrude(p: np.ndarray, d2: np.ndarray, depth: float, round_: float = 0.0) -> np.ndarray:
    """Extrude a 2D distance (already evaluated on p.xy) along local z, centred, with rounded caps."""
    r = float(round_)
    w = np.stack([d2 + r, np.abs(p[:, 2]) - (0.5 * depth - r)], 1)
    return np.minimum(w.max(axis=1), 0.0) + _len(np.maximum(w, 0.0)) - r


def revolve(p: np.ndarray, verts) -> np.ndarray:
    """Revolve a 2D profile given in (radius, z) around local z."""
    q = np.stack([_len(p[:, :2]), p[:, 2]], 1)
    return polygon2d(q, verts)


def polyline(p: np.ndarray, verts, radius: float, closed: bool = False, chunk: int = 64) -> np.ndarray:
    """A tube of ``radius`` around a 3D polyline (exact: distance to the nearest segment minus the radius)."""
    v = np.asarray(verts, np.float64)
    if closed:
        v = np.concatenate([v, v[:1]])
    a, b = v[:-1], v[1:]
    ab = b - a
    ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30)
    best = np.full(len(p), np.inf)
    for s in range(0, len(a), chunk):  # segments in chunks keep memory at (points x chunk)
        pa = p[:, None, :] - a[None, s : s + chunk]
        h = np.clip(np.einsum("nsk,sk->ns", pa, ab[s : s + chunk]) / ll[None, s : s + chunk], 0.0, 1.0)
        d = _len(pa - h[..., None] * ab[None, s : s + chunk])
        best = np.minimum(best, d.min(axis=1))
    return best - radius


def lattice(p: np.ndarray, pattern: str, cell: float, thickness: float) -> np.ndarray:
    """An endless lattice of walls (gyroid, Schwarz P) or struts (cubic) with period ``cell`` and wall or strut
    thickness ``thickness``. The minimal surfaces are scaled to stay close to a true distance (within 25%)."""
    if pattern == "cubic":  # struts along x, y and z through the cell corners: exact distance
        q = np.abs(np.mod(p + 0.5 * cell, cell) - 0.5 * cell)
        dx = np.hypot(q[:, 1], q[:, 2])
        dy = np.hypot(q[:, 0], q[:, 2])
        dz = np.hypot(q[:, 0], q[:, 1])
        return np.minimum(np.minimum(dx, dy), dz) - 0.5 * thickness
    k = 2.0 * np.pi / cell
    x, y, z = (p * k).T
    if pattern == "gyroid":
        g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        slope = 1.5  # typical gradient length of the gyroid function on its zero set
    elif pattern == "schwarz_p":
        g = np.cos(x) + np.cos(y) + np.cos(z)
        slope = 1.6
    else:
        raise ValueError(f"unknown lattice {pattern!r}")
    return np.abs(g) / (slope * k) - 0.5 * thickness


# ---------------------------------------------------------------- booleans with seam treatments


BLENDS = ("sharp", "smooth", "round", "chamfer", "columns", "stairs", "pipe", "engrave", "groove", "tongue")
"""Seam treatments of a boolean (hg_sdf's combine operators, as in SDF Modeler and ForgedThoughts): columns and
stairs follow the boolean (union, intersect, subtract) with ``steps`` columns or steps across the radius; pipe puts a
tube of the radius along the seam (union) or cuts a round channel along it (intersect, subtract); engrave, groove
and tongue use B's surface only as a guide line on A: a V cut, a square channel, or a raised tongue."""


def _mod(x, m):
    return x - m * np.floor(x / m)


def _union_stairs(a, b, r, n):
    s = r / n
    u = b - r
    return np.minimum(np.minimum(a, b), 0.5 * (u + a + np.abs(_mod(u - a + s, 2 * s) - s)))


def _union_columns(a, b, r, n):
    if n < 2:
        return _union_stairs(a, b, r, 1)
    cr = r * np.sqrt(2.0) / ((n - 1) * 2 + np.sqrt(2.0))
    px = (a + b) * SQRT_HALF - np.sqrt(2.0) / 2 * r + cr * np.sqrt(2.0)
    py = (b - a) * SQRT_HALF + (cr if n % 2 == 1 else 0.0)
    py = _mod(py + cr, 2 * cr) - cr
    col = np.minimum(np.hypot(px, py) - cr, px) * SQRT_HALF  # scaled: 1-Lipschitz
    # hg_sdf switches to min(a, b) outside a, b < r (a jump); clamping by max(a, b) - r keeps it continuous
    return np.minimum(np.minimum(a, b), np.maximum(col, np.maximum(a, b) - r))


def _diff_columns(a, b, r, n):
    """a minus b with columns (hg_sdf fOpDifferenceColumns)."""
    if n < 2:
        return -_union_stairs(-a, b, r, 1)
    a = -a
    cr = r * np.sqrt(2.0) / ((n - 1) * 2 + np.sqrt(2.0))
    px = (a + b) * SQRT_HALF - np.sqrt(2.0) / 2 * r - cr * np.sqrt(2.0) / 2
    py = (b - a) * SQRT_HALF + cr + (cr if n % 2 == 1 else 0.0)
    py = _mod(py + cr, 2 * cr) - cr
    col = np.maximum(-np.hypot(px, py) + cr, px) * SQRT_HALF
    return -np.minimum(np.minimum(a, b), np.maximum(col, np.maximum(a, b) - r))


def _guide(a, b, blend, r):
    """The guide-line seams (B's surface marks A, B itself is not added or cut)."""
    if blend == "engrave":
        return np.maximum(a, (a + r - np.abs(b)) * 0.5)  # 0.5, not hg_sdf's sqrt(1/2): stays 1-Lipschitz
    if blend == "groove":
        return np.maximum(a, np.minimum(a + r, r - np.abs(b)))
    return np.minimum(a, np.maximum(a - r, np.abs(b) - r))  # tongue


def union(a, b, blend: str = "sharp", r: float = 0.0, steps: int = 4):
    if blend == "sharp" or r <= 0:
        return np.minimum(a, b)
    if blend == "smooth":
        h = np.maximum(r - np.abs(a - b), 0.0) / r
        return np.minimum(a, b) - h * h * r * 0.25
    if blend == "round":
        u = np.stack([np.maximum(r - a, 0.0), np.maximum(r - b, 0.0)], 1)
        return np.maximum(r, np.minimum(a, b)) - _len(u)
    if blend == "chamfer":
        return np.minimum(np.minimum(a, b), (a - r + b) * SQRT_HALF)
    if blend == "columns":
        return _union_columns(a, b, r, int(steps))
    if blend == "stairs":
        return _union_stairs(a, b, r, max(int(steps), 1))
    if blend == "pipe":
        return np.minimum(np.minimum(a, b), np.hypot(a, b) - r)
    if blend in ("engrave", "groove", "tongue"):
        return _guide(a, b, blend, r)
    raise ValueError(f"unknown blend {blend!r}")


def intersect(a, b, blend: str = "sharp", r: float = 0.0, steps: int = 4):
    if blend == "sharp" or r <= 0:
        return np.maximum(a, b)
    if blend == "smooth":
        h = np.maximum(r - np.abs(a - b), 0.0) / r
        return np.maximum(a, b) + h * h * r * 0.25
    if blend == "round":
        u = np.stack([np.maximum(r + a, 0.0), np.maximum(r + b, 0.0)], 1)
        return np.minimum(-r, np.maximum(a, b)) + _len(u)
    if blend == "chamfer":
        return np.maximum(np.maximum(a, b), (a + r + b) * SQRT_HALF)
    if blend == "columns":
        return _diff_columns(a, -b, r, int(steps))
    if blend == "stairs":
        return -_union_stairs(-a, -b, r, max(int(steps), 1))
    if blend == "pipe":
        return np.maximum(np.maximum(a, b), r - np.hypot(a, b))
    if blend in ("engrave", "groove", "tongue"):
        return _guide(a, b, blend, r)
    raise ValueError(f"unknown blend {blend!r}")


def subtract(a, b, blend: str = "sharp", r: float = 0.0, steps: int = 4):
    """a minus b (b is the cutter)."""
    return intersect(a, -b, blend, r, steps)


def groove(a, b, depth: float, width: float):
    """Cut a channel of ``depth`` and half-width ``width`` into a, centred on b's surface."""
    return np.maximum(a, np.minimum(a + depth, width - np.abs(b)))


# ---------------------------------------------------------------- transforms


def rotation_matrix(deg_xyz) -> np.ndarray:
    """Rotation from Euler angles in degrees, applied X then Y then Z (extrinsic)."""
    x, y, z = np.radians(np.asarray(deg_xyz, np.float64))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx
