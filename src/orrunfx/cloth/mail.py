# SPDX-License-Identifier: GPL-3.0-or-later
"""Chainmail: how linked rings can lie, and a ring for every place on a mail panel.

European 4-in-1 mail: rings in rows, each passing through two rings of the row above and two of the row below. The rings of a
row all lean the same way along it, the next row the other way, and that lean is what lets mail give: standing up, the rings
of a row slide over each other and the row closes; lying down, it opens. Across the rows the links are pulled straight almost
at once and lock.

``states`` works this out from the rings alone (circles of wire that may touch and must stay linked), in units of the wire's
thickness: which spacing along a row (``px``) goes with which spacing between rows (``py``) and which lean. From it come

* the sheet the solver moves (materials "mail", "mail_light"): how far it opens past the way it was cut,
* the lean of every drawn ring on a stretched or gathered piece (``rings``).

A panel's u (weft) runs along the rows, so rows go round the body, as on a real shirt. Rings are drawn as copies of one ring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

INNER, WIRE = 0.008, 0.0015  # an ordinary mail ring: 8 mm inside, 1.5 mm wire [m]
SLIMMEST, WIDEST = 4.0, 12.0  # inner diameter over wire: tighter rings can't take four others, wider ones hardly hold a shape
REST = 0.55  # where mail is cut: this far from closed to open along the rows,
HANGS = 0.8  # and this far from slack to pulled straight across them, as it hangs
STEEL = 7850.0
ROUND = 0.75  # how far a ring moves from its flat triangle towards the curve through its points (Phong tessellation)


@dataclass(frozen=True)
class Weave:
    """What 4-in-1 mail of one ring shape can do. Lengths in wire thicknesses."""

    px: np.ndarray  # spacing along the row, closed to open
    lo: np.ndarray  # closest rows at that spacing
    hi: np.ndarray  # furthest rows
    lean: np.ndarray  # the ring's tilt out of the sheet that leaves most room [rad]
    radius: float  # of the wire's centre line
    rest: tuple[float, float]  # (px, py) mail is cut at

    @property
    def opens(self) -> tuple[float, float]:
        """How far it opens past its cut size, along the rows and across them."""
        return float(self.px[-1] / self.rest[0]), float(self.hi.max() / self.rest[1])

    @property
    def closes(self) -> float:
        """How narrow a row gets, as a share of its cut size."""
        return float(self.px[0] / self.rest[0])


def _to_circle(p: np.ndarray, n: np.ndarray, r: float) -> np.ndarray:
    """Distance of points to a circle round the origin with normal ``n``."""
    h = p @ n
    return np.hypot(h, np.linalg.norm(p - h[..., None] * n, axis=-1) - r)


def _through(p: np.ndarray, n: np.ndarray, r: float) -> np.ndarray:
    """Whether closed curves (..., k, 3) pass through the disc inside that circle: an odd number of crossings is a link."""
    h = p @ n
    p1, h1 = np.roll(p, -1, axis=-2), np.roll(h, -1, axis=-1)
    cut = h * h1 < 0
    w = np.where(cut, h / np.where(cut, h - h1, 1.0), 0.0)
    at = np.linalg.norm(p + (p1 - p) * w[..., None], axis=-1)
    return ((cut & (at < r)).sum(axis=-1) % 2) == 1


def _circle(n: np.ndarray, r: float, k: int) -> np.ndarray:
    a = np.linspace(0.0, 2 * math.pi, k, endpoint=False)
    v = np.array([0.0, 1.0, 0.0])
    return r * (np.cos(a)[:, None] * np.cross(v, n) + np.sin(a)[:, None] * v)


@lru_cache(maxsize=16)
def states(ratio: float = INNER / WIRE, step: float = 0.125) -> Weave:
    """Every way 4-in-1 mail can lie flat, for rings of ``ratio`` = inner diameter / wire."""
    if not SLIMMEST <= ratio <= WIDEST:
        raise ValueError(f"a mail ring's inside must be {SLIMMEST:g} to {WIDEST:g} times its wire, not {ratio:.1f}")
    r = 0.5 * (ratio + 1.0)
    px, py = np.arange(0.8, 2 * r + 1.0, step), np.arange(0.5 * r, 2 * r, step)
    X, Y = np.meshgrid(px, py, indexing="ij")
    room = np.full((len(px), len(py)), -1.0)
    lean = np.zeros_like(room)
    for t in np.radians(np.arange(12.0, 78.0, 3.0)):
        n, m = np.array([math.sin(t), 0.0, math.cos(t)]), np.array([-math.sin(t), 0.0, math.cos(t)])
        a, b = _circle(n, r, 60), _circle(m, r, 60)
        row = _to_circle(a + px[:, None, None] * np.array([1.0, 0, 0]), n, r).min(-1)  # the next ring of its own row
        ok = row >= 1.0
        if not ok.any():
            continue
        gap = np.repeat(row[:, None], len(py), 1)
        two = _to_circle(a + py[:, None, None] * np.array([0, 2.0, 0]), n, r).min(-1)  # two rows on
        gap = np.minimum(gap, two)
        for sx in (0.5, -0.5, 1.5, -1.5):  # its links up (the ones down mirror them), then the rings beside those
            i, j = np.nonzero(gap >= 1.0)
            p = b + np.stack([sx * X[i, j], Y[i, j], np.zeros(len(i))], -1)[:, None, :]
            g = np.minimum(gap[i, j], _to_circle(p, n, r).min(-1))
            if abs(sx) < 1.0:
                g[~_through(p, n, r)] = -1.0
            gap[i, j] = g
        better = gap > room
        room[better], lean[better] = gap[better], t
    free = room >= 1.0
    keep = np.flatnonzero(free.any(1))
    if not len(keep):
        raise ValueError(f"rings of inside / wire {ratio:.1f} do not link four at a time")
    keep = np.arange(keep[0], keep[-1] + 1)[free[keep[0]:keep[-1] + 1].any(1)]
    lo = np.array([py[free[i]].min() for i in keep])
    hi = np.array([py[free[i]].max() for i in keep])
    i0 = keep[int(round(REST * (len(keep) - 1)))]
    pulled = py[free[i0]]
    j0 = int(np.searchsorted(py, pulled.min() + HANGS * (pulled.max() - pulled.min()) - 1e-9))  # its rows nearly pulled straight
    ln = np.array([lean[i, int(np.argmax(np.where(free[i], room[i], -1.0)))] for i in keep])
    return Weave(px[keep], lo, hi, ln, r, (float(px[i0]), float(py[j0])))


def weight(inner: float = INNER, wire: float = WIRE, density: float = STEEL) -> float:
    """Kilograms per square metre of mail as it is cut."""
    w = states(round(inner / wire, 3))
    ring = 2 * math.pi * w.radius * math.pi / 4 * wire**3 * density
    return ring / (w.rest[0] * w.rest[1] * wire**2)


def ring(inner: float = INNER, wire: float = WIRE, around: int = 20, sides: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """One ring round the z axis: (points, triangles)."""
    r, a = 0.5 * (inner + wire), np.linspace(0, 2 * math.pi, around, endpoint=False)
    b = np.linspace(0, 2 * math.pi, sides, endpoint=False) + math.pi / sides
    c = r + 0.5 * wire * np.cos(b)[None]
    p = np.stack([c * np.cos(a)[:, None], c * np.sin(a)[:, None], np.broadcast_to(0.5 * wire * np.sin(b), (around, sides))], -1)
    i, j = np.meshgrid(np.arange(around), np.arange(sides), indexing="ij")
    q = lambda di, dj: ((i + di) % around) * sides + (j + dj) % sides  # noqa: E731
    t = np.concatenate([np.stack([q(0, 0), q(1, 0), q(1, 1)], -1).reshape(-1, 3), np.stack([q(0, 0), q(1, 1), q(0, 1)], -1).reshape(-1, 3)])
    return p.reshape(-1, 3), t


@dataclass(frozen=True)
class Places:
    """Where a panel's rings sit in its pattern: found once, then carried by the cloth."""

    tri: np.ndarray  # (R,) triangle each ring lies on
    w: np.ndarray  # (R, 3) where in it
    side: np.ndarray  # (R,) +1 or -1: which way its row leans


def places(rest: np.ndarray, tris: np.ndarray, inner: float = INNER, wire: float = WIRE, margin: float = 0.0) -> Places:
    """Rings for one panel (``rest`` = pattern coordinates of all points, ``tris`` = the panel's triangles). Rows count from the
    pattern's own origin, so pieces cut from one sheet line up. ``margin``: keep this far inside the panel's cut edge."""
    from .trimmings import _find

    s = states(round(inner / wire, 3))
    du, dv = s.rest[0] * wire, s.rest[1] * wire
    q = rest[tris]
    lo, hi = q.min((0, 1)), q.max((0, 1))
    rows = np.arange(math.ceil(lo[1] / dv), math.floor(hi[1] / dv) + 1)
    pts, side = [], []
    for k in rows:
        half = 0.5 * (k % 2)
        c = np.arange(math.ceil(lo[0] / du - half), math.floor(hi[0] / du - half) + 1)
        pts.append(np.column_stack([(c + half) * du, np.full(len(c), k * dv)]))
        side.append(np.full(len(c), 1.0 if k % 2 == 0 else -1.0))
    if not pts:
        return Places(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0))
    p, side = np.concatenate(pts), np.concatenate(side)
    tri, w, inside = _find(p, rest, tris)
    return Places(tri[inside], w[inside], side[inside])


def rings(pl: Places, x: np.ndarray, tris: np.ndarray, rest: np.ndarray, normals: np.ndarray, inner: float = INNER,
          wire: float = WIRE) -> np.ndarray:  # fmt: skip
    """A 3 x 4 matrix for every ring on the cloth ``x`` with its ``normals``: rings keep their size, and lean as far as the mail
    is open there. They ride the curve through the points, not the flat triangles, and how the cloth lies runs smoothly from
    one triangle to the next, or neighbours would jump into each other."""
    s = states(round(inner / wire, 3))
    e = np.stack([x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]], -1)
    d = np.stack([rest[tris[:, 1]] - rest[tris[:, 0]], rest[tris[:, 2]] - rest[tris[:, 0]]], -1)
    size = np.abs(np.linalg.det(d))
    ok = size > 1e-14
    lie = np.zeros((len(tris), 3, 2))  # how the pattern's u and v lie on the cloth
    lie[ok] = e[ok] @ np.linalg.inv(d[ok])
    at = np.zeros((len(x), 3, 2))
    share = np.zeros(len(x))
    for k in range(3):
        np.add.at(at, tris[:, k], lie * size[:, None, None])
        np.add.at(share, tris[:, k], size)
    at /= np.maximum(share, 1e-30)[:, None, None]
    t = tris[pl.tri]
    c = np.einsum("rk,rkd->rd", pl.w, x[t])
    nt = normals[t]
    off = np.einsum("rkd,rkd->rk", c[:, None] - x[t], nt)
    c = c - ROUND * np.einsum("rk,rk,rkd->rd", pl.w, off, nt)
    f = np.einsum("rk,rkdc->rdc", pl.w, at[t])
    n = np.einsum("rk,rkd->rd", pl.w, nt)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    a = f[..., 0] - np.einsum("rd,rd->r", f[..., 0], n)[:, None] * n
    wide = np.linalg.norm(a, axis=1)
    a /= np.maximum(wide, 1e-12)[:, None]
    lean = np.interp(wide * s.rest[0], s.px, s.lean) * pl.side
    z = np.cos(lean)[:, None] * n + np.sin(lean)[:, None] * a
    b = np.cross(n, a)
    return np.stack([np.cross(b, z), b, z, c], -1)
