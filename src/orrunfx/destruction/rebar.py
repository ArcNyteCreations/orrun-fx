# SPDX-License-Identifier: GPL-3.0-or-later
"""Steel bars inside a breakable (Breakable.rebar; docs/DESTRUCTION.md): a grid of them in the middle of its thickness.

Where a bar passes from one piece into the next it is a bond that holds with the steel's strength, bends and stretches
once that is reached, and snaps when it has been drawn out as far as steel goes (rigid/bonds.py ``give``). So chunks hang
from a broken wall on bent bars. Bars are drawn through the pieces they are cast in."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bonds import KIND_GLUE, Bond

YIELD = 5.0e8  # Pa, B500 reinforcing steel
YOUNGS = 2.0e11
STRETCH = 0.12  # it draws out by this share before it snaps, over
LOOSE = 12.0  # diameters of bar that have come free of the concrete each side of a crack
TURN = 2.0  # radians it bends in all before it snaps
COVER = 1.5  # diameters between a bar's end and the surface
GROUP = "rebar:"


@dataclass
class Bar:
    start: np.ndarray
    end: np.ndarray
    radius: float


def bars(vertices: np.ndarray, spacing: float, size: float) -> list[Bar]:
    """The grid for a solid with these corners: bars ``spacing`` apart along its two long ways, one layer on the other."""
    from .fracture import _plate_frame

    if spacing <= 0:
        return []
    c, *axes = _plate_frame(vertices)
    e = np.array(axes, float)
    r = (vertices - c) @ e.T
    lo, hi = r.min(0), r.max(0)
    order = np.argsort(-(hi - lo))  # long, across, thick
    a, b, t = (int(k) for k in order)
    out = []
    for run, over, layer in ((a, b, -0.5), (b, a, 0.5)):
        room = hi[over] - lo[over]
        n = max(1, int(np.floor(room / spacing)))
        for k in range(n):
            p = np.zeros(3)
            p[over] = lo[over] + room / n * (k + 0.5)
            p[t] = 0.5 * (lo[t] + hi[t]) + layer * size
            q = p.copy()
            p[run], q[run] = lo[run] + COVER * size, hi[run] - COVER * size
            out.append(Bar(c + p @ e, c + q @ e, 0.5 * size))
    return out


@dataclass
class Cast:
    """A bar in its pieces: ``body`` and ``at`` (rest place) of each point along it, ``link`` the bond between each point
    and the one before it (-1: the same piece)."""

    radius: float
    body: list[int]
    at: list[np.ndarray]
    link: list[int]


def _through(p, start, way, length) -> tuple[float, float]:
    """The stretch of a line inside a piece's hull (first > second: none)."""
    from ..coupling.interfaces import hull_planes

    pl = np.asarray(hull_planes(p.hull_vertices), float)
    n, d = pl[:, :3], pl[:, 3]
    s = n @ (start - p.centre)
    v = n @ way
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (d - s) / v
    lo = max(0.0, float(t[v < -1e-9].max(initial=0.0)))
    hi = min(length, float(t[v > 1e-9].min(initial=length)))
    return (lo, hi) if not ((np.abs(v) <= 1e-9) & (s > d)).any() else (1.0, 0.0)


def cast(br, fr, vertices: np.ndarray, first_body: int, first_bond: int) -> tuple[list[Cast], list[Bond]]:
    """The bars of a breakable in its pieces, and the bonds they make."""
    out, bonds = [], []
    size = (fr.volume / max(len(fr.pieces), 1)) ** (1 / 3)
    for bar in bars(vertices, float(br.rebar), float(br.rebar_size)):
        way = bar.end - bar.start
        length = float(np.linalg.norm(way))
        way = way / length
        runs = sorted((*_through(p, bar.start, way, length), p.index) for p in fr.pieces)
        runs = [r for r in runs if r[1] - r[0] > 0.5 * br.rebar_size]
        c = Cast(bar.radius, [], [], [])
        area, d = np.pi * bar.radius**2, 2 * bar.radius
        give = STRETCH * LOOSE * d
        for k, (t0, t1, i) in enumerate(runs):
            link = -1
            if k:
                at = bar.start + way * 0.5 * (runs[k - 1][1] + t0)
                link = first_bond + len(bonds)
                bonds.append(Bond(first_body + runs[k - 1][2], first_body + i, at, way, tension=YIELD * area, compression=YIELD * area,
                                  shear=0.6 * YIELD * area, torque=YIELD * d**3 / 6.0, kind=KIND_GLUE, group=GROUP + br.name,
                                  material_stiffness=YOUNGS * area / size, give=give, lever=give / TURN))
            inset = 0.12 * (t1 - t0)
            for t in (t0 + inset, 0.5 * (t0 + t1), t1 - inset):
                c.body.append(first_body + i)
                c.at.append(bar.start + way * t)
                c.link.append(link)
                link = -1
        if c.body:
            out.append(c)
    return out, bonds


def tube(points: np.ndarray, radius: float, sides: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """A round bar through ``points`` (smoothed), as a closed mesh."""
    p = np.asarray(points, float)
    if len(p) > 2:
        from .fissure import curve

        p = curve(p, max(2.5 * radius, float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) / 400))
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    u = np.cross(t[0], np.eye(3)[int(np.argmin(np.abs(t[0])))])
    rings = []
    a = 2 * np.pi * np.arange(sides) / sides
    for q, d in zip(p, t, strict=True):
        u = u - d * (u @ d)
        u /= max(float(np.linalg.norm(u)), 1e-12)
        rings.append(q + radius * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(d, u)))
    v = np.concatenate([*rings, p[:1], p[-1:]])
    n, k = len(p), np.arange(sides)
    j = (k + 1) % sides
    f = [np.concatenate([np.stack([i * sides + k, i * sides + j, (i + 1) * sides + j], 1),
                         np.stack([i * sides + k, (i + 1) * sides + j, (i + 1) * sides + k], 1)]) for i in range(n - 1)]
    f += [np.stack([np.full(sides, n * sides), j, k], 1), np.stack([np.full(sides, n * sides + 1), (n - 1) * sides + k, (n - 1) * sides + j], 1)]
    return v, np.concatenate(f)
