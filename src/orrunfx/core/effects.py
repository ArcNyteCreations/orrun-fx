# SPDX-License-Identifier: GPL-3.0-or-later
"""What a geometry holds that glows, bends light or shows another place, and how renders read it (docs/EFFECTS.md).

Effects travel on ``geometry`` wires as ordinary geometry, so Transform, Merge, copies and simulation zones work on them:

- loose points and open polylines are drawn round: point attributes ``pscale`` (radius, m), ``Cd`` (colour), ``glow``
  (light given, RGB radiance) and ``v`` (m/s, for motion blur);
- polygons whose prim attribute ``effect`` holds settings (JSON with a ``kind``) are not surfaces but what the kind says:
  ``energy`` (a see-through sheet that adds light; point attribute ``energy`` scales it), ``black_hole`` (the ring gives
  the place, the horizon's radius and the disk's axis), ``portal`` (two rings with one ``id``, ``end`` 0 and 1), ``stars``;
- gas voxels (core/gas_nodes.py) with detail attribute ``gas_glow`` (JSON) give light of any colour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .geometry import Geometry

EFFECT = "effect"
KINDS = ("energy", "black_hole", "portal", "stars")
RING = 48  # corners of the rings that carry a black hole or a portal
FINE = 0.002  # a point or curve with no pscale is drawn this wide, as a share of the geometry's size


def carried(geo, others) -> bool:
    """Whether one of ``others`` holds the very points of ``geo``: a displayed node whose geometry goes on into an
    Effect Output (a tube and the energy surface made of it) is drawn once, as what it became."""
    n = geo.count("point")
    if not n:
        return False
    some = np.asarray(geo.P)[np.unique(np.linspace(0, n - 1, 64).astype(np.int64))]
    for g in others:
        if g is geo:
            return True
        if g.count("point") < n or g.count("prim") < geo.count("prim"):
            continue
        P = np.asarray(g.P)
        if all((P == q).all(1).any() for q in some):
            return True
    return False


def ring(centre, direction, radius: float, turn: float = 0.0, up=(0.0, 0.0, 1.0), n: int = RING) -> np.ndarray:
    """(n, 3) corners of a circle whose normal is ``direction``; the first lies ``turn`` degrees from its level axis."""
    d = np.asarray(direction, np.float64)
    if not np.linalg.norm(d) > 1e-9:
        raise ValueError("the direction can't be zero")
    d = d / np.linalg.norm(d)
    u = np.asarray(up, np.float64)
    if np.linalg.norm(np.cross(u, d)) < 1e-6:
        u = np.array([0.0, 1.0, 0.0])
    x = np.cross(u, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    a = np.deg2rad(turn) + 2.0 * np.pi * np.arange(n) / n
    return np.asarray(centre, np.float64) + radius * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)


def ring_frame(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(centre, first corner's direction, normal, radius) of a ring as it lies now, however it was moved."""
    P = np.asarray(P, np.float64)
    c = P.mean(0)
    q = P - c
    n = np.cross(q, np.roll(q, -1, axis=0)).sum(0)
    r = float(np.linalg.norm(q, axis=1).mean())
    if not np.linalg.norm(n) > 0.0 or not r > 0.0:
        raise ValueError("the effect's ring has no size")
    n /= np.linalg.norm(n)
    x = q[0] - n * float(q[0] @ n)
    return c, x / np.linalg.norm(x), n, r


def tag(g: Geometry, settings: dict, mask=None) -> None:
    """Mark ``g``'s prims (those in ``mask``) as the effect ``settings`` describes."""
    n = g.count("prim")
    a = np.empty(n, object)
    a[:] = list(g.read("prim", EFFECT)) if g.has_attrib("prim", EFFECT) else ""
    a[np.ones(n, bool) if mask is None else mask] = json.dumps(settings, separators=(",", ":"), sort_keys=True)
    g.set_attrib("prim", EFFECT, a, type="string")


def effect_prims(g: Geometry) -> np.ndarray:
    """Which prims are effects rather than surfaces."""
    n = g.count("prim")
    if not n or not g.has_attrib("prim", EFFECT):
        return np.zeros(n, bool)
    return np.asarray(g.read("prim", EFFECT) != "", bool)


@dataclass
class Round:
    """Points or curves to draw round. ``counts``: points per curve (None: loose points)."""

    P: np.ndarray
    radius: np.ndarray
    colour: np.ndarray
    glow: np.ndarray
    v: np.ndarray
    counts: np.ndarray | None = None


@dataclass
class Sheet:
    settings: dict
    P: np.ndarray
    tris: np.ndarray
    level: np.ndarray | None
    rest: np.ndarray | None
    normals: np.ndarray | None
    tint: np.ndarray | None = None  # light, not a surface's colour: linear


@dataclass
class Parts:
    points: Round | None = None
    curves: Round | None = None
    sheets: list[Sheet] = field(default_factory=list)
    holes: list[tuple[dict, np.ndarray]] = field(default_factory=list)  # settings, ring
    portals: list[tuple[dict, np.ndarray, np.ndarray]] = field(default_factory=list)  # settings, ring here, ring there
    stars: dict | None = None
    gas: bool = False
    notes: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.points or self.curves or self.sheets or self.holes or self.portals or self.stars or self.gas)


def _attr(g: Geometry, name: str, idx, k: int, default) -> np.ndarray:
    if g.has_attrib("point", name):
        a = np.asarray(g.read("point", name))
        if a.dtype != object and (a.shape[1:] == (k,) or (k == 1 and a.ndim == 1)):
            return np.asarray(a[idx], np.float32)
        if a.dtype != object and k == 3 and a.ndim == 1:  # one number for all three
            return np.repeat(np.asarray(a[idx], np.float32)[:, None], 3, 1)
    d = np.asarray(default, np.float32)
    return np.broadcast_to(d, (len(idx), k) if k > 1 else (len(idx),))


def _round(g: Geometry, idx: np.ndarray, size: float, counts=None) -> Round:
    P = np.asarray(g.P[idx], np.float64)
    return Round(P, _attr(g, "pscale", idx, 1, FINE * size), _attr(g, "Cd", idx, 3, (0.8, 0.8, 0.8)),
                 _attr(g, "glow", idx, 3, (0.0, 0.0, 0.0)), _attr(g, "v", idx, 3, (0.0, 0.0, 0.0)), counts)


def parts(g: Geometry | None) -> Parts:
    """``g`` sorted into what a render draws besides its surfaces and hair (which stay the callers')."""
    from .gas_nodes import gas_mask

    out = Parts()
    if g is None or not g.count("point"):
        return out
    n = g.count("point")
    gas = gas_mask(g)
    out.gas = bool(gas.any())
    used = np.zeros(n, bool)
    if len(g.vertex_point):
        used[g.vertex_point] = True
    shown = ~gas
    size = float(np.linalg.norm(np.ptp(g.P[shown], axis=0))) if shown.any() else 0.0
    size = size if size > 0.0 else 1.0
    if not g.has_attrib("point", "scale"):  # (points with a scale stand for objects: their solver draws them)
        loose = np.flatnonzero(~used & ~gas)
        if len(loose):
            out.points = _round(g, loose, size)
    if not g.count("prim"):
        return out
    fx = effect_prims(g)
    start, closed = np.asarray(g.prim_start), np.asarray(g.prim_closed)
    open_ = ~closed & ~fx
    if g.has_attrib("prim", "kind"):  # hair and fur are strands
        open_ &= np.asarray(g.read("prim", "kind") == "", bool)
    if open_.any():
        keep = np.repeat(open_, np.diff(start))
        out.curves = _round(g, g.vertex_point[keep], size, np.diff(start)[open_])
    if not fx.any():
        return out
    text = g.read("prim", EFFECT)
    ends: dict[str, dict[int, list]] = {}
    tris = prim = None
    for s in dict.fromkeys(text[fx]):
        which = np.flatnonzero(text == s)
        try:
            d = json.loads(s)
            kind = d.get("kind")
        except (ValueError, AttributeError):
            kind = None
        if kind == "energy":
            if tris is None:
                tris, prim = g.triangles()
            t = tris[np.isin(prim, which)]
            if not len(t):
                continue
            idx, inv = np.unique(t, return_inverse=True)
            out.sheets.append(Sheet(
                d, np.asarray(g.P[idx], np.float64), inv.reshape(-1, 3),
                _attr(g, "energy", idx, 1, 1.0) if g.has_attrib("point", "energy") else None,
                _attr(g, "rest", idx, 3, 0.0) if g.has_attrib("point", "rest") else None,
                _attr(g, "N", idx, 3, 0.0) if g.has_attrib("point", "N") else None,
                np.maximum(_attr(g, "Cd", idx, 3, 1.0), 0.0) if d.get("tinted") and g.has_attrib("point", "Cd") else None))
        elif kind == "black_hole":
            out.holes += [(d, np.asarray(g.P[g.prim_points(int(i))])) for i in which]
        elif kind == "portal":
            ends.setdefault(str(d.get("id", "")), {}).setdefault(int(d.get("end", 0)), []).extend(
                (d, np.asarray(g.P[g.prim_points(int(i))])) for i in which)
        elif kind == "stars":
            out.stars = d
        else:
            out.notes.append(f"an effect this version doesn't know was left out ({str(kind)[:40]})")
    for name, e in ends.items():
        a, b = e.get(0, []), e.get(1, [])
        if len(a) != len(b):
            out.notes.append(f"portal {name}: one of its two ends is missing, so it shows nothing")
        out.portals += [(d, p, q) for (d, p), (_, q) in zip(a, b, strict=False)]
    return out


def surface_triangles(g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """``g.triangles()`` without the effects' prims."""
    tris, prim = g.triangles()
    fx = effect_prims(g)
    if len(tris) and fx.any():
        k = ~fx[prim]
        return tris[k], prim[k]
    return tris, prim


def gas_volume(g: Geometry) -> dict | None:
    """Gas built with nodes in the layout of ``solvers.gas.GasDomainSolver.volume``, its ``glow`` settings beside it."""
    from .gas_nodes import Volume, _one, gas_mask

    m = gas_mask(g)
    if not m.any():
        return None
    vol = Volume.of(g, "gas")
    ijk = np.asarray(g.read("point", "voxel"), np.int64)[m]
    tiles, row = np.unique(ijk // 8, axis=0, return_inverse=True)
    k = ijk % 8
    out: dict = {"tiles": tiles, "voxel_size": vol.dx, "translation": tuple(float(x) for x in vol.origin + 0.5 * vol.dx),
                 "ambient": 293.15, "look": "smoke"}
    for name, chan in (("density", "density"), ("temperature", "temperature"), ("flame", "flame"), ("glow_grid", "glow")):
        if g.has_attrib("point", chan) and np.asarray(g.read("point", chan)).ndim == 1:
            a = np.zeros((len(tiles), 8, 8, 8), np.float32)
            a[row.reshape(-1), k[:, 0], k[:, 1], k[:, 2]] = np.asarray(g.read("point", chan))[m]
            out[name] = a
    if g.has_attrib("detail", "gas_glow"):
        out["glow"] = json.loads(str(_one(g.read("detail", "gas_glow"))) or "{}")
    if g.has_attrib("point", "Cd") and np.asarray(g.read("point", "Cd")).shape[1:] == (3,):
        a = np.ones((len(tiles), 8, 8, 8, 3), np.float32)
        a[row.reshape(-1), k[:, 0], k[:, 1], k[:, 2]] = np.clip(np.asarray(g.read("point", "Cd"))[m], 0.0, None) ** 2.2
        out["colour_grid"] = a
    if g.has_attrib("point", "look"):  # one look for all of it: the one most of it has
        from .look_nodes import looks_on

        names, count = np.unique(np.asarray(g.read("point", "look"), object)[m].astype(str), return_counts=True)
        out["nodes"] = looks_on(g).get(str(names[np.argmax(count)]), "")
    if "density" not in out:
        out["density"] = np.zeros((len(tiles), 8, 8, 8), np.float32)
    return out


HAIR_RGB = (0.35, 0.22, 0.12)  # a fibre with no Cd: mid brown


def fibre_segments(geo: Geometry, npts: int) -> tuple[np.ndarray, np.ndarray]:
    """Each fibre's segments as pairs of positions, and a colour per segment (its first point's Cd)."""
    vp = geo.vertex_point
    ends = geo.prim_start[1:]
    a = np.arange(len(vp) - 1)
    last = np.zeros(len(vp), dtype=bool)
    last[ends - 1] = True
    a = a[~last[:-1]]
    pa, pb = vp[a], vp[a + 1]
    ok = (pa < npts) & (pb < npts)
    pa, pb = pa[ok], pb[ok]
    seg = np.ascontiguousarray(np.stack([geo.P[pa], geo.P[pb]], 1).reshape(-1, 3), np.float32)
    if geo.has_attrib("point", "Cd") and geo.attrib("point", "Cd").shape[1:] == (3,):
        rgb = np.asarray(geo.attrib("point", "Cd")[pa], np.float32)
    else:
        rgb = np.tile(np.asarray(HAIR_RGB, np.float32), (len(pa), 1))
    return seg, rgb
