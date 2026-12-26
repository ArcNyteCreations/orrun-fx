# SPDX-License-Identifier: GPL-3.0-or-later
"""The M3 numpy brush kernel on float sculpt grids, kept as the reference the compiled brushes on brick generations
(native/orrunfx-core src/sculpt.rs) are checked against (tests/sculpt/test_sculpt_bricks.py). Not product code.

Brushes: what one dab of a stroke does to the sculpt grid (M3).

A stroke is plain data (``Stroke.from_dict``): the brush, radius and strength, the falloff, symmetry, an alpha stamp
and the dabs (world centre and pen pressure, already spaced along the stroke by the view). Replaying a stroke on a
field is deterministic, so a layer keeps only its strokes and re-applies them on whatever field comes in.

Each dab reads a dense box of the field around it (the field under the layer plus the layer so far), changes the
distance inside the brush's reach by the brush's rule and writes the difference back into the layer. Distances are
negative inside: building material up lowers them.

=================  ===================================================================================================
brush              rule
=================  ===================================================================================================
draw               moves the surface along the dab's mean normal
inflate            moves the surface along its own normals (grows everywhere at once)
clay               builds up towards a plane a little above the surface: hollows fill first
clay_strips        clay with a square footprint
layer              like draw, but one stroke never rises past ``height``
flatten            pulls the surface towards the plane through the dab
smooth             averages the distance with its neighbours
pinch              pulls the surface in the plane towards the dab centre (sharpens ridges)
crease             pinch plus a carve: a sharp groove
grab               moves the patch under the first dab with the cursor (one move per stroke)
elastic_grab       grab with a soft, wide falloff that keeps volume (Kelvinlet profile)
snake_hook         drags the surface along the stroke, dab by dab (horns, tentacles)
cloth              gathers the surface along the stroke into folds
boolean            adds (or with invert, cuts) a sphere or cube with a smooth seam: never fails
thickness          grows thin walls outward until they reach ``height`` thick, leaves thick walls alone
mask               paints the mask (strokes after it skip masked vertices); invert clears it
=================  ===================================================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from orrunfx.sculpt.canvas import Canvas, Lazy

BRUSHES = ("draw", "inflate", "clay", "clay_strips", "layer", "flatten", "smooth", "pinch", "crease", "grab",
           "elastic_grab", "snake_hook", "cloth", "boolean", "thickness", "mask")  # fmt: skip
BRUSH_WORDS = {"draw": "Draw", "inflate": "Inflate", "clay": "Clay", "clay_strips": "Clay Strips", "layer": "Layer",
               "flatten": "Flatten", "smooth": "Smooth", "pinch": "Pinch", "crease": "Crease", "grab": "Grab",
               "elastic_grab": "Elastic Grab", "snake_hook": "Snake Hook", "cloth": "Cloth", "boolean": "Boolean",
               "thickness": "Thickness", "mask": "Mask"}  # fmt: skip
FALLOFFS = ("smooth", "sphere", "root", "sharp", "linear", "constant", "curve")
STAMPS = ("none", "noise", "pores", "scales", "ridges")
WHOLE_STROKE = ("grab", "elastic_grab", "rotate", "pose")  # only the stroke's first and last dab matter
HEIGHT = 0.04  # what one dab at full strength and pressure moves the surface, as a fraction of its radius
MAX_DABS = 20_000  # in one stroke


class StrokeError(ValueError):
    """A stroke that cannot be replayed; the message says what is wrong."""


@dataclass
class Stroke:
    brush: str
    radius: float
    strength: float = 0.5
    dabs: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # (n, 4): x, y, z, pressure
    invert: bool = False
    falloff: str = "smooth"
    curve: list = field(default_factory=list)  # [[t, w], ...] for falloff "curve", t from 0 (centre) to 1
    symmetry: str = ""  # any of "xyz": mirror planes through ``origin``
    radial: int = 1  # copies around the radial axis
    radial_axis: str = "z"
    origin: tuple = (0.0, 0.0, 0.0)
    stamp: str = "none"
    stamp_scale: float = 1.0
    height: float = 0.0  # layer: most a stroke rises; thickness: the wall it grows to (0: the radius)
    shape: str = "sphere"  # boolean
    cavity: float = 0.0  # auto mask: 0 off .. 1 only in cavities (or with invert_cavity, only on ridges)
    pressure_radius: bool = False

    @staticmethod
    def from_dict(d: dict) -> Stroke:
        try:
            brush = str(d["brush"])
            r = float(d["radius"])
        except (KeyError, TypeError, ValueError):
            raise StrokeError("a stroke needs a brush and a radius") from None
        if brush not in BRUSHES:
            raise StrokeError(f"unknown brush {brush!r}; one of {', '.join(BRUSHES)}")
        if not (r > 0 and math.isfinite(r)):
            raise StrokeError("a stroke's radius must be a positive number of metres")
        dabs = np.asarray(d.get("dabs") or np.zeros((0, 4)), np.float64)
        if dabs.ndim != 2 or (len(dabs) and dabs.shape[1] not in (3, 4)) or not np.isfinite(dabs).all():
            raise StrokeError("dabs are [x, y, z] or [x, y, z, pressure] rows of numbers")
        if len(dabs) > MAX_DABS:
            raise StrokeError(f"a stroke holds at most {MAX_DABS} dabs")
        if len(dabs) and dabs.shape[1] == 3:
            dabs = np.c_[dabs, np.ones(len(dabs))]
        fo = str(d.get("falloff", "smooth"))
        if fo not in FALLOFFS:
            raise StrokeError(f"unknown falloff {fo!r}; one of {', '.join(FALLOFFS)}")
        sym = str(d.get("symmetry", ""))
        if set(sym) - set("xyz"):
            raise StrokeError("symmetry is any of x, y and z")
        stamp = str(d.get("stamp", "none"))
        if stamp not in STAMPS:
            raise StrokeError(f"unknown stamp {stamp!r}; one of {', '.join(STAMPS)}")
        return Stroke(brush, r, float(np.clip(float(d.get("strength", 0.5)), 0.0, 1.0)),
                      np.c_[dabs[:, :3], np.clip(dabs[:, 3], 0.0, 1.0)] if len(dabs) else np.zeros((0, 4)),
                      bool(d.get("invert", False)), fo, [list(map(float, c)) for c in d.get("curve") or []],
                      sym, max(1, min(int(d.get("radial", 1)), 64)), str(d.get("radial_axis", "z")),
                      tuple(float(v) for v in d.get("origin", (0.0, 0.0, 0.0))), stamp,
                      float(d.get("stamp_scale", 1.0)), float(d.get("height", 0.0)), str(d.get("shape", "sphere")),
                      float(np.clip(float(d.get("cavity", 0.0)), -1.0, 1.0)), bool(d.get("pressure_radius", False)))

    def to_dict(self) -> dict:
        out = {"brush": self.brush, "radius": round(self.radius, 7), "strength": round(self.strength, 4),
               "dabs": [[round(float(v), 6) for v in row[:3]] + [round(float(row[3]), 3)] for row in self.dabs]}
        defaults = Stroke(self.brush, self.radius)
        for k in ("invert", "falloff", "curve", "symmetry", "radial", "radial_axis", "origin", "stamp", "stamp_scale",
                  "height", "shape", "cavity", "pressure_radius"):
            v = getattr(self, k)
            if v != getattr(defaults, k):
                out[k] = list(v) if isinstance(v, tuple) else v
        return out


# -- falloff, stamps, symmetry ---------------------------------------------------------------------------------------
def falloff(t: np.ndarray, kind: str = "smooth", curve=None) -> np.ndarray:
    """Weight 1 at the centre (t = 0) to 0 at the rim (t = 1), 0 outside."""
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    if kind == "smooth":
        w = 1 - t * t * (3 - 2 * t)
    elif kind == "sphere":
        w = np.sqrt(np.maximum(1 - t * t, 0.0))
    elif kind == "root":
        w = 1 - np.sqrt(t)
    elif kind == "sharp":
        w = (1 - t) ** 2
    elif kind == "linear":
        w = 1 - t
    elif kind == "constant":
        w = np.ones_like(t)
    elif kind == "curve":
        c = np.asarray(curve or [[0, 1], [1, 0]], np.float64)
        c = c[np.argsort(c[:, 0])]
        w = np.interp(t, c[:, 0], np.clip(c[:, 1], 0, 1))
    else:
        raise StrokeError(f"unknown falloff {kind!r}")
    return np.where(t >= 1.0, 0.0, w)


def _hash3(i: np.ndarray) -> np.ndarray:
    h = (i[..., 0] * 73856093) ^ (i[..., 1] * 19349663) ^ (i[..., 2] * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _value_noise(p: np.ndarray) -> np.ndarray:
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * \
                    (f[..., 2] if dz else 1 - f[..., 2])  # fmt: skip
                out = out + w * _hash3(i + np.array([dx, dy, dz]))
    return out


def stamp(kind: str, P: np.ndarray, c: np.ndarray, r: float, scale: float = 1.0) -> np.ndarray:
    """Alpha stamp (0..1) at points P for a dab at c of radius r. Stamps are solid (3D) patterns, so a dab on any
    slope reads them without stretching."""
    if kind == "none":
        return np.ones(P.shape[:-1])
    q = (P - c) / max(r * 0.25 * max(scale, 1e-3), 1e-9)
    if kind == "noise":
        return np.clip(0.5 * _value_noise(q) + 0.5 * _value_noise(q * 2.1 + 7.3), 0.0, 1.0)
    if kind == "pores":  # small round pits
        cell = np.floor(q * 2.0)
        jit = np.stack([_hash3(cell.astype(np.int64) + k) for k in (0, 11, 23)], -1)
        d = np.linalg.norm(q * 2.0 - cell - jit, axis=-1)
        return np.clip(1.0 - d * 2.2, 0.0, 1.0)
    if kind == "scales":
        x, y = q[..., 0] * 1.5, q[..., 1] * 1.5 + 0.5 * np.floor(q[..., 0] * 1.5)
        return np.clip(1.0 - np.hypot(x - np.round(x), y - np.round(y)) * 1.6, 0.0, 1.0)
    if kind == "ridges":
        return 0.5 + 0.5 * np.cos(q[..., 0] * 3.0 + 1.3 * _value_noise(q))
    raise StrokeError(f"unknown stamp {kind!r}")


def _axis(name: str) -> int:
    return "xyz".index(name) if name in ("x", "y", "z") else 2


def mirrors(st: Stroke) -> list[np.ndarray]:
    """The 3x3 maps (about ``st.origin``) a stroke repeats through: symmetry planes and radial copies."""
    out = [np.eye(3)]
    for a in st.symmetry:
        m = np.eye(3)
        m[_axis(a), _axis(a)] = -1.0
        out += [m @ o for o in out]
    if st.radial > 1:
        ax = _axis(st.radial_axis)
        i, j = [k for k in range(3) if k != ax]
        rots = []
        for n in range(st.radial):
            a = 2 * math.pi * n / st.radial
            R = np.eye(3)
            R[i, i], R[i, j], R[j, i], R[j, j] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
            rots.append(R)
        out = [R @ o for R in rots for o in out]
    uniq = []
    for m in out:
        if not any(np.allclose(m, u) for u in uniq):
            uniq.append(m)
    return uniq


# -- the patch a dab works in -----------------------------------------------------------------------------------------
class Patch:
    """The dense box of the lattice around a dab: base and layer values, world positions."""

    def __init__(self, base: Lazy, layer: Canvas, lo, hi):
        self.cell = layer.cell
        self.g0, self.g1 = layer.grid(lo, hi)
        self.B = base.gather(self.g0, self.g1).astype(np.float64)
        self.C = layer.gather(self.g0, self.g1).astype(np.float64)
        self.P = layer.points(self.g0, self.g1)

    @property
    def D(self) -> np.ndarray:
        return self.B + self.C

    def at(self, values: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Trilinear lookup of a patch-shaped array at world points (clamped to the patch)."""
        idx = (np.asarray(pts, np.float64).reshape(-1, 3) / self.cell - self.g0).T
        return map_coordinates(values, idx, order=1, mode="nearest")

    def gradient(self, values: np.ndarray) -> np.ndarray:
        if min(values.shape) < 2:
            return np.zeros(values.shape + (3,))
        g = np.stack(np.gradient(values, self.cell), -1)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)


def _onto_surface(pt: Patch, D: np.ndarray, G: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    """The dab centre moved onto the surface along the field's gradient (at most one radius)."""
    for _ in range(3):
        d = float(pt.at(D, c[None])[0])
        g = np.array([pt.at(G[..., k], c[None])[0] for k in range(3)])
        n = np.linalg.norm(g)
        if n < 1e-9 or abs(d) < 1e-6 * r:
            break
        c = c - np.clip(d, -r, r) * g / n
    return c


def _area_plane(pt: Patch, D: np.ndarray, G: np.ndarray, c: np.ndarray, r: float):
    """The surface's mean normal and mean point under the dab (Blender's area plane)."""
    dist = np.linalg.norm(pt.P - c, axis=-1)
    near = (dist < r) & (np.abs(D) < 1.5 * pt.cell)
    if not near.any():
        g, ctr = np.array([pt.at(G[..., k], c[None])[0] for k in range(3)]), c
    else:
        w = falloff(dist[near] / r)[:, None]
        g = (G[near] * w).sum(0)
        on = pt.P[near] - D[near][:, None] * G[near]  # each sample moved onto the surface
        ctr = (on * w).sum(0) / max(float(w.sum()), 1e-12)
    n = np.linalg.norm(g)
    return (g / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])), ctr


def _tangent(n: np.ndarray, hint: np.ndarray | None) -> np.ndarray:
    t = hint if hint is not None and np.linalg.norm(hint) > 1e-12 else np.array([1.0, 0.0, 0.0])
    t = t - (t @ n) * n
    if np.linalg.norm(t) < 1e-9:
        t = np.array([0.0, 1.0, 0.0]) - n[1] * n
    return t / np.linalg.norm(t)


def _warp(pt: Patch, D: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """D moved by a displacement field: the value that ends up at P comes from P - disp."""
    return pt.at(D, (pt.P - disp).reshape(-1, 3)).reshape(D.shape)


TILT = math.radians(15.0)  # clay thumb's plane lean


def _rot(v: np.ndarray, k: np.ndarray, ang) -> np.ndarray:
    """Vectors v turned by ``ang`` (radians, per vector or one) about the unit axis k (Rodrigues)."""
    ca, sa = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return v * ca + np.cross(k, v) * sa + np.outer((v @ k).reshape(-1), k).reshape(v.shape) * (1 - ca)


def _curvature(pt: Patch, D: np.ndarray) -> np.ndarray:
    """Mean curvature (1/m, twice the mean of the principal ones): the divergence of the unit gradient."""
    G = pt.gradient(D)
    return sum(np.gradient(G[..., a], pt.cell, axis=a) for a in range(3))


def _cavity(pt: Patch, D: np.ndarray) -> np.ndarray:
    """-1 on ridges .. +1 in cavities (the distance's Laplacian, which is twice the mean curvature)."""
    lap = sum(np.gradient(np.gradient(D, pt.cell, axis=a), pt.cell, axis=a) for a in range(3))
    return np.clip(-lap * pt.cell * 4.0, -1.0, 1.0)


# -- one dab ----------------------------------------------------------------------------------------------------------
@dataclass
class DabContext:
    """What a stroke keeps between its dabs."""

    start: Canvas | None = None  # the layer when the stroke began (layer brush, grab)
    last: np.ndarray | None = None  # the previous dab centre (snake hook, cloth)


def dab(layer: Canvas, base: Lazy, st: Stroke, c: np.ndarray, pressure: float, ctx: DabContext,
        mask: Canvas | None = None, gate=None, delta: np.ndarray | None = None) -> None:
    """Apply one dab of ``st`` centred at world point ``c`` to ``layer`` (on top of ``base``). ``mask``: painted mask
    (1 = protected). ``gate``: optional function of world points (n, 3) -> 0..1 that limits where the dab acts
    (tissue masks). ``delta``: the move of grab brushes (world metres).

    The per-voxel brush kernel: kept behind this one function (and ``Canvas.gather``/``scatter``) so it can move
    to the Rust brick core (thread "Rust brick core", brief judges/2026-12-15/stack/BRIEF-rust-brick-core.md)
    with the same arguments. It reads and writes the sculpt grid only, never BrickStore bricks."""
    r = st.radius * (max(pressure, 0.05) if st.pressure_radius else 1.0)
    s = st.strength * (1.0 if st.pressure_radius else pressure)
    sign = -1.0 if st.invert else 1.0
    reach = r * (2.5 if st.brush in ("elastic_grab", "pose") else 1.0)
    pad = 3 * layer.cell
    lo, hi = c - reach - pad, c + reach + pad
    if delta is not None:
        lo, hi = np.minimum(lo, c + delta - reach - pad), np.maximum(hi, c + delta + reach + pad)
    pt = Patch(base, layer, lo, hi)
    if st.brush in WHOLE_STROKE or st.brush == "layer":
        start = ctx.start.gather(pt.g0, pt.g1).astype(np.float64) if ctx.start is not None else pt.C
        D0 = pt.B + start
    else:
        D0 = pt.D
    D = pt.D
    G = pt.gradient(D)
    if st.brush not in ("grab", "elastic_grab", "boolean"):
        c = _onto_surface(pt, D, G, np.asarray(c, np.float64), r)
    n, ctr = _area_plane(pt, D, G, c, r)
    rel = pt.P - c
    dist = np.linalg.norm(rel, axis=-1)
    if st.brush == "clay_strips":
        t = _tangent(n, None if ctx.last is None else c - ctx.last)
        b = np.cross(n, t)
        dist = np.maximum(np.abs(rel @ t), np.abs(rel @ b)) * 1.0
    if st.brush == "pose":  # weights fall off over twice the radius from a pivot half a radius under the press
        dist = np.linalg.norm(pt.P - (c - 0.5 * r * n), axis=-1) / 2.0
    if st.brush == "elastic_grab":
        w = (1.0 + (dist / r) ** 2) ** -1.5 * (dist < reach)
    else:
        w = falloff(dist / r, st.falloff, st.curve)
    w = w * stamp(st.stamp, pt.P, c, r, st.stamp_scale)
    if mask is not None:
        w = w * (1.0 - np.clip(mask.gather(pt.g0, pt.g1), 0.0, 1.0))
    if gate is not None:
        live = w > 0
        if live.any():
            gw = np.zeros_like(w)
            if isinstance(gate, Lazy):  # worked out once per block for the whole layer
                gw[live] = np.asarray(gate.gather(pt.g0, pt.g1), np.float64)[live]
            else:
                gw[live] = np.asarray(gate(pt.P[live]), np.float64)
            w = w * gw
    if st.cavity:
        cav = _cavity(pt, D) * np.sign(st.cavity)
        w = w * np.clip(0.5 + cav * abs(st.cavity) * 2.0, 0.0, 1.0) ** 2 if abs(st.cavity) > 0 else w
    if not (w > 0).any():
        return
    h = HEIGHT * r * s
    br = st.brush
    if br == "mask":
        if mask is None:
            return
        m = mask.gather(pt.g0, pt.g1).astype(np.float64)
        mask.scatter(pt.g0, np.clip(m + sign * w * max(s, 0.05) * 2.0, 0.0, 1.0), where=w > 0)
        return
    if br == "draw":
        Dn = D - sign * h * w * np.clip(G @ n, 0.0, 1.0)
    elif br == "inflate":
        Dn = D - sign * h * w
    elif br in ("clay", "clay_strips"):
        plane = rel @ n - sign * 0.12 * r * s  # a little above (or with invert, below) the surface
        if sign > 0:
            Dn = D - w * np.clip(D - plane, 0.0, h * 2)
        else:
            Dn = D + w * np.clip(plane - D, 0.0, h * 2)
    elif br == "layer":
        H = (st.height or 0.15 * r) * w
        if sign > 0:
            Dn = np.minimum(D, np.maximum(D - h * w * 2, D0 - H))  # never back down what an earlier dab raised
        else:
            Dn = np.maximum(D, np.minimum(D + h * w * 2, D0 + H))
    elif br == "flatten":
        plane = (pt.P - ctr) @ n  # through the mean surface under the dab: peaks come down, hollows fill
        Dn = D + 0.5 * s * w * np.clip(plane - D, -r, r) * (np.abs(D) < r)
    elif br == "smooth":
        k = 1 + int(s * 2.99)
        blur = D
        for _ in range(k):
            blur = uniform_filter(blur, size=3, mode="nearest")
        Dn = D + min(1.0, 0.5 + s) * w * (blur - D)
    elif br in ("pinch", "crease", "cloth"):
        tang = -rel + (rel @ n)[..., None] * n  # towards the centre, in the plane
        if br == "cloth":
            sd = c - ctx.last if ctx.last is not None and np.linalg.norm(c - ctx.last) > 1e-9 else _tangent(n, None)
            sd = _tangent(n, sd)
            tang = -(rel @ sd)[..., None] * sd  # gather along the stroke into folds
        k = 0.2 * s * sign
        Dn = _warp(pt, D, -k * w[..., None] * tang)
        if br == "crease":
            Dn = Dn + sign * h * w
    elif br in ("grab", "elastic_grab"):
        if delta is None:
            return
        Dn = _warp(pt, D0, (w * s)[..., None] * np.asarray(delta, np.float64))
    elif br == "snake_hook":
        if delta is None:
            return
        Dn = _warp(pt, D, (w * s)[..., None] * np.asarray(delta, np.float64))
    elif br == "boolean":
        rr = r * 0.6
        if st.shape == "cube":
            q = np.abs(rel) - rr
            d2 = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)
        else:
            d2 = dist - rr
        k = 0.25 * r * max(s, 0.05)
        hk = np.maximum(k - np.abs(D - (d2 if sign > 0 else -d2)), 0.0) / k
        if sign > 0:
            Dn = np.minimum(D, d2) - hk * hk * k * 0.25
        else:
            Dn = np.maximum(D, -d2) + hk * hk * k * 0.25
        Dn = np.where(dist < reach, Dn, D)
    elif br == "thickness":
        T = st.height or r
        steps = max(2, int(math.ceil(T / pt.cell)))
        deepest = D.copy()
        for j in range(1, steps + 1):
            deepest = np.minimum(deepest, pt.at(D, (pt.P - G * (j * pt.cell)).reshape(-1, 3)).reshape(D.shape))
        thick = -2.0 * deepest  # the widest ball inside, across the wall
        grow = np.clip((T - thick) / T, 0.0, 1.0) * (np.abs(D) < 2 * pt.cell)
        Dn = D - sign * h * w * grow
    elif br == "draw_sharp":
        Dn = D - sign * 2.0 * h * w * w
    elif br == "blob":
        tang = rel - (rel @ n)[..., None] * n  # away from the centre, in the plane: magnifies
        Dn = _warp(pt, D, (0.2 * s * sign * w)[..., None] * tang) - sign * h * w
    elif br in ("fill", "scrape"):
        plane = (pt.P - ctr) @ n
        dd = np.clip(plane - D, -r, r) * (np.abs(D) < r)
        lower = (br == "fill") == (sign > 0)  # fill (or an inverted scrape) only adds material
        Dn = D + 0.5 * s * w * (np.minimum(dd, 0.0) if lower else np.maximum(dd, 0.0))
    elif br == "multiplane_scrape":
        t = _tangent(n, None if ctx.last is None else c - ctx.last)
        b = np.cross(n, t)
        th = math.radians(max(0.0, 180.0 - st.angle) / 2.0)
        q = pt.P - ctr
        if sign > 0:  # a ridge: cut down to two planes leaning away from the stroke
            wedge = np.maximum(q @ (math.cos(th) * n + math.sin(th) * b), q @ (math.cos(th) * n - math.sin(th) * b))
            Dn = D + 0.5 * s * w * np.maximum(np.clip(wedge - D, -r, r), 0.0) * (np.abs(D) < r)
        else:  # a V valley: fill up to two planes leaning towards the stroke
            wedge = np.minimum(q @ (math.cos(th) * n - math.sin(th) * b), q @ (math.cos(th) * n + math.sin(th) * b))
            Dn = D + 0.5 * s * w * np.minimum(np.clip(wedge - D, -r, r), 0.0) * (np.abs(D) < r)
    elif br in ("thumb", "nudge"):
        if ctx.last is None:
            return
        mv = c - ctx.last
        mv = mv - (mv @ n) * n  # along the surface only
        Dn = _warp(pt, D, ((0.5 if br == "thumb" else 1.0) * s * w)[..., None] * mv)
        if br == "thumb":  # and flattened under the thumb
            plane = (pt.P - ctr) @ n
            Dn = Dn + 0.25 * s * w * np.clip(plane - Dn, -r, r) * (np.abs(Dn) < r)
    elif br == "clay_thumb":
        t = _tangent(n, None if ctx.last is None else c - ctx.last)
        nt = math.cos(TILT) * n - math.sin(TILT) * t  # the plane leans back like a thumb pushing clay forward
        plane = rel @ nt - sign * 0.12 * r * s
        if sign > 0:
            Dn = D - w * np.clip(D - plane, 0.0, h * 2)
        else:
            Dn = D + w * np.clip(plane - D, 0.0, h * 2)
    elif br in ("rotate", "twist"):
        if br == "rotate":
            if delta is None:
                return
            dt = np.asarray(delta, np.float64)
            ang = sign * float(np.linalg.norm(dt - (dt @ n) * n)) / r * s * w
            src = D0
        else:
            ang = sign * 0.5 * s * w
            src = D
        Dn = pt.at(src, (c + _rot(rel, n, -ang)).reshape(-1, 3)).reshape(D.shape)
    elif br == "pose":
        if delta is None:
            return
        dt = np.asarray(delta, np.float64)
        ax = np.cross(n, dt)
        if np.linalg.norm(ax) < 1e-12:
            return
        ax = ax / np.linalg.norm(ax)
        piv = c - n * (0.5 * r)  # inside the limb, under the press
        ang = sign * float(np.linalg.norm(dt)) / (2.0 * r) * s * w
        Dn = pt.at(D0, (piv + _rot(pt.P - piv, ax, -ang)).reshape(-1, 3)).reshape(D.shape)
    elif br == "edge":
        e = np.abs(_cavity(pt, D))  # only where the surface bends sharply
        blur = uniform_filter(D, size=3, mode="nearest")
        Dn = D + sign * min(1.0, 0.5 + s) * w * e * (blur - D)
    elif br in ("relax", "fillet"):
        Dn = D.copy()
        for _ in range(1 + int(s * (7.99 if br == "fillet" else 2.99))):
            k = np.clip(_curvature(pt, Dn) * pt.cell, -1.0, 1.0)
            if br == "fillet":  # concave only (OpenVDB's fillet); inverted: convex only, rounding outer edges
                k = np.minimum(k, 0.0) if sign > 0 else np.maximum(k, 0.0)
            Dn = Dn + 0.5 * pt.cell * w * k
    elif br == "erase":
        Dn = D - min(1.0, 2.0 * s) * w * pt.C  # back toward the field under the layer
    elif br == "project":  # to the target's surface; inverted: only outward
        lim = 8.0 * pt.cell
        T = np.clip(np.asarray(ctx.target(pt.P.reshape(-1, 3)), np.float64).reshape(D.shape), -lim, lim)
        Dn = D + min(1.0, s) * w * (T - D)
        if sign < 0:
            Dn = np.minimum(Dn, D)
    elif br == "randomize":
        q = pt.P / max(r * 0.25 * max(st.stamp_scale, 1e-3), 1e-9)
        Dn = D - sign * h * w * (2.0 * _value_noise(q) - 1.0)
    else:  # pragma: no cover - from_dict checked the name
        raise StrokeError(f"unknown brush {br!r}")
    live = w > 0
    pt_C = pt.C + np.where(live, Dn - D, 0.0)
    layer.scatter(pt.g0, pt_C, where=live)


def _touches(base: Lazy, layer: Canvas, pts: np.ndarray, r: float) -> bool:
    """Whether any dab centre is within a radius of the surface (the base, moved by at most what this layer has
    already built up)."""
    built = max((float(np.abs(b).max()) for b in layer.blocks.values()), default=0.0)
    return bool((np.abs(np.asarray(base.fn(pts), np.float64)) < 2.0 * r + built).any())


def replay(layer: Canvas, base: Lazy, st: Stroke, mask: Canvas | None = None, gate=None, to_canvas=None,
           target=None) -> None:
    """Every dab of a stroke, through its symmetry copies. ``to_canvas``: optional map of world dab centres and
    moves into the layer's own space (a body's rest pose); identity when left out."""
    if not len(st.dabs):
        return
    maps = mirrors(st)
    o = np.asarray(st.origin, np.float64)
    for i, M in enumerate(maps):
        pts = (st.dabs[:, :3] - o) @ M.T + o
        if to_canvas is not None:
            pts = np.asarray(to_canvas(pts), np.float64)
        if i and st.brush not in WHOLE_STROKE and not _touches(base, layer, pts, st.radius):
            continue  # a mirror copy that lands on nothing (one arm, no other side): nothing to do
        ctx = DabContext(start=layer.copy() if st.brush in WHOLE_STROKE or st.brush == "layer" else None)
        ctx.target = target
        if st.brush in WHOLE_STROKE:
            if len(pts) > 1:
                dab(layer, base, st, pts[0], float(st.dabs[-1, 3]), ctx, mask, gate, delta=pts[-1] - pts[0])
            continue
        for p, pr in zip(pts, st.dabs[:, 3], strict=True):
            pull = p - ctx.last if st.brush == "snake_hook" and ctx.last is not None else None  # the hand's own move
            dab(layer, base, st, p, float(pr), ctx, mask, gate, delta=pull)
            ctx.last = p
