# SPDX-License-Identifier: GPL-3.0-or-later
"""Cracks where they are drawn (Breakable.cracks; docs/DESTRUCTION.md "Cracks where you draw them").

A line drawn on a solid's surface goes straight in from there, like a cut sheet hanging from the line. The solid is broken
into the cells nearest to its seeds, so the border between two cells lies halfway between their seeds: pairs of seeds
mirrored across the sheet put a border on it, whatever the rest of the solid does. Other seeds close enough to spoil that
are taken away. The glue on the sheet is weaker, so that is where the solid opens first."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

MOST = 6000  # pairs of seeds along all lines; longer lines get larger pieces beside them
CLEAR = 0.97  # seeds of others nearer to the sheet than this many spacings would cut it (see seeds_along)


@dataclass(frozen=True)
class Cracks:
    lines: tuple = ()  # points of each line on the solid's surface, in the solid's own coordinates (they move and turn with it)
    strength: float = 0.4  # of the glue on the lines, against the rest
    size: float = 0.0  # m, the pieces beside a line; 0: half the solid's usual piece


def parse(value: str) -> Cracks | None:
    """``Breakable.cracks`` (JSON) checked and read; "" is none. Raises ValueError with the reason."""
    if not value:
        return None
    try:
        d = json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"cracks is not valid JSON: {e}") from None
    if not isinstance(d, dict) or set(d) - {"lines", "strength", "size"}:
        raise ValueError("cracks takes only lines, strength and size")
    try:
        lines = tuple(tuple(tuple(float(c) for c in p) for p in line) for line in d.get("lines", ()))
        c = Cracks(lines, float(d.get("strength", 0.4)), float(d.get("size", 0.0)))
    except (TypeError, ValueError):
        raise ValueError("cracks: lines is a list of lines, each a list of [x, y, z] points; strength and size are numbers") from None
    for line in lines:
        if len(line) < 2 or any(len(p) != 3 for p in line) or not np.isfinite(line).all():
            raise ValueError("cracks: a line needs at least two [x, y, z] points")
        if np.linalg.norm(np.diff(np.array(line), axis=0), axis=1).sum() < 1e-5:
            raise ValueError("cracks: a line has no length")
    if not (np.isfinite(c.strength) and 0 < c.strength <= 100):
        raise ValueError("cracks: strength must be above 0, at most 100")
    if not (np.isfinite(c.size) and c.size >= 0):
        raise ValueError("cracks: size must not be negative")
    return c if lines else None


def text(c: Cracks) -> str:
    return json.dumps({"lines": [[[round(float(x), 6) for x in p] for p in line] for line in c.lines],
                       "strength": c.strength, "size": c.size}, separators=(",", ":"))


def resample(line, step: float) -> np.ndarray:
    """Points ``step`` apart (or a little less) along a line of straight bits, its two ends included."""
    p = np.asarray(line, float)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p, s = p[np.r_[True, d > 1e-9]], np.r_[0.0, np.cumsum(d[d > 1e-9])]
    at = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1] / step)), 1) + 1)
    return np.stack([np.interp(at, s, p[:, k]) for k in range(3)], 1)


def _closest(p: np.ndarray, along: np.ndarray, v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest place on a mesh to each point of a line, and the normal (out) of the face the line runs over there: on an
    edge that is the face it runs over, not the one it ends at; both, where it runs along the edge."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-20
    a, b, c, n = a[keep], b[keep], c[keep], n[keep] / ln[keep][:, None]
    at, normal = np.empty_like(p), np.empty_like(p)
    tie = 1e-5 * float(np.linalg.norm(np.ptp(v, axis=0)))
    for i, q in enumerate(p):
        near = np.empty_like(a)
        best: Any = np.full(len(a), np.inf)
        for u, w in ((a, b), (b, c), (c, a)):  # its three edges
            e = w - u
            t = np.clip(np.einsum("ij,ij->i", q - u, e) / np.maximum(np.einsum("ij,ij->i", e, e), 1e-30), 0, 1)
            x = u + t[:, None] * e
            d = np.linalg.norm(q - x, axis=1)
            m = d < best
            best[m], near[m] = d[m], x[m]
        h = np.einsum("ij,ij->i", q - a, n)  # and straight onto it, where that lands inside
        x = q - h[:, None] * n
        inside = np.ones(len(a), bool)
        for u, w in ((a, b), (b, c), (c, a)):
            inside &= np.einsum("ij,ij->i", np.cross(w - u, x - u), n) >= 0
        m = inside & (np.abs(h) < best)
        best[m], near[m] = np.abs(h[m]), x[m]
        at[i] = near[int(np.argmin(best))]
        here = np.flatnonzero(best <= best.min() + tie)
        across = np.abs(n[here] @ along[i])
        chosen = n[here[across <= across.min() + 0.05]]
        mean = np.unique(chosen.round(6), axis=0).sum(0)
        normal[i] = mean / np.linalg.norm(mean) if np.linalg.norm(mean) > 1e-3 else chosen[0]
    return at, normal


def _through(p: np.ndarray, d: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """How far each ray from the surface runs inside the solid before it comes out."""
    a, e1, e2 = v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    whole = float(np.linalg.norm(np.ptp(v, axis=0)))
    out = np.empty(len(p))
    for i, (o, r) in enumerate(zip(p, d, strict=True)):
        h = np.cross(r, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-20
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - a
        u = np.einsum("ij,ij->i", s, h) * inv
        q = np.cross(s, e1)
        w = (q @ r) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (t > 1e-5 * whole)
        out[i] = t[hit].min() if hit.any() else 0.0
    return out


@dataclass
class Sheet:
    """A line's crack inside the solid: places on the surface, the way in, the way across, and how deep the solid is there."""

    at: np.ndarray
    into: np.ndarray
    side: np.ndarray
    deep: np.ndarray

    def places(self, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Points over the sheet about ``step`` apart going in, the first half a step under the surface; and each one's side."""
        P, S = [], []
        for p, d, s, h in zip(self.at, self.into, self.side, self.deep, strict=True):
            n = max(int(round(h / step)), 1)
            P.append(p + d * ((np.arange(n) + 0.5) * h / n)[:, None])
            S.append(np.repeat(s[None], n, 0))
        return np.concatenate(P), np.concatenate(S)


def sheet(line, v: np.ndarray, f: np.ndarray, step: float, m: np.ndarray | None = None) -> Sheet | None:
    """The sheet under a line, measured in the space ``m`` maps the world to (``v`` is in the world). None where the line lies
    nowhere on the solid."""
    m = np.eye(3) if m is None else m
    p = resample(np.asarray(line, float) @ m.T, step) @ np.linalg.inv(m).T
    along = np.gradient(p, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    on, n = _closest(p, along, v, f)
    near = np.linalg.norm(on - p, axis=1) < 0.05 * float(np.linalg.norm(np.ptp(v, axis=0)))
    if near.sum() < 2:
        return None
    on, n = on[near], n[near]
    for _ in range(2):  # over an edge the way in turns little by little, so that the sheet stays whole
        n = n + 0.5 * (np.r_[n[:1], n[:-1]] + np.r_[n[1:], n[-1:]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    vm, at, into = v @ m.T, on @ m.T, -n @ m.T
    into /= np.maximum(np.linalg.norm(into, axis=1, keepdims=True), 1e-12)
    along = np.gradient(at, axis=0)
    side = np.cross(along, into)
    ln = np.linalg.norm(side, axis=1)
    deep = _through(at, into, vm, f)
    ok = (ln > 1e-9) & (deep > 0)
    if not ok.any():
        return None
    return Sheet(at[ok], into[ok], side[ok] / ln[ok, None], deep[ok])


def usual_size(v: np.ndarray, f: np.ndarray, volume: float, pieces: int) -> float:
    """How wide a piece is: a cube's edge, or in a thin solid (a pane, a wall) that of a square slab."""
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    thick = 2.0 * volume / max(0.5 * float(np.linalg.norm(c, axis=1).sum()), 1e-30)
    cube = (volume / max(pieces, 1)) ** (1 / 3)
    return max(cube, (volume / thick / max(pieces, 1)) ** 0.5 if cube > thick else cube)


def spacing(lines, v: np.ndarray, f: np.ndarray, size: float) -> float:
    """``size``, or as much more as keeps the pairs along the lines to ``MOST``."""
    long = sum(float(np.linalg.norm(np.diff(np.asarray(q, float), axis=0), axis=1).sum()) for q in lines)
    deep = float(np.linalg.norm(np.ptp(v, axis=0)))
    return max(size, (long * deep / MOST) ** 0.5 if long * deep / size**2 > MOST else size)


def seeds_along(seeds: np.ndarray, lines, size: float, v: np.ndarray, f: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``seeds`` (in the space ``m`` maps the world to) with pairs mirrored across each line's sheet, and without those that
    would come nearer to a place on it than its own pairs do: every place on a sheet has a pair within 0.87 spacings (half a
    spacing each way), and the sheet is known at places at most 0.35 spacings from any other."""
    from scipy.spatial import KDTree

    step = spacing(lines, v, f, size) * abs(float(np.linalg.det(m))) ** (1 / 3)
    sheets = [s for line in lines if (s := sheet(line, v, f, step, m)) is not None]
    if not sheets:
        return seeds
    fine = [sheet(line, v, f, 0.5 * step, m) for line in lines]
    tree = KDTree(np.concatenate([s.places(0.5 * step)[0] for s in fine if s is not None]))
    pairs = []
    for s in sheets:
        p, side = s.places(step)
        a, b = p + 0.5 * step * side, p - 0.5 * step * side
        # where a line bends sharply or meets another, a seed can land on the wrong side: its pair goes with it
        ok = np.minimum(tree.query(a)[0], tree.query(b)[0]) > 0.35 * step
        pairs += [a[ok], b[ok]]
    others = seeds[tree.query(seeds)[0] > CLEAR * step] if len(seeds) else seeds
    return np.concatenate([others, *pairs])


class Weak:
    """What the drawn lines make of the glue's strength on a facet."""

    def __init__(self, c: Cracks, v: np.ndarray, f: np.ndarray, size: float):
        from scipy.spatial import KDTree

        self.strength, self.step = c.strength, spacing(c.lines, v, f, size)
        found = [s.places(0.25 * self.step) for q in c.lines if (s := sheet(q, v, f, 0.25 * self.step)) is not None]
        self.tree = KDTree(np.concatenate([p for p, _ in found])) if found else None
        self.side = np.concatenate([s for _, s in found]) if found else np.zeros((0, 3))

    def at(self, centre, normal) -> float:
        if self.tree is None:
            return 1.0
        d, i = self.tree.query(np.asarray(centre, float))
        return self.strength if d < 0.35 * self.step and abs(float(self.side[i] @ normal)) > 0.7 else 1.0
