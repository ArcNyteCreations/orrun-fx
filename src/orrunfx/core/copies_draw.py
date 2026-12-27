# SPDX-License-Identifier: GPL-3.0-or-later
"""Huge numbers of copies for the working view, drawn as copies (docs/PLANTS.md, "Distance").

Every thing is kept once, at a few levels of detail (:func:`~orrunfx.core.copies_view.levels`), in one set of buffers.
:meth:`CopyDraw.pick` then says, for a camera, which copies are drawn and at which level: a hard thing (a
machine, a stone) gets the lightest level whose surface strays too little to see, a plant the triangles its size in the picture
asks for. When the whole picture asks for more than the budget every copy gives up the same share. Plants too small for even the
lightest level are thinned out, and the ones that stay grow so that the ground stays as covered; so are other things, once they are
specks."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from . import native
from .copies_view import _share, _size, levels, tris_of
from .geometry import Geometry
from .instances import Many

BUDGET = 4_000_000  # triangles in one picture
KEPT = 6_000_000  # triangles of all things together, at their finest
FINEST = 400_000  # triangles of one thing
STEP = 4  # each level has this many times fewer than the one before
LEAST = 8  # triangles of the lightest level
EDGE_PX = 1.5  # a triangle this large in the picture is fine enough for a plant
OFF_PX = 0.5  # a hard surface may lie this far from where it is
SPECK_PX = 2.0  # half the size of a thing in the picture under which some may stand for others
MOST_GROWN = 3.0  # how much a copy may grow for the ones left out
MARGIN = 1.15  # how much wider than the picture the choice is, so that a turning camera meets no gaps


@dataclass
class CopyDraw:
    """The things and where they stand; what a view needs to draw them."""

    P: np.ndarray  # (v, 3) of every level of every thing
    N: np.ndarray
    rgb: np.ndarray  # (v,) r + 256 g + 65536 b as a float
    T: np.ndarray  # (t, 3) into P
    steps: list  # per thing [(first triangle, triangles)], finest first
    M: np.ndarray  # (copies, 3, 4), thing after thing
    first: np.ndarray  # (things + 1,) the copies of each thing in M
    centre: np.ndarray  # (copies, 3)
    radius: np.ndarray  # (copies,)
    half: np.ndarray  # (copies, 3) half the box around each
    area: np.ndarray  # (copies,) of all its triangles
    box: np.ndarray  # (2, 3) around everything
    chance: Any = None  # (copies,) a number of its own in 0..1
    off: Any = None  # per thing how far each of its levels strays from the real surface, in the thing's own units; None for a plant
    tone: Any = None  # (copies, 4) what each copy's colour is times the thing's, None when they are all alike

    def __post_init__(self):
        self._trees: dict = {}
        if self.chance is None:
            self.chance = np.random.default_rng(len(self.M)).random(len(self.M), np.float32)

    def pick(self, eye, basis, fov: float, aspect: float, height: int, budget: int = BUDGET, outside: float = 0.0) -> Picked:
        """``basis``: (forward, right, up). ``fov``: the vertical angle in radians. ``outside``: the share of its triangles that a
        copy out of the picture gets, for one whose shadow may fall into it."""
        f, r, u = (np.asarray(x, np.float32) for x in basis)
        v = self.centre - np.asarray(eye, np.float32)
        ahead, R = v @ f, self.radius
        ty = np.tan(0.5 * fov) * MARGIN
        tx = ty * aspect
        see = ahead > -R
        see &= np.abs(v @ r) <= ahead * tx + R * np.sqrt(1 + tx * tx)
        see &= np.abs(v @ u) <= ahead * ty + R * np.sqrt(1 + ty * ty)
        rows = np.flatnonzero(see) if not outside else np.arange(len(see))
        if not len(rows):
            return Picked(np.zeros(0, np.uint32), np.ones(0, np.float32), [], 0, 1.0)
        away = np.maximum(np.linalg.norm(v[rows], axis=1) - 0.5 * R[rows], 0.05 * R[rows] + 1e-6)
        px = 0.5 * height / np.tan(0.5 * fov)
        want = 2.0 * self.area[rows] * (px / (EDGE_PX * away)) ** 2  # triangles of EDGE_PX this copy covers
        if outside:
            want[~see] *= outside
        of = np.searchsorted(self.first, rows, side="right") - 1
        nearest = np.maximum(np.linalg.norm(np.maximum(np.abs(v[rows]) - self.half[rows], 0.0), axis=1), 0.01 * R[rows] + 1e-6)
        strays = self.strays[of] * (px / nearest * self.size[rows])[:, None] / OFF_PX  # (1 is as far as a level may)
        hard = np.isfinite(strays[:, 0])
        if outside:
            strays[~see] *= np.sqrt(outside)
        speck = ~hard | (px * R[rows] / away < SPECK_PX)
        n = np.array([[self.steps[k][min(j, len(self.steps[k]) - 1)][1] for j in range(self.deep)] for k in range(len(self.steps))], np.float32)
        light = n[of, -1]

        def level(share, thin):
            w = want * share
            # the lightest level with enough triangles (half as many will do)
            lv = np.zeros(len(rows), np.int64)
            for j in range(1, self.deep):
                lv[np.where(hard, strays[:, j] * np.sqrt(share) <= 1.0, n[of, j] >= 0.5 * w) & (n[of, j] < n[of, j - 1])] = j
            return lv, np.where(thin, np.minimum(1.0, w / light), 1.0)

        def cost(share, thin):
            lv, keep = level(share, thin)
            return float((n[of, lv] * keep).sum())

        share, thin = 1.0, speck
        if cost(1.0, thin) > budget:
            if cost(1e-7, thin) > budget:  # even the lightest of everything is too much
                thin = np.ones(len(rows), bool)
            lo, hi = np.log(1e-7), 0.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if cost(np.exp(mid), thin) <= budget else (lo, mid)
            share = float(np.exp(lo))
        lv, keep = level(share, thin)
        stay = self.chance[rows] < keep
        rows, of, lv, keep = rows[stay], of[stay], lv[stay], keep[stay]
        key = of * self.deep + lv
        order = np.argsort(key, kind="stable")
        cut = np.flatnonzero(np.diff(key[order], prepend=-1))
        draws, total = [], 0
        for a, b in zip(cut, np.r_[cut[1:], len(order)], strict=True):
            at, tris = self.steps[int(of[order[a]])][int(lv[order[a]])]
            draws.append((at, tris, int(a), int(b - a)))
            total += tris * int(b - a)
        return Picked(rows[order].astype(np.uint32), np.minimum(keep[order] ** -0.5, MOST_GROWN).astype(np.float32), draws, total, share)

    def hit(self, o, d) -> tuple[float, int] | None:
        """(distance along ``d``, copy) of the nearest copy a ray meets, or None."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        v = self.centre - o
        along = v @ d / (d @ d)
        near = np.linalg.norm(v - along[:, None] * d, axis=1) <= self.radius * 1.001
        rows = np.flatnonzero(near & (along * np.linalg.norm(d) > -self.radius))
        rows = rows[np.abs(np.linalg.det(self.M[rows, :, :3].astype(float))) > 1e-18]
        of = np.searchsorted(self.first, rows, side="right") - 1
        best = None
        for k in np.unique(of):
            mine = rows[of == k]
            back = np.linalg.inv(self.M[mine, :, :3].astype(float))  # the ray as each copy sees it in its own space
            t, face, _ = self._rays(int(k)).ray(np.einsum("nij,nj->ni", back, o - self.M[mine, :, 3]), np.ascontiguousarray(back @ d), np.full(len(mine), np.inf))
            t = np.where(face >= 0, t, np.inf)
            i = int(np.argmin(t))
            if np.isfinite(t[i]) and (best is None or t[i] < best[0]):
                best = float(t[i]), int(mine[i])
        return best

    def _rays(self, k: int):
        """Thing ``k`` at its finest, ready for rays (made at the first one)."""
        if k not in self._trees:
            at, n = self.steps[k][0]
            use, t = np.unique(self.T[at:at + n], return_inverse=True)
            self._trees[k] = native.core("MeshBvh").MeshBvh(self.P[use].astype(np.float64), t.reshape(-1, 3).astype(np.int64))
        return self._trees[k]

    def beside(self, row: int) -> np.ndarray:
        """The copies that stand exactly where ``row`` does, itself too: the parts of one thing (a pod's shell, glass, lamp)."""
        near = 1e-4 * max(float(self.radius[row]), 1.0)
        return np.flatnonzero((np.abs(self.M - self.M[row]) <= near).all(axis=(1, 2)))

    def alone(self, rows) -> Picked:
        """These copies and no others, at their finest."""
        rows = np.asarray(rows, np.int64)
        of = np.searchsorted(self.first, rows, side="right") - 1
        draws = [(*self.steps[int(k)][0], i, 1) for i, k in enumerate(of)]
        return Picked(rows.astype(np.uint32), np.ones(len(rows), np.float32), draws, sum(n for _, n, _, _ in draws), 1.0)

    @cached_property
    def size(self) -> np.ndarray:
        """How many times as long a length can be in each copy as in its thing."""
        return np.linalg.norm(self.M[:, :, :3], axis=1).max(axis=1)

    @cached_property
    def strays(self) -> np.ndarray:
        """(things, levels) of ``off``, not a number for a plant."""
        out = np.full((len(self.steps), self.deep), np.nan, np.float32)
        for row, off in zip(out, self.off or (), strict=False):
            if off is not None:
                row[:] = [off[min(j, len(off) - 1)] for j in range(self.deep)]
        return out

    @property
    def deep(self) -> int:
        return max(len(x) for x in self.steps)


@dataclass
class Picked:
    """What to draw for one camera."""

    rows: np.ndarray  # the copies, draw after draw
    grown: np.ndarray  # how much larger each is drawn
    draws: list  # [(first triangle, triangles, first of rows, how many)]
    tris: int
    share: float  # of the triangles the picture asked for, 1 when the budget was enough


def closed(thing: Geometry, _how_many: int = 0) -> bool:
    """Whether a thing is all faces, which is what can be drawn this way."""
    return thing.count("prim") > 0 and bool(np.all(thing.prim_closed))


def make(many: list[Many], colours, normals) -> CopyDraw | None:
    """``colours(one)``: an (r, g, b) in 0..1 for each face of a :class:`Many`'s thing, and what the colour of each of its
    copies is times that (or None). ``normals(P, T)``: one a point."""
    many = [m for m in many if len(m.M) and tris_of(m.geo)]
    if not many:
        return None
    full = np.array([tris_of(m.geo) for m in many], float)
    most = np.minimum(_share(full, np.ones(len(many)), np.array([_size(m) for m in many]), KEPT), FINEST)

    def one(a):
        m, most = a
        T, own = m.geo.triangles()
        faces, tone = colours(m)
        P, T, rgb = np.asarray(m.geo.P, float), np.asarray(T, np.int64), _packed(faces)[np.asarray(own, np.int64)]
        counts, out = [max(int(most), LEAST)], []
        while counts[-1] > LEAST:
            counts.append(max(counts[-1] // STEP, LEAST))
        whole = len(T) <= counts[0]
        if whole:
            out.append((P, T, rgb, 0.0))
            counts = counts[1:]
        for p, t, src, off in levels(P, T, counts, rgb) if counts else ():
            if len(t) and (not out or len(t) < 0.7 * len(out[-1][1])):
                out.append((p, t, rgb[src], off))
        off = [x[3] for x in out]
        return [_piece(*x[:3], normals) for x in out], tone, None if None in off else off

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        made, own, off = zip(*pool.map(one, zip(many, most, strict=True)), strict=True)
    P, N, C, T, steps, v, t = [], [], [], [], [], 0, 0
    for pieces in made:
        rows = []
        for p, tri, nrm, c in pieces:
            P.append(p)
            N.append(nrm)
            C.append(c)
            T.append(tri + v)
            rows.append((t, len(tri)))
            v, t = v + len(p), t + len(tri)
        steps.append(rows)
    centre, radius, halves, area, lo, hi = [], [], [], [], np.full(3, np.inf), np.full(3, -np.inf)
    for m, pieces in zip(many, made, strict=True):
        A, at = m.M[:, :, :3], m.M[:, :, 3]
        p, tri = pieces[0][0].astype(float), pieces[0][1]
        a, b = p.min(0), p.max(0)
        c = np.einsum("nij,j->ni", A, 0.5 * (a + b)) + at
        s = np.cbrt(np.abs(np.linalg.det(A)))
        half = np.einsum("nij,j->ni", np.abs(A), 0.5 * (b - a))
        q = p[tri]
        centre.append(c)
        radius.append(np.linalg.norm(half, axis=1))
        halves.append(half)
        area.append(s * s * 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum())
        lo, hi = np.minimum(lo, (c - half).min(0)), np.maximum(hi, (c + half).max(0))
    f = lambda x: np.concatenate(x).astype(np.float32)  # noqa: E731
    tone = None
    if any(x is not None for x in own):
        tone = np.ones((sum(len(m.M) for m in many), 4), np.float32)
        tone[:, :3] = f([np.ones((len(m.M), 3)) if x is None else x for m, x in zip(many, own, strict=True)])
    return CopyDraw(f(P), f(N), f(C), np.concatenate(T).astype(np.uint32), steps, f([m.M for m in many]),
                    np.cumsum([0, *(len(m.M) for m in many)]), f(centre), f(radius), f(halves), f(area), np.array([lo, hi], np.float32), off=list(off), tone=tone)


def _packed(rgb) -> np.ndarray:
    q = (np.clip(np.asarray(rgb, float), 0, 1) * 255 + 0.5).astype(np.int64)
    return q[:, 0] | q[:, 1] << 8 | q[:, 2] << 16


def _folded(P, T) -> np.ndarray:
    """The points whose faces look opposite ways: a thin slab whose two sides became one, where a mean normal says nothing."""
    q = np.asarray(P, float)[T]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    at, a = T.ravel(), np.repeat(np.linalg.norm(n, axis=1), 3)
    whole = np.bincount(at, a, minlength=len(P))
    net = np.linalg.norm([np.bincount(at, np.repeat(n[:, k], 3), minlength=len(P)) for k in range(3)], axis=0)
    return net < 0.4 * whole  # (0.58 at the corner of a box)


def _piece(P, T, rgb, normals):
    """(points, triangles, normals, colours) with a point for each colour it has."""
    N = np.array(normals(np.asarray(P, np.float32), T), np.float32)
    N[_folded(P, T)] = 0.0  # (the view then shades each face by the way it lies)
    both, new = np.unique(T.ravel() << 24 | np.repeat(rgb, 3), return_inverse=True)
    at = both >> 24
    return np.asarray(P, np.float32)[at], new.reshape(-1, 3), N[at], (both & 0xFFFFFF).astype(np.float32)
