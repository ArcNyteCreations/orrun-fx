# SPDX-License-Identifier: GPL-3.0-or-later
"""Thick wood as a field: every branch a chain of round cones that flow into each other where they fork, root ridges at the
foot, and bark pressed into the distance itself. Bakes to a brick store with its colour."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import KDTree

from ..core import values as V
from . import bark
from .skeleton import Skeleton, carried, outward
from .species import Species

NEAR = 7  # pieces looked at for a point


class WoodField:
    """The signed distance to the wood of ``sk`` thicker than ``thinnest`` (radius, m)."""

    def __init__(self, s: Species, sk: Skeleton, thinnest: float, seed: int = 0, barked: bool = True, extra=None, step: float = 0.003):
        self.s, self.barked, self.extra, self.step = s, barked, extra, step
        self.random = float(np.random.default_rng([int(seed) & 0x7FFFFFFF, 76]).uniform())
        par = sk.parent
        has = np.flatnonzero((par >= 0) & (sk.R >= thinnest))
        if not len(has):
            has = np.flatnonzero(par >= 0)[:1]
        # a branch's first piece starts as thick as the branch, not as the trunk it leaves
        ra = np.where(sk.main[has], sk.R[par[has]], np.minimum(sk.R[par[has]], sk.R[has] * 1.25))
        self.a, self.b, self.ra, self.rb = sk.P[par[has]], sk.P[has], ra, sk.R[has]
        path = sk.path_length()
        self.pa, self.pb = path[par[has]], path[has]
        d = sk.dirs()[has]
        self.d, self.side = d, carried(sk.side[has], d)
        self.up = np.cross(self.d, self.side)
        start = np.where(sk.main & (par >= 0), 0, np.arange(len(sk)) + 1)
        self.axis = outward(par, start, lambda above, own: np.where(own > 0, own, above))[has]
        self.trunk = sk.order[has] == 0
        L = np.linalg.norm(self.b - self.a, axis=1)
        n = np.maximum(1, np.ceil(L / np.maximum(0.7 * np.minimum(self.ra, self.rb), 1e-4)).astype(np.int64))
        n = np.minimum(n, 40)
        who = np.repeat(np.arange(len(has)), n)
        f = (np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
        c = self.a[who] + (self.b - self.a)[who] * f[:, None]
        r = self.ra[who] + (self.rb - self.ra)[who] * f
        self.most = float(r.max())
        # nearest surface, not nearest axis: thicker pieces come first through a fourth coordinate
        self.tree, self.who = KDTree(np.column_stack([c, np.sqrt(np.maximum(self.most**2 - r**2, 0.0))])), who
        self.h, self.depth, self.colour = bark.height(s), bark.depth(s), None
        self.lo = np.minimum(self.a - self.ra[:, None], self.b - self.rb[:, None]).min(0) - 0.02
        self.hi = np.maximum(self.a + self.ra[:, None], self.b + self.rb[:, None]).max(0) + 0.02
        W = s.wood
        self.ridges = int(W.roots) if W.flare > 1.05 and s.form == "tree" else 0

    def bounds(self):
        return self.lo, self.hi

    def plain(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The distance without bark, and ``wood`` (along, round, radius) of the nearest branch."""
        p = np.asarray(p, float).reshape(-1, 3)
        k = min(NEAR, len(self.who))
        _, i = self.tree.query(np.column_stack([p, np.zeros(len(p))]), k=k, workers=-1)
        j = self.who[i.reshape(len(p), k)]
        a, b = self.a[j], self.b[j]
        ab, ap = b - a, p[:, None] - a
        t = np.clip(np.sum(ap * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-18), 0.0, 1.0)
        r = self.ra[j] + (self.rb[j] - self.ra[j]) * t
        off = ap - ab * t[..., None]
        d = np.linalg.norm(off, axis=-1) - r
        m = np.argmin(d, 1)
        row = np.arange(len(p))
        d1, jm, tm, rm = d[row, m], j[row, m], t[row, m], r[row, m]
        # the nearest other branch flows into it: a collar
        other = np.where(self.axis[j] == self.axis[jm][:, None], np.inf, d)
        o = np.argmin(other, 1)
        d2 = other[row, o]
        w = np.maximum(0.7 * np.minimum(rm, r[row, o]), 1e-5)
        h = np.clip(1.0 - np.abs(d1 - np.where(np.isfinite(d2), d2, 1e9)) / w, 0.0, 1.0)
        out = np.minimum(d1, d2) - h * h * w * 0.25
        q = off[row, m]
        turn = np.arctan2(np.sum(q * self.up[jm], 1), np.sum(q * self.side[jm], 1)) / (2 * np.pi)
        wood = np.column_stack([self.pa[jm] + (self.pb - self.pa)[jm] * tm, turn, rm])
        if self.ridges:
            W = self.s.wood
            z = np.clip(1.0 - wood[:, 0] / max(W.flare_height, 1e-3), 0.0, 1.0) ** 2 * self.trunk[jm]
            wave = np.cos(turn * 2 * np.pi * self.ridges + 1.7 * np.sin(turn * 2 * np.pi + 9.0 * self.random))
            out = out - z * rm * 0.22 * wave * (W.flare - 1.0) / 0.5
        return out, wood

    def _values(self, values, wood: np.ndarray) -> list[np.ndarray]:
        """``values`` at places on the bark. Points above and below one spot of the surface share it, so each spot (``step``
        wide) is worked out once, on several threads."""
        r = np.exp(np.round(np.log(np.maximum(wood[:, 2], 1e-5)) * 24.0) / 24.0)
        k = np.column_stack([np.round(wood[:, 0] / self.step), np.round(wood[:, 1] * 2 * np.pi * r / self.step), np.round(np.log(r) * 24.0)]).astype(np.int64)
        key = (k[:, 0] + (1 << 20)) << 40 | (k[:, 1] + (1 << 20)) << 16 | (k[:, 2] + (1 << 14))
        _, first, back = np.unique(key, return_index=True, return_inverse=True)
        spots = bark.around(*wood[first].T)
        parts = np.array_split(np.arange(len(spots)), max(1, min(len(spots) // 30_000, 64)))
        run = lambda i: V.evaluate(values, len(i), {"wood": spots[i], "obj_random": np.full(len(i), self.random)})  # noqa: E731
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            got = list(pool.map(run, parts))
        return [np.concatenate([g[n] for g in got])[back] for n in range(len(values))]

    def pattern(self, wood: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, dep = self._values([self.h, self.depth], wood)
        return h, dep

    def distance(self, p: np.ndarray) -> np.ndarray:
        d, wood = self.plain(p)
        if self.barked:
            m = np.flatnonzero((d > -self.s.wood.bark_depth - 5.0 * self.step) & (d < 5.0 * self.step))
            if len(m):
                h, dep = self.pattern(wood[m])
                d[m] += (1.0 - h) * dep
        if self.extra is not None:
            d = self.extra(np.asarray(p, float).reshape(-1, 3), d)
        return d

    def colours(self, p: np.ndarray) -> np.ndarray:
        """Linear RGB of the bark at ``p``."""
        _, wood = self.plain(p)
        if self.colour is None:
            self.colour = bark.colour(self.s, self.h)
        return np.clip(self._values([self.colour], wood)[0], 0.0, 1.0)


def bake(s: Species, sk: Skeleton, cell: float, seed: int = 0, thinnest: float | None = None, colour: bool = True, extra=None, paint=None):
    """The wood thicker than ``thinnest`` (two cells, when nothing is said) as a brick store. ``paint(p, rgb) -> rgb`` changes
    the baked colour (moss, char, bare wood)."""
    from ..unified.bricks import BRICK, BrickStore, TileChannel
    from ..unified.budget import samples_on
    from .foliage import tubes

    thinnest = 2.0 * cell if thinnest is None else thinnest
    fld = WoodField(s, sk, thinnest, seed, extra=extra, step=0.6 * cell)
    st = BrickStore.from_distance(fld.distance, fld.bounds(), cell, name=f"{s.name} wood", edges=None, lipschitz=1.25)
    if colour:
        fat = sk.R >= thinnest
        P, T, *_ = tubes(sk, 16, fat if fat[sk.parent >= 0].any() else None)
        r = 8
        p, f = samples_on((P, T), st, BRICK * cell / r / 1.6)
        e = cell * 0.5  # onto the surface itself, along the slope of the distance
        g = np.stack([fld.plain(p + e * u)[0] - fld.plain(p - e * u)[0] for u in np.eye(3)], -1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        for _ in range(2):
            d = fld.distance(p)
            p = p - g * np.clip(d, -4 * cell, 4 * cell)[:, None]
        ok = np.abs(fld.distance(p)) < 1.5 * cell
        p, f = p[ok], f[ok]
        rgb = fld.colours(p)
        if paint is not None:
            rgb = np.clip(paint(p, rgb), 0.0, 1.0)
        srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-9) ** (1 / 2.4) - 0.055)
        st.bake_tiles(TileChannel("colour", "bc7", r, "srgb"), p, f, srgb * 255.0, iters=8)
    return st, thinnest
