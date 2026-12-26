# SPDX-License-Identifier: GPL-3.0-or-later
"""What things are scattered on: a terrain, the skin of a mesh, the length of a curve, or the inside of a closed mesh.

Each offers candidate places at a density, always the same ones for the same seed, with an id that stays with the place
when the density, the box or a rule changes. ``Spots.know`` holds what is known of each place by name (``height``,
``slope``, ``facing``, ``water``, ``wetness``, a terrain's materials, any attribute of a mesh, any map of the user's), and
that is what rules ask for."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..terrain.fmath import hash2, rehash, unit

MOST = 20_000_000  # candidate places at once


class ScatterError(ValueError):
    """A scatter that cannot be done (the message says why)."""


@dataclass
class Spots:
    P: np.ndarray
    N: np.ndarray
    id: np.ndarray  # stays the same for a place whatever else is changed
    know: dict[str, np.ndarray] = field(default_factory=dict)
    key: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint64))  # 32 random bits of each place
    along: np.ndarray | None = None  # the way a curve runs there

    def __len__(self):
        return len(self.P)

    def take(self, keep) -> Spots:
        return Spots(self.P[keep], self.N[keep], self.id[keep], {k: v[keep] for k, v in self.know.items()}, self.key[keep],
                     None if self.along is None else self.along[keep])


def _facing(N):
    """The way a slope looks, degrees clockwise from north (+y)."""
    return np.degrees(np.arctan2(N[:, 0], N[:, 1])) % 360.0


def _plain(P, N) -> dict:
    return {"height": P[:, 2], "slope": np.degrees(np.arccos(np.clip(N[:, 2], -1, 1))), "facing": _facing(N)}


def _enough(n: float, what: str) -> None:
    if n > MOST:
        raise ScatterError(f"{what}: {n:,.0f} places is over the most of {MOST:,}. Lower the density or scatter a smaller area")


class Ground:
    """Flat ground at one height, and the parent of everything that is a height over x and y."""

    def __init__(self, box=(-10.0, -10.0, 10.0, 10.0), height: float = 0.0, maps=None, wetness: float = 0.0):
        self.wet = float(wetness)
        self.box, self.z, self.maps = tuple(float(v) for v in box), float(height), maps

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray, dict]:
        P = np.stack([x, y, np.full(len(x), self.z)], 1)
        N = np.tile([0.0, 0.0, 1.0], (len(x), 1))
        return P, N, _plain(P, N) | {"under_water": np.zeros(len(P)), "wetness": np.full(len(P), self.wet)}

    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(x1 - x0, 0.0) * max(y1 - y0, 0.0)

    def places(self, density: float, seed: int, even: bool = True, first=None, reach=None) -> Spots:
        """One place in every cell of the world, so moving the box or tiling the land changes nothing inside it.
        ``even``: spread out; otherwise wholly by chance, with bare spots and crowds. ``first(x, y)``: a quick look that says
        which places cannot be kept anyway, before the ground is asked about them. ``reach``: (eye, metres): nothing further
        away is wanted, so a small part of a very large land costs no more than that part."""
        x0, y0, x1, y1 = self.box
        if reach is not None:
            (ex, ey), r = reach[0][:2], reach[1]
            x0, y0, x1, y1 = max(x0, ex - r), max(y0, ey - r), min(x1, ex + r), min(y1, ey + r)
        _enough(max(x1 - x0, 0.0) * max(y1 - y0, 0.0) * density, "Scatter")
        Q, ids, h = nested((x0, y0), (x1, y1), density, seed, even)
        x, y = Q[:, 0], Q[:, 1]
        keep = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        if first is not None:
            keep[keep] = first(x[keep], y[keep])
        P, N, know = self.at(x[keep], y[keep])
        return Spots(P, N, ids[keep], know, h[keep])


TOP = 65536.0  # m: the widest cells, from which all smaller ones are halved
FINEST = 30


def nested(lo, hi, density: float, seed: int, even: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places at random in the cells that meet a box of 2 or 3 dimensions: (places, ids, random bits). A denser set holds all the
    places of a thinner one, under the same ids.

    ``even``: cells are halved again and again; a cell passes its place on to the half that holds it, and the other halves get
    one of their own, so there is one place in each cell and between two sizes of cell some of the halves have theirs. Otherwise
    each size of cell adds places by chance, which together are as random as rain."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dim = len(lo)
    halves = 1 << dim
    none = np.zeros((0, dim)), np.zeros(0, np.int64), np.zeros(0, np.uint64)
    if not density > 0 or not (hi > lo).all():
        return none
    full = lambda n: (2.0**n / TOP) ** dim  # places a cell of size n makes  # noqa: E731
    last = int(np.clip(np.ceil(np.log2(TOP * density ** (1.0 / dim))), 0, FINEST))
    part = density / full(last)  # how many of the cells of the last size have a place
    if part > 1.0 + 1e-9:
        raise ScatterError("these places are too dense. Lower the density")
    bits = 54 // dim  # of an id for each way; 9 more hold the cell's size and which of its places it is

    def cells(n):
        c = TOP / 2.0**n
        a, b = np.floor(lo / c).astype(np.int64) & ~1, np.floor(hi / c).astype(np.int64) | 1  # (whole families of halves)
        if np.abs([a, b]).max() >= 1 << (bits - 1):
            raise ScatterError("this is too far from the middle of the world for places so close together")
        I = np.stack([g.ravel() for g in np.meshgrid(*(np.arange(p, q + 1) for p, q in zip(a, b, strict=True)), indexing="ij")], 1)
        return c, a, b - a + 1, I

    def chance(I, n, salt):
        h = hash2(I[:, 0], I[:, 1], seed, salt + 64 * n)
        return hash2(h.astype(np.int64), I[:, 2], seed, salt) if dim > 2 else h

    def name(I, n, k=0):
        out = np.zeros(len(I), np.int64)
        for d in range(dim):
            out = out << bits | (I[:, d] & ((1 << bits) - 1))
        return out << 9 | n << 4 | k

    spot = lambda I, h, c: (I + np.stack([unit(rehash(h, 1 + d)) for d in range(dim)], 1)) * c  # noqa: E731
    if not even:
        out = []
        for n in range(last + 1):
            c, _, _, I = cells(n)
            mean = (min(density, full(n)) - (full(n - 1) if n else 0.0)) * c**dim
            most = 1.0 - (0.5**dim if n else 0.0)
            how = _poisson(unit(chance(I, n, 11)), most)
            for k in range(int(how.max(initial=0))):
                J = I[how > k]
                h = chance(J, n, 1000 + k)
                on = unit(rehash(h, 9)) * most < mean  # (thinned, so that more density only adds)
                out.append((spot(J[on], h[on], c), name(J[on], n, k), rehash(h[on], 5)))
        if not out:
            return none
        P, ids, bit = (np.concatenate(v) for v in zip(*out, strict=True))
        return P, ids, bit
    at, who, key = none
    big, pa, pn = key, who, ()  # (of the cells one size up)
    for n in range(last + 1):
        c, a, size, I = cells(n)
        h = chance(I, n, 31)
        P, ids, bit = spot(I, h, c), name(I, n), rehash(h, 5)
        if n:
            up = I >> 1
            j = np.ravel_multi_index(tuple((up - pa).T), pn)
            mine = (np.floor(at[j] / c).astype(np.int64) == I).all(1)
            if n == last and part < 1.0:  # the emptier halves of a cell wait their turn
                want = np.clip((part * halves - 1.0) / (halves - 1), 0.0, 1.0) * (halves - 1)
                turn = np.zeros(len(I), np.int64)
                wait = np.where(mine, -1.0, unit(rehash(h, 7)))
                for q in range(halves):
                    S = (up << 1) + [(q >> d) & 1 for d in range(dim)]
                    turn += wait[np.ravel_multi_index(tuple((S - a).T), tuple(size))] < wait
                some = unit(rehash(big[j], 8))
                on = mine | (turn <= np.floor(want + some))
            else:
                on = np.ones(len(I), bool)
            P, ids, bit = np.where(mine[:, None], at[j], P), np.where(mine, who[j], ids), np.where(mine, key[j], bit)
            if n == last:
                return P[on], ids[on], bit[on]
        elif n == last:
            on = unit(rehash(h, 9)) < part
            return P[on], ids[on], bit[on]
        at, who, key, big, pa, pn = P, ids, bit, h, a, tuple(size)
    return none


def _poisson(u, mean):
    """How many, by chance, when ``mean`` is usual; ``u`` 0..1 picks."""
    p = c = np.exp(-mean)
    out = np.zeros(len(u), int)
    for k in range(1, 13):
        out += u >= c
        p = p * mean / k
        c = c + p
    return out


class Land(Ground):
    """A terrain. Knows its height, slope, water, wetness, flow, how deep a hollow is, snow, rain and materials."""

    CHUNK = 200_000

    def __init__(self, terrain, box=None, detail: float = 0.5, maps=None, sheet=None):
        """``detail``: metres over which slope is measured. ``sheet(x, y)`` gives the height things stand on where that is
        not the terrain's own (a finer ground)."""
        super().__init__(box or terrain.extent(), 0.0, maps)
        self.t, self.detail, self.sheet, self._grids = terrain, detail, sheet, None

    def grids(self) -> dict:
        """Slow-changing facts, worked out once on the terrain's own grid: hollow depth, wetness, distance to water."""
        if self._grids is None:
            from scipy import ndimage as nd

            x0, y0, x1, y1 = self.t.extent()
            cell = max(self.t.cell, (x1 - x0) / 1024.0)
            i0, j0 = math.floor(x0 / cell), math.floor(y0 / cell)
            r = self.t.raster(i0, j0, math.ceil(x1 / cell) - i0 + 1, math.ceil(y1 / cell) - j0 + 1, cell, surface=False)
            h = r["height"]
            self._frame = (i0, j0, cell)
            wide = max(3, int(round(min(120.0, 0.12 * h.shape[0] * cell) / cell)) | 1)
            around = nd.gaussian_filter(h, wide / 2.0, mode="nearest")
            g = np.hypot(*np.gradient(h, cell))
            area = r["area"]
            wet = np.log(np.maximum(area / cell, 1.0) / np.maximum(g, 0.02))  # the topographic wetness index
            pool = np.isfinite(r["water"]) & (r["water"] > h + 0.05)
            river = area > 2.0e5
            away = nd.distance_transform_edt(~(pool | river)) * cell if (pool | river).any() else np.full(h.shape, 1e6)
            self._grids = {"hollow": np.maximum(around - h, 0.0), "wetness": np.clip((wet - 6.5) / 7.0, 0.0, 1.0), "to_water": away}
        return self._grids

    def _grid(self, name, x, y):
        from ..terrain.fmath import bilinear

        g = self.grids()
        i0, j0, cell = self._frame
        return bilinear(g[name], np.asarray(x, float) / cell - i0, np.asarray(y, float) / cell - j0)

    def knows(self, name: str, x, y):
        """One fact by name, for maps that fill from the land (None: not known)."""
        if name in ("hollow", "wetness", "to_water"):
            return self._grid(name, x, y)
        if name in ("height", "slope", "flow", "water"):
            from ..terrain.scatter import point_layers

            L = point_layers(self.t, x, y, max(self.detail, self.t.cell * 0.5))
            if name == "flow":
                return np.log10(np.maximum(L["area"], 1.0))
            return np.isfinite(L["water"]) * 1.0 if name == "water" else L[name]
        return None

    def at(self, x, y):
        from ..terrain.core import MATERIALS
        from ..terrain.scatter import point_layers

        Ps, Ns, knows = [], [], []
        for a in range(0, max(len(x), 1), self.CHUNK):
            u, v = x[a : a + self.CHUNK], y[a : a + self.CHUNK]
            L = point_layers(self.t, u, v, self.detail)
            z = L["height"] if self.sheet is None else np.asarray(self.sheet(u, v), float)
            Ps.append(np.stack([u, v, z], 1))
            Ns.append(L["normal"])
            wet = np.isfinite(L["water"])
            k = {"height": L["height"], "slope": L["slope"], "facing": _facing(L["normal"]), "curvature": L["curvature"],
                 "flow": np.log10(np.maximum(L["area"], 1.0)), "under_water": np.where(wet, L["water"] - L["height"], 0.0),
                 "snow": L["snow"], "rain": L["rain"]}
            k |= {name: L["materials"][:, i] for i, name in enumerate(MATERIALS) if name not in k}
            k |= {name: self._grid(name, u, v) for name in ("hollow", "wetness", "to_water")}
            knows.append(k)
        return np.concatenate(Ps), np.concatenate(Ns), {k: np.concatenate([d[k] for d in knows]) for k in knows[0]}


class Skin:
    """The surface of a mesh: its attributes are known by their names."""

    def __init__(self, points, triangles, attrs: dict | None = None, smooth: bool = True, maps=None):
        self.P, self.T = np.asarray(points, float), np.asarray(triangles, np.int64)
        self.attrs, self.maps = dict(attrs or {}), maps
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        self.face, self.size = n / np.maximum(size, 1e-300)[:, None], 0.5 * size
        self.N = None
        if smooth and len(self.P):
            v = np.zeros_like(self.P)
            for k in range(3):
                np.add.at(v, self.T[:, k], n)
            self.N = v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]

    def area(self) -> float:
        return float(self.size.sum())

    def places(self, density: float, seed: int, even: bool = True, first=None, reach=None) -> Spots:
        """How many a triangle holds only grows with the density, and its first places stay where they are."""
        want = self.size * density
        if reach is not None:
            c = self.P[self.T]
            mid = c.mean(1)
            wide = np.linalg.norm(c - mid[:, None], axis=2).max(1)
            want = np.where(np.linalg.norm(mid - np.asarray(reach[0], float), axis=1) <= wide + reach[1], want, 0.0)
        _enough(want.sum(), "Scatter")
        f = np.arange(len(self.T), dtype=np.int64)  # (numpy 1 on Windows counts in 32 bits, and the ids below need more)
        if even:  # neighbours take turns: golden steps along a walk that keeps near triangles together
            u = np.empty(len(f))
            u[self._walk()] = (np.arange(len(f)) * 0.6180339887498949 + unit(hash2(np.zeros(1, int), np.zeros(1, int), seed, 5))[0]) % 1.0
        else:
            u = unit(hash2(f, 0 * f, seed, 5))
        whole = np.floor(want)
        n = (whole + (u < want - whole)).astype(np.int64)
        t = np.repeat(f, n)
        k = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
        h = hash2(t, k, seed, 21)
        a, b = unit(rehash(h, 1)), unit(rehash(h, 2))
        if even:  # many in one triangle: each next one falls in the widest gap
            g = hash2(t, 0 * t, seed, 22)
            a, b = (unit(rehash(g, 1)) + (k + 1) * 0.7548776662466927) % 1.0, (unit(rehash(g, 2)) + (k + 1) * 0.5698402909980532) % 1.0
        u, v = np.sqrt(a), b
        w = np.stack([1 - u, u * (1 - v), u * v], 1)
        P = np.einsum("nk,nkd->nd", w, self.P[self.T[t]]) if len(t) else np.zeros((0, 3))
        N = np.einsum("nk,nkd->nd", w, self.N[self.T[t]]) if self.N is not None and len(t) else self.face[t]
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
        return Spots(P, N, t << 24 | k, self._know(P, N, t, w), rehash(h, 3))

    def _walk(self) -> np.ndarray:
        """The triangles in an order in which those near each other come near each other (a Z curve through their middles)."""
        c = self.P[self.T].mean(1)
        lo = c.min(0) if len(c) else np.zeros(3)
        q = ((c - lo) / max(float(np.ptp(c, axis=0).max()) if len(c) else 1.0, 1e-300) * 0xFFFFF).astype(np.uint64)
        code = np.zeros(len(c), np.uint64)
        for b in range(20):
            for d in range(3):
                code |= ((q[:, d] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + d)
        return np.argsort(code, kind="stable")

    def _know(self, P, N, t, w) -> dict:
        know = _plain(P, N) | {"under_water": np.zeros(len(P))}
        for name, a in self.attrs.items():
            a = np.asarray(a, float)
            if a.ndim == 1 and len(a) == len(self.P):
                know[name] = (w * a[self.T[t]]).sum(1)
            elif a.ndim == 1 and len(a) == len(self.T):
                know[name] = a[t]
        return know

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray, dict]:
        """The top of the surface straight above or below each place; beside it, its nearest corner."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not len(self.T):
            raise ScatterError("the surface has no faces")
        from .under import top

        _z, t, w = top(self.P, self.T, x, y, on_face=True)
        off = np.flatnonzero(t < 0)
        if len(off):
            from scipy.spatial import KDTree

            used, first = np.unique(self.T, return_index=True)
            near = first[KDTree(self.P[used, :2]).query(np.stack([x[off], y[off]], 1))[1]]
            t[off], w[off] = near // 3, np.eye(3)[near % 3]
        A = self.P[self.T]
        P = np.einsum("nk,nkd->nd", w, A[t])
        N = np.einsum("nk,nkd->nd", w, self.N[self.T[t]]) if self.N is not None else self.face[t]
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
        return P, N, self._know(P, N, t, w)


class Along:
    """The length of curves. Density is places a metre.

    Spread evenly, all the places of a curve are laid anew when their number changes, so they get new ids then: a change made by
    hand waits for the row it was made in and never lands on another thing. By chance, a denser set holds the thinner one."""

    def __init__(self, curves, up=(0.0, 0.0, 1.0), maps=None):
        self.curves = [np.asarray(c, float) for c in curves if len(c) > 1]
        self.up, self.maps = np.asarray(up, float), maps

    def area(self) -> float:
        return float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in self.curves))

    def places(self, density: float, seed: int, even: bool = True, first=None, reach=None) -> Spots:
        Ps, Ds, ids, part, hs = [], [], [], [], []
        _enough(self.area() * density, "Scatter")
        # short curves take turns, so that all of them together have as many places as they should
        turn = (0.5 + np.arange(len(self.curves)) * 0.6180339887498949) % 1.0
        for i, c in enumerate(self.curves):
            e = np.diff(c, axis=0)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(e, axis=1))])
            want = s[-1] * density
            n = int(want) + (want % 1.0 >= turn[i])
            k = np.arange(n, dtype=np.int64)
            h = hash2(k, 0 * k + i, seed, 41)
            at = (k + 0.5) / max(n, 1) * s[-1] if even else unit(rehash(h, 1)) * s[-1]
            j = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(e) - 1)
            t = (at - s[j]) / np.maximum(s[j + 1] - s[j], 1e-12)
            Ps.append(c[j] + e[j] * t[:, None])
            Ds.append(e[j] / np.maximum(np.linalg.norm(e[j], axis=1), 1e-12)[:, None])
            ids.append((i << 40 | ((n & 0xFFFF) << 24 if even else 0)) | k)
            part.append(at / max(s[-1], 1e-12))
            hs.append(rehash(h, 3))
        P, D = (np.concatenate(v) if v else np.zeros((0, 3)) for v in (Ps, Ds))
        N = self.up - (D @ self.up)[:, None] * D
        size = np.linalg.norm(N, axis=1)
        N = np.where(size[:, None] > 1e-6, N / np.maximum(size, 1e-12)[:, None], [1.0, 0.0, 0.0])
        none = np.zeros(0)
        return Spots(P, N, np.concatenate(ids) if ids else none.astype(np.int64), _plain(P, N) | {"along": np.concatenate(part) if part else none},
                     np.concatenate(hs) if hs else none.astype(np.uint64), D)  # fmt: skip


class Within:
    """The inside of a closed mesh. Density is places a cubic metre."""

    def __init__(self, points, triangles, maps=None):
        self.P, self.T, self.maps = np.asarray(points, float), np.asarray(triangles, np.int64), maps

    def area(self) -> float:
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)

    def places(self, density: float, seed: int, even: bool = True, first=None, reach=None) -> Spots:
        lo, hi = self.P.min(0), self.P.max(0)
        _enough(np.prod(np.maximum(hi - lo, 1e-9)) * density, "Scatter")
        P, i, h = nested(lo, np.maximum(hi, lo + 1e-9), density, seed, even)
        on = self._inside(P)
        P, i, h = P[on], i[on], h[on]
        N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
        return Spots(P, N, i, _plain(P, N), h)

    def _inside(self, P) -> np.ndarray:
        """Straight up from each place: an odd number of crossings is inside."""
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        hits = np.zeros(len(P), int)
        order = np.argsort(P[:, 0])
        xs = P[order, 0]
        for p, q, r in zip(a, b, c, strict=True):
            det = (q[1] - r[1]) * (p[0] - r[0]) + (r[0] - q[0]) * (p[1] - r[1])
            if abs(det) < 1e-18:
                continue
            i = order[np.searchsorted(xs, min(p[0], q[0], r[0])) : np.searchsorted(xs, max(p[0], q[0], r[0]))]
            x, y = P[i, 0], P[i, 1]
            u = ((q[1] - r[1]) * (x - r[0]) + (r[0] - q[0]) * (y - r[1])) / det
            v = ((r[1] - p[1]) * (x - r[0]) + (p[0] - r[0]) * (y - r[1])) / det
            on = (u >= 0) & (v >= 0) & (u + v < 1)
            z = u * p[2] + v * q[2] + (1 - u - v) * r[2]
            hits[i[on & (z > P[i, 2])]] += 1
        return hits % 2 == 1
