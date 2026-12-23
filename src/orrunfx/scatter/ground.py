# SPDX-License-Identifier: GPL-3.0-or-later
"""What things are scattered on: a terrain, the skin of a mesh, the length of a curve, or the inside of a closed mesh.

Each offers candidate places at a density, always the same ones for the same seed, with an id that stays with the place
when the density, the box or a rule changes. ``Spots.know`` holds what is known of each place by name (``height``,
``slope``, ``facing``, ``water``, ``wetness``, a terrain's materials, any attribute of a mesh, any map of the user's), and
that is what rules ask for."""

from __future__ import annotations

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
    key: np.ndarray | None = None  # 32 random bits of each place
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

    def places(self, density: float, seed: int, even: bool = True, first=None) -> Spots:
        """One place in every cell of the world, so moving the box or tiling the land changes nothing inside it.
        ``even``: spread out; otherwise wholly by chance, with bare spots and crowds. ``first(x, y)``: a quick look that says
        which places cannot be kept anyway, before the ground is asked about them."""
        x0, y0, x1, y1 = self.box
        many = 1 if even else 4
        cell = (many / max(density, 1e-9)) ** 0.5
        _enough(self.area() * density, "Scatter")
        i = np.arange(int(np.floor(x0 / cell)), int(np.floor(x1 / cell)) + 1)
        j = np.arange(int(np.floor(y0 / cell)), int(np.floor(y1 / cell)) + 1)
        I, J = (a.ravel() for a in np.meshgrid(i, j))
        out = []
        for k in range(1 if even else 13):  # by chance: a Poisson number of places in each cell
            h = hash2(I, J, seed, 31 + k)
            on = slice(None) if even else k < _poisson(unit(hash2(I, J, seed, 11)), many)
            a, b, h = I[on], J[on], h[on]
            x, y = (a + unit(rehash(h, 1))) * cell, (b + unit(rehash(h, 2))) * cell
            keep = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            if first is not None:
                keep[keep] = first(x[keep], y[keep])
            out.append((x[keep], y[keep], ((a[keep].astype(np.int64) & 0x3FFFFFF) << 30 | (b[keep].astype(np.int64) & 0x3FFFFFF) << 4 | k), rehash(h[keep], 3)))
        x, y, i, h = (np.concatenate(c) for c in zip(*out, strict=True))
        P, N, know = self.at(x, y)
        return Spots(P, N, i, know, h)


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

            r = self.t.solve()
            h, cell = np.asarray(r.height, float), self.t.cell
            wide = max(3, int(round(min(120.0, 0.12 * h.shape[0] * cell) / cell)) | 1)
            around = nd.gaussian_filter(h, wide / 2.0, mode="nearest")
            g = np.hypot(*np.gradient(h, cell))
            area = np.exp(np.asarray(r.extra["log_area"], float))
            wet = np.log(np.maximum(area / cell, 1.0) / np.maximum(g, 0.02))  # the topographic wetness index
            fill = np.asarray(r.extra["water_fill"], float)
            pool = np.isfinite(fill) & (fill > h + 0.05)
            river = area > 2.0e5
            away = nd.distance_transform_edt(~(pool | river)) * cell if (pool | river).any() else np.full(h.shape, 1e6)
            self._grids = {"hollow": np.maximum(around - h, 0.0), "wetness": np.clip((wet - 6.5) / 7.0, 0.0, 1.0), "to_water": away}
        return self._grids

    def _grid(self, name, x, y):
        from ..terrain.fmath import bilinear

        gx, gy = self.t.solve().grid_xy(x, y)
        return bilinear(self.grids()[name], gx, gy)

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

    def places(self, density: float, seed: int, even: bool = True, first=None) -> Spots:
        want = self.size * density
        _enough(want.sum(), "Scatter")
        f = np.arange(len(self.T))
        if even:  # the running total of area decides how many a triangle holds, so small triangles share fairly
            total = np.concatenate([[0.0], np.cumsum(want)]) + unit(hash2(np.zeros(1, int), np.zeros(1, int), seed, 5))[0]
            n = np.diff(np.floor(total)).astype(np.int64)
        else:
            u = unit(hash2(f, 0 * f, seed, 5))
            whole = np.floor(want)
            n = (whole + (u < want - whole)).astype(np.int64)
        t = np.repeat(f, n)
        k = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
        h = hash2(t, k, seed, 21)
        u, v = np.sqrt(unit(rehash(h, 1))), unit(rehash(h, 2))
        w = np.stack([1 - u, u * (1 - v), u * v], 1)
        P = np.einsum("nk,nkd->nd", w, self.P[self.T[t]]) if len(t) else np.zeros((0, 3))
        N = np.einsum("nk,nkd->nd", w, self.N[self.T[t]]) if self.N is not None and len(t) else self.face[t]
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
        return Spots(P, N, t << 24 | k, self._know(P, N, t, w), rehash(h, 3))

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
        A = self.P[self.T]
        lo, hi = A[:, :, :2].min(1), A[:, :, :2].max(1)
        t, w = np.zeros(len(x), np.int64), np.zeros((len(x), 3))
        for i, q in enumerate(np.stack([x, y], 1)):
            j = np.flatnonzero(((lo <= q) & (hi >= q)).all(1))
            a, b, c = A[j, 0], A[j, 1], A[j, 2]
            det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            ok = np.abs(det) > 1e-18
            safe = np.where(ok, det, 1.0)
            v = ((q[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (q[1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / safe
            u = ((b[:, 0] - a[:, 0]) * (q[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[0] - a[:, 0])) / safe
            ok &= (v >= -1e-9) & (u >= -1e-9) & (u + v <= 1 + 1e-9)
            if ok.any():
                z = np.where(ok, a[:, 2] * (1 - u - v) + b[:, 2] * v + c[:, 2] * u, -np.inf)
                m = int(np.argmax(z))
                t[i], w[i] = j[m], (1 - u[m] - v[m], v[m], u[m])
            else:
                d = np.linalg.norm(A[:, :, :2] - q, axis=2)
                m, k = np.unravel_index(int(np.argmin(d)), d.shape)
                t[i], w[i, k] = m, 1.0
        P = np.einsum("nk,nkd->nd", w, A[t])
        N = np.einsum("nk,nkd->nd", w, self.N[self.T[t]]) if self.N is not None else self.face[t]
        N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
        return P, N, self._know(P, N, t, w)


class Along:
    """The length of curves. Density is places a metre."""

    def __init__(self, curves, up=(0.0, 0.0, 1.0), maps=None):
        self.curves = [np.asarray(c, float) for c in curves if len(c) > 1]
        self.up, self.maps = np.asarray(up, float), maps

    def area(self) -> float:
        return float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in self.curves))

    def places(self, density: float, seed: int, even: bool = True, first=None) -> Spots:
        Ps, Ds, ids, part, hs = [], [], [], [], []
        _enough(self.area() * density, "Scatter")
        for i, c in enumerate(self.curves):
            e = np.diff(c, axis=0)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(e, axis=1))])
            n = max(int(round(s[-1] * density)), 0)
            k = np.arange(n)
            h = hash2(k, 0 * k + i, seed, 41)
            at = (k + 0.5) / max(n, 1) * s[-1] if even else unit(rehash(h, 1)) * s[-1]
            j = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(e) - 1)
            t = (at - s[j]) / np.maximum(s[j + 1] - s[j], 1e-12)
            Ps.append(c[j] + e[j] * t[:, None])
            Ds.append(e[j] / np.maximum(np.linalg.norm(e[j], axis=1), 1e-12)[:, None])
            ids.append((np.int64(i) << 32) + k)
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

    def places(self, density: float, seed: int, even: bool = True, first=None) -> Spots:
        lo, hi = self.P.min(0), self.P.max(0)
        cell = (1.0 / max(density, 1e-9)) ** (1 / 3)
        _enough(np.prod(np.maximum(hi - lo, cell)) * density, "Scatter")
        I, J, K = (a.ravel() for a in np.meshgrid(*(np.arange(int(np.floor(a / cell)), int(np.floor(b / cell)) + 1) for a, b in zip(lo, hi, strict=True)), indexing="ij"))
        h = hash2(I, J, seed, 51)
        h = hash2(h.astype(np.int64), K, seed, 52)
        P = (np.stack([I, J, K], 1) + np.stack([unit(rehash(h, k)) for k in (1, 2, 4)], 1)) * cell
        on = self._inside(P)
        P, h = P[on], h[on]
        N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
        i = (I[on].astype(np.int64) & 0xFFFFF) << 40 | (J[on].astype(np.int64) & 0xFFFFF) << 20 | (K[on].astype(np.int64) & 0xFFFFF)
        return Spots(P, N, i, _plain(P, N), rehash(h, 3))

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
