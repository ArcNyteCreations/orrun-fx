# SPDX-License-Identifier: GPL-3.0-or-later
"""Where everything stands: streets, buildings, yards, fields, a wall round it all (docs/VILLAGES.md "Layout").

After Emilien, Bernhardt, Peytavie, Cani and Galin, "Procedural generation of villages on arbitrary terrains" (2012): every building looks
for the spot that suits what it is, one after the other, and joins the ways already there by the easiest path; that path is where the next
ones like to stand. A town first gets streets, out from its middle and round it. Nothing is placed that would overlap, stand in water or
on ground too steep for it, and each building gets a level place."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..terrain.grading import graded, smooth
from .design import Design, design
from .kit import named_rng
from .people import SIZES, Need, Settlement, what_they_build
from .style import STYLES, Style, varied

FREE, STREET, HOUSE, SQUARE, YARD, FIELD, WET = range(7)
STEEP = {"street": 0.12, "lane": 0.16, "path": 0.22, "door": 0.30}  # rise over run a way may have
WIDTH = {"street": 4.6, "lane": 3.0, "path": 1.7, "door": 1.1}
PAD = 3.4  # metres round a building where its level place bends a way
MIX = 0.5  # how much of a way's limit two heights side by side may use up: the soft edge between them is steeper than the line
SHARED = 160  # more buildings than this and they share a few designs of each kind
VARIANTS = 6
MOST = 45000


@dataclass
class Place:
    """A building on its spot. ``turn``: radians; its front looks along (sin turn, -cos turn)."""

    need: Need
    design: Design
    x: float
    y: float
    turn: float
    z: float = 0.0
    yard: tuple | None = None  # in its own axes: (x0, y0, x1, y1)

    @property
    def R(self) -> np.ndarray:
        c, s = math.cos(self.turn), math.sin(self.turn)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def out(self, u, v) -> tuple[float, float]:
        """A place in its own axes, on the land."""
        c, s = math.cos(self.turn), math.sin(self.turn)
        return self.x + c * u - s * v, self.y + s * u + c * v

    def corners(self, grow: float = 0.0, box=None) -> np.ndarray:
        x0, y0, x1, y1 = box or self.design.box()
        return np.array([self.out(*q) for q in ((x0 - grow, y0 - grow), (x1 + grow, y0 - grow), (x1 + grow, y1 + grow), (x0 - grow, y1 + grow))])


@dataclass
class Way:
    """A street, lane or path: points (n, 3) with the height it is cut to."""

    points: np.ndarray
    kind: str = "path"
    width: float = 0.0
    to: str = ""

    def __post_init__(self):
        self.width = self.width or WIDTH[self.kind]

    def steepest(self) -> float:
        d = np.diff(self.points, axis=0)
        return float(np.max(np.abs(d[:, 2]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9))) if len(d) else 0.0


@dataclass
class Circuit:
    """The wall round a place: a closed line, and where gates are (index of the stretch, width)."""

    line: np.ndarray  # (n, 2)
    kind: str  # palisade, wall
    gates: list  # (x, y, along x, along y, wide)
    wet: np.ndarray | None = None


@dataclass
class Layout:
    s: Settlement
    places: list[Place]
    ways: list[Way]
    centre: tuple[float, float]
    square: float  # radius of the open middle
    radius: float
    box: tuple[float, float, float, float]
    fields: list = field(default_factory=list)  # (cx, cy, turn, half wide, half long, crop)
    circuit: Circuit | None = None
    fences: list = field(default_factory=list)  # (points (n, 2), kind)
    left_out: list = field(default_factory=list)  # needs with no fitting spot
    bridges: list = field(default_factory=list)  # walks between tree houses: (one end, the other end)
    style: Style = field(default_factory=Style)
    ground: Callable = field(default=lambda x, y: np.zeros(len(x)), repr=False)  # (x, y) -> height of the untouched land
    wear: tuple | None = field(default=None, repr=False)

    def grading(self) -> dict:
        """The land levelled for it: a terrain feature (terrain/grading.py)."""
        pads = [[*self.centre, 0.0, 0.62 * self.square, 0.62 * self.square, self.square_z, 0.5 * self.square + 2.0]] if self.square else []
        for p in self.places:
            x0, y0, x1, y1 = p.design.box()
            cx, cy = p.out(0.5 * (x0 + x1), 0.5 * (y0 + y1))
            pads.append([cx, cy, p.turn, 0.5 * (x1 - x0) - 0.15, 0.5 * (y1 - y0) - 0.15, p.z, 2.4])
        ways = [{"points": w.points.tolist(), "width": w.width, "blend": 0.8 + 0.35 * w.width} for w in self.ways]
        return {"kind": "grading", "pads": pads, "paths": ways}

    square_z: float = 0.0

    def height(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self._grade is None:
            self._grade = self.grading()
        return graded(self._grade, x, y, self.ground(x.ravel(), y.ravel()).reshape(x.shape))

    _grade: dict | None = field(default=None, repr=False)

    def worn(self, x, y) -> np.ndarray:
        """How bare the earth is, 0 grass to 1 trodden mud."""
        if self.wear is None:
            self._wear()
        assert self.wear is not None
        G, x0, y0, c = self.wear
        i, j = (np.asarray(x, float) - x0) / c, (np.asarray(y, float) - y0) / c
        from ..terrain.fmath import bilinear

        inside = (i >= 0) & (j >= 0) & (i <= G.shape[1] - 1) & (j <= G.shape[0] - 1)
        return np.where(inside, bilinear(G, np.clip(i, 0, G.shape[1] - 1), np.clip(j, 0, G.shape[0] - 1)), 0.0)

    def _wear(self) -> None:
        x0, y0, x1, y1 = self.box
        c = max(0.35, max(x1 - x0, y1 - y0) / 2400)
        nx, ny = int((x1 - x0) / c) + 2, int((y1 - y0) / c) + 2
        G = np.zeros((ny, nx))
        near = _Stamp(x0, y0, c, G)
        for w in self.ways:
            near.line(w.points[:, :2], 0.5 * w.width, 0.7, {"street": 1.0, "lane": 0.92, "path": 0.80, "door": 0.72}[w.kind])
        if self.square:
            near.disc(*self.centre, 0.92 * self.square, 2.5, 0.95)
        for p in self.places:
            if p.design.reach is None:
                near.rect(p.corners(0.0), 1.1, 0.72)
            else:  # a tent, a heap or a tree has no corners to walk round
                q = p.corners(0.0)
                near.disc(*q.mean(0), 0.25 * (math.dist(q[0], q[1]) + math.dist(q[1], q[2])), 2.5, 0.72)
            if p.yard:
                near.rect(p.corners(0.0, p.yard), 0.8, 0.34)
        for cx, cy, t, hx, hy, crop in self.fields:
            q = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
            q = q @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + (cx, cy)
            near.rect(q, 0.6, 0.9 if crop == "ploughed" else 0.55)
        self.wear = (G, x0, y0, c)

    def map(self, name: str, x, y) -> np.ndarray:
        """``built``: 1 where houses, ways, yards and fields are; ``field``: 1 in the fields; ``worn``."""
        if name == "worn":
            return self.worn(x, y)
        if name == "built":
            return smooth(self.worn(x, y) / 0.25)
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.zeros(x.shape)
        for cx, cy, t, hx, hy, _crop in self.fields:
            c, s = math.cos(t), math.sin(t)
            u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
            out = np.maximum(out, (np.abs(u) < hx) & (np.abs(v) < hy))
        return out


class _Stamp:
    """Paints soft shapes into a grid, the strongest wins."""

    def __init__(self, x0, y0, c, G):
        self.x0, self.y0, self.c, self.G = x0, y0, c, G

    def _win(self, lo, hi):
        ny, nx = self.G.shape
        i0, j0 = max(int((lo[0] - self.x0) / self.c), 0), max(int((lo[1] - self.y0) / self.c), 0)
        i1, j1 = min(int((hi[0] - self.x0) / self.c) + 2, nx), min(int((hi[1] - self.y0) / self.c) + 2, ny)
        if i0 >= i1 or j0 >= j1:
            return None
        X, Y = np.meshgrid(self.x0 + np.arange(i0, i1) * self.c, self.y0 + np.arange(j0, j1) * self.c)
        return (slice(j0, j1), slice(i0, i1)), X, Y

    def _put(self, at, d, soft, much):
        self.G[at] = np.maximum(self.G[at], much * (1 - smooth(d / soft)))

    def line(self, P, half, soft, much):
        for a, b in zip(P[:-1], P[1:], strict=True):
            r = half + soft
            got = self._win(np.minimum(a, b) - r, np.maximum(a, b) + r)
            if got:
                at, X, Y = got
                u = b - a
                t = np.clip(((X - a[0]) * u[0] + (Y - a[1]) * u[1]) / max(u @ u, 1e-12), 0, 1)
                self._put(at, np.hypot(X - a[0] - t * u[0], Y - a[1] - t * u[1]) - half, soft, much)

    def disc(self, x, y, r, soft, much):
        got = self._win((x - r - soft, y - r - soft), (x + r + soft, y + r + soft))
        if got:
            at, X, Y = got
            self._put(at, np.hypot(X - x, Y - y) - r, soft, much)

    def rect(self, q, soft, much):
        got = self._win(q.min(0) - soft, q.max(0) + soft)
        if got:
            at, X, Y = got
            m, u, v = q.mean(0), q[1] - q[0], q[3] - q[0]
            a, b = np.linalg.norm(u), np.linalg.norm(v)
            e = np.abs((X - m[0]) * u[0] + (Y - m[1]) * u[1]) / a - a / 2
            f = np.abs((X - m[0]) * v[0] + (Y - m[1]) * v[1]) / b - b / 2
            self._put(at, np.hypot(np.maximum(e, 0), np.maximum(f, 0)), soft, much)


# -- the land and what is on it ---------------------------------------------------------------------------------------------------
class _Land:
    """The land as a grid: heights, slope, water, what is taken."""

    def __init__(self, ground, centre, half):
        self.g = ground
        self.c = c = max(1.0, half / 1100)
        x0, y0, x1, y1 = ground.box
        self.x0, self.y0 = max(centre[0] - half, x0), max(centre[1] - half, y0)
        self.nx = max(int((min(centre[0] + half, x1) - self.x0) / c), 8)
        self.ny = max(int((min(centre[1] + half, y1) - self.y0) / c), 8)
        # what the land is like changes slowly: ask about it every few metres
        k = max(1, int(round(max(self.nx, self.ny) / 260)))
        xs, ys = self.x0 + (np.arange(0, self.nx + k, k) + 0.5) * c, self.y0 + (np.arange(0, self.ny + k, k) + 0.5) * c
        X, Y = np.meshgrid(xs, ys)
        P, _, know = ground.at(X.ravel(), Y.ravel())
        from ..terrain.fmath import bilinear

        U, V = np.meshgrid(np.arange(self.nx) / k, np.arange(self.ny) / k)
        up = lambda a: bilinear(np.asarray(a, float).reshape(X.shape), U, V)  # noqa: E731
        z = np.nan_to_num(P[:, 2].reshape(X.shape), nan=float(np.nanmin(P[:, 2])))
        gy, gx = np.gradient(z, k * c)
        self.z, self.slope = up(z), up(np.hypot(gx, gy))
        self.wet = up(know.get("under_water", np.zeros(X.size))) > 0.02
        if self.wet.any():
            from scipy.ndimage import distance_transform_edt

            self.water = distance_transform_edt(~self.wet) * c
        else:
            self.water = up(know["to_water"]) if "to_water" in know else np.full((self.ny, self.nx), 1e4)
        self.occ = np.where(self.wet, WET, FREE).astype(np.uint8)
        off = ~np.isfinite(up(P[:, 2].reshape(X.shape)))
        self.occ[off] = WET
        for q, _r in _levelled(ground):  # what another village built on
            self.mark(q, WET, (FREE,))

    def ij(self, x, y):
        i = ((np.asarray(x, float) - self.x0) / self.c).astype(np.int64)
        j = ((np.asarray(y, float) - self.y0) / self.c).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.nx) & (j < self.ny)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1), ok

    def read(self, a, x, y, off=0.0):
        i, j, ok = self.ij(x, y)
        return np.where(ok, a[j, i], off)

    def mark(self, q, what, over=()):
        """Everything inside a four-sided figure is taken."""
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        i0, i1 = max(int((x0 - self.x0) / self.c), 0), min(int((x1 - self.x0) / self.c) + 1, self.nx)
        j0, j1 = max(int((y0 - self.y0) / self.c), 0), min(int((y1 - self.y0) / self.c) + 1, self.ny)
        if i0 >= i1 or j0 >= j1:
            return
        X, Y = np.meshgrid(self.x0 + (np.arange(i0, i1) + 0.5) * self.c, self.y0 + (np.arange(j0, j1) + 0.5) * self.c)
        m = np.ones(X.shape, bool)
        for a, b in zip(q, np.roll(q, -1, 0), strict=True):
            m &= (b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0]) >= -0.3 * self.c * math.dist(a, b)
        w = self.occ[j0:j1, i0:i1]
        m &= (w == FREE) | np.isin(w, over)
        w[m] = what

    def mark_line(self, P, half):
        r = half + 0.1 * self.c
        for a, b in zip(P[:-1], P[1:], strict=True):
            n = max(1, int(math.dist(a, b) / (0.5 * self.c)))
            t = np.linspace(0, 1, n + 1)[:, None]
            q = a + (b - a) * t
            m = np.arange(-r, r + 0.01, 0.6 * self.c)
            ox, oy = np.meshgrid(m, m)
            o = np.column_stack([ox.ravel(), oy.ravel()])[np.hypot(ox, oy).ravel() <= r]
            Q = (q[:, None] + o[None]).reshape(-1, 2)
            i, j, ok = self.ij(Q[:, 0], Q[:, 1])
            i, j = i[ok], j[ok]
            k = (self.occ[j, i] == FREE) | (self.occ[j, i] == YARD)
            self.occ[j[k], i[k]] = STREET


class _Net:
    """The ways: finds easy ones over the land and keeps their heights."""

    def __init__(self, land: _Land):
        self.L = land
        self.k = k = max(1, int(math.ceil(max(land.nx, land.ny) / 230)))
        self.cell = k * land.c
        self.nx, self.ny = land.nx // k, land.ny // k
        z = land.z[k // 2 :: k, k // 2 :: k][: self.ny, : self.nx]
        n = self.nx * self.ny
        i = np.arange(n).reshape(self.ny, self.nx)
        p, q, w = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1), (2, 1), (1, 2), (-1, 2), (-2, 1)):
            a = i[max(0, -dy) : self.ny - max(0, dy), max(0, -dx) : self.nx - max(0, dx)]
            b = a + dy * self.nx + dx
            far = math.hypot(dx, dy) * self.cell
            p.append(a.ravel())
            q.append(b.ravel())
            w.append(far * (1 + (np.abs(z.ravel()[b] - z.ravel()[a]).ravel() / far / 0.10) ** 2))
        self.p, self.q, self.w = np.concatenate(p), np.concatenate(q), np.concatenate(w)
        self.ways: list[Way] = []
        self.pts = np.zeros((0, 3))
        self.wide = np.zeros(0)
        self.tree = None
        self.rings = None  # how a town grows

    def add(self, w: Way) -> None:
        self.ways.append(w)
        self.L.mark_line(w.points[:, :2], 0.5 * w.width)
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(w.points[:, :2], axis=0).T))])
        s = np.linspace(0, d[-1], max(2, int(d[-1] / 1.5) + 1))
        self.pts = np.vstack([self.pts, np.column_stack([np.interp(s, d, w.points[:, c]) for c in range(3)])])
        self.wide = np.concatenate([self.wide, np.full(len(s), w.width)])
        self.tree = None

    def nearest(self, xy):
        """Distance to the edge of the nearest way, and its point."""
        from scipy.spatial import KDTree

        if not len(self.pts):
            return np.full(len(xy), 1e6), np.zeros((len(xy), 3))
        if self.tree is None:
            self.tree = KDTree(self.pts[:, :2])
        d, i = self.tree.query(xy)
        return np.maximum(d - 0.5 * self.wide[i], 0), self.pts[i]

    def hard(self) -> np.ndarray:
        k = self.k
        o = self.L.occ[k // 2 :: k, k // 2 :: k][: self.ny, : self.nx].ravel()
        built = (self.L.occ == HOUSE)[: self.ny * k, : self.nx * k].reshape(self.ny, k, self.nx, k).any((1, 3)).ravel()
        return np.where(built, 400.0, np.array([1.0, 0.35, 400.0, 1.0, 14.0, 4.0, 90.0])[o])

    def node(self, x, y) -> int:
        i = min(max(int((x - self.L.x0) / self.cell), 0), self.nx - 1)
        j = min(max(int((y - self.L.y0) / self.cell), 0), self.ny - 1)
        return j * self.nx + i

    def find(self, a, b=None) -> np.ndarray | None:
        """The easiest way from ``a`` to ``b``, or (no ``b``) to any way there is."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        h = self.hard()
        n = self.nx * self.ny
        w = self.w * 0.5 * (h[self.p] + h[self.q])
        G = coo_matrix((w, (self.p, self.q)), (n, n)).tocsr()
        s = self.node(*a)
        d, back = dijkstra(G, directed=False, indices=s, return_predecessors=True)
        if b is None:
            goal = np.array([self.node(x, y) for x, y in self.pts[:, :2]])
            k = int(np.argmin(d[goal]))
            if not np.isfinite(d[goal[k]]):
                return None
            e, b = int(goal[k]), self.pts[k, :2]
        else:
            e = self.node(*b)
            if not np.isfinite(d[e]):
                return None
        way = [e]
        while way[-1] != s and back[way[-1]] >= 0:
            way.append(int(back[way[-1]]))
        way = np.array(way[::-1])
        P = np.column_stack([self.L.x0 + (way % self.nx + 0.5) * self.cell, self.L.y0 + (way // self.nx + 0.5) * self.cell])
        P = np.vstack([np.asarray(a, float)[None, :2], P[1:-1], np.asarray(b, float)[None, :2]])
        return _soft(P)

    def lay(self, P, kind, z0=None, z1=None, to="") -> Way:
        """A way along a line, with heights no steeper than its kind may be."""
        P = _evenly(np.asarray(P, float), 1.5)
        z = self.L.read(self.L.z, P[:, 0], P[:, 1])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        k = STEEP[kind]
        D = np.abs(s[:, None] - s[None]) if len(s) < 3000 else None
        if D is not None:
            z = 0.5 * ((z[None] + k * D).min(1) + (z[None] - k * D).max(1))
        if len(z) > 6:
            z = np.convolve(np.pad(z, 2, mode="edge"), np.ones(5) / 5, "valid")
        L = s[-1]
        if z0 is not None:
            z = np.clip(z, z0 - k * s, z0 + k * s)
        if z1 is not None:
            z = np.clip(z, z1 - k * (L - s), z1 + k * (L - s))
        w = Way(np.column_stack([P, z]), kind, to=to)
        self.add(w)
        return w


def _soft(P, times=8):
    for _ in range(times):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    return P


def _evenly(P, step):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    keep = np.concatenate([[True], np.diff(d) > 1e-9])
    d, P = d[keep], P[keep]
    s = np.linspace(0, d[-1], max(2, int(math.ceil(d[-1] / step)) + 1))
    return np.column_stack([np.interp(s, d, P[:, c]) for c in range(2)])


# -- placing ----------------------------------------------------------------------------------------------------------------------
def _levelled(ground) -> list:
    """(corners, reach) of every pad that is levelled in this land already."""
    out = []
    for f in getattr(getattr(ground, "t", None), "features", ()) or ():
        if f.get("kind") == "grading":
            for cx, cy, t, hx, hy, _z, soft in f["pads"]:
                q = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * soft
                out.append((q @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + (cx, cy), math.hypot(hx, hy)))
    return out


def _middle(ground, half) -> tuple[float, float]:
    """A good spot to found a place: flat, near water but not in it, not far from the middle of the land."""
    x0, y0, x1, y1 = ground.box
    pad = 0.12 * min(x1 - x0, y1 - y0)
    X, Y = np.meshgrid(np.linspace(x0 + pad, x1 - pad, 41), np.linspace(y0 + pad, y1 - pad, 41))
    P, _, know = ground.at(X.ravel(), Y.ravel())
    z = P[:, 2].reshape(X.shape)
    if np.ptp(z) < 1e-6 and "to_water" not in know:
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    from scipy.ndimage import uniform_filter

    cell = (x1 - x0 - 2 * pad) / 40
    gy, gx = np.gradient(z, cell)
    w = max(1, int(round(2 * half / cell)) | 1)
    steep = uniform_filter(np.hypot(gx, gy), w, mode="nearest")
    wet = uniform_filter((know.get("under_water", np.zeros(X.size)).reshape(X.shape) > 0.02) * 1.0, w, mode="nearest")
    near = np.exp(-know["to_water"].reshape(X.shape) / (1.5 * half)) if "to_water" in know else 0 * X
    far = np.hypot(X - 0.5 * (x0 + x1), Y - 0.5 * (y0 + y1)) / max(x1 - x0, 1)
    cost = steep * 9 + 5 * wet - 0.6 * near + 0.5 * far
    if taken := _levelled(ground):
        from scipy.spatial import KDTree

        cost = cost + 50.0 * (KDTree([q.mean(0) for q, _r in taken]).query(np.column_stack([X.ravel(), Y.ravel()]))[0].reshape(X.shape) < 1.35 * half + 20.0)
    k = int(np.argmin(cost))
    return float(X.ravel()[k]), float(Y.ravel()[k])


def layout(s: Settlement, ground, needs: list[Need] | None = None, centre=None, wall: str = "", fields: bool = True, yards: bool = True, spread: float = 1.0) -> Layout:
    """Puts ``needs`` (what :func:`what_they_build` says, or a list changed by hand) on the ``ground`` (a scatter Ground or Land).

    ``wall``: "" as its people need it, "none", "palisade" or "wall". ``spread``: 1 the usual room between buildings."""
    s.checked()
    needs = what_they_build(s) if needs is None else needs
    if not needs:
        raise ValueError("there is nothing to place: the list of buildings is empty")
    if len(needs) > MOST:
        raise ValueError(f"{len(needs)} buildings are too many for one place (at most {MOST}): split it into parts")
    crowd = list(SIZES).index(s.size)
    rng = named_rng(s.seed, "layout")
    designs = _designs(s, needs)
    boxes = np.array([d.box() for d in designs])
    size = np.column_stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
    tight = {0: 1.0, 1: 0.55, 2: 0.40, 3: 0.36}[crowd] * spread
    room = np.array([n.room for n in needs])
    area = float(((size[:, 0] + 5.0 * tight) * (size[:, 1] + 16.0 * tight) * np.sqrt(room)).sum())
    square = 0.0 if len(needs) < 8 else {0: 9.0, 1: 19.0, 2: 27.0, 3: 38.0}[crowd] * math.sqrt(spread)
    R = math.sqrt((area / (0.50 if crowd else 0.42) + math.pi * square**2) / math.pi) + 6.0
    half = (1.35 if crowd < 3 else 1.6) * R + 70.0
    farm = s.share("farming")
    if fields and farm > 0 and crowd < 2:
        half += 60.0
    if centre is None:
        centre = _middle(ground, R)
    centre = (float(centre[0]), float(centre[1]))
    x0, y0, x1, y1 = ground.box
    if not (x0 < centre[0] < x1 and y0 < centre[1] < y1):
        raise ValueError("the middle of the place is off the land")
    L = _Land(ground, centre, half)
    if L.read(L.wet, *centre):
        raise ValueError("the middle of the place is under water: move it to dry land")
    net = _Net(L)
    zc = float(L.read(L.z, *centre))
    if square:
        a = np.linspace(0, 2 * np.pi, 33)[:-1]
        L.mark(np.array([centre]) + 0.92 * square * np.column_stack([np.cos(a), np.sin(a)]), SQUARE)
    R = _streets(net, s, centre, square, R, zc, crowd, rng, size, half)
    places: list[Place] = []
    left: list[Need] = []
    order = sorted(range(len(needs)), key=lambda i: needs[i].pinned is None)
    spots = _Spots(L, net, centre, R, s, rng, crowd, zc)
    for i in order:
        n = needs[i]
        got = _put(n, designs[i], boxes[i], L, net, spots, places, tight, crowd, zc)
        while got is None and net.rings is not None and net.rings.r < half - 25.0:  # a town grows another ring
            net.rings.more()
            spots.refresh()
            got = _put(n, designs[i], boxes[i], L, net, spots, places, tight, crowd, zc)
        if got is None:
            left.append(n)
        else:
            places.append(got)
    out = Layout(s, places, net.ways, centre, square, R, (L.x0, L.y0, L.x0 + L.nx * L.c, L.y0 + L.ny * L.c), left_out=left, style=STYLES[s.style or s.folk.style] if isinstance(s.style, str) else s.style)
    out.square_z = zc
    for p in places:  # what stands on the open middle stands at its height
        if square and np.abs(p.corners(0.0) - centre).min(0).max() < 0.62 * square + 0.5:
            p.z = zc
    out.ground = lambda x, y: ground.at(np.asarray(x, float), np.asarray(y, float))[0][:, 2]
    _agree(out)
    if yards:
        _yards(out, L, crowd, rng)
    kind = wall or ("none" if s.threat < 0.35 and crowd < 2 or s.count < 40 else "wall" if crowd or s.wealth > 0.8 else "palisade")
    if kind not in ("none", "palisade", "wall"):
        raise ValueError(f"the wall is none, palisade or wall, not {kind!r}")
    out.bridges = _bridges(out)
    if kind != "none" and len(places) > 2:
        out.circuit = _circuit(out, L, kind)
    if fields and farm > 0:
        _fields(out, L, farm, rng)
    return out


def _designs(s: Settlement, needs) -> list[Design]:
    made: dict = {}
    share = len(needs) > SHARED
    out = []
    for n in needs:
        seed, wealth = (n.seed % VARIANTS + 1, round(n.wealth * 4) / 4) if share and not n.changes else (n.seed, n.wealth)
        key = (n.kind, n.style, seed, round(wealth, 4), repr(sorted(n.changes.items())), n.variety)
        if key not in made:
            style = STYLES[n.style or s.folk.style] if isinstance(n.style, str) else n.style
            made[key] = design(n.kind, s.folk, varied(style, n.variety, named_rng(seed, n.kind, "hand")), wealth, seed, **n.changes)
        out.append(made[key])
    return out


def _streets(net: _Net, s, centre, square, R, zc, crowd, rng, size, half) -> float:
    c = np.array(centre)
    edge = half - 6.0
    if not crowd:  # a road through the place, and maybe one more that meets it
        n = 2 if s.count < 150 else 3
        a0 = rng.uniform(0, 2 * np.pi)
        best = (math.inf, a0)
        for t in np.linspace(0, np.pi, 9)[:-1]:  # the road runs where the land is easiest
            q = c + np.outer(np.linspace(-R, R, 25), [math.cos(a0 + t), math.sin(a0 + t)])
            z = net.L.read(net.L.z, q[:, 0], q[:, 1])
            cost = float(np.abs(np.diff(z)).sum()) + 40 * float(net.L.read(net.L.wet, q[:, 0], q[:, 1], 1.0).sum())
            if cost < best[0] - 0.5:
                best = (cost, a0 + t)
        ways = [best[1], best[1] + np.pi + rng.normal(0, 0.25), best[1] + 0.5 * np.pi + rng.normal(0, 0.3)][:n]
        for k, a in enumerate(ways):
            end = c + edge * np.array([math.cos(a), math.sin(a)])
            end = _on_land(net.L, c, end)
            if end is not None and (P := net.find(centre, end)) is not None:
                net.lay(_wander(P, rng, 2.5), "street" if k < 2 else "lane", z0=zc, to="out")
        if not net.ways:
            net.lay(np.array([c - [6, 0], c + [6, 0]]), "path")
        for k in range(min(6, round(s.count / 55))):  # lanes that turn off it
            main = net.ways[k % len(net.ways)].points[:, :2]
            near = np.flatnonzero(np.hypot(*(main - c).T) < 0.55 * R)
            if len(near) < 4:
                continue
            i = int(near[int(rng.uniform(0.15, 0.95) * (len(near) - 1))])
            u = main[min(i + 2, len(main) - 1)] - main[max(i - 2, 0)]
            side = 1 if k % 2 else -1
            a = math.atan2(u[1], u[0]) + side * (0.5 * np.pi + rng.normal(0, 0.3))
            end = _on_land(net.L, main[i], main[i] + rng.uniform(0.40, 0.75) * R * np.array([math.cos(a), math.sin(a)]))
            if end is None or net.nearest(end[None])[0][0] < 16:
                continue
            P = net.find(end)
            if P is not None:
                net.lay(_wander(P, rng, 2.0), "lane", z1=float(net.nearest(P[-1:])[1][0, 2]))
        return R
    need = 1.45 * float((size[:, 0] + 1.6).sum()) / 2  # metres of street wanted: houses stand on both sides
    gates = 4 + min(crowd, 3) + int(rng.integers(2))
    a0 = rng.uniform(0, 2 * np.pi)
    G = a0 + 2 * np.pi * (np.arange(gates) + rng.uniform(-0.22, 0.22, gates)) / gates
    for k, a in enumerate(G[rng.permutation(gates)]):
        end = _on_land(net.L, c, c + edge * np.array([math.cos(a), math.sin(a)]))
        if end is None or (P := net.find(end, centre)) is None:
            continue
        P = _wander(P, rng, 5.0)
        z1 = zc
        if k:  # where it meets a street that is there already, it ends
            d, q = net.nearest(P)
            m = np.flatnonzero((d < 2.0) & (np.arange(len(P)) > 2))
            if len(m):
                P, z1 = np.vstack([P[: m[0]], q[m[0], :2]]), float(q[m[0], 2])
        net.lay(P[::-1], "street", z0=z1, to="out")
    net.rings = _Rings(net, c, square + 2.0, float(np.median(size[:, 1])) * 2 + 9.0 + 4.0 * (3 - crowd), rng)
    while net.rings.have < need and net.rings.r < 1.3 * R + 20:
        net.rings.more()
    return net.rings.r


class _Rings:
    """Lanes round the middle of a town, one after the other, with cross lanes between them."""

    def __init__(self, net, c, r, step, rng):
        self.net, self.c, self.r, self.step, self.rng = net, c, r, step, rng
        self.phase = rng.uniform(0, 50, 2)
        self.have, self.count = 0.0, 0
        self.before = None

    def more(self) -> None:
        net, rng, r, ring = self.net, self.rng, self.r, self.count
        L = net.L
        m = max(8, int(2 * np.pi * r / 5.0))
        t = np.linspace(0, 2 * np.pi, m + 1)
        bend = 1 + 0.10 * np.sin(2 * t + self.phase[0]) + 0.06 * np.sin(3 * t + self.phase[1] + 0.4 * ring) + 0.03 * np.sin(7 * t + ring)
        q = self.c + (r * bend)[:, None] * np.column_stack([np.cos(t), np.sin(t)])
        dry = (L.read(L.wet, q[:, 0], q[:, 1], 1.0) < 0.5) & (L.read(L.slope, q[:, 0], q[:, 1], 9.0) < 0.35) & ~np.isin(L.read(L.occ, q[:, 0], q[:, 1], WET), (HOUSE, WET))
        runs = np.flatnonzero(np.diff(np.concatenate([[0], dry.astype(int), [0]])))
        for a, b in zip(runs[::2], runs[1::2], strict=True):
            if b - a > 4:
                self.have += len(net.lay(q[a:b], "lane").points) * 1.5
        if self.before is not None:
            many = max(3, int(2 * np.pi * r / 58.0))
            for k in range(many):
                u = (k + rng.uniform(0.2, 0.8)) / many
                a, b = self.before[int(u * (len(self.before) - 1))], q[int(((u + rng.normal(0, 0.006)) % 1) * (len(q) - 1))]
                mid = np.linspace(a, b, 8)
                if (L.read(L.wet, mid[:, 0], mid[:, 1], 1.0) < 0.5).all() and L.read(L.slope, mid[:, 0], mid[:, 1]).max() < 0.4 and not (L.read(L.occ, mid[:, 0], mid[:, 1]) == HOUSE).any():
                    mid[1:-1] += rng.normal(0, 0.9, (6, 2))
                    self.have += len(net.lay(_soft(mid, 3), "lane").points) * 1.5
        self.before = q
        self.r += self.step * rng.uniform(0.92, 1.1)
        self.count += 1


def _wander(P, rng, much):
    P = _evenly(P, 4.0)
    if len(P) < 4:
        return P
    s = np.arange(len(P)) * 4.0
    ease = np.minimum(1, np.minimum(s, s[::-1]) / 20.0)
    u = np.gradient(P, axis=0)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    off = much * ease * (np.sin(s / 23.0 + rng.uniform(0, 6)) * 0.6 + np.sin(s / 11.0 + rng.uniform(0, 6)) * 0.25)
    return P + off[:, None] * np.column_stack([-u[:, 1], u[:, 0]])


def _on_land(L: _Land, a, b):
    """The furthest dry place on the way from a to b."""
    q = a + (b - a) * np.linspace(1, 0.15, 40)[:, None]
    i, j, ok = L.ij(q[:, 0], q[:, 1])
    ok &= ~L.wet[j, i]
    k = np.flatnonzero(ok)
    return q[k[0]] if len(k) else None


class _Spots:
    """Everywhere a building may stand: along the ways, both sides, and free on the land. Keeps what each spot is like."""

    def __init__(self, L, net, centre, R, s, rng, crowd, zc):
        self.L, self.net, self.c, self.R, self.crowd, self.rng, self.zc = L, net, np.array(centre), R, crowd, rng, zc
        n = int(min(5200, 900 + 0.05 * R * R)) if crowd < 2 else 2600
        g = (np.arange(n) + 0.5) / n
        a = np.arange(n) * 2.399963 + rng.uniform(0, 6)
        r = np.sqrt(g) * R * 1.32
        self.free = self.c + np.column_stack([r * np.cos(a), r * np.sin(a)]) + rng.normal(0, 1.5, (n, 2))
        self.done = 0
        self.tries = 5
        self.P = np.zeros((0, 2))
        self.N = np.zeros((0, 2))  # the way its front looks
        self.on = np.zeros(0, bool)
        self.kinds: dict[str, list] = {}
        self.dead = np.zeros(0, bool)
        self.fields: dict = {}
        self.small = np.zeros((0, 2))  # the smallest building that found no room at each spot
        self.stand: list = []  # the corners of what is built
        self.round = np.zeros((64, 3))  # and its middle and reach
        self._add(self.free, np.zeros((n, 2)), False)
        self.refresh()

    def _add(self, P, N, on):
        L = self.L
        self.P = np.vstack([self.P, P])
        self.N = np.vstack([self.N, N])
        self.on = np.concatenate([self.on, np.full(len(P), on)])
        self.small = np.vstack([self.small, np.full((len(P), 2), np.inf)])
        ok = L.ij(P[:, 0], P[:, 1])[2] & (L.read(L.wet, P[:, 0], P[:, 1], 1.0) < 0.5)
        self.dead = np.concatenate([self.dead, ~ok])

    def refresh(self):
        """New ways give new spots beside them."""
        for w in self.net.ways[self.done :]:
            if w.kind == "door":
                continue
            step = 2.0 if self.crowd else 2.6
            Q = _evenly(w.points[:, :2], step)
            r = np.hypot(*(Q - self.c).T)
            u = np.gradient(Q, axis=0)
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            n = np.column_stack([-u[:, 1], u[:, 0]])
            m = r < self.R * 1.35
            for side in (1.0, -1.0):
                self._add((Q + side * n * 0.5 * w.width)[m], (-side * n)[m], True)
        self.done = len(self.net.ways)
        L, P = self.L, self.P
        d = np.hypot(*(P - self.c).T)
        z = L.read(L.z, P[:, 0], P[:, 1])
        near = np.where(self.on, 0.0, self.net.nearest(P)[0])
        slope = L.read(L.slope, P[:, 0], P[:, 1], 9.0)
        zi = L.z[(L.occ != WET)]
        lo, hi = np.percentile(zi, [10, 98]) if len(zi) else (0, 1)
        high = np.clip((z - lo) / max(hi - lo, 4.0), 0, 1)
        self.know = {
            "centre": np.exp(-d / (0.45 * self.R)), "road": np.exp(-near / 9.0), "water": np.exp(-L.read(L.water, P[:, 0], P[:, 1], 1e4) / 45.0),
            "edge": np.clip(d / self.R, 0, 1.25) ** 2, "high": high, "flat": np.clip(1 - slope / 0.35, 0, 1), "wind": high, "field": np.clip(d / self.R, 0, 1.2) * np.clip(1 - slope / 0.25, 0, 1),
        }  # fmt: skip
        self.base = 0.9 * self.know["flat"] - 0.55 * np.clip(d / self.R - 0.95, 0, 9) ** 2 * 6 - (0.75 if self.crowd == 0 else 0.35) * d / self.R
        self.near = near

    def clear(self, p: Place) -> bool:
        """No building in the way, to the centimetre."""
        if not self.stand:
            return True
        q = p.corners(0.05)
        m, r = q.mean(0), 0.5 * math.dist(q[0], q[2])
        M = self.round[: len(self.stand)]
        return all(_apart(q, self.stand[i]) for i in np.flatnonzero(np.hypot(M[:, 0] - m[0], M[:, 1] - m[1]) < r + M[:, 2]))

    def built(self, q) -> None:
        n = len(self.stand)
        if n == len(self.round):
            self.round = np.vstack([self.round, np.zeros_like(self.round)])
        self.round[n] = (*q.mean(0), 0.5 * math.dist(q[0], q[2]))
        self.stand.append(q)

    def by(self, kind, reach=35.0):
        """How near the closest building of a kind is, 0..1."""
        at = self.kinds.get(kind, [])
        f, n = self.fields.get((kind, reach), (None, 0))
        if f is None or len(f) != len(self.P):
            f, n = np.zeros(len(self.P)), 0
        for q in at[n:]:
            f = np.maximum(f, np.exp(-np.hypot(*(self.P - q).T) / reach))
        self.fields[(kind, reach)] = (f, len(at))
        return f

    def passes(self, line) -> bool:
        """Whether a way along this line keeps out of everything that is built."""
        Q = _evenly(np.asarray(line, float), 0.4)
        lo, hi = Q.min(0), Q.max(0)
        x, y, r = self.round[: len(self.stand)].T
        for i in np.flatnonzero((x + r > lo[0]) & (x - r < hi[0]) & (y + r > lo[1]) & (y - r < hi[1])):
            q = self.stand[i]
            u, v = q[1] - q[0], q[3] - q[0]
            a, b = np.linalg.norm(u), np.linalg.norm(v)
            d = Q - q.mean(0)
            if ((np.abs(d @ u) / a < a / 2 + 0.05) & (np.abs(d @ v) / b < b / 2 + 0.05)).any():
                return False
        return True


ALONE = {"mill": 14.0, "smithy": 7.0, "watchtower": 3.0, "barn": 3.0, "smokehouse": 6.0, "temple": 6.0, "keep": 9.0, "manor": 7.0, "shrine": 3.0, "tree house": 4.0, "great tree": 4.5, "elven hall": 6.0, "great tent": 4.0, "hide tent": 1.0, "spoil heap": 0.6, "war fire": 2.0}  # metres kept free round it
WATER = ("well", "spring")
LOOSE = (*WATER, "great tree", "spoil heap", "trophies", "war fire")  # no way needs to lead to their door
OPEN = ("well", "market hall", "shrine", "spring", "war fire", "trophies")  # may stand on the square


def _put(n: Need, d: Design, box, L: _Land, net: _Net, S: _Spots, places, tight, crowd, zc) -> Place | None:
    w, h = box[2] - box[0], box[3] - box[1]
    mid = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])
    S.tries = 5
    if n.pinned is not None:
        x, y, a = n.pinned
        p = Place(n, d, float(x), float(y), math.radians(a))
        return _settle(p, L, net, S, box, crowd)
    rng = named_rng(n.seed, "spot")
    K = S.know
    v = S.base.copy()
    for what, k in n.near:
        v += k * (K[what] if what in K else S.by(what))
    if not n.people:  # two of a kind keep apart
        v -= (3.0 if n.kind in WATER else 1.2) * S.by(n.kind, 60.0 if crowd else 30.0)
    v += (0.10 if crowd else 0.22) * rng.random(len(v))
    street = n.kind in ("townhouse", "tavern", "workshop", "bakery", "gatehouse") or crowd > 0 and n.kind in ("house", "cottage", "hut")
    if street:
        v[~S.on] = -np.inf
    elif not crowd:
        v += np.where(S.on, 0.12, 0.0) - 0.30 * np.clip(S.near / 40.0, 0, 1)
    v[S.dead] = -np.inf
    packed = street and crowd > 0
    if packed:  # where a smaller one found no room this one needn't try
        v[(S.small[:, 0] <= w) & (S.small[:, 1] <= h)] = -np.inf
    side = 0.12 if street and crowd else ALONE.get(n.kind, 2.2) * (tight if n.kind not in ("mill", "keep") else 1.0) + 0.3
    back = 0.7 if crowd else side + 0.8
    setback = (0.35 if crowd else 1.6 + 2.2 * rng.random() * tight) if n.kind not in WATER else 0.4
    order = np.argsort(-v)
    steep = 2.6 if crowd == 0 else 3.0
    ox = np.arange(-0.5 * w - side, 0.5 * w + side + 0.01, max(0.75 * L.c, (w + 2 * side) / 24))
    oy = np.arange(-0.5 * h + (0.55 if street else -0.2), 0.5 * h + back + 0.01, max(0.75 * L.c, (h + back) / 24))
    U, V = (q.ravel() for q in np.meshgrid(ox, oy))
    few = (np.linspace(0, len(oy) - 1, 4).astype(int)[:, None] * len(ox) + np.linspace(0, len(ox) - 1, 4).astype(int)).ravel()
    few_u, few_v = U[few], V[few]
    may = (FREE, SQUARE) if n.kind in OPEN else (FREE,)
    good = np.zeros(8, bool)
    good[list(may)] = True
    for a in range(0, len(order), 96):
        k = order[a : a + 96]
        k = k[np.isfinite(v[k])]
        if not len(k):
            break
        P, F = S.P[k], S.N[k].copy()
        off = ~S.on[k]
        if off.any():  # its front looks to the nearest way, or downhill where there is none
            _, q = net.nearest(P[off])
            f = q[:, :2] - P[off]
            m = np.hypot(*f.T)
            F[off] = f / np.maximum(m, 1e-9)[:, None]
            F[off] = np.where((m > 0.5)[:, None], F[off], [0.0, -1.0])
        C = P - F * np.where(off, 0.0, setback + 0.5 * h)[:, None]  # the middle of what it covers
        ux = np.column_stack([-F[:, 1], F[:, 0]])  # its own x: the front (-y) looks along F
        ok = np.ones(len(k), bool)
        for u, v_ in ((few_u, few_v), (U, V)):  # a few points rule most spots out, the rest are looked at closely
            m = np.flatnonzero(ok)
            i, j, on = L.ij(C[m, 0, None] + ux[m, 0, None] * u - F[m, 0, None] * v_, C[m, 1, None] + ux[m, 1, None] * u - F[m, 1, None] * v_)
            ok[m] = (on & good[L.occ[j, i]]).all(1) & (np.ptp(L.z[j, i], axis=1) < steep + 0.06 * max(w, h))
        # a spot that a neighbour covers will never be free again
        if (~ok).any():
            here = L.occ[L.ij(C[:, 0], C[:, 1])[1], L.ij(C[:, 0], C[:, 1])[0]]
            S.dead[k[(here == HOUSE)]] = True
            if packed:
                S.small[k[~ok]] = np.minimum(S.small[k[~ok]], (w, h))
        for g in np.flatnonzero(ok):
            turn = math.atan2(F[g, 0], -F[g, 1])
            c, s = math.cos(turn), math.sin(turn)
            x, y = C[g] - np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]])
            p = Place(n, d, float(x), float(y), turn)
            if S.clear(p):
                got = _settle(p, L, net, S, box, crowd)
                if got is not None:
                    return got
                S.dead[k[g]] = True  # shut in, and more buildings won't open it
    return None


def _settle(p: Place, L: _Land, net: _Net, S: _Spots, box, crowd) -> Place | None:
    """Builds it there and joins it to the ways; None where no way gets to its door past the buildings that stand."""
    q = p.corners()
    n = 7
    u, v = np.meshgrid(np.linspace(box[0], box[2], n), np.linspace(box[1], box[3], n))
    X, Y = p.out(u, v)
    z = L.read(L.z, X, Y)
    p.z = float(0.5 * (np.percentile(z, 25) + np.percentile(z, 75)))
    door = p.out(*(p.design.door or (0.5 * (box[0] + box[2]), box[1])))
    far, at = net.nearest(np.array([door]))
    k = STEEP["door"] * 0.8
    free = p.need.kind in LOOSE
    length = float(np.hypot(*(np.array(door) - at[0, :2])))
    line, kind = None, "door"
    if len(net.pts) and not free:
        if length < 14.0:
            line = np.array([door, at[0, :2]])
            if not S.passes(line):  # the nearest bit of street is past a neighbour's corner: straight ahead, then
                u = np.array(door) + np.outer(np.arange(0.5, 14.0, 0.5), [math.sin(p.turn), -math.cos(p.turn)])
                off, to = net.nearest(u)
                if (m := np.flatnonzero(off < 0.3)).size and S.passes(np.array([door, u[m[0]]])):
                    line, at = np.array([door, u[m[0]]]), to[m[0]][None]
                    length = float(np.hypot(*(line[1] - line[0])))
        if line is None or not S.passes(line):
            if S.tries <= 0:  # looking for a way round is slow: only so many spots are worth it
                return None
            kind = "path"
            S.tries -= 1
            line = net.find(door)
            if line is not None and not S.passes(line):
                line = None
            if line is None and p.need.pinned is None:
                return None
    L.mark(q, HOUSE, (SQUARE, YARD, FIELD, FREE))
    if len(net.pts) and length < 14.0 and kind == "door":
        p.z = float(np.clip(p.z, at[0, 2] - k * length, at[0, 2] + k * length))
        if not free and far[0] > 0.3:
            net.lay(line, "door", z0=p.z, z1=float(at[0, 2]), to=p.need.name)
    elif line is not None:
        e = net.nearest(line[-1:])[1][0]
        long = float(np.hypot(*np.diff(line, axis=0).T).sum())
        m = STEEP["path"] * 0.8 * long
        p.z = float(np.clip(p.z, e[2] - m, e[2] + m))
        net.lay(line, "path", z0=p.z, z1=float(e[2]), to=p.need.name)
        S.refresh()
    S.built(q)
    S.kinds.setdefault(p.need.kind, []).append(np.array([p.x, p.y]))
    return p


def _agree(out: Layout) -> None:
    """Heights that ways and buildings can share: nowhere steeper than people walk, also where two ways meet or pass close by each other or a
    building's level place. Each keeps as near to the land as that allows (the middle of the highest and lowest heights that obey every limit)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import KDTree

    ways, places = out.ways, out.places
    if not ways or not places and not out.square:
        return
    at = np.cumsum([0, *(len(w.points) for w in ways)])
    P = np.vstack([w.points for w in ways])
    k = np.concatenate([np.full(len(w.points), STEEP[w.kind]) for w in ways])
    reach = np.concatenate([np.full(len(w.points), 0.8 + 0.85 * w.width) for w in ways])  # half its width and its soft edge
    own = np.repeat(np.arange(len(ways)), np.diff(at))
    n = len(P)
    a, b, far = [], [], []

    def tie(i, j, d):
        a.append(np.asarray(i))
        b.append(np.asarray(j))
        far.append(np.maximum(d, 1e-6))  # 0 would mean no tie at all

    i = np.flatnonzero(own[1:] == own[:-1])
    tie(i, i + 1, k[i] * np.hypot(*(P[i + 1, :2] - P[i, :2]).T))
    two = KDTree(P[:, :2]).query_pairs(2 * float(reach.max()), output_type="ndarray")
    d = np.hypot(*(P[two[:, 0], :2] - P[two[:, 1], :2]).T)
    m = (own[two[:, 0]] != own[two[:, 1]]) & (d < reach[two[:, 0]] + reach[two[:, 1]])
    two, d = two[m], d[m]
    tie(two[:, 0], two[:, 1], MIX * np.minimum(k[two[:, 0]], k[two[:, 1]]) * d)
    tree = KDTree(P[:, :2])
    for h, p in enumerate(places):
        x0, y0, x1, y1 = p.design.box()
        near = np.array(tree.query_ball_point(p.out(0.5 * (x0 + x1), 0.5 * (y0 + y1)), 0.5 * math.hypot(x1 - x0, y1 - y0) + PAD), int)
        if len(near):
            c, s = math.cos(p.turn), math.sin(p.turn)
            q = P[near, :2] - (p.x, p.y)
            u, v = q @ [c, s], q @ [-s, c]
            e = np.hypot(np.maximum(np.maximum(x0 - u, u - x1), 0), np.maximum(np.maximum(y0 - v, v - y1), 0))
            near, e = near[e < PAD], e[e < PAD]
            tie(np.full(len(near), n + h), near, MIX * k[near] * e)
    middle = n + len(places)
    if out.square:
        e = np.maximum(np.hypot(*(P[:, :2] - out.centre).T) - 0.62 * out.square, 0)
        m = np.flatnonzero(e < 0.5 * out.square + 2.0)
        tie(np.full(len(m), middle), m, MIX * k[m] * e[m])
        on = [h for h, p in enumerate(places) if p.z == out.square_z and math.dist((p.x, p.y), out.centre) < 0.7 * out.square]
        tie(np.full(len(on), middle), n + np.array(on, int), np.zeros(len(on)))
    z = np.concatenate([P[:, 2], [p.z for p in places], [out.square_z]])
    i, j, w = np.concatenate(a), np.concatenate(b), np.concatenate(far)
    top = middle + 1

    def under(z):  # the highest heights that are nowhere over z and obey every tie
        lo = z.min() - 1.0
        G = coo_matrix((np.concatenate([w, z - lo]), (np.concatenate([i, np.full(top, top)]), np.concatenate([j, np.arange(top)]))), (top + 1, top + 1))
        return dijkstra(_least(G), directed=False, indices=top)[:top] + lo

    z = 0.5 * (under(z) - under(-z))
    for w_, f, t in zip(ways, at[:-1], at[1:], strict=True):
        w_.points = np.column_stack([w_.points[:, :2], z[f:t]])
    for h, p in enumerate(places):
        p.z = float(z[n + h])
    out.square_z = float(z[middle])
    out._grade = None


def _least(G):
    """The matrix with the smallest of values given twice for a pair (scipy would add them up)."""
    from scipy.sparse import csr_matrix

    o = np.lexsort((G.data, G.col, G.row))
    r, c, d = G.row[o], G.col[o], G.data[o]
    first = np.concatenate([[True], (r[1:] != r[:-1]) | (c[1:] != c[:-1])])
    return csr_matrix((d[first], (r[first], c[first])), G.shape)


# -- what lies round the buildings ------------------------------------------------------------------------------------------------
HOMES = ("hut", "cottage", "house", "farmhouse", "townhouse", "longhouse", "manor", "barn", "tavern")


def _bridges(out: Layout) -> list[tuple]:
    """Walks between tree houses that stand near each other: (one end, the other end)."""
    from .folk import platform, tree_level

    T = [p for p in out.places if p.need.kind == "tree house"]
    if len(T) < 2 or len({id(p.design) for p in T}) < len(T):  # (designs that are shared can't each have their own gap in the rail)
        return []
    at = np.array([(p.x, p.y) for p in T])
    trees = np.array([(p.x, p.y) for p in out.places if p.need.kind in ("tree house", "great tree")])
    top = [p.z + tree_level(p.design) for p in T]
    roofs = np.array([(*p.corners().mean(0), 0.5 * max(b[2] - b[0], b[3] - b[1]), p.z + p.design.tall()) for p in out.places if p.need.kind not in ("tree house", "great tree") for b in [p.design.box()]]).reshape(-1, 4)
    D = np.linalg.norm(at[:, None] - at, axis=2)
    many, made = np.zeros(len(T), int), []
    for i, j in sorted(zip(*np.triu_indices(len(T), 1), strict=True), key=lambda q: D[q]):
        u = (at[j] - at[i]) / max(D[i, j], 1e-9)
        gap = D[i, j] - platform(T[i].design) - platform(T[j].design)
        if max(many[i], many[j]) > 1 or not 1.5 < gap < 27.0 or abs(top[i] - top[j]) > 0.24 * gap:
            continue
        s = (trees - at[i]) @ u
        near = np.abs((trees - at[i]) @ np.array([-u[1], u[0]]))
        if ((s > 1.0) & (s < D[i, j] - 1.0) & (near < 2.6)).any():
            continue
        t = (roofs[:, :2] - at[i]) @ u  # nor through a roof
        off = np.abs((roofs[:, :2] - at[i]) @ np.array([-u[1], u[0]]))
        if ((t > -roofs[:, 2]) & (t < D[i, j] + roofs[:, 2]) & (off < roofs[:, 2] + 0.8) & (roofs[:, 3] > min(top[i], top[j]) - 1.5)).any():
            continue
        turns = [math.atan2(v[1], v[0]) - p.turn for v, p in ((u, T[i]), (-u, T[j]))]
        if any(abs((a + 0.5 * math.pi - 0.3 + math.pi) % (2 * math.pi) - math.pi) < 0.85 for a in turns):  # where the stair comes up
            continue
        for a, p in zip(turns, (T[i], T[j]), strict=True):
            p.design.extras.append(("bridge", a))
        a, b = at[i] + u * (platform(T[i].design) - 0.15), at[j] - u * (platform(T[j].design) - 0.15)
        made.append(((*a, top[i]), (*b, top[j])))
        many[[i, j]] += 1
    return made


def _yards(out: Layout, L: _Land, crowd, rng) -> None:
    fence = out.style.fence
    for p in out.places:
        if p.need.kind not in HOMES:
            continue
        x0, y0, x1, y1 = p.design.box()
        most = (6 + 16 * p.need.wealth) * (1.0 if not crowd else 0.5) * math.sqrt(p.need.room)
        grow = 0.0 if crowd else rng.uniform(1.0, 3.5)
        best = None
        for wide in (grow, 0.3, 0.0):
            for deep in np.arange(most, 2.9, -1.5):
                a, b = x0 - wide, x1 + wide
                u, v = np.meshgrid(np.arange(a, b + 0.1, 0.8 * L.c), np.arange(y1 + 1.3 * L.c, y1 + deep, 0.8 * L.c))
                X, Y = p.out(u, v)
                i, j, ok = L.ij(X, Y)
                if i.size and (ok & (L.occ[j, i] == FREE)).all() and np.ptp(L.z[j, i]) < 0.22 * deep + 1.0:
                    best = (a, 0.5 * (y0 + y1) if wide > 0.6 else y1, b, y1 + deep)
                    break
            if best:
                break
        if best is None or best[3] - y1 < 3.0:
            continue
        if best[1] < y1:  # the sides beside the house are free too?
            for a, b in ((best[0], x0), (x1, best[2])):
                u, v = np.meshgrid(np.arange(a, b + 0.1, 0.7 * L.c), np.arange(best[1], y1 + 0.5, 0.7 * L.c))
                i, j, ok = L.ij(*p.out(u, v))
                if not (ok & np.isin(L.occ[j, i], (FREE, HOUSE, STREET))).all():
                    best = (x0, y1, x1, best[3])
                    break
        p.yard = best
        L.mark(p.corners(0.0, (best[0], y1, best[2], best[3])), YARD)
        if fence != "none" and (p.need.wealth > 0.12 or crowd):
            a, b, c, d = best
            gate = c - 1.3
            left = [(a, b), (a, d), (c, d), (c, b)]
            if b < y1:
                side = [(x0 - 0.1 + (x0 - a) * 0.0, b)] if x0 - a > 0.5 else []
                out.fences.append((np.array([p.out(*q) for q in [*[(x0 + 0.45, b)][: len(side)], *left]]), fence))
            else:
                out.fences.append((np.array([p.out(*q) for q in left]), fence))
            _ = gate


def _circuit(out: Layout, L: _Land, kind: str) -> Circuit | None:
    c = np.array(out.centre)
    Q = [p.corners(0.0, p.yard and (p.yard[0], p.design.box()[1], p.yard[2], p.yard[3])) for p in out.places]
    r = np.array([np.hypot(*(q - c).T).max() for q in Q])
    out_side = np.array([p.need.kind in ("mill",) or p.need.kind in ("barn", "farmhouse") and x > 0.9 * out.radius for p, x in zip(out.places, r, strict=True)])
    lim = np.percentile(r[~out_side], 97) + 1 if (~out_side).sum() > 80 else np.inf
    pts = np.concatenate([q for q, x, o in zip(Q, r, out_side, strict=True) if x <= lim and not o] or Q)
    for _ in range(8):  # a building the wall would run through is taken in
        P = _round(pts, kind)
        cut = [q for q in Q if _touches(P, q, 1.6 if kind == "palisade" else 3.0)]
        if not cut:
            break
        pts = np.concatenate([pts, *cut])
    n = len(P)
    least = 0.6 if kind == "palisade" else 1.2
    gates: list = []
    for w in sorted(out.ways, key=lambda w: (w.to != "out", -w.width)):  # a gate wherever a way goes through
        q = w.points[:, :2]
        for k in range(n):
            a, b = P[k], P[(k + 1) % n]
            for x, y in _cross(q, a, b):
                u = (b - a) / math.dist(a, b)
                wide = w.width + least
                for i, g in enumerate(gates):
                    d = math.dist(g[:2], (x, y))
                    if d < 0.5 * (g[4] + wide) + (0.6 if kind == "palisade" else 7.0):  # two that close share one
                        if kind == "palisade" and d + 0.5 * wide > 0.5 * g[4]:
                            m = 0.5 * (d + 0.5 * wide - 0.5 * g[4])
                            f = m / max(d, 1e-9)
                            gates[i] = (g[0] + (x - g[0]) * f, g[1] + (y - g[1]) * f, g[2], g[3], g[4] + 2 * m)
                        break
                else:
                    gates.append((x, y, *u, wide))
    wet = L.read(L.wet, P[:, 0], P[:, 1], 1.0) > 0.5
    return Circuit(P, kind, gates, wet)


def _round(pts, kind: str) -> np.ndarray:
    """A line round these places, a few metres off, as evenly spaced points."""
    from scipy.spatial import ConvexHull

    H = pts[ConvexHull(pts).vertices]
    gap = 6.5 if kind == "palisade" else 9.0
    a = np.linspace(0, 2 * np.pi, 25)[:-1]
    fat = (H[:, None] + gap * np.column_stack([np.cos(a), np.sin(a)])[None]).reshape(-1, 2)
    H = fat[ConvexHull(fat).vertices]
    ring = np.vstack([H, H[:1]])
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))])
    s = np.linspace(0, d[-1], max(8, int(d[-1] / (11.0 if kind == "palisade" else 24.0))) + 1)[:-1]
    return np.column_stack([np.interp(s, d, ring[:, k]) for k in range(2)])


def _touches(line, q, room: float) -> bool:
    """Whether a closed line comes within ``room`` metres of a four-sided figure."""
    u, v = q[1] - q[0], q[3] - q[0]
    a, b = np.linalg.norm(u), np.linalg.norm(v)
    A, B = line, np.roll(line, -1, 0)
    t = np.linspace(0, 1, 25)[None, :, None]
    S = (A[:, None] + (B - A)[:, None] * t).reshape(-1, 2) - q.mean(0)
    return bool(((np.abs(S @ u) / a < a / 2 + room) & (np.abs(S @ v) / b < b / 2 + room)).any())


def _cross(q, a, b) -> list[tuple[float, float]]:
    """Where a line of points crosses a stretch."""
    out = []
    u = b - a
    s = (q[:, 0] - a[0]) * u[1] - (q[:, 1] - a[1]) * u[0]
    for i in np.flatnonzero(s[:-1] * s[1:] < 0):
        t = s[i] / (s[i] - s[i + 1])
        x = q[i] + t * (q[i + 1] - q[i])
        f = (x - a) @ u / (u @ u)
        if 0 <= f <= 1:
            out.append((float(x[0]), float(x[1])))
    return out


def _fields(out: Layout, L: _Land, farm: float, rng) -> None:
    """Strips of ploughed and sown land beyond the last houses."""
    want = min(60, max(2, int(out.s.count * farm / 14)))
    c = np.array(out.centre)
    r0 = out.radius if out.circuit is None else float(np.hypot(*(out.circuit.line - c).T).max())
    ring = out.circuit.line if out.circuit is not None else None
    for _ in range(want * 40):
        if len(out.fields) >= want:
            break
        a, r = rng.uniform(0, 2 * np.pi), r0 * rng.uniform(0.7, 1.0) + rng.uniform(16, 80)
        x, y = c + r * np.array([math.cos(a), math.sin(a)])
        i, j, ok = L.ij(x, y)
        if not ok:
            continue
        hx, hy = rng.uniform(8, 14), rng.uniform(16, 30)
        # furrows run along the slope, not down it
        gx = L.read(L.z, x + 6, y) - L.read(L.z, x - 6, y)
        gy = L.read(L.z, x, y + 6) - L.read(L.z, x, y - 6)
        t = math.atan2(gy, gx) if math.hypot(gx, gy) > 0.4 else a + rng.normal(0, 0.1)
        u, v = np.meshgrid(np.arange(-hx - 1, hx + 1.1, 1.5 * L.c), np.arange(-hy - 1, hy + 1.1, 1.5 * L.c))
        X, Y = x + u * math.cos(t) - v * math.sin(t), y + u * math.sin(t) + v * math.cos(t)
        i, j, ok = L.ij(X, Y)
        if not (ok & (L.occ[j, i] == FREE)).all() or np.ptp(L.z[j, i]) > 0.16 * 2 * hy:
            continue
        if ring is not None and _inside(ring, X.ravel(), Y.ravel()).any():
            continue
        q = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + (x, y)
        L.mark(q, FIELD)
        out.fields.append((float(x), float(y), float(t), float(hx), float(hy), ["ploughed", "wheat", "greens"][int(rng.integers(3))]))


def _inside(ring, x, y) -> np.ndarray:
    m = np.zeros(len(x), bool)
    for a, b in zip(ring, np.roll(ring, -1, 0), strict=True):
        on = (a[1] > y) != (b[1] > y)
        if on.any():
            m[on] ^= x[on] < (b[0] - a[0]) * (y[on] - a[1]) / (b[1] - a[1]) + a[0]
    return m


def overlaps(out: Layout) -> list[tuple[str, str]]:
    """Pairs of buildings that cover the same ground (there should be none)."""
    from scipy.spatial import KDTree

    if len(out.places) < 2:
        return []
    Q = [p.corners(-0.06) for p in out.places]
    M = np.array([q.mean(0) for q in Q])
    r = np.array([np.hypot(*(q - m).T).max() for q, m in zip(Q, M, strict=True)])
    bad = []
    for i, j in KDTree(M).query_pairs(2 * r.max()):
        if math.dist(M[i], M[j]) < r[i] + r[j] and not _apart(Q[i], Q[j]):
            bad.append((out.places[i].need.name, out.places[j].need.name))
    return bad


def _apart(a, b) -> bool:
    for q in (a, b):
        for k in range(2):
            u = q[k + 1] - q[k]
            n = np.array([-u[1], u[0]])
            if (a @ n).max() <= (b @ n).min() or (b @ n).max() <= (a @ n).min():
                return True
    return False
