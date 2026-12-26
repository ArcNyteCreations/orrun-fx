# SPDX-License-Identifier: GPL-3.0-or-later
"""Drop and settle (docs/PLACING.md): things fall until they lie still, and where each came to lie is given back as one matrix.

The fall is done by the rigid solver (:mod:`.core`) on convex solids: a thing that bulges inward is several of them, held to its
largest one. A solid differs from the thing it stands for by a hair, so at the end :func:`touch_up` closes the last gaps and
overlaps on the real surfaces."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..simkit.prims import Kernels, buffer
from .core import Part, Plane, RigidCore
from .field_parts import GRID, _hull, _surface, convex_parts, sampled
from .hull import Hull

STEP = 1.0 / 60.0  # [s] a frame of the fall
CORNERS = 48  # of one convex solid: a finer one falls no better and takes far longer
PARTS = 20  # convex solids a falling thing may be made of
ROUGH = 0.02  # how far they may bulge out of it, of its size
FULL = 0.9  # a thing that fills this much of its hull falls as its hull
TRIED = 400  # points that say where to cut one
TILE_PARTS = 24  # and one tile of what it falls on
TILE = 5.0  # a tile of a large thing is this many sizes of what falls on it
MOST_TILES = 160
TILES_EACH = 40  # and as many more for each thing that falls, up to
ALL_TILES = 1200
SKIN = 2500  # points of a surface that are looked at for gaps and overlaps
SHELL = 0.002  # half the thickness of a sheet that shuts nothing in, of its size
MOST_SHELL = 0.001  # [m]
_ROUND = [np.array(w, float) * r for r, k in ((1.2, (1, 3)), (2.2, (1,))) for w in np.ndindex(3, 3, 3) for w in [np.array(w) - 1] if np.abs(w).sum() in k]
SWEEPS = 256  # solids that one group of threads solves together: many contacts among few things take a long row of dispatches otherwise
LOOK = 15  # frames between two looks at whether they lie still
SLOW = 0.01  # of its size: what lies still has moved less than this since the last look, and
CREEP = 0.002  # [m] less than this
CALM = ((1.0, 0.9), (2.5, 0.7), (4.0, 0.4))  # [s] from then on slow things keep only this share of their speed in a frame
TOUCH = 1e-4  # [m] gaps smaller than this are none
OVERLAP = 1e-4
WEDGED = 5e-4  # [m] an overlap that is left when things are fitted one after another
DEEP = 0.03  # of its size: what is deeper inside something than this is raised out of it before the fall


class SettleError(ValueError):
    """Why something can't be settled, in plain words."""


# -- shapes ------------------------------------------------------------------------------------------------------------
class MeshShape:
    """A triangle mesh as something with a signed ``distance`` and ``bounds``, closed or not. What no path from outside reaches is
    inside, whichever way its faces look and however its pieces run through each other; a sheet that shuts nothing in has a little
    thickness; and land (an open sheet that looks up) is solid below."""

    def __init__(self, P: np.ndarray, T: np.ndarray):
        from ..core import native
        from ..unified.meshquery import MeshQuery
        from ..unified.meshsdf import weld

        self.P, self.T = weld(P, T)
        if not len(self.T):
            raise SettleError("it has no faces")
        # thousands of small questions: a trip to the graphics card for each would take minutes
        self.mesh = MeshQuery(self.P, self.T, engine_="core" if native.wants("MeshBvh") else None)
        used = self.P[np.unique(self.T)]
        self.lo, self.hi = used.min(0), used.max(0)
        self.size = float((self.hi - self.lo).max())
        e = np.sort(self.T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, n = np.unique(e, axis=0, return_counts=True)
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        up = np.cross(b - a, c - a)
        area = np.linalg.norm(up, axis=1)
        self.land = bool((n == 1).any() and area[up[:, 2] > 0].sum() > 0.98 * area.sum())
        self.shell = 0.0 if self.land else min(SHELL * self.size, MOST_SHELL)
        self._cells: tuple | None = None
        self.made: dict = {}  # solids and tiles cut from it so far

    def bounds(self):
        return self.lo, self.hi

    def _enclosed(self) -> tuple:
        """(corner, cell, 1 where a cell is shut in, -1 where it is outside and 0 right at the surface, how far each is from it).
        Two cells side by side whose distances add up to more than a cell have no surface between them, so a walk through such
        pairs never crosses it."""
        if self._cells is None:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            cell = self.size / GRID
            n = np.ceil((self.hi - self.lo) / cell).astype(int) + 5
            start = self.lo - 2 * cell
            grid = np.moveaxis(np.indices(n, dtype=float), 0, -1).reshape(-1, 3) * cell + start
            u = np.abs(np.asarray(self.mesh(grid), float)).reshape(n)
            ids = np.arange(u.size).reshape(n)
            pairs = []
            for ax in range(3):
                lo, hi = [slice(None)] * 3, [slice(None)] * 3
                lo[ax], hi[ax] = slice(None, -1), slice(1, None)
                ok = u[tuple(lo)] + u[tuple(hi)] > 1.001 * cell  # (a cell right on a face is on neither side)
                pairs.append((ids[tuple(lo)][ok], ids[tuple(hi)][ok]))
            i, j = (np.concatenate(k) for k in zip(*pairs, strict=True))
            _, group = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(u.size,) * 2), directed=False)
            group = group.reshape(n)
            many = np.bincount(group.ravel())
            side = np.where(group == group[0, 0, 0], -1, np.where(many[group] > 1, 1, 0))
            if (side > 0).any():
                self.shell = 0.0
            self._cells = (start, cell, side, u)
        return self._cells

    def signed(self, p) -> np.ndarray:
        """The distance to the surface, below 0 inside."""
        p = np.asarray(p, float)
        d = np.asarray(self.mesh(p), float)
        if self.land:
            return d
        start, cell, side, far = self._enclosed()
        u = np.abs(d)
        k = np.clip(np.round((p - start) / cell).astype(int), 0, np.array(side.shape) - 1)
        at = tuple(k.T)
        # its own cell's side, when there is no surface between the two
        s = np.where(u + far[at] > np.linalg.norm(p - start - k * cell, axis=1), side[at], 0)
        s[np.any((p < self.lo) | (p > self.hi), axis=1)] = -1
        for way in (*np.ndindex(2, 2, 2), *_ROUND):  # else that of a cell near it which it can see: one of the eight round it, or further off
            left = np.flatnonzero(s == 0)
            if not len(left):
                break
            at = (p[left] - start) / cell
            q = np.clip((np.floor(at) if isinstance(way, tuple) else np.round(at + way)).astype(int) + (way if isinstance(way, tuple) else 0), 0, np.array(side.shape) - 1)
            there = side[tuple(q.T)]
            known = there != 0
            if known.any():
                left, to = left[known], start + q[known] * cell - p[left[known]]
                seen = self.mesh.ray(p[left], to, 1.0)[1] < 0
                s[left[seen]] = there[known][seen]
        return np.where(s > 0, -u, u - self.shell)

    distance = signed

    def on_surface(self, p: np.ndarray, _cell: float, more: float = 0.0) -> np.ndarray:
        """The nearest places of the surface to points outside it, ``more`` further out."""
        at = self.mesh.closest(p)[0]
        far = self.shell + more
        if far > 0.0:
            way = p - at
            at = at + way * (far / np.maximum(np.linalg.norm(way, axis=1), 1e-12))[:, None]
        return at

    def skin(self, count: int = SKIN) -> np.ndarray:
        """Points spread over the surface, its corners first."""
        a, b, c = (self.P[self.T[:, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        rng = np.random.default_rng(0)
        V = self.P[np.unique(self.T)]
        V = V if len(V) <= count // 2 else V[rng.choice(len(V), count // 2, replace=False)]
        m = count - len(V)
        f = np.minimum(np.searchsorted(np.cumsum(area), rng.random(m) * area.sum()), len(area) - 1)
        s, t = np.sqrt(rng.random(m)), rng.random(m)
        return np.concatenate([V, (1 - s)[:, None] * a[f] + (s * (1 - t))[:, None] * b[f] + (s * t)[:, None] * c[f]])


class Placed:
    """A mesh that was met before, turned and shifted by ``M``: what was worked out about it then still holds."""

    land = False

    def __init__(self, base: MeshShape, M: np.ndarray, P: np.ndarray, T: np.ndarray):
        self.base, self.R, self.t = base, M[:3, :3], M[:3, 3]
        used = P[np.unique(T)]
        self.lo, self.hi = used.min(0), used.max(0)
        self.size = float((self.hi - self.lo).max())

    @property
    def shell(self) -> float:
        return self.base.shell

    def bounds(self):
        return self.lo, self.hi

    def signed(self, p) -> np.ndarray:
        return self.base.signed((np.asarray(p, float) - self.t) @ self.R)

    distance = signed

    def on_surface(self, p: np.ndarray, cell: float, more: float = 0.0) -> np.ndarray:
        return self.base.on_surface((p - self.t) @ self.R, cell, more) @ self.R.T + self.t

    def skin(self, count: int = SKIN) -> np.ndarray:
        return self.base.skin(count) @ self.R.T + self.t

    def parts(self, hulls: list[Hull]) -> list[Hull]:
        R = self.R
        return [replace(h, verts=h.verts @ R.T, planes=np.column_stack([h.planes[:, :3] @ R.T, h.planes[:, 3]]), com=R @ h.com + self.t,
                        inertia=R @ h.inertia @ R.T) for h in hulls]  # fmt: skip


_met: OrderedDict[tuple, tuple[np.ndarray, MeshShape]] = OrderedDict()
MET_FACES = 2_000_000  # faces of all the meshes that are remembered


def mesh_shape(P: np.ndarray, T: np.ndarray) -> MeshShape | Placed:
    """The shape of a mesh. One met before (a copy, or the same thing somewhere else) is not worked out again."""
    P, T = np.asarray(P, float), np.asarray(T, np.int64)
    key = (len(P), hashlib.blake2b(np.ascontiguousarray(T).tobytes(), digest_size=16).digest())
    known = _met.get(key)
    if known is not None and len(T):
        was, base = known
        _met.move_to_end(key)
        if np.array_equal(was, P):
            return base
        few = slice(None, None, max(1, len(P) // 5000))
        M = _pose(was[few], P[few]) if np.all(np.isfinite(P)) else np.full((4, 4), np.nan)
        if not base.land and np.abs(was @ M[:3, :3].T + M[:3, 3] - P).max() < 1e-6 * max(base.size, 1e-3 * float(np.abs(P).max())):
            return Placed(base, M, P, T)
    shape = MeshShape(P, T)
    _met[key] = (P.copy(), shape)
    while len(_met) > 1 and sum(len(s.T) for _p, s in _met.values()) > MET_FACES:
        _met.popitem(last=False)
    return shape


class FieldShape:
    """A field model, as :class:`MeshShape` shows a mesh."""

    land = False
    shell = 0.0

    def __init__(self, f):
        self.f = f
        self.lo, self.hi = (np.asarray(x, float) for x in f.bounds())
        self.size = float((self.hi - self.lo).max())
        if not np.isfinite(self.size) or self.size <= 0:
            raise SettleError("it is empty or endless")

    def bounds(self):
        return self.lo, self.hi

    def distance(self, p) -> np.ndarray:
        return np.asarray(self.f.distance(np.asarray(p, float)), float)

    signed = distance

    def skin(self, count: int = SKIN) -> np.ndarray:
        p = _surface(self.f, self.lo, self.hi, self.size / GRID)[0]
        return p if len(p) <= count else p[np.random.default_rng(0).choice(len(p), count, replace=False)]


class BoxShape:
    """A turned box (a rigid box of the scene)."""

    land = False
    shell = 0.0

    def __init__(self, middle, R, half):
        self.c, self.R, self.half = np.asarray(middle, float), np.asarray(R, float), np.asarray(half, float)
        reach = np.abs(self.R) @ self.half
        self.lo, self.hi = self.c - reach, self.c + reach
        self.size = float((self.hi - self.lo).max())

    def bounds(self):
        return self.lo, self.hi

    def distance(self, p) -> np.ndarray:
        q = np.abs((np.asarray(p, float) - self.c) @ self.R) - self.half
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)

    signed = distance

    def skin(self, count: int = SKIN) -> np.ndarray:
        k = max(3, int(math.sqrt(count / 6)))
        g = np.stack(np.meshgrid(*[np.linspace(-1, 1, k)] * 2), -1).reshape(-1, 2)
        faces = [np.insert(g, ax, s, axis=1) for ax in range(3) for s in (-1.0, 1.0)]
        return np.concatenate(faces) * self.half @ self.R.T + self.c


class _Tile:
    """What of a shape lies in one box."""

    def __init__(self, shape, lo, hi):
        self.shape, self.lo, self.hi = shape, np.asarray(lo, float), np.asarray(hi, float)
        self.more = 0.005 * float((self.hi - self.lo).max()) if shape.shell else 0.0  # a thin sheet would be fallen through
        if hasattr(shape, "on_surface"):
            self.on_surface = self._on_surface

    def bounds(self):
        return self.lo, self.hi

    def distance(self, p) -> np.ndarray:
        q = np.abs(p - 0.5 * (self.lo + self.hi)) - 0.5 * (self.hi - self.lo)
        return np.maximum(self.shape.signed(p) - self.more, q.max(1))

    def _on_surface(self, p: np.ndarray, cell: float) -> np.ndarray:
        a = self.shape.on_surface(p, cell, self.more)
        off = np.abs(a - np.clip(a, self.lo, self.hi)).max(1)
        rim = np.clip(a[(off > 0) & (off < 2 * cell)], self.lo, self.hi)  # where the surface leaves the box
        if len(rim):
            rim = self.shape.on_surface(rim, cell, self.more) if not self.more else rim
            rim = rim[np.abs(rim - np.clip(rim, self.lo, self.hi)).max(1) < 0.05 * cell]
        side = np.clip(p, self.lo, self.hi)
        side = side[np.any(side != p, axis=1)]
        side = side[self.shape.signed(side) <= self.more] if len(side) else side
        return np.concatenate([a[off <= 0], rim, side])


@dataclass
class Thing:
    """Something that falls. Copies of one thing can share its shape, parts and skin."""

    name: str
    shape: Any  # a MeshShape, FieldShape, BoxShape or Sized
    parts: list[Hull] = field(default_factory=list)
    skin: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    M: np.ndarray = field(default_factory=lambda: np.eye(4))  # from its shape's space to where it is: a turn and a shift


class Sized:
    """A shape ``k`` times as large, about the origin."""

    def __init__(self, shape, k: float):
        self.shape, self.k, self.land, self.shell = shape, float(k), shape.land, shape.shell * k
        self.lo, self.hi, self.size = shape.lo * k, shape.hi * k, shape.size * k

    def bounds(self):
        return self.lo, self.hi

    def signed(self, p) -> np.ndarray:
        return self.k * self.shape.signed(np.asarray(p, float) / self.k)

    distance = signed

    def skin(self, count: int = SKIN) -> np.ndarray:
        return self.shape.skin(count) * self.k

    def parts(self, hulls: list[Hull]) -> list[Hull]:
        k = self.k
        return [replace(h, verts=h.verts * k, planes=h.planes * [1.0, 1.0, 1.0, k], volume=h.volume * k**3, com=h.com * k, inertia=h.inertia * k**5)
                for h in hulls]


@dataclass
class Fallen:
    moves: list[np.ndarray]  # (4, 4) per thing: its ``M``
    still: bool
    seconds: float  # of the fall
    gap: list[float]  # per thing: how far it is from what it is nearest to [m]
    overlap: list[float]  # and how deep it is in something [m]
    path: list[np.ndarray] = field(default_factory=list)  # (things, 4, 4) per frame, when asked for


def solids(shape, how: str = "compound", most: int = PARTS) -> list[Hull]:
    """The convex solids that stand for a shape: ``hull`` is one round all of it, which will do for a nearly convex one (an apple with
    the hollow at its stem) as well."""
    if isinstance(shape, Placed):
        return shape.parts(solids(shape.base, how, most))
    made = shape.made if isinstance(shape, MeshShape) else {}
    if (how, most) not in made:
        made[how, most] = _solids(shape, how, most)
    return list(made[how, most])


def _solids(shape, how: str, most: int) -> list[Hull]:
    try:
        points = sampled(shape)
        whole = convex_parts(shape, 1, points=points)
        if how == "hull" or _full(shape, whole[0]) > FULL:
            return [_coarse(h) for h in whole]
        return [_coarse(h) for h in convex_parts(shape, most, ROUGH, points, TRIED)]
    except ValueError as e:
        raise SettleError(str(e)) from None


def _full(shape, h: Hull) -> float:
    """How much of a hull the shape fills."""
    g = np.stack(np.meshgrid(*[(np.arange(20) + 0.5) / 20.0] * 3), -1).reshape(-1, 3)
    p = shape.lo + g * (shape.hi - shape.lo)
    p = p[np.all((p - h.com) @ h.planes[:, :3].T <= h.planes[:, 3], axis=1)]
    return float((shape.signed(p) < 0).mean()) if len(p) else 0.0


def _coarse(h: Hull) -> Hull:
    """A hull with at most ``CORNERS`` corners and the same volume: a round one's few corners lie a little outside it, its faces
    a little inside."""
    if len(h.verts) <= CORNERS:
        return h
    c = _hull(h.verts + h.com, CORNERS)
    if c is None:
        return h
    return _hull(c.com + c.verts * (h.volume / c.volume) ** (1.0 / 3.0), CORNERS) or c


def tiles(shape, lo, hi, size: float, room: int, places: tuple[np.ndarray, np.ndarray] | None = None) -> list[Hull]:
    """The part of a large still shape in the box ``lo`` to ``hi``, cut into tiles of ``size`` so that each is as fine as what falls
    on it needs. ``places`` (low and high corners [x, y]): only the tiles that meet one of these."""
    size = 2.0 ** (round(4.0 * math.log2(size)) / 4.0)  # (a few sizes and one grid to a shape, so that tiles can be kept for the next time)
    deep = np.array([0.0, 0.0, size if shape.land else 0.0])
    if np.any(np.minimum(hi, shape.hi) <= np.maximum(lo, shape.lo - deep)):
        return []
    thick = np.maximum(shape.hi - shape.lo + deep, 0.05 * size)  # (a flat sheet has no height)
    a = 0.5 * (shape.lo - deep + shape.hi) - 0.5 * thick
    n = np.maximum(np.ceil(thick / size).astype(int), 1)
    step = thick / n
    first = np.clip(np.floor((np.maximum(lo, a) - a) / step).astype(int), 0, n - 1)
    n = np.clip(np.ceil((np.minimum(hi, a + thick) - a) / step).astype(int), first + 1, n) - first
    if n.prod() > 200_000:
        raise SettleError("the things are spread too far apart for their size: settle fewer at a time")
    at = np.moveaxis(np.indices(n), 0, -1).reshape(-1, 3) + first
    c = a + (at + 0.5) * step
    if places is not None:
        half = 0.5 * step[:2]
        met = np.zeros(len(at), bool)
        for p, q in zip(*places, strict=True):
            met |= np.all((c[:, :2] + half >= p) & (c[:, :2] - half <= q), axis=1)
        at, c = at[met], c[met]
    if not len(at):
        return []
    reach = 0.5 * float(np.linalg.norm(step))
    at = at[np.abs(shape.signed(c)) <= reach]  # those the surface passes through
    if len(at) > room:
        raise SettleError("the things are spread too far apart for their size: settle fewer at a time")
    made = shape.made if isinstance(shape, MeshShape) else {}
    if len(made) > 20 * ALL_TILES:
        made.clear()
    out = []
    for k in at:
        key = (size, *k.tolist())
        if key not in made:
            lo_k = a + k * step
            try:
                made[key] = [_coarse(h) for h in convex_parts(_Tile(shape, lo_k, lo_k + step), TILE_PARTS, tried=TRIED)]
            except ValueError:  # the surface only grazes its corner
                made[key] = []
        out += made[key]
    return out


# -- the fall ----------------------------------------------------------------------------------------------------------
def _pose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The turn and shift that take points ``a`` to ``b``."""
    ca, cb = a.mean(0), b.mean(0)
    U, _s, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = (Vt.T * [1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0]) @ U.T
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, cb - R @ ca
    return M


def _held(bodies: list[Part], groups: list[list[int]]):
    """(the table of holds of each thing's solids to its largest one, the pairs that do not collide)."""
    from ..destruction.bonds import Bond
    from .bonds import BondTable

    bonds, skip = [], []
    for ids in groups:
        big = max(ids, key=lambda i: bodies[i].hull.volume)
        skip += [(i, j, -1) for i in ids for j in ids if i < j]
        for i in ids:
            if i != big:
                way = bodies[big].position - bodies[i].position
                n = np.linalg.norm(way)
                bonds.append(Bond(i, big, 0.5 * (bodies[i].position + bodies[big].position), way / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])))
    if not bonds:
        return None, skip
    x = np.array([b.position for b in bodies])
    q = np.array([b.rotation for b in bodies])
    return BondTable(bonds, x, q, np.zeros(len(bonds))), skip


def _rows(core, name: str, wide: int) -> np.ndarray:
    """One of the solver's buffers, a row a body (a small one is a little longer than its bodies need)."""
    a = core.read(name)
    return a[: len(a) // wide * wide].reshape(-1, wide)


class Whole:
    """Things of several solids, made stiff on the GPU after each substep (simkit/shaders/rigid_whole.slang)."""

    SOLID = 20  # numbers a solid, as in the shader

    def __init__(self, core: RigidCore, bodies: list[Part], groups: list[list[int]], rim: np.ndarray):
        of = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        m = np.array([b.hull.volume * b.density for b in bodies])
        own = np.stack([b.hull.inertia * b.density for b in bodies])
        x = np.array([b.hull.com for b in bodies])
        mass = np.bincount(of, m)
        middle = np.stack([np.bincount(of, m * x[:, k]) for k in range(3)], 1) / mass[:, None]
        turn = 0.5 * np.trace(own, axis1=1, axis2=2)[:, None, None] * np.eye(3) - own  # how much a solid's own turn counts: its spread
        rows = np.zeros((len(bodies), self.SOLID))
        upper = np.triu_indices(3)
        share = mass[of]
        rows[:, 0], rows[:, 1:4], rows[:, 16] = m / share, x - middle[of], rim
        rows[:, 4:10], rows[:, 10:16] = own[:, *upper] / share[:, None], turn[:, *upper] / share[:, None]
        first = np.concatenate([[0], np.cumsum([len(g) for g in groups])]).astype(np.int32)
        self.count = len(groups)
        self.b = [buffer(core.dev, 0, a) for a in (first, rows, np.ones(4, np.float32))]
        raw = struct.pack("<3Qi4x", *[b.device_address for b in self.b], self.count)
        self.info = buffer(core.dev, 0, np.frombuffer(raw, np.uint8))
        self.kernel = Kernels.get(core.rp, "rigid_whole.slang", ("rb_whole",))["rb_whole"]

    def record(self, rec, address: int, h: float, par: int) -> None:
        at = self.info.device_address
        rec.dispatch(self.kernel, self.count, struct.pack("<Qf3I", address, h, par, at & 0xFFFFFFFF, at >> 32))

    def calm(self, keep: float) -> None:
        """From now on slow things keep only this share of their speed in a substep."""
        self.b[2].copy_from_numpy(np.full(4, keep, np.float32))


def fall(things: list[Thing], statics: list, *, gravity: float = 9.81, density: float = 1000.0, friction: float = 0.5, bounce: float = 0.0,
         damping: tuple[float, float] = (0.04, 0.1), substeps: int = 8, iterations: int = 8, seconds: float = 10.0, keep_path: bool = False,
         inside: Callable[[np.ndarray, np.ndarray], bool] | None = None, tell: Callable[[int, int], None] | None = None):
    """Let ``things`` fall onto ``statics`` until they lie still, at most ``seconds``: (a matrix per thing, whether they lie still, the
    seconds it took, the path). ``inside(lo, hi)``, the corners of each thing's box, false stops it: they left the place the statics were made for (None is returned)."""
    from scipy.spatial.transform import Rotation

    bodies, groups = [], []
    for t in things:
        ids = []
        q = Rotation.from_matrix(t.M[:3, :3]).as_quat()
        for h in t.parts:
            ids.append(len(bodies))
            bodies.append(Part(h, t.M[:3, :3] @ h.com + t.M[:3, 3], rotation=q, density=density, friction=friction, bounce=bounce, damping=damping))
        groups.append(ids)
    table, skip = _held(bodies, groups)
    core = RigidCore(bodies, statics, table, skip, gravity=(0.0, 0.0, -gravity), iterations=2 * iterations)  # (of so many solids to a thing; fewer leave overlaps)
    n = len(bodies)
    local = [b.hull.verts for b in bodies]
    at0 = [np.concatenate([local[i] + bodies[i].hull.com for i in ids]) for ids in groups]
    rim = np.array([max(np.linalg.norm(local[i], axis=1).max() for i in ids) for ids in groups])[np.repeat(np.arange(len(groups)), [len(g) for g in groups])]

    core.whole = whole = Whole(core, bodies, groups, rim)
    core.sweeps = n <= SWEEPS
    core.break_rounds = 1  # (the holds never let go, so there is nothing to solve again)

    def poses() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = (_rows(core, "x", 3)[:n] + _rows(core, "lo", 3)[:n]).astype(float)
        if not np.all(np.isfinite(x)):
            raise SettleError("the fall got out of hand: start them further apart")
        R = Rotation.from_quat(_rows(core, "q", 4)[:n].astype(float)).as_matrix()
        now = [np.concatenate([local[i] @ R[i].T + x[i] for i in ids]) for ids in groups]
        return np.stack([_pose(a, b) for a, b in zip(at0, now, strict=True)]), np.stack([p.min(0) for p in now]), np.stack([p.max(0) for p in now])

    path: list[np.ndarray] = [np.stack([t.M for t in things])] if keep_path else []
    frames, still = max(1, round(seconds / STEP)), False
    corners = [np.array(np.meshgrid(*zip(p.min(0), p.max(0), strict=True))).reshape(3, -1).T for p in at0]
    creep = np.array([min(CREEP, SLOW * float(np.ptp(p, axis=0).max())) for p in at0])
    last = np.stack([c @ t.M[:3, :3].T + t.M[:3, 3] for c, t in zip(corners, things, strict=True)])
    f, calm = 0, 0
    try:
        for f in range(1, frames + 1):  # noqa: B007 - read after the loop
            core.step(STEP / substeps, substeps)
            core.end_frame()
            if keep_path:
                path.append(poses()[0])
            if tell is not None and f % 5 == 0:
                tell(f, frames)
            if f % LOOK == 0:
                M, lo, hi = poses()
                if inside is not None and not inside(lo, hi):
                    return None
                now = np.einsum("tij,tcj->tci", M[:, :3, :3], np.stack(corners)) + M[:, None, :3, 3]
                still = bool(np.all(np.linalg.norm(now - last, axis=2).max(1) < creep))
                last = now
                if still:
                    break
            if calm < len(CALM) and f * STEP > CALM[calm][0]:  # a round thing would roll for ever: real ones are not perfectly round
                whole.calm(CALM[calm][1] ** (1.0 / substeps))  # (and a wedged one would rattle)
                calm += 1
        return poses()[0], still, f * STEP, path
    finally:
        core.close()


# -- the last hair -------------------------------------------------------------------------------------------------------
class _World:
    """The real surfaces round the things, for gaps and overlaps."""

    def __init__(self, things: list[Thing], still: list, floor: Callable[[np.ndarray], np.ndarray] | None):
        self.things, self.still, self.floor = things, still, floor
        self.skins = [s.skin(4 * SKIN) for s in still]

    def _near(self, lo, hi, box) -> bool:
        return bool(np.all(lo <= box[1]) and np.all(hi >= box[0]))

    def of(self, k: int, others, far: float):
        """(the smallest distance between thing ``k`` and all else, the way out of it): below 0 when they overlap."""
        t = self.things[k]
        p = t.skin @ t.M[:3, :3].T + t.M[:3, 3]
        lo, hi = p.min(0) - far, p.max(0) + far
        best, way = far, np.array([0.0, 0.0, 1.0])
        if self.floor is not None:
            d = self.floor(p)
            if d.min() < best:
                best = float(d.min())
        for s, skin in zip(self.still, self.skins, strict=True):
            if self._near(lo, hi, s.bounds()):
                best, way = self._pair(t, p, s, np.eye(4), skin, lo, hi, best, way)
        for j in others:
            o = self.things[j]
            q = o.skin @ o.M[:3, :3].T + o.M[:3, 3]
            if j != k and self._near(lo, hi, (q.min(0), q.max(0))):
                best, way = self._pair(t, p, o.shape, o.M, q, lo, hi, best, way)
        return best, way

    def two(self, k: int, j: int):
        """How deep things ``k`` and ``j`` are in each other (below 0), and the way out for ``k``."""
        t, o = self.things[k], self.things[j]
        p, q = (x.skin @ x.M[:3, :3].T + x.M[:3, 3] for x in (t, o))
        lo, hi = p.min(0), p.max(0)
        up = np.array([0.0, 0.0, 1.0])
        return self._pair(t, p, o.shape, o.M, q, lo, hi, 0.0, up) if self._near(lo, hi, (q.min(0), q.max(0))) else (0.0, up)

    @staticmethod
    def _pair(t: Thing, p, shape, M, q, lo, hi, best: float, way):
        a = (p - M[:3, 3]) @ M[:3, :3]
        a_near = np.all((a >= shape.bounds()[0] - best) & (a <= shape.bounds()[1] + best), axis=1) if best > 0 else np.ones(len(a), bool)
        if a_near.any():
            at = a[a_near]
            d = shape.signed(at)
            i = int(np.argmin(d))
            if d[i] < best:
                best, way = float(d[i]), M[:3, :3] @ _slope(shape, at[i])
        near = np.all((q >= lo) & (q <= hi), axis=1)
        if near.any():  # a corner of the other one that pokes into it
            at = (q[near] - t.M[:3, 3]) @ t.M[:3, :3]
            d = t.shape.signed(at)
            i = int(np.argmin(d))
            if d[i] < best:
                best, way = float(d[i]), -(t.M[:3, :3] @ _slope(t.shape, at[i]))
        return best, way


def _slope(shape, p) -> np.ndarray:
    e = 1e-3 * shape.size
    g = shape.signed(p + e * np.eye(3)) - shape.signed(p - e * np.eye(3))
    n = np.linalg.norm(g)
    return g / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def touch_up(things: list[Thing], still: list, floor) -> tuple[list[float], list[float]]:
    """Push things that overlap apart and let those that float down, on their real surfaces, by a few percent of their size at
    the most: (gap, overlap) of each that is left."""
    world = _World(things, still, floor)
    start = [t.M.copy() for t in things]
    left = _fit(world)
    if max(left[1], default=0.0) > WEDGED:  # one is wedged between others that were already in place: all of them have to give way
        first = [t.M for t in things]
        for t, M in zip(things, start, strict=True):
            t.M = M
        _ease(world)
        again = _fit(world)
        if max(again[1]) < max(left[1]):
            return again
        for t, M in zip(things, first, strict=True):
            t.M = M
    return left


def _ease(world: _World) -> None:
    """Push things that overlap apart, half the way each (what lies still does not move), all of them again and again."""
    things = world.things
    for _ in range(60):
        most = 0.0
        for k, t in enumerate(things):
            d, way = world.of(k, (), 0.0)
            if d < 0.0:
                t.M[:3, 3] += way * (-d)
                most = max(most, -d)
            for j in range(k):
                d, way = world.two(k, j)
                if d < 0.0:
                    t.M[:3, 3] -= 0.5 * d * way
                    things[j].M[:3, 3] += 0.5 * d * way
                    most = max(most, -d)
        if most < 0.5 * OVERLAP:
            break


def _fit(world: _World) -> tuple[list[float], list[float]]:
    """:func:`touch_up`'s one round: the lowest goes first and each is fitted to those before it, so what is done for one is
    never undone by the next."""
    things = world.things
    order = sorted(range(len(things)), key=lambda k: float((things[k].skin @ things[k].M[2, :3]).min() + things[k].M[2, 3]))
    for i, k in enumerate(order):
        t, far, was = things[k], 0.06 * things[k].shape.size, things[k].M.copy()
        for n in range(30):
            d, way = world.of(k, order[:i], far)
            if d >= -OVERLAP:
                break
            w = way + np.array([0.0, 0.0, 0.3 + 0.2 * n])  # rather up than into the next one, and more so when it is wedged in
            w /= np.linalg.norm(w)
            t.M[:3, 3] += w * (-d + 0.5 * OVERLAP) / max(float(w @ way), 0.3)
        down = 0.0
        for _ in range(24):  # as far down as nothing is in the way
            d, _way = world.of(k, order[:i], far)
            if d <= TOUCH or down > far:
                break
            t.M[2, 3] -= 0.9 * d
            down += 0.9 * d
        if down > far:  # nothing under it: it hung by its side, and stays as it was
            t.M[2, 3] += down
        if np.linalg.norm(t.M[:3, 3] - was[:3, 3]) > 2.0 * far:  # an open mesh said nonsense: better a hair wrong
            t.M = was
    return _left(world)


def _left(world: _World) -> tuple[list[float], list[float]]:
    """(gap, overlap) of each thing; a gap of more than a few percent of its size counts as that much."""
    left = [world.of(k, range(len(world.things)), 0.06 * t.shape.size)[0] for k, t in enumerate(world.things)]
    return [max(d, 0.0) for d in left], [max(-d, 0.0) for d in left]


def lift(things: list[Thing], still: list, floor) -> float:
    """Raise what starts deep inside something until it is free, the lowest first: the most that one was raised [m]."""
    world = _World(things, still, floor)
    order = sorted(range(len(things)), key=lambda k: float((things[k].skin @ things[k].M[2, :3]).min() + things[k].M[2, 3]))
    most = 0.0
    for i, k in enumerate(order):
        t, was = things[k], things[k].M[2, 3]
        if world.of(k, order[:i], 0.0)[0] >= -DEEP * t.shape.size:  # the fall itself pushes a small overlap apart
            continue
        for _ in range(400):
            d = world.of(k, order[:i], 0.0)[0]
            if d >= -OVERLAP:
                break
            t.M[2, 3] += max(-d, 0.02 * t.shape.size)
        most = max(most, t.M[2, 3] - was)
    return most


def settle(things: list[Thing], still: list, *, plane: float | None = 0.0, shape: str = "compound", keep_path: bool = False,
           tell: Callable[[str, int, int], None] | None = None, **how) -> Fallen:
    """Let ``things`` fall on the ``still`` shapes and on the ground at height ``plane`` (None: there is none)."""
    say = tell or (lambda *_: None)
    for i, t in enumerate(things):
        say("shapes", i, len(things))
        if not t.parts:
            t.parts = solids(t.shape, shape)
        if not len(t.skin):
            t.skin = t.shape.skin()
        core = np.array([h.com for h in t.parts])  # points well inside it: surfaces alone don't tell that two are in the same place
        t.skin = np.concatenate([t.skin, core[t.shape.signed(core) < 0.0]])
    at = [t.skin @ t.M[:3, :3].T + t.M[:3, 3] for t in things]
    los, his = np.stack([p.min(0) for p in at]), np.stack([p.max(0) for p in at])
    lo, hi = los.min(0), his.max(0)
    sizes = np.array([t.shape.size for t in things])
    floor = None if plane is None else (lambda p: p[:, 2] - plane)
    small = float(np.median(sizes))
    near = [s for s in still if np.all(s.lo[:2] <= hi[:2]) and np.all(s.hi[:2] >= lo[:2])]
    hi[2] += lift(things, near, floor)
    whole: dict[int, list[Hull]] = {}
    got = None
    for grow in (1.0, 3.0, 8.0):
        # they may roll: the place is wider than where they are now, and reaches down to whatever is under them
        side = grow * (1.5 * float(sizes.max()) + 0.3 * min(float(hi[2] - (plane or lo[2] - 1.0)), 5.0))
        a = np.array([lo[0] - side, lo[1] - side, -np.inf])
        b = np.array([hi[0] + side, hi[1] + side, hi[2] + float(sizes.max())])
        under: list = [] if plane is None else [Plane((0.0, 0.0, plane), friction=how.get("friction", 0.5))]
        near = [(i, s) for i, s in enumerate(still) if np.all(s.lo <= b) and np.all(s.hi >= a)]
        room = min(MOST_TILES + TILES_EACH * len(things), ALL_TILES)
        round_each = los[:, :2] - side, his[:, :2] + side
        for m, (i, s) in enumerate(near):
            say("ground", m, len(near))
            if s.size <= TILE * small and not s.land:
                hulls = whole[i] if i in whole else solids(s, most=4 * TILE_PARTS)
                whole[i] = hulls
            else:
                hulls = tiles(s, a, b, TILE * small, room, round_each)
                room = max(1, room - len(hulls) // 4)
            under += [Part(h, h.com, friction=how.get("friction", 0.5), bounce=how.get("bounce", 0.0)) for h in hulls]
        bottom = -math.inf if plane is not None else min([s.lo[2] for _i, s in near] or [lo[2]]) - 4.0 * float(sizes.max())
        last = grow == 8.0 or (len(near) == len(still) and not any(s.size > TILE * small or s.land for _i, s in near))  # (nothing is cut off)

        def here(p, q, where=round_each, bottom=bottom, last=last):
            if p[:, 2].min() < bottom:
                raise SettleError("there is nothing under them to land on")
            return last or bool(np.all(p[:, :2] >= where[0]) and np.all(q[:, :2] <= where[1]))

        got = fall(things, under, keep_path=keep_path, inside=here, tell=lambda f, n: say("fall", f, n), **how)
        if got is not None:
            break
    assert got is not None
    moves, at_rest, seconds, path = got
    for t, M in zip(things, moves, strict=True):
        t.M = M.copy()
    say("touch", 0, 1)
    gap, overlap = touch_up(things, still, floor) if at_rest else _left(_World(things, still, floor))
    moves = [t.M for t in things]
    if path:
        path[-1] = np.stack(moves)
    return Fallen(moves, at_rest, seconds, gap, overlap, path)


__all__ = ["BoxShape", "Fallen", "FieldShape", "MeshShape", "SettleError", "Sized", "Thing", "fall", "settle", "solids", "tiles", "touch_up"]
