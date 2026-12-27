# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate armor cut from the body it goes on, and moved with it (docs/plans/plate-armor.md, choices: ``armor.py``).

``make(package, armor, outfit)`` builds the plates round the body at rest, clear of the ready outfit worn underneath;
``Armor.pose`` is where they are at one frame. A plate is stiff: it is only ever turned and shifted. Three things keep
plates from cutting through each other:

- lames at a joint are surfaces of revolution about its axis (or parts of spheres about it), one inside the other, so
  sliding round the joint never brings one nearer to the next;
- each takes its share of the joint's turn (``Slide``), as far as its slots allow;
- what floats over other plates (pauldrons, tassets, fauld) is moved off them by the least turn and shift (``_settle``).

Lengths in metres, for a body ``wardrobe.TALL`` high; others get them scaled."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import armor as AR
from . import plates as PL
from .plates import Make, Solid, smooth, unit

GAP = 0.0009  # between one lame and the next
FRONT = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])


# -- how a plate goes with the body -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Slide:
    """A plate between two parts of the body: it stays with ``a`` and takes a share of the turn ``b`` makes about
    ``pivot``. Of ``n`` plates from ``a`` to ``b`` this is number ``k``; no two neighbours turn more than ``play``
    degrees against each other as long as the first one can still follow (0: no limit, the turn is shared evenly; below 0:
    as long as the last one can, so they stay with ``a``)."""

    a: str
    b: str = ""
    pivot: tuple = (0.0, 0.0, 0.0)
    k: int = 0
    n: int = 1
    play: float = 0.0
    base: float = 0.0  # the share the first plate takes anyway

    def share(self, angle: float) -> float:
        if self.n < 2:
            return self.base
        if self.play < 0.0:  # each hangs on the one before it
            return min(self.k / (self.n - 1), self.k * np.radians(-self.play) / max(angle, 1e-6))
        left = self.n - 1 - self.k
        f = (1.0 - self.base) * left / (self.n - 1)
        if self.play > 0.0 and angle > 1e-6:
            f = min(f, left * np.radians(self.play) / angle)
        return 1.0 - f


@dataclass
class Plate:
    piece: str  # "left pauldron"
    solid: Solid
    slide: Slide
    order: int = 0  # plates are moved off those with a lower number they are told to clear
    clear: tuple = ()  # names of groups it is kept outside of
    group: str = ""
    hinge: tuple | None = None  # (point, axis): it swings about this line only
    weights: np.ndarray | None = None  # (n, J) for what bends (gloves)
    lift: float = 0.0  # how far it may be moved off (metres); 0: it isn't
    hides: bool = True


def _rotvec(r: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(r).as_rotvec()


def _rot(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def _swing(r: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``r`` without its turn about ``d``: r = swing @ twist."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r).as_quat()
    t = d * (q[:3] @ d)
    n = np.sqrt(t @ t + q[3] ** 2)
    if n < 1e-9:
        return r
    return r @ Rotation.from_quat(np.r_[t, q[3]] / n).as_matrix().T


# -- the body as armor sees it ----------------------------------------------------------------------------------------
class Form:
    """What plates go round: the body and what is worn on it, each point with the part of the body it belongs to."""

    def __init__(self, package: str, worn=None, over: float = 0.0):
        from .core.package import read_character

        from . import wardrobe as WD

        b = self.b = WD._body(str(package), Path(package).stat().st_mtime_ns)
        ch = read_character(package)
        self.names = list(ch.skeleton.joints)
        self.bind = np.asarray(ch.skeleton.bind, float)
        self.k, self.j = b.scale, b.joints
        self.dofs = {s.joint: {d.name: (self.bind[self.names.index(s.joint), :3, :3] @ np.asarray(d.axis, float), d.min_deg, d.max_deg)
                               for d in s.dofs} for s in ch.joint_specs if s.joint in self.names}  # fmt: skip
        self.over = over * self.k
        x, w = [b.skin], [b.W]
        part = [np.stack([b.arm, b.hand, b.head, b.foot, b.side, b.down_arm, b.down_leg], 1)]
        from scipy.spatial import KDTree

        tree = KDTree(b.skin)
        more = [(q, False) for q, _n, _g in b.base]
        if worn is not None:
            for p in worn.pieces:
                if worn.settings["pieces"][p.name]["make"] in ("top", "legs", "shoes", "belt"):
                    more.append((p.points[np.unique(p.tris)], worn.settings["pieces"][p.name]["make"] == "top"))
        for q, soft in more:
            far, i = tree.query(q)
            if soft:  # a loose top is pressed flat by the plates: it takes up the padding rather than adding to it
                q = q + (b.skin[i] - q) * np.minimum(self.over / np.maximum(far, 1e-6), 1.0)[:, None]
            x.append(q)
            w.append(b.W[i])
            part.append(part[0][i])
        self.x, self.W = np.concatenate(x), np.concatenate(w)
        self.arm, self.hand, self.head, self.foot, self.side, self.down_arm, self.down_leg = np.concatenate(part).T
        self.of = {n: i for i, n in enumerate(self.names)}
        self.floor = float(self.x[:, 2].min())

    def share(self, *starts: str) -> np.ndarray:
        return self.W[:, [i for n, i in self.of.items() if n.startswith(starts)]].sum(1)

    def limb(self, s: str, what: str) -> np.ndarray:
        mine = self.side == (1.0 if s == "l" else -1.0)
        return mine & {"arm": self.arm > 0.6, "leg": (self.arm < 0.3) & (self.down_leg > 0.0), "hand": self.hand > 0.3}[what]

    def j_at(self, joint: str) -> np.ndarray:
        return self.bind[self.names.index(joint), :3, 3]


def _hull(pts: np.ndarray, m: int) -> np.ndarray | None:
    """How far (n, 2) ``pts`` reach from the origin at ``m`` angles, spanned like a string round them."""
    from .wardrobe import _support

    r = _support(pts, np.zeros(2), 2 * np.pi * np.arange(m) / m)
    return None if r is None or not np.isfinite(r).all() or r.min() < 1e-4 else r


class Tube:
    """The cuts of a limb along a line: how far out it reaches at each place ``s`` (metres from ``o`` along ``d``) and
    angle (0 towards ``u``, then towards ``v``)."""

    M = 72

    def __init__(self, x: np.ndarray, o, d, u, lo: float, hi: float, grow: float, step: float = 0.006, slab: float = 0.006, soft: int = 4, close: bool = False):
        from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

        self.o, self.d = np.asarray(o, float), unit(np.asarray(d, float))
        self.u = unit(np.asarray(u, float) - self.d * (np.asarray(u, float) @ self.d))
        self.v = np.cross(self.d, self.u)
        q = x - self.o
        a, b, c = q @ self.d, q @ self.u, q @ self.v
        self.s = np.linspace(lo, hi, max(int((hi - lo) / step), 4) + 1)
        rows = [_hull(np.stack([b[k], c[k]], 1), self.M) for k in (np.abs(a - s) < slab for s in self.s)]
        have = [i for i, r in enumerate(rows) if r is not None]
        if not have:
            raise ValueError("the body has too few points there to fit armor to")
        r = np.stack([rows[min(have, key=lambda h: abs(h - i))] for i in range(len(rows))])
        need, blur = r, lambda q, n=1.0: gaussian_filter(q, (n * soft / 4, n * 1.6 * (soft / 4) ** 0.5), mode=("nearest", "wrap"))
        for _ in range(14):  # smooth, and nowhere inside what it goes round
            r = blur(np.maximum(r, need))
        low = np.maximum(need - r, 0.0)
        low = blur(maximum_filter(low, (5, 9), mode=("nearest", "wrap")), 1.5)
        r = r + low
        if close:  # the smoothing fills hollows: come back in as far as that stays smooth and outside
            r = r - blur(minimum_filter(r - need, (9, 13), mode=("nearest", "wrap")), 0.8)
            r = r + np.maximum(need - r, 0.0).max()
        self.r = r + grow

    def at(self, s, a) -> np.ndarray:
        """The reach at ``s`` and angle ``a`` (radians)."""
        from scipy.ndimage import map_coordinates

        s, a = np.broadcast_arrays(np.asarray(s, float), np.asarray(a, float))
        i = np.clip((s - self.s[0]) / (self.s[1] - self.s[0]), 0, len(self.s) - 1)
        t = np.concatenate([self.r, self.r[:, :1]], 1)
        got = map_coordinates(t, [i.ravel(), ((a / (2 * np.pi)) % 1.0).ravel() * self.M], order=1, mode="nearest")
        return got.reshape(s.shape)

    def place(self, s, a, r) -> np.ndarray:
        s, a, r = np.broadcast_arrays(s, a, r)
        return self.o + s[..., None] * self.d + (r * np.cos(a))[..., None] * self.u + (r * np.sin(a))[..., None] * self.v


@dataclass
class Kit:
    """What every maker needs: the body, the piece's settings and what has been made so far."""

    f: Form
    name: str = ""
    p: dict = field(default_factory=dict)
    detail: float = 0.005
    every: dict = field(default_factory=dict)  # every piece of the armor and its settings
    plates: list = field(default_factory=list)
    memo: dict = field(default_factory=dict)

    @property
    def k(self) -> float:
        return self.f.k

    @property
    def grow(self) -> float:
        """From the skin (or cloth) to the inside of the plate."""
        return self.f.over + self.p["clearance"] * self.k

    @property
    def t(self) -> float:
        return self.p["thickness"] * self.k

    @property
    def names(self) -> tuple:
        return tuple(self.every)

    def roomiest(self, *kinds: str, side: str = "") -> Kit:
        """This kit asking for the most room any worn piece of ``kinds`` (on one ``side``) does: what pieces share is
        measured once, and must fit all of them."""
        them = [self.p, *(p for n, p in self.every.items() if AR.KIND[n] in kinds and (not side or _side(n) == side))]
        return replace(self, p={**self.p, **{w: max(p[w] for p in them) for w in ("clearance", "thickness", "edge_size")}})

    def make(self, **more) -> Make:
        p, k = self.p, self.k
        return replace(Make(self.t, p["edge"], p["edge_size"] * k, 0.0 if p["trim"] == "none" else p["trim_width"] * k, 0.0008 * k, self.detail * k), **more)

    def cells(self, long: float, least: int = 6) -> int:
        return max(int(np.ceil(abs(long) / (self.detail * self.k))), least) + 1

    def add(self, solids, slide: Slide, **more) -> Plate | None:
        solids = [s for s in (solids if isinstance(solids, list) else [solids]) if s is not None]
        if not solids:
            return None
        self.plates.append(Plate(self.name, PL.join(solids), slide, **more))
        return self.plates[-1]

    def rivet(self, s: Solid | None, gap: float = 0.03, inset: float | None = None, only=None, r: float = 0.0032) -> list:
        """Rivets along the edges of a plate."""
        if s is None or self.p["rivets"] <= 0:
            return []
        k = self.k
        if inset is None:
            inset = 0.5 * self.p["trim_width"] if self.p["trim"] != "none" else 0.009
            inset = max(inset, 0.0035 + (0.0 if self.p["edge"] == "plain" else self.p["edge_size"]))
        at, n = PL.along_edge(s, gap * k / self.p["rivets"], inset * k, only)
        return [PL.rivets(at + 0.0005 * k * n, n, r * k)] if len(at) else []


def _flutes(a: np.ndarray, count: int) -> np.ndarray:
    """0..1 over ``a`` in -1..1: raised lines with hollows between them, none at the ends."""
    if not count:
        return np.zeros_like(a)
    return (np.abs(np.cos(0.5 * np.pi * count * (a + (0 if count % 2 else 1.0 / count)))) ** 0.55) * smooth((1.0 - np.abs(a)) / 0.25)


def _keel(a: np.ndarray) -> np.ndarray:
    """0..1: a ridge along a = 0 that runs out at -1 and 1."""
    return np.maximum(1.0 - np.sqrt(a * a + 0.0016), 0.0) ** 1.5


# -- a joint of lames -------------------------------------------------------------------------------------------------
@dataclass
class Joint:
    """Where a joint's lames lie: round ``axis`` through ``pivot``, angles from ``e1`` (along part a) towards ``e2`` (the side
    that opens). ``width`` and ``mid``: half its width along the axis and where its middle is; ``r``: inside radius."""

    pivot: np.ndarray
    axis: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    whole: float  # from part a's direction to part b's round the open side, at rest
    lo: float  # the least and most that gets to be
    hi: float
    width: float = 0.0
    mid: float = 0.0
    r: float = 0.0
    square: float = 2.6  # how upright its ends stand

    def rim(self, x) -> np.ndarray:
        """The inside radius at ``x`` along the axis."""
        q = np.clip(np.abs((np.asarray(x, float) - self.mid) / self.width), 0.0, 1.0)
        return self.r * (1.0 - q**self.square) ** (1 / self.square)

    def out(self, x: np.ndarray, by: float) -> tuple[np.ndarray, np.ndarray]:
        """The rim moved out ``by`` along its own normal: (places along the axis, radii). Lames one inside the other stay
        as far apart at their upright ends as over the middle."""
        h = 1e-4 * self.width
        lo, hi = self.mid - self.width, self.mid + self.width
        a, b = np.clip(x - h, lo, hi), np.clip(x + h, lo, hi)
        dx, dr = b - a, self.rim(b) - self.rim(a)
        long = np.hypot(dx, dr)
        return x - by * dr / long, self.rim(x) + by * dx / long

    def place(self, x, a, r) -> np.ndarray:
        x, a, r = np.broadcast_arrays(x, a, r)
        return self.pivot + x[..., None] * self.axis + (r * np.cos(a))[..., None] * self.e1 + (r * np.sin(a))[..., None] * self.e2

    def seen(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(along the axis, angle, radius) of points."""
        q = x - self.pivot
        a, b = q @ self.e1, q @ self.e2
        return q @ self.axis, np.arctan2(b, a) % (2 * np.pi), np.hypot(a, b)


def _joint(f: Form, joint: str, dof: str, to_a: np.ndarray, to_b: np.ndarray, hint: np.ndarray) -> Joint:
    """The joint's hinge. ``to_a``, ``to_b``: from it along the two parts. ``hint``: the side that opens."""
    axis, lo, hi = f.dofs[joint][dof]
    axis = unit(axis)
    e1 = unit(to_a - axis * (to_a @ axis))
    e2 = np.cross(axis, e1)
    if e2 @ hint < 0:
        axis, e2 = -axis, -e2
        lo, hi = -hi, -lo
    b = to_b - axis * (to_b @ axis)
    whole = float(np.degrees(np.arctan2(b @ e2, b @ e1)) % 360.0)
    ends = (whole + lo, whole + hi)  # part b turns the way the angle grows
    return Joint(f.j_at(joint), axis, e1, e2, whole, min(ends), max(ends))


def _fit(jt: Joint, pts: np.ndarray, grow: float, span: tuple[float, float], round_: float = 0.0) -> Joint:
    """The joint's width and radius from the points ``pts`` it goes over: those between the angles ``span``."""
    x, a, r = jt.seen(pts)
    k = (np.degrees(a) > span[0]) & (np.degrees(a) < span[1])
    if k.sum() < 6:
        raise ValueError("the body has too few points at a joint to fit armor to")
    near = k & (r < np.quantile(r[k], 0.98))
    lo, hi = x[near].min(), x[near].max()
    jt.mid, jt.width = 0.5 * (lo + hi), (0.5 * (hi - lo) + grow) * 1.12
    if round_:
        jt.width = max(jt.width, round_)
    jt.r = 1.0
    jt.r = float((r[near] / np.maximum(jt.rim(x[near]), 0.35)).max()) + grow
    if round_:
        jt.r = max(jt.r, round_)
    return jt


def _reach_of(jt: Joint, tube: Tube, sign: float, start: float, thick: float, half: float = 95.0) -> tuple[float, float]:
    """(how far from the joint the limb's plate has to end so its rim stays inside the lames, the angle its rim is seen at).
    ``start``: where the joint is along the tube; ``sign``: which way the limb goes from it."""
    a = np.radians(np.linspace(-half, half, 41))
    s = start + sign * np.linspace(0.0, 0.12, 121)[:, None]
    p = tube.place(s, a[None], tube.at(s, a[None]) + thick)
    x, _ang, r = jt.seen(p.reshape(-1, 3))
    room = (jt.rim(x) - r).reshape(p.shape[:2]).min(1)
    ok = np.flatnonzero(room > 0.0015)
    if not len(ok):
        return 0.0, 60.0
    i = int(ok[-1])
    out = float(np.max(tube.at(np.full(1, start + sign * 0.001 * i), np.zeros(1)))) + thick
    return 0.001 * i, float(np.degrees(np.arcsin(min(out / jt.r, 0.97))))


def lames(kit: Kit, jt: Joint, a: str, b: str, ends: tuple[float, float], n: int, *, lap: float = 9.0, cop: float = 0.0, keel: float = 0.0,
          flutes: int = 0, points: float = 0.0, side: float = 0.95, dress=None, order: int = 0, group: str = "", make: Make | None = None,
          rivet: bool = True, taper: float = 0.45, edge: str | None = None) -> list:  # fmt: skip
    """``n`` lames over a hinge, sharing its turn: ``ends`` are the angles taken by the plates either side. Each is part of
    a surface of revolution about the hinge. The middle one is outermost (``cop``: how much it is domed)."""
    k = kit.k
    mk = make or kit.make()
    least, most = jt.lo - sum(ends), jt.hi - sum(ends)
    now = jt.whole - sum(ends)
    w = (most + (n - 1) * lap) / n
    w = min(max(w * 1.04, 24.0), max(least, 24.0)) if least > 24.0 else w
    deep = mk.thickness + GAP * k
    m = (n - 1) / 2
    out = []
    wide = min(max(least, w), w * 1.35)
    for i in range(n):
        middle = abs(i - m) < 0.25
        own = wide if middle else w
        c = ends[0] + w / 2 + i * (now - w) / max(n - 1, 1)
        # no two lie equally far out: when the joint is straight, those on both sides of the middle one overlap too
        nest = (n - 1 if middle else 2 * i if i < m else 2 * (n - 1 - i) + 1) * deep
        rows, cols = kit.cells(np.radians(own) * jt.r, 6), kit.cells(2.6 * jt.width, 8)
        bb = np.linspace(-1, 1, cols)
        aa = np.linspace(-1, 1, rows)
        A, B = np.meshgrid(aa, bb, indexing="ij")
        x = jt.mid + jt.width * side * np.sin(0.5 * np.pi * B)
        q = (x - jt.mid) / jt.width
        over = 1.0 + (0.12 * points if middle else 0.0)
        ang = np.radians(c + 0.5 * own * A * over)
        same = keel * 0.006 * k * _keel(q * 1.6) + 0.0016 * k * _flutes(q * 1.1, flutes)  # alike in every lame, so they still slide
        x, r = jt.out(x, nest)
        r = r + same
        relief = None
        if middle and cop:
            relief = cop * k * (1.0 - A * A) * np.clip(1.0 - q * q, 0, 1) ** 1.2
        half = 0.5 * own * (1.0 - taper * np.abs(q) ** 2.5)
        if middle and points:
            half = half * (1.0 + 0.12 * points * (1.0 - np.minimum(np.abs(q) / 0.35, 1.0)))
        edge_a = np.radians(half - np.abs(0.5 * own * A * over)) * np.maximum(r, 0.35 * jt.r)
        edge_x = (1.0 - np.abs(np.sin(0.5 * np.pi * B))) * jt.width + 1e-6
        keep = np.minimum(edge_a, edge_x + 0.002 * k)
        free = np.where(np.abs(q) < 0.92, 0.05, 0.0)
        s = PL.plate(jt.place(x, ang, r), jt.place(x, ang, r + 0.01) - jt.place(x, ang, r), keep, mk, relief=relief,
                     edge=(edge or mk.edge) if middle else "plain", band=mk.band if middle else 0.0, free=free)  # fmt: skip
        if s is None:
            continue
        solids = [s]
        if middle:
            if dress is not None:
                solids += dress(s, jt, c, nest)
        if rivet and kit.p["rivets"] > 0:
            for sgn in (-1, 1):  # the pivots at both ends
                xx = jt.mid + sgn * 0.88 * side * jt.width
                rr = jt.rim(xx) + nest + mk.thickness
                pp = jt.place(np.array([xx]), np.radians([c]), np.array([rr]))
                i0 = int(np.argmin(((s.skin - pp) ** 2).sum(1)))
                solids.append(PL.rivets(s.skin[[i0]], s.normal[[i0]], 0.0028 * k))
        out.append(kit.add(solids, Slide(a, b, tuple(jt.pivot), i, n), order=order, group=group))
    return out


# -- shells round a limb ----------------------------------------------------------------------------------------------
def shell(kit: Kit, tube: Tube, s0, s1, *, wrap: float = 360.0, front: float = 0.0, extra=None, relief=None, edge: str | None = None,
          band: float | None = None, make: Make | None = None, trim=None, grow: float = 0.0,
          rim=None) -> Solid | None:  # fmt: skip
    """A plate along a limb from ``s0`` to ``s1`` (numbers, or functions of the angle), ``wrap`` degrees round about ``front``."""
    f0, f1 = (g if callable(g) else (lambda a, g=g: np.full_like(a, g)) for g in (s0, s1))
    whole = wrap >= 359.0
    turn = np.radians(np.linspace(0, 360, 145))
    lo, hi = f0(turn).min(), f1(turn).max()
    wide = float(tube.r.mean()) * np.radians(min(wrap, 360.0))
    cols, rows = kit.cells(wide, 10), kit.cells(hi - lo, 5)
    a = np.radians(front) + (2 * np.pi * np.arange(cols) / cols if whole else np.radians(np.linspace(-wrap / 2, wrap / 2, cols)))
    off = np.angle(np.exp(1j * (a - np.radians(front))))
    A, S = np.meshgrid(a, np.linspace(0, 1, rows))
    O = np.broadcast_to(off, A.shape)
    # rows follow both ends, so an even edge needs no cutting
    lo_a, hi_a = f0(off)[None], f1(off)[None]
    s = lo_a + S * (hi_a - lo_a)
    r = tube.at(s, A) + grow
    if extra is not None:
        r = r + extra(s, O)
    x = tube.place(s, A, r)
    keep = None if trim is None else trim(s, O, x)
    h = None if relief is None else relief(s, O)
    return PL.plate(x, tube.place(s, A, r + 0.01) - x, keep, make or kit.make(), closed=whole, relief=h, edge=edge, band=band, rim=rim)


def _straps(kit: Kit, tube: Tube, at: list, wrap: float, front: float = 0.0, grow: float = 0.0, width: float = 0.016) -> list:
    """Leather bands that close the open back of a shell."""
    out = []
    gap = 360.0 - wrap
    if gap < 8.0:
        return out
    k = kit.k
    for s in at:
        a = np.radians(front + 180.0 + np.linspace(-0.5 * gap - 7.0, 0.5 * gap + 7.0, max(int(gap / 6), 8)))
        t = np.linspace(-1, 1, len(a))
        r = tube.at(np.full(len(a), s), a) + grow + 0.0004 * k + smooth((np.abs(t) - 1.0 + 16.0 / (gap + 14.0)) * 30.0 / 16.0) * (kit.t + 0.0006 * k)
        for _ in range(3):
            r[1:-1] = 0.5 * r[1:-1] + 0.25 * (r[:-2] + r[2:])
        x = tube.place(np.full(len(a), s), a, r)
        n = tube.place(np.full(len(a), s), a, r + 0.01) - x
        out += PL.strap(x, n, width * k, 0.0022 * k)
        out.append(PL.rivets(x[[1, -2]] + 0.0022 * k * unit(n[[1, -2]]), unit(n[[1, -2]]), 0.003 * k))
    return out


def _limb_relief(kit: Kit, s0: float, s1: float, wide: float = 60.0, high: float = 0.007):
    """A keel or flutes along the front of a limb's plate, running out at its ends."""
    p, k = kit.p, kit.k
    if not (p["keel"] or p["flutes"]):
        return None

    def relief(s, a):
        t = (s - s0) / (s1 - s0)
        fade = smooth(t / 0.18) * smooth((1.0 - t) / 0.18)
        q = np.degrees(a) / wide
        return fade * k * (p["keel"] * high * _keel(np.clip(q, -1, 1)) + 0.0028 * _flutes(np.clip(q, -1, 1), p["flutes"]))

    return relief


def _spike(at, n, long: float, r: float, bend=None) -> Solid:
    t = np.linspace(0, 1, 9)
    path = np.asarray(at) + t[:, None] * long * np.asarray(n) + (0 if bend is None else (t**2)[:, None] * np.asarray(bend))
    path[0] -= 0.25 * r * np.asarray(n)
    return PL.tube(path, r * np.maximum((1 - t) ** 0.85, 0.03), PL.METAL, 14)


# -- arms -------------------------------------------------------------------------------------------------------------
def _side(name: str) -> str:
    return "l" if name.startswith("left") else "r"


def _arm(kit: Kit, s: str) -> dict:
    """The measures of one arm that its pieces share."""
    if f"arm {s}" in kit.memo:
        return kit.memo[f"arm {s}"]
    kit = kit.roomiest("rerebraces", "couters", "vambraces", side=s)
    f, k = kit.f, kit.k
    sh, el, wr = (f.j_at(f"{s}_{n}") for n in ("uparm", "lowarm", "wrist"))
    away = np.array([1.0 if s == "l" else -1.0, 0.0, 0.0])
    jt = _joint(f, f"{s}_lowarm", "flexion", unit(sh - el), unit(wr - el), -(unit(sh - el) + unit(wr - el)) - 0.3 * FRONT)
    mine = f.limb(s, "arm") & (f.hand < 0.5)
    up_long, low_long = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
    grow = kit.grow
    upper = Tube(f.x[mine & (f.arm > 0.9) & (f.down_arm < 1.15)], sh, el - sh, jt.e2, 0.1 * up_long, up_long, grow, slab=0.012, soft=9)
    lower = Tube(f.x[mine & (f.down_arm > 0.85)], el, wr - el, jt.e2, 0.0, 1.0 * low_long, grow, slab=0.010, soft=6, close=True)
    # the forearm turns inside its plate, so towards the wrist the plate gets round
    t = smooth((lower.s / low_long - 0.45) / 0.45)[:, None]
    lower.r = (1 - t) * lower.r + t * lower.r.max(1, keepdims=True)
    a, b = 55.0, jt.whole - 55.0
    near = mine & (np.linalg.norm(f.x - el, axis=1) < 0.085 * k)
    _fit(jt, f.x[near], grow, (a, b))
    edge = kit.t + 2.2 * kit.p["edge_size"] * k
    jt.r = max(jt.r, 1.18 * (max(upper.at(np.array([up_long - 0.035 * k]), np.zeros(1))[0], lower.at(np.array([0.035 * k]), np.zeros(1))[0]) + edge))
    jt.width = max(jt.width, 1.04 * (max(upper.at(np.array([up_long - 0.03 * k] * 2), np.pi * np.array([0.5, 1.5])).max(),
                                         lower.at(np.array([0.03 * k] * 2), np.pi * np.array([0.5, 1.5])).max()) + edge) + abs(jt.mid))  # fmt: skip
    hu, au = _reach_of(jt, upper, -1.0, up_long, edge)
    hl, al = _reach_of(jt, lower, 1.0, 0.0, edge)
    got = {"sh": sh, "el": el, "wr": wr, "away": away, "elbow": jt, "upper": upper, "lower": lower, "up_long": up_long, "low_long": low_long,
           "hu": hu, "hl": hl, "ends": (au, al)}  # fmt: skip
    kit.memo[f"arm {s}"] = got
    return got


def _crook(end: float, sign: float, deep: float, top: float):
    """The end of a limb's plate at a joint: straight over the open side, cut away on the side that closes."""

    def f(a):
        t = smooth((np.abs(np.degrees(a)) - 75.0) / 75.0)
        return end + sign * np.minimum(deep * t, top)

    return f


def rerebrace(kit: Kit):
    s = _side(kit.name)
    m = _arm(kit, s)
    top = _shoulder(kit, s)["tube"]
    end = m["up_long"] - m["hu"]
    if end - top < 0.03 * kit.k:
        return
    tube = m["upper"]
    c = _crook(end, -1.0, 0.080 * kit.k, 0.75 * (end - top))
    out = np.arctan2(m["away"] @ tube.v, m["away"] @ tube.u)
    first = lambda a: top + 0.065 * kit.k * smooth((0.45 - np.cos(a - out)) / 1.2)  # hollowed out for the armpit  # noqa: E731
    wrap, front = 200.0, float(np.degrees(out))  # open against the chest
    sol = shell(kit, tube, first, c, wrap=wrap, front=front, relief=_limb_relief(kit, top, end))
    straps = _straps(kit, tube, [top + 0.62 * (end - top)], wrap, front)
    kit.add([sol, *kit.rivet(sol, 0.035, only=lambda q: (q - m["el"]) @ -tube.d < 0.07 * kit.k), *straps], Slide(f"{s}_uparm"), group=f"{s} upper arm")


def vambrace(kit: Kit):
    s, k, p = _side(kit.name), kit.k, kit.p
    m = _arm(kit, s)
    tube = m["lower"]
    glove = kit.every.get(kit.name.replace("vambrace", "gauntlet"))
    end = m["low_long"] - (0.045 + 0.07 * glove["cuff"] if glove and (glove["cuff"] or glove["fingers"]) else 0.028) * k  # a gauntlet's cuff goes over it
    c = _crook(m["hl"], 1.0, 0.075 * k, 0.10 * k)
    flare = lambda q, _a: 0.012 * p["flare"] * k * smooth((q - end + 0.03 * k) / (0.03 * k)) * 0.5  # noqa: E731
    sol = shell(kit, tube, c, end, extra=flare, relief=_limb_relief(kit, m["hl"], end))
    kit.memo[f"vambrace {s}"] = end, kit.t, (0.006 * p["flare"] + 2.2 * p["edge_size"]) * k
    kit.add([sol, *kit.rivet(sol, 0.03, only=lambda q: (q - m["wr"]) @ tube.d < -0.6 * m["low_long"] + 0.05 * k)], Slide(f"{s}_lowarm~"), group=f"{s} forearm")


def _wing(kit: Kit, jt: Joint, x: float, sgn: float, big: float, centre: float):
    """The fan at the side of an elbow or knee: a shaped disc about the hinge."""
    k, p = kit.k, kit.p
    g = np.linspace(-1.0, 1.0, max(kit.cells(2.2 * big, 12), 21))
    U, V = np.meshgrid(g, g, indexing="ij")
    r, a = np.maximum(np.abs(U), np.abs(V)), np.arctan2(V, U)  # a square drawn into a disc
    # three lobes towards the open side, small behind
    shape = 0.62 + 0.38 * np.cos(0.5 * a) ** 2 * (1.0 + 0.30 * p["points"] * np.abs(np.cos(1.5 * a)) ** 3 - 0.16 * (1 - np.cos(3 * a)) / 2)
    rr = big * r * shape
    h = 0.10 * big * (1 - r**2) + 0.0022 * k * _flutes(np.clip(a / 2.0, -1, 1), max(p["flutes"], 0)) * r
    pts = jt.pivot + (x + sgn * h)[..., None] * jt.axis
    q = a + np.radians(centre)
    pts = pts + (rr * np.cos(q))[..., None] * jt.e1 + (rr * np.sin(q))[..., None] * jt.e2
    out = np.broadcast_to(sgn * jt.axis, pts.shape)
    s = PL.plate(pts, out, None, kit.make())
    c = jt.pivot + (x + sgn * 0.10 * big) * jt.axis
    return [s, PL.rivets(c[None] + 0.8 * kit.t * sgn * jt.axis, (sgn * jt.axis)[None], 0.0062 * k)] if s is not None else []


def _cop(kit: Kit, jt: Joint, outer: float, clear: float):
    """What the middle lame of an elbow or knee carries: its wing on the outer side, a spike."""
    p, k = kit.p, kit.k

    def dress(s: Solid, jt: Joint, c: float, nest: float) -> list:
        out = []
        if p["wing"] > 0:
            x = jt.mid + outer * max(jt.width + nest + kit.t + 0.002 * k, clear)
            out += _wing(kit, jt, x, outer, (0.026 + 0.034 * p["wing"]) * p["size"] ** 0.5 * k, c)
        if p["spikes"]:
            for q in np.linspace(-0.45, 0.45, p["spikes"]) if p["spikes"] > 1 else [0.0]:
                at = jt.place(np.array([jt.mid + q * jt.width]), np.radians([c]), np.array([jt.r + 0.004 * k]))[0]
                i = int(np.argmin(((s.skin - at) ** 2).sum(1)))
                out.append(_spike(s.skin[i], s.normal[i], 0.045 * p["size"] * k, 0.011 * k))
        return out

    return dress


def couter(kit: Kit):
    s, p = _side(kit.name), kit.p
    m = _arm(kit, s)
    jt = m["elbow"]
    outer = 1.0 if jt.axis @ m["away"] > 0 else -1.0
    a = np.pi / 2 * np.array([1.0, -1.0])
    clear = max(float(m["upper"].at(np.full(2, m["up_long"] - q * kit.k), a).max()) for q in (0.02, 0.05)) + kit.t + 0.004 * kit.k
    clear = max(clear, max(float(m["lower"].at(np.full(2, q * kit.k), a).max()) for q in (0.02, 0.05)) + kit.t + 0.004 * kit.k)
    lames(kit, jt, f"{s}_uparm", f"{s}_lowarm~", (m["ends"][0], m["ends"][1]), p["lames"], cop=0.010 * p["size"] + 0.012 * (p["size"] - 1), keel=p["keel"], flutes=0,
          points=p["points"], dress=_cop(kit, jt, outer, clear), group=f"{s} elbow")  # fmt: skip


# -- hands ------------------------------------------------------------------------------------------------------------
FINGERS = ("index", "middle", "ring", "pinky", "thumb")


def gauntlet(kit: Kit):
    f, p, k, s = kit.f, kit.p, kit.k, _side(kit.name)
    m = _arm(kit, s)
    wr, el = m["wr"], m["el"]
    knuckles = {n: f.j_at(f"{s}_{n}1") for n in FINGERS[:4]}
    mid = 0.5 * (knuckles["middle"] + knuckles["ring"])
    ahead = unit(mid - wr)
    across = unit(knuckles["index"] - knuckles["pinky"])
    back = unit(np.cross(ahead, across))
    pts = f.x[f.limb(s, "hand")]
    curl = f.dofs[f"{s}_middle1"]["flexion"]
    tip = f.j_at(f"{s}_middle_null") - knuckles["middle"]
    if (_rot(np.radians(20.0) * unit(curl[0])) @ tip - tip) @ back > 0:  # fingers bend away from the back of the hand
        back = -back
    grow = 0.35 * f.over + 0.6 * p["clearance"] * k  # a glove, not a padded sleeve
    thin = kit.make(thickness=0.75 * kit.t, band=0.6 * kit.make().band)
    if not p["cuff"] and not p["fingers"]:  # a plain leather glove
        glove = _glove(kit, s, 0.35 * grow)
        if glove is not None:
            kit.plates.append(glove)
        return
    # the cuff: a funnel from the wrist over the end of the forearm's plate, no wider than that needs
    low = m["lower"]
    cone = 1.0 * m["low_long"]
    long = (0.05 + 0.07 * p["cuff"]) * k
    jt = _joint(f, f"{s}_wrist", "flexion", unit(el - wr), ahead, back)
    around = f.b.skin[(np.linalg.norm(f.b.skin - wr, axis=1) < 0.03 * k) & (f.b.side == (1.0 if s == "l" else -1.0))]
    tube = Tube(f.x[f.limb(s, "arm") & (f.down_arm > 1.2)], wr, el - wr, back, 0.0, 0.6 * cone, 0.0, soft=2)
    turn = np.linspace(-np.pi, np.pi, 73)
    neck = lambda a: tube.at(np.full_like(a, 0.02 * k), a) + grow + 0.001 * k  # as flat as the wrist it turns with  # noqa: E731
    edge = neck(turn) + kit.t
    wide, high = float((edge * np.abs(np.sin(turn))).max()), float((edge * np.cos(turn)).max())  # the lames lie over the back only
    _fit(jt, around, grow, (55.0, jt.whole - 40.0))
    jt.r, jt.width = max(jt.r, 1.16 * high), max(jt.width, 1.16 * wide)
    jt.r, jt.width = max(jt.r, 0.75 * jt.width), max(jt.r, jt.width)  # not far from a ball: the wrist turns sideways in it too
    jt.mid, jt.square = 0.0, 2.0
    inside = 1.0 - (edge * np.sin(turn) / jt.width) ** 2 - (edge * np.maximum(np.cos(turn), 0.0) / jt.r) ** 2
    top = jt.r * float(np.sqrt(max(inside.min(), 0.05)))  # the cuff begins where its rim still lies inside the lames
    # behind the first lame it opens into a round funnel, no wider than the forearm's plate needs, which turns under it
    out = max(float(np.sqrt(jt.r**2 - high**2)) + 0.001 * k, top)
    q0 = np.linspace(out, top + long + 0.02 * k, 60)
    need = tube.at(q0[:, None], turn[None]).max(1) + grow
    met = out + 0.6 * (top + long - out)  # where it has become round
    if f"vambrace {s}" in kit.memo:
        end_v, thick, rolled = kit.memo[f"vambrace {s}"]
        under = cone - q0 < end_v + 0.004 * k
        plate = low.at((cone - q0)[:, None], turn[None]).max(1) + thick + rolled * (cone - q0 > end_v - 0.014 * k)
        need = np.where(under, plate, need)
        met = max(cone - end_v - 0.004 * k, out + 0.01 * k)
    need = need + 0.0025 * k
    far = q0 >= met
    first_r = float(need[far][0])
    lean = max(float(((need[far] - first_r) / np.maximum(q0[far] - met, 0.004 * k)).max()), 0.10)

    def cuff_r(q, a):
        t = np.clip((q - top) / long, 0, 1)
        w = np.clip((q - out) / (met - out), 0, 1)
        want = neck(a) * (1 - w) + (first_r + lean * (np.maximum(q, met) - met)) * w + 0.014 * p["flare"] * k * t**2.5
        want = np.maximum(want, tube.at(q, a) + grow)
        return want - tube.at(q, a + 0.0)

    point = lambda a: long + top + 0.02 * p["points"] * k * np.maximum(1 - np.abs(np.degrees(a)) / 70.0, 0) - 0.012 * k * smooth((np.abs(np.degrees(a)) - 100) / 60)  # noqa: E731
    cuff = shell(kit, tube, 0.85 * top, point, extra=cuff_r, rim=lambda q: (q - wr) @ tube.d > top + 0.6 * long, relief=_limb_relief(kit, top, top + long, 70.0, 0.004))
    kit.add([cuff, *kit.rivet(cuff, 0.024, only=lambda q: (q - wr) @ tube.d > top + 0.75 * long)], Slide(f"{s}_lowarm"), group=f"{s} cuff", order=1)
    # the back of the hand
    hand = pts[(f.share(*(f"{s}_{n}{i}" for n in FINGERS for i in "123"))[f.limb(s, "hand")] < 0.6)]
    thumb_out = f.share(f"{s}_thumb")[f.limb(s, "hand")][(f.share(*(f"{s}_{n}{i}" for n in FINGERS for i in "123"))[f.limb(s, "hand")] < 0.6)] < 0.3
    hl = float(np.linalg.norm(mid - wr))
    plate_t = Tube(hand[thumb_out], wr, ahead, back, 0.0, hl, grow, soft=5)
    jr = 0.0105 * k + grow + 0.4 * thin.thickness  # the knuckles' lames
    end = lambda a: hl - 0.8 * jr - 0.010 * k * smooth(np.abs(np.degrees(a)) / 80)  # noqa: E731
    first = 0.62 * jt.r
    lift = lambda q, a: 0.002 * k * np.cos(np.clip(a, -1.5, 1.5))  # noqa: E731
    sol = shell(kit, plate_t, first, end, wrap=165.0, extra=lift, make=thin)
    solids = [sol, *kit.rivet(sol, 0.02, 0.007, r=0.0022)]
    if p["spikes"] and sol is not None:
        for n in FINGERS[:4]:
            i = int(np.argmin(((sol.skin - (knuckles[n] - 1.2 * jr * ahead + jr * back)) ** 2).sum(1)))
            solids.append(_spike(sol.skin[i], sol.normal[i], 0.022 * k, 0.0065 * k))
    kit.add(solids, Slide(f"{s}_wrist"), group=f"{s} hand")
    under = [float(np.degrees(np.arcsin(min(r / jt.r, 0.95)))) + 3.0 for r in (high, float(plate_t.at(np.full(21, first), np.linspace(-1.2, 1.2, 21)).max()) + thin.thickness)]
    lames(kit, jt, f"{s}_lowarm", f"{s}_wrist", (under[0], under[1]), 5, make=replace(thin, band=0.0), group=f"{s} wrist", rivet=False, side=0.86)
    if p["fingers"]:
        for n in FINGERS:
            _finger(kit, s, n, back, grow, replace(thin, thickness=0.55 * kit.t, band=0.0))
    glove = _glove(kit, s, 0.35 * grow)
    if glove is not None:
        kit.plates.append(glove)


def _finger(kit: Kit, s: str, n: str, back: np.ndarray, grow: float, mk: Make) -> None:
    f, k = kit.f, kit.k
    chain = [f"{s}_{n}{i}" for i in (1, 2, 3)] + [f"{s}_{n}_null"]
    at = [f.j_at(c) for c in chain]
    pts = {c: f.x[f.W[:, f.of[c]] > 0.4] for c in chain[:3]}
    mine = f.x[f.share(f"{s}_{n}1", f"{s}_{n}2", f"{s}_{n}3") > 0.6]
    joints = {}
    for i in (1, 2) if n == "thumb" else (0, 1, 2):
        c = chain[i]
        to_a = unit((at[i - 1] if i else f.j_at(f"{s}_wrist")) - at[i])
        up = back if n != "thumb" else np.cross(unit(at[2] - at[1]), unit(f.dofs[chain[1]]["flexion"][0]))
        if n == "thumb":
            tip = at[3] - at[1]
            up = -up if (_rot(np.radians(20.0) * unit(f.dofs[c]["flexion"][0])) @ tip - tip) @ up > 0 else up
        jt = _joint(f, c, "flexion", to_a, unit(at[i + 1] - at[i]), up)
        own = f.x[f.limb(s, "hand")] if i == 0 else mine  # a knuckle sits in the hand
        near = own[(np.linalg.norm(own - at[i], axis=1) < 0.016 * k) & (np.abs((own - at[i]) @ jt.axis) < 0.011 * k)]
        if len(near) < 12:
            continue
        _fit(jt, near, grow, (60.0, jt.whole - 60.0))
        joints[i] = jt
    stack = 2 * (mk.thickness + GAP * k) + mk.thickness  # three lames
    half = [1.0, 1.0, 1.0]  # to the middle between it and its neighbours
    if n != "thumb":
        order = FINGERS[:4]
        for i in range(3):
            next_to = [f.j_at(f"{s}_{o}{i + 1}") for o in order if abs(order.index(o) - order.index(n)) == 1]
            half[i] = 0.46 * min(np.linalg.norm(q - at[i] - (at[i + 1] - at[i]) * np.clip((q - at[i]) @ (at[i + 1] - at[i]) / ((at[i + 1] - at[i]) ** 2).sum(), 0, 1)) for q in next_to) - 0.0005 * k
            if i in joints:
                joints[i].width = max(min(joints[i].width, half[i] - stack), 0.003 * k)
                joints[i].mid = 0.0 if half[i] - stack <= joints[i].width else joints[i].mid
    for i in range(3):
        if i == 0 and n == "thumb":
            up = joints[1].e2 if 1 in joints else back
        else:
            up = joints[i].e2 if i in joints else back
        a, b = at[i], at[i + 1]
        long = float(np.linalg.norm(b - a))
        own = pts[chain[i]]
        if len(own) < 20 or long < 0.004:
            continue
        tip = i == 2
        reach = long + (0.35 * long if tip else 0.0)
        t = Tube(own, a, b - a, up, 0.1 * long, 0.95 * reach if tip else 0.92 * long, grow, step=0.002, slab=0.004 * k, soft=3)
        cap = joints[i].width / 1.12 if i in joints else t.r.max()
        t.r = np.minimum(t.r, max(cap, 0.006 * k))
        t.r = np.minimum(t.r, (max(half[i], 0.004 * k) - mk.thickness) / np.maximum(np.abs(np.sin(2 * np.pi * np.arange(t.M) / t.M)), 0.2))
        for j, sign in ((i, 1.0), (i + 1, -1.0)):  # its ends tuck under the lames
            if j in joints:
                q = t.at(np.full(3, 0.5 * long), np.radians([-60.0, 0.0, 60.0])).max() + mk.thickness
                joints[j].r = max(joints[j].r, 1.16 * q)
        kit.memo[(s, n, i)] = (t, long, reach, tip)
    for i in range(3):
        if (s, n, i) not in kit.memo:
            continue
        t, long, reach, tip = kit.memo.pop((s, n, i))
        q = float(t.at(np.full(3, 0.5 * long), np.radians([-50.0, 0.0, 50.0])).max()) + mk.thickness
        s0 = 0.86 * np.sqrt(max(joints[i].r ** 2 - q * q, 0.0)) if i in joints else 0.18 * long
        s1 = long - 0.86 * np.sqrt(max(joints[i + 1].r ** 2 - q * q, 0.0)) if i + 1 in joints else reach
        if s1 - s0 < 0.003 * k:
            continue
        shape = None
        if tip:
            shape = lambda x, _a, t=t, e=s1, c=0.011 * k: -t.at(x, _a) * (1 - np.sqrt(np.clip(1 - (np.clip(x - e + c, 0, None) / c) ** 2, 0.02, 1)))  # noqa: E731
        sol = shell(kit, t, s0, s1, wrap=170.0, extra=shape, make=mk, edge="plain")
        if sol is not None:
            kit.add(sol, Slide(chain[i]), group=f"{s} {n}")
    for i, jt in joints.items():
        a = chain[i - 1] if i else f"{s}_wrist"
        ends = (57.0, 57.0)
        lames(kit, jt, a, chain[i], ends, 3, make=mk, group=f"{s} {n}", rivet=False, side=0.9, lap=7.0, taper=0.3, edge="plain")


def _glove(kit: Kit, s: str, grow: float) -> Plate | None:
    """Leather over the hand under its plates: the hand's own surface, a little out, bending with it."""
    f, k = kit.f, kit.k
    b = f.b
    on = (b.hand > 0.35) & (b.side == (1.0 if s == "l" else -1.0))
    t = b.tris[on[b.tris].all(1)]
    if len(t) < 50:
        return None
    t = PL._largest(t, len(b.points))
    used, inv = np.unique(t, return_inverse=True)
    x = b.skin[used] + max(grow, 0.0012 * k) * b.skin_normal[used]
    t = inv.reshape(-1, 3)
    sol = Solid(x, t, np.full(len(t), PL.LINING), x, b.skin_normal[used], np.full(len(x), 0.05), t)
    rim = np.unique(np.concatenate(PL.loops(t, len(x))))
    from scipy.spatial import KDTree

    sol.deep = KDTree(x[rim]).query(x)[0]
    w = b.W[used].astype(float)
    return Plate(kit.name, sol, Slide(f"{s}_wrist"), group=f"{s} glove", weights=(w / w.sum(1, keepdims=True)).astype(np.float32))


# -- legs -------------------------------------------------------------------------------------------------------------
def _leg(kit: Kit, s: str) -> dict:
    if f"leg {s}" in kit.memo:
        return kit.memo[f"leg {s}"]
    kit = kit.roomiest("cuisses", "poleyns", "greaves", side=s)
    f, k = kit.f, kit.k
    hip, kn, ank = (f.j_at(f"{s}_{n}") for n in ("upleg", "lowleg", "foot"))
    jt = _joint(f, f"{s}_lowleg", "flexion", unit(hip - kn), unit(ank - kn), FRONT)
    mine = f.limb(s, "leg")
    up_long, low_long = np.linalg.norm(kn - hip), np.linalg.norm(ank - kn)
    grow = kit.grow
    upper = Tube(f.x[mine & (f.down_leg < 1.12) & (f.foot < 0.1)], hip, kn - hip, FRONT, 0.12 * up_long, up_long, grow, step=0.01, slab=0.008)
    calf = f.x[mine & (f.down_leg > 0.88) & (f.down_leg < 2.05) & (f.foot < 0.4)]
    lower = Tube(calf, kn, ank - kn, FRONT, 0.0, 1.0 * low_long, grow, step=0.01, slab=0.008)
    near = mine & (np.linalg.norm(f.x - kn, axis=1) < 0.12 * k)
    _fit(jt, f.x[near], grow, (58.0, jt.whole - 58.0))
    edge = kit.t + 2.2 * kit.p["edge_size"] * k
    jt.r = max(jt.r, 1.16 * (max(upper.at(np.array([up_long - 0.05 * k]), np.zeros(1))[0], lower.at(np.array([0.05 * k]), np.zeros(1))[0]) + edge))
    half = np.pi * np.array([0.5, 1.5])
    jt.width = max(jt.width, 1.04 * (max(upper.at(np.full(2, up_long - 0.04 * k), half).max(), lower.at(np.full(2, 0.04 * k), half).max()) + edge) + abs(jt.mid))
    hu, au = _reach_of(jt, upper, -1.0, up_long, edge)
    hl, al = _reach_of(jt, lower, 1.0, 0.0, edge)
    got = {"hip": hip, "kn": kn, "ank": ank, "knee": jt, "upper": upper, "lower": lower, "up_long": up_long, "low_long": low_long, "hu": hu, "hl": hl,
           "ends": (au, al), "away": np.array([1.0 if s == "l" else -1.0, 0.0, 0.0])}  # fmt: skip
    kit.memo[f"leg {s}"] = got
    return got


def cuisse(kit: Kit):
    s, k, p = _side(kit.name), kit.k, kit.p
    m = _leg(kit, s)
    tube = m["upper"]
    outer = 1.0 if tube.v @ m["away"] > 0 else -1.0
    end = m["up_long"] - m["hu"]
    wrap = 130.0 + 125.0 * p["wrap"]
    front = outer * 30.0  # open on the inside of the thigh, where a saddle goes
    base = 0.24 * m["up_long"]
    top = lambda a: base - 0.05 * k * np.sin(np.clip(a + np.radians(front), -1.9, 1.9)) * outer + 0.02 * k  # noqa: E731
    sol = shell(kit, tube, top, _crook(end, -1.0, 0.06 * k, 0.2 * k), wrap=wrap, front=front, relief=_limb_relief(kit, base, end, 45.0, 0.010))
    straps = _straps(kit, tube, [base + 0.3 * (end - base), base + 0.68 * (end - base)], wrap, front)
    kit.add([sol, *kit.rivet(sol, 0.045), *straps], Slide(f"{s}_upleg"), group=f"{s} thigh")


def poleyn(kit: Kit):
    s, p = _side(kit.name), kit.p
    m = _leg(kit, s)
    jt = m["knee"]
    outer = 1.0 if jt.axis @ m["away"] > 0 else -1.0
    half = np.pi * np.array([0.5, 1.5])
    clear = max(float(m["upper"].at(np.full(2, m["up_long"] - q * kit.k), half).max()) for q in (0.02, 0.05, 0.07)) + kit.t + 0.005 * kit.k
    clear = max(clear, max(float(m["lower"].at(np.full(2, q * kit.k), half).max()) for q in (0.02, 0.05, 0.07)) + kit.t + 0.005 * kit.k)
    lames(kit, jt, f"{s}_upleg", f"{s}_lowleg", (m["ends"][0], m["ends"][1]), p["lames"], cop=0.014 * p["size"] + 0.014 * (p["size"] - 1), keel=p["keel"], points=p["points"],
          dress=_cop(kit, jt, outer, clear), group=f"{s} knee")  # fmt: skip


def _ankle(kit: Kit, s: str) -> tuple[Joint, float]:
    """(the ball the ankle's lames are part of, close over the instep, and how far out the outermost goes). The greave opens
    round it and the lames slide out from under that."""
    if f"ankle {s}" not in kit.memo:
        f, k = kit.f, kit.k
        ank, ball = f.j_at(f"{s}_talocrural"), f.j_at(f"{s}_ball")
        ahead = unit(np.array([ball[0] - ank[0], ball[1] - ank[1], 0.0]))
        ja = _joint(f, f"{s}_talocrural", "dorsiflexion", unit(f.j_at(f"{s}_lowleg") - ank), ahead, ahead + UP)
        ja.square = 2.0
        near = f.x[f.limb(s, "leg") & (np.linalg.norm(f.x - ank, axis=1) < 0.09 * k)]
        q = near - ank
        q = q[(q @ ahead > 0.0) & (q[:, 2] > 0.012 * k)]
        r = np.linalg.norm(q, axis=1)[np.linalg.norm(q - ahead * (q @ ahead)[:, None], axis=1) < 0.055 * k]
        ja.r = ja.width = float(np.quantile(r, 0.5 if len(r) else 0.0)) + 0.45 * f.over + 0.004 * k
        ja.mid = 0.0
        kit.memo[f"ankle {s}"] = ja, ja.r + 3 * (kit.t + GAP * k)
    return kit.memo[f"ankle {s}"]


def greave(kit: Kit):
    s, k, p = _side(kit.name), kit.k, kit.p
    m = _leg(kit, s)
    tube = m["lower"]
    end = m["low_long"] - (0.019 if kit.name.replace("greave", "sabaton") in kit.names else 0.012) * k
    wrap = 360.0 if p["wrap"] > 0.95 else 120.0 + 180.0 * p["wrap"]
    arch = 0.015 if kit.name.replace("greave", "sabaton") in kit.names else 0.0  # higher over the instep, for the foot to come up
    flare = lambda q, a: 0.012 * p["flare"] * k * smooth((q - end + 0.04 * k) / (0.04 * k))  # noqa: E731
    low = lambda a: end + 0.018 * k * smooth((np.abs(np.degrees(a)) - 100) / 60) - (0.004 + arch * (1 - smooth((np.abs(np.degrees(a)) - 25) / 60))) * k  # noqa: E731
    bell = flare
    if kit.name.replace("greave", "sabaton") in kit.names:
        ja, out = _ankle(kit, s)
        out += (0.0015 + 1.5 * p["edge_size"]) * k

        def bell(q, a):
            r = tube.at(q, a)
            c = tube.place(q, a, np.zeros_like(r)) - ja.pivot
            b = (c * (np.cos(a)[..., None] * tube.u + np.sin(a)[..., None] * tube.v)).sum(-1)
            clear = np.sqrt(np.maximum(b * b - (c * c).sum(-1) + out * out, 0.0)) - b - r  # to the ball's outside
            soft = 0.003 * k
            clear = soft * np.logaddexp(0.0, np.clip(clear, -0.05, 0.05) / soft)
            return np.maximum(flare(q, a), clear * (1.0 - smooth((np.abs(np.degrees(a)) - 95.0) / 40.0)))

    sol = shell(kit, tube, _crook(m["hl"], 1.0, 0.07 * k, 0.12 * k), low, wrap=wrap, extra=bell, relief=_limb_relief(kit, m["hl"], end, 40.0, 0.009))
    solids = [sol, *kit.rivet(sol, 0.04)]
    if wrap >= 359 and sol is not None:  # the seam of its two halves, and their hinges
        for side in (0.5 * np.pi, 1.5 * np.pi):
            ss = np.linspace(m["hl"] + 0.09 * k, end - 0.01 * k, 40)
            x = tube.place(ss, np.full(40, side), tube.at(ss, np.full(40, side)) + kit.t)
            solids.append(PL.tube(x, np.full(40, 0.0014 * k), PL.METAL, 8))
    else:
        solids += _straps(kit, tube, [m["hl"] + 0.3 * (end - m["hl"]), m["hl"] + 0.75 * (end - m["hl"])], wrap)
    kit.memo[f"greave {s}"] = lambda a, more=kit.t + 0.012 * p["flare"] * k: tube.at(end, a) + more
    kit.add(solids, Slide(f"{s}_lowleg"), group=f"{s} shin")


def sabaton(kit: Kit):
    f, k, p, s = kit.f, kit.k, kit.p, _side(kit.name)
    ank, ball = f.j_at(f"{s}_talocrural"), f.j_at(f"{s}_ball")
    mine = f.x[f.limb(s, "leg") & (f.foot > 0.5)]
    floor = float(mine[:, 2].min())
    ahead = unit(np.array([ball[0] - ank[0], ball[1] - ank[1], 0.0]))
    q = (mine - ank) @ ahead
    toe, heel = float(q.max()), float(q.min())
    grow = 0.45 * f.over + 0.7 * p["clearance"] * k
    foot, toes = f"{s}_transversetarsal", f"{s}_ball"
    mk = kit.make(band=0.7 * kit.make().band)
    h = floor + 0.012 * k  # the line the foot's cuts go round
    o = np.array([ank[0], ank[1], h])
    at = lambda x: float((x - o) @ ahead)  # noqa: E731
    long = toe + (0.012 + 0.05 * p["toe"]) * k
    top = mine[mine[:, 2] > h - 0.004 * k]
    tube = Tube(np.concatenate([top, top * [1, 1, 0] + [0, 0, h - 0.004 * k]]), o, ahead, UP, 0.02 * k, toe, grow, step=0.004, slab=0.006, soft=5)
    # the toes' lames
    jb = _joint(f, f"{s}_ball", "flexion", -ahead, ahead, UP)
    jb.square = 5.0
    near = mine[np.abs((mine - ball) @ ahead) < 0.035 * k]
    _fit(jb, near[near[:, 2] > ball[2] - 0.004 * k], grow, (50.0, 130.0))
    b0 = at(ball)
    sides = tube.place(np.full(2, b0), np.pi * np.array([0.5, 1.5]), tube.at(np.full(2, b0), np.pi * np.array([0.5, 1.5])) + kit.t + 0.0035 * k)
    lo, hi = sorted((sides - jb.pivot) @ jb.axis)
    high = float(tube.at(np.array([b0]), np.zeros(1))[0]) + kit.t + h - ball[2]
    jb.r, jb.mid, jb.width = max(jb.r, 1.1 * high), 0.5 * (lo + hi), 0.5 * (hi - lo)
    # its shoulders are as square as the foot's
    S, A = np.meshgrid(b0 + np.linspace(-0.3, 0.3, 7) * jb.r, np.radians(np.linspace(-80, 80, 33)))
    qx, _a, qr = jb.seen(tube.place(S, A, tube.at(S, A) + kit.t).reshape(-1, 3))
    jb.r = min(max(jb.r, float((qr / np.maximum(jb.rim(qx) / jb.r, 0.55)).max())), 1.35 * high)
    room = np.sqrt(max(jb.r**2 - high**2, 0.0))
    psi = float(np.degrees(np.arcsin(min(high / jb.r, 0.97))))
    lames(kit, jb, foot, toes, (psi, psi), p["lames"], make=replace(mk, band=0.0), group=f"{s} toes", rivet=False, side=0.997, taper=0.0, edge="plain")
    ja, _out = _ankle(kit, s)
    # from under the greave down to where the foot's plate comes out of the ball
    line = np.linspace(0.2 * ja.r, 1.1 * ja.r, 60)
    _x, ang, rr = ja.seen(tube.place(line, np.zeros(60), tube.at(line, np.zeros(60)) + kit.t))
    low_end = float(np.degrees(ang[int(np.argmin(np.abs(rr - ja.r)))]))
    up = 26.0
    first = 0.98 * ja.r
    side_on = lambda a: smooth((np.abs(np.degrees(a)) - 40) / 35)  # its sides meet the toes', under the lames  # noqa: E731

    def meet(x, a):  # over the ball of the foot both plates rise until they lie just under the lames
        own = tube.at(x, a)
        lift = np.zeros_like(own)
        for _ in range(4):
            y = (tube.place(x, a, own + lift) - jb.pivot) @ jb.axis
            up_to = np.sqrt(np.maximum(jb.rim(y) ** 2 - (x - b0) ** 2, 0.0)) + jb.pivot[2] - h - kit.t - 0.0036 * k  # (borders, rivets)
            lift = 0.5 * lift + 0.5 * np.clip(up_to / np.maximum(np.cos(a), 0.3) - own, -0.8 * grow, 0.03 * k)
        return lift * (1 - smooth((np.abs(np.degrees(a)) - 55) / 30)) * (1.0 - smooth((np.abs(x - b0) - 0.9 * room) / (0.045 * k)))

    arch = lambda a: b0 - 0.9 * room * (1 - side_on(a)) - 0.0015 * k  # noqa: E731
    sol = shell(kit, tube, first, arch, wrap=196.0, extra=meet, make=mk, edge="plain",
                relief=_limb_relief(kit, first, b0, 60.0, 0.005))  # fmt: skip
    kit.add([sol, *kit.rivet(sol, 0.03, 0.008, r=0.0026)], Slide(foot), group=f"{s} foot")
    lames(kit, ja, f"{s}_lowleg", f"{s}_talocrural", (up, max(ja.whole - low_end + 9.0, 6.0)), 3, make=replace(mk, band=0.0), group=f"{s} ankle", rivet=False, side=0.80, taper=0.1, edge="plain")

    def tip(x, a):  # the toe cap closes round, or runs to a point
        t = np.clip((x - 0.55 * toe - 0.45 * b0) / (long - 0.55 * toe - 0.45 * b0), 0, 1)
        end = np.sqrt(np.clip(1 - t ** (2.4 - 1.3 * p["toe"]), 0.0004, 1))
        return (end - 1.0) * tube.at(x, a) * (0.35 + 0.65 * np.abs(np.sin(a)) + 0.65 * smooth((t - 0.6) / 0.4) * (1 - np.abs(np.sin(a))))

    cap = shell(kit, tube, lambda a: b0 + 0.9 * room * (1 - side_on(a)) + 0.0015 * k, long, wrap=196.0, extra=lambda x, a: tip(x, a) + meet(x, a), make=mk, edge="plain")
    kit.add(cap, Slide(toes), group=f"{s} toe")
    # the heel, and a leather sole
    back = Tube(mine[(mine - ank) @ ahead < 0.03 * k], np.array([ank[0], ank[1], floor]), UP, -ahead, 0.0, 0.9 * (ank[2] - floor), grow, step=0.004, soft=4)
    heelp = shell(kit, back, 0.002 * k, lambda a: (ank[2] - floor) * (0.85 - 0.40 * smooth((np.abs(np.degrees(a)) - 45) / 60)), wrap=210.0, make=mk, edge="plain")
    kit.add([heelp, *kit.rivet(heelp, 0.03, 0.008, r=0.0026)], Slide(foot), group=f"{s} foot")
    side = np.cross(UP, ahead)
    flat = np.stack([(mine - o) @ ahead, (mine - o) @ side], 1)
    for lo, hi, base in ((heel - grow, b0, foot), (b0 - 0.004 * k, long, toes)):
        A, B = np.meshgrid(np.linspace(lo, hi, kit.cells(hi - lo, 8)), np.linspace(-1, 1, 15), indexing="ij")
        lim = np.stack([[np.interp(a, *_edge(flat, e)) for a in A[:, 0]] for e in (-1, 1)], 1)
        fade = np.sqrt(np.clip(1 - np.clip((A[:, 0] - 0.55 * toe - 0.45 * b0) / (long - 0.55 * toe - 0.45 * b0), 0, 1) ** (2.4 - 1.3 * p["toe"]), 0.0004, 1))
        mid = lim.mean(1)
        c = mid[:, None] + 0.5 * (B * (lim[:, 1] - lim[:, 0] + 2 * grow)[:, None]) * fade[:, None]
        x = o + A[..., None] * ahead + c[..., None] * side
        x[..., 2] = floor
        sole = PL.plate(x, np.broadcast_to(UP, x.shape), None, replace(mk, thickness=0.006 * k, band=0.0), edge="plain")
        if sole is not None:
            sole.parts[:] = PL.STRAP
            kit.add(sole, Slide(base), group=f"{s} sole", hides=False)


def _edge(flat: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """The outline of a foot from above on one side: (places along it, how far out)."""
    s = np.linspace(flat[:, 0].min(), flat[:, 0].max(), 24)
    w = 0.6 * (s[1] - s[0])
    v = np.array([(side * flat[np.abs(flat[:, 0] - a) < w, 1]).max(initial=0.0) if (np.abs(flat[:, 0] - a) < w).any() else 0.0 for a in s])
    for _ in range(3):
        v[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    return s, side * v


# -- shoulders --------------------------------------------------------------------------------------------------------
def _shoulder(kit: Kit, s: str) -> dict:
    """The ball the shoulder's lames lie on, and where the upper arm's plate begins under them."""
    if f"shoulder {s}" in kit.memo:
        return kit.memo[f"shoulder {s}"]
    f, k = kit.f, kit.k
    m = _arm(kit, s)
    c, d = m["sh"], unit(m["el"] - m["sh"])
    away = m["away"]
    q = f.x - c
    r = np.linalg.norm(q, axis=1)
    outside = q @ unit(away - d * (away @ d)) > 0.35 * np.linalg.norm(q - (q @ d)[:, None] * d, axis=1)  # the armpit doesn't count
    out = outside & (r < 0.14 * k) & (q @ d < 0.045 * k) & (q @ away > 0.0) & (f.side == np.sign(away[0])) & (f.head < 0.1)
    R = float(np.quantile(r[out], 0.985)) + kit.grow
    tube = m["upper"]
    turn = np.arctan2(away @ tube.v, away @ tube.u) + np.linspace(-1.3, 1.3, 27)
    arm = float(tube.at(np.full(27, 0.4 * m["up_long"]), turn).max()) + kit.t + 2.2 * kit.p["edge_size"] * k
    R = max(R, 1.2 * arm)
    own = kit.every.get(("left" if s == "l" else "right") + " pauldron", {"size": 1.0, "dome": 1.0})
    R *= 1.0 + 0.2 * max(own["size"] - 1.0, 0.0) * max(1.0 - 2.0 * own["dome"], 0.0)  # a big flat shoulder is broad, not high
    top = 0.88 * np.sqrt(max(R * R - arm * arm, 0.0))
    got = {"c": c, "d": d, "r": R, "tube": top, "arm": arm, "away": away}
    kit.memo[f"shoulder {s}"] = got
    return got


def _drape(z: np.ndarray, times: int, closed: bool = False) -> np.ndarray:
    """A height field drawn smooth over ``z``, never under it by more than a hair. ``closed``: columns go round."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    mode = ("nearest", "wrap" if closed else "nearest")
    r = z
    for _ in range(times):
        r = gaussian_filter(np.maximum(r, z), 1.5, mode=mode)
    return r + gaussian_filter(maximum_filter(np.maximum(z - r, 0.0), 7, mode=mode), 2.0, mode=mode)


def _ball_clear(kit: Kit, x: np.ndarray, more: float, top: bool = False) -> np.ndarray:
    """How far points are outside both shoulders' balls: what the trunk's plates are cut to. ``top``: but not on the slope
    from the neck, where only the pauldron comes, over them."""
    out = np.full(x.shape[:-1], 1.0)
    for s in "lr":
        m = _shoulder(kit, s)
        q = x - m["c"]
        r = np.linalg.norm(q, axis=-1)
        free = m["r"] * smooth(((q @ unit(UP - m["away"])) / np.maximum(r, 1e-9) - 0.70) / 0.2) if top else 0.0
        out = np.minimum(out, r - m["r"] - more + free)
    return out


def pauldron(kit: Kit):
    from scipy.spatial import KDTree

    s, k, p = _side(kit.name), kit.k, kit.p
    m = _shoulder(kit, s)
    away, c = m["away"], m["c"]
    n = p["lames"]
    deep = kit.t + GAP * k
    # angles about the front-to-back line through the joint: 0 to the neck, 90 up, then down the outside of the arm
    e1, e2, axis = -away, UP, FRONT
    arm = float(np.degrees(np.arctan2(m["d"] @ e2, m["d"] @ e1)) % 360.0)
    last = arm - float(np.degrees(np.arcsin(min(m["arm"] / m["r"], 0.97)))) - 1.0
    cop1 = 150.0
    step = (last - cop1) / max(n - 1, 1)
    base = m["r"]
    a_u, a_c = Slide(f"{s}_clavicle"), f"{s}_uparm"
    # the lames, from the arm up
    for i in range(n - 1, 0, -1):
        w = 44.0 + step
        hi = cop1 + i * step
        rows, cols = kit.cells(np.radians(w) * base, 6), kit.cells(2.4 * base, 10)
        A, B = np.meshgrid(np.linspace(hi - w, hi, rows), np.radians(np.linspace(-66, 66, cols)), indexing="ij")
        r = base + (n - 1 - i) * deep
        # a sphere's slice: across by latitude, so it narrows to the front and back
        x = r * np.sin(B)
        rr = r * np.cos(B)
        ang = np.radians(A)
        pts = c + x[..., None] * axis + (rr * np.cos(ang))[..., None] * e1 + (rr * np.sin(ang))[..., None] * e2
        t = np.degrees(B) / 62.0
        low = hi - 0.5 * step * np.abs(t) ** 2.5 * 1.2 + 4.0 * p["points"] * np.maximum(1 - np.abs(t) / 0.3, 0)
        keep = np.minimum(np.radians(low - A) * np.maximum(rr, 0.4 * r), (1 - np.abs(t)) * 62.0 * np.pi / 180 * r)
        free = np.where(np.abs(t) < 0.85, 0.05, 0.0)
        sol = PL.plate(pts, pts - c, keep, kit.make(), edge="rolled" if i == n - 1 and p["edge"] != "plain" else "plain",
                       band=kit.make().band if i == n - 1 else 0.0, free=free,
                       rim=lambda q, a=hi - 0.75 * step: np.degrees(np.arctan2((q - c) @ e2, (q - c) @ e1)) % 360.0 > a)  # fmt: skip
        riv = []
        if sol is not None and p["rivets"]:
            for e in (-52.0, 0.0, 52.0):
                v = np.radians(e)
                g = np.radians(hi - 7.0 - 0.5 * step * abs(e / 62.0) ** 2.5)
                at = c + r * np.sin(v) * axis + r * np.cos(v) * (np.cos(g) * e1 + np.sin(g) * e2)
                j = int(np.argmin(((sol.skin - at) ** 2).sum(1)))
                riv.append(PL.rivets(sol.skin[[j]], sol.normal[[j]], 0.003 * k))
        kit.add([sol, *riv], Slide(a_u.a, a_c, tuple(c), i, n, play=24.0), order=20 + 2 * (n - i), group=f"{s} shoulder", clear=("trunk",), lift=0.0)
    # the shoulder cop: on the same ball, and beyond it over the chest, the back and the gorget. Its grid is laid out in
    # degrees from its middle: down the arm, and to the front
    f, top_r, size = kit.f, base + (n - 1) * deep, p["size"]
    mid = np.radians(100.0)
    e0, e_arm = np.cos(mid) * e1 + np.sin(mid) * e2, -np.sin(mid) * e1 + np.cos(mid) * e2
    to_arm, to_neck = cop1 - 100.0 + 6.0 + 8.0 * p["points"], 62.0
    front, rear = 76.0 + 26.0 * p["wing"], 68.0 + 26.0 * p["wing"]
    per = np.degrees(kit.detail * k / top_r) / 1.1
    A, B = np.meshgrid(np.arange(-to_neck - per, to_arm + 2 * per, per), np.arange(-rear - per, front + 2 * per, per), indexing="ij")
    far = np.radians(np.hypot(A, B))
    turn = np.arctan2(B, A)
    way = np.cos(far)[..., None] * e0 + np.sin(far)[..., None] * (np.cos(turn)[..., None] * e_arm + np.sin(turn)[..., None] * axis)
    under = [q.solid.skin for q in kit.plates if q.group in ("trunk", "neck", "mantle")]
    body = f.x[(np.linalg.norm(f.x - c, axis=1) < 0.24 * k) & (f.head < 0.35) & (f.side == np.sign(away[0]))]
    room = [np.full(len(q), 0.004 * k + 2.4 * p["edge_size"] * k) for q in under] + [np.full(len(body), kit.grow)]
    ob = np.concatenate([*under, body]) - c
    rr = np.linalg.norm(ob, axis=1)
    near = (rr < 0.26 * k) & (rr > 0.8 * top_r)
    ob, rr, room = ob[near], rr[near], np.concatenate(room)[near]
    need = np.full(A.shape, top_r)
    if len(ob):
        hit = KDTree(ob / rr[:, None]).query_ball_point(way.reshape(-1, 3), 0.09)
        need = np.array([max((rr[h] + room[h]).max(initial=0.0), top_r) for h in (np.asarray(h, int) for h in hit)]).reshape(A.shape)
    bad = need > 1.95 * top_r
    need = _drape(np.minimum(need, 1.95 * top_r), 24)
    u, v = B / np.where(B > 0, front, rear), A / np.where(A > 0, to_arm, to_neck)
    egg = 1.0 - (np.abs(v) ** 2.5 + np.abs(u) ** 2.5) ** (1 / 2.5)
    egg = egg + 0.07 * p["points"] * np.maximum(1 - np.abs(u) / 0.22, 0) * (v > 0)
    keep = egg * top_r * np.radians(to_arm)
    own_side = np.sign(away[0]) * ((c + need[..., None] * way)[..., 0] - f.j["c_neck"][0])  # below 0 past the middle
    keep = np.minimum(keep, own_side - (0.004 + 1.5 * p["edge_size"]) * k)  # beside the other one
    if bad.any():
        from scipy.ndimage import distance_transform_edt, gaussian_filter

        keep = np.minimum(keep, gaussian_filter(distance_transform_edt(~bad) - distance_transform_edt(bad), 2.0) * kit.detail * k - 0.008 * k)
    dome = 1.1 * p["dome"] * (size - 1.0) * top_r * np.clip(egg * 1.8, 0, 1) ** 0.8 + 0.020 * p["dome"] * k * np.clip(egg, 0, 1) ** 0.7
    relief = dome + k * smooth(egg / 0.25) * (0.012 * p["keel"] * _keel(np.clip(u * 1.5, -1, 1)) + 0.003 * _flutes(np.clip(u * 1.15, -1, 1), p["flutes"]))
    head = [q.solid.points[::3] for q in kit.plates if q.group == "head"]  # with its wings and horns
    pts = c + need[..., None] * way
    helm = KDTree(np.concatenate(head)) if head else None
    if helm is not None:  # it has to turn beside this
        from scipy.ndimage import gaussian_filter

        beside = np.full(keep.shape, 0.08 * k)
        for x in (pts, pts + (dome + 0.012 * k * p["keel"] + kit.t)[..., None] * way):
            off = np.minimum(helm.query(x.reshape(-1, 3))[0].reshape(keep.shape), 0.08 * k)
            beside = np.minimum(beside, np.where(_inside(helm.data, x, 0.0), -off, off))
        # drawn even over 2 cm, or the edge follows every step of the grid; the sharp field still holds it off
        beside = beside - (0.022 + 0.35 * p["edge_size"]) * k
        even = beside
        for _ in range(6):
            even = gaussian_filter(np.minimum(even, beside), 0.008 * k / (kit.detail * k), mode="nearest")
        keep = np.minimum(keep, even)
    sol = PL.plate(pts, way, keep, kit.make(), relief=relief)
    if sol is None:
        return
    solids = [sol, *kit.rivet(sol, 0.034)]
    if p["spikes"]:
        for e in np.linspace(-0.5, 0.5, p["spikes"]) if p["spikes"] > 1 else [0.0]:
            g = np.radians(98.0)
            dirn = np.sin(e * 1.3) * axis + np.cos(e * 1.3) * (np.cos(g) * e1 + np.sin(g) * e2)
            at = c + dirn * (top_r + 0.6 * (size - 1) * top_r)
            j = int(np.argmin(((sol.skin - at) ** 2).sum(1)))
            solids.append(_spike(sol.skin[j], unit(sol.normal[j] + 0.3 * UP), (0.075 - 0.02 * abs(e)) * size * k, 0.015 * k, 0.012 * k * away))
    if p["guard"]:
        solids += _guard(kit, sol, c, away, p["guard"], helm)
    kit.add(solids, Slide(a_u.a, a_c, tuple(c), 0, n, play=24.0), order=60, group=f"{s} shoulder", clear=("trunk", "neck", "mantle", "head"), lift=0.06 * k)


def _inside(helm: np.ndarray, x: np.ndarray, room: float) -> np.ndarray:
    """Which points are in the space the helm turns in: above its lower edge and no farther out than it goes there."""
    low = helm[:, 2].min()
    rim = helm[helm[:, 2] < low + 0.05]
    mid = 0.5 * (rim[:, :2].min(0) + rim[:, :2].max(0))
    a = np.arctan2(rim[:, 1] - mid[1], rim[:, 0] - mid[0])
    far = np.zeros(36)
    np.maximum.at(far, ((a / (2 * np.pi)) % 1.0 * 36).astype(int) % 36, np.hypot(*(rim[:, :2] - mid).T))
    far = np.max([far, np.roll(far, 1), np.roll(far, -1)], 0)
    q = x[..., :2] - mid
    here = far[((np.arctan2(q[..., 1], q[..., 0]) / (2 * np.pi)) % 1.0 * 36).astype(int) % 36]
    return (x[..., 2] > low - room) & (np.hypot(q[..., 0], q[..., 1]) < here + room)


def _guard(kit: Kit, sol: Solid, c: np.ndarray, away: np.ndarray, high: float, helm) -> list:
    """The upright plate beside the neck that catches a blow at it."""
    k = kit.k
    a = np.radians(np.linspace(-62, 62, 27))
    top = c
    r = 0.052 * k
    ring = np.sin(a)[:, None] * FRONT * 1.35 - np.cos(a)[:, None] * away
    feet = []
    for d in ring:
        q = top + r * d
        near = np.argsort(((sol.skin[:, :2] - q[:2]) ** 2).sum(1))[:6]
        feet.append(np.r_[q[:2], sol.skin[near, 2].mean() - 0.001 * k])
    feet = np.array(feet)
    feet[:, 2] = np.convolve(np.pad(feet[:, 2], 3, mode="edge"), np.ones(7) / 7, "valid")
    h = (0.02 + 0.055 * high) * k * np.cos(a * 1.15) ** 0.7
    t = np.linspace(0, 1, 9)[:, None]
    if helm is not None:  # no higher than the helm leaves room for
        for _ in range(12):
            x = feet[None] + (t * h)[..., None] * UP - (0.25 * t**2 * h)[..., None] * away
            near = helm.query(x.reshape(-1, 3))[0].reshape(x.shape[:2]).min(0) < 0.014 * k
            near |= _inside(helm.data, x, 0.012 * k).any(0)
            if not near.any():
                break
            h = np.where(np.convolve(near, np.ones(5), "same") > 0, 0.8 * h, h)
        ok = np.r_[0, (h > 0.012 * k).astype(int), 0]
        starts, ends = np.flatnonzero(np.diff(ok) > 0), np.flatnonzero(np.diff(ok) < 0)
        if not len(starts) or int(np.max(ends - starts)) < 9:
            return []
        i = int(np.argmax(ends - starts))
        run = slice(starts[i], ends[i])
        h, feet, ring = np.convolve(np.pad(h[run], 2, mode="edge"), np.ones(5) / 5, "valid"), feet[run], ring[run]
    x = feet[None] + (t * h)[..., None] * UP - (0.25 * t**2 * h)[..., None] * away * 1.0
    s = PL.plate(x, np.broadcast_to(-ring[None], x.shape) * -1.0, None, kit.make(band=0.6 * kit.make().band))
    return [s] if s is not None else []


# -- the trunk --------------------------------------------------------------------------------------------------------
def _trunk(kit: Kit) -> dict:
    if "trunk" in kit.memo:
        return kit.memo["trunk"]
    kit = kit.roomiest("cuirass", "fauld", "tassets")
    f, k = kit.f, kit.k
    b, j = f.b, f.j
    waist, neck = b.waist + 0.015 * b.size, j["c_neck"][2]
    hip = 0.5 * (j["l_upleg"][2] + j["r_upleg"][2])
    on = (f.arm < 0.08) & (f.head < 0.5)  # without the fold at the armpit, which goes when the arm hangs
    o = np.array([0.5 * (j["root"][0] + j["c_neck"][0]), b.axis[1], 0.0])
    grow = kit.grow
    tube = Tube(f.x[on], o, UP, FRONT, hip - 0.12 * b.size, neck + 0.03 * k, grow, step=0.01, slab=0.012, soft=8, close=True)
    short = 1.0 - kit.every["cuirass"]["length"] if "cuirass" in kit.names else 0.0
    waist += 0.24 * short * (neck - waist)  # up to the body's own waist, over the hip bones
    got = {"waist": waist, "neck": neck, "hip": hip, "tube": tube, "size": b.size}
    kit.memo["trunk"] = got
    return got


CHEST, UPPER = "c_spine2", "c_spine3"


def cuirass(kit: Kit):
    k, p = kit.k, kit.p
    m = _trunk(kit)
    tube, z0, zn = m["tube"], m["waist"], m["neck"]
    # the waist is drawn in only as far as the body leaves room, so the taper widens what is above it
    zc = z0 + 0.55 * (zn - z0)
    high = zn + 0.024 * k

    def grow(z, a):
        t = (z - z0) / (zc - z0)
        front = np.cos(np.clip(a, -np.pi / 2, np.pi / 2))
        chest = 0.014 * k * p["waist"] * np.sin(np.clip(t, 0, 1.4) / 1.4 * np.pi) ** 2
        belly = 0.040 * k * p["belly"] * np.exp(-(((t - 0.42) / 0.42) ** 2)) * np.clip(front, 0, 1) ** 1.5
        lip = (0.010 if "fauld" in kit.names else 0.003) * k * smooth(1 - (z - z0) / (0.02 * k))
        beside = np.abs(np.sin(a)) ** 6 * smooth(t - 0.2)  # close under the arms
        return chest * (1.0 - beside) + belly + lip - 0.4 * kit.grow * beside

    def relief(z, a):
        t = np.clip((z - z0) / (high - z0), 0, 1)
        fade = smooth(t / 0.15) * smooth((1 - t) / 0.22)
        q = np.degrees(a) / 75.0
        fan = np.clip(q * (1.35 - 0.6 * t), -1, 1)  # flutes spread out from the waist
        return k * fade * (0.018 * p["keel"] * _keel(np.clip(q * 1.3, -1, 1)) + 0.0035 * _flutes(fan, p["flutes"]))

    armhole = 0.010 * k + kit.t

    def trim(z, a, x):  # clear of the shoulders, and hollowed out for the neck
        side = np.abs(x[..., 0] - tube.o[0]) / (0.105 * k)
        dip = np.where(np.cos(a) > 0, 0.075, 0.030) * k * np.clip(1.0 - side**2, 0.0, 1.0)
        return np.minimum(_ball_clear(kit, x, armhole), high - dip - z)

    breast = shell(kit, tube, z0, high, wrap=196.0, extra=grow, relief=relief, trim=trim)
    seam = lambda q: np.abs(np.arctan2((q - tube.o) @ tube.v, (q - tube.o) @ tube.u)) > np.radians(84)  # noqa: E731
    back = shell(kit, tube, z0, high, wrap=180.0, front=180.0, trim=lambda z, a, x: trim(z, a + np.pi, x), grow=-kit.t - 0.0012 * k,
                 extra=lambda z, a: grow(z, a + np.pi) - 0.5 * 0.014 * k * p["waist"] * np.sin(np.clip((z - z0) / (zc - z0), 0, 1.4) / 1.4 * np.pi) ** 2)
    solids = [breast, back, *kit.rivet(breast, 0.04, only=seam)]
    if p["emblem"] != "none":
        solids.append(_emblem(kit, tube, z0 + 0.60 * (zn - z0), grow, relief))
    straps = _shoulder_straps(kit, breast, back)
    kit.add([*solids, *straps], Slide(CHEST), group="trunk")
    kit.memo["cuirass"] = [q for q in (breast, back, *straps) if q is not None]


def _emblem(kit: Kit, tube: Tube, z: float, grow, relief) -> Solid | None:
    """A thin raised shape on the breast, in the border's metal."""
    k, p = kit.k, kit.p
    big = 0.052 * p["emblem_size"] * k

    def shape(q, a, _x):
        """0 or more inside it, about metres from its outline."""
        u, v = tube.at(q, a) * np.sin(a), q - z
        ray = lambda along, beside, long, wide: (wide * (1 - np.abs(along) / long) - np.abs(beside)) * long / np.hypot(long, wide)  # noqa: E731
        if p["emblem"] == "diamond":
            return ray(v, u, big, 0.62 * big)
        if p["emblem"] == "cross":
            arm = lambda along, beside: np.minimum(big - np.abs(along), big * (0.12 + 0.26 * (along / big) ** 2) - np.abs(beside))  # noqa: E731
            return np.maximum(arm(v, u), arm(u, v))
        s, d = (u + v) / np.sqrt(2), (u - v) / np.sqrt(2)
        return np.stack([ray(v, u, big, 0.17 * big), ray(u, v, 0.9 * big, 0.17 * big), ray(s, d, 0.68 * big, 0.14 * big), ray(d, s, 0.68 * big, 0.14 * big)]).max(0)

    fine = replace(kit, detail=min(0.0018, 0.4 * kit.detail))
    wrap = float(np.degrees(2.6 * big / tube.at(np.full(1, z), np.zeros(1))[0]))
    out = shell(fine, tube, z - 1.05 * big, z + 1.05 * big, wrap=wrap, extra=grow, relief=relief, trim=shape, grow=kit.t + 0.0003 * k,
                make=replace(kit.make(), thickness=0.0018 * k, band=0.0), edge="plain")  # fmt: skip
    if out is not None:
        out.parts[out.parts == PL.METAL] = PL.TRIM
    return out


def _shoulder_straps(kit: Kit, breast: Solid | None, back: Solid | None) -> list:
    """Leather over each shoulder from the breastplate to the backplate."""
    if breast is None or back is None:
        return []
    k, f = kit.k, kit.f
    out = []
    body = f.x[(f.head < 0.5) & (f.arm < 0.6)]
    for sg in (1.0, -1.0):
        x = sg * 0.075 * k + f.j["c_neck"][0]
        ends = []
        for s in (breast, back):
            col = s.skin[np.abs(s.skin[:, 0] - x) < 0.006 * k]
            if not len(col):
                break
            ends.append(col[np.argmax(col[:, 2])])
        if len(ends) < 2:
            continue
        y = np.linspace(ends[0][1], ends[1][1], 26)
        near = body[np.abs(body[:, 0] - x) < 0.012 * k]
        z = np.array([near[np.abs(near[:, 1] - v) < 0.012 * k, 2].max(initial=-1.0) for v in y]) + kit.grow
        line = np.linspace(ends[0][2], ends[1][2], 26)
        z = np.maximum(z, line)
        for _ in range(30):
            z[1:-1] = np.maximum(z[1:-1], 0.5 * (z[:-2] + z[2:]))
        z[0], z[-1] = ends[0][2] - 0.012 * k, ends[1][2] - 0.012 * k
        path = np.stack([np.full(26, x), y, z], 1)
        d = unit(np.gradient(path, axis=0))
        n = np.cross([1.0, 0.0, 0.0], d)
        n *= np.sign(n[13, 2])
        out += PL.strap(path + 0.003 * k * n, n, 0.026 * k, 0.0028 * k)
    return out


def fauld(kit: Kit):
    k, p = kit.k, kit.p
    m = _trunk(kit)
    tube, z0 = m["tube"], m["waist"]
    n = p["lames"]
    low = m["hip"] - 0.01 * k - 0.035 * k * (p["length"] - 0.6)
    lap = 0.017 * k
    each = (z0 + 0.012 * k - low + (n - 1) * lap) / n
    deep = kit.t + 0.0022 * k
    flare = np.tan(np.radians(6.0 + 26.0 * p["flare"]))
    a = np.radians(np.linspace(0, 360, 145))[None]
    # it falls straight or outwards from its widest place, never in
    zs = np.linspace(z0 + 0.03 * k, low - 0.03 * k, 60)[:, None]
    r = np.maximum.accumulate(tube.at(zs, a), 0)
    r[1:] = np.maximum(r[1:], r[:1] + flare * (zs[0] - zs[1:]))
    from scipy.interpolate import RegularGridInterpolator

    get = RegularGridInterpolator((-zs[:, 0], a[0]), r, bounds_error=False, fill_value=None)
    first = np.full(72, 0.010 * k + 2.2 * p["edge_size"] * k)  # over the cuirass's lower edge
    under = [q.points for q in kit.memo.get("cuirass", ())]
    if under:
        x = np.concatenate(under)
        x = x[x[:, 2] < z0 + 0.018 * k] - tube.o
        way = np.arctan2(x @ tube.v, x @ tube.u) % (2 * np.pi)
        over = np.hypot(x @ tube.u, x @ tube.v) - get(np.stack([np.full(len(x), -z0), way], -1)) + 0.0025 * k
        np.maximum.at(first, (way / (2 * np.pi) * 72).astype(int) % 72, over)
        wide = np.max([np.roll(first, i) for i in range(-3, 4)], 0)
        first = np.mean([np.roll(wide, i) for i in range(-3, 4)], 0)
    first = (lambda q, f=np.r_[first, first[0]]: np.interp(np.asarray(q) % (2 * np.pi), (np.arange(73) + 0.5) * 2 * np.pi / 72, f, period=2 * np.pi))
    kit.memo["fauld"] = {"low": low, "r": lambda z, q: get(np.stack([-np.asarray(z), np.asarray(q) % (2 * np.pi)], -1)) + first(q) + n * deep}
    pivot = tuple(np.array([tube.o[0], tube.o[1], z0]))
    for i in range(n):
        hi = z0 + 0.012 * k - i * (each - lap)
        lo = hi - each
        grown = i * deep
        last = i == n - 1
        bot = lambda q, lo=lo, last=last: lo - (0.018 * k * p["points"] * np.maximum(1 - np.abs(np.degrees(q)) / 18, 0) if not last else 0.0) + (0.030 * k * np.exp(-((np.degrees(q) / 20) ** 2)) if last else 0.0)  # noqa: E731
        extra = lambda z, q, g=grown: get(np.stack([-z, q % (2 * np.pi)], -1)) + first(q) + g - tube.at(z, q)  # noqa: E731
        sol = shell(kit, tube, bot, hi, extra=extra, edge=p["edge"] if last else "plain", band=None if last else 0.0)
        riv = []
        if sol is not None and p["rivets"]:
            for q in np.radians([-90.0, -42, 42, 90, 138, 222]):
                z = hi - 0.35 * each
                at = tube.place(np.full(1, z), np.full(1, q), tube.at(np.full(1, z), np.full(1, q)) + extra(np.full(1, z), np.full(1, q)))
                j = int(np.argmin(((sol.skin - at) ** 2).sum(1)))
                riv.append(PL.rivets(sol.skin[[j]], sol.normal[[j]], 0.0032 * k))
        kit.add([sol, *riv], Slide(CHEST, "root", pivot, i + 1, n + 1), order=5 + i, group="fauld", clear=("trunk", "fauld"), lift=0.05 * k)


def tasset(kit: Kit):
    s, k, p = _side(kit.name), kit.k, kit.p
    m = _trunk(kit)
    tube = m["tube"]
    sg = np.sign((np.array([1.0 if s == "l" else -1.0, 0, 0])) @ tube.v)
    fa = kit.memo.get("fauld")
    top = (fa["low"] if fa else m["hip"]) + 0.028 * k
    base = (lambda q: float(np.ravel(fa["r"](top - 0.01 * k, q))[0])) if fa else (lambda q: float(tube.at(top, q)) + 0.004 * k)
    long = (0.10 + 0.20 * p["length"]) * k
    n = p["lames"]
    mid, half = 40.0, 29.0
    each = (long + (n - 1) * 0.014 * k) / n
    solids = []
    flare = np.tan(np.radians(3 + 18 * p["flare"]))
    a0 = np.linspace(-1, 1, kit.cells(np.radians(2 * half) * 0.2 * k, 10))
    lead = np.array([base(np.radians(sg * mid + half * q)) for q in a0]) + 0.004 * k + 1.2 * p["edge_size"] * k
    for i in range(n):
        hi = top - i * (each - 0.014 * k)
        rows = kit.cells(each, 5)
        S, A = np.meshgrid(np.linspace(0, 1, rows), a0, indexing="ij")
        last = i == n - 1
        z = hi - each * S
        r = lead[None] + (top - z) * flare + i * (kit.t + 0.0012 * k)
        q = np.radians(sg * mid + half * A)
        # sides fall straight down: the width in metres stays that of its top
        x = tube.place(z, q, r)
        taper = 1.0 - 0.12 * (top - z) / long
        rnd = 1.0 - np.abs(A)
        keep = (rnd - (1 - taper)) * np.radians(half) * float(lead.mean())
        if last:
            tip = (1 - S) * each - (0.35 * each if p["points"] < 0.3 else 0.9 * each) * np.abs(A) ** (2.5 if p["points"] < 0.3 else 1.2)
            keep = np.minimum(keep, tip + 0.0005)
        h = 0.007 * k * p["keel"] * _keel(np.clip(A * 1.2, -1, 1)) + 0.002 * k * _flutes(A, p["flutes"])
        sol = PL.plate(x, tube.place(z, q, r + 0.01) - x, keep, kit.make(), relief=h, edge=p["edge"] if last else "plain", band=None if last or n == 1 else 0.0)
        solids += [sol, *kit.rivet(sol, 0.05, only=lambda c, hi=hi: c[:, 2] > hi - 0.016 * k)]
    # two straps it hangs by
    for e in (-0.55, 0.55):
        q = np.radians(sg * mid + half * e)
        r = float(np.interp(e, a0, lead))
        z = np.linspace(top + 0.022 * k, top - 0.03 * k, 12)
        t = np.linspace(0, 1, 12)
        rr = r - (0.004 * k) * (1 - smooth((t - 0.2) / 0.3)) + (kit.t + 0.001 * k) * smooth((t - 0.3) / 0.25) + np.maximum(top - z, 0) * flare
        x = tube.place(z, np.full(12, q), rr)
        solids += PL.strap(x, tube.place(z, np.full(12, q), rr + 0.01) - x, 0.018 * k, 0.0022 * k)
    ends = tube.place(np.full(2, top), np.radians(sg * mid + half * np.array([-0.8, 0.8])), np.interp([-0.8, 0.8], a0, lead))
    kit.add(solids, Slide("root"), order=30, group=f"{s} tasset", clear=(f"{s} thigh", f"{s} leg skin", f"{s} knee"), lift=1.0, hinge=(ends.mean(0), unit(ends[1] - ends[0])))


# -- neck and head ----------------------------------------------------------------------------------------------------
def gorget(kit: Kit):
    from scipy.spatial import KDTree

    f, k, p = kit.f, kit.k, kit.p
    n0, h0 = f.j_at("c_neck"), f.j_at("c_head")
    piv, d = n0, unit(h0 - n0)  # where the neck turns: its lames are parts of balls round that
    along = (f.x - piv) @ d
    neck = f.x[(f.head > 0.3) & (along > 0.01 * k) & (along < 0.062 * k) & (np.linalg.norm(f.x - piv, axis=1) < 0.13 * k)]
    r_in = float(np.quantile(np.linalg.norm(neck - piv, axis=1), 0.97)) + 0.6 * kit.grow
    deep = kit.t + GAP * k
    n = p["lames"]
    # bands of nested spheres about the middle of the neck
    top = 24.0 + 24.0 * p["height"]
    low = -12.0
    u = unit(FRONT - d * (FRONT @ d))
    v = np.cross(d, u)
    wide = (top - low + (n - 1) * 9.0) / n
    R0 = r_in + n * deep
    for i in range(n):
        hi, lo = low + wide + i * (wide - 9.0), low + i * (wide - 9.0)
        r = r_in + (n - 1 - i) * deep
        rows, cols = kit.cells(np.radians(wide) * r, 5), kit.cells(2 * np.pi * r, 24)
        S, A = np.meshgrid(np.linspace(0, 1, rows), 2 * np.pi * np.arange(cols) / cols, indexing="ij")
        dip = 10.0 * np.cos(A) if i == n - 1 else 0.0  # lower under the chin
        e = np.radians(lo + S * (hi - np.maximum(dip, 0) - lo))
        x = piv + r * (np.sin(e)[..., None] * d + (np.cos(e) * np.cos(A))[..., None] * u + (np.cos(e) * np.sin(A))[..., None] * v)
        last = i == n - 1
        sol = PL.plate(x, x - piv, None, kit.make(band=0.6 * kit.make().band), closed=True, edge=p["edge"] if last else "plain", band=None if last else 0.0,
                       free=np.full(A.shape, 0.05), rim=lambda q, r=r, e=0.5 * (hi + lo): (q - piv) @ d > r * np.sin(np.radians(e)))  # fmt: skip
        kit.add([sol], Slide(UPPER, "c_neck", tuple(piv), i, n + 1, play=-max(wide - 12.0, 2.0)), group="neck", order=4)
    # the mantle: a round plate lying on the chest, the shoulders and the cuirass
    a = 2 * np.pi * np.arange(144) / 144
    under = np.concatenate([f.x[(f.head < 0.5) & (f.arm < 0.7)] + [0, 0, kit.grow], *(q.skin + [0, 0, 0.004 * k] for q in kit.memo.get("cuirass", []))])
    tree = KDTree(under[:, :2])
    e = np.radians(low + 7.0)
    rin = R0 * np.cos(e)
    long = (0.045 + 0.085 * p["mantle"]) * k
    m = kit.cells(long, 8)
    q = np.linspace(0, 1, m)[:, None]
    ring = np.cos(a)[None, :, None] * u + np.sin(a)[None, :, None] * v
    shape = 1.0 + 0.30 * np.clip(np.cos(a), 0, 1) ** 2 + 0.12 * p["points"] * np.maximum(1 - np.abs(np.angle(np.exp(1j * a))) / 0.35, 0) + 0.12 * np.clip(-np.cos(a), 0, 1) ** 2
    base = piv + R0 * np.sin(e) * d
    xy = (base + rin * ring)[0, :, :2][None] + (q * long * shape)[..., None] * (ring[..., :2] / np.linalg.norm(ring[..., :2], axis=-1, keepdims=True))
    hit = tree.query_ball_point(xy.reshape(-1, 2), 0.009 * k)
    z = np.array([under[h, 2].max() if h else -9.0 for h in hit]).reshape(xy.shape[:2])
    z0 = (base + rin * ring)[0, :, 2]
    z[0] = np.maximum(z[0], z0)
    for i in range(1, m):  # it never goes up on its way out, nor falls faster than sheet metal is drawn
        z[i] = np.clip(z[i], z[i - 1] - 1.35 * np.linalg.norm(xy[i] - xy[i - 1], axis=-1), None)
    z = _drape(z, 12, True)
    # clear of the neck's lowest lame, whose ball it lies round
    was = np.linalg.norm(xy - piv[:2], axis=-1)
    need = np.sqrt(np.maximum((R0 + 0.001 * k) ** 2 - (z - piv[2]) ** 2, 0.0)) + 0.35 * q * long
    need = need + 1.1 * p["edge_size"] * k
    xy = piv[:2] + (xy - piv[:2]) * (np.maximum(was, need) / was)[..., None]
    x = np.concatenate([xy, z[..., None]], -1)
    keep = np.minimum(_ball_clear(kit, x, 0.004 * k + kit.t, True), ((1 - q) * long * shape + 1e-6))
    h = 0.0025 * k * _flutes(np.clip(np.angle(np.exp(1j * a)) / 1.6, -1, 1), p["flutes"])[None] * smooth(q / 0.3) * smooth((1 - q) / 0.3)
    mantle = PL.plate(x, np.broadcast_to(UP, x.shape), keep, kit.make(), closed=True, relief=np.broadcast_to(h, z.shape))
    kit.add([mantle, *kit.rivet(mantle, 0.034)], Slide(UPPER), group="mantle", order=4, clear=("trunk",), lift=0.03 * k)


def _head(kit: Kit) -> dict:
    if "head" in kit.memo:
        return kit.memo["head"]
    from scipy.spatial import ConvexHull

    f, k = kit.f, kit.k
    hd = f.j_at("c_head")
    head = f.x[(f.W[:, f.of["c_head"]] + f.W[:, f.of["c_jaw"]] > 0.6)]
    chin = float(f.x[f.W[:, f.of["c_jaw"]] > 0.6][:, 2].min()) if (f.W[:, f.of["c_jaw"]] > 0.6).any() else hd[2]
    crown = float(head[:, 2].max())
    eye = 0.5 * (f.j_at("l_eye") + f.j_at("r_eye"))
    skull = head[head[:, 2] > chin]
    c = np.array([hd[0], 0.5 * (skull[:, 1].min() + skull[:, 1].max()), eye[2] + 0.01 * k])
    hull = ConvexHull(skull - c)
    got = {"c": c, "eq": hull.equations, "chin": chin, "crown": crown, "eye": eye, "joint": hd}
    kit.memo["head"] = got
    return got


def _ray(eq: np.ndarray, way: np.ndarray) -> np.ndarray:
    a = way.reshape(-1, 3) @ eq[:, :3].T
    with np.errstate(divide="ignore"):
        r = np.where(a > 1e-9, -eq[None, :, 3] / np.maximum(a, 1e-9), np.inf).min(1)
    return r.reshape(way.shape[:-1])


def helm(kit: Kit):
    k, p = kit.k, kit.p
    m = _head(kit)
    c, eye, chin = m["c"], m["eye"], m["chin"]
    style = p["style"]
    pad = 0.010 * k + kit.p["clearance"] * k
    tall = m["crown"] - c[2]
    zlow = {"great helm": chin - 0.030 * k, "cross helm": chin - 0.024 * k, "barbute": chin - 0.022 * k, "close helm": chin - 0.016 * k, "sallet": eye[2] - 0.045 * k,
            "open": eye[2] - 0.050 * k, "circlet": eye[2] + 0.012 * k}[style]  # fmt: skip
    fine = 0.6 if style in ("great helm", "cross helm") else 1.0  # its breath holes are small
    cols = kit.cells(2 * np.pi * 0.11 * k / fine, 40)
    cols += cols % 2
    a = 2 * np.pi * np.arange(cols) / cols  # 0 the face
    off = np.angle(np.exp(1j * a))
    side = np.array([1.0, 0.0, 0.0])
    round_ = np.cos(a)[:, None] * FRONT + np.sin(a)[:, None] * side
    upper = kit.cells(0.5 * np.pi * 0.12 * k, 12)
    th = np.linspace(0.02, 0.5 * np.pi, upper)
    way = np.sin(th)[:, None, None] * round_[None] + np.cos(th)[:, None, None] * UP
    r = _ray(m["eq"], way)
    for _ in range(14):  # an even bowl
        r2 = np.concatenate([np.full((1, cols), r[0].mean()), r, r[-1:]])
        r = np.maximum(0.25 * (r2[:-2] + r2[2:]) + 0.25 * (np.roll(r, 1, 1) + np.roll(r, -1, 1)), _ray(m["eq"], way))
    bowl = c + (r + pad)[..., None] * way
    if style == "cross helm":  # drawn up to a blunt point
        bowl = c + (r + pad + 0.008 * k * (np.cos(th)[:, None] ** 6))[..., None] * way
    if style == "great helm":
        rim = np.linalg.norm(bowl[-1] - c, axis=1)
        flat = c[2] + tall + pad + 0.004 * k
        t = np.linspace(0, 1, upper)[:, None]
        rr = rim[None] * np.where(t < 0.42, t / 0.42 * 0.93, 0.93 + 0.07 * (t - 0.42) / 0.58)
        z = np.where(t < 0.42, flat - 0.010 * k * (t / 0.42) ** 2, flat - 0.010 * k - (flat - 0.010 * k - c[2]) * ((t - 0.42) / 0.58))
        bowl = np.concatenate([c[:2] + rr[..., None] * round_[None, :, :2], np.broadcast_to(z, rr.shape)[..., None]], -1)
    deep = kit.cells((c[2] - zlow) / fine, 4)
    zz = np.linspace(c[2], zlow, deep)[1:]
    low = []
    rim = np.linalg.norm((bowl[-1] - c)[:, :2], axis=1)
    f = kit.f
    face = f.x[(f.head > 0.6) & (f.x[:, 2] > chin - 0.01 * k)]
    for z in zz:
        near = face[np.abs(face[:, 2] - z) < 0.008 * k]
        got = _hull(np.stack([(near - c) @ FRONT, (near - c) @ side], 1), cols) if len(near) > 8 else None
        want = np.zeros(cols) if got is None else got + pad
        down = (c[2] - z) / max(c[2] - zlow, 1e-6)
        nape = p["tail"] * 0.035 * k * down**2 * smooth((np.abs(off) - 1.5) / 1.2)
        ease = {"great helm": 0.0, "barbute": -0.004, "close helm": -0.010}.get(style, 0.0) * k * down
        if style == "cross helm":  # it follows the jaw in
            rim = np.maximum(want, 0.980 * rim)
        else:
            rim = np.maximum(np.maximum(want, 0.985 * rim), rim + ease - 0.0006 * k)
        low.append(np.concatenate([c[:2] + (rim + nape)[:, None] * round_[:, :2], np.full((cols, 1), z)], 1))
    if low:  # drawn even: a face's shape doesn't show in its helm
        q = np.concatenate([bowl[-1:], np.stack(low)])
        rim = _drape(np.linalg.norm((q - c)[..., :2], axis=-1), 10, True)
        rim += (np.linalg.norm((bowl[-1] - c)[:, :2], axis=1) - rim[0]) * np.linspace(1, 0, len(rim))[:, None] ** 2
        x = np.concatenate([bowl, np.concatenate([c[:2] + rim[1:, :, None] * round_[None, :, :2], q[1:, :, 2:]], -1)])
    else:
        x = bowl
    z = x[..., 2]
    A = np.broadcast_to(np.degrees(off), z.shape)
    out = x - (c - [0, 0, 0.02 * k])
    flat_r = np.linalg.norm((x - c)[..., :2], axis=-1)
    lat = np.radians(np.abs(A)) * np.maximum(flat_r, 0.02 * k)  # metres round from the middle of the face
    keep = np.full(z.shape, 1.0)
    keep = np.minimum(keep, z - zlow + 1e-6)
    y = z - eye[2]
    brow = 0.020 * k
    if style in ("open", "sallet", "circlet"):
        edge_front = {"open": brow, "sallet": -0.040 * k, "circlet": brow}[style]
        edge_back = {"open": -0.035 * k - 0.03 * k * p["tail"], "sallet": -0.045 * k, "circlet": brow - 0.004 * k}[style]
        t = smooth((np.abs(A) - 55) / 60)
        line = edge_front * (1 - t) + edge_back * t + 0.016 * p["points"] * k * np.maximum(1 - np.abs(A) / 16, 0) * (style != "sallet")
        if style == "circlet":
            keep = np.minimum(y - line, (0.032 + 0.03 * p["crest"] * np.maximum(np.cos(np.radians(A) * 6), 0) ** 0.6) * k - (y - line))
        else:
            keep = np.minimum(keep, y - line)
        if style == "sallet":
            slit = np.maximum(np.abs(y) - 0.0045 * k, lat - 0.075 * k)
            keep = np.minimum(keep, slit)
    if style == "barbute":
        eyes = np.maximum(np.abs(y + 0.002 * k) - 0.017 * k * np.clip(1.05 - (lat / (0.058 * k)) ** 4, 0, 1), lat - 0.058 * k)
        t = np.clip(-y / max(eye[2] - zlow, 1e-6), 0, 1)
        slot = np.maximum(lat - (0.013 + 0.010 * t) * k, y)
        nasal = np.maximum(lat - 0.007 * k, -(y + 0.030 * k))  # the bar down over the nose
        keep = np.minimum(keep, np.maximum(np.minimum(eyes, slot), -nasal))
    if style == "great helm":
        slit = np.maximum(np.abs(y) - 0.0055 * k, np.abs(lat - 0.040 * k) - 0.032 * k)
        keep = np.minimum(np.minimum(keep, slit), _holes(lat, y, A, k, -0.045, 4, 6, one=False))
    if style == "cross helm":
        slit = np.maximum(np.abs(y) - 0.0072 * k * np.clip(1.15 - lat / (0.16 * k), 0, 1), np.abs(lat - 0.044 * k) - 0.038 * k)
        keep = np.minimum(np.minimum(keep, slit), _holes(lat, y, A, k, -0.055, 3, 4, one=False))
    if style == "close helm":  # the face is the visor's
        gap = np.maximum(lat - 0.088 * k - 0.010 * k * np.clip(y / (0.05 * k), -1, 1), np.maximum(y - 0.030 * k, -(y + 0.070 * k)))
        keep = np.minimum(keep, gap)
    comb = np.maximum(1 - lat / (0.030 * k), 0) + np.maximum(1 - np.radians(180 - np.abs(A)) * flat_r / (0.030 * k), 0)
    comb = np.where(flat_r < 0.03 * k, np.maximum(1 - np.abs((x - c)[..., 0]) / (0.030 * k), 0), np.minimum(comb, 1))
    relief = 0.006 * k * p["keel"] * comb**1.4 * smooth((z - eye[2] - 0.01 * k) / (0.03 * k))
    q = (x - c)[..., 0] / (0.10 * k)
    relief = relief + 0.0025 * k * _flutes(np.clip(q, -1, 1), p["flutes"]) * smooth((z - eye[2] - 0.03 * k) / (0.04 * k))
    if style == "cross helm":  # the face comes forward to a ridge
        relief = relief + k * np.maximum(1 - lat / (0.075 * k), 0) * (0.006 + 0.014 * smooth((0.02 * k - y) / (0.07 * k))) * smooth((0.10 * k - y) / (0.06 * k))
    sol = PL.plate(x, out, keep, kit.make(), closed=True, relief=relief)
    solids = [sol]
    if style != "circlet":
        solids += kit.rivet(sol, 0.028, only=lambda w: w[:, 2] < eye[2] + 0.05 * k)
    if style == "great helm":
        zr = np.linspace(c[2] + 0.01 * k, zlow + 0.004 * k, 30)
        front = x[:, 0]
        band = np.stack([np.full(30, c[0]), np.interp(-zr, -front[upper - 1 :, 2], front[upper - 1 :, 1]) if deep > 2 else np.full(30, front[-1, 1]), zr], 1)
        ok = np.abs(band[:, 2] - eye[2]) > -1
        solids += [_bar_plate(band[ok], FRONT, 0.017 * k, 0.0016 * k + kit.t)]
    if style == "cross helm":
        on = x + relief[..., None] * unit(out)
        down = on[2:, 0]
        solids.append(_bar_plate(down, unit(np.gradient(down, axis=0) @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])), 0.013 * k, 0.0060 * k + kit.t))
        turn = np.flatnonzero(np.abs(off) < 1.9)
        turn = turn[np.argsort(off[turn])]
        for high, wide, thick in ((0.0155, 0.014, 0.0040), (-0.0130, 0.009, 0.0022)):  # the lips of the sight
            band = np.stack([[np.interp(-eye[2] - high * k, -on[2:, i, 2], on[2:, i, j]) for j in (0, 1)] + [eye[2] + high * k] for i in turn])
            solids.append(_bar_plate(band, unit((band - c) * [1, 1, 0]), wide * k, thick * k + kit.t))
    if p["crest"] and style != "circlet":
        solids.append(_crest(kit, x, c, eye, p["crest"]))
    for sg in (1.0, -1.0):
        if sol is None:
            break
        if p["horns"]:
            solids.append(_horn(kit, sol, c, sg, p["horns"]))
        if p["wings"]:
            solids += _wings(kit, sol, c, eye, sg, p["wings"])
    kit.add(solids, Slide("c_head"), group="head")
    if style == "close helm":
        kit.add(_visor(kit, x, c, eye, chin, zlow, off), Slide("c_head"), group="head")


def _bar_plate(path: np.ndarray, n: np.ndarray, wide: float, thick: float) -> Solid:
    s = PL.strap(path, np.broadcast_to(n, path.shape), wide, thick, buckle=False)[0]
    s.parts[:] = PL.TRIM
    return s


def _holes(lat, y, A, k, z0: float, rows: int, cols: int, one: bool) -> np.ndarray:
    """0 or more outside small round holes for breath, on both cheeks (``one``: on one)."""
    keep = np.full(lat.shape, 1.0)
    for i in range(rows):
        for j in range(cols):
            u, v = (0.020 + 0.0105 * j + (0.00525 if i % 2 else 0)) * k, (z0 - 0.0095 * i) * k
            d = np.hypot(lat - u, y - v) - 0.0026 * k
            keep = np.minimum(keep, np.where(A > 0, 1.0, d) if one else d)
    return keep


def _visor(kit: Kit, x, c, eye, chin, zlow, off) -> list:
    """The face of a close helm: a sight, a snout with holes, hinged at the temples."""
    k, p = kit.k, kit.p
    a = np.degrees(off)
    on = np.argsort(a)
    on = on[np.abs(a[on]) < 88.0]
    fine = 0.0019 * k  # its breath holes are small
    top, bot = eye[2] + 0.040 * k, max(zlow + 0.010 * k, chin - 0.012 * k)
    zs = np.linspace(top, bot, int((top - bot) / fine))
    across = np.linspace(-82.0, 82.0, int(np.radians(164.0) * 0.10 * k / fine) | 1)
    col = x[:, on]
    r = np.stack([np.interp(-zs, -col[3:, i, 2], np.linalg.norm(col[3:, i, :2] - c[:2], axis=1)) for i in range(len(on))], 1)
    r = np.stack([np.interp(across, a[on], q) for q in r]) + kit.t + 0.0022 * k + 1.0 * p["edge_size"] * k
    A, Z = np.meshgrid(across, zs)
    y = Z - eye[2]
    # the snout: forward of the mouth, sharper with "beak"
    snout = (0.008 + 0.050 * p["beak"]) * k * np.exp(-(((y + 0.045 * k) / (0.036 * k)) ** 2)) * np.maximum(1 - np.sqrt((A / 62.0) ** 2 + 0.002), 0) ** (1.0 + 0.5 * p["beak"])
    ridge = 0.004 * k * np.maximum(1 - np.abs(A) / 20, 0)
    shelf = 0.0035 * k * np.exp(-(((y + 0.010 * k) / (0.008 * k)) ** 2)) * smooth((80 - np.abs(A)) / 60)  # a lip under the sight
    r = r + snout + ridge + shelf
    w = np.radians(A)
    pts = np.stack([c[0] + r * np.sin(w), c[1] - r * np.cos(w), Z], -1)
    lat = np.radians(np.abs(A)) * r
    slit = np.maximum(np.abs(y) - 0.0045 * k, np.abs(lat - 0.040 * k) - 0.034 * k)
    keep = np.minimum(slit, _holes(lat, y, A, k, -0.036, 4, 5, one=False))
    # its sides narrow to the hinges
    narrow = smooth((np.abs(A) - 48) / 34)
    hi, lo = top - narrow * 0.018 * k, bot + narrow * 0.062 * k
    keep = np.minimum(keep, np.minimum(hi - Z, Z - lo))
    sol = PL.plate(pts, pts - c, keep + 1e-6, kit.make(), closed=False)
    hinge = np.array([c[0], c[1] - 0.012 * k, eye[2] + 0.012 * k])
    m = np.eye(4)
    if p["visor"]:
        R = _rot(np.radians(-72.0 * p["visor"]) * np.array([1.0, 0, 0]))
        m[:3, :3], m[:3, 3] = R, hinge - R @ hinge
    out = [sol.moved(m)] if sol is not None else []
    if sol is not None:
        for sg in (1, -1):
            i = int(np.argmin(((sol.skin - (hinge + [sg * 0.12 * k, 0, 0])) ** 2).sum(1)))
            out += [q.moved(m) for q in [PL.rivets(sol.skin[[i]], sol.normal[[i]], 0.008 * k, PL.TRIM)] if q is not None]
    return out


def _crest(kit: Kit, x: np.ndarray, c, eye, high: float) -> Solid | None:
    """A fin over the crown from the brow to the nape."""
    k = kit.k
    cols = x.shape[1]
    line = np.concatenate([x[::-1, 0], x[1:, cols // 2]])
    line = line[line[:, 2] > eye[2] + 0.028 * k]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    t = np.linspace(0, 1, kit.cells(s[-1], 20))
    p = np.stack([np.interp(t * s[-1], s, line[:, i]) for i in range(3)], 1)
    out = unit(p - (c - [0, 0, 0.02 * k]))
    h = (0.012 + 0.085 * high) * k * np.sin(np.pi * np.clip(t * 0.94 + 0.03, 0, 1)) ** 0.6 * (0.75 + 0.5 * t)
    q = np.linspace(0, 1, 9)
    back = np.array([0.0, 0.35, 0.0])
    g = p[:, None] - 0.004 * k * out[:, None] + (h[:, None] * q)[..., None] * out[:, None] + (h[:, None] * q**2)[..., None] * back * high
    thick = 0.0045 * k * (1 - 0.8 * q)
    side = np.array([1.0, 0, 0])
    a = np.concatenate([g + thick[None, :, None] * side, (g - thick[None, :, None] * side)[:, ::-1]], 1)
    n, m = a.shape[:2]
    pts = a.reshape(-1, 3)
    tr = PL.grid_tris(n, m, True)
    fan = np.stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)], 1)
    tr = np.concatenate([tr, fan, (n - 1) * m + fan[:, ::-1]])
    return Solid(pts, PL._outward(pts - pts.mean(0), tr), np.full(len(tr), PL.TRIM if kit.p["trim"] != "none" else PL.METAL))


def _foot_on(sol: Solid, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = int(np.argmin(((sol.skin - at) ** 2).sum(1)))
    return sol.skin[i], sol.normal[i]


def _horn(kit: Kit, sol: Solid, c, sg: float, big: float) -> Solid:
    k = kit.k
    at, n = _foot_on(sol, c + np.array([sg * 0.085, -0.02, 0.065]) * k)
    t = np.linspace(0, 1, 26)
    long = (0.10 + 0.16 * big) * k
    out = np.array([sg, 0, 0])
    path = at - 0.008 * k * n + long * ((0.95 * np.sin(1.5 * t) - 0.18 * t**3)[:, None] * out + (0.25 * t + 0.95 * t**2.2)[:, None] * UP + (0.25 * t - 0.75 * t**2.5)[:, None] * -FRONT)
    r = (0.013 + 0.009 * big) * k * (1 - t) ** 0.75 * (1 + 0.05 * np.cos(2 * np.pi * 9 * t) * (1 - t)) + 0.0005
    return PL.tube(path, r, PL.TRIM if kit.p["trim"] != "none" else PL.METAL, 18)


def _wings(kit: Kit, sol: Solid, c, eye, sg: float, big: float) -> list:
    """Feathers fanned back from each temple."""
    k = kit.k
    at, n = _foot_on(sol, np.array([c[0] + sg * 0.1 * k, c[1] - 0.01 * k, eye[2] + 0.035 * k]))
    out = []
    count = 7
    for i in range(count):
        u = i / (count - 1)
        long = (0.09 + 0.16 * big) * k * (1.0 - 0.55 * u)
        lean = np.radians(78 - 62 * u)
        d = unit(np.array([0.10 * sg, np.cos(lean), np.sin(lean)]))
        t = np.linspace(0, 1, 16)
        root = at + n * (0.002 + 0.0022 * (count - i)) * k + np.array([0, 0.010 * u, -0.026 * u]) * k
        path = root + (t * long)[:, None] * d + (0.14 * long * t**2)[:, None] * np.array([0.5 * sg, 0.7, -0.35])
        w = (0.0135 * k) * (0.55 + 0.9 * np.sin(np.pi * np.clip(t * 0.86 + 0.08, 0, 1)) ** 0.8) * np.where(t > 0.75, np.sqrt(np.clip(1 - ((t - 0.75) / 0.25) ** 2, 0.004, 1)), 1)
        out.append(PL.tube(path, w, PL.TRIM if kit.p["trim"] != "none" else PL.METAL, 12, up=(sg, 0.0, 0.0), flat=0.13))
    out.append(PL.rivets(at[None] + 0.012 * k * n, n[None], 0.013 * k, PL.TRIM))
    return out


MAKERS = {"cuirass": cuirass, "gorget": gorget, "fauld": fauld, "tassets": tasset, "helm": helm, "rerebraces": rerebrace, "couters": couter,
          "vambraces": vambrace, "gauntlets": gauntlet, "pauldrons": pauldron, "cuisses": cuisse, "poleyns": poleyn, "greaves": greave,
          "sabatons": sabaton}  # fmt: skip
ORDER = tuple(MAKERS)


# -- the armor --------------------------------------------------------------------------------------------------------
@dataclass
class Obstacle:
    """What a floating plate is kept outside of: a stiff piece, or part of a limb's skin."""

    group: str
    x: np.ndarray
    n: np.ndarray
    at: int = -1  # the plate it is, or
    joint: str = ""  # the joint it goes with
    tree: Any = None
    # its middle and box, and how far it reaches from that
    mid: Any = None
    lo: Any = None
    hi: Any = None
    r: float = 0.0


@dataclass
class Armor:
    settings: dict
    plates: list
    names: list
    bind: np.ndarray
    axes: dict  # joint~ -> (parent, joint, the line it turns about that is left out)
    skins: list  # Obstacle: limbs without a plate
    hidden: np.ndarray  # (V,) package points well under the plates
    worn_hidden: list  # per piece of the outfit underneath: its points well under them
    pressed: list  # per piece of it: how the plates over it press it in (see _press), or None
    scale: float

    def __post_init__(self):
        from scipy.spatial import KDTree

        self.inv = np.linalg.inv(self.bind)
        self.pieces = list(dict.fromkeys(p.piece for p in self.plates))
        self._tris, self._parts, self._which, self._x, self._n, self._soft = {}, {}, {}, {}, {}, {}
        for name in self.pieces:
            mine = [i for i, p in enumerate(self.plates) if p.piece == name]
            s = PL.join([self.plates[i].solid for i in mine])
            order = np.argsort(s.parts, kind="stable")
            self._tris[name], self._parts[name] = s.tris[order], s.parts[order]
            self._x[name] = s.points
            self._n[name] = PL.normals(s.points, s.tris)
            self._which[name] = np.concatenate([np.full(len(self.plates[i].solid.points), i) for i in mine])
            self._soft[name] = [i for i in mine if self.plates[i].weights is not None]
        self.rest = {n: x.astype(np.float32) for n, x in self._x.items()}
        self.solid = [Obstacle(p.group, p.solid.skin, p.solid.normal, i) for i, p in enumerate(self.plates) if len(p.solid.skin) and p.weights is None]
        for o in [*self.solid, *self.skins]:
            o.tree = KDTree(o.x)
            o.mid, o.lo, o.hi = o.x.mean(0), o.x.min(0), o.x.max(0)
            o.r = float(np.linalg.norm(o.x - o.mid, axis=1).max())
        self._near: dict = {}
        self.leg_plates = [(i, self._capsule(p)) for i, p in enumerate(self.plates) if p.group.endswith((" thigh", " shin")) and len(p.solid.skin)]
        rng = np.random.default_rng(0)
        self.probe = []
        for p in self.plates:
            n = len(p.solid.skin)
            pick = np.arange(n) if n <= 420 else np.sort(rng.choice(n, 420, replace=False))
            self.probe.append((p.solid.skin[pick] - p.solid.normal[pick] * self.settings["pieces"][p.piece]["thickness"] * self.scale, p.solid.normal[pick]))

    def _capsule(self, p: Plate) -> tuple:
        """The tapered capsule along the bone that holds a leg's plate: (end, end, radius, radius)."""
        s, what = p.group.split()
        a, b = (self.bind[self.names.index(f"{s}_{j}"), :3, 3] for j in (("upleg", "lowleg") if what == "thigh" else ("lowleg", "foot")))
        u, x = b - a, p.solid.skin
        t = np.clip((x - a) @ u / (u @ u), 0.0, 1.0)
        far = np.linalg.norm(x - a - t[:, None] * u, axis=1)
        slope, start = np.polyfit(t, far, 1)
        start += float(np.quantile(far - start - slope * t, 0.97))
        return a, b, start, start + slope

    @property
    def triangles(self) -> int:
        return sum(len(t) for t in self._tris.values())

    def still(self, piece: str, offset) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        """A piece as it was made, moved by ``offset``: (points, triangles, each triangle's place in the looks, the looks:
        (what, linear colour, roughness))."""
        looks, uses = [], np.zeros(len(self._tris[piece]), np.int64)
        for kind, what in NAMES.items():
            mine = self._parts[piece] == kind
            if mine.any():
                _fabric, colour, rough = look_of(self.settings["pieces"][piece], kind)
                rgb = np.asarray(colour, float)
                uses[mine] = len(looks)
                looks.append((what, np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).tolist(), rough))
        return self._x[piece] + np.asarray(offset, float), self._tris[piece], uses, looks

    # -- moving ---------------------------------------------------------------------------------------------------
    def frames(self, world: np.ndarray) -> np.ndarray:
        """(plates, 4, 4): how each plate is moved from where it was made, with the joints at ``world`` (J, 4, 4)."""
        return self._settle(*self._slide(np.asarray(world, float)))

    def _slide(self, world: np.ndarray) -> tuple:
        """The plates' frames before anything is moved off what it lies on, and the frame of any joint by its name."""
        of = {n: i for i, n in enumerate(self.names)}
        M: dict[str, np.ndarray] = {}

        def of_joint(j: str) -> np.ndarray:
            if j not in M:
                if j in self.axes:  # without its turn along itself
                    parent, joint, d = self.axes[j]
                    a, b = of_joint(parent), of_joint(joint)
                    rel = np.linalg.inv(a) @ b
                    p = self.bind[of[joint], :3, 3]
                    S = np.eye(4)
                    S[:3, :3] = _swing(rel[:3, :3], d)
                    S[:3, 3] = (rel[:3, :3] @ p + rel[:3, 3]) - S[:3, :3] @ p
                    M[j] = a @ S
                else:
                    M[j] = world[of[j]] @ self.inv[of[j]]
            return M[j]

        turns: dict = {}
        out = np.empty((len(self.plates), 4, 4))
        for i, p in enumerate(self.plates):
            s = p.slide
            a = of_joint(s.a)
            if not s.b:
                out[i] = a
                continue
            key = (s.a, s.b, s.pivot)
            if key not in turns:
                rel = np.linalg.inv(a) @ of_joint(s.b)
                q = np.array(s.pivot)
                turns[key] = _rotvec(rel[:3, :3]), rel[:3, :3] @ q + rel[:3, 3] - q, q
            v, move, q = turns[key]
            f = s.share(float(np.linalg.norm(v)))
            L = np.eye(4)
            L[:3, :3] = _rot(f * v)
            L[:3, 3] = q + f * move - L[:3, :3] @ q
            out[i] = a @ L
        return out, of_joint

    def room(self, world: np.ndarray) -> np.ndarray:
        """The joints with each arm swung out from the shoulder as far as its plates need to clear the trunk's: someone in
        armor can't press their arms to their sides. ``world`` itself when they are clear."""
        world = np.asarray(world, float)
        arms = {s: [i for i, p in enumerate(self.plates) if p.group in (f"{s} upper arm", f"{s} elbow", f"{s} forearm", f"{s} cuff")] for s in "lr"}
        if not any(arms.values()) or not any(p.group in ("trunk", "fauld") for p in self.plates):
            return world
        F = self._settle(*self._slide(world), only=("trunk", "fauld"))
        against = [(o, F[o.at], np.linalg.inv(F[o.at])) for o in self.solid if o.group in ("trunk", "fauld")]
        out = world
        for s, mine in arms.items():
            if not mine:
                continue
            first = self.names.index(f"{s}_uparm")
            sh = world[first, :3, 3]
            x0 = np.concatenate([self.probe[i][0] @ F[i, :3, :3].T + F[i, :3, 3] for i in mine])
            R = np.eye(3)
            for _turn in range(16):
                q = (x0 - sh) @ R.T
                got = self._contacts(q + sh, against, 0.010 * self.scale)
                if got is None:
                    break
                n, at, need, _w = got
                J = np.cross(at - sh, n)
                able = need < np.radians(22.0) * np.linalg.norm(J, axis=1)  # close to the armpit a swing hardly moves anything
                if not able.any() or need[able].max() < 0.0004 * self.scale:
                    break
                J, need = J[able], need[able]
                w = need / need.max()
                H = J.T @ (J * w[:, None]) + 0.004 * np.trace(J.T @ (J * w[:, None])) / 3 * np.eye(3)
                d = np.linalg.solve(H, J.T @ (w * need))
                R = _rot(d * min(1.0, 0.25 / max(float(np.linalg.norm(d)), 1e-9))) @ R
            v = _rotvec(R)
            turn = float(np.linalg.norm(v))
            if turn < 1e-5:
                continue
            R = _rot(v * min(1.0, np.radians(40.0) / turn))
            if out is world:
                out = world.copy()
            of = [i for i, n in enumerate(self.names) if self._arm_of(n) == s]
            out[of, :3, :3] = R @ world[of, :3, :3]
            out[of, :3, 3] = (world[of, :3, 3] - sh) @ R.T + sh
        return out

    @staticmethod
    def _arm_of(joint: str) -> str:
        """The side a joint of the arm or hand is on, "" for others."""
        return joint[0] if joint[1:].startswith(("_uparm", "_lowarm", "_wrist", *(f"_{n}" for n in FINGERS))) else ""

    def _contacts(self, q: np.ndarray, against: list, want: float, rest: list | None = None):
        """Where points at ``q`` are nearer than ``want`` to the outside of ``against``: (which way is out, the points,
        how far they have to go, which), or None. ``rest``: how near each was made to be, a list like ``against``."""
        A, B, need, who = [], [], [], []
        k = self.scale
        for m, (o, f, g) in enumerate(against):
            loc = q @ g[:3, :3].T + g[:3, 3]
            close = np.flatnonzero(((loc > o.lo - 0.01 * k) & (loc < o.hi + 0.01 * k)).all(1))
            if not len(close):
                continue
            far, j = o.tree.query(loc[close], distance_upper_bound=0.05 * k)
            ok = np.isfinite(far)
            close, far, j = close[ok], far[ok], j[ok]
            up = np.einsum("ij,ij->i", loc[close] - o.x[j], o.n[j])
            beside = np.sqrt(np.maximum(far**2 - up**2, 0.0))
            least = np.full(len(close), want) if rest is None else np.minimum(want, rest[m][close])
            hit = (up < least) & (beside < 0.008 * k)
            if hit.any():
                A.append(o.n[j][hit] @ f[:3, :3].T)
                B.append(q[close][hit])
                need.append((least - up)[hit])
                who.append(close[hit])
        if not A:
            return None
        got = np.concatenate(need)
        return None if got.max() < 0.0004 * k else (np.concatenate(A), np.concatenate(B), got, np.concatenate(who))

    def _settle(self, F: np.ndarray, of_joint, only=None) -> np.ndarray:
        """What floats, moved off what it lies on. ``only``: these groups' plates."""
        F = F.copy()
        done: list[Obstacle] = []
        order = sorted(range(len(self.plates)), key=lambda i: (self.plates[i].order, i))
        by_plate = {o.at: o for o in self.solid}
        at_rest = self.plates
        for i in order:
            p = at_rest[i]
            if only is not None and p.group not in only:
                continue
            if p.lift > 0 and p.clear:
                against = [(o, F[o.at]) for o in done if o.group in p.clear]
                against += [(o, of_joint(o.joint)) for o in self.skins if o.group in p.clear]
                F[i] = self._off(i, F[i], against)
            if i in by_plate:
                done.append(by_plate[i])
        return F

    def _made(self, i: int, o: Obstacle) -> np.ndarray:
        """How far outside of ``o`` the points of plate ``i`` were made: it never has to be farther than that."""
        key = (i, id(o))
        if key not in self._near:
            x = self.probe[i][0]
            far, j = o.tree.query(x, distance_upper_bound=0.05 * self.scale)
            ok = np.isfinite(far)
            up = np.full(len(x), np.inf)
            up[ok] = np.einsum("ij,ij->i", x[ok] - o.x[j[ok]], o.n[j[ok]])
            up[ok & (np.sqrt(np.maximum(far**2 - np.where(ok, up, 0.0) ** 2, 0.0)) > 0.02 * self.scale)] = np.inf
            self._near[key] = up
        return self._near[key]

    def _off(self, i: int, m: np.ndarray, against: list) -> np.ndarray:
        x, _n = self.probe[i]
        p = self.plates[i]
        k = self.scale
        want = 0.0012 * k
        me = by = None
        mine = next(o for o in self.solid if o.at == i)
        me, by = m[:3, :3] @ mine.mid + m[:3, 3], mine.r
        near = [(o, f, np.linalg.inv(f)) for o, f in against if np.linalg.norm(f[:3, :3] @ o.mid + f[:3, 3] - me) < by + o.r + 0.01 * k]
        if not near:
            return m
        rest = [self._made(i, o) for o, _f, _g in near]
        x0 = x @ m[:3, :3].T + m[:3, 3]
        c = x0.mean(0)
        if p.hinge is not None:
            hp, hd = m[:3, :3] @ p.hinge[0] + m[:3, 3], m[:3, :3] @ p.hinge[1]
        size = 0.10 * k
        total = np.eye(4)
        for _turn in range(10):
            q = x0 @ total[:3, :3].T + total[:3, 3]
            got = self._contacts(q, near, want, rest)
            if got is None:
                break
            n, at, need, _who = got
            step = np.eye(4)
            if p.hinge is not None:
                rate = np.einsum("ij,ij->i", n, np.cross(hd, at - hp))
                good = np.abs(rate) > 0.02 * k
                if not good.any():
                    break
                # it swings away from what it lies on: to the side the outward faces of the contacts point
                sign = np.sign((rate[good] * need[good]).sum()) or 1.0
                ang = np.clip((need[good] / np.maximum(sign * rate[good], 0.03 * k)).max(), 0, np.radians(25))
                step[:3, :3] = _rot(sign * ang * hd)
                step[:3, 3] = hp - step[:3, :3] @ hp
            else:
                J = np.concatenate([n, np.cross(at - c, n) / size], 1)
                w = need / need.max()
                H = J.T @ (J * w[:, None]) + (0.02 * w.sum() + 1e-9) * np.diag([1, 1, 1, 2.5, 2.5, 2.5])
                d = np.linalg.solve(H, J.T @ (w * need)) * 1.25
                step[:3, :3] = _rot(d[3:] / size)
                step[:3, 3] = d[:3] + c - step[:3, :3] @ c
            total = step @ total
            shift = total[:3, :3] @ c + total[:3, 3] - c
            if p.hinge is None and np.linalg.norm(shift) > p.lift:
                total[:3, 3] -= shift * (1 - p.lift / np.linalg.norm(shift))
                break
        return total @ m

    def pose(self, world: np.ndarray, offset=(0.0, 0.0, 0.0)) -> ArmorPose:
        world = np.asarray(world, float)
        F = self.frames(world)
        off = np.asarray(offset, float)
        pts, nrm = {}, {}
        for name in self.pieces:
            m = F[self._which[name]]
            x = np.einsum("nab,nb->na", m[:, :3, :3], self._x[name]) + m[:, :3, 3]
            n = np.einsum("nab,nb->na", m[:, :3, :3], self._n[name])
            for i in self._soft[name]:
                at = np.flatnonzero(self._which[name] == i)
                w = self.plates[i].weights
                ms = np.einsum("nj,jab->nab", w, (world @ self.inv)[:, :3], optimize=True)
                x[at] = np.einsum("nab,nb->na", ms[:, :, :3], self._x[name][at]) + ms[:, :, 3]
                n[at] = unit(np.einsum("nab,nb->na", ms[:, :, :3], self._n[name][at]))
            pts[name], nrm[name] = (x + off).astype(np.float32), n.astype(np.float32)
        return ArmorPose(self, pts, nrm, F, off)

    def outer(self, F: np.ndarray, offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
        """The plates' outside at frames ``F``: (points, triangles)."""
        xs, ts, at = [], [], 0
        for o in self.solid:
            p = self.plates[o.at]
            xs.append(o.x @ F[o.at, :3, :3].T + F[o.at, :3, 3] + np.asarray(offset, float))
            ts.append(p.solid.faces + at)
            at += len(o.x)
        return np.concatenate(xs), np.concatenate(ts)


NAMES = {PL.METAL: "", PL.TRIM: "border", PL.RIVET: "rivets", PL.STRAP: "straps", PL.LINING: "glove"}


@dataclass
class ArmorPose:
    """A character's armor at one frame."""

    armor: Armor
    points: dict
    normals: dict
    frames: np.ndarray
    offset: np.ndarray

    def legs(self) -> list:
        """The plated thighs and shins now, as tapered capsules (end, end, radius, radius) cloth hangs over."""
        at = [(self.frames[i][:3, :3], self.frames[i][:3, 3] + self.offset, c) for i, c in self.armor.leg_plates]
        return [(r @ p + t, r @ q + t, ra, rb) for r, t, (p, q, ra, rb) in at]

    def cloth(self, name: str) -> dict[str, dict]:
        """The pieces as the views and the renderer draw what a character wears (``core.cloth_view``)."""
        from ..core.limits import index32

        out = {}
        a = self.armor
        for piece in a.pieces:
            s = a.settings["pieces"][piece]
            parts = a._parts[piece]
            panels, colours, rough = [], {}, {}
            for kind, what in NAMES.items():
                ids = np.flatnonzero(parts == kind)
                if len(ids):
                    fabric, colour, rough[what] = look_of(s, kind)
                    panels.append((what, fabric, ids))
                    colours[what] = colour
            out[f"{name}.{piece}"] = {"points": self.points[piece], "triangles": index32(a._tris[piece]), "panels": panels, "colours": colours,
                                      "normals": self.normals[piece], "rough": rough, "finish": s["finish"], "rest": a.rest[piece],
                                      "kind": "armor", "of": name, "simulated": True}  # fmt: skip
        return out


def dressed(name: str, outfit, armor) -> tuple[dict, np.ndarray | None]:
    """All a character wears ready made: (the outfit's pieces and the armor's as ``core.cloth_view`` entries, the skin points
    hidden under them or None). ``outfit`` (``wardrobe.OutfitPose``) and ``armor`` (``ArmorPose``) or None each. What of the
    clothes lies well under a plate is left out: it can't come through then; skirts hang over plated legs."""
    if outfit is not None and armor is not None:
        flat = [_press(x, p.tris, d).astype(np.float32) for x, d, p in zip(outfit.points, armor.armor.pressed, outfit.outfit.pieces, strict=True)]
        outfit = replace(outfit, points=flat)
        outfit = outfit.over(armor.legs(), 0.006 * armor.armor.scale)
    worn = {} if outfit is None else outfit.cloth(name)
    hidden = None if outfit is None else outfit.outfit.hidden
    if armor is None:
        return worn, hidden
    if outfit is not None:
        for c, under in zip(worn.values(), armor.armor.worn_hidden, strict=True):
            gone = under[c["triangles"]].all(1)
            if gone.any():
                c["panels"] = [(what, fabric, np.asarray(ids)[~gone[ids]]) for what, fabric, ids in c["panels"]]
    return worn | armor.cloth(name), armor.armor.hidden if hidden is None else hidden | armor.armor.hidden


def with_room(package: str, armor: dict, outfit: dict, ch, euler: dict, made: Armor | None = None) -> dict:
    """A pose ``{joint: [x, y, z] degrees}`` with the arms as far out as the armor needs (``Armor.room``); the same pose
    when it needs nothing, when that is turned off, or when the armor can't be made (the frame says why). ``made``: the armor,
    when the caller has it."""
    if not armor or not armor.get("arms_out", True):
        return euler
    from .core.skinning import world_from_spec
    from ..fields.core.gesture import _euler_xyz
    from .core.skinning import euler_xyz

    a = made
    try:
        a = a or make(package, armor, outfit)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return euler
    if a is None:
        return euler
    world = world_from_spec(ch, euler)
    now = a.room(world)
    if now is world:
        return euler
    out = dict(euler)
    for s in "lr":
        i = a.names.index(f"{s}_uparm")
        R = world[i, :3, :3].T @ now[i, :3, :3]
        if np.abs(R - np.eye(3)).max() > 1e-7:
            out[a.names[i]] = [float(v) for v in _euler_xyz(euler_xyz(euler.get(a.names[i], (0.0, 0.0, 0.0))) @ R)]
    return out


def under_helm(armor: dict, hairstyle: dict, package: str = "") -> dict:
    """The hair of ``package``'s person as it shows with this armor on: none on the head under a helm; brows, lashes and beard
    stay, in the colour they had."""
    from .hairdo import settings_of
    from .person import spec_of

    if not armor or not hairstyle:
        return hairstyle
    helm = AR.settings_of(armor)["pieces"].get("helm")
    if helm is None or helm["style"] == "circlet":
        return hairstyle
    spec = spec_of(package) if package else None
    s = settings_of(hairstyle, spec.age if spec is not None else 0.0)
    return {k: s[k] for k in ("beard", "beard_length", "brows", "melanin", "redness") if k in s}


def look_of(s: dict, kind: int) -> tuple[str, tuple, float]:
    """(material, sRGB colour, roughness) of one part of a piece."""
    if kind in (PL.STRAP, PL.LINING):
        return "leather", AR.leather_of(s["leather"]), 0.5
    metal = s["trim"] if kind in (PL.TRIM, PL.RIVET) and s["trim"] != "none" else s["metal"]
    if metal == "leather" and kind == PL.RIVET:  # rivets are always metal
        metal = s["metal"] if s["metal"] != "leather" else "iron"
    if metal == "leather":
        return "leather", AR.leather_of(s["leather"]), 0.5
    colour, rough = AR.metal_of(metal)
    more = AR.FINISHES[s["finish"]][0]
    return f"armor_{s['finish']}", tuple(colour), min(rough + more, 0.8)


def _covered(plates: list, x: np.ndarray, scale: float) -> np.ndarray:
    """Which points lie well under a plate."""
    from scipy.spatial import KDTree

    out = np.zeros(len(x), bool)
    for group in dict.fromkeys(p.group for p in plates if p.hides and not p.group.endswith((" ankle", " toes", " wrist"))):
        mine = [p.solid for p in plates if p.group == group and len(p.solid.skin)]
        if not mine:
            continue
        q, n, d = (np.concatenate([getattr(s, w) for s in mine]) for w in ("skin", "normal", "deep"))
        near = np.flatnonzero(((x > q.min(0) - 0.05) & (x < q.max(0) + 0.05)).all(1) & ~out)
        if not len(near):
            continue
        far, i = KDTree(q).query(x[near], distance_upper_bound=0.07 * scale)
        ok = np.isfinite(far)
        i = np.where(ok, i, 0)
        gone = q[i] - x[near]
        up = np.einsum("ij,ij->i", gone, n[i])
        up = np.where(far < (0.07 if group == "head" else 0.04) * scale, up, -1.0)
        margin = 0.016 if group.endswith("glove") else 0.020
        out[near[ok & (up > -0.002 * scale) & (up > 0.55 * far) & (d[i] > margin * scale)]] = True
    # and so is all that is near it, or a gap that opens as the plates move would show a hole
    seen = np.flatnonzero(~out)
    if len(seen) and out.any():
        out &= KDTree(x[seen]).query(x, distance_upper_bound=0.008 * scale)[0] >= 0.008 * scale
    return out


def build(form: Form, settings: dict, only=None) -> list[Plate]:
    """The plates of an armor (``armor.settings_of``) on a body."""
    kit = Kit(form, detail=settings["detail"], every=settings["pieces"])
    by_kind: dict[str, list[str]] = {}
    for n in settings["pieces"]:
        by_kind.setdefault(AR.KIND[n], []).append(n)
    everything = settings["pieces"]
    for kind in ORDER:
        for name in by_kind.get(kind, []):
            if only is not None and name not in only:
                continue
            kit.name, kit.p = name, everything[name]
            try:
                MAKERS[kind](kit)
            except ValueError as e:
                raise ValueError(f"{name}: {e}") from None
    return kit.plates


def make(package: str, armor: dict, outfit: dict | None = None) -> Armor | None:
    """The armor cut for a character's package over its ready outfit, or None for no armor. ValueError when its body can't
    wear one."""
    s = AR.settings_of(armor)
    if not s or not s["pieces"]:
        return None
    return _make(str(package), Path(package).stat().st_mtime_ns, json.dumps(s, sort_keys=True), json.dumps(outfit or {}, sort_keys=False))


def _pressed(plates: list, f: Form, worn) -> list:
    """How far plates press a loose top in, per piece: as ``Form`` took it when they were measured, fading out beside them."""
    from scipy.spatial import KDTree

    metal = KDTree(np.concatenate([p.solid.skin for p in plates if p.weights is None and len(p.solid.skin)]))
    body = np.concatenate([f.b.skin, *(q for q, _n, _g in f.b.base)])  # with the shirt they always wear
    skin = KDTree(body)
    out: list = []
    for p in worn.pieces:
        if worn.settings["pieces"][p.name]["make"] != "top":
            out.append(None)
            continue
        far, i = skin.query(p.points)
        beside = metal.query(p.points)[0]
        d = np.minimum(f.over, np.maximum(far - 0.002 * f.k, 0.0)) * smooth((0.06 * f.k - beside) / (0.03 * f.k))
        mean = _neighbours(p.tris, len(p.points))
        d = d * np.sign(np.einsum("ij,ij->i", PL.normals(p.points, p.tris), p.points - body[i]))
        for _ in range(12):  # folds turn the sign and the closest point about: an even press leaves no spikes
            d = mean @ d
        out.append((d, mean))
    return out


def _neighbours(tris: np.ndarray, n: int):
    """A sparse matrix that gives each point the mean of itself and the points it shares an edge with."""
    from scipy.sparse import coo_matrix, diags, identity

    t = np.asarray(tris)
    a, b = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).T
    m = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    m.data[:] = 1.0
    m = m + identity(n, format="csr")
    return (diags(1.0 / np.asarray(m.sum(1)).ravel()) @ m).tocsr()


def _press(points: np.ndarray, tris: np.ndarray, how) -> np.ndarray:
    """Cloth points pressed in under the plates; ``how`` is one entry of ``Armor.pressed``."""
    if how is None:
        return points
    d, mean = how
    n = PL.normals(np.asarray(points, float), tris)
    for _ in range(12):
        n = mean @ n
    return np.asarray(points, float) - d[:, None] * PL.unit(n)


@lru_cache(maxsize=6)
def _make(package: str, stamp: int, settings: str, outfit: str) -> Armor:
    from .core.package import read_character

    from . import wardrobe as WD

    s = json.loads(settings)
    worn = WD.make(package, json.loads(outfit)) if json.loads(outfit) else None
    f = Form(package, worn, s["over"])
    plates = build(f, s)
    ch = read_character(package)
    k = f.k
    hidden = _covered(plates, np.asarray(ch.body.points, float), k)
    bare = [p for p in plates if not p.group.endswith((" thigh", " knee", " shin"))]  # a skirt hangs over these (``dressed``)
    pressed = _pressed(plates, f, worn) if worn is not None else []
    under = [_press(p.points, p.tris, d) for p, d in zip(worn.pieces, pressed, strict=True)] if worn is not None else []
    worn_hidden = [_covered(plates if p.loose is None else bare, x, k) for p, x in zip(worn.pieces, under, strict=True)] if worn is not None else []
    axes = {}
    for side in "lr":
        d = unit(f.j_at(f"{side}_wrist") - f.j_at(f"{side}_lowarm"))
        axes[f"{side}_lowarm~"] = (f"{side}_uparm", f"{side}_lowarm", d)
    skins = []
    groups = {p.group for p in plates}
    b = f.b
    for side, sign in (("l", 1.0), ("r", -1.0)):
        if f"{side} thigh" not in groups or f"{side} knee" not in groups:
            on = (b.side == sign) & (b.arm < 0.2) & (b.down_leg > 0.12) & (b.down_leg < 1.0)
            pick = np.flatnonzero(on)[::6]
            skins.append(Obstacle(f"{side} leg skin", b.skin[pick] + f.over * b.skin_normal[pick], b.skin_normal[pick], joint=f"{side}_upleg"))
    return Armor(s, plates, list(ch.skeleton.joints), np.asarray(ch.skeleton.bind, float), axes, skins, hidden, worn_hidden, pressed, k)


def colliders(character, times) -> tuple[np.ndarray, np.ndarray]:
    """What cloth worn over the armor rests on: the plates' outside at every one of ``times`` (seconds), as (points (K, N, 3)
    in the world, triangles (T, 3)). The same points at every time; empty when the character wears no armor."""
    from .core.skinning import world_from_spec

    from ..solvers.character import load_character, root_at, root_matrix, worn_pose_at

    a = make(character.package, character.armor, character.outfit) if character.armor else None
    if a is None:
        return np.zeros((len(times), 0, 3)), np.zeros((0, 3), np.int64)
    ch = load_character(character)
    out, tris = [], np.zeros((0, 3), int)
    for t in times:
        world = world_from_spec(ch, worn_pose_at(character, float(t)))
        root = root_at(character, float(t))
        if root is not None:
            world = np.einsum("ab,jbc->jac", root_matrix(root), world)
        x, tris = a.outer(a.frames(world), character.position)
        out.append(x)
    return np.stack(out), tris
