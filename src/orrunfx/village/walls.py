# SPDX-License-Identifier: GPL-3.0-or-later
"""Walls of a building: a closed core of mortar and plaster that no light gets through, and the skin people see (rubble, squared stone,
brick, timber frame, planks, logs, mud, panels). A wall may end at any height along its length, so gables and ruins are the same thing."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import parts as S
from .kit import OAK_IN, OAK_OUT, STONES, Kit, frame, plate, rot, unit

HONEY = np.array([[0.47, 0.365, 0.205], [0.43, 0.345, 0.225], [0.40, 0.345, 0.25], [0.52, 0.42, 0.265], [0.36, 0.30, 0.205], [0.42, 0.285, 0.15], [0.33, 0.30, 0.25]])
SHARE = np.array([0.24, 0.22, 0.18, 0.12, 0.10, 0.06, 0.08])
THICK = {"rubble": 0.50, "ashlar": 0.60, "brick": 0.36, "frame": 0.20, "plank": 0.16, "log": 0.26, "mud": 0.48, "panel": 0.18}


@dataclass
class Hole:
    """An opening in a wall: metres along it and up from the building's floor."""

    a: float
    b: float
    lo: float
    hi: float
    kind: str = "window"  # window, door, gap
    arch: float = 0.0  # how much higher its middle is than its sides
    name: str = ""

    def top(self, u):
        if not self.arch:
            return np.full(np.shape(u), self.hi, float)
        x = np.clip((np.asarray(u, float) - 0.5 * (self.a + self.b)) / (0.5 * (self.b - self.a)), -1, 1)
        return self.hi - self.arch + self.arch * np.sqrt(np.maximum(0.0, 1 - x * x)) ** 0.8


@dataclass
class Wall:
    """One straight wall. You walk along it with its outside on your right."""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    z0: float
    z1: float  # its top where nothing says otherwise
    kind: str = "rubble"
    thick: float = 0.5
    holes: list[Hole] = field(default_factory=list)
    top: Callable | None = None  # (metres along) -> how high the outside is (gables, broken walls)
    slope: float = 0.0  # how much higher the inside is than the outside for each metre of thickness (under a roof)
    corner: tuple = (0, 0)  # which courses' end stones are its own (0 even, 1 odd, None: no corner)
    tone: tuple = (1.0, 1.0, 1.0)
    plaster: tuple = (0.60, 0.53, 0.41)
    moss: float = 0.5
    foot: float = 0.12  # how far it goes into the ground
    inset: float = 0.05  # its core's ends lie this far in, where another wall covers them
    ragged: bool = False  # its top is broken
    bend: float = 0.0  # under a hipped roof: how far the next wall turns, radians
    soot: tuple | None = None  # (metres along, height) of a fire at its foot, inside
    member: int = -1

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def u(self) -> np.ndarray:
        return unit((self.end[0] - self.start[0], self.end[1] - self.start[1], 0.0))

    @property
    def out(self) -> np.ndarray:
        u = self.u
        return np.array([u[1], -u[0], 0.0])

    def high(self, u) -> np.ndarray:
        u = np.asarray(u, float)
        return np.minimum(self.top(u), 1e3) if self.top is not None else np.full(u.shape, self.z1)

    def at(self, u, z, deep=0.0) -> np.ndarray:
        """A place on it: metres along, up, and in from its outside."""
        return np.array([self.start[0], self.start[1], 0.0]) + self.u * u + np.array([0, 0, z]) - self.out * deep


# -- the core --------------------------------------------------------------------------------------------------------------------
def _lattice(lo, hi, cell, edges):
    n = max(2, int(math.ceil((hi - lo) / cell)) + 1)
    s = np.linspace(lo, hi, n)
    step = (hi - lo) / (n - 1)
    extra = [e for e in edges if lo + 1e-6 < e < hi - 1e-6]
    taken = set()
    more = []
    for e in sorted(extra):
        k = int(np.argmin(np.abs(s - e)))
        if k in taken or k in (0, n - 1) or abs(s[k] - e) > 0.75 * step:
            more.append(e)
        else:
            s[k] = e
            taken.add(k)
    return np.unique(np.concatenate([s, more])) if more else s


def core(k: Kit, w: Wall, d0: float, d1: float, looks: tuple[str, str, str], tones, wide=0.0, splay=0.0, rough=(0.006, 0.010), low=None, high=None, cell=None, ends=None) -> None:
    """The closed body of a wall from ``d0`` to ``d1`` metres in from its outside. ``looks``: outside, inside, edges. ``wide``: its holes
    are this much larger than the openings; ``splay``: and larger still on the inside."""
    e = cell or k.cell
    L = w.length
    i0, i1 = ends if ends is not None else (w.inset, w.inset)
    z0 = w.z0 - (w.foot if low is None else 0.0) if low is None else low
    hs = [h for h in w.holes if h.hi > z0]
    us = _lattice(i0, L - i1, e, [x for h in hs for x in (h.a - wide, h.b + wide)])
    ho = w.high(us) if high is None else np.minimum(w.high(us), high)
    room = np.full(us.shape, d1)
    if w.bend:  # near a corner the next slope is the lower one
        room = np.clip(np.minimum(np.minimum(us, L - us) * math.sin(w.bend) + d1 * math.cos(w.bend), d1), 0.0, None)
    hi_ = ho + w.slope * room if not w.ragged else ho
    ho = ho + w.slope * d0 if not w.ragged else ho
    zmax = float(max(ho.max(), hi_.max()))
    if zmax - z0 < 0.02:
        return
    vs = _lattice(z0, zmax, e, [x for h in hs for x in (h.lo - (wide if h.kind != "door" else 0.0), h.hi + wide)])
    U, V = np.meshgrid(us, vs, indexing="ij")
    keep = 0.5 * (V[:-1, :-1] + V[1:, :-1]) < np.maximum(np.maximum(ho[:-1], ho[1:]), np.maximum(hi_[:-1], hi_[1:]))[:, None] - 1e-6
    cu, cv = 0.5 * (us[:-1] + us[1:]), 0.5 * (vs[:-1] + vs[1:])
    Vo, Vi, Ui = np.minimum(V, ho[:, None]), np.minimum(V, hi_[:, None]), U.copy()
    for h in hs:
        a, b, lo, hi = h.a - wide, h.b + wide, h.lo - (wide if h.kind != "door" else 0.0), h.hi + wide
        if h.kind == "door" and h.lo <= w.z0 + 0.01:
            lo = z0 - 1.0
        inside = (cu > a) & (cu < b)
        arch = h.top(us) + wide
        if h.arch:  # the points nearest to the arch move onto it
            for i in np.flatnonzero((us >= a - 1e-9) & (us <= b + 1e-9)):
                j = int(np.argmin(np.abs(vs - arch[i])))
                Vo[i, j] = Vi[i, j] = min(arch[i], ho[i])
            crown = h.top(cu) + wide
            keep &= ~(inside[:, None] & (cv[None] > lo) & (cv[None] < crown[:, None]))
        else:
            keep &= ~(inside[:, None] & (cv[None] > lo) & (cv[None] < hi))
        if splay and h.kind != "gap":
            m, half = 0.5 * (a + b), 0.5 * (b - a)
            x = (us - m) / half
            g = np.where(np.abs(x) <= 1, x, np.sign(x) * np.clip(1 - (np.abs(us - m) - half) / (4 * splay), 0, 1))
            up = np.clip(1 - np.maximum(np.maximum(lo - V, V - hi), 0) / 0.35, 0, 1)
            Ui = Ui + splay * g[:, None] * up
            Ui = np.clip(Ui, us[0], us[-1])
    base = np.array([w.start[0], w.start[1], 0.0])
    out, along = w.out, w.u
    place = lambda A, Z, d: base + A[..., None] * along + Z[..., None] * np.array([0, 0, 1.0]) - d[..., None] * out  # noqa: E731
    flat_o, flat_i = np.stack([U, Vo, np.full_like(U, _key(w.name))], -1).reshape(-1, 3), np.stack([Ui, Vi, np.full_like(U, _key(w.name) + 3)], -1).reshape(-1, 3)
    move = lambda q, r, f: (r * (S.noise(q, f, 3, 5) + 0.25 * S.noise(q, 5 * f, 2, 8))).reshape(U.shape) if r else np.zeros(U.shape)  # noqa: E731
    top = place(U, Vo, d0 - np.clip(move(flat_o, rough[0], 3.0), -d0, 0.03))
    bot = place(Ui, Vi, d1 + np.clip(move(flat_i, rough[1], 2.0), -0.03, 0.03))
    got = plate(top, bot, keep, 3 if d1 - d0 > 0.15 else 1)
    if got is None:
        return
    (P0, T0), (P1, T1), (P2, T2) = got
    k.sheet(looks[0], P0, T0, tones[0])
    more = {}
    if looks[1] == "lime_in":
        s = np.zeros(len(P1))
        if w.soot is not None:
            au, az = Ui.reshape(-1) - w.soot[0], Vi.reshape(-1) - w.soot[1]
            s = np.exp(-((au / (0.24 + 0.22 * np.maximum(az, 0))) ** 2)) * np.clip((3.4 - az) / 2.6, 0, 1) * (az > -0.05)
        more["soot"] = s
    k.sheet(looks[1], P1, T1, tones[1], **more)
    k.sheet(looks[2], P2, T2, tones[2], weld=True)


def behind(w: Wall) -> Wall:
    """The inner face of a wall between square corners, as a wall seen from the room."""
    t, L = w.thick, w.length
    a, b = w.at(L - t, 0.0, t + 0.012), w.at(t, 0.0, t + 0.012)
    holes = [replace(h, a=L - t - h.b - 0.08, b=L - t - h.a + 0.08) for h in w.holes]
    return replace(w, name=f"{w.name} inside", start=(a[0], a[1]), end=(b[0], b[1]), holes=holes, top=lambda u: w.high(L - t - np.asarray(u, float)), corner=(None, None), foot=0.0, soot=None)


def _key(name) -> float:
    return (sum(ord(c) * (i + 3) for i, c in enumerate(str(name))) % 97) * 0.731


# -- skins -----------------------------------------------------------------------------------------------------------------------
def spans_under(w: Wall, lo: float, hi: float, step=0.02) -> list[tuple[float, float]]:
    """Where along a wall a course from ``lo`` to ``hi`` is still under its top."""
    L = w.length
    if w.top is None:
        return [(0.0, L)] if w.z1 > 0.5 * (lo + hi) else []
    u = np.arange(0.5 * step, L, step)
    ok = w.high(u) > (hi - 0.35 * (hi - lo) if not w.ragged else hi - 0.01)
    e = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(int)))
    return [(float(max(0.0, a * step)), float(min(L, b * step))) for a, b in zip(e[::2], e[1::2], strict=True) if (b - a) * step > 0.08]


def less(spans, blocks, least=0.045):
    """Spans without the blocked stretches."""
    for a, b in blocks:
        spans = [s for x, y in spans for s in ((x, min(y, a)), (max(x, b), y)) if s[1] - s[0] > least]
    return spans


def courses(rng, top, first=-0.12, low=(0.085, 0.155), foot=(0.13, 0.19)):
    z = [first]
    while z[-1] < top - 0.05:
        z.append(z[-1] + rng.uniform(*(foot if z[-1] < 0.25 else low)))
    z = np.array(z)
    return first + (z - first) * (top - first) / (z[-1] - first)


def stone_tone(rng):
    return HONEY[rng.choice(len(HONEY), p=SHARE)] * rng.uniform(0.80, 1.22) * rng.uniform(0.96, 1.04, 3)


FLIPS = [np.eye(3), rot(1, np.pi), rot(2, np.pi), rot(0, np.pi)]


def rubble(k: Kit, w: Wall, even=False) -> None:
    """Rubble brought to rough courses with larger corner stones, or (``even``) squared blocks in level ones."""
    rng = k.rng
    u, out = w.u, w.out
    base = np.array([w.start[0], w.start[1], 0.0])
    turn = np.column_stack([u, -out, [0, 0, 1.0]])
    length = w.length
    top = max(w.z1, float(w.high(np.linspace(0, length, 60)).max()) if w.top is not None else w.z1)
    z = courses(rng, top, w.z0 - w.foot, (0.24, 0.32), (0.30, 0.36)) if even else courses(rng, top, w.z0 - w.foot)
    tint = np.asarray(w.tone)
    taken: list = []

    def put(a, b, lo, hi, quoin=False):
        gap = rng.uniform(0.003, 0.010) if not even else 0.006
        wd, h = b - a - gap, hi - lo - gap
        if wd < 0.03 or h < 0.02:
            return
        if even:
            n, (sx, sy, sz, many) = "block", (0.60, 0.26, 0.30, 3)
        else:
            r = wd / h
            n = "quoin" if quoin else "thin" if h < 0.075 else "wide" if r > 2.05 else "mid" if r > 1.35 else "small"
            sx, sy, sz, many = STONES[n]
            n = "stone_" + n
        a1, a2, a3 = rng.normal(0, 0.012), rng.normal(0, 0.018), rng.normal(0, 0.03)
        s = 0.25 if even else 1.0
        tilt = np.array([[1, -a2 * s, a1 * s], [a2 * s, 1, -a3 * s], [-a1 * s, a3 * s, 1]])
        deep = sy * (1.0 if quoin or even else rng.uniform(0.9, 1.05))
        c = base + u * (0.5 * (a + b)) + np.array([0, 0, 0.5 * (lo + hi)]) - out * (0.5 * deep - rng.normal(0.009, 0.004 * s))
        k.add(f"{n}{rng.integers(many)}", c, turn @ tilt @ FLIPS[rng.integers(4)], (wd / sx, deep / sy, h / sz), stone_tone(rng) * tint * (1.05 if quoin else 1), rng.uniform(0, 0.55) ** 1.5 * 2 * w.moss, (wd, deep, h))

    for i in range(len(z) - 1):
        lo, hi = z[i], z[i + 1]
        block = [(a, b) for a, b, j in taken if j == i]
        for h in w.holes:
            if h.arch and hi > h.hi - h.arch:
                x = np.linspace(h.a, h.b, 41)
                x = x[h.top(x) + 0.17 > lo + 0.3 * (hi - lo)]
                if len(x) and hi > h.lo:
                    block.append((x[0] - 0.12, x[-1] + 0.12))
            elif min(hi, h.hi) - max(lo, h.lo) > 0.35 * (hi - lo):
                block.append((h.a, h.b))
            if h.kind == "gap":
                continue
            if not h.arch and min(hi, h.hi + 0.17) - max(lo, h.hi - 0.01) > 0.35 * (hi - lo):  # its lintel
                block.append((h.a - 0.16, h.b + 0.16))
            if h.kind == "window" and min(hi, h.lo) - max(lo, h.lo - 0.085) > 0.35 * (hi - lo):  # its sill
                block.append((h.a - 0.07, h.b + 0.07))
        whole = spans_under(w, lo, hi)
        if not whole:
            continue
        ends = []
        for e, c in enumerate(w.corner):
            if c is None or (whole[0][0] > 0.3 if e == 0 else whole[-1][1] < length - 0.3):
                continue
            deep = 0.25 if even else 0.235
            big = rng.uniform(0.34, 0.50)
            if i % 2 == c:
                a, b = (0.0, big) if e == 0 else (length - big, length)
                if any(x < b and y > a for x, y in block):
                    a, b = (0.0, min([big, *[x for x, y in block if y > 0]])) if e == 0 else (max([length - big, *[y for x, y in block if x < length]]), length)
                put(a, b, lo, hi, True)
            else:
                a, b = (0.0, deep) if e == 0 else (length - deep, length)
            ends.append((a, b))
        for a, b in less(whole, block + ends):
            while b - a > 1e-6:
                wd = float(np.clip(rng.lognormal(math.log((2.0 if even else 1.85) * (hi - lo)), 0.18 if even else 0.42), 0.30 if even else 0.09, 0.80 if even else 0.46))
                if b - a - wd < (0.2 if even else 0.10):
                    wd = b - a if b - a < (0.9 if even else 0.48) else 0.5 * (b - a)
                r = rng.random()
                nxt = z[i + 2] if i + 2 < len(z) else None
                if not even and r < 0.09 and nxt is not None and nxt - lo < 0.27 and wd < 0.40 and 0.52 < a and a + wd < length - 0.52 and not w.ragged and (w.top is None or nxt < w.z1) and not any(
                    a - 0.2 < h.b and a + wd > h.a - 0.2 and nxt > h.lo - 0.1 and lo < h.hi + h.arch + 0.2 for h in w.holes):  # fmt: skip
                    put(a, a + wd, lo, nxt)  # one tall stone through two courses
                    taken.append((a, a + wd, i + 1))
                elif not even and r < 0.30 and hi - lo > 0.105 and wd > 0.15:  # two thin ones, one on the other
                    m = lo + (hi - lo) * rng.uniform(0.42, 0.58)
                    put(a, a + wd, lo, m)
                    put(a, a + wd, m, hi)
                else:
                    put(a, a + wd, lo, hi)
                a += wd
    for h in w.holes:
        if h.arch:
            ring(k, w, h, "stone")


def ring(k: Kit, w: Wall, h: Hole, of="stone") -> None:
    """The wedge stones of an arch."""
    rng = k.rng
    half, m = 0.5 * (h.b - h.a), 0.5 * (h.a + h.b)
    t = np.linspace(-1, 1, 200)
    x = m + half * np.sin(t * np.pi / 2)
    y = h.top(x)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    wide = 0.075 if of == "brick" else 0.17
    n = max(5, int(s[-1] / wide) | 1)
    if w.top is not None and (w.high(x) < y + 0.05).any():  # an arch with a gap in it does not stand
        return
    for i in range(n):
        a = (i + 0.5) / n * s[-1]
        q = np.array([np.interp(a, s, x), np.interp(a, s, y)])
        d = np.array([np.interp(a + 0.02, s, x) - np.interp(a - 0.02, s, x), np.interp(a + 0.02, s, y) - np.interp(a - 0.02, s, y)])
        d = d / max(np.hypot(*d), 1e-9)
        nrm = np.array([-d[1], d[0]])
        high = 0.24 if of == "brick" else 0.19 * rng.uniform(0.92, 1.12)
        c = w.at(*(q + nrm * high * 0.5), 0.115)
        X = w.u * d[0] + np.array([0, 0, d[1]])
        Z = w.u * nrm[0] + np.array([0, 0, nrm[1]])
        size = (s[-1] / n + 0.004, 0.25, high)
        if of == "brick":
            k.add(f"brick{rng.integers(4)}", c, np.column_stack([X, np.cross(Z, X), Z]) @ rot(1, np.pi / 2), (high / 0.235, 0.25 / 0.112, size[0] / 0.066), brick_tone(rng) * np.asarray(w.tone), 0.1, (high, 0.25, size[0]))
        else:
            k.add(f"stone_mid{rng.integers(4)}", c, np.column_stack([X, np.cross(Z, X), Z]), (size[0] / 0.21, size[1] / 0.20, high / 0.125), stone_tone(rng) * np.asarray(w.tone) * 1.05, 0.1, size)


def brick_tone(rng):
    return np.array([0.34, 0.135, 0.075]) * rng.uniform(0.70, 1.25) * rng.uniform(0.93, 1.07, 3)


def brick(k: Kit, w: Wall) -> None:
    """Bricks laid long and short by turns."""
    rng = k.rng
    turn = np.column_stack([w.u, -w.out, [0, 0, 1.0]])
    top = float(w.high(np.linspace(0, w.length, 60)).max())
    n = max(1, round((top - w.z0 + w.foot) / 0.078))
    z = np.linspace(w.z0 - w.foot, top, n + 1)
    for i in range(n):
        lo, hi = z[i], z[i + 1]
        block = []
        for h in w.holes:
            x = np.linspace(h.a, h.b, 41)
            up = h.top(x) + (0.24 if h.arch else 0.0)
            on = x[(up > 0.5 * (lo + hi)) & (0.5 * (lo + hi) > h.lo)]
            if len(on):
                block.append((on[0] - 1e-3 - (0.1 if h.arch and lo > h.hi - h.arch else 0), on[-1] + 1e-3 + (0.1 if h.arch and lo > h.hi - h.arch else 0)))
            if not h.arch and h.kind != "gap" and h.hi - 0.01 < 0.5 * (lo + hi) < h.hi + 0.16:
                block.append((h.a - 0.16, h.b + 0.16))
        short = i % 2
        size = 0.245 if not short else 0.1225
        for a, b in less(spans_under(w, lo, hi), block, 0.03):
            x = a
            while x < b - 0.02:
                e = min(b, (math.floor(x / size + 1e-6) + 1) * size)
                if b - e < 0.05:
                    e = b
                L = e - x - 0.009
                if L > 0.02:
                    c = w.at(0.5 * (x + e), 0.5 * (lo + hi), 0.056 - rng.normal(0.007, 0.0015))
                    k.add(f"brick{rng.integers(4)}", c, turn @ FLIPS[rng.integers(4)], (L / 0.235, 1.0, (hi - lo - 0.010) / 0.066), brick_tone(rng) * np.asarray(w.tone), 0.4 * rng.random() * w.moss, (L, 0.112, 0.066))
                x = e
    for h in w.holes:
        if h.arch:
            ring(k, w, h, "brick")


def timber(k: Kit, w: Wall, pattern="square", oak=OAK_OUT, sill=True, post=0.17) -> None:
    """The timber frame of a wall: sill, posts, rails, studs, braces and pegs, set round its openings. ``pattern``: square, close, braced, arched."""
    rng = k.rng
    L = w.length
    d = 0.5 * post - 0.005
    out = w.out
    lo, hi = w.z0 + 0.09, w.z1 - 0.10
    flat = w.top is None
    B = lambda a, b, wide, high=None, up=(0, 0, 1), deep=d: k.beam(w.at(*a, deep), w.at(*b, deep), post, high or wide, up, oak)  # noqa: E731
    H = lambda u: float(w.high(np.array([u]))[0]) - 0.06  # noqa: E731
    if w.ragged and not flat and H(0.5 * L) < lo + 0.3 and H(0.1) < lo + 0.3 and H(L - 0.1) < lo + 0.3:
        return
    if sill:
        for a, b in less([(0.0, L)], [(h.a, h.b) for h in w.holes if h.kind == "door" and h.lo < w.z0 + 0.1]):
            B((a, lo - 0.01), (b, lo - 0.01), post, 0.20)
    if flat:
        B((0.0, hi), (L, hi), post, 0.20)
    step = {"square": 0.95, "close": 0.42, "braced": 1.25, "arched": 1.25}[pattern]
    need = sorted({round(x, 3) for h in w.holes for x in (h.a - 0.05, h.b + 0.05)})
    posts = [0.09, L - 0.09, *[x for x in need if 0.25 < x < L - 0.25]]
    ends = sorted(posts)
    for a, b in zip(ends[:-1], ends[1:], strict=True):
        if any(h.a - 0.01 < 0.5 * (a + b) < h.b + 0.01 for h in w.holes) and b - a < 2.6:
            continue
        n = max(1, round((b - a) / step))
        posts += [a + (b - a) * j / n for j in range(1, n)]
    posts = sorted(posts)
    face = out * 0.006
    rail = lo + 0.52 * (hi - lo)
    for x in posts:
        main = x in ends[:1] + ends[-1:] or x in need
        cuts = [(h.lo - 0.05, h.hi + 0.05) for h in w.holes if h.a - 0.02 < x < h.b + 0.02]
        top = min(hi, H(x)) if flat else H(x)
        for a, b in less([(lo, top)], cuts, 0.12):
            wide = post if main else 0.13 if pattern != "close" else 0.12
            k.beam(w.at(x, a, d), w.at(x, b, d), wide, post - (0 if main else 0.01), out, oak)
        if main and top > lo + 0.5 and k.cell < 0.3:
            k.pegs(w.at(x, lo, 0) + face, w.u, out)
            if flat:
                k.pegs(w.at(x, hi, 0) + face, w.u, out)
    for h in w.holes:  # heads and sills between the posts
        if h.hi < hi - 0.12 and H(0.5 * (h.a + h.b)) > h.hi:
            B((h.a - 0.05, h.hi + 0.07), (h.b + 0.05, h.hi + 0.07), 0.14, 0.14)
        if h.kind == "window" and h.lo > lo + 0.2:
            B((h.a - 0.05, h.lo - 0.06), (h.b + 0.05, h.lo - 0.06), 0.13, 0.12)
    if pattern == "close":
        return
    for i, (a, b) in enumerate(zip(posts[:-1], posts[1:], strict=True)):
        mid = 0.5 * (a + b)
        if b - a < 0.35 or any(h.a - 0.06 < mid < h.b + 0.06 and h.lo < rail + 0.1 and h.hi > lo for h in w.holes) or min(H(a), H(b)) < rail + 0.15:
            continue
        B((a, rail), (b, rail), 0.13, 0.14)
        if pattern in ("braced", "arched") or i in (0, len(posts) - 2):
            s = 1 if mid < L / 2 else -1
            p, q = (a + 0.05, b - 0.05) if s > 0 else (b - 0.05, a + 0.05)
            zz = (lo + 0.08, rail - 0.06)
            A, C = w.at(p, zz[1], d - 0.012), w.at(q, zz[0], d - 0.012)
            if pattern == "arched":
                x_ = unit(C - A)
                up = unit(np.cross(out, x_))
                up = up if up[2] > 0 else -up
                n = float(np.linalg.norm(C - A))
                k.add(f"brace{i % 2}", 0.5 * (A + C) - up * 0.03, frame(x_, np.cross(up, x_)), (n, 0.9, 0.95), oak * rng.uniform(0.85, 1.15), 0.02, (n, 1, 1))
            else:
                k.beam(A, C, 0.11, 0.12, out, oak)


def planks(k: Kit, w: Wall, upright=True, oak=OAK_OUT) -> None:
    """Boards, upright with their joints covered, or lying and lapped."""
    rng = k.rng
    out = w.out
    if upright:
        x, n = 0.0, 0
        while x < w.length - 0.02:
            wd = min(rng.uniform(0.17, 0.25), w.length - x)
            if w.length - x - wd < 0.06:
                wd = w.length - x
            c = x + wd / 2
            top = float(min(w.high(np.array([x + 0.01]))[0], w.high(np.array([x + wd - 0.01]))[0], w.high(np.array([c]))[0]))
            for a, b in less([(w.z0 - 0.06, top)], [(h.lo, float(h.top(np.array([c]))[0])) for h in w.holes if h.a - 0.02 < c < h.b + 0.02 or min(x + wd, h.b) - max(x, h.a) > 0.3 * wd], 0.05):
                k.plank(w.at(c, 0.5 * (a + b), 0.018 + 0.004 * (n % 2)), (0, 0, 1), out, (b - a, wd - 0.004, 0.028), oak, 0.12 * w.moss)
            x += wd
            n += 1
        return
    z = w.z0 - 0.05
    while z < float(w.high(np.linspace(0, w.length, 40)).max()):
        h_ = rng.uniform(0.17, 0.22)
        block = [(h.a, h.b) for h in w.holes if min(z + h_, h.hi) - max(z, h.lo) > 0.3 * h_]
        for a, b in less(spans_under(w, z, z + h_), block):
            n = max(1, math.ceil((b - a) / 3.6))
            for j in range(n):
                p, q = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
                k.plank(w.at(0.5 * (p + q), z + h_ / 2, 0.010), w.u, out + np.array([0, 0, -0.10]), (q - p - 0.003, h_ + 0.03, 0.024), oak, 0.12 * w.moss)
        z += h_


def logs(k: Kit, w: Wall, oak=OAK_OUT) -> None:
    """Whole logs, one on another, their ends crossing at the corners."""
    rng = k.rng
    r = 0.12
    odd = 0.5 if w.corner[0] else 0.0
    top = float(w.high(np.linspace(0, w.length, 40)).max())
    i = 0
    while True:
        z = w.z0 + r * (2 * i * 0.94 + 0.7) + r * odd
        if z > top + 0.05:
            break
        block = [(h.a, h.b) for h in w.holes if min(z + r, h.hi) - max(z - r, h.lo) > 0.5 * r]
        for a, b in less(spans_under(w, z - r, z + r * 0.6), block):
            a_, b_ = (a - 0.22 if a < 0.02 and w.corner[0] is not None else a), (b + 0.22 if b > w.length - 0.02 and w.corner[1] is not None else b)
            t = 2 * r * rng.uniform(0.96, 1.06)
            k.beam(w.at(a_, z, 0.13), w.at(b_, z, 0.13), t, t, tone=oak, moss=0.1)
        i += 1


def panels(k: Kit, w: Wall, tone=(0.62, 0.60, 0.55)) -> None:
    """Prefabricated panels in a metal frame with a skirt and bolts."""
    rng = k.rng
    L = w.length
    n = max(1, round(L / 1.2))
    turn = np.column_stack([w.u, w.out, [0, 0, 1.0]])
    top = float(w.high(np.array([0.5 * L]))[0])
    for j in range(n):
        a, b = L * j / n, L * (j + 1) / n
        cuts = [(h.lo, h.hi) for h in w.holes if min(b, h.b) - max(a, h.a) > 0.02]
        edge = [x for h in w.holes for x in (h.a, h.b) if a + 0.02 < x < b - 0.02]
        xs = [a, *sorted(edge), b]
        for p, q in zip(xs[:-1], xs[1:], strict=True):
            m = 0.5 * (p + q)
            hs = [c for c, h in zip(cuts, [h for h in w.holes if min(b, h.b) - max(a, h.a) > 0.02], strict=True) if h.a < m < h.b]
            for lo, hi in less([(w.z0 + 0.12, min(top, w.z1) - 0.06)], hs, 0.06):
                k.block("panel", w.at(m, 0.5 * (lo + hi), 0.02), (q - p - (0.02 if len(xs) == 2 else 0.012), 0.05, hi - lo - 0.012), turn, np.asarray(tone) * rng.uniform(0.93, 1.05), 0.0)
        k.block("panel", w.at(a, 0.5 * (w.z0 + w.z1), 0.0), (0.07, 0.07, w.z1 - w.z0), turn, (0.20, 0.21, 0.22))
    for z in (w.z0 + 0.06, w.z1 - 0.03):
        for a, b in less([(0.0, L)], [(h.a, h.b) for h in w.holes if h.lo < z < h.hi]):
            k.block("panel", w.at(0.5 * (a + b), z, -0.01), (b - a, 0.09, 0.12), turn, (0.20, 0.21, 0.22))


# -- a whole wall ----------------------------------------------------------------------------------------------------------------
def make(k: Kit, w: Wall, pattern="square", oak=OAK_OUT, wash=(0.62, 0.55, 0.42), mortar=(0.50, 0.435, 0.32), inside="lime_in", paint=(0.62, 0.60, 0.55), skin=True) -> None:
    """A wall, its core and its skin. ``skin`` False: the core alone, for buildings nobody goes near."""
    lime, wash, mortar = (*w.plaster, 0.0), (*wash, w.moss * 0.6), (*mortar, 0.0)
    kind, t = w.kind, w.thick
    if not skin:
        tone = tuple(HONEY.mean(0) * np.asarray(w.tone)) if kind in ("rubble", "ashlar") else (0.30, 0.13, 0.08) if kind == "brick" else tuple(oak) if kind in ("plank", "log") else paint if kind == "panel" else wash[:3]
        look = {"mud": "earth", "frame": "lime_out", "panel": "paint"}.get(kind, "mortar")
        core(k, w, 0.0, t, (look, inside, look), ((*tone, 0.0), lime, (*tone, 0.0)), 0.0, 0.0, (0.0, 0.0), ends=(0.0, 0.0))
        if kind == "frame":
            timber(k, w, "braced" if pattern == "close" else pattern, oak)
        return
    if kind in ("rubble", "ashlar"):
        core(k, w, 0.012, t, ("mortar", inside, "lime_in"), (mortar, lime, lime), 0.02, 0.08)
        rubble(k, w, kind == "ashlar")
        for h in w.holes:
            if h.kind == "window" and w.high(np.array([0.5 * (h.a + h.b)]))[0] > h.lo:
                L = h.b - h.a + 0.13
                k.add("stone_quoin0", w.at(0.5 * (h.a + h.b), h.lo - 0.045, 0.09), np.column_stack([w.u, -w.out, [0, 0, 1.0]]) @ rot(0, 0.06), (L / 0.44, 0.30 / 0.24, 0.085 / 0.15), np.array([0.42, 0.36, 0.25]) * np.asarray(w.tone), 0.35, (L, 0.3, 0.085))
    elif kind == "brick":
        core(k, w, 0.010, t, ("mortar", inside, "lime_in"), ((0.42, 0.37, 0.30, 0.0), lime, lime), 0.012, 0.06, (0.001, 0.006))
        brick(k, w)
        for h in w.holes:
            if h.kind == "window":
                k.add("stone_quoin0", w.at(0.5 * (h.a + h.b), h.lo - 0.03, 0.05), np.column_stack([w.u, -w.out, [0, 0, 1.0]]) @ rot(0, 0.08), ((h.b - h.a + 0.1) / 0.44, 0.2 / 0.24, 0.07 / 0.15), (0.42, 0.36, 0.25), 0.2, (h.b - h.a, 0.2, 0.07))
    elif kind == "frame":
        core(k, w, 0.040, t, ("lime_out", inside, "lime_in"), (wash, lime, lime), 0.0, 0.0, (0.007, 0.007))
        timber(k, w, pattern, oak)
    elif kind == "plank":
        core(k, w, 0.030, t, ("board", inside if inside != "lime_in" else "board", "board"), ((*oak, 0.0), (*OAK_IN * 1.3, 0.0), (*OAK_IN, 0.0)), 0.0, 0.0, (0.0, 0.0), cell=max(k.cell, 0.10))
        planks(k, w, w.corner is not None and pattern != "lying", oak)
    elif kind == "log":
        core(k, w, 0.10, 0.20, ("mortar", "mortar", "mortar"), ((0.16, 0.13, 0.09, 0.0),) * 3, 0.0, 0.0, (0.0, 0.0), cell=max(k.cell, 0.08))
        logs(k, w, oak)
    elif kind == "mud":
        core(k, w, 0.030, t, ("earth", "earth" if inside == "lime_in" else inside, "earth"), (wash, (*w.plaster, 0.0), wash), 0.0, 0.05, (0.026, 0.012), ends=(0.0, 0.0))
    elif kind == "panel":
        core(k, w, 0.030, t, ("paint", "paint", "paint"), ((*paint, 0.0), (0.66, 0.65, 0.62, 0.0), (0.2, 0.2, 0.2, 0.0)), 0.0, 0.0, (0.0, 0.0), cell=max(k.cell, 0.3), ends=(0.0, 0.0))
        panels(k, w, paint)
