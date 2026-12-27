# SPDX-License-Identifier: GPL-3.0-or-later
"""Swords and shields as solid meshes in the armor's metals (docs/plans/sword-and-shield.md, guide: docs/ARMOR.md "Sword and shield").

``sword`` and ``shield`` turn plain numbers into one closed solid for each part: blade, guard, grip and pommel; board, rim, emblem,
boss and straps. Both have their origin in the middle of the grip and +Z towards the thumb of the hand that holds them. A sword's
point is up +Z and its edges face +X and -X. A shield's face looks to -Y; the arm that carries it lies behind it along X, the elbow
to +X for a left arm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import plates as PL
from .plates import METAL, RIVET, STRAP, TRIM, Make, Solid, join, smooth

FIELD, SECOND, BACK, EMBLEM = range(10, 14)  # more of what a triangle is made of (plates.METAL...): the two paints, the wood, the emblem
SECTIONS = ("diamond", "flat", "lens")
GUARDS = ("straight", "lobed", "curved", "winged", "disc", "none")
POMMELS = ("wheel", "ball", "lobe", "stopper", "spike", "none")
SHAPES = ("heater", "kite", "round", "oval", "tower")
PATTERNS = ("plain", "wedge", "stripe", "band", "bend", "cross", "saltire", "chevron", "halves", "quarters")
STEEL = 7850.0  # [kg/m^3]
STEP = 0.004  # [m] between a blade's rows


@dataclass(frozen=True)
class Sword:
    """Metres, and shares from 0 to 1."""

    length: float = 0.80  # of the blade, from the guard to the point
    width: float = 0.050  # at the guard
    thickness: float = 0.0048  # at the guard
    taper: float = 0.45  # how much narrower it is before the point
    point: float = 0.20  # how much of its length the point takes
    leaf: float = 0.0  # a swelling past the middle
    curve: float = 0.0  # degrees it bends back over its length
    waves: float = 0.0
    section: str = "diamond"
    fuller: float = 0.55  # how much of the length the groove takes
    nicks: float = 0.0  # notches from blows
    guard: str = "straight"
    guard_width: float = 0.19
    guard_droop: float = 0.0  # its ends towards the point (1) or the hand (-1)
    guard_size: float = 1.0
    grip: float = 0.10  # how long
    grip_width: float = 0.030
    pommel: str = "wheel"
    pommel_size: float = 1.0
    seed: int = 1


@dataclass(frozen=True)
class Shield:
    shape: str = "heater"
    width: float = 0.56
    height: float = 0.78
    curve: float = 0.45  # how far its sides bend back round the arm
    bulge: float = 0.0  # how far the middle stands out
    thickness: float = 0.009
    rim: float = 0.020  # how wide the metal edge is; 0: none
    border: float = 0.0  # a painted border inside it
    pattern: str = "plain"
    emblem: str = "none"
    emblem_size: float = 1.0
    emblem_up: float = 0.15  # how far over the middle, as a share of the height
    boss: float = 0.0  # a metal dome in the middle: its size
    rivets: float = 1.0
    arm: str = "left"
    room: float = 0.075  # from the middle of the hand's strap to the board: what the arm and its armor need
    detail: float = 0.007


# -- helpers -----------------------------------------------------------------------------------------------------------
def loft(rows: np.ndarray, part: int) -> Solid:
    """A closed solid through rings (rows, around, 3), its two ends closed with a fan."""
    m, k = rows.shape[:2]
    p = np.concatenate([rows.reshape(-1, 3), rows[0].mean(0)[None], rows[-1].mean(0)[None]])
    j = np.arange(k)
    n = (j + 1) % k
    t = np.concatenate([PL.grid_tris(m, k, True), np.stack([np.full(k, m * k), n, j], 1),
                        np.stack([np.full(k, m * k + 1), (m - 1) * k + j, (m - 1) * k + n], 1)])  # fmt: skip
    if not _agree(t[: -2 * k], t[-2 * k :]):  # the caps go round the way the sides do
        t[-2 * k :] = t[-2 * k :, ::-1]
    return Solid(p, PL._outward(p - p.mean(0), t), np.full(len(t), part))


def _agree(a: np.ndarray, b: np.ndarray) -> bool:
    """Do two sheets that share an edge run along it in opposite ways, as one surface does?"""
    n = int(max(a.max(), b.max())) + 1
    along = lambda t: np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]) @ np.array([n, 1])  # noqa: E731
    return not np.isin(along(a), along(b)).any()


def spun(profile: list, at, axis, part: int, around: int = 28) -> Solid:
    """A profile of (radius, height) turned round ``axis`` through ``at``."""
    q = 2 * np.pi * np.arange(around) / around
    axis = np.asarray(axis, float)
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    ring = np.cos(q)[:, None] * u + np.sin(q)[:, None] * w
    return loft(np.stack([np.asarray(at, float) + r * ring + h * axis for r, h in profile]), part)


def _round(r: float, high: float, n: int = 9, flat: float = 0.0) -> list:
    """The profile of a ball ``2 r`` wide and ``2 high`` tall; ``flat`` 1 is a drum with round edges."""
    a = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 2 * n + 1)[1:-1]
    e = 1.0 - 0.75 * flat
    return [(r * np.cos(x) ** e, high * np.sign(np.sin(x)) * abs(np.sin(x)) ** (1.0 - 0.3 * flat)) for x in a]


def split(points: np.ndarray, tris: np.ndarray, parts: np.ndarray, f: np.ndarray, snap: float = 2e-4) -> tuple:
    """The mesh with its triangles cut along f = 0: (points, triangles, parts, which lie where f is over 0). It stays closed."""
    f = np.where(np.abs(f) < snap, 0.0, f)
    s = np.sign(f[tris])
    cut = (s.max(1) > 0) & (s.min(1) < 0)
    whole = tris[~cut]
    new: dict[tuple[int, int], int] = {}
    pts = [points]
    out, src = [whole], [np.flatnonzero(~cut)]

    def mid(a: int, b: int) -> int:
        if f[a] == 0:
            return a
        if f[b] == 0:
            return b
        k = (a, b) if a < b else (b, a)
        if k not in new:
            new[k] = len(points) + len(new)
            w = f[k[0]] / (f[k[0]] - f[k[1]])
            pts.append((points[k[0]] + w * (points[k[1]] - points[k[0]]))[None])
        return new[k]

    more, of = [], []
    for i in np.flatnonzero(cut):
        a, b, c = (int(x) for x in tris[i])
        sa, sb, sc = np.sign(f[[a, b, c]])
        if 0 in (sa, sb, sc):  # through one corner
            while f[a] != 0:
                a, b, c = b, c, a
            m = mid(b, c)
            got = [(a, b, m), (a, m, c)]
        else:
            while np.sign(f[b]) != np.sign(f[c]):  # a is alone on its side
                a, b, c = b, c, a
            u, v = mid(a, b), mid(a, c)
            got = [(a, u, v), (u, b, c), (u, c, v)]
        more += got
        of += [i] * len(got)
    if more:
        out.append(np.array(more))
        src.append(np.array(of))
    t, src_ = np.concatenate(out), np.concatenate(src)
    full = np.concatenate([f, np.zeros(len(new))])
    return np.concatenate(pts), t, parts[src_], full[t].sum(1) > 0


# -- the sword ---------------------------------------------------------------------------------------------------------
def _blade(s: Sword, z0: float) -> Solid:
    n = max(int(round(s.length / STEP)), 40)
    q = np.unique(np.r_[np.linspace(0.0, 1.0, n), 1.0 - s.point * np.linspace(0.0, 1.0, 30) ** 2])  # closer rows near the point
    wide = 1.0 - s.taper * q + 0.45 * s.leaf * np.exp(-(((q - 0.62) / 0.17) ** 2)) - 0.25 * s.leaf * np.exp(-(((q - 0.25) / 0.2) ** 2))
    e = np.clip((q - (1.0 - s.point)) / s.point, 0.0, 1.0)
    tip = 0.55 * np.sqrt(np.maximum(1.0 - e * e, 0.0)) + 0.45 * (1.0 - e)
    half = np.maximum(0.5 * s.width * wide * tip, 0.0005)
    thick = np.maximum(0.5 * s.thickness * (1.0 - 0.5 * q) * np.minimum(1.0, 0.25 + 0.75 * tip ** 0.5), 0.0004)
    left, right = half.copy(), half.copy()
    if s.nicks > 0:
        rng = np.random.default_rng(s.seed)
        for side in (left, right):
            for _ in range(int(round(14 * s.nicks))):
                at, deep, over = rng.uniform(0.12, 0.96), rng.uniform(0.0006, 0.0026), rng.uniform(0.0035, 0.008)
                side -= np.minimum(deep, 0.25 * side) * np.maximum(1.0 - np.abs(q - at) * s.length / over, 0.0)
    # across: the edges, the bevels and the groove each have a row of points
    u = np.array([0.0, 0.13, 0.24, 0.32, 0.40, 0.55, 0.70, 0.84, 0.95])
    high = {"diamond": 1.0 - 0.95 * u, "flat": np.minimum(1.0, 0.05 + (1.0 - u) / 0.32), "lens": 1.0 - 0.95 * u * u}[s.section]
    groove = 0.62 * np.sqrt(np.maximum(1.0 - (u / 0.32) ** 2, 0.0))
    ends = smooth((s.fuller - q) / 0.05) if s.fuller > 0 else np.zeros_like(q)
    face = high[None] - ends[:, None] * np.maximum(groove - (1.0 - np.minimum(high, 1.0)), 0.0)[None] * 0.9
    ring_u = np.r_[-1.0, -u[::-1], u[1:], 1.0]  # from one edge over the front to the other
    ring_y = np.concatenate([np.full((len(q), 1), 0.05), face[:, ::-1], face[:, 1:], np.full((len(q), 1), 0.05)], 1)
    x = np.where(ring_u[None] < 0, left[:, None], right[:, None]) * ring_u[None]
    front, back = ring_y * thick[:, None], -ring_y[:, ::-1] * thick[:, None]
    X, Y = np.concatenate([x, x[:, ::-1]], 1), np.concatenate([front, back], 1)
    X = X + (0.16 * s.waves * s.width * np.sin(2 * np.pi * 8.0 * q) * smooth((1.0 - q) / 0.15))[:, None]
    a = np.radians(s.curve) * q  # bent along a circle: +X is the edge that leads
    cx = np.r_[0.0, np.cumsum(-0.5 * (np.sin(a)[1:] + np.sin(a)[:-1]) * np.diff(q) * s.length)]
    cz = np.r_[0.0, np.cumsum(0.5 * (np.cos(a)[1:] + np.cos(a)[:-1]) * np.diff(q) * s.length)]
    return loft(np.stack([cx[:, None] + X * np.cos(a)[:, None], Y, z0 + cz[:, None] + X * np.sin(a)[:, None]], -1), METAL)


def _guard(s: Sword, z: float) -> list[Solid]:
    k = s.guard_size
    if s.guard == "none":
        return []
    if s.guard == "disc":
        return [spun([(r, h + z) for r, h in _round(0.5 * s.guard_width, 0.0035 * k, 5, 1.0)], (0, 0, 0), (0, 0, 1), TRIM, 48)]
    x = np.linspace(-1.0, 1.0, 81)
    half = 0.5 * s.guard_width
    end = np.sqrt(np.maximum(1.0 - np.maximum((np.abs(x) - 0.94) / 0.06, 0.0) ** 2, 0.0))
    r = (0.0068 - 0.0016 * np.abs(x) + 0.0045 * np.exp(-((x * half / 0.016) ** 2))) * k
    lift = s.guard_droop * 0.30 * half * x * x
    if s.guard == "lobed":
        ball = 0.0125 * k
        at = 1.0 - ball / half
        r = np.maximum(r, np.sqrt(np.maximum(ball**2 - ((np.abs(x) - at) * half) ** 2, 0.0)))
    elif s.guard == "curved":
        r = r * (1.0 + 0.35 * np.abs(x) ** 3)
        lift = lift + 0.22 * half * np.abs(x) ** 2.5
    elif s.guard == "winged":
        r = r * (1.0 + 0.9 * np.exp(-(((np.abs(x) - 0.42) / 0.16) ** 2))) * (1.0 - 0.75 * smooth((np.abs(x) - 0.5) / 0.5))
        lift = lift + half * (0.30 * np.abs(x) ** 1.6 + 0.35 * smooth((np.abs(x) - 0.6) / 0.4))
    path = np.stack([x * half, np.zeros_like(x), z + lift], 1)
    return [PL.tube(path, np.maximum(r * end, 0.0008), TRIM, 20, (0.0, 0.0, 1.0), 0.85)]


def _grip(s: Sword) -> list[Solid]:
    n = max(int(s.grip / 0.0011), 40)
    z = np.linspace(-0.5 * s.grip, 0.5 * s.grip, n)
    a = 2 * np.pi * np.arange(28) / 28
    v = z / (0.5 * s.grip)
    r = 0.5 * s.grip_width * (1.0 - 0.10 * v * v - 0.04 * v)
    turn = (z[:, None] / 0.0085 - a[None] / (2 * np.pi)) % 1.0  # a strip of leather wound round it, each turn over the last
    r2 = r[:, None] * np.sqrt(1.0 / (np.cos(a) ** 2 + (np.sin(a) / 0.78) ** 2))[None] + 0.0009 * (turn - 0.5) * smooth(np.minimum(turn, 1.0 - turn) / 0.12 + 0.3)
    out = [loft(np.stack([r2 * np.cos(a), r2 * np.sin(a), np.repeat(z[:, None], len(a), 1)], -1), STRAP)]
    for at in (-0.5 * s.grip + 0.003, 0.5 * s.grip - 0.003):
        out.append(spun([(rr * 0.5 * s.grip_width * 1.06, h + at) for rr, h in ((0.9, -0.003), (1.0, -0.002), (1.0, 0.002), (0.9, 0.003))], (0, 0, 0), (0, 0, 1), TRIM))
    return out


def _pommel(s: Sword, z: float) -> list[Solid]:
    """``z``: where the grip ends."""
    k = s.pommel_size
    if s.pommel == "none":
        return []
    if s.pommel == "wheel":
        r = 0.0235 * k
        c = (0.0, 0.0, z - 0.92 * r)
        return [spun(_round(r, 0.0105 * k, 7, 0.75), c, (0, 1, 0), TRIM, 40), spun(_round(0.45 * r, 0.0135 * k, 5, 0.8), c, (0, 1, 0), TRIM, 28)]
    if s.pommel == "ball":
        r = 0.0190 * k
        return [spun(_round(r, r), (0, 0, z - 0.94 * r), (0, 0, 1), TRIM), spun(_round(0.36 * r, 0.36 * r, 5), (0, 0, z - 2.1 * r), (0, 0, 1), TRIM, 16)]
    if s.pommel == "lobe":
        r = 0.0130 * k
        return [spun(_round(r, r, 7), (x * r, 0, z - 0.9 * r - y * r), (0, 0, 1), TRIM, 22) for x, y in ((-1.05, 0.0), (1.05, 0.0), (0.0, 0.75))]
    if s.pommel == "stopper":
        shape = ((0.55, 0.0), (0.72, 0.15), (0.95, 0.5), (1.0, 0.75), (0.92, 0.93), (0.6, 1.0), (0.2, 1.03))
        return [spun([(0.0175 * k * r, z - 0.048 * k * h + 0.001) for r, h in shape], (0, 0, 0), (0, 0, 1), TRIM)]
    shape = ((0.6, 0.0), (1.0, 0.12), (1.05, 0.2), (0.7, 0.35), (0.45, 0.5), (0.22, 0.8), (0.03, 1.0))
    return [spun([(0.0165 * k * r, z - 0.065 * k * h + 0.001) for r, h in shape], (0, 0, 0), (0, 0, 1), TRIM)]


def sword(s: Sword) -> Solid:
    top = 0.5 * s.grip
    thick = 0.0 if s.guard == "none" else 0.0045 * s.guard_size
    return join([_blade(s, top - 0.002), *_guard(s, top + thick), *_grip(s), *_pommel(s, -top)])


def weight(sol: Solid) -> tuple[float, np.ndarray]:
    """(kg, where it balances) of a sword: its metal as steel; the grip is wood and leather."""
    a, b, c = (sol.points[sol.tris[:, i]] for i in range(3))
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0 * np.where(sol.parts == STRAP, 700.0, STEEL)
    return float(v.sum()), (v[:, None] * (a + b + c) / 4.0).sum(0) / v.sum()


# -- the shield --------------------------------------------------------------------------------------------------------
def outline(s: Shield, n: int = 400) -> np.ndarray:
    """The rim's line (n, 2), round the middle of its height."""
    w, h = 0.5 * s.width, s.height
    if s.shape in ("round", "oval", "tower"):
        a = 2 * np.pi * np.arange(n) / n
        e = 0.32 if s.shape == "tower" else 1.0
        p = lambda c: np.sign(c) * np.abs(c) ** e  # noqa: E731
        return np.stack([w * p(np.cos(a)), (w if s.shape == "round" else 0.5 * h) * p(np.sin(a))], 1)
    t = np.linspace(0.0, 1.0, n // 3)
    if s.shape == "kite":
        a = np.linspace(np.pi, 0.0, n // 3)[:-1]
        arch = min(0.30 * h, w)
        top = np.stack([w * np.cos(a), arch * np.sin(a)], 1)
        side = np.stack([w * (1.0 - t**1.7), -(h - arch) * t], 1)
        up = 0.5 * h - arch
    else:  # heater: a nearly straight top with a slight peak in the middle, sides that run down and then in to the point
        x = np.linspace(-1.0, 1.0, n // 3)[:-1]
        top = np.stack([w * x, 0.028 * h * (1.0 - np.abs(x)) ** 1.5], 1)
        side = np.stack([w * (1.0 - np.maximum((t - 0.16) / 0.84, 0.0) ** 2.0), -0.972 * h * t], 1)
        up = 0.5 * h - 0.028 * h
    out = np.concatenate([top, side[:-1], (side * [-1.0, 1.0])[::-1][:-1]])
    return out + [0.0, up]


def inside(line: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """How far points are inside a closed line; under 0 outside it."""
    from scipy.spatial import KDTree

    a, b = line, np.roll(line, -1, 0)
    k = 12
    dense = (a[:, None] + (b - a)[:, None] * (np.arange(k) / k)[None, :, None]).reshape(-1, 2)
    p = np.stack([x.ravel(), z.ravel()], 1)
    d = KDTree(dense).query(p)[0]
    odd = np.zeros(len(p), bool)
    for (x0, z0), (x1, z1) in zip(a, b, strict=True):
        if z0 != z1:
            hit = (z0 > p[:, 1]) != (z1 > p[:, 1])
            odd ^= hit & (p[:, 0] < (x1 - x0) * (p[:, 1] - z0) / (z1 - z0) + x0)
    return np.where(odd, d, -d).reshape(x.shape)


def painted(s: Shield, x: np.ndarray, z: np.ndarray, deep: np.ndarray) -> np.ndarray:
    """Over 0 where the second colour goes, about metres from its edge. ``deep``: how far it is to the rim's line."""
    w, h = 0.5 * s.width, 0.5 * (s.width if s.shape == "round" else s.height)
    band = 0.17 * s.width
    slant = h / w
    line = lambda a, b: (z - a * x - b) / np.hypot(1.0, a)  # noqa: E731
    f = {"plain": lambda: np.full_like(x, -1.0),
         "wedge": lambda: np.minimum(0.62 * w * (z + 0.72 * h) / (1.5 * h) - np.abs(x), 0.78 * h - z),
         "stripe": lambda: band - np.abs(x), "band": lambda: band - np.abs(z - 0.15 * h),
         "bend": lambda: 0.8 * band - np.abs(line(-slant, 0.0)),
         "cross": lambda: np.maximum(0.55 * band - np.abs(x), 0.55 * band - np.abs(z - 0.18 * h)),
         "saltire": lambda: np.maximum(0.5 * band - np.abs(line(-slant, 0.0)), 0.5 * band - np.abs(line(slant, 0.0))),
         "chevron": lambda: 0.6 * band - np.abs(z + 0.9 * np.abs(x) - 0.15 * h) / np.hypot(1.0, 0.9),
         "halves": lambda: x, "quarters": lambda: np.where((x > 0) == (z > 0.12 * h), 1.0, -1.0) * np.minimum(np.abs(x), np.abs(z - 0.12 * h))}[s.pattern]()  # fmt: skip
    return np.maximum(f, s.rim + s.border - deep) if s.border > 0 else f


def _reach(s: Shield) -> float:
    """The hand's strap is this far from the middle, on the side away from the elbow."""
    return 0.11 if s.arm == "left" else -0.11


def behind_middle(s: Shield, x, z):
    """How far behind its middle the board is at ``x`` across and ``z`` up."""
    w, tall = 0.5 * s.width, 0.5 * (s.width if s.shape == "round" else s.height)
    far = np.clip((x / w) ** 2 + (z / tall) ** 2, 0.0, 1.6)
    return 0.34 * s.width * s.curve * (x / w) ** 2 * (0.75 + 0.25 * np.clip((x / w) ** 2, 0, 1)) + 0.30 * s.width * s.bulge * far * (1.0 - 0.25 * far)


def room_for(s: Shield, points: np.ndarray, spare: float = 0.006) -> float:
    """The least ``room`` that keeps ``points`` (N, 3), an arm as the shield sees it with its hand at the origin, behind the board."""
    x, z = points[:, 0] - _reach(s), points[:, 2]
    on = inside(outline(s), x, z) > 0
    if not on.any():
        return 0.0
    x, z = x[on], z[on]
    return float((behind_middle(s, x, z) - points[on, 1]).max() - behind_middle(s, np.array(-_reach(s)), np.array(0.0))) + spare


def shield(s: Shield) -> Solid:
    line = outline(s)
    lo, hi = line.min(0) - 2 * s.detail, line.max(0) + 2 * s.detail
    off = _reach(s)
    tall = 0.5 * (s.width if s.shape == "round" else s.height)
    back = lambda x, z: behind_middle(s, x, z)  # noqa: E731

    grid = lambda a, b, d: np.linspace(a, b, max(int(np.ceil((b - a) / d)), 3) + 1)  # noqa: E731
    X, Z = np.meshgrid(grid(lo[0], hi[0], s.detail), grid(lo[1], hi[1], s.detail))
    deep = inside(line, X, Z)
    front = -np.ones_like(X)
    out = np.stack([0 * X, front, 0 * X], -1)
    mk = Make(thickness=s.thickness, edge="plain", band=s.rim, lift=0.0016, detail=s.detail)
    board = PL.plate(np.stack([X, back(X, Z), Z], -1), out, deep, mk)
    if board is None:
        raise ValueError("a shield this small has no room for its rim")
    p, t, parts = board.points, board.tris, board.parts.copy()
    behind = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] > 0
    parts[parts == METAL] = np.where(behind[parts == METAL], BACK, FIELD)
    p, t, parts, other = split(p, t, parts, painted(s, p[:, 0], p[:, 2], inside(line, p[:, 0], p[:, 2])))
    parts = np.where(other & (parts == FIELD), SECOND, parts)
    bits = [Solid(p, t, parts)]

    def on_face(x, z, up=0.0):
        """Places on the front, and which way is out there."""
        e = 1e-4
        bx, bz = (back(x + e, z) - back(x - e, z)) / (2 * e), (back(x, z + e) - back(x, z - e)) / (2 * e)
        n = PL.unit(np.stack([bx, -np.ones_like(x), bz], -1))
        return np.stack([x, back(x, z), z], -1) + (s.thickness + up) * n, n

    if s.rim > 0 and s.rivets > 0:
        long = float(np.linalg.norm(np.diff(np.r_[line, line[:1]], axis=0), axis=1).sum())
        n = max(int(long * s.rivets / 0.075), 4)
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.r_[line, line[:1]], axis=0), axis=1))]
        at = np.arange(n) / n * along[-1]
        c = np.stack([np.interp(at, along, np.r_[line[:, i], line[0, i]]) for i in range(2)], 1)
        ahead = np.stack([np.interp((at + 0.002) % along[-1], along, np.r_[line[:, i], line[0, i]]) for i in range(2)], 1) - c
        inward = PL.unit(np.stack([ahead[:, 1], -ahead[:, 0]], 1))
        inward *= np.sign(inside(line, *(c + 0.004 * inward).T))[:, None]
        c = c + 0.5 * s.rim * inward
        ok = inside(line, c[:, 0], c[:, 1]) > 0.35 * s.rim
        x, n_ = on_face(c[ok, 0], c[ok, 1], mk.lift)
        if (heads := PL.rivets(x, n_, min(0.0042, 0.3 * s.rim))) is not None:
            bits.append(heads)
    if s.emblem != "none":
        big = 0.17 * s.width * s.emblem_size
        zc = s.emblem_up * 2 * tall
        u = grid(-1.05 * big, 1.05 * big, 0.0022)
        U, V = np.meshgrid(u, u)
        mark = PL.plate(on_face(U, V + zc, 0.0002)[0], out[0, 0] * np.ones((*U.shape, 3)), PL.emblem(s.emblem, big, U, V), Make(thickness=0.0022, edge="plain"))
        if mark is not None:
            bits.append(Solid(mark.points, mark.tris, np.full(len(mark.tris), EMBLEM)))
    if s.boss > 0:
        r = 0.085 * s.boss
        x, n_ = on_face(np.zeros(1), np.zeros(1), -0.001)
        a = np.linspace(0.0, 0.5 * np.pi, 9)[:-1]
        dome = [(1.22 * r, 0.0), (1.22 * r, 0.0025), (1.02 * r, 0.004), *((r * np.cos(b), 0.004 + 0.62 * r * np.sin(b)) for b in a)]
        bits.append(spun(dome, x[0], n_[0], METAL, 48))
    # behind: a strap for the hand at the origin, one for the forearm, and their rivets
    hand = back(np.array(-off), np.array(0.0)) + s.room
    for x, high, wide in ((-off, 0.050, 0.022), (off * 0.9, 0.066, 0.036)):
        q = np.linspace(0.0, np.pi, 25)
        z = -high * np.cos(q)
        far = hand + 0.012 if x == -off else hand + 0.062
        y = back(np.full_like(z, x), z) + (far - back(np.array(x), np.array(0.0))) * np.sin(q) ** 0.6
        path = np.stack([np.full_like(z, x), y, z], 1)
        n_ = np.stack([0 * z, np.sin(q) + 0.05, -np.cos(q)], 1)
        bits += PL.strap(path, n_, wide, 0.003, buckle=False)
        heads = PL.rivets(path[[0, -1]] - [0, 0.001, 0], np.array([[0.0, 1.0, 0.0]] * 2), 0.006, RIVET)
        if heads is not None:
            bits.append(heads)
    whole = join(bits)
    whole.points = whole.points + [off, -hand, 0.0]
    return whole


__all__ = ["GUARDS", "PATTERNS", "POMMELS", "SECTIONS", "SHAPES", "Shield", "Sword", "shield", "sword", "weight"]
