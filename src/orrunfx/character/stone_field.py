# SPDX-License-Identifier: GPL-3.0-or-later
"""The stones of a hide as one field model in the rest pose, and the prisms that carry them (docs/plans/stone-hide.md).

Every stone stands in a prism over its own cell. A pose moves each prism as one stiff piece with the skin under it, so what
is drawn is the rest stone, turned and moved and nothing else."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .stones import LEAN, AROUND, SIDES, Stones, radius_at

CORNERS = SIDES  # sides of a prism
ROOM = 0.0004  # m of the prism over and under the stone
FULL = 2.6  # how full a stone's profile is: 2 an ellipsoid, more a pebble with a flatter top
TEXELS = 8  # across a tile
SLIDES = 150  # rounds of moving stones off each other in a bent pose
CLOSE_ROUNDS, REACHED = 10, 0.0005  # how often every pair is looked at; metres apart that count as close
SLIDE_FAR = 1.6  # of a stone's half width: how far it may slide
LONG = 1.8  # an outline that reaches this many times its half width is a long one
CLOSE = 8  # stones looked at for a point, the ones that reach furthest past it first


def sag(s: Stones, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b, c = s.bend[k].T
    return 0.5 * a * x * x + b * x * y + 0.5 * c * y * y


def _tilt(s: Stones, k: np.ndarray) -> np.ndarray:
    """(m, 2): no two tops are level: how much higher a stone is to one side, a radius."""
    a = (s.seed[k] % 6283) * 1e-3
    return 0.22 * np.stack([np.cos(a), np.sin(a)], -1) * ((s.seed[k] // 6283) % 100 / 100.0)[:, None]


def _high(s: Stones, k: np.ndarray, x: np.ndarray, y: np.ndarray, rough: float) -> np.ndarray:
    """How high stone k's top is over (x, y): tilted, leaning, worn."""
    r = np.sqrt(s.area / np.pi)[k]
    t, w = _tilt(s, k), s.lean[k]
    out = 1 + np.clip((t[:, 0] * x + t[:, 1] * y) / r, -0.4, 0.4) + np.clip((w[:, 0] * x + w[:, 1] * y) / r, -0.55, LEAN)
    if rough:
        out *= 1 + rough / s.crisp[k] * _worn(s, k, x, y)
    return s.height[k] * np.maximum(out, 0.05)


def _dice(s: Stones, j: int) -> np.ndarray:
    """(n,): a number of each stone's own, 0 to 1; another for every ``j``."""
    v = np.sin((s.seed % 100003) * 12.9898 + 78.233 * (j + 1)) * 43758.5453
    return v - np.floor(v)


def _worn(s: Stones, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-1 to 0: where weather has taken something off a stone's top: broad dents with smaller ones in them."""
    size = np.sqrt(s.area / np.pi)[k]
    u, v = x / size, y / size
    out = np.zeros(len(k))
    for j, (often, much) in enumerate(((1.1, 0.4), (1.9, 0.27), (3.3, 0.19), (5.6, 0.14))):
        a, b, c = (2 * np.pi * _dice(s, 3 * j + i)[k] for i in range(3))
        p, q = np.cos(a) * u + np.sin(a) * v, np.cos(a) * v - np.sin(a) * u
        out += much * np.sin(often * 2.2 * p + b + 0.9 * np.sin(often * 1.7 * q + c)) * np.cos(often * 1.3 * q + b)
    return -0.5 - 0.5 * np.clip(out * 1.6, -1, 1)


def local(s: Stones, k: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.einsum("mij,mj->mi", s.frame[k], p - s.centre[k])


def _solid(s: Stones, k: np.ndarray, q: np.ndarray, full: float, rough: float = 0.0) -> np.ndarray:
    """Signed distance of local points ``q`` to stones ``k``, right near the surface."""
    x, y, z = q.T
    r = np.maximum(np.hypot(x, y), 1e-9)
    R = radius_at(s.outline[k], x, y)
    e = 0.02
    c, sn = np.cos(e), np.sin(e)
    dR = (radius_at(s.outline[k], c * x - sn * y, sn * x + c * y) - R) / e
    rho = r / R
    z = z - sag(s, k, x, y)
    up = _high(s, k, x, y, rough)
    full = full * s.crisp[k]
    h = np.where(z > 0, up, s.deep[k])
    u = np.abs(z) / h
    v = np.maximum((rho**full + u**full) ** (1 / full), 1e-9)
    gr = (rho / v) ** (full - 1)
    gz = (u / v) ** (full - 1) / h
    a, b, c2 = s.bend[k].T
    slope = (a * x + b * y) ** 2 + (b * x + c2 * y) ** 2
    size = np.sqrt((gr / R) ** 2 * (1 + (dR / R) ** 2) + gz * gz * (1 + slope))
    return np.maximum((v - 1) / np.maximum(size, 1e-9), -np.minimum(s.deep[k], s.height[k]))


class Distance:
    """The stones as a signed distance, callable on points (m, 3) of the rest space."""

    def __init__(self, s: Stones, full: float = FULL, rough: float = 0.0):
        from scipy.spatial import KDTree

        self.s, self.full, self.rough = s, full, rough
        # no stone reaches further than that from its middle
        self.reach = np.hypot(s.outline.max(1), s.tall + np.abs(s.bend).sum(1) * s.outline.max(1) ** 2)
        self.wide = float(self.reach.max())
        # a long plate's end is nearer to the middles of others: a fourth axis takes each one's reach off its distance
        self.tree = KDTree(np.c_[s.centre, np.sqrt(self.wide**2 - self.reach**2)])

    def nearest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance, which stone)."""
        k = min(CLOSE, len(self.s))
        at = self.tree.query(np.c_[p, np.zeros(len(p))], k, workers=-1)[1].reshape(len(p), k)
        least = np.stack([np.linalg.norm(p - self.s.centre[at[:, j]], axis=1) - self.reach[at[:, j]] for j in range(k)], 1)
        first = least.argmin(1)
        d, who = least.min(1), at[np.arange(len(p)), first]
        near = np.nonzero(d < 0.5 * self.wide)[0]
        best = np.full(len(near), np.inf)
        for j in range(k):
            may = np.nonzero(least[near, j] < best)[0]
            here = near[may]
            got = _solid(self.s, at[here, j], local(self.s, at[here, j], p[here]), self.full, self.rough)
            less = got < best[may]
            best[may[less]] = got[less]
            who[here[less]] = at[here[less], j]
        d[near] = best
        return d, who

    def between(self, p: np.ndarray, wide: float) -> np.ndarray:
        """How wide the groove is that places lie in: metres to one stone and on to the next, ``wide`` where that is more. 0 under a stone."""
        k = min(CLOSE, len(self.s))
        at = self.tree.query(np.c_[p, np.zeros(len(p))], k, workers=-1)[1].reshape(len(p), k)
        two = np.full((len(p), 2), float(wide))
        for j in range(k):
            here = np.nonzero(np.linalg.norm(p - self.s.centre[at[:, j]], axis=1) - self.reach[at[:, j]] < two[:, 1])[0]
            q = local(self.s, at[here, j], p[here])
            # across the skin: a stone's dome leans away from the groove; what stands far out (a nose) is in none
            got = np.maximum(np.hypot(q[:, 0], q[:, 1]) - radius_at(self.s.outline[at[here, j]], q[:, 0], q[:, 1]), 0.0)
            got = np.hypot(got, np.maximum(np.abs(q[:, 2]) - 0.4 * self.s.outline[at[here, j]].max(1), 0.0))
            two[here] = np.sort(np.c_[two[here], got], 1)[:, :2]
        return np.where(two[:, 0] <= 0, 0.0, np.minimum(two.sum(1), wide))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.nearest(np.asarray(p, float))[0]


def _cloudy(p: np.ndarray) -> np.ndarray:
    """-1 to 1 or so: smooth noise that never repeats, one lump about every unit."""
    from .marble import noise

    return noise(p, 7)


# -- colours ----------------------------------------------------------------------------------------------------------
def agate(s: Stones, k: np.ndarray, q: np.ndarray, bands: float, scale: float, vivid: float = 0.0) -> np.ndarray:
    """Linear colours of local points ``q`` of stones ``k``: bands that run through the stone, thin lines beside them.
    ``bands``: 0 plain stones, 1 as strong as the colours allow; ``scale``: metres from band to band.
    ``vivid``: how much richer than the pattern's they are: fuller colours, a stone here and there of another one, amber where the light goes through the rim."""
    v = _chances(s)
    turn, lean = 2 * np.pi * v[:, 0], 0.15 + 0.6 * v[:, 1]
    axis = np.stack([np.cos(turn) * np.cos(lean), np.sin(turn) * np.cos(lean), np.sin(lean)], 1)
    side = np.stack([-np.sin(turn), np.cos(turn), 0 * turn], 1)
    w = v[k]
    a = np.einsum("mi,mi->m", q, axis[k]) / scale
    b = np.einsum("mi,mi->m", q, side[k]) / scale
    tau = 2 * np.pi
    a = a + (0.2 + 0.5 * w[:, 2]) * np.sin(tau * (0.21 * b + w[:, 3])) + 0.12 * np.sin(tau * (0.63 * b + 0.3 * a + w[:, 4]))
    wide = np.sin(tau * (0.5 * a + w[:, 5])) + 0.6 * np.sin(tau * (1.13 * a + w[:, 6])) + 0.3 * np.sin(tau * (2.3 * a + w[:, 7]))
    thin = np.sin(tau * (1.7 * a + w[:, 8])) * np.sin(tau * (0.37 * a + w[:, 9]))
    m = np.clip(0.5 + 0.75 * (wide + 1.3 * (w[:, 10] - 0.65)), 0, 1)
    line = np.exp(-((1 - np.abs(thin)) / 0.05) ** 2)
    c = rich(s, vivid)[k]
    out = c[:, 0] + (bands * m * m * (3 - 2 * m))[:, None] * (c[:, 1] - c[:, 0])
    out = out + (0.8 * bands * line)[:, None] * (c[:, 2] - out)
    cloud = 1 + 0.12 * np.sin(tau * (0.11 * a + 0.17 * b + w[:, 11])) * bands
    # grains and stains: what tells a stone from a gem
    grain = _cloudy(1000 * q / 1.9 + 50 * w[:, 11:14]) * (0.5 + 0.5 * _cloudy(1000 * q / 7.0 + 50 * w[:, 8:11]))
    stain = _cloudy(1000 * q / 9.0 + 50 * w[:, 5:8])
    grey = 1 - 0.2 * vivid
    out = out * (cloud * (1 + 0.34 * grey * grain + 0.3 * grey * stain))[:, None]
    if vivid > 0:
        warm = out * [1.25, 0.86, 0.45]  # stains of a warmer colour, not of dirt
        out = out + (0.6 * vivid * np.clip(0.8 * stain, 0, 1))[:, None] * (warm - out)
        far = np.hypot(q[:, 0], q[:, 1]) / np.maximum(radius_at(s.outline[k], q[:, 0], q[:, 1]), 1e-9)
        rim = np.clip((far - 0.62) / 0.38, 0, 1) ** 2 * (0.75 + 0.25 * _cloudy(1000 * q / 5.0 + 50 * w[:, 2:5]))
        out = out * (1 + 0.22 * vivid * np.clip(1 - far * far, 0, 1))[:, None]
        out = out + (0.6 * vivid * rim)[:, None] * (out * [0.78, 0.42, 0.16] - out)
    return np.clip(out, 0, 1)


def _chances(s: Stones) -> np.ndarray:
    """(n, 16) numbers from 0 to 1 that are each stone's own."""
    return np.stack([np.random.default_rng(int(x)).random(16) for x in s.seed]) if len(s) else np.zeros((0, 16))


def rich(s: Stones, vivid: float) -> np.ndarray:
    """The stones' colours (n, 3, 3), linear, fuller and lighter; about one in eight turned a little toward amber, rose or slate, but
    no ridge."""
    colour = s.colour
    if vivid <= 0 or not len(colour):
        return colour
    v = _chances(s)
    grey = colour @ np.array([0.2126, 0.7152, 0.0722])
    out = np.clip(grey[..., None] + (1 + 0.45 * vivid) * (colour - grey[..., None]), 0.004, 1) * (1 + 0.1 * vivid)
    tints = np.array([[1.45, 0.72, 0.22], [1.30, 0.70, 0.66], [0.72, 0.98, 1.32]])
    turned = np.where((v[:, 14] < 0.13) & (s.crisp <= 1), vivid * (0.3 + 0.5 * v[:, 15]), 0.0)
    tint = tints[np.minimum((v[:, 13] * 3).astype(int), 2)]
    return np.clip(out * (1 + turned[:, None] * (tint - 1))[:, None], 0, 1)


def _skin_of(s: Stones, step: float, full: float, rough: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points all over the stones' tops, about ``step`` apart: (which stone, local points, local normals)."""
    n = np.maximum(np.ceil(s.outline.max(1) / step).astype(int), 3)
    ks, us = [], []
    for m in np.unique(n):
        them = np.nonzero(n == m)[0]
        g = (np.arange(-m, m + 1)) / m
        x, y = (a.ravel() for a in np.meshgrid(g, g))
        x, y = x[x * x + y * y <= 1.0], y[x * x + y * y <= 1.0]
        ks.append(np.repeat(them, len(x)))
        us.append(np.tile(np.stack([x, y], 1), (len(them), 1)))
    k, u = np.concatenate(ks), np.concatenate(us)
    r = np.hypot(u[:, 0], u[:, 1])
    r2 = r * (1 + 0.35 * r * (1 - r))  # closer together near the rim, where the side falls away
    at = np.pi * 0.5 * r2
    # along the profile by its angle, so that steep sides get their share
    ce, se = np.maximum(np.sin(at), 0), np.maximum(np.cos(at), 0)
    full = full * s.crisp[k]
    size = (ce**full + se**full) ** (-1 / full)
    rho, up = ce * size, se * size
    d = u / np.maximum(r, 1e-9)[:, None]
    R = radius_at(s.outline[k], d[:, 0], d[:, 1])
    x, y = d[:, 0] * rho * R, d[:, 1] * rho * R
    top = _high(s, k, x, y, rough)
    q = np.stack([x, y, sag(s, k, x, y) + up * top], 1)
    n = np.stack([d[:, 0] * rho ** (full - 1) / R, d[:, 1] * rho ** (full - 1) / R, up ** (full - 1) / top], 1)
    return k, q, n / np.linalg.norm(n, axis=1, keepdims=True)


def _srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return 255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def bake(s: Stones, cell: float, full: float = FULL, bands: float = 1.0, scale: float = 0.004, rough: float = 0.0, vivid: float = 0.0):
    """The stones as a brick store in the body's rest space, with their colours."""
    from ..unified import bricks as B

    d = Distance(s, full, rough)
    pad = d.wide + 2 * cell
    st = B.BrickStore.from_distance(d, (s.centre.min(0) - pad, s.centre.max(0) + pad), cell, edges=None, name="stones", dense_top=False)
    k, q, n = _skin_of(s, 0.5 * B.BRICK * cell / TEXELS, full, rough)
    p = np.einsum("mji,mj->mi", s.frame[k], q) + s.centre[k]
    n = np.einsum("mji,mj->mi", s.frame[k], n)
    a = np.abs(n).argmax(1)
    facing = 2 * a + (n[np.arange(len(n)), a] < 0)
    mean = _srgb((s.colour[:, 0] * s.area[:, None]).sum(0) / s.area.sum())
    st.bake_tiles(B.TileChannel("colour", "bc7", TEXELS, "srgb", tuple(float(x) for x in mean)), p, facing, _srgb(agate(s, k, q, bands, scale, vivid)))
    return st


def eased(s: Stones, full: float = FULL, most: int = 60, whole: int = 0) -> Stones:
    """The stones with their outlines drawn in where one would stand in another. The first ``whole`` give way only to each other."""
    from scipy.spatial import KDTree

    if len(s) < 2:
        return s
    n, sides = s.outline.shape
    out = s.outline.copy()
    k = min(24, n)
    far, at = KDTree(s.centre).query(s.centre, k)
    i, j = np.repeat(np.arange(n), k), at.reshape(-1)
    near = (i != j) & (far.reshape(-1) < s.outline.max(1)[i] + s.outline.max(1)[j])
    i, j = i[near], j[near]
    for _ in range(most):
        now = replace(s, outline=out)
        who, by = np.repeat(i, sides), np.repeat(j, sides)
        way = np.tile(np.arange(sides), len(i))
        cut = np.zeros((n, sides), bool)
        for share, up in ((1.0, 0.0), (0.97, 0.2), (0.9, 0.5), (0.75, 0.75), (0.5, 0.95), (0.97, -0.3), (0.8, -0.7)):
            xy = share * AROUND[way] * out[who, way][:, None]
            z = sag(now, who, xy[:, 0], xy[:, 1]) + up * np.where(up > 0, s.height, s.deep)[who]
            p = np.einsum("mji,mj->mi", s.frame[who], np.concatenate([xy, z[:, None]], 1)) + s.centre[who]
            there = local(now, by, p)
            bad = _solid(now, by, there, full) < 1e-4
            own = bad & ((who >= whole) | (by < whole))
            cut[who[own], way[own]] = True
            other = bad & ~own  # the other one goes back from what stands in it
            cut[by[other], np.round(np.arctan2(there[other, 1], there[other, 0]) / (2 * np.pi) * sides).astype(int) % sides] = True
        if not cut.any():
            break
        soft = np.maximum(cut, 0.6 * (np.roll(cut, 1, 1) | np.roll(cut, -1, 1)))
        out = out * (1 - 0.05 * soft)
    return replace(s, outline=out)


# -- carrying them ----------------------------------------------------------------------------------------------------
@dataclass
class Carried:
    """Stones held by a body's skin points: each is moved as one piece."""

    stones: Stones
    ids: np.ndarray  # (n, k) skin points a stone turns with
    share: np.ndarray  # (n, k)
    face: np.ndarray  # (n, 3) the skin points its middle lies between
    bary: np.ndarray  # (n, 3)
    rest: np.ndarray  # (V, 3)

    def __post_init__(self):
        self._pairs: tuple | None = None
        self._ring = np.zeros((0, 0, 3))

    def __reduce__(self):
        return Carried, (self.stones, self.ids, self.share, self.face, self.bary, self.rest)

    @classmethod
    def on(cls, s: Stones, rest: np.ndarray, tris: np.ndarray, near: int = 14) -> Carried:
        from scipy.spatial import KDTree

        from .skin_surface import MeshDistance

        rest = np.asarray(rest, float)
        used = np.unique(tris)
        fn = np.cross(rest[tris[:, 1]] - rest[tris[:, 0]], rest[tris[:, 2]] - rest[tris[:, 0]])
        vn = np.stack([np.bincount(tris.ravel(), np.repeat(fn[:, i], 3), len(rest)) for i in range(3)], 1)[used]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
        k = min(near, len(used))
        far, at = KDTree(rest[used]).query(s.centre, k)
        same = np.einsum("nki,ni->nk", vn[at], s.frame[:, 2]) > 0.1
        size = np.maximum(np.sqrt(s.area / np.pi), far[:, min(5, k - 1)])
        w = np.exp(-0.5 * (far / size[:, None]) ** 2) * np.where(same, 1, 1e-6)
        mesh = MeshDistance(rest, tris)
        long = np.nonzero(s.outline.max(1) > LONG * np.sqrt(s.area / np.pi))[0]
        if len(long):  # what is round the middle of a brow ridge says too little of how its ends go: the skin under all of it
            pick = np.linspace(0, len(AROUND), k, endpoint=False).astype(int)
            out = np.where(np.arange(k) % 2, 0.45, 0.9)[None, :, None] * s.outline[long][:, pick, None] * AROUND[pick][None]
            under = s.centre[long][:, None] + np.einsum("nki,nij->nkj", out, s.frame[long][:, :2])
            _c, f, b = mesh.closest(under.reshape(-1, 3))
            corner = np.asarray(tris)[f][np.arange(len(f)), np.asarray(b).argmax(1)]
            corner = corner.reshape(len(long), k)
            # on coarse skin these can be one point or two, which say nothing of how it turns: such a stone keeps the points round its middle
            off = rest[corner] - rest[corner].mean(1, keepdims=True)
            wide = np.linalg.svd(off, compute_uv=False)[:, 1] / np.sqrt(k) > 0.2 * np.sqrt(s.area[long] / np.pi)
            at[long[wide]], w[long[wide]] = np.searchsorted(used, corner[wide]), 1.0
        _p, f, b = mesh.closest(s.centre)
        return cls(s, used[at], w / w.sum(1, keepdims=True), np.asarray(tris)[f], np.asarray(b, float), rest)

    def moves(self, posed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(turns (n, 3, 3), where each middle is now) with the skin at ``posed``."""
        a, b = self.rest[self.ids], np.asarray(posed, float)[self.ids]
        a = a - np.einsum("nk,nki->ni", self.share, a)[:, None]
        b = b - np.einsum("nk,nki->ni", self.share, b)[:, None]
        u, _s, vt = np.linalg.svd(np.einsum("nk,nki,nkj->nij", self.share, b, a))
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        foot = np.einsum("nk,nki->ni", self.bary, np.asarray(posed, float)[self.face] - self.rest[self.face])
        turn = u @ vt
        return turn, self._apart(turn, self.stones.centre + foot)

    def _apart(self, turn: np.ndarray, at: np.ndarray) -> np.ndarray:
        """The middles moved so that stones the bent skin brings together slide along it instead of into each other."""
        i, j, room, way = self._beside()
        if not len(i):
            return at
        way = np.einsum("nij,nj->ni", turn[i], way) + np.einsum("nij,nj->ni", turn[j], way)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        ring = np.einsum("nij,nkj->nki", turn, self._ring)
        up = np.einsum("nij,nj->ni", turn, self.stones.frame[:, 2])
        most = SLIDE_FAR * np.sqrt(self.stones.area / np.pi)
        n, start = len(at), at

        # how far each reaches to the other doesn't change as they slide
        room = room + np.einsum("nki,ni->nk", ring[i], way).max(1) + np.einsum("nki,ni->nk", ring[j], -way).max(1)

        def pushed(i, j, room, d):
            return room - np.einsum("ni,ni->n", at[j] - at[i], d)

        every = i, j, room, way
        for turn_ in range(SLIDES):
            if turn_ % CLOSE_ROUNDS == 0:  # most stones are never reached: look at all of them only now and then
                i, j, room, d = every
                push = pushed(i, j, room, d)
                if not (push > 1e-6).any():
                    break
                hit = np.zeros(n, bool)
                hit[i[push > -REACHED]] = hit[j[push > -REACHED]] = True
                near = hit[i] | hit[j]
                i, j, room, push, d = i[near], j[near], room[near], push[near], d[near]
            else:
                push = pushed(i, j, room, d)
            on = push > 1e-6
            a, b, step = i[on], j[on], (0.5 * push[on])[:, None] * d[on]
            many = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)[:, None]
            move = np.stack([np.bincount(b, step[:, k], n) - np.bincount(a, step[:, k], n) for k in range(3)], 1) * 1.5 / many**0.7
            move -= np.einsum("ni,ni->n", move, up)[:, None] * up  # along the skin
            off = at + move - start
            size = np.linalg.norm(off, axis=1)
            at = start + off * np.minimum(1, most / np.maximum(size, 1e-12))[:, None]
        return at

    def _beside(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(pairs of stones next to each other, the room kept between the two: a third of what they had, at most; the way across the
        seam between them)."""
        if self._pairs is None:
            from scipy.spatial import KDTree

            s = self.stones
            a, z = AROUND[::2], np.zeros(len(AROUND) // 2)
            foot = np.concatenate([a, z[:, None]], 1)[None] * s.outline[:, ::2, None]
            top = np.concatenate([0.8 * a[None] * s.outline[:, ::2, None], np.broadcast_to(0.75 * s.height[:, None, None], (len(s), len(a), 1))], 2)
            self._ring = np.einsum("nji,nkj->nki", s.frame, np.concatenate([foot, top], 1))
            wide = s.outline.max(1)
            k = min(16, len(s))
            far, at = (x.reshape(len(s), k) for x in KDTree(s.centre).query(s.centre, k))
            i = np.repeat(np.arange(len(s)), k)
            j, far = at.ravel(), far.ravel()
            near = (i < j) & (far < 1.6 * (wide[i] + wide[j]))
            i, j, far = i[near], j[near], far[near]
            to = s.centre[j] - s.centre[i]
            up = s.frame[i, 2] + s.frame[j, 2]
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
            d = to / np.maximum(far, 1e-12)[:, None]
            side = np.cross(up, d)
            # a seam seldom lies square to the line between two middles: the way that shows the most room between them
            had, way = np.full(len(i), -np.inf), d.copy()
            for a in np.radians(np.arange(-60, 61, 7.5)):
                for lift in (0.0, -0.25, 0.25):
                    w = np.cos(a) * d + np.sin(a) * side + lift * up
                    w /= np.linalg.norm(w, axis=1, keepdims=True)
                    room = np.einsum("ni,ni->n", to, w) - np.einsum("nki,ni->nk", self._ring[i], w).max(1) - np.einsum("nki,ni->nk", self._ring[j], -w).max(1)
                    more = room > had
                    had[more], way[more] = room[more], w[more]
            self._pairs = i, j, np.minimum(had, 0.33 * np.maximum(had, 0)), way
        return self._pairs

    def posed(self, posed: np.ndarray) -> Stones:
        turn, at = self.moves(posed)
        return replace(self.stones, centre=at, frame=np.einsum("nij,nkj->nki", turn, self.stones.frame))


def prisms(s: Stones) -> dict:
    """The rest shell the stones are drawn through: ``rest``, ``tris``, ``normals``, ``h_in``, ``h_out`` (``orrunrender.shell.ShellMap``)."""
    n, c = len(s), CORNERS
    ang = 2 * np.pi * np.arange(c) / c
    out = s.cell.copy()
    # its sides are straight from corner to corner: let them out where the stone's own outline is rounder than that
    row, need = np.repeat(np.arange(n), c), np.ones((n, c))
    for t in (0.25, 0.5, 0.75):
        a, b = (1 - t) * 2 * np.pi / c, t * 2 * np.pi / c
        way = np.tile(ang + b, n)
        there = radius_at(s.outline[row], np.cos(way), np.sin(way)).reshape(n, c)
        side = out * np.roll(out, -1, 1) * np.sin(a + b) / (out * np.sin(b) + np.roll(out, -1, 1) * np.sin(a))
        need = np.maximum(need, 1.01 * there / side)
    out *= np.maximum(need, np.roll(need, 1, 1))
    xy = AROUND[None] * out[..., None]
    xy = np.concatenate([np.zeros((n, 1, 2)), xy], 1).reshape(-1, 2)
    k = np.repeat(np.arange(n), c + 1)
    z = sag(s, k, xy[:, 0], xy[:, 1])
    slack = 0.3 * np.abs(z.reshape(n, -1)).max(1)[k] + ROOM
    q = np.concatenate([xy, z[:, None]], 1)
    rest = np.einsum("mji,mj->mi", s.frame[k], q) + s.centre[k]
    i = np.arange(c)
    fan = np.stack([0 * i, 1 + i, 1 + (i + 1) % c], 1)
    tris = (fan[None] + (np.arange(n) * (c + 1))[:, None, None]).reshape(-1, 3)
    return {"rest": rest, "tris": tris, "normals": s.frame[k, 2], "h_in": s.deep[k] + slack, "h_out": s.tall[k] + slack}


def solid_mesh(s: Stones, rings: int = 4, full: float = FULL, rough: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stones' tops as a light mesh for the live views: (points, triangles, which stone each point is of)."""
    n, c = len(s), SIDES // 2
    a = AROUND[::2]
    t = np.linspace(0, 1, rings + 1)[1:] * np.pi / 2
    f = full * s.crisp[:, None]
    size = (np.sin(t) ** f + np.cos(t).clip(0) ** f) ** (-1 / f)
    rho, up = np.sin(t) * size, np.cos(t).clip(0) * size  # (n, rings)
    x = (a[None, None, :, 0] * rho[:, :, None] * s.outline[:, None, ::2]).reshape(n, -1)
    y = (a[None, None, :, 1] * rho[:, :, None] * s.outline[:, None, ::2]).reshape(n, -1)
    x, y, z = np.c_[np.zeros(n), x], np.c_[np.zeros(n), y], np.c_[np.ones(n), np.repeat(up, c, 1)]
    k = np.repeat(np.arange(n), 1 + rings * c)
    q = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    q[:, 2] *= _high(s, k, q[:, 0], q[:, 1], rough)
    q[:, 2] += sag(s, k, q[:, 0], q[:, 1])
    i, j = np.arange(c), (np.arange(c) + 1) % c
    tris = [np.stack([0 * i, 1 + i, 1 + j], 1)]
    for r in range(rings - 1):
        p0, p1 = 1 + r * c, 1 + (r + 1) * c
        tris += [np.stack([p0 + i, p1 + i, p1 + j], 1), np.stack([p0 + i, p1 + j, p0 + j], 1)]
    one = np.concatenate(tris)
    return np.einsum("mji,mj->mi", s.frame[k], q) + s.centre[k], (one[None] + (np.arange(n) * (1 + rings * c))[:, None, None]).reshape(-1, 3), k
