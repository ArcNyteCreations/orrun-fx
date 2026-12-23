# SPDX-License-Identifier: GPL-3.0-or-later
"""Things that glow (film mode, ``glow.slang``): particles and curves, and energy surfaces.

``Glows``: sparks, trails, beams, dust: round cones (a point is one of no length), each with a radius, colour, emission
and a velocity that smears it over the shutter. Solid: they hide what is behind them, and those that don't glow are lit
as any matt surface.

``EnergySurface``: a see-through sheet that adds light where a pattern runs over it (force fields, portals, shock
waves): plasma threads or cells, a rim, rings that spread from hits, a glow where it meets other things, and a bend in
what is seen through it. The pattern is ``pattern`` here and ``energy_pattern`` in the shader, checked against each other.

How they light a scene: camera rays and sharp reflections meet the things themselves. Everything else would find a spark
a millimetre wide by luck only, so it samples up to ``MAX_PROXIES`` ellipsoids that stand in for them with the same power
(``proxies``), and leaves the things themselves out: film.slang's sharp(). They are never seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_PROXIES = 256
LUM = np.array([0.2126, 0.7152, 0.0722])
PATTERNS = ("even", "plasma", "cells", "hexagons")


def _rows(v, n: int, what: str, k: int = 3) -> np.ndarray:
    a = np.asarray(v, np.float32)
    if a.shape == (k,) or (k == 1 and a.ndim == 0):
        a = np.broadcast_to(a.reshape(1, k), (n, k))
    a = a.reshape(-1, k)
    if len(a) != n:
        raise ValueError(f"{what}: {len(a)} rows for {n}")
    if not np.isfinite(a).all():
        raise ValueError(f"{what}: not a number")
    return a


@dataclass
class Glows:
    """Round cones from ``a`` to ``b`` (n, 3) with radii ``ra``, ``rb`` (n,). ``colour``: what they reflect,
    ``emission``: the light they give (radiance), both (n, 3). ``va``, ``vb``: how far the ends move in one frame."""

    a: np.ndarray
    b: np.ndarray
    ra: np.ndarray
    rb: np.ndarray
    colour: np.ndarray
    emission: np.ndarray
    va: np.ndarray
    vb: np.ndarray
    lights: bool = True  # light the scene (False: only seen)
    lightgroup: str = ""
    name: str = "particles"

    def __len__(self) -> int:
        return len(self.a)

    @staticmethod
    def points(positions, radius, colour=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0),
               **kw) -> Glows:
        p = np.asarray(positions, np.float32).reshape(-1, 3)
        n = len(p)
        p = _rows(p, n, "positions")
        r = _rows(radius, n, "radius", 1)[:, 0]
        v = _rows(velocity, n, "velocity")
        return Glows(p, p, r, r, _rows(colour, n, "colour"), _rows(emission, n, "emission"), v, v, **kw)._keep()

    @staticmethod
    def curves(points, counts, radius, colour=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0),
               **kw) -> Glows:
        """Polylines: ``counts`` points each, one after another in ``points``; the other values per point."""
        p = np.asarray(points, np.float32).reshape(-1, 3)
        n = len(p)
        counts = np.asarray(counts, np.int64).ravel()
        if counts.sum() != n or (counts < 1).any():
            raise ValueError("curves: the counts don't add up to the points")
        p, v = _rows(p, n, "points"), _rows(velocity, n, "velocity")
        r = _rows(radius, n, "radius", 1)[:, 0]
        c, e = _rows(colour, n, "colour"), _rows(emission, n, "emission")
        last = np.zeros(n, bool)
        last[np.cumsum(counts) - 1] = True
        i = np.flatnonzero(~last)
        j = i + 1
        return Glows(p[i], p[j], r[i], r[j], 0.5 * (c[i] + c[j]), 0.5 * (e[i] + e[j]), v[i], v[j],
                     **{"name": "curves", **kw})._keep()

    def _keep(self) -> Glows:
        """Without the ones that have no size."""
        k = (self.ra > 0) | (self.rb > 0)
        if not k.all():
            for f in ("a", "b", "ra", "rb", "colour", "emission", "va", "vb"):
                setattr(self, f, getattr(self, f)[k])
        self.colour = np.clip(self.colour, 0.0, 1.0)
        self.emission = np.maximum(self.emission, 0.0)
        return self

    def area(self) -> np.ndarray:
        """Each one's surface (the ends' caps as half spheres)."""
        a, b = self.ra.astype(np.float64), self.rb.astype(np.float64)
        ln = np.linalg.norm(self.b.astype(np.float64) - self.a, axis=1)
        return np.pi * (a + b) * ln + 2.0 * np.pi * (a * a + b * b)


@dataclass
class EnergySurface:
    """A sheet of triangles that adds light and lets things show through. Lengths in scene units."""

    vertices: np.ndarray
    triangles: np.ndarray
    colour: tuple = (0.15, 0.45, 1.0)
    colour2: tuple = (0.7, 0.9, 1.0)  # where the pattern is brightest
    brightness: float = 0.5
    opacity: float = 0.0  # how much it hides what is behind it, where it is brightest
    pattern: str = "plasma"
    scale: float = 0.5  # size of the pattern
    amount: float = 0.9  # 0: even, 1: only the pattern
    sharpness: float = 4.0  # thin threads and edges
    offset: tuple = (0.0, 0.0, 0.0)  # moves the pattern (animate this)
    change: float = 0.0  # turns the pattern into another one bit by bit (animate this)
    rim: float = 3.0  # how much brighter it is seen edge on
    rim_width: float = 3.0  # (exponent: larger is thinner)
    contact: float = 0.0  # glow where something is just behind it, within this distance
    distortion: float = 0.0  # bend of what is seen through it [radians]
    lens: float = 0.0  # smooth bend towards the middle of a tube or ball (below 0: away from it), at its strongest [radians]
    hits: np.ndarray | None = None  # (n, 6): centre, the ring's radius, its width, its strength
    level: np.ndarray | None = None  # brightness per vertex (None: 1)
    rest: np.ndarray | None = None  # where the pattern sits, per vertex (None: the vertices)
    normals: np.ndarray | None = None
    tint: np.ndarray | None = None  # what the colours are multiplied by, per vertex (None: 1)
    seed: int = 0
    lights: bool = True
    lightgroup: str = ""
    name: str = "energy"

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, np.float32).reshape(-1, 3)
        self.triangles = np.asarray(self.triangles, np.int64).reshape(-1, 3)
        n = len(self.vertices)
        if len(self.triangles) and (self.triangles.min() < 0 or self.triangles.max() >= n):
            raise ValueError("energy surface: a triangle names a point that isn't there")
        if self.pattern not in PATTERNS:
            raise ValueError(f"energy pattern must be one of {PATTERNS}")
        if not self.scale > 0.0:
            raise ValueError("an energy pattern's scale must be positive")
        self.level = np.ones(n, np.float32) if self.level is None else np.maximum(_rows(self.level, n, "level", 1)[:, 0], 0)
        self.rest = self.vertices if self.rest is None else _rows(self.rest, n, "rest")
        if self.normals is None:
            v = self.vertices.astype(np.float64)
            t = self.triangles
            fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            nn = np.zeros((n, 3))
            for k in range(3):
                np.add.at(nn, t[:, k], fn)
            self.normals = (nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)).astype(np.float32)
        else:
            self.normals = _rows(self.normals, n, "normals")
        if self.tint is not None:
            self.tint = np.maximum(_rows(self.tint, n, "tint"), 0.0)
        self.hits = np.zeros((0, 6), np.float32) if self.hits is None else np.asarray(self.hits, np.float32).reshape(-1, 6)

    def rows(self, group: int, hit0: int) -> np.ndarray:
        """The shader's g_en_s rows (glow.slang)."""
        return np.array([[*np.clip(self.colour, 0, None), max(self.brightness, 0.0)],
                         [*np.clip(self.colour2, 0, None), min(max(self.opacity, 0.0), 1.0)],
                         [PATTERNS.index(self.pattern), 1.0 / self.scale, max(self.sharpness, 0.1),
                          min(max(self.amount, 0.0), 1.0)],
                         [*self.offset, max(self.rim, 0.0)],
                         [max(self.rim_width, 0.1), self.distortion, group, float(self.seed % 4096)],
                         [len(self.hits), hit0, max(self.contact, 0.0), self.change],
                         [self.lens, self.brightest(), 0.0, 0.0]], np.float32)

    def brightest(self) -> float:
        """The largest number in the tint, which the packed ones are shares of (0: no tint)."""
        return 0.0 if self.tint is None or not len(self.tint) else max(float(self.tint.max()), 1e-6)

    def packed_tint(self) -> np.ndarray:
        """The tint per vertex as two floats that hold whole numbers: roots of its shares, 12 bits each (glow.slang
        energy_tint)."""
        if self.tint is None:
            return np.zeros((len(self.vertices), 2), np.float32)
        q = np.rint(np.sqrt(self.tint / np.float32(max(self.brightest(), 1e-6))) * 4095.0)
        return np.stack([q[:, 0], q[:, 1] * 4096.0 + q[:, 2]], 1).astype(np.float32)


# -- the pattern (glow.slang energy_pattern) ----------------------------------------------------------------------------
def _hash(c: np.ndarray, k: int) -> np.ndarray:
    """hole.slang hole_hash on (..., 3) integers."""
    m = np.uint64(0xFFFFFFFF)
    c = c.astype(np.int64).astype(np.uint64) & m
    h = (c[..., 0] * np.uint64(0x8DA6B343) ^ c[..., 1] * np.uint64(0xD8163841) ^ c[..., 2] * np.uint64(0xCB1AB31F)
         ^ np.uint64(k * 0x9E3779B9 & 0xFFFFFFFF)) & m
    h ^= h >> np.uint64(15)
    h = h * np.uint64(0x2C1B3C6D) & m
    h ^= h >> np.uint64(12)
    h = h * np.uint64(0x297A2D39) & m
    return h ^ h >> np.uint64(15)


def _rnd(c, k: int) -> np.ndarray:
    return (_hash(c, k) >> np.uint64(8)).astype(np.float64) / 16777216.0


def _noise(p: np.ndarray, k: int) -> np.ndarray:
    i = np.floor(p)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    i = i.astype(np.int64)
    s = np.zeros(p.shape[:-1])
    for n in range(8):
        o = np.array([n & 1, n >> 1 & 1, n >> 2])
        s += np.prod(np.where(o, f, 1 - f), -1) * _rnd(i + o, k)
    return s


def _hexagons(q: np.ndarray) -> np.ndarray:
    """0 at the middle of a hexagon of width 1, 1 on its edge."""
    s = np.array([1.0, 3.0**0.5])
    a = q - s * np.floor(q / s + 0.5)
    b = q - s * (np.floor(q / s) + 0.5)
    g = np.where(((a * a).sum(-1) < (b * b).sum(-1))[..., None], a, b)
    g = np.abs(g)
    return 2.0 * np.maximum(g[..., 0], 0.5 * g[..., 0] + 0.75**0.5 * g[..., 1])


def pattern(kind: str, p, n, sharpness: float, change: float, seed: int) -> np.ndarray:
    """The pattern in [0, 1] at ``p`` (in units of its scale) on a surface of normal ``n``."""
    p, n = np.asarray(p, np.float64), np.asarray(n, np.float64)
    if kind == "even":
        return np.ones(p.shape[:-1])
    k0 = seed * 131
    if kind == "plasma":
        w = np.stack([_noise(p * 0.7 + [0.0, 0.0, change], k0 + 11), _noise(p * 0.7 + [5.2, change, 1.3], k0 + 12),
                      _noise(p * 0.7 + [change, 9.1, 2.8], k0 + 13)], -1) - 0.5
        q = p + 1.6 * w
        s, amp, tot = 0.0, 1.0, 0.0
        for o in range(4):
            v = 1.0 - np.abs(2.0 * _noise(q + [0.0, 0.0, change * (1.0 + 0.5 * o)], k0 + o) - 1.0)
            s = s + amp * np.clip(v, 0, 1) ** (1.0 + sharpness)
            tot += amp
            amp *= 0.5
            q = q * 2.07
        return np.clip(s / tot * 1.6, 0, 1)
    if kind == "cells":
        i = np.floor(p).astype(np.int64)
        d1, d2 = np.full(p.shape[:-1], 9.0), np.full(p.shape[:-1], 9.0)
        for z in range(-1, 2):
            for y in range(-1, 2):
                for x in range(-1, 2):
                    c = i + np.array([x, y, z])
                    r = np.stack([_rnd(c, k0 + 21), _rnd(c, k0 + 22), _rnd(c, k0 + 23)], -1)
                    r = 0.5 + 0.4 * np.sin(2 * np.pi * (r + change * 0.25))
                    d = np.linalg.norm(c + r - p, axis=-1)
                    d2 = np.where(d < d1, d1, np.minimum(d2, d))
                    d1 = np.minimum(d1, d)
        return np.clip(1.0 - (d2 - d1), 0, 1) ** (2.0 * sharpness)
    w = np.abs(n) ** 6
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
    s = 0.0
    for a, (u, v) in enumerate(((1, 2), (2, 0), (0, 1))):
        s = s + w[..., a] * np.clip(_hexagons(p[..., [u, v]]), 0, 1) ** (4.0 * sharpness)
    return s


def level_at(e: EnergySurface, p, n, level, at) -> tuple[np.ndarray, np.ndarray]:
    """(brightness without the rim, share of ``colour2``) at rest points ``p`` with normals ``n``; ``at``: where they
    are (for the hits' rings)."""
    pat = pattern(e.pattern, (np.asarray(p, np.float64) + e.offset) / e.scale, n, e.sharpness, e.change, e.seed)
    v = 1.0 - e.amount + e.amount * pat
    for cx, cy, cz, r, w, s in e.hits:
        d = np.linalg.norm(at - np.array([cx, cy, cz]), axis=-1)
        v = v + s * np.exp(-((d - r) / max(w, 1e-6)) ** 2) * (0.35 + 0.65 * pat)
    return v * level, pat


# -- light samples ------------------------------------------------------------------------------------------------------
def _escape(p: np.ndarray, shadow: np.ndarray, n: int = 24) -> np.ndarray:
    """The share of the light from each of the balls at ``p`` that gets out past the others: their mean shadows
    (``shadow``, areas) as a haze on a grid of n^3 cells, marched through in 26 directions. A dense burst hides itself."""
    lo = p.min(0)
    size = float((p.max(0) - lo).max())
    if len(p) < 8 or size <= 0.0:
        return np.ones(len(p))
    h = size / (n - 2)
    c = ((p - lo) / h).astype(np.int64) + 1
    flat = c @ np.array([n * n, n, 1])
    haze = np.bincount(flat, shadow, n**3).reshape(n, n, n) / h**3
    if haze.max() * size < 0.02:
        return np.ones(len(p))
    cells, at = np.unique(flat, return_inverse=True)
    x = np.stack(np.unravel_index(cells, haze.shape), 1).astype(np.float64)
    out = np.zeros(len(cells))
    dirs = np.array([d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)], np.float64) - 1.0
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for d in dirs:
        tau = 0.25 * haze.ravel()[cells] * h  # (from somewhere in its own cell: half of it, less what is behind)
        for k in range(1, 2 * n):
            q = np.rint(x + k * d).astype(np.int64)
            inside = ((q >= 0) & (q < n)).all(1)
            if not inside.any():
                break
            tau[inside] += haze[tuple(q[inside].T)] * h
        out += np.exp(-tau)
    return (out / len(dirs))[at]


def _samples(glows, energy):
    """Points that carry the light: (position (n, 3), shape (n, 3, 3), power (n, 3), light group). ``shape`` is the matrix
    of the ellipsoid that shines most like the piece: its square's eigenvalues are the half axes squared."""
    out, groups = [], []
    for g in glows:
        if not g.lights:
            continue
        i = np.flatnonzero(g.emission.max(1) > 0)
        if not len(i):
            continue
        a, b = g.a[i].astype(np.float64), g.b[i].astype(np.float64)
        r = np.maximum(g.ra[i], g.rb[i]).astype(np.float64)
        pw = np.pi * g.area()[i][:, None] * g.emission[i]
        ln = np.linalg.norm(b - a, axis=1)
        # a long piece is a row of cigars, so that a surface near it sees a line, brightest from the side
        k = np.clip(np.ceil(ln / np.maximum(8.0 * r, ln.sum() / (4 * MAX_PROXIES) + 1e-30)), 1, 4 * MAX_PROXIES).astype(np.int64)
        j = np.repeat(np.arange(len(i)), k)
        s = (np.arange(len(j)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[j]
        q = a[j] + (b - a)[j] * s[:, None]
        # (a convex thing's mean shadow is a quarter of its surface)
        free = _escape(q, 0.25 * g.area()[i][j] / k[j]) if len(i) > 1 else np.ones(len(j))
        free = free[:, None] / (1.0 - g.colour[i][j] * (1.0 - free[:, None]))  # (what they hide they also reflect)
        u = 0.5 * (b - a)[j] / k[j][:, None]
        out.append((q, (r[j] ** 2)[:, None, None] * np.eye(3) + u[:, :, None] * u[:, None, :], pw[j] * free / k[j][:, None]))
        groups += [g.lightgroup] * len(j)
    for e in energy:
        if not e.lights or not e.brightness > 0 or not len(e.triangles):
            continue
        t = e.triangles
        v = e.vertices.astype(np.float64)
        area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
        n = e.normals[t].mean(1)
        lv, pat = level_at(e, e.rest[t].mean(1), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9),
                           e.level[t].mean(1), v[t].mean(1))
        m = e.rim_width
        side = 1.0 + e.rim * 2.0 / ((m + 1.0) * (m + 2.0))  # the rim's mean over the directions light leaves in
        col = np.asarray(e.colour) + (np.asarray(e.colour2) - np.asarray(e.colour)) * pat[:, None]
        if e.tint is not None:
            col = col * e.tint[t].mean(1)
        pw = 2.0 * np.pi * (area * lv * side * e.brightness)[:, None] * col
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        flat = np.eye(3) - 0.99 * n[:, :, None] * n[:, None, :]
        out.append((v[t].mean(1), (area / np.pi)[:, None, None] * flat, pw))
        groups += [e.lightgroup] * len(t)
    if not out:
        return None
    return *(np.concatenate(x) for x in zip(*out, strict=True)), np.array(groups, object)


def _morton(p: np.ndarray) -> np.ndarray:
    lo = p.min(0)
    q = ((p - lo) / max(float((p.max(0) - lo).max()), 1e-30) * 1023.0).astype(np.uint64)
    out = np.zeros(len(p), np.uint64)
    for b in range(10):
        for a in range(3):
            out |= (q[:, a] >> np.uint64(b) & np.uint64(1)) << np.uint64(3 * b + a)
    return out


def proxies(glows, energy, most: int = MAX_PROXIES) -> list[tuple]:
    """At most about ``most`` ellipsoids with the light of all that glows: [(centre, axes (3, 3), power rgb, light group)].
    Few things: one each. Many: neighbours along a space-filling curve, in runs of equal power."""
    got = _samples(glows, energy)
    if got is None:
        return []
    p, r, w, g = got
    lum = w @ LUM
    keep = lum > 0
    p, r, w, g, lum = p[keep], r[keep], w[keep], g[keep], lum[keep]
    if not len(p):
        return []
    names = sorted(set(g.tolist()))
    out = []
    for name in names:
        i = np.flatnonzero(g == name)
        share = max(most // len(names), 1)
        if len(i) > share:
            i = i[np.argsort(_morton(p[i]), kind="stable")]
            c = np.cumsum(lum[i])
            run = np.minimum((c - 0.5 * lum[i]) / c[-1] * share, share - 1).astype(np.int64)
            _, run = np.unique(run, return_inverse=True)
        else:
            run = np.arange(len(i))
        n = int(run.max()) + 1
        L = np.bincount(run, lum[i], n)
        mean = np.stack([np.bincount(run, lum[i] * p[i, a], n) for a in range(3)], 1) / L[:, None]
        var = np.bincount(run, lum[i] * ((p[i] - mean[run]) ** 2).sum(1), n) / L
        shape = np.stack([np.bincount(run, lum[i] * r[i, a, b], n) / L for a in range(3) for b in range(3)], 1).reshape(n, 3, 3)
        # (balls spread out in a run shine evenly all round, however they lie)
        ev, ax = np.linalg.eigh(shape + (0.25 * var)[:, None, None] * np.eye(3))
        axes = np.sqrt(np.maximum(ev, 1e-18))[:, :, None] * np.swapaxes(ax, 1, 2)
        pw = np.stack([np.bincount(run, w[i, a], n) for a in range(3)], 1)
        out += [(mean[k], axes[k], pw[k], name) for k in range(n)]
    return out


def ball() -> tuple[np.ndarray, np.ndarray]:
    """An icosahedron of radius 1, wound outwards: a proxy's mesh."""
    f = (1.0 + 5.0**0.5) / 2.0
    v = np.array([[-1, f, 0], [1, f, 0], [-1, -f, 0], [1, -f, 0], [0, -1, f], [0, 1, f], [0, -1, -f], [0, 1, -f],
                  [f, 0, -1], [f, 0, 1], [-f, 0, -1], [-f, 0, 1]], np.float64)
    t = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int64)
    return v / np.linalg.norm(v[0]), t
