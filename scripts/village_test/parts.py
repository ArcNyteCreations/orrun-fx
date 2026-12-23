# SPDX-License-Identifier: GPL-3.0-or-later
"""Shapes of the test house's parts, each made once and placed many times: walling stones, hewn beams, slates, straw, boards, pegs.
Everything is made from numbers here; nothing is a scan. Metres; z is up. ``at`` is the place on the part, ``nr`` its smooth facing."""

from __future__ import annotations

import numpy as np
from skimage.measure import marching_cubes

from orrunfx.core import texture_math as TM
from orrunfx.core.geometry import Geometry


def noise(p, scale=1.0, octaves=3, seed=0.0):
    """Smooth noise about -1 to 1 at (n, 3) places."""
    p = np.asarray(p, float).reshape(-1, 3) * scale + np.array([seed * 13.7, seed * 7.1, seed * 3.3])
    out, a = np.zeros(len(p)), 1.0
    for _ in range(octaves):
        q = np.column_stack([p, np.zeros(len(p))]).astype(np.float32)
        out += a * TM.snoise(q, 3)
        p, a = p * 2.03 + 5.1, a * 0.5
    return out


def normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.column_stack([np.bincount(T.ravel(), np.repeat(n[:, k], 3), len(P)) for k in range(3)])
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def solid(P, T, at=None, nr=None, **attrs) -> Geometry:
    g = Geometry.from_polys(P, np.asarray(T))
    g.set_attrib("point", "at", P if at is None else at)
    g.set_attrib("point", "nr", normals(np.asarray(P, float), np.asarray(T)) if nr is None else nr)
    for k, v in attrs.items():
        g.set_attrib("point", k, v)
    return g


def grid_tris(nu, nv, wrap_v=False):
    """Triangles of an nu x nv lattice (row = u)."""
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv if wrap_v else nv - 1), indexing="ij")
    a, b = i * nv + j, i * nv + (j + 1) % nv
    c, d = a + nv, b + nv
    return np.concatenate([np.stack([a, c, d], -1).reshape(-1, 3), np.stack([a, d, b], -1).reshape(-1, 3)])


def stone(size, seed, cell=0.005, rounding=0.022, rough=1.0, chips=16) -> Geometry:
    """A roughly squared walling stone: a box with its corners knocked off along random planes, split faces and small pits. It is
    made as a field and turned into triangles. Its front is -y."""
    rng = np.random.default_rng(seed)
    h = np.asarray(size, float) / 2
    ax = [np.arange(-a - 4 * cell, a + 4.5 * cell, cell) for a in h]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    p = X.reshape(-1, 3)
    slow = noise(p, 7.0, 2, seed) * 0.010 * rough
    q = p.copy()
    # faces that are not square to each other
    q[:, 0] *= 1 + 0.35 * rng.uniform(-1, 1) * p[:, 2] + 0.25 * rng.uniform(-1, 1) * p[:, 1]
    q[:, 2] *= 1 + 0.30 * rng.uniform(-1, 1) * p[:, 0]
    d = np.abs(q) - (h - rounding)
    f = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - rounding
    for _ in range(chips):
        n = rng.normal(size=3)
        n[1] *= 0.8
        n /= np.linalg.norm(n)
        reach = np.abs(n) @ h
        if np.sort(np.abs(n))[1] < 0.25:
            continue
        cut = p @ n - reach * rng.uniform(0.80, 0.94)
        k = 0.006
        f = np.log(np.exp(np.clip(f / k, -60, 60)) + np.exp(np.clip(cut / k, -60, 60))) * k
    bed = noise(p * [1.0, 1.0, 3.5], 14.0, 3, seed + 3) * 0.0035 * rough  # the stone's own layers
    pits = np.maximum(noise(p, 45.0, 2, seed + 9) - 0.25, 0) * 0.005 * rough
    f = f + slow + bed + pits
    P, T, _, _ = marching_cubes(f.reshape(X.shape[:3]), 0.0)
    P = P * cell - (h + 4 * cell)
    T = T[:, ::-1] if np.einsum("ij,ij->", np.cross(P[T[:, 1]], P[T[:, 2]]), P[T[:, 0]]) < 0 else T
    P -= 0.5 * (P.min(0) + P.max(0))
    return solid(P, T)


def _tube(path_x, radius_fn, around, bend=None):
    """A closed tube along x: ``radius_fn(x, turn)`` gives (y, z)."""
    nu = len(path_x)
    t = np.arange(around) / around
    X, A = np.meshgrid(path_x, t, indexing="ij")
    y, z = radius_fn(X.ravel(), A.ravel())
    P = np.column_stack([X.ravel(), y, z])
    T = grid_tris(nu, around, True)
    return P, T, np.column_stack([X.ravel(), A.ravel()])


def _square(turn, half, corner):
    """Points round a rounded square (superellipse) and how near an edge of it each is."""
    a = 2 * np.pi * turn
    c, s = np.cos(a), np.sin(a)
    k = 7.0
    r = (np.abs(c) ** k + np.abs(s) ** k) ** (-1 / k)
    return r * c * half, r * s * half


def beam(seed, length=2.0, thick=0.2, bow=0.0, along=260, around=184, checks=5) -> Geometry:
    """A hewn oak beam along x: flat adze facets, wany edges, drying cracks that run with the grain, sawn ends."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-length / 2, length / 2, along)
    cr = [(rng.uniform(0, 1), rng.uniform(-0.5, 0.5) * length, rng.uniform(0.25, 0.9) * length, rng.uniform(0.006, 0.016), rng.integers(1000)) for _ in range(checks)]

    def r(X, A):
        y, z = _square(A, thick / 2, 0)
        p = np.column_stack([X, y, z])
        g = 1 + 0.035 * noise(p * [1.2, 5, 5], 1.0, 2, seed)  # wany
        facet = noise(np.column_stack([X * 9, np.floor(A * 8) * 3.1, np.round(A * 4)]), 1.0, 1, seed + 2)
        d = -0.0022 * np.abs(facet) - 0.0011 * np.abs(noise(p * [3, 160, 160], 1.0, 2, seed + 4))
        for a0, x0, L, deep, k in cr:
            wander = 0.010 * noise(np.column_stack([X * 3, np.full_like(X, k), 0 * X]), 1.0, 2)
            off = np.abs((A - a0 - wander + 0.5) % 1 - 0.5) * 4 * thick
            fade = np.clip(1 - np.abs(X - x0) / (0.5 * L), 0, 1) ** 0.5
            d -= deep * fade * np.exp(-(off / 0.0032) ** 2)
        R = np.hypot(y, z)
        k = g + d / np.maximum(R, 1e-6)
        return y * k, z * k

    P, T, ua = _tube(x, r, around)
    ends, Pt, at = [], [P], [np.column_stack([ua[:, 0], ua[:, 1], np.zeros(len(P))])]
    n = len(P)
    rings = 14
    for side, row in ((-1, 0), (1, along - 1)):
        rim = P[row * around:(row + 1) * around]
        s = np.linspace(1, 0.0, rings)[:, None, None]
        c = rim.mean(0)
        q = (c + s * (rim - c)).reshape(-1, 3)
        rr = np.repeat(s.ravel(), around)
        star = np.exp(-((np.abs((np.tile(np.arange(around) / around, rings) * 3 + 0.2 * rr) % 1 - 0.5) * rr * 0.2) / 0.004) ** 2) * (rr > 0.05)
        q[:, 0] -= side * (0.007 * star * (1 - rr * 0.6) + 0.004 * rr**10 + 0.001 * noise(q, 90, 2, seed))
        t = grid_tris(rings, around, True)
        ends.append((t if side < 0 else t[:, ::-1])[:, ::-1] + n)
        Pt.append(q)
        at.append(np.column_stack([rr, np.tile(np.arange(around) / around, rings), np.ones(len(q))]))
        n += len(q)
    P, T, at = np.concatenate(Pt), np.concatenate([T, *ends]), np.concatenate(at)
    if bow:
        P[:, 2] += bow * (1 - (2 * P[:, 0] / length) ** 2) * length
    T = T if _outward(P, T) else T[:, ::-1]
    return solid(P, T, at)


def _outward(P, T):
    return np.einsum("ij,ij->i", np.cross(P[T[:, 0]], P[T[:, 1]]), P[T[:, 2]]).sum() > 0


def board(seed, size=(1.0, 0.2, 0.03), nx=200, ny=44) -> Geometry:
    """A plank along x, its broad face up: worn edges, raised grain, a split at an end."""
    rng = np.random.default_rng(seed)
    L, W, H = size
    u, v = np.linspace(-0.5, 0.5, nx), np.linspace(-0.5, 0.5, ny)
    U_, V_ = (a.ravel() for a in np.meshgrid(u, v, indexing="ij"))
    p = np.column_stack([U_ * L, V_ * W, 0 * U_])
    edge = np.minimum(1, np.minimum((0.5 - np.abs(V_)) * W, (0.5 - np.abs(U_)) * L) / 0.004)
    p[:, 1] += (np.abs(V_) > 0.44) * np.sign(V_) * 0.0022 * noise(p * [5, 0, 0] + [0, np.sign(V_).mean(), 0], 1, 2, seed)
    grain = 0.0010 * noise(p * [2.0, 130, 1], 1, 2, seed + 1) + 0.0012 * noise(p * [2, 9, 1], 1, 2, seed + 2)
    split = np.zeros(len(p))
    for _ in range(3):
        y0, s, ln = rng.uniform(-0.35, 0.35) * W, rng.choice([-1, 1]), rng.uniform(0.1, 0.45) * L
        far = (0.5 * L - s * p[:, 0])
        split += np.exp(-((p[:, 1] - y0 - 0.004 * np.sin(p[:, 0] * 9)) / 0.0024) ** 2) * np.clip(1 - far / ln, 0, 1) * 0.008
    z = H / 2 * (0.55 + 0.45 * np.sqrt(edge)) + grain - split
    top = np.column_stack([p[:, 0], p[:, 1], z])
    bot = np.column_stack([p[:, 0], p[:, 1], -H / 2 * (0.55 + 0.45 * np.sqrt(edge)) + grain[::-1]])
    n, t = nx * ny, grid_tris(nx, ny)
    i = np.arange(nx * ny).reshape(nx, ny)
    loop = np.concatenate([i[:, 0], i[-1, 1:], i[-2::-1, -1], i[0, -2:0:-1]])
    nxt = np.roll(loop, -1)
    side = np.concatenate([np.stack([loop, nxt, nxt + n], 1), np.stack([loop, nxt + n, loop + n], 1)])[:, ::-1]
    P, T = np.concatenate([top, bot]), np.concatenate([t, t[:, ::-1] + n, side])
    T = T if _outward(P, T) else T[:, ::-1]
    return solid(P, T, np.concatenate([np.column_stack([U_ * L, V_ * W, 0 * U_]), np.column_stack([U_ * L, V_ * W, 1 + 0 * U_])]))


def slate(seed, size=(0.26, 0.42, 0.011), nx=56, ny=88) -> Geometry:
    """A riven slate, its tail towards -y: chipped edges, flakes that came away."""
    rng = np.random.default_rng(seed)
    g = board(seed, size, 3, 3)
    W, L, H = size
    u, v = np.linspace(-0.5, 0.5, nx), np.linspace(-0.5, 0.5, ny)
    U_, V_ = (a.ravel() for a in np.meshgrid(u, v, indexing="ij"))
    chip = lambda s, k: 0.0022 * noise(np.column_stack([s * 30, 0 * s + k, 0 * s]), 1, 3, seed) + 0.004 * np.maximum(noise(np.column_stack([s * 12, 0 * s + k, 0 * s]), 1, 2, seed + 5) - 0.35, 0)  # noqa: E731
    x = U_ * W - np.sign(U_) * (2 * np.abs(U_)) ** 6 * np.where(U_ > 0, chip(V_ * L, 1), chip(V_ * L, 2)) * 2
    y = V_ * L + (V_ < 0) * (2 * np.abs(V_)) ** 8 * np.abs(chip(U_ * W, 3)) * 3
    corner = rng.uniform(0, 0.03)
    y += np.maximum(0, corner - (U_ + 0.5) * W) * (V_ < -0.3) * (2 * np.abs(V_)) ** 6
    p = np.column_stack([x, y, 0 * x])
    step = np.zeros(len(p))
    for k in range(4):
        step += 0.0011 * np.tanh(14 * (noise(p, rng.uniform(6, 16), 2, seed + 20 + k) - rng.uniform(0.0, 0.5)))
    e = np.minimum(1, np.minimum((0.5 - np.abs(V_)) * L, (0.5 - np.abs(U_)) * W) / 0.006)
    warp = 0.004 * noise(p, 5, 1, seed + 40)
    z = H / 2 * (0.25 + 0.75 * e**0.7) + step + 0.0004 * noise(p, 160, 2, seed) + warp
    zb = -H / 2 * (0.25 + 0.75 * e) + warp
    n, t = nx * ny, grid_tris(nx, ny)
    i = np.arange(n).reshape(nx, ny)
    loop = np.concatenate([i[:, 0], i[-1, 1:], i[-2::-1, -1], i[0, -2:0:-1]])
    nxt = np.roll(loop, -1)
    side = np.concatenate([np.stack([loop, nxt, nxt + n], 1), np.stack([loop, nxt + n, loop + n], 1)])[:, ::-1]
    P = np.concatenate([np.column_stack([x, y, z]), np.column_stack([x, y, zb])])
    T = np.concatenate([t, t[:, ::-1] + n, side])
    del g
    return solid(P, T if _outward(P, T) else T[:, ::-1])


def straws(A, B, r, seed, bend=0.0, sides=3, mid=None) -> Geometry:
    """Stalks from ``A`` to ``B`` (n, 3), each a thin tube of its own shade (``straw``: along it, its number)."""
    rng = np.random.default_rng(seed)
    n = len(A)
    M = 0.5 * (A + B) + (rng.normal(size=(n, 3)) * bend if mid is None else mid)
    K = np.stack([A, M, B], 1)  # (n, 3, 3)
    d = B - A
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    u = np.cross(d, np.where(np.abs(d[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(d, u)
    a = 2 * np.pi * np.arange(sides) / sides + rng.uniform(0, 6.28, (n, 1))
    r = np.broadcast_to(r, (n,))
    ring = np.cos(a)[:, :, None] * u[:, None] + np.sin(a)[:, :, None] * w[:, None]  # (n, sides, 3)
    taper = np.array([1.0, 1.0, 0.9])
    P = (K[:, :, None] + (r[:, None, None, None] * taper[None, :, None, None]) * ring[:, None]).reshape(-1, 3)
    t = grid_tris(3, sides, True)
    cap = np.array([[6 + 0, 6 + k, 6 + k + 1] for k in range(1, sides - 1)]) if sides == 3 else np.array([[2 * sides, 2 * sides + k, 2 * sides + k + 1] for k in range(1, sides - 1)])
    t = np.concatenate([t, cap])
    m = 3 * sides
    T = (t[None] + (np.arange(n) * m)[:, None, None]).reshape(-1, 3)
    one = rng.random(n)
    at = np.column_stack([np.tile(np.repeat([0, 0.5, 1.0], sides), n), np.repeat(one, m), np.repeat(rng.random(n), m)])
    return solid(P, T, at, np.repeat(ring[:, None], 3, 1).reshape(-1, 3))


def thatch(seed, wide=0.46, long_=0.42, n=2600) -> Geometry:
    """A handful of combed straw lying on the roof: x across, y up the slope, z out. Butt ends point down the slope."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-wide / 2, wide / 2, n), rng.uniform(-long_ / 2, long_ / 2, n)
    L = rng.uniform(0.10, 0.30, n)
    lift = rng.beta(1.6, 3.0, n) * 0.030
    A = np.column_stack([x, y + L, lift - 0.055 * L / 0.2])  # the upper end is tucked under
    turn = rng.normal(0, 0.10, n) + 0.12 * np.sin(x * 9 + seed)
    B = np.column_stack([x + L * np.sin(turn), y, lift + rng.normal(0.004, 0.004, n)])
    loose = rng.random(n) < 0.012
    B[loose] += rng.normal(0, 0.03, (loose.sum(), 3)) + [0, 0, 0.02]
    return straws(A, B, rng.uniform(0.0011, 0.0023, n), seed, 0.004)


def eave(seed, wide=0.30, deep=0.30, n=8000, long_=0.30) -> Geometry:
    """The trimmed edge of the thatch, looking up at thousands of cut stalks. The cut is at y = 0, z runs through the thickness (0 = under)."""
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(-wide / 2, wide / 2, n), rng.uniform(0, deep, n)
    cut = 0.012 * noise(np.column_stack([x * 9, z * 9, 0 * x]), 1, 2, seed) + rng.normal(0, 0.004, n) - 0.02 * (z / deep - 0.5)
    round_ = 0.05 * np.maximum(0, z / deep - 0.7) / 0.3
    B = np.column_stack([x, cut + round_, z])
    A = np.column_stack([x + rng.normal(0, 0.02, n), np.full(n, long_), z * 0.96 + rng.normal(0, 0.012, n)])
    return straws(A, B, rng.uniform(0.0014, 0.0028, n), seed, 0.006, sides=5)


def ridge(seed, wide=0.40, slope=0.872665, reach=0.62, n=5200) -> Geometry:
    """Straw folded over the ridge: x along the ridge, z up, its top at 0."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-wide / 2, wide / 2, n)
    side = rng.choice([-1.0, 1.0], n)
    c, s = np.cos(slope), np.sin(slope)
    lift = rng.beta(1.4, 2.6, n) * 0.05
    start, end = rng.uniform(-0.03, 0.42, n), None
    end = np.minimum(start + rng.uniform(0.16, 0.34, n), reach + rng.normal(0, 0.008, n))

    def at(d, h):  # down the slope by d from the fold, rounded at the top
        dd = np.sqrt(d * d + 0.10**2)
        return np.column_stack([np.zeros(n), side * (np.maximum(d, -0.05) * c + h * s), -(dd * s - 0.10 * s) + h * c])

    A, B = at(start, lift - 0.03), at(end, lift)
    A[:, 0], B[:, 0] = x, x + rng.normal(0, 0.012, n)
    return straws(A, B, rng.uniform(0.0011, 0.0022, n), seed, 0.0, mid=0.004 * rng.normal(size=(n, 3)))


def rod(seed, length=1.0, r=0.006, bow=0.01, n=40, around=10) -> Geometry:
    """A split hazel rod along x."""
    x = np.linspace(-length / 2, length / 2, n)
    g = lambda X, A: ((r * (1 + 0.15 * noise(np.column_stack([X * 14, A * 6.28, 0 * X]), 1, 2, seed))) * np.cos(6.2832 * A) + bow * noise(np.column_stack([X * 3, 0 * X, 0 * X]), 1, 1, seed),  # noqa: E731
                      r * np.sin(6.2832 * A) + 0.5 * bow * noise(np.column_stack([X * 3, 0 * X + 9, 0 * X]), 1, 1, seed))
    P, T, ua = _tube(x, g, around)
    caps = [np.array([[0, k + 1, k] for k in range(1, around - 1)]), np.array([[0, k, k + 1] for k in range(1, around - 1)]) + (n - 1) * around]
    T = np.concatenate([T, *caps])
    return solid(P, T if _outward(P, T) else T[:, ::-1], np.column_stack([ua, 0 * x.repeat(around)]))


def log(seed, length=0.45, r=0.07) -> Geometry:
    """A firewood log along x; some are split in half or quarters."""
    rng = np.random.default_rng(seed)
    kind = seed % 3  # whole, half, quarter
    around, n = 72, 40
    x = np.linspace(-length / 2, length / 2, n)

    def g(X, A):
        a = 2 * np.pi * A
        c = np.column_stack([np.cos(a) * r, np.sin(a) * r])
        if kind:
            c[:, 1] = np.maximum(c[:, 1], -0.004)
        if kind == 2:
            c[:, 0] = np.maximum(c[:, 0], -0.004)
        k = 1 + 0.09 * noise(np.column_stack([X * 2.5, c * 14]), 1, 2, seed) + 0.03 * noise(np.column_stack([X * 9, c * 130]), 1, 2, seed)
        return c[:, 0] * k, c[:, 1] * k

    P, T, ua = _tube(x, g, around)
    bark = np.ones(len(P)) if not kind else (np.hypot(P[:, 1], P[:, 2]) > 0.8 * r).astype(float)
    at, n0 = [np.column_stack([ua[:, 0], ua[:, 1], 1 - bark])], len(P)
    Ps, Ts = [P], [T]
    for side, row in ((-1, 0), (1, n - 1)):
        rim = P[row * around:(row + 1) * around]
        c = rim.mean(0)
        s = np.linspace(1, 0, 8)[:, None, None]
        q = (c + s * (rim - c)).reshape(-1, 3)
        q[:, 0] += 0.002 * noise(q, 60, 2, seed)
        t = grid_tris(8, around, True)
        Ps.append(q)
        Ts.append((t if side < 0 else t[:, ::-1])[:, ::-1] + n0)
        at.append(np.column_stack([np.hypot(q[:, 1], q[:, 2]) / r, np.tile(np.arange(around) / around, 8), np.full(len(q), 2.0)]))
        n0 += len(q)
    del rng
    P, T = np.concatenate(Ps), np.concatenate(Ts)
    return solid(P, T if _outward(P, T) else T[:, ::-1], np.concatenate(at))


def sheet(corner, u, v, nu, nv, move=None, holes=(), keep=None) -> Geometry | None:
    """A flat piece of wall from ``corner`` along ``u`` and ``v`` (vectors), pushed out by ``move(P)``; ``holes``: (u0, u1, v0, v1) metres."""
    corner, u, v = (np.asarray(a, float) for a in (corner, u, v))
    Lu, Lv = np.linalg.norm(u), np.linalg.norm(v)
    a, b = np.linspace(0, 1, nu), np.linspace(0, 1, nv)
    for h in holes:  # the lattice meets the edges of the holes
        for s, L, i0 in ((a, Lu, 0), (b, Lv, 2)):
            for e in h[i0:i0 + 2]:
                k = np.argmin(np.abs(s - e / L))
                if 0 < k < len(s) - 1:
                    s[k] = e / L
    A, B = (x.ravel() for x in np.meshgrid(a, b, indexing="ij"))
    P = corner + A[:, None] * u + B[:, None] * v
    N = np.cross(u, v)
    N /= np.linalg.norm(N)
    T = grid_tris(nu, nv)
    m = np.column_stack([A[T].mean(1) * Lu, B[T].mean(1) * Lv])
    ok = np.ones(len(T), bool)
    for u0, u1, v0, v1 in holes:
        ok &= ~((m[:, 0] > u0) & (m[:, 0] < u1) & (m[:, 1] > v0) & (m[:, 1] < v1))
    if keep is not None:
        ok &= keep(m[:, 0], m[:, 1])
    T = T[ok]
    if not len(T):
        return None
    if move is not None:
        P = P + N * np.asarray(move(P)).reshape(-1, 1)
    used, T = np.unique(T, return_inverse=True)
    return solid(P[used], T.reshape(-1, 3))
