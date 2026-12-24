# SPDX-License-Identifier: GPL-3.0-or-later
"""A layout made into geometry: every building at the detail its distance needs, fences, walls and gates, the trodden ground, and what
stands about in yards and at doors (docs/VILLAGES.md)."""

from __future__ import annotations

import math

import numpy as np

from ..core.geometry import Geometry
from . import furnish as F
from . import looks as LK
from . import parts as S
from . import walls as W
from .age import wear
from .build import build
from .design import design
from .kit import OAK_OUT, Kit, assemble, named_rng, rot
from .layout import Layout, Place
from .walls import Wall

Z = np.array([0.0, 0.0, 1.0])
LEVELS = ("by distance", "far", "village", "hero")
NEAR = 170.0  # metres from the camera at which a building shows its stones


def made(place: Place, level: str, age=0.0, cause="time", seed=1, keep=(), fine=1.0, cache: dict | None = None):
    """The finished building of a place; the same design is made once."""
    d = place.design
    key = (id(d), level, round(float(age), 3), cause, tuple(keep))
    if cache is not None and key in cache:
        return cache[key]
    b = build(d, level, wear(d, age, cause, seed, keep) if age > 0 else None, fine=fine)
    if cache is not None:
        cache[key] = b
    return b


def village(o: Layout, level="by distance", eye=None, age=0.0, cause="time", uneven=0.3, keep=(), openness=0.25, fine=1.0, near=NEAR, props=True, heroes=(), ground="patch", cache=None, tick=None) -> Geometry:
    """``eye``: where the camera is (x, y[, z]); ``heroes``: names of buildings one goes into; ``uneven``: how much their age differs."""
    if level not in LEVELS:
        raise ValueError(f"the detail is one of {', '.join(LEVELS)}, not {level!r}")
    cache = {} if cache is None else cache
    items = []
    eye = None if eye is None else np.asarray(eye, float)[:2]
    for i, p in enumerate(o.places):
        if tick is not None:
            tick(i, len(o.places))
        if p.need.name in heroes:
            lv = "hero"
        elif level == "by distance":
            c = np.array(o.centre) if eye is None else eye
            lv = "village" if math.dist(c, (p.x, p.y)) < near else "far"
        else:
            lv = level
        rng = named_rng(o.s.seed, p.need.name, "age")
        a = float(np.clip(p.need.changes.get("age", age + uneven * age * (1 - age) * 2.0 * (rng.random() - 0.5) * 2), 0, 1)) if age > 0 else 0.0
        a = round(a * 16) / 16 if len(o.places) > 60 else a
        b = made(p, lv, a, cause, o.s.seed, keep, fine, cache)
        if b.hinges and openness > 0 and a < 0.6:
            pick = named_rng(o.s.seed, p.need.name, "open")
            much = {h[5]: (0.75 + 0.25 * pick.random()) * (pick.random() < openness * (3 if "shutter" in str(h[5]) else 1)) for h in b.hinges}
            b = b.opened(lambda n, much=much: much[n])
        items.append((b, p.R, (p.x, p.y, p.z)))
    k = Kit(o.s.seed, 0.25, False)
    if len(o.places) <= 1500:
        _fences(k, o, age)
        if props and age < 0.75:
            _clutter(k, o)
    items.append((k.built(), np.eye(3), (0, 0, 0)))
    if o.circuit is not None:
        items += _circuit(o, age, seed=o.s.seed, fine=fine)
    g = assemble(items, fine)
    if ground != "none":
        earth = soil(o, whole=ground == "whole")
        g = g if earth is None else Geometry.merge([g, earth])
    return g


# -- fences and what stands about -------------------------------------------------------------------------------------------------
def _fences(k: Kit, o: Layout, age) -> None:
    for i, (P, kind) in enumerate(o.fences):
        rng = k.part("fence", i)
        if age > 0.75:
            continue
        H = {"wattle": 1.05, "rail": 1.1, "wall": 0.95, "mud": 1.2}.get(kind, 1.0)
        for a, b in zip(P[:-1], P[1:], strict=True):
            L = math.dist(a, b)
            if L < 0.3:
                continue
            n = max(1, round(L / (2.2 if kind != "wall" else 3.0)))
            t = np.linspace(0, 1, n + 1)
            Q = a + (b - a) * t[:, None]
            z = o.height(Q[:, 0], Q[:, 1])
            R = np.column_stack([Q, z])
            if kind in ("wall", "mud"):
                line = lambda s, L=L, z=z, H=H: np.interp(np.asarray(s, float), np.linspace(0, L, len(z)), z) + H  # noqa: E731
                w = Wall(f"fence {i}", tuple(a), tuple(b), float(z.min()) - 0.15, float(z.max()) + H, "rubble" if kind == "wall" else "mud", 0.42, [], line, corner=(None, None), tone=tuple(o.style.stone), moss=0.8, foot=0.0, inset=0.0)
                W.make(k, w, mortar=(0.10, 0.09, 0.07), inside="walling", wash=np.asarray(o.style.wash) * 0.8)
                continue
            for j, q in enumerate(R):
                h = H * rng.uniform(1.0, 1.15)
                k.beam(q - Z * 0.25, q + Z * h, 0.085, up=(0, 1, 0), tone=OAK_OUT * rng.uniform(0.7, 1.0), moss=0.4)
                if j == len(R) - 1:
                    break
                e = R[j + 1]
                if kind == "rail" or age > 0.45 and rng.random() < age:
                    for f in (0.42, 0.85):
                        if rng.random() > 0.6 * age:
                            k.beam(q + Z * H * f, e + Z * H * f, 0.06, 0.10, tone=OAK_OUT * rng.uniform(0.7, 1.05), moss=0.3)
                else:  # woven rods
                    side = np.array([-(e - q)[1], (e - q)[0], 0]) / math.dist(e[:2], q[:2])
                    m = 13
                    for r in range(m):
                        f = 0.05 + (H - 0.1) * r / m
                        s = side * 0.03 * (1 if (r + j) % 2 else -1)
                        k.beam(q + s + Z * f, e + s + Z * (f + rng.normal(0, 0.01)), 0.045, 0.065, tone=OAK_OUT * rng.uniform(0.8, 1.35), moss=0.2)


def _clutter(k: Kit, o: Layout) -> None:
    """Casks, wood, troughs, hay and benches by the walls of the houses they belong to."""
    makers = {
        "smithy": (F.crate, F.trough), "tavern": (F.cask, F.bench, F.cask), "barn": (F.hay, F.trough), "farmhouse": (F.trough, F.cask, F.hay), "bakery": (F.sacks,), "granary": (F.sacks,),
        "storehouse": (F.crate, F.cask), "market hall": (F.crate, F.sacks), "workshop": (F.crate,), "manor": (F.bench, F.cask), "mill": (F.sacks,),
    }  # fmt: skip
    for p in o.places:
        if p.need.kind in ("well", "watchtower", "shrine", "temple") or not p.design.parts:
            continue
        rng = k.part("clutter", p.need.name)
        q = p.design.parts[0]
        g = p.design.people.scale
        want = [f for f in makers.get(p.need.kind, (F.cask, F.bench)) if rng.random() < 0.75]
        door = p.design.door or (0.0, q.y0)
        at = [x for x in np.arange(q.x0 + 0.8, q.x1 - 0.7, 1.9) if abs(x - door[0]) > 1.5]
        windows = [q.x0 + 0.5 * (h.a + h.b) for h in q.holes.get((0, 0), [])]
        rng.shuffle(at)
        for f, x in zip(want, at, strict=False):
            if f is not F.bench and any(abs(x - w) < 0.9 for w in windows):
                continue
            c = p.out(x, q.y0 - (0.50 if f is not F.hay else 1.0))
            z = float(o.height(np.array([c[0]]), np.array([c[1]]))[0])
            f(F.Spot(k, (*c, z), p.turn, g), *((1,) if f is F.cask and rng.random() < 0.5 else ()))


# -- the wall round it ------------------------------------------------------------------------------------------------------------
def _circuit(o: Layout, age, seed, fine) -> list:
    c = o.circuit
    items = []
    n = len(c.line)
    ring = np.vstack([c.line, c.line[:1]])
    pal = c.kind == "palisade"
    unit = 2.6 if pal else 6.0
    kinds = 4
    H = 3.0 if pal else 5.2
    thick = 1.3
    stock: dict = {}
    small = len(o.places) < 700

    def piece(i):
        if i not in stock:
            k = Kit(seed * 100 + i, 0.4, False)
            rng = k.part("circuit", i)
            if pal:
                for x in np.arange(0.12, unit, 0.235):
                    h = H * rng.uniform(0.94, 1.06)
                    d = 0.24 * rng.uniform(0.9, 1.1)
                    e = np.array([rng.normal(0, 0.03), rng.normal(0, 0.03), 0])
                    if rng.random() < 0.55 * max(0.0, age - 0.4) * 1.6:
                        h *= rng.uniform(0.15, 0.7)
                    turn = np.column_stack([Z + e, [0, 1.0, 0], [-1.0, 0, 0]]) @ rot(0, rng.uniform(0, 6.28))
                    k.add(f"log{rng.choice([2, 5])}", (x, 0, 0.5 * h - 0.3), turn, ((h + 0.6) / 0.45, d / 0.14, d / 0.14), OAK_OUT * rng.uniform(0.8, 1.15), 0.25, (h, d, d))
                k.beam((0, 0.18, 1.1), (unit, 0.18, 1.1), 0.12, tone=OAK_OUT)
                k.beam((0, 0.18, 2.2), (unit, 0.18, 2.2), 0.12, tone=OAK_OUT)
            else:
                lost = max(0.0, age - 0.5) * 1.5

                def top(u):
                    u = np.asarray(u, float)
                    base = H + np.where((u % 2.0) < 1.15, 0.75, 0.0)
                    return base if lost <= 0 else np.minimum(base, H * (1 - 0.7 * lost * (0.5 + 0.5 * np.sin(u * 1.1 + i * 2.0 + 3 * np.sin(u * 0.37 + i)))))

                w = Wall(f"wall {i}", (0, 0), (unit, 0), -1.4, H + 0.75, "rubble", thick, [], top, corner=(None, None), tone=tuple(np.asarray(o.style.stone) * 0.92), moss=0.55, foot=0.0, inset=0.0, ragged=lost > 0)
                W.make(k, w, mortar=o.style.mortar, inside="walling", skin=small)
            stock[i] = k.built()
        return stock[i]

    G = np.array([[g[0], g[1], g[4]] for g in c.gates]).reshape(-1, 3)
    rng = named_rng(seed, "circuit")
    house = None
    if not pal and len(G):
        house = design("gatehouse", o.s.folk, o.s.style or o.s.folk.style, 0.7, seed)
        gb = build(house, "village" if small else "far", wear(house, age, "time", seed) if age > 0 else None, fine=fine)
        half = house.box()[2] - 0.35
    for i in range(n):
        a, b = ring[i], ring[i + 1]
        if c.wet is not None and (c.wet[i] or c.wet[(i + 1) % n]):
            continue
        L = math.dist(a, b)
        u = (b - a) / L
        # stretches of this side that no gate cuts
        cuts = [(0.0, L)]
        for g in G:
            t = float((g[:2] - a) @ u)
            off = abs(float((g[:2] - a) @ np.array([-u[1], u[0]])))
            r = 0.5 * g[2] + 0.2 if pal else half
            if off < (1.0 if pal else 3.0) and -r < t < L + r:
                cuts = [q for lo, hi in cuts for q in ((lo, min(hi, t - r)), (max(lo, t + r), hi)) if q[1] - q[0] > 0.15]
        for lo, hi in cuts:
            m = max(1, round((hi - lo) / unit))
            for j in range(m):
                s0, s1 = lo + (hi - lo) * j / m, lo + (hi - lo) * (j + 1) / m
                P0, P1 = a + u * s0, a + u * s1
                z = o.height(np.array([P0[0], P1[0]]), np.array([P0[1], P1[1]]))
                k = (s1 - s0) / unit
                R = np.column_stack([[u[0] * k, u[1] * k, (z[1] - z[0]) / unit], [-u[1], u[0], 0.0], Z])
                items.append((piece(int(rng.integers(kinds))), R, (*P0, z[0])))
        if not pal and i % 3 == 0 and not (len(G) and np.hypot(*(G[:, :2] - a).T).min() < 12.0):  # a tower where the wall turns
            z = float(o.height(np.array([a[0]]), np.array([a[1]]))[0])
            items.append((_tower(o, seed, small, H, age, stock), np.array([[u[0], -u[1], 0], [u[1], u[0], 0], [0, 0, 1.0]]), (*a, z)))
    for g in c.gates:
        x, y, ux, uy, wide = g
        z = float(o.height(np.array([x]), np.array([y]))[0])
        out = np.array([x, y]) - o.centre
        f = np.array([uy, -ux])
        if f @ out < 0:
            f = -f
        turn = math.atan2(f[0], -f[1])
        if pal:
            k = Kit(seed + int(abs(x) * 7), 0.4, False)
            k.part("gate")
            h = 0.5 * wide
            for s in (-1, 1):
                k.beam((s * (h + 0.16), 0, -0.6), (s * (h + 0.16), 0, 4.0), 0.34, up=(0, 1, 0), tone=OAK_OUT)
                if age < 0.7:  # leaves stand open, inwards
                    for q in np.arange(0.12, h, 0.21):
                        k.plank((s * h, 0.2 + q, 1.45), Z, (1, 0, 0), (2.6, 0.2, 0.05), OAK_OUT)
                    for zz in (0.5, 2.3):
                        k.beam((s * (h - 0.06), 0.15, zz), (s * (h - 0.06), 0.15 + h, zz), 0.09, 0.12, tone=OAK_OUT)
            k.beam((-h - 0.7, 0, 3.75), (h + 0.7, 0, 3.75), 0.30, tone=OAK_OUT)
            items.append((k.built(), rot(2, turn), (x, y, z)))
        else:
            items.append((gb, rot(2, turn), (x, y, z)))
    return items


def _tower(o: Layout, seed, small, H, age, stock):
    if "tower" not in stock:
        k = Kit(seed + 9, 0.4, False)
        r, h = 2.3, (H + 2.2) * (1 - 0.5 * max(0.0, age - 0.6))
        q = [(-r, -r), (r, -r), (r, r), (-r, r)]
        for j in range(4):
            k.part("tower", j)
            w = Wall(f"tower {j}", q[j], q[(j + 1) % 4], -1.4, h + 0.7, "rubble", 0.8, [], lambda u, h=h: h + np.where((np.asarray(u, float) + 0.35) % 1.6 < 0.95, 0.7, 0.0), corner=(j % 2, j % 2), tone=tuple(np.asarray(o.style.stone) * 0.92), moss=0.55, foot=0.0)
            W.make(k, w, mortar=o.style.mortar, inside="walling", skin=small)
        k.part("tower floor")
        for x in np.arange(-r + 0.8, r - 0.7, 0.24):
            k.plank((x + 0.12, 0, h - 0.6), (0, 1, 0), Z, (2 * r - 1.4, 0.23, 0.05), OAK_OUT)
        stock["tower"] = k.built()
    return stock["tower"]


# -- the ground -------------------------------------------------------------------------------------------------------------------
def soil(o: Layout, whole=False, cell: float = 0.0, lift: float = 0.035) -> Geometry | None:
    """The trodden ground as a sheet: over a terrain only where people walk (its rim dives under the land), or ``whole``."""
    from ..core.look_nodes import put

    x0, y0, x1, y1 = o.box
    size = max(x1 - x0, y1 - y0)
    cell = cell or float(np.clip(size / 700, 0.3, 2.5))
    B = 32  # squares of this many cells; those with nothing in them are left out
    nx, ny = int((x1 - x0) / cell / B) + 1, int((y1 - y0) / cell / B) + 1
    Ps, Ts, wn, at = [], [], [], 0
    t = np.arange(B + 1) * cell
    T0 = S.grid_tris(B + 1, B + 1)
    X0, Y0 = np.meshgrid(t, t, indexing="ij")
    for i in range(nx):
        X = x0 + i * B * cell + X0
        for j in range(ny):
            Yg = y0 + j * B * cell + Y0
            w = o.worn(X, Yg)
            if not whole and w.max() < 0.02:
                continue
            Ps.append(np.stack([X, Yg], -1).reshape(-1, 2))
            wn.append(w.ravel())
            Ts.append(T0 + at)
            at += Ps[-1].shape[0]
    if not Ps:
        return None
    P, w, T = np.concatenate(Ps), np.concatenate(wn), np.concatenate(Ts)
    z = o.height(P[:, 0], P[:, 1])
    Q = np.column_stack([P, z])
    rough = S.noise(Q, 1.3, 3, 1)
    rise = lift if not whole else 0.0
    Q[:, 2] += (0.030 * rough * np.clip(w * 2, 0.3, 1)) + (rise * np.clip(w / 0.12, 0, 1) - 0.10 * (1 - np.clip(w / 0.06, 0, 1)) if not whole else 0)
    # wheels cut two ruts into the streets
    for way in o.ways:
        if way.kind != "street" or len(o.ways) > 400:
            continue
        from scipy.spatial import cKDTree

        tree = cKDTree(way.points[:, :2])
        d, k = tree.query(P, distance_upper_bound=0.5 * way.width)
        m = np.isfinite(d)
        k = np.clip(k[m], 1, len(way.points) - 2)
        u = way.points[k + 1, :2] - way.points[k - 1, :2]
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        e = P[m] - way.points[k, :2]
        off = np.abs(e[:, 0] * -u[:, 1] + e[:, 1] * u[:, 0])
        Q[m, 2] -= 0.06 * np.exp(-(((off - 0.72) / 0.17) ** 2))
    if not whole:
        T = T[(w[T] > 0.03).any(1)]
    used, T = np.unique(T, return_inverse=True)
    if not len(used):
        return None
    wet = np.clip(0.9 * S.noise(Q[used], 0.12, 2, 5) + 0.1, 0, 1) * (w[used] > 0.6)
    return put(S.solid(Q[used], T.reshape(-1, 3), worn=w[used], wet=wet), LK.look("street"))
