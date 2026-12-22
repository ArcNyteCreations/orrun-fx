# SPDX-License-Identifier: GPL-3.0-or-later
"""A crack that runs through the ground along a drawn path (Breakable.fissure; docs/DESTRUCTION.md).

The way films do it: the crack is steered, what it breaks is simulated. The path is a smooth curve through the points
given; the last is where the crack ends. The ground is cut finely along it and coarsely away from it, and waits, held
still. From the start frame on a front runs along the path. Where it passes, the glue lets go, the middle drops away and
the edges are thrown up and apart: one push each, and from then on only the solver moves them. The ground further than
``reach`` from the path never moves."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

FADE_OUT = 0.35  # the crack is this share of its width at its end,
FADE_IN = 0.55  # and this where it starts


@dataclass(frozen=True)
class Fissure:
    path: tuple = field(default=())  # world points of the curve [m], on the ground's surface; the last is the target
    start: float = 1.0  # frame the crack starts on
    speed: float = 8.0  # m/s along the path, once under way
    ease: float = 0.25  # s it takes to get up to speed, and to slow down at the target
    width: float = 0.35  # m, how wide it opens in the middle of its run
    reach: float = 0.0  # m to each side that may move; 0: 2.2 widths
    depth: float = 0.0  # m the middle can fall below the ground's underside; 0: 3 widths
    jag: float = 0.35  # how far it strays from the path, in widths
    branches: int = 4  # side cracks
    lift: float = 0.12  # m the edges are thrown up
    burst: float = 0.0  # m round the start that cracks as it starts; 0: 2 widths

    @property
    def far(self) -> float:
        return self.reach or 2.2 * self.width

    @property
    def pit(self) -> float:
        return self.depth or 3.0 * self.width

    @property
    def shock(self) -> float:
        return self.burst or 2.0 * self.width


def parse(text: str) -> Fissure | None:
    """``Breakable.fissure`` (JSON) checked and read; "" is none. Raises ValueError with the reason."""
    if not text:
        return None
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"fissure is not valid JSON: {e}") from None
    names = {f.name for f in fields(Fissure)}
    if not isinstance(d, dict) or set(d) - names:
        raise ValueError(f"fissure takes only {sorted(names)}")
    try:
        path = tuple(tuple(float(c) for c in p) for p in d.get("path", ()))
        rest: dict[str, Any] = {k: int(v) if k == "branches" else float(v) for k, v in d.items() if k != "path"}
    except (TypeError, ValueError):
        raise ValueError("fissure: path is a list of [x, y, z] points, everything else a number") from None
    if len(path) < 2 or any(len(p) != 3 for p in path) or not np.isfinite(path).all():
        raise ValueError("fissure needs a path of at least two [x, y, z] points")
    if np.linalg.norm(np.diff(np.array(path)[:, :2], axis=0), axis=1).min() < 1e-4:
        raise ValueError("fissure: two points of the path are in the same place")
    f = Fissure(path, **rest)
    if not np.isfinite(list(rest.values())).all():
        raise ValueError("fissure: numbers must be finite")
    if f.speed <= 0 or f.width <= 0:
        raise ValueError("fissure: speed and width must be above 0")
    low = [k for k in ("ease", "reach", "depth", "jag", "lift", "burst", "start") if getattr(f, k) < 0]
    if low:
        raise ValueError(f"fissure: {low[0]} must not be negative")
    if not 0 <= f.branches <= 40:
        raise ValueError("fissure: branches must be from 0 to 40")
    return f


def text(f: Fissure) -> str:
    return json.dumps({k: v for k, v in asdict(f).items() if k == "path" or v != getattr(Fissure, k)})


def block_under(blocks, start) -> str | None:
    """The name of the breakable that ``start`` lies over (seen from above; the highest one), or None."""
    from .build import world_mesh

    best = None
    for b in blocks:
        v = world_mesh(b)[0]
        lo, hi = v.min(0), v.max(0)
        if (lo[:2] <= start[:2]).all() and (hi[:2] >= start[:2]).all() and (best is None or hi[2] > best[0]):
            best = (hi[2], b.name)
    return best and best[1]


def curve(points, step: float) -> np.ndarray:
    """A smooth curve through ``points`` (centripetal Catmull-Rom: no loops or overshoot), a point every ``step``."""
    p = np.asarray(points, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:], strict=True):
        t = np.cumsum([0.0, *(np.linalg.norm(v) ** 0.5 for v in (b - a, c - b, d - c))])
        u = np.linspace(t[1], t[2], max(8, int(4 * np.linalg.norm(c - b) / step)), endpoint=False)[:, None]
        a1, a2, a3 = (((t[i + 1] - u) * x + (u - t[i]) * y) / (t[i + 1] - t[i]) for i, (x, y) in enumerate(((a, b), (b, c), (c, d))))
        b1, b2 = ((t[2] - u) * a1 + (u - t[0]) * a2) / (t[2] - t[0]), ((t[3] - u) * a2 + (u - t[1]) * a3) / (t[3] - t[1])
        out.append(((t[2] - u) * b1 + (u - t[1]) * b2) / (t[2] - t[1]))
    q = np.concatenate([*out, p[-2:-1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, q[:, k]) for k in range(3)], 1)


@dataclass
class Line:
    """One crack seen from above: the main one, or a branch."""

    at: np.ndarray  # (n, 2)
    s: np.ndarray  # (n,) length along it
    when: np.ndarray  # (n,) seconds after the start that the front is there
    half: np.ndarray  # (n,) half its width
    main: bool


def travel(f: Fissure, length: float, s) -> np.ndarray:
    """Seconds after the start at which the front has gone ``s`` metres: up to speed over ``ease``, down again at the end."""
    s = np.clip(np.asarray(s, float), 0.0, length)
    if f.ease <= 0:
        return s / f.speed
    a = f.speed / f.ease
    ramp = min(0.5 * f.speed * f.ease, 0.5 * length)  # (a short path never gets up to speed)
    v = np.sqrt(2 * a * ramp)
    t1, flat = v / a, (length - 2 * ramp) / v
    end = 2 * t1 + flat
    return np.where(s < ramp, np.sqrt(2 * s / a), np.where(s <= length - ramp, t1 + (s - ramp) / v, end - np.sqrt(2 * (length - s) / a)))


def lines(f: Fissure, seed: int) -> list[Line]:
    """The main crack and its branches, as they will run (the same for the same path and seed)."""
    rng = np.random.default_rng((int(seed), 0xF155))
    step = 0.5 * f.width
    c = curve(f.path, step)[:, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    length = float(s[-1])
    u = s / length
    side = np.gradient(c, axis=0)
    side = np.stack([-side[:, 1], side[:, 0]], 1) / np.maximum(np.linalg.norm(side, axis=1), 1e-12)[:, None]
    # it strays in kinks, never at its two ends: it starts under the foot and ends on the mark
    kinks = max(3, int(length / (1.6 * f.width)) + 1)
    stray = np.interp(u, np.linspace(0, 1, kinks), rng.uniform(-1, 1, kinks)) * f.jag * f.width
    c = c + side * (stray * np.minimum(1.0, 4 * np.minimum(u, 1 - u)))[:, None]
    grow = np.where(u < 0.3, FADE_IN + (1 - FADE_IN) * u / 0.3, np.where(u > 0.6, 1 - (1 - FADE_OUT) * (u - 0.6) / 0.4, 1.0))
    out = [Line(c, s, travel(f, length, s), 0.5 * f.width * grow, True)]
    for k in range(int(f.branches)):
        i = int(np.clip((k + 0.5 + 0.35 * rng.uniform(-1, 1)) / max(f.branches, 1), 0.08, 0.9) * (len(c) - 1))
        ahead = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        turn = np.radians(rng.uniform(35, 65)) * (1 if (k + int(seed)) % 2 else -1)
        long = rng.uniform(1.8, 3.6) * f.width
        n = max(3, int(np.ceil(long / step)) + 1)
        a = np.arctan2(ahead[1], ahead[0]) + turn + np.cumsum(rng.uniform(-0.35, 0.35, n))
        hop = long / (n - 1)
        b = c[i] + np.concatenate([[[0, 0]], np.cumsum(np.stack([np.cos(a[1:]), np.sin(a[1:])], 1) * hop, 0)])
        d = np.arange(n) * hop
        out.append(Line(b, d, out[0].when[i] + d / (0.6 * f.speed), 0.22 * f.width * np.linspace(1.0, 0.3, n), False))
    return out


def _to_line(p: np.ndarray, line: Line) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point (N, 2): how far it is from the line, where on it (a share of its index) and on which side (1, -1)."""
    a, d = line.at[:-1], np.diff(line.at, axis=0)
    r = p[:, None] - a[None]
    t = np.clip((r * d).sum(2) / np.maximum((d**2).sum(1), 1e-20), 0.0, 1.0)
    away = r - t[:, :, None] * d
    dist = np.linalg.norm(away, axis=2)
    k = np.argmin(dist, axis=1)
    i = np.arange(len(p))
    cross = d[k, 0] * away[i, k, 1] - d[k, 1] * away[i, k, 0]
    return dist[i, k], k + t[i, k], np.where(cross >= 0, 1.0, -1.0)


def seeds(f: Fissure, seed: int, lo, hi) -> np.ndarray:
    """Where the ground's pieces are centred: rows beside the cracks, wider apart the further away. ``lo``, ``hi``: the
    solid's bounds."""
    rng = np.random.default_rng((int(seed), 0x5EED))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    rows, gap = [], []

    def put(p, spacing):
        rows.append(p)
        gap.append(np.full(len(p), spacing))

    for line in lines(f, seed):
        n = len(line.at)
        side = np.gradient(line.at, axis=0)
        side = np.stack([-side[:, 1], side[:, 0]], 1) / np.maximum(np.linalg.norm(side, axis=1), 1e-12)[:, None]
        for out, spacing in ((0.5, 0.75), (1.5, 0.8), (2.7, 1.3), (4.4, 2.0)) if line.main else ((0.8, 0.45), (2.4, 0.7)):
            for way in (1, -1):
                pick = np.arange(0.0, n - 1e-9, 2 * spacing)
                pick = np.clip(pick + rng.uniform(-0.35, 0.35, len(pick)) * 2 * spacing, 0, n - 1)
                at = lambda a: np.stack([np.interp(pick, np.arange(n), a[:, k]) for k in range(2)], 1)  # noqa: B023,E731
                half = np.interp(pick, np.arange(n), line.half)
                off = half * out * way * rng.uniform(0.85, 1.15, len(pick))
                put(at(line.at) + at(side) * off[:, None], spacing * f.width)
    c = np.asarray(f.path[0][:2])  # rings where it is struck
    for r, n in ((0.3, 5), (0.65, 8), (1.0, 11)):
        a = 2 * np.pi * (np.arange(n) + rng.uniform(-0.25, 0.25, n)) / n
        put(c + np.stack([np.cos(a), np.sin(a)], 1) * r * f.shock, 0.45 * f.shock)
    far = max(2.5 * f.width, float((hi - lo)[:2].max()) / 14)
    g = [np.arange(lo[k] + 0.5 * far, hi[k] + 0.499 * far, far) for k in (0, 1)]
    grid = np.asarray(np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2), float)
    put(grid + rng.uniform(-0.3, 0.3, grid.shape) * far, far)
    p, w = np.concatenate(rows), np.concatenate(gap)
    ok = ((p > lo[:2]) & (p < hi[:2])).all(1)
    p, w = p[ok], w[ok]
    keep: list[int] = []  # first come (the main crack's), and none too near one kept
    for i in range(len(p)):
        if not keep or (np.linalg.norm(p[keep] - p[i], axis=1) > 0.55 * np.minimum(w[keep], w[i])).all():
            keep.append(i)
    p, w = p[keep], w[keep]
    tall = hi[2] - lo[2]
    out = []
    for q, s in zip(p, w, strict=True):
        n = int(np.clip(round(tall / (1.3 * s)), 1, 4))
        z = lo[2] + tall * (np.arange(n) + 0.5 + rng.uniform(-0.2, 0.2, n)) / n
        out += [(*(q + rng.uniform(-0.12, 0.12, 2) * s), h) for h in z]
    return np.array(out)


@dataclass
class Cues:
    """When things happen, in seconds (inf: never): per piece the moment it is let go and the velocity it then gets, per
    facet the moment its glue goes."""

    piece: np.ndarray
    kick: np.ndarray  # (P, 6)
    facet: np.ndarray


def cues(f: Fissure, seed: int, fr, fps: float, gravity: float = 9.81) -> Cues:
    """What the front does to the pieces of a fracture made from ``seeds``."""
    rng = np.random.default_rng((int(seed), 0xC0E))
    n = len(fr.pieces)
    c = np.array([p.centre for p in fr.pieces])
    top = max(float((p.vertices[:, 2] + p.centre[2]).max()) for p in fr.pieces)
    begin = max(f.start, 0.0) / fps
    all_ = lines(f, seed)
    when, kick, near = np.full(n, np.inf), np.zeros((n, 6)), np.full(n, np.inf)
    for line in all_:
        d, i, way = _to_line(c[:, :2], line)
        half = np.interp(i, np.arange(len(line.at)), line.half)
        t = np.interp(i, np.arange(len(line.at)), line.when)
        reach = f.far * half / (0.5 * f.width) if line.main else 2.6 * half
        mine = (d < reach) & (d / np.maximum(half, 1e-9) < near) if not line.main else d < reach
        j = np.clip(i.astype(int), 0, len(line.at) - 2)
        run = np.diff(line.at, axis=0)[j]
        run = run / np.maximum(np.linalg.norm(run, axis=1, keepdims=True), 1e-12)
        out = np.stack([-run[:, 1], run[:, 0]], 1) * way[:, None]
        for k in np.flatnonzero(mine):
            x = d[k] / half[k]
            near[k] = min(near[k], x)
            deep = np.clip((top - c[k, 2]) / f.width, 0.0, 1.5)
            if x < 1.0 and line.main:  # the middle falls away
                when[k] = t[k]
                kick[k] = [*rng.uniform(-0.15, 0.15, 2), -rng.uniform(0.5, 1.2), *rng.uniform(-1.5, 1.5, 3)]
                continue
            share = np.clip(1.0 - (d[k] - half[k]) / max(reach[k] - half[k], 1e-9), 0.0, 1.0)  # least at the reach
            up = np.sqrt(2 * gravity * f.lift * share * rng.uniform(0.4, 1.2)) * (1.0 - 0.5 * deep / 1.5) * (1.0 if line.main else 0.5)
            when[k] = t[k] + 0.004 + 0.03 * (1 - share)
            spin = np.array([-out[k, 1], out[k, 0], 0.0]) * up / max(1.5 * f.width, 1e-6)  # its inner side comes up
            kick[k, :3] = [*(out[k] * 0.35 * up), up]
            kick[k, 3:] = -spin * rng.uniform(0.3, 1.1)
    r = np.linalg.norm(c[:, :2] - np.array(f.path[0][:2]), axis=1)
    hit = r < f.shock
    for k in np.flatnonzero(hit & ~np.isfinite(when)):  # round the foot: cracked and heaved a little, not thrown
        when[k] = r[k] / (4 * f.speed)
        away = (c[k, :2] - np.array(f.path[0][:2])) / max(r[k], 1e-9)
        up = np.sqrt(2 * gravity * 0.35 * f.lift) * (1 - r[k] / f.shock) * rng.uniform(0.5, 1.0)
        kick[k, :3] = [*(0.2 * up * away), up]
        kick[k, 3:] = np.array([away[1], -away[0], 0.0]) * up / f.width
    # glue: gone between pieces that part; between two that stay it holds
    a = np.array([q.a for q in fr.facets], int)
    b = np.array([q.b for q in fr.facets], int)
    glue = np.minimum(when[a], when[b]) if len(a) else np.zeros(0)
    return Cues(when + begin, kick, glue + begin)
