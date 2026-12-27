# SPDX-License-Identifier: GPL-3.0-or-later
"""Rivers: the ``river`` stage (docs/TERRAIN.md "Rivers").

A drawn line is where the river goes; it winds along it by itself. The bends grow the way real ones do (Howard and Knutson 1984:
a bend moves its bank outwards by its own curve and by the curves upstream of it, less the farther they are), and where
two of them meet the river cuts through and leaves the old bend behind as a crooked lake. The channel is laid into the land
at full resolution: a deep side at the outer bank, a bar of gravel at the inner one, a level floor beside it, and water that only
ever falls. With ``source`` "land" the rivers are the largest ones the erosion found.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fmath import bicubic, smoothstep
from .noise import fbm
from .shapes import Path, TerrainError, densify, parse_points

SOURCES = ("drawn", "land")
DEFAULTS: dict[str, Any] = {
    "source": "drawn", "points": "", "count": 6, "least": 2.0,  # land: how many rivers, and the km2 a stream drains to be one
    "width": 30.0, "mouth": 1.0,  # m across; how many times wider at its end
    "depth": 2.5, "bank": 1.2,  # m of water, and from the water up to the floor beside it
    "bends": 0.6, "old_bends": True, "floor": 260.0, "side": 220.0, "slope": 28.0,  # floor: m of level ground across; side: m over which it meets low ground; slope: degrees a side cut into a hill stands at
    "water": True, "seed": 1,
}  # fmt: skip
_CACHE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()
_BUSY: dict[str, threading.Lock] = {}


@dataclass
class Reach:
    """One river, or one old bend of it."""

    path: Path
    half: np.ndarray  # half the width at every point of the path
    level: np.ndarray  # the water's height there
    bend: np.ndarray  # -1 to 1: how hard it turns left
    valley: Path | None  # what the level floor lies along
    floor: tuple[float, float, float, np.ndarray] | None  # that floor's height as a grid: x0, y0, cell, heights
    age: float = 0.0  # 0: the river; to 1: an old bend, silted up
    pools: tuple[float, float, float, np.ndarray, np.ndarray] | None = None  # x0, y0, cell; lakes beside it that are gone, and the level of those it fills


def curvature(P: np.ndarray) -> np.ndarray:
    d1 = np.gradient(P, axis=0)
    d2 = np.gradient(d1, axis=0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum((d1 * d1).sum(1), 1e-12) ** 1.5


def _even(P: np.ndarray, step: float) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    q = np.linspace(0.0, s[-1], max(int(round(s[-1] / step)) + 1, 4))
    return np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], -1)


def wander(P: np.ndarray, width: float, bends: float, seed: int, reach: float) -> tuple[np.ndarray, list[tuple[np.ndarray, float]]]:
    """The line after its bends have grown, and the bends it cut off on the way (each with its age, 0 new to 1 old).
    It stays within about ``reach`` metres of the line it was given."""
    from scipy.signal import lfilter

    if bends <= 0 or len(P) < 4:
        return P, []
    step = 0.6 * width
    first, last = P[0].copy(), P[-1].copy()
    more = 28.0 * width  # bends drift down the river: they begin above its start and leave past its end
    a, b = P[0] - P[min(3, len(P) - 1)], P[-1] - P[max(len(P) - 4, 0)]
    P = np.concatenate([[first + a / max(np.linalg.norm(a), 1e-9) * more], P, [last + b / max(np.linalg.norm(b), 1e-9) * more]])
    guide = Path(P)
    P = _even(P, step)
    ends = P[0].copy(), P[-1].copy()
    n = np.gradient(P, axis=0)
    n = np.stack([-n[:, 1], n[:, 0]], -1) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    s = np.arange(len(P)) * step
    P = P + n * (0.8 * width * fbm(s, np.zeros_like(s), seed, 9.0 * width, 3, salt=211))[:, None]
    keep = np.exp(-step / (1.6 * width))  # how much of an upstream curve is still felt a point later (bends come out some 13 widths long)
    old: list[tuple[np.ndarray, float]] = []
    loose = np.zeros(0)
    turns = int(round(190 * bends))
    for k in range(turns):
        C = np.clip(curvature(P) * width, -0.7, 0.7)
        C = np.convolve(np.pad(C, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
        felt = lfilter([1.0 - keep], [1.0, -keep], C)
        go = -C + 2.5 * felt
        t = np.gradient(P, axis=0)
        n = np.stack([t[:, 1], -t[:, 0]], -1) / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]  # outwards of a left turn
        d, _s = guide.near(P[:, 0], P[:, 1])
        hold = smoothstep(reach, 0.55 * reach, d) if reach > 0 else 1.0
        along = np.minimum(np.arange(len(P)), np.arange(len(P))[::-1]) / 8.0
        if k % 4 == 0 or len(loose) != len(P):  # some of the ground gives way sooner: no two bends are alike
            loose = np.clip(1.0 + 1.3 * fbm(P[:, 0], P[:, 1], seed, 22.0 * width, 3, salt=239), 0.15, 1.9)
        P = P + n * (0.3 * width * loose * go * np.maximum(hold, 0.02) * np.clip(along, 0.0, 1.0))[:, None]
        P[0], P[-1] = ends
        P = _even(P, step)
        if k % 3 == 0:
            P, cut = _cut_off(P, 1.35 * width, step)
            old += [(c, k) for c in cut]  # type: ignore[misc]
    # the last wiggles come off
    for _ in range(2):
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    i, j = (int(np.argmin(np.hypot(*(P - q).T))) for q in (first, last))
    if j - i < 4:
        return np.stack([first, last]), []
    P = P[i : j + 1]
    n = np.arange(len(P))[:, None] * step / (6.0 * width)
    P = P + (first - P[0]) * np.exp(-n) + (last - P[-1]) * np.exp(-n[::-1])
    here = Path(np.stack([first, last]) if len(P) < 4 else P)
    return P, [(c, 1.0 - k / turns) for c, k in old if here.near(c[:, 0], c[:, 1])[0].min() < 6.0 * width]


def _cut_off(P: np.ndarray, near: float, step: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Where the river comes back to itself it takes the short way."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    apart = int(4 * near / step)
    out = []
    while True:
        pairs = cKDTree(P).query_pairs(near, output_type="ndarray")
        pairs = pairs[np.abs(pairs[:, 1] - pairs[:, 0]) > apart] if len(pairs) else pairs
        if not len(pairs):
            return P, out
        i, j = np.sort(pairs[np.argmax(np.abs(pairs[:, 1] - pairs[:, 0]))])
        out.append(P[i : j + 1].copy())
        P = np.concatenate([P[: i + 1], P[j:]])


def _falls(z: np.ndarray, s: np.ndarray) -> np.ndarray:
    """A level that never rises along the way, as even as the land allows."""
    z = np.minimum.accumulate(z)
    from scipy.ndimage import gaussian_filter1d

    k = max(len(z) / 40.0, 1.0)
    return np.minimum.accumulate(gaussian_filter1d(z, k, mode="nearest")) - 1e-4 * s


def _across(P: np.ndarray, far: float, ground) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The land on a line across the way at each of its points, ``far`` metres to both sides: heights, how far aside, and which way that is."""
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    off = np.linspace(-far, far, 9)
    aside = np.stack([-t[:, 1], t[:, 0]], -1)
    return ground(P[:, 0] + aside[:, 0] * off[:, None], P[:, 1] + aside[:, 1] * off[:, None]), off, aside


def _in_its_bed(P: np.ndarray, far: float, ground) -> np.ndarray:
    """A stream the land made, moved to the lowest ground beside it (evening its way out had cut its corners)."""
    from scipy.ndimage import gaussian_filter1d

    h, off, aside = _across(P, far, ground)
    return P + aside * gaussian_filter1d(off[np.argmin(h, axis=0)], 1.5, mode="nearest")[:, None]


def _reaches(line: np.ndarray, widths: np.ndarray | None, s: dict, ground, seed: int, sea: float | None = None, across=(), end: float = -np.inf) -> list[Reach]:
    w = float(s["width"])
    P = densify(line, max(w * 0.5, 0.5)) if widths is None else _in_its_bed(line, 2.0 * float(widths.max()), ground)
    base = Path(P)
    if widths is None:  # the floor lies as low as the land across it does, wherever the line was drawn
        own = next((f for f in across if f["points"] == s["points"]), None)
        z = np.quantile(_across(base.points, 0.5 * max(float(s["floor"]), 2 * w), ground)[0], 0.3, axis=0)
        if own:  # the erosion kept its valley at these heights
            kept = np.array([float(v) for v in str(own["levels"]).split()])
            z = np.interp(base.s / base.length, np.linspace(0.0, 1.0, len(kept)), kept)
        for f in () if own else across:  # a valley drawn across it later doesn't take it down: it fills up to the river (``_pools``)
            v = Path(densify(parse_points(str(f["points"])), max(w, 1.0)))
            there = np.isfinite(v.near(base.points[:, 0], base.points[:, 1], 0.5 * float(f["width"]) + 0.8 * float(f["soft"]))[0])
            if there.any() and not there.all():
                z = np.where(there, np.maximum(z, np.interp(base.s, base.s[~there], z[~there])), z)
    else:
        z = _across(base.points, 0.5 * float(widths.max()), ground)[0].min(0)
    floor = _falls(z, base.s)
    if sea is not None:  # it runs into the sea, not under it
        floor = np.maximum(floor, sea + float(s["bank"]))
    if np.isfinite(end):  # it meets the river or the lake it ends in, neither under it nor over a step
        left, foot = np.maximum(base.length - base.s - 2.5 * w, 0.0), end + float(s["bank"])  # (down there already where it comes to the other's bank)
        steep = max(0.1, 1.5 * float((np.maximum(floor - foot, 0.0) / np.maximum(left, 0.1 * base.length)).max()))
        floor = np.clip(floor, foot + 0.002 * left, foot + steep * left)
    level = floor - float(s["bank"])
    belt = max(0.5 * float(s["floor"]) - w, w) if widths is None else 0.0  # a narrow valley leaves no room for loops
    grade = float(floor[0] - floor[-1]) / max(base.length, 1.0)
    bends = float(s["bends"]) * float(smoothstep(0.04, 0.008, grade))  # a steep river runs straight down
    Q, old = (wander(base.points, w, bends, seed, belt) if widths is None else (base.points, []))
    path = Path(Q)
    _d, on = base.near(path.points[:, 0], path.points[:, 1])
    frac = path.s / path.length
    half = 0.5 * w * (1.0 + (float(s["mouth"]) - 1.0) * frac) if widths is None else 0.5 * np.interp(on, base.s, widths)
    lv = np.minimum.accumulate(np.interp(on, base.s, level))
    C = curvature(path.points)
    k = np.ones(5) / 5
    bend = np.clip(np.convolve(np.pad(C, 2, mode="edge"), k, mode="valid") * w * 2.0, -1.0, 1.0)
    out = [Reach(path, half, lv, bend, base, _level_floor(base, floor, 0.5 * float(s["floor"]) + float(s["side"]) if widths is None else 7.0 * w, w))]
    if s["old_bends"]:
        there = [path.points]
        for loop, age in reversed(old[-14:]):  # the river has run over what was near it since, and a young bend over an older one
            loop = _clear_of(loop, np.concatenate(there), 2.2 * w)
            if len(loop) < 10:
                continue
            there.append(loop)
            o = Path(loop)
            _d, on = base.near(o.points[:, 0], o.points[:, 1])
            z = float(np.interp(on, base.s, level).mean())
            ends = np.clip(np.minimum(o.s, o.length - o.s) / (2.0 * w), 0.25, 1.0)
            out.append(Reach(o, 0.42 * w * ends, np.full(len(o.s), z - 0.35 * age * float(s["depth"])), np.clip(curvature(o.points) * 2 * w, -1, 1), None, None, 0.2 + 0.8 * age))
    return out


def _clear_of(loop: np.ndarray, others: np.ndarray, near: float) -> np.ndarray:
    """The longest stretch of an old bend that keeps ``near`` metres away from ``others``."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    free = np.concatenate([[False], cKDTree(others).query(loop)[0] > near, [False]])
    turn = np.flatnonzero(free[1:] != free[:-1])
    if not len(turn):
        return loop[:0]
    k = 2 * int(np.argmax(turn[1::2] - turn[::2]))
    return loop[turn[k] : turn[k + 1]]


def _level_floor(path: Path, z: np.ndarray, reach: float, w: float) -> tuple[float, float, float, np.ndarray]:
    """A river's floor falls along it; inside a bend, where two stretches of it are as near, the one height runs into the other."""
    from scipy.ndimage import gaussian_filter

    pad = 2.0 * reach + 20.0 * w
    lo, hi = path.points.min(0) - pad, path.points.max(0) + pad
    cell = max(0.5 * w, reach / 24.0, float((hi - lo).max()) / 1500.0)
    nx, ny = (max(int(np.ceil(v / cell)) + 1, 4) for v in hi - lo)
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * cell, lo[1] + np.arange(ny) * cell)
    _d, at = path.near(X, Y)
    return float(lo[0]), float(lo[1]), cell, gaussian_filter(np.interp(at, path.s, z), max(0.3 * reach / cell, 0.8), mode="nearest")


def found(solved, extent, count: int, least_km2: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The land's own rivers, largest first: (points downstream, m^2 drained at each)."""
    from scipy.ndimage import gaussian_filter1d

    net = solved.channels
    area, to = net[:, 2], net[:, 3].astype(int)
    P = np.stack([solved.x0 + net[:, 0] * solved.cell, solved.y0 + net[:, 1] * solved.cell], -1)
    main = np.full(len(net), -1)  # what brings each point the most water
    up = np.argsort(area, kind="stable")
    up = up[to[up] >= 0]
    main[to[up]] = up  # the largest comes last and stays
    least = max(least_km2 * 1e6, 1.0)
    mouths = np.flatnonzero((area >= least) & ((to < 0) | (main[np.maximum(to, 0)] != np.arange(len(net)))))
    x0, y0, x1, y1 = extent
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k in mouths[np.argsort(-area[mouths], kind="stable")]:
        if len(out) >= count:
            break
        way = [int(to[k])] if to[k] >= 0 else []  # a side river runs into the one it joins
        while k >= 0 and area[k] >= least:
            way.append(int(k))
            k = main[k]
        Q = P[way[::-1]]
        on = (Q[:, 0] >= x0) & (Q[:, 0] <= x1) & (Q[:, 1] >= y0) & (Q[:, 1] <= y1)
        if on.sum() < 12:
            continue
        A = np.minimum(area[way[::-1]], area[way[1 if len(way) > 1 and to[way[1]] == way[0] else 0]])
        out.append((gaussian_filter1d(Q, 4.0, axis=0, mode="nearest"), A))
    return out


def _pools(river: Reach, s: dict, extent, before, sea: float | None):
    """The still water beside a river: a lake its valley opens runs out, all of it, and hollows that lie lower than the river and are closed all round
    fill up to it."""
    from scipy import ndimage as nd

    assert river.valley is not None  # the river itself, not an old bend
    x0, y0, x1, y1 = extent
    n = 512
    c = (x1 - x0) / n
    X, Y = np.meshgrid(x0 + np.arange(n + 1) * c, y0 + np.arange(n + 1) * c)
    h, water, running = before(X, Y)
    d, at = river.valley.near(X, Y)
    wide = 0.5 * float(s["floor"])
    beside = d < wide + 2.0 * float(s["side"])
    round_ = np.ones((3, 3))
    still = (water > h) & ((np.abs(np.where(np.isfinite(water), water, 1e9) - sea) > 3.0) if sea is not None else True)
    lab, _n = nd.label(still, structure=round_)
    gone = np.isin(lab, np.unique(lab[beside & still & (lab > 0)]))
    out = np.full_like(h, -np.inf)
    _dist, on = river.valley.near(river.path.points[:, 0], river.path.points[:, 1])
    order = np.argsort(on)
    level = np.interp(at, on[order], river.level[order])
    floor = d < wide
    low = (h < level - 3.0) & ~floor & (np.where(np.isfinite(water), water, -np.inf) != sea)
    lab, k = nd.label(low, structure=round_)
    touch = nd.binary_dilation(floor, structure=round_, iterations=max(int(1.2 * float(s["side"]) / c), 1))
    for i, box in enumerate(nd.find_objects(lab), 1):
        ny, nx = box
        if ny.start == 0 or nx.start == 0 or ny.stop > n or nx.stop > n:
            continue  # open to the land outside
        pool = lab[box] == i
        if not (pool & touch[box]).any() or pool.sum() < 40 or (pool & (running[box] > 0.3)).any():
            continue  # (another river runs there: it carries the water off)
        z = float(level[box][pool & touch[box]].min())
        if float(level[box][pool & touch[box]].max()) - z > 8.0:
            continue  # beside a steep river water runs on
        out[box] = np.where(pool & (h[box] < z), z, out[box])
    if not gone.any() and not np.isfinite(out).any():
        return None
    from .fmath import spread

    return x0, y0, c, nd.binary_dilation(gone, structure=round_, iterations=2), spread(out, 2)


def lay_out(key: str, s: dict, solved, extent, before, sea: float | None = None, across=()) -> list[Reach]:
    """The rivers of a stage, worked out once. ``before(x, y)`` gives the land's height, its water and where rivers run (to 1) before it; ``sea``: the level of the sea there is;
    ``across``: the valleys that were drawn (splines), its own among them."""
    with _LOCK:
        busy = _BUSY.setdefault(key, threading.Lock())
    try:
        with busy:  # the map and the picture ask at the same time: one works it out
            with _LOCK:
                if key in _CACHE:
                    _CACHE.move_to_end(key)
                    return _CACHE[key]
            return _lay_out(key, s, solved, extent, before, sea, across)
    finally:
        with _LOCK:
            _BUSY.pop(key, None)


def _lay_out(key: str, s: dict, solved, extent, before, sea, across) -> list[Reach]:
    s = {**DEFAULTS, **s}

    def ground(x, y):
        return before(x, y)[0]

    out: list[Reach] = []
    if s["source"] == "land":
        w = float(s["width"])
        for i, (P, A) in enumerate(found(solved, extent, int(s["count"]), float(s["least"]))):
            wide = np.clip(w * np.sqrt(A / 2.0e7), 0.12 * w, 1.6 * w)
            out += _reaches(P, wide, {**s, "bends": 0.0}, ground, int(s["seed"]) + i, sea)
    else:
        P = parse_points(str(s["points"]))
        if len(P) == 1:
            raise TerrainError("a river needs two points or more")
        if len(P) > 1:
            out = _reaches(P, None, s, ground, int(s["seed"]), sea, across, float(before(P[-1:, 0], P[-1:, 1])[1][0]))
            out[0].pools = _pools(out[0], s, extent, before, sea)
    with _LOCK:
        _CACHE[key] = out
        while len(_CACHE) > 12:
            _CACHE.popitem(last=False)
    return out


def carve(reaches: list[Reach], s: dict, x, y, h, layers: dict, strength=1.0, sea: float | None = None) -> np.ndarray:
    """The land with its rivers in it. Adds the water to ``layers`` (and what the river drains, wear and gravel)."""
    s = {**DEFAULTS, **s}
    bank, deep, side = float(s["bank"]), float(s["depth"]), max(float(s["side"]), 1.0)
    floor = float(s["floor"])
    # what it leaves alone: the bed of a river laid before, and the sea
    stays = np.broadcast_to(np.asarray(layers.get("running", 0.0), np.float64), np.shape(h))
    salt = np.zeros(np.shape(h), bool)
    if sea is not None:
        salt = (np.abs(np.where(np.isfinite(layers["water"]), layers["water"], 1e9) - sea) < 3.0) & (h < sea)  # (a river's last stretch too)
        stays = np.maximum(stays, np.where(salt, smoothstep(sea, sea - 2.0, h), 0.0))
    # the level ground first, for all of them
    for r in reaches:
        if r.valley is None or r.floor is None:
            continue
        w = float(r.half.max()) * 2.0
        # a found river has a floor of its own size
        wide = 0.5 * (floor if s["source"] == "drawn" else min(floor, 5.0 * w))
        soft = side if s["source"] == "drawn" else min(side, 4.0 * w)
        gx0, gy0, gc, gz = r.floor
        z = bicubic(gz, np.clip((np.asarray(x, np.float64) - gx0) / gc, 0.0, gz.shape[1] - 1.0), np.clip((np.asarray(y, np.float64) - gy0) / gc, 0.0, gz.shape[0] - 1.0))
        stands = float(np.tan(np.radians(float(s["slope"]))))
        own = s["source"] != "drawn"  # a river the erosion made has worn its valley's sides already
        d, _at = r.valley.near(x, y, 1.3 * wide + (soft if own else max(2.0 * soft, float(np.max(h - z, initial=0.0)) / (0.6 * stands))))
        edge = wide * (0.25 * fbm(x, y, int(s["seed"]), max(14.0 * w, 60.0), 2, salt=223)) if wide > 0 else 0.0
        on = smoothstep(wide + soft, wide, np.where(np.isfinite(d), d - edge, np.inf)) * strength
        old = 0.35 * bank * fbm(x, y, int(s["seed"]), max(1.8 * w, 6.0), 3, salt=227)  # swells and swales of former beds
        cut = h + on * (z - h)
        if not own:
            # a hill it cuts into keeps a side that stands, however high the hill is; low ground runs into the floor
            away = np.where(np.isfinite(d), np.maximum(d - edge - wide, 0.0), 1e9)
            steep = stands * (1.0 + 0.45 * fbm(x, y, int(s["seed"]), max(24.0 * w, 200.0), 2, salt=233))
            wall = z + steep * away * away / (away + 0.3 * soft)
            k = 0.12 * soft * stands  # worn round where the old slope begins
            t = np.clip(0.5 + 0.5 * (h - wall) / k, 0.0, 1.0)
            cut = np.where(h > z, h + strength * (np.maximum(np.minimum(h - (h - wall) * t - k * t * (1.0 - t), h), z) - h), cut)
        h = h + (1.0 - stays) * (cut + on * old - h)
        on = on * (1.0 - stays)
        drained = on > 0.3
        pool = np.full(np.shape(h), -np.inf)
        if not own:  # and the ponds at its edge, which would run out into it
            drained |= (d < wide + 2.0 * soft) & ~salt & (stays < 0.5)
            if r.pools is not None:
                px, py, pc, gone, level = r.pools
                i, j = (np.clip(np.rint((np.asarray(v, np.float64) - o) / pc).astype(int), 0, gone.shape[0] - 1) for v, o in ((x, px), (y, py)))
                drained |= gone[j, i] & ~salt & (stays < 0.5)
                pool = np.where(salt, -np.inf, level[j, i])
        for k in ("water", "shore"):
            if k in layers:
                layers[k] = np.where(drained, -np.inf, layers[k])
        layers["water"] = np.where(pool > h, np.maximum(layers["water"], pool), layers["water"])
    theirs = np.where(salt, 0.0, smoothstep(0.95, 1.0, stays))  # another river's own water
    for r in sorted(reaches, key=lambda q: -q.age):
        w = float(r.half.max()) * 2.0
        reach = 2.6 * w + 12.0
        d, at, left = r.path.side(x, y, reach)
        near = np.isfinite(d)
        if not near.any():
            continue
        D, S = np.where(near, d, reach), at
        half = np.interp(S, r.path.s, r.half)
        ragged = 0.10 * half * fbm(x, y, int(s["seed"]), max(1.3 * w, 2.0), 3, salt=229)
        half = np.maximum(half + ragged, 0.05)
        z = np.interp(S, r.path.s, r.level)
        inner = np.interp(S, r.path.s, r.bend) * left  # 1: the inner side of a bend, -1: the outer
        u = D / half
        d_here = deep * np.clip(half / (0.5 * float(s["width"])), 0.3, 1.5) * (1.0 - 0.9 * r.age)
        # in the water: deepest toward the outer bank
        bed = z - d_here * np.clip(1.0 - u * u, 0.0, None) * (1.0 - 0.75 * inner * np.minimum(u, 1.0))
        # beside it: a cut bank outside, a bar of gravel inside
        rise = np.where(inner > 0, 0.55 - 0.48 * np.minimum(inner * 1.6, 1.0), 0.55 + 0.6 * -inner)
        up = z + np.maximum(D - half, 0.0) * rise
        cut = np.where(u < 1.0, bed, up)
        top = h - cut
        k = 0.25 * bank + 0.05
        t = np.clip(0.5 + 0.5 * top / k, 0.0, 1.0)  # the bank's edge is worn round
        lower = h - top * t - k * t * (1.0 - t)
        # and where the land beside it lies lower than its water, the river has built its own bank
        lower = np.maximum(lower, np.where((u < 1.0) | (stays > 0.0), -np.inf, z + 0.12 * bank - np.maximum(D - half - w, 0.0) * 0.2))
        h = np.where(near, h + (lower - h) * strength * (1.0 - theirs) * smoothstep(reach, 0.6 * reach, D), h)
        gravel = np.where(near, smoothstep(z + 0.8 * bank, z + 0.15 * bank, h) * smoothstep(half + 1.4 * w, half + 0.5 * w, D), 0.0)
        layers["bed"] = np.maximum(layers.get("bed", 0.0), gravel * (1.0 - 0.6 * r.age))
        if r.age == 0.0:
            layers["running"] = np.maximum(layers.get("running", 0.0), np.where(near, smoothstep(half + 1.2 * w, half, D), 0.0))
        layers["to_water"] = np.minimum(layers.get("to_water", np.inf), np.where(near, np.maximum(D - half, 0.0), np.inf))
        if s["water"]:
            wet = near & (D < half + 0.8 * w) & (theirs < 0.5)  # where it runs into another river, that one's water
            layers["water"] = np.where(wet, np.maximum(layers["water"], np.where(h < z, z, -np.inf)), layers["water"])
    if sea is not None:
        layers["water"] = np.where(salt & (h < sea), np.maximum(layers["water"], sea), layers["water"])
    return h
