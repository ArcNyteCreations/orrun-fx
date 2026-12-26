# SPDX-License-Identifier: GPL-3.0-or-later
"""Snow lying on the land where a painted, drawn or traced area says so (docs/plans/painted-areas.md).

A ``snow`` stage is laid by the ground's builder on every ring, like the dirt round rocks and the stones under cliffs: metres of
snow added to the ground and how much of the surface it is, both functions of place. So it has the ground's finest cells near
the camera, a real thickness, an edge and a shadow.

- **Lie.** Snow covers a smoothed copy of the ground: its top is level over hollows and humps narrower than ``smooth``, so it is
  deep in hollows and thin on humps, and stones poke through where it is thin.
- **Edge.** The outline's hard step is blurred over ``edge`` metres and shaped into a lip: soft for fresh snow, steep for old.
- **Slopes** steeper than ``holds`` shed it.
- **Surface** by kind: soft swells (fresh), ridges cut by the wind (packed; Filhol and Sturm 2015 describe the forms), suncups
  (old: bowls a few decimetres wide that meet in sharp rims; Betterton 2001 on how they grow). Finer relief is in the snow's own
  texture (``look/ground.py``).
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from .fmath import bicubic, fcos, fsin, hash2, rehash, smoothstep, unit
from .noise import fbm, gradient
from .shapes import TerrainError, eval_mask

KINDS = {  # kind -> its surface, share of its depth that stands as a lip at the very edge, metres its forms stand
    "fresh": ("fresh snow", 0.08, 0.035),
    "wind-packed": ("packed snow", 0.16, 0.07),
    "old": ("old snow", 0.2, 0.09),
}
LIP = 0.3  # metres: no lip stands taller, however deep the snow
CHUNK = 64
KEPT = 512
SEEN = 0.12  # a map weaker than this holds no snow (a blurred outline fades out here)
RIDGE = 0.045  # how round the ridges between sun hollows are (of a hollow's width squared): the sun melts a sharp one first
DEFAULTS = {"type": "old", "depth": 1.0, "edge": 2.0, "smooth": 3.0, "fill": 0.8, "holds": 50.0, "uneven": 0.3, "relief": 1.0,
            "cups": 0.45, "wind": 0.0, "dirt": 0.3}
FROM_LAND = ("altitude", "slope", "flow", "curvature")  # masks that ask the land


def check(s: dict) -> dict:
    if s.get("type", "old") not in KINDS:
        raise TerrainError(f"snow is one of {', '.join(KINDS)}, not {s.get('type')!r}")
    return s


def surface_of(stages) -> str | None:
    """The scanned surface the snow layer gets from the last snow stage."""
    got = [KINDS[s.get("type", "old")][0] for s in stages if s["kind"] == "snow"]
    return got[-1] if got else None


class _Lattice:
    """A smooth field of the world held in squares of samples ``step`` apart, each worked out once."""

    def __init__(self, make, step: float):
        self.make, self.step = make, step  # make(i0, j0, n) -> (n, n, k) samples from lattice point (i0, j0)
        self._lock, self._got = threading.Lock(), OrderedDict()
        self._none: set = set()  # squares with nothing in them; most of a land under a few strokes

    def _chunk(self, i: int, j: int) -> np.ndarray | None:
        with self._lock:
            if (i, j) in self._none:
                return None
            if (i, j) in self._got:
                self._got.move_to_end((i, j))
                return self._got[i, j]
        got = self.make(i * CHUNK - 1, j * CHUNK - 1, CHUNK + 3)
        with self._lock:
            if got is None:
                self._none.add((i, j))
                return None
            self._got[i, j] = got
            if len(self._got) > KEPT:
                self._got.popitem(last=False)
        return got

    def read(self, x, y, k: int) -> np.ndarray:
        """(m, k) values at points."""
        u, v = x / self.step, y / self.step
        i, j = np.floor(u / CHUNK).astype(np.int64), np.floor(v / CHUNK).astype(np.int64)
        out = np.zeros((len(u), k))
        key = i * (1 << 32) + j
        order = np.argsort(key, kind="stable")
        for g in np.split(order, np.nonzero(np.diff(key[order]))[0] + 1):
            a, b = int(i[g[0]]), int(j[g[0]])
            got = self._chunk(a, b)
            if got is not None:
                for n in range(k):
                    out[g, n] = bicubic(got[..., n], u[g] - a * CHUNK + 1, v[g] - b * CHUNK + 1)
        return out


class Snow:
    """The snow of one stage on the bare terrain ``t`` (without its snow)."""

    def __init__(self, t, s: dict):
        self.t, self.s = t, check({**DEFAULTS, **s})
        self.seed = int(t.seed) * 7 + 3
        self._lock, self._lat = threading.Lock(), {}

    # -- where, and on what ------------------------------------------------------------------------------------------
    def _lattice(self, name: str, step: float, make) -> _Lattice:
        with self._lock:
            if (name, step) not in self._lat:
                self._lat[name, step] = _Lattice(make, step)
            return self._lat[name, step]

    def _there(self, step: float, blur: float):
        """Samples of the map, its outline blurred by ``blur`` metres."""
        from scipy.ndimage import gaussian_filter

        from ..usermaps import reach

        pad = math.ceil(3 * blur / step)
        parts = [m for m in (self.s.get("map"), self.s.get("mask")) if m]
        boxes = [reach(q["map"]) for q in parts if q.get("source", "altitude") == "map" and not q.get("invert")]

        def make(i0, j0, n):
            m = n + 2 * pad
            x0, y0, x1, y1 = (i0 - pad) * step, (j0 - pad) * step, (i0 - pad + m) * step, (j0 - pad + m) * step
            if any(b is not None and (b[0] > x1 or b[2] < x0 or b[1] > y1 or b[3] < y0) for b in boxes):
                return None
            X, Y = np.meshgrid((np.arange(i0 - pad, i0 - pad + m)) * step, (np.arange(j0 - pad, j0 - pad + m)) * step)
            v = np.ones((m, m))
            for q in parts:
                lay: dict = {}
                if q.get("source", "altitude") in FROM_LAND:
                    from .core import _macro_slope

                    h, lay = self.t._eval(X, Y, step=step)
                    lay = {**lay, "height": h, "slope": _macro_slope(lay)}
                v = v * eval_mask(q, X, Y, lay, self.t.extent())
                if not v.any():
                    return None
            v = gaussian_filter(v, blur / step, truncate=3.0, mode="nearest") if parts else v
            return v[pad:pad + n, pad:pad + n, None]

        return make

    def _bed(self, step: float, blur: float):
        """Samples of the ground smoothed over ``blur`` metres, and how much of the snow its slope holds."""
        from scipy.ndimage import gaussian_filter

        pad = math.ceil(3 * blur / step) + 1
        lo, hi = math.tan(math.radians(max(self.s["holds"] - 6, 0.0))), math.tan(math.radians(min(self.s["holds"] + 6, 89.0)))

        def make(i0, j0, n):
            m = n + 2 * pad
            X, Y = np.meshgrid((np.arange(i0 - pad, i0 - pad + m)) * step, (np.arange(j0 - pad, j0 - pad + m)) * step)
            h = gaussian_filter(self.t._eval(X, Y, step=step)[0], blur / step, truncate=3.0, mode="nearest")
            gy, gx = np.gradient(h, step)
            stay = 1 - smoothstep(lo, hi, np.hypot(gx, gy))
            return np.stack([h, stay], -1)[pad:pad + n, pad:pad + n]

        return make

    # -- the snow ----------------------------------------------------------------------------------------------------
    def lay(self, x, y, h, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(metres of snow on the ground, 0..1 how much of the surface it is, its dirt 0..1) at points of the ground's height ``h``, for
        cells of ``c``; None: none here."""
        s, shape = self.s, np.shape(x)
        x, y, h = np.ravel(x).astype(float), np.ravel(y).astype(float), np.ravel(h).astype(float)
        depth, edge = float(s["depth"]), float(s["edge"])
        if depth <= 0:
            return None
        blur = max(0.4 * edge, 0.5 * c, 0.01)
        step = _pow2(max(blur / 1.5, 0.5 * c))
        wob = 0.35 * edge
        X, Y = x, y
        if wob > 0.5 * c:  # no melting edge runs along a drawn line
            X = x + wob * fbm(x, y, self.seed, 3.0 * edge + 0.3, 3, salt=11)
            Y = y + wob * fbm(x, y, self.seed, 3.0 * edge + 0.3, 3, salt=23)
        v = self._lattice("there", step, self._there(step, blur)).read(X, Y, 1)[:, 0]
        on = np.flatnonzero(v > SEEN)
        if not len(on):
            return None
        x, y, v, ground = x[on], y[on], v[on], h[on]
        wide = max(0.5 * float(s["smooth"]), 0.05)
        read = _pow2(max(wide / 1.5, 0.5 * c))
        bed = self._lattice("bed", read, self._bed(read, max(wide, 0.7 * read))).read(x, y, 2)
        v = np.minimum(v, 1.0) * np.clip(bed[:, 1], 0, 1)
        surface, lip, tall = KINDS[s["type"]]
        p = np.clip((v - SEEN) / (1 - SEEN), 0, 1)
        stands = min(lip * depth, LIP)  # the melted lip, then the long rise to the full depth
        thick = stands * smoothstep(0.0, 0.16, p) + (depth - stands) * p * (2 - p) * (0.35 + 0.65 * p)
        if s["uneven"] > 0:
            thick = thick * np.maximum(1 + 1.1 * float(s["uneven"]) * fbm(x, y, self.seed, 9.0, 3, salt=37), 0.1)
        level = float(s["fill"]) * smoothstep(0.0, 0.5, p)
        rise = thick + level * (np.clip(bed[:, 0], ground - 2 * thick - 0.3, ground + 2 * depth) - ground)
        form, dirt = self._forms(x, y, c)
        tall = tall * float(s["relief"])
        rise = rise + tall * form * np.clip(rise / (2 * tall + 1e-6), 0, 1)
        out, cover, dust = np.zeros(len(h)), np.zeros(len(h)), np.zeros(len(h))
        out[on] = np.maximum(rise, 0.0)
        cover[on] = smoothstep(0.004, 0.045, rise)
        dust[on] = float(s["dirt"]) * dirt
        return out.reshape(shape), cover.reshape(shape), dust.reshape(shape)

    def _forms(self, x, y, c: float) -> tuple[np.ndarray, np.ndarray]:
        """The surface's own forms, about -0.5 .. 0.5, without those cells of ``c`` can't hold, and where dirt gathers (0..1)."""
        fade = lambda lam: float(np.clip(lam / (4 * c) - 1, 0, 1))  # noqa: E731
        s, kind = self.s, self.s["type"]
        spots = smoothstep(-0.1, 0.5, fbm(x, y, self.seed, 2.5, 4, salt=53))
        if kind == "fresh":
            out = np.zeros(len(x))
            for lam, a in ((3.1, 0.6), (1.2, 0.3), (0.45, 0.12)):
                out += a * fade(lam) * gradient(x / lam + 3.1, y / lam - 1.7, self.seed, int(lam * 10))
            return out, spots
        if kind == "wind-packed":
            a = math.radians(float(s["wind"]))
            bx, by = 0.5 * gradient(x / 4.0, y / 4.0, self.seed, 61), 0.5 * gradient(x / 4.0, y / 4.0, self.seed, 62)
            u, w = (x + bx) * fcos(a) + (y + by) * fsin(a), (y + by) * fcos(a) - (x + bx) * fsin(a)
            out = np.zeros(len(x))
            for along, across, much, salt in ((2.6, 0.75, 0.75, 63), (1.1, 0.3, 0.3, 65), (0.4, 0.12, 0.12, 67)):
                n = gradient(u / along, w / across, self.seed, salt)
                out += much * fade(across) * (1 - 2.6 * np.sqrt(n * n + 0.004))  # sharp crests, wide troughs
            return 0.55 * out * smoothstep(-0.5, 0.35, gradient(x / 7.0, y / 7.0, self.seed, 69)), spots
        L = max(float(s["cups"]), 0.05)
        f = fade(L)
        if f <= 0:
            return np.zeros(len(x)), spots * 0.6
        wx, wy = 0.25 * L * gradient(x / (1.3 * L), y / (1.3 * L), self.seed, 71), 0.25 * L * gradient(x / (1.3 * L), y / (1.3 * L), self.seed, 72)
        bowl = self._cells((x + wx) / L, (y + wy) / (0.8 * L), 73)
        much = smoothstep(-0.55, 0.25, gradient(x / 5.0, y / 5.0, self.seed, 75))  # deep here, shallow there
        out = f * (bowl - 0.45) * (0.35 + 0.65 * much) * 1.5
        for lam, a in ((0.17, 0.16), (0.07, 0.08)):
            out += a * fade(lam) * gradient(x / lam, y / lam, self.seed, int(lam * 100) + 80)
        rim = smoothstep(0.45, 0.95, bowl)
        return out, spots * (0.35 + 0.65 * (1 - f + f * rim))

    def _cells(self, u, v, salt: int) -> np.ndarray:
        """Bowls round scattered middles, 0 at each middle and up to 1 where they meet, in a rounded ridge."""
        i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        near = np.zeros(len(u))
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                h = hash2(i + a, j + b, self.seed, salt)
                du = i + a + 0.15 + 0.7 * unit(h) - u
                dv = j + b + 0.15 + 0.7 * unit(rehash(h, 1)) - v
                r = 0.85 + 0.3 * unit(rehash(h, 2))
                near += np.exp((du * du + dv * dv) / (r * r) * (-1 / RIDGE))
        return np.clip(-RIDGE * np.log(np.maximum(near, 1e-30)) / 0.62, 0.0, 1.0)


def _pow2(v: float) -> float:
    return 2.0 ** math.floor(math.log2(v))


def weights(W, cover, dirt, waves) -> np.ndarray:
    """The ground's six weights with the snow over them; ``dirt`` lets fine stones and earth lie on it where ``waves`` (about -1..1) say."""
    specks = dirt * smoothstep(0.1, 0.6, waves) * 0.55
    W = W * (1 - cover)[..., None]
    W[..., 5] += cover * (1 - specks)
    W[..., 1] += 0.7 * cover * specks
    W[..., 2] += 0.3 * cover * specks
    return W


def layers(t) -> list[Snow]:
    """The terrain's snow stages, each on the land without any snow. Kept with the terrain, for what they have worked out."""
    if t._snow is None:
        t._snow = _layers(t)
    return t._snow


def add(t, out: dict, h: np.ndarray, c: float) -> np.ndarray:
    """``out``'s materials and snow with the snow on them; the metres of snow at each place are added as ``snow_depth``. ``h``: the
    bare ground there."""
    x, y = out["x"], out["y"]
    total, W = np.zeros(np.shape(x)), out["materials"]
    for sn in layers(t):
        got = sn.lay(x, y, h + total, c)
        if got is not None:
            total = total + got[0]
            W = weights(W, got[1], got[2], waves(x, y, sn.seed, c))
            out["snow"] = np.maximum(out["snow"], got[1])
    out["materials"], out["snow_depth"] = W, total
    return total


def waves(x, y, seed: int, c: float) -> np.ndarray:
    """Where the stones and dust on snow lie."""
    return float(np.clip(0.35 / (4 * c) - 1, 0, 1)) * gradient(x / 0.35, y / 0.35, seed, 91) + 0.6 * gradient(x / 1.7, y / 1.7, seed, 92)


def _layers(t) -> list[Snow]:
    st = [s for s in t.stages if s["kind"] == "snow"]
    if not st:
        return []
    b = bare(t)
    return [Snow(b, s) for s in st]


def bare(t) -> Any:
    from .core import Terrain

    return Terrain(t.world, t.macro_params, t.features, [s for s in t.stages if s["kind"] != "snow"])
