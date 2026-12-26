# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain with its real surface: scanned layers whose height is geometry near the camera (docs/plans/rocks-and-ground.md).

The model is an assembly of brick stores. The far one covers the tile at the node's cell. Round the hero point, or
along the camera's path, sit rings: each has half the cell of the next and half its reach, down to ``near``. A ring
holds every brick column whose distance to the path is in its band, so detail follows the path wherever it goes.

What makes the rings one surface:

- Every sample is a function of its place in the world, on lattices that nest (cell k = near x 2^k), so a ring built for
  another path, or another stretch of it, has the same bricks where both are away from their borders.
- In the outer part of its band a ring blends to exactly what the next ring reads there, so where they overlap they agree.
- Textures are filtered to the ring's cell (mip levels), and metre-scale relief leaves out waves the cell can't hold.
"""

from __future__ import annotations

import hashlib
import functools
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import progress
from ..fields import ground as FG
from ..rocks.types import TYPES
from . import snow as SN
from .banks import Banks, Outline
from .bricks import HeightTile, region_indices
from .cliffs import Cliffs
from .core import MATERIALS, Terrain
from .fmath import bicubic, bilinear, smoothstep
from .noise import fbm, gradient
from .shapes import Path
from .stones import Stones
from .view import SolidView

MOST_PIECES = 40_000  # loose pieces a ring has under cliffs
REST = 1.2  # the steepest ground (rise over run) a loose piece stays on
VERSION = 3  # of the built ground: bump when the same settings give other bricks
BRICK = 8
BASE = 0.2  # metres: under this cell the terrain's own height is read this fine and curved between (the rest is
#             relief and texture, which have their own detail)
OVERLAP = 3  # bricks (of the outer ring) two rings share
SKIN_MOST = 6e6  # terrain samples one shared view of the cliffs may hold (about 0.5 GB)
TILE = 64  # brick columns a side of one work tile
PLAIN = 4.0  # m: cells this coarse hold nothing of the scanned surfaces' relief, which is centimetres to a metre deep
CHUNK = 64  # terrain samples a side of one square read at once
CHUNKS_KEPT = 1200  # squares one build holds (about 0.23 MB each)
MOST_AT_ONCE = 24_000  # candidate bricks a thread weighs at a time (about 10 KB each)
CARVE_SLOPE = 2.0
STEEP_KEEP = 2.5  # a cliff's distance changes at most this fast (tests/terrain/test_terrain_ground.py measures it)
SPAN = 512  # brick columns a side of one store (the renderer takes up to 1024)
RELIEF = np.array([1.0, 0.8, 0.45, 0.4, 0.3, 0.25])  # metre-scale relief by material (terrain.core.MATERIALS order)
BEDDED = {"sandstone": 1.0, "limestone": 0.6, "slate": 0.5}  # how much each rock's beds differ in colour
TERRAIN_LAYERS = ("grey rock", "scree", "dirt", "grass", "sand", "snow")


def _far(line, x, y) -> np.ndarray:
    """Metres to a line on the ground, or to a single spot."""
    if len(line) < 2:
        return np.hypot(np.asarray(x) - line[0][0], np.asarray(y) - line[0][1])
    return _path(np.asarray(line, np.float64).tobytes()).near(x, y)[0]


@functools.lru_cache(maxsize=64)
def _path(line: bytes) -> Path:
    return Path(np.frombuffer(line, np.float64).reshape(-1, 2))


def surfaces(t: Terrain, chosen=()) -> tuple[str, ...]:
    """The scanned surface of each terrain layer: ``chosen`` by name, where it says "auto" the terrain's own (its cliffs'
    rock, then what its material stage names), else the usual one."""
    own = {}
    for s in t.stages:
        if s["kind"] == "material":
            own.update(s.get("surfaces") or {})
    snow = SN.surface_of(t.stages)
    if snow:
        own["snow"] = snow
    for s in t.stages:
        if s["kind"] == "cliffs":
            own.setdefault("rock", TYPES[s.get("rock", "sandstone")].main)
    return tuple(c if c != "auto" else own.get(m, d) for m, d, c in
                 zip(MATERIALS, TERRAIN_LAYERS, tuple(chosen) or ("auto",) * 6, strict=True))


@dataclass
class GroundSpec:
    """What the surface is made of and how finely it is built. ``path``: the lines the rings follow,
    [(points (n, 2), offset)] (terrain/focus.py) or just points (one: a still camera); ``near`` 0: no hero detail."""

    path: object = None
    near: float = 0.02  # finest cell, metres
    radius: float = 6.0  # metres round the path at the finest cell
    depth: float = 1.0  # 0: the textures only shade; else their height (the layers' own `height`) is geometry
    relief: float = 0.12  # metres of bumps and hollows a few metres wide
    relief_size: float = 3.0
    layers: tuple = field(default_factory=lambda: FG.layers_of(TERRAIN_LAYERS))
    patches: float = 0.4  # share of the grass and sand broken up by bare soil and stones
    tint: float = 0.35  # large soft patches of lighter and darker ground
    bands: float = 0.6  # lighter and darker beds across bare rock that has beds (BEDDED)
    banks: float = 1.0  # dirt piled up round the foot of the rocks (banks.py)
    stones: float = 1.0  # loose stones banked up at the foot of cliffs (stones.py)
    max_bricks: int = 160_000

    def lines(self) -> list[tuple[np.ndarray, float]]:
        ps = self.path if isinstance(self.path, list) else [(self.path, 0.0)]
        out = []
        for p, off in ps:
            p = np.asarray(p, np.float64)
            p = (p.reshape(1, -1) if p.ndim == 1 else p)[:, :2]
            still = len(p) == 1 or float(np.ptp(p, axis=0).max()) < 1e-6
            out.append((p[:1] + [[0, 0], [1e-6, 0]] if still else p, float(off)))
        return out


def ring_cells(near: float, cell: float) -> tuple[list[float], float]:
    """The rings' cells, finest first, and how many doublings reach the far cell: near is rounded down to
    cell / 2^k so that the lattices nest."""
    k = max(int(math.ceil(math.log2(cell / near) - 1e-9)), 0)
    return [cell / 2 ** (k - i) for i in range(k)], cell


class Sheet:
    """The ground's height, lean, weights and texture height on the lattices of cells ``cell / 2^n``."""

    def __init__(self, t: Terrain, spec: GroundSpec, cells: list[float]):
        self.snow, self.whole = SN.layers(t), t  # what lies on it; everything else is worked out on the ground without
        t = SN.bare(t) if self.snow else t
        self.t, self.spec, self.cells = t, spec, cells  # rings then the far cell
        cut = [s for s in t.stages if s["kind"] == "cliffs"]
        self.cliffs: Any = Cliffs(t, cut[-1]) if cut else None
        self.lines = spec.lines() if spec.path is not None else []
        self.reach = [spec.radius * 2**k for k in range(len(cells) - 1)] + [np.inf]
        self.stones = Stones(self.cliffs, spec.stones) if self.cliffs is not None and spec.stones > 0 else None
        self.banks: Banks | None = None  # the dirt round the rocks, once they are placed
        self.box = None  # the whole region being built (x0, y0, x1, y1), when known: its cliffs are then read once
        self._skin: Any = None  # (the region it covers, its skin); False: none fits
        self._lock, self._content = threading.Lock(), None
        self._read_here: OrderedDict[tuple, Future] = OrderedDict()

    def skin(self, x0, x1):
        """The cliffs' view of the ground round a box: one for every ring and level while that is not too much to hold."""
        cl = self.cliffs
        with self._lock:
            if self._skin is None and self.box is not None:
                self._skin = False
                hold = [k for k, c in enumerate(self.cells) if cl.fade(c) > 0]
                if hold:
                    a, b = np.array(self.box[:2], float), np.array(self.box[2:], float)
                    R = self.reach[hold[-1]] + 2 * BRICK * self.cells[hold[-1]]
                    if np.isfinite(R) and self.lines:
                        a = np.maximum(a, np.min([p.min(0) - R for p, _ in self.lines], axis=0))
                        b = np.minimum(b, np.max([p.max(0) + R for p, _ in self.lines], axis=0))
                    big = BRICK * self.cells[-1] * 8  # room for the coarse bricks that reach past the edge
                    region = (*(a - big), *(b + big))
                    if (b > a).all() and cl.samples(region) < SKIN_MOST:
                        self._skin = (region, cl.skin(region))
            if self._skin:
                r, s = self._skin
                if x0[0] >= r[0] and x0[1] >= r[1] and x1[0] <= r[2] and x1[1] <= r[3]:
                    return s
        return cl.skin((*x0, *x1))

    def clad(self) -> float:
        """Metres the rock's relief reaches either side of the cliffs' blocks (0: they are left plain)."""
        rock = self.spec.layers[0]
        return 0.7 * rock.span if self.cliffs is not None and rock.crag and self.spec.depth > 0 else 0.0

    def content(self) -> bytes:
        """What every tile depends on besides its place and its distance to the way."""
        if self._content is None:
            sp = {k: v for k, v in vars(self.spec).items() if k not in ("path", "max_bricks")}
            self._content = repr((VERSION, self.whole.key(), sorted(sp.items()), self.cells, FG.textures())).encode()
        return self._content

    def away(self, x, y) -> np.ndarray:
        """How far points count as from the lines."""
        return np.min([_far(p, x, y) + off for p, off in self.lines], axis=0)

    def stand(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """The height things stand at on the finished ground, its own bumps and the dirt round rocks included (a texture's
        stones are not), and the ring each point is in."""
        from .scatter import point_layers

        sp, last = self.spec, len(self.cells) - 1
        L = point_layers(self.t, x, y, 0.25)
        z = np.array(L["height"], float)
        k = (np.minimum(np.searchsorted(np.array(self.reach), self.away(x, y), side="right"), last) if self.lines
             else np.full(len(z), last))
        for ring in np.unique(k):  # a coarse ring leaves the small bumps out
            on, c = k == ring, float(self.cells[ring])
            if sp.relief > 0:
                W = L["materials"][on]
                W = self._patches(W, x[on], y[on], c) if sp.patches > 0 else W
                z[on] += sp.relief * (W * RELIEF).sum(-1) * self._relief(x[on], y[on], c)
            W = L["materials"][on]
            if self.stones is not None and (laid := self.stones.lay(x[on], y[on], c)) is not None:
                z[on] += laid[0]
                W = self._broken(W, laid[1], x[on], y[on], c)
            if sp.depth > 0 and sp.layers[0].crag:  # bare rock's cracks and blocks are large enough to stand in
                from ..look.ground import GEO_CELLS, displacement

                rock = W[:, 0] > 0.05
                bare = np.nonzero(on)[0][rock]
                if len(bare):
                    n = L["normal"][bare]
                    d = displacement(sp.layers, W[rock], FG.up_of(n[:, 2]), np.stack([x, y, z], 1)[bare], n, GEO_CELLS * c)
                    z[bare] += d / np.maximum(n[:, 2], 0.2)
            if self.banks is not None:
                z[on] += self.banks.lift_at(x[on], y[on], c)
        return z, k

    def _read(self, i0: int, j0: int, nx: int, ny: int, step: float) -> dict:
        """``Terrain.raster``'s height and materials, put together from squares that are worked out once: tiles, levels and rings
        read much of the same ground, and every sample is a function of its place alone."""
        n = CHUNK
        ci, cj = np.arange(i0 // n, (i0 + nx - 1) // n + 1), np.arange(j0 // n, (j0 + ny - 1) // n + 1)
        rows = []
        for j in cj:
            row = []
            for i in ci:
                key = (step, int(i), int(j))
                with self._lock:
                    f = self._read_here.get(key)
                    mine = f is None
                    if mine:
                        f = self._read_here[key] = Future()
                        if len(self._read_here) > CHUNKS_KEPT:
                            self._read_here.popitem(last=False)
                if mine:
                    try:
                        progress.check()
                        R = self.t.raster(key[1] * n, key[2] * n, n, n, step)
                        f.set_result((R["height"], R["materials"]))
                    except BaseException as e:
                        f.set_exception(e)
                        with self._lock:
                            self._read_here.pop(key, None)
                        raise
                row.append(f.result())
            rows.append(row)
        at = (slice(j0 - int(cj[0]) * n, j0 - int(cj[0]) * n + ny), slice(i0 - int(ci[0]) * n, i0 - int(ci[0]) * n + nx))
        return {name: np.concatenate([np.concatenate([c[m] for c in row], 1) for row in rows], 0)[at]
                for m, name in enumerate(("height", "materials"))}

    # -- one lattice ------------------------------------------------------------------------------------------------
    def raw(self, k: int, i0: int, j0: int, nx: int, ny: int) -> dict:
        """Fields at lattice ``k`` before blending: h, nz, D (metres along the normal), W, up, tint."""
        progress.check()
        c = self.cells[k]
        sp = self.spec
        b = k
        while b < len(self.cells) - 1 and self.cells[b] < BASE:
            b += 1
        s = 2 ** (b - k)
        cb = self.cells[b]
        if s == 1:
            R = self._read(i0 - 1, j0 - 1, nx + 2, ny + 2, c)
            h = R["height"]
            W = R["materials"][1:-1, 1:-1]
        else:
            bi, bj = i0 // s - 3, j0 // s - 3
            bn, bm = nx // s + 9, ny // s + 9
            R = self._read(bi, bj, bn, bm, cb)
            gx = np.arange(i0 - 1, i0 + nx + 1) / s - bi
            gy = np.arange(j0 - 1, j0 + ny + 1) / s - bj
            GX, GY = np.meshgrid(gx, gy)
            h = bicubic(R["height"], GX, GY)
            W = np.stack([bilinear(R["materials"][..., m], GX[1:-1, 1:-1], GY[1:-1, 1:-1]) for m in range(6)], -1)
        X, Y = np.meshgrid(np.arange(i0 - 1, i0 + nx + 1) * c, np.arange(j0 - 1, j0 + ny + 1) * c)
        if sp.patches > 0:
            W = self._patches(W, X[1:-1, 1:-1], Y[1:-1, 1:-1], c)
        if sp.relief > 0:
            amt = np.pad((W * RELIEF).sum(-1), 1, mode="edge")
            h = h + sp.relief * amt * self._relief(X, Y, c)
        laid = self.stones.lay(X, Y, c) if self.stones is not None else None
        if laid is not None:
            h = h + laid[0]
            W = self._broken(W, laid[1][1:-1, 1:-1], X[1:-1, 1:-1], Y[1:-1, 1:-1], c)
        dirt = self.banks.lift(X, Y, c) if self.banks is not None else None
        if dirt is not None:
            h = h + dirt[0]
            W = self._loose(W, dirt[1][1:-1, 1:-1], X[1:-1, 1:-1], Y[1:-1, 1:-1], c)
        white = dust = None
        for sn in self.snow:
            got = sn.lay(X, Y, h, c)
            if got is not None:
                h = h + got[0]
                on, dust_ = got[1][1:-1, 1:-1], got[2][1:-1, 1:-1]
                W = SN.weights(W, on, dust_, SN.waves(X[1:-1, 1:-1], Y[1:-1, 1:-1], sn.seed, c))
                white = on if white is None else np.maximum(white, on)
                dust = dust_ if dust is None else np.maximum(dust, dust_)
        gx = (h[1:-1, 2:] - h[1:-1, :-2]) / (2 * c)
        gy = (h[2:, 1:-1] - h[:-2, 1:-1]) / (2 * c)
        nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
        h, X, Y = h[1:-1, 1:-1], X[1:-1, 1:-1], Y[1:-1, 1:-1]
        up = FG.up_of(nz)
        out = {"h": h, "nz": nz, "up": up, "W": W, "D": np.zeros_like(h)}
        out["tint"] = 0.5 + 0.5 * sp.tint * fbm(X, Y, self.t.seed, 14.0, 3, salt=811) if sp.tint > 0 else np.full_like(h, 0.5)
        if white is not None and dust is not None:  # snow has one white, darker where dust gathers
            out["tint"] = out["tint"] * (1 - 0.85 * white) + 0.85 * white * (0.5 - 0.22 * dust)
        cf = self.cliffs
        fade = cf.fade(c) if cf is not None else 0.0
        out["cliff"] = np.full_like(h, fade)
        if sp.depth > 0 and c < PLAIN:
            from ..look.ground import GEO_CELLS, displacement

            n = np.stack([-gx * nz, -gy * nz, nz], -1).reshape(-1, 3)
            p = np.stack([X, Y, h], -1).reshape(-1, 3)
            d = displacement(sp.layers, W.reshape(-1, W.shape[-1]), up.ravel(), p, n, GEO_CELLS * c)
            out["D"] = d.reshape(h.shape)
        return out

    def sub(self, k: int, s: int, i0: int, j0: int, nx: int, ny: int) -> dict:
        """Fields of ring ``k`` at every ``s``-th sample (its coarser levels): the ring of that cell where there is one."""
        lv = int(math.log2(s))
        if k + lv < len(self.cells):
            return self.raw(k + lv, i0 // s, j0 // s, nx, ny)
        far = len(self.cells) - 1
        q = s // 2 ** (far - k)  # past the far cell: its own samples, thinned
        f = self.raw(far, i0 // s * q, j0 // s * q, (nx - 1) * q + 1, (ny - 1) * q + 1)
        return {n: v[::q, ::q] for n, v in f.items()}

    def _patches(self, W, X, Y, c: float) -> np.ndarray:
        """Grass and sand worn through to soil and stones in uneven spots, as the ground outdoors is."""
        W, amount = W.copy(), self.spec.patches
        for size, salt, into, share in ((5.0, 851, 2, 0.75), (2.2, 871, 1, 0.65)):  # soil, then stones
            bare = smoothstep(0.5 - 0.6 * amount, 1.02 - 0.6 * amount, 0.5 + 1.1 * self._waves(X, Y, c, size, salt)) * share
            for m in (3, 4):  # grass, sand
                moved = W[..., m] * bare
                W[..., m] -= moved
                W[..., into] += moved
        # where two materials meet they run into each other in tufts and crumbs, not along a line
        total = W.sum(-1, keepdims=True)
        for m in range(W.shape[-1]):
            if W[..., m].any():
                W[..., m] *= np.exp(16.0 * amount * (0.7 * self._waves(X, Y, c, 0.55, 907 + 13 * m) + self._waves(X, Y, c, 0.2, 1009 + 13 * m)))
        return W * (total / np.maximum(W.sum(-1, keepdims=True), 1e-12))

    def _loose(self, W, much, X, Y, c: float) -> np.ndarray:
        """What piles up against a rock: earth with stones in it in place of grass and bare rock; sand and snow as they are."""
        stones = 0.45 * smoothstep(-0.1, 0.35, self._waves(X, Y, c, 0.4, 947))
        much = smoothstep(0.15, 0.85, much + 0.9 * (self._waves(X, Y, c, 0.5, 953) + self._waves(X, Y, c, 0.16, 967)) * np.minimum(4 * much, 1))  # a ragged edge
        W = W.copy()
        for m, share in ((0, 0.9), (3, 0.9), (4, 0.35)):  # rock, grass, and some stones in the sand
            moved = W[..., m] * much * (share if m != 4 else share * stones)
            W[..., m] -= moved
            W[..., 1] += moved * (stones if m != 4 else 1.0)
            W[..., 2] += moved * (1 - stones if m != 4 else 0.0)
        return W

    def _broken(self, W, much, X, Y, c: float) -> np.ndarray:
        """Broken stone with earth between it, in place of everything but snow."""
        waves = self._waves(X, Y, c, 2.0, 971)
        stones = 0.2 + 0.5 * smoothstep(-0.25, 0.2, waves)
        much = smoothstep(0.1, 0.9, much + 0.8 * waves * np.minimum(4 * much, 1))  # a ragged edge
        W = W.copy()
        for m in (0, 2, 3, 4):
            moved = W[..., m] * much
            W[..., m] -= moved
            W[..., 1] += moved * stones
            W[..., 2] += moved * (1 - stones)
        return W

    def beds(self, x, y, z, c: float) -> np.ndarray:
        """Lighter and darker beds of bare rock at world points, added to the tint: level, a little wavy, without beds thinner
        than cells of ``c`` can hold. A canyon's walls show them from kilometres away."""
        amount = 0.45 * self.spec.bands * BEDDED.get(self.spec.layers[0].material, 0.0)
        out = np.zeros(np.broadcast(x, y, z).shape)
        if amount <= 0:
            return out
        z = z + 3.0 * gradient(x / 160.0, y / 160.0, self.t.seed, 891)
        for o, (lam, a) in enumerate(((31.0, 1.0), (11.0, 0.9), (4.3, 0.7), (1.6, 0.45), (0.5, 0.3))):
            fade = float(np.clip(lam / (4 * c) - 1, 0, 1))
            if fade > 0:
                out += a * fade * np.tanh(3.0 * gradient(z / lam, (x + 0.6 * y) / (90.0 * lam) + 11.3 * o, self.t.seed, 893 + o))
        return amount * out

    def _relief(self, X, Y, c: float) -> np.ndarray:
        return self._waves(X, Y, c, self.spec.relief_size, 831)

    def _waves(self, X, Y, c: float, lam: float, salt: int) -> np.ndarray:
        """Bumps and hollows of ``lam`` metres and down, without waves the cell can't hold."""
        amp, tot, out = 1.0, 0.0, np.zeros_like(X)
        for o in range(6):
            fade = float(np.clip(lam / (4 * c) - 1, 0, 1))
            if fade > 0:
                out += amp * fade * gradient(X / lam + 7.7 * o, Y / lam - 3.1 * o, self.t.seed, salt + o)
            tot += amp
            amp *= 0.55
            lam *= 0.5
        return out / tot

    # -- with the blend to the next ring -----------------------------------------------------------------------------
    def dist(self, k: int, i0: int, j0: int, nx: int, ny: int) -> np.ndarray:
        """Distance to the path on lattice ``k`` (read every 8 cells, which is exact to well under a cell)."""
        c = self.cells[k] * BRICK
        a, b = i0 // BRICK, j0 // BRICK
        X, Y = np.meshgrid(np.arange(a, a + nx // BRICK + 3) * c, np.arange(b, b + ny // BRICK + 3) * c)
        d = self.away(X, Y)
        GX, GY = np.meshgrid(np.arange(i0, i0 + nx) / BRICK - a, np.arange(j0, j0 + ny) / BRICK - b)
        return bilinear(d, GX, GY)

    def join(self, k: int) -> tuple[float, float]:
        """The distances from the path between which ring ``k`` turns into the next one: done before that one comes up from under
        it (``_tuck``)."""
        R = self.reach[k]
        return 0.7 * R, max(R - 4 * BRICK * self.cells[k], 0.75 * R)

    def fields(self, k: int, i0: int, j0: int, nx: int, ny: int) -> dict:
        f = self.raw(k, i0, j0, nx, ny)
        if k == len(self.cells) - 1:
            return f
        d = self.dist(k, i0, j0, nx, ny)
        s = smoothstep(*self.join(k), d)
        if not (s > 0).any():
            return f
        ci, cj = i0 // 2 - 1, j0 // 2 - 1
        o = self.raw(k + 1, ci, cj, nx // 2 + 4, ny // 2 + 4)
        GX, GY = np.meshgrid(np.arange(i0, i0 + nx) / 2 - ci, np.arange(j0, j0 + ny) / 2 - cj)
        for name in ("h", "nz", "up", "D", "tint", "cliff"):
            f[name] = f[name] * (1 - s) + bilinear(o[name], GX, GY) * s
        f["W"] = f["W"] * (1 - s)[..., None] + np.stack(
            [bilinear(o["W"][..., m], GX, GY) for m in range(f["W"].shape[-1])], -1) * s[..., None]
        return f


def _columns(sh: Sheet, k: int, box, hole: bool = True) -> np.ndarray:
    """The brick columns (i, j) ring ``k`` holds."""
    c = sh.cells[k] * BRICK
    far = k == len(sh.cells) - 1
    lo, hi = np.array(box[:2]), np.array(box[2:])
    if not far:
        on = [(p, sh.reach[k] - off + c) for p, off in sh.lines if off < sh.reach[k]]
        if not on:
            return np.zeros((0, 2), np.int64)
        lo = np.maximum(lo, np.min([p.min(0) - r for p, r in on], axis=0))
        hi = np.minimum(hi, np.max([p.max(0) + r for p, r in on], axis=0))
    a, b = np.floor(lo / c + 1e-9).astype(int), np.ceil(hi / c - 1e-9).astype(int)
    if (b <= a).any():
        return np.zeros((0, 2), np.int64)
    I, J = np.meshgrid(np.arange(a[0], b[0]), np.arange(a[1], b[1]))
    ij = np.stack([I.ravel(), J.ravel()], 1).astype(np.int64)
    if not sh.lines or (far and not hole):
        return ij
    d = sh.away((ij[:, 0] + 0.5) * c, (ij[:, 1] + 0.5) * c)
    keep = np.ones(len(ij), bool)
    if not far:
        keep &= d < sh.reach[k]
    if k > 0 and hole:
        keep &= d > sh.reach[k - 1] - OVERLAP * c
    return ij[keep]


def _tile_bricks(sh: Sheet, k: int, lv: int, ij: np.ndarray, z0: float, these: np.ndarray | None = None,
                 F: dict | None = None) -> tuple:
    """Bricks of the columns ``ij`` (all in one work tile) at level ``lv`` over ring ``k``: coords, distances, channel.
    ``these``: just these bricks (column's row in ``ij``, height), whatever they hold. ``F``: the fields, when they are known."""
    from ..unified.bricks import KEEP

    c = sh.cells[k]
    s = 1 << lv
    a, b = ij.min(0), ij.max(0) + 1
    i0, j0 = int(a[0]) * BRICK * s, int(a[1]) * BRICK * s
    n = (b - a) * BRICK + 1
    e1 = 1 if sh.cliffs is not None else 0  # a sample more all round, for the bricks beside a cliff's jumps
    if F is not None:
        pass
    elif lv == 0:
        F = sh.fields(k, i0 - e1, j0 - e1, int(n[0]) + 2 * e1, int(n[1]) + 2 * e1)
    else:  # a coarser look at the same surface: every s-th sample of it
        F = sh.sub(k, s, i0 - e1 * s, j0 - e1 * s, int(n[0]) + 2 * e1, int(n[1]) + 2 * e1)
    f = {n_: v[e1:v.shape[0] - e1, e1:v.shape[1] - e1] for n_, v in F.items()}
    cl = c * s
    top = f["h"] + f["D"] / f["nz"]
    u = (ij - a) * BRICK
    o = np.arange(BRICK + 1)
    col = top[u[:, 1, None, None] + o[None, :, None], u[:, 0, None, None] + o[None, None, :]]
    clad = sh.clad()  # metres the rock's own relief reaches on the cliffs' blocks
    pad = KEEP * cl
    wall = np.zeros(len(ij), bool)  # columns a cliff reaches: its blocks stand out of the ground's surface and into it
    zlo, zhi = col.min((1, 2)) - pad, col.max((1, 2)) + pad
    if sh.cliffs is not None and f["cliff"].max() > 0:
        x0, x1 = ij.min(0) * BRICK * cl, (ij.max(0) + 1) * BRICK * cl
        skin = sh.skin(x0, x1)
        if skin.any:
            half = 0.87 * BRICK * cl  # half a brick's diagonal
            wall, a_, b_ = skin.spans((ij[:, 0] + 0.5) * BRICK * cl, (ij[:, 1] + 0.5) * BRICK * cl, half)
            zlo, zhi = np.where(wall, np.minimum(zlo, a_ - clad), zlo), np.where(wall, np.maximum(zhi, b_ + clad), zhi)
    lo = np.floor((zlo - z0) / (BRICK * cl)).astype(np.int64)
    hi = np.floor((zhi - z0) / (BRICK * cl)).astype(np.int64)
    cnt = hi - lo + 1
    r = np.repeat(np.arange(len(ij)), cnt)
    kz = lo[r] + np.arange(len(r)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    if wall.any():  # a tall wall's columns hold many bricks nowhere near it
        zm = z0 + (kz + 0.5) * BRICK * cl
        far = np.zeros(len(r), bool)
        on = np.nonzero(wall[r])[0]
        dm = skin.near(np.stack([(ij[r[on], 0] + 0.5) * BRICK * cl, (ij[r[on], 1] + 0.5) * BRICK * cl, zm[on]], 1))[0]
        a_, b_ = sh.cliffs.reach()
        far[on] = (dm > b_ + half + pad + clad) | (dm < -a_ - half - pad - clad)
        far &= (zm - half > col.max((1, 2))[r] + pad) | (zm + half < col.min((1, 2))[r] - pad)
        r, kz = r[~far], kz[~far]
    if these is not None:
        r, kz = these[:, 0], these[:, 1]
    elif len(r) > MOST_AT_ONCE and len(ij) > 16:  # a tall cliff in fine bricks: in parts, or it takes gigabytes
        ax = int(np.argmax(np.ptp(ij, axis=0)))
        left = ij[:, ax] < (int(ij[:, ax].min()) + int(ij[:, ax].max()) + 1) // 2
        got = []
        for g in (ij[left], ij[~left]):
            q, m = (g.min(0) - a) * BRICK, (g.max(0) + 1 - g.min(0)) * BRICK + 1 + 2 * e1
            got.append(_tile_bricks(sh, k, lv, g, z0, F={n_: v[q[1]:q[1] + m[1], q[0]:q[0] + m[0]] for n_, v in F.items()}))
        return tuple(np.concatenate(v) for v in zip(*got, strict=True))
    e = np.arange(BRICK)
    at = (u[r, 1, None, None] + e[None, :, None], u[r, 0, None, None] + e[None, None, :])
    z = z0 + (kz[:, None] * BRICK + e[None]) * cl  # (m, 8)
    d = (z[:, :, None, None] - f["h"][at][:, None]) * f["nz"][at][:, None] - f["D"][at][:, None]
    d = d.reshape(len(r), 512)
    if wall.any():
        band = on = np.nonzero(wall[r])[0]
        m = np.broadcast_to(f["cliff"][at][:, None], (len(r), 8, 8, 8)).reshape(len(r), 512)
        X = (ij[r, 0, None] * BRICK + e[None]) * cl  # (m, 8)
        Y = (ij[r, 1, None] * BRICK + e[None]) * cl
        # a look at eight places of each brick first: most hold no surface
        o8 = np.array([(i, j, l) for l in (2, 6) for j in (2, 6) for i in (2, 6)])
        h8 = o8 @ (1, 8, 64)
        skip, plain = np.zeros(len(r), bool), np.zeros(len(r), bool)
        for q0 in range(0, len(on), 16384):
            g = on[q0:q0 + 16384]
            P = np.stack([X[g][:, o8[:, 0]], Y[g][:, o8[:, 1]], z[g][:, o8[:, 2]]], -1).reshape(-1, 3)
            some = (skin.at(P)[:, 5].reshape(-1, 8) > 0).any(1)  # the rest holds plain ground
            plain[g[~some]] = True
            g, P = g[some], P[np.repeat(some, 8)]
            dc = sh.cliffs.carve(P, d[g][:, h8].ravel(), m[g][:, h8].ravel(), skin, cl).reshape(-1, 8)
            steep = np.maximum(CARVE_SLOPE * cl, (dc.max(1) - dc.min(1)) / 4)  # metres it may change in a cell
            far = (np.abs(dc).min(1) > 3.5 * steep + pad + clad) & (np.abs(np.sign(dc).sum(1)) == 8)
            d[g[far]] = np.sign(dc[far, :1]) * 8 * cl
            skip[g[far]] = True
        on, band = on[~(skip | plain)[on]], band[~plain[band]]
        for q0 in range(0, len(on), 256):
            g = on[q0:q0 + 256]
            P = np.stack(np.broadcast_arrays(X[g][:, None, None, :], Y[g][:, None, :, None], z[g][:, :, None, None]), -1).reshape(-1, 3)
            cut = sh.cliffs.carve(P, d[g].ravel(), m[g].ravel(), skin, cl)
            if clad:
                n_ = np.stack(np.gradient(cut.reshape(-1, 8, 8, 8), axis=(3, 2, 1)), -1).reshape(-1, 3)
                cut = _clad(sh, P, cut, n_, m[g].ravel(), skin, cl)
            d[g] = cut.reshape(len(g), 512)
    # blocks end in jumps, not slopes: a brick beside one is kept even when its own samples are all well inside
    keep = np.abs(d).min(1) <= np.where(wall[r], STEEP_KEEP, KEEP) * cl
    keep |= wall[r] & (d.min(1) < 0) & (d.max(1) > 0)
    if these is not None:
        keep[:] = True
    elif wall.any() and len(band):
        # of the rest only those next to a kept brick, or at this tile's edge, can hold a side of the surface
        g = band[~keep[band]]
        co = np.stack([ij[r, 0] - a[0] + 1, ij[r, 1] - a[1] + 1, kz - kz.min() + 1], 1)
        key = lambda v: (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]
        have = np.sort(key(co[keep]))
        edge = ((co[g, :2] == 1) | (co[g, :2] == b - a)).any(1)
        for ax in range(3):
            for dv in (-1, 1):
                w = co[g].copy()
                w[:, ax] += dv
                edge |= np.isin(key(w), have)
        g = g[edge]
        keep[g] = _beside(sh, F, u[r[g]] + e1, (X[g], Y[g], z[g]), d[g, 0] < 0, cl, skin)
    r, kz, d = r[keep], kz[keep], d[keep]
    v = 2 * np.arange(4) + 1
    at = (u[r, 1, None, None] + v[None, :, None], u[r, 0, None, None] + v[None, None, :])
    W, tint, up = f["W"][at], f["tint"][at], f["up"][at]  # (n, 4, 4, ...): the same at every height
    ch = np.repeat(FG.packed(W, tint, up)[:, None], 4, 1).reshape(len(r), 64, FG.WIDTH)
    mid = lambda g: tuple(((q_[g, None] * BRICK) + v[None]) * cl for q_ in (ij[r, 0], ij[r, 1], kz))
    bedded = sh.spec.bands > 0 and sh.spec.layers[0].material in BEDDED
    on = np.nonzero(W[..., 0].max((1, 2)) > 0.05)[0] if bedded else np.zeros(0, np.int64)
    if len(on):
        x, y, zz = mid(on)
        b_ = sh.beds(x[:, None, None, :], y[:, None, :, None], z0 + zz[:, :, None, None], cl) * W[on][:, None, ..., 0]
        ch[on, :, FG.TINT] = np.rint(np.clip(tint[on][:, None] + b_, 0, 1) * 255).astype(np.uint8).reshape(len(on), 64)
    on = np.nonzero(wall[r])[0]
    if len(on):  # a cliff is bare rock, whatever lies on the ground above it
        w = (v + 0.0) * cl
        x, y = (ij[r[on], a_, None] * BRICK * cl + w[None] for a_ in (0, 1))
        zz = z0 + kz[on, None] * BRICK * cl + w[None]
        P = np.stack(np.broadcast_arrays(x[:, None, None, :], y[:, None, :, None], zz[:, :, None, None]), -1).reshape(-1, 3)
        k3 = skin.at(P)
        many = lambda q_: np.repeat(q_[on][:, None], 4, 1).reshape(len(P), *q_.shape[3:])
        # rock where the wall is steep, and where a block is gone: inside the old ground, or where the cut's own face leans
        nz = _lean(d[on].reshape(-1, 8, 8, 8), k3[:, 7])
        hollow = smoothstep(0.06, 0.25, -k3[:, 4] / sh.cliffs.small)
        face = smoothstep(0.75, 0.5, nz) * np.minimum(20 * k3[:, 5], 1)
        bare = (np.maximum(np.clip(1.6 * k3[:, 6], 0, 1), np.maximum(hollow, face)) * np.minimum(many(f["cliff"][at]) * 2, 1))[:, None]
        rock = np.zeros((len(P), W.shape[-1]))
        rock[:, 0] = 1
        beds = sh.beds(*P.T, cl) * (many(W)[:, 0] * (1 - bare[:, 0]) + bare[:, 0]) if bedded else 0.0
        ch[on] = FG.packed(many(W) * (1 - bare) + rock * bare, many(tint) + beds, many(up) * (1 - bare[:, 0]) + FG.up_of(nz) * bare[:, 0]).reshape(len(on), 64, FG.WIDTH)
    q = np.rint((np.clip(d / (4.0 * cl), -1, 1) + 1) * 127.5).astype(np.uint8)
    return np.concatenate([ij[r], kz[:, None]], 1), q, ch


def _lean(d: np.ndarray, other) -> np.ndarray:
    """The height of the surface's own normal at a brick's 4 x 4 x 4 channel samples, from its distances (n, z, y, x);
    ``other`` where a brick holds no slope."""
    lo, hi = np.array([0, 2, 4, 5]), np.array([2, 4, 6, 7])
    m = (d[:, :, :, lo] + d[:, :, :, hi]) / 2  # each axis' slope over two cells, the other axes averaged alike
    m = (m[:, :, lo] + m[:, :, hi]) / 2
    gz = (m[:, hi] - m[:, lo]).reshape(-1)
    m = (d[:, lo] + d[:, hi]) / 2
    gx = (m[:, :, lo] + m[:, :, hi]) / 2
    gx = (gx[:, :, :, hi] - gx[:, :, :, lo]).reshape(-1)
    gy = m[:, :, hi] - m[:, :, lo]
    gy = ((gy[:, :, :, lo] + gy[:, :, :, hi]) / 2).reshape(-1)
    n = np.sqrt(gx * gx + gy * gy + gz * gz)
    return np.where(n > 1e-9, gz / np.maximum(n, 1e-9), other)


class _Tiles:
    """Built tiles kept for the next build of the same ground: when the camera's way changes, only the tiles whose place in the
    rings changed are made again. Oldest out first; safe from the pool's threads."""

    MOST = 400 << 20  # bytes

    def __init__(self):
        self.kept: OrderedDict[bytes, tuple] = OrderedDict()
        self.size, self.lock = 0, threading.Lock()

    def get(self, sh: Sheet, k: int, lv: int, ij: np.ndarray, z0: float) -> tuple:
        h = hashlib.blake2b(sh.content(), digest_size=20)
        h.update(repr((k, lv, z0)).encode())
        h.update(ij.astype(np.int64).tobytes())
        if lv == 0 and k < len(sh.cells) - 1:  # the finest level fades into the next ring by its distance to the way
            c = sh.cells[k] * BRICK
            a, b = ij.min(0) - 2, ij.max(0) + 4
            d = sh.away(*np.meshgrid(np.arange(a[0], b[0]) * c, np.arange(a[1], b[1]) * c))
            h.update(d.tobytes() if (d > sh.join(k)[0]).any() else b"inside")
        if sh.banks is not None:
            c = sh.cells[k] * BRICK * 2**lv
            a, b = (ij.min(0) - 2) * c, (ij.max(0) + 4) * c
            h.update(sh.banks.key(a[0], a[1], b[0], b[1]))
        key = h.digest()
        with self.lock:
            if key in self.kept:
                self.kept.move_to_end(key)
                return self.kept[key]
        got = _tile_bricks(sh, k, lv, ij, z0)
        with self.lock:
            if key not in self.kept:
                self.kept[key] = got
                self.size += sum(a.nbytes for a in got)
                while self.size > self.MOST:
                    self.size -= sum(a.nbytes for a in self.kept.popitem(last=False)[1])
        return got


TILES = _Tiles()


def _clad(sh: Sheet, P, d, n, m, skin, cl: float) -> np.ndarray:
    """The cut cliffs' distances ``d`` at ``P`` with the rock's own relief on their faces, laid on by the faces' slopes ``n``."""
    from ..look.ground import GEO_CELLS, displacement

    on = np.nonzero(np.abs(d) < sh.clad() + 4 * cl)[0]
    if not len(on):
        return d
    hold = np.minimum(3 * m[on] * skin.at(P[on])[:, 5], 1)
    on, hold = on[hold > 0], hold[hold > 0]
    if not len(on):
        return d
    n = n[on] / np.maximum(np.linalg.norm(n[on], axis=1), 1e-9)[:, None]
    d = d.copy()
    d[on] -= hold * displacement(sh.spec.layers[:1], np.ones((len(on), 1)), FG.up_of(n[:, 2]), P[on], n, GEO_CELLS * cl)
    return d


def _beside(sh: Sheet, F: dict, u, xyz, inside, cl: float, skin) -> np.ndarray:
    """Which bricks that hold no surface themselves have one right at a side: a sample just outside is on the other side."""
    t = np.arange(BRICK)
    A, B = (v.ravel() for v in np.meshgrid(t, t))
    out = np.concatenate([np.insert(np.stack([A, B], 1), ax, v, axis=1) for ax in range(3) for v in (-1, BRICK)])  # (384, 3)
    got = np.zeros(len(u), bool)
    for q0 in range(0, len(u), 256):
        w = u[q0:q0 + 256]
        x, y, z = (v[q0:q0 + 256, :1] + out[None, :, a] * cl for a, v in enumerate(xyz))
        at = (w[:, 1, None] + out[None, :, 1], w[:, 0, None] + out[None, :, 0])
        d = ((z - F["h"][at]) * F["nz"][at] - F["D"][at]).ravel()
        P, m = np.stack([x, y, z], -1).reshape(-1, 3), F["cliff"][at].ravel()
        ground, d = d, sh.cliffs.carve(P, d, m, skin, cl)
        if sh.clad():
            on = np.nonzero(np.abs(d) < sh.clad())[0]
            n_ = np.stack([sh.cliffs.carve(P[on] + cl * np.eye(3)[a], ground[on], m[on], skin, cl) - d[on] for a in range(3)], 1)
            d[on] = _clad(sh, P[on], d[on], n_, m[on], skin, cl)
        got[q0:q0 + 256] = ((d.reshape(len(w), -1) < 0) != inside[q0:q0 + 256, None]).any(1)
    return got


def _number(b: np.ndarray) -> np.ndarray:
    """One integer a brick."""
    b = b.astype(np.int64) + (1 << 20)
    return (b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2]


def _held(co: np.ndarray) -> np.ndarray:
    """Which bricks belong to the ground: not those of a block of rock that hangs in the air because everything round it has
    fallen. Such a block's bricks touch no others and don't reach the edge of the region, where its hold may lie outside."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    key = _number(co)
    o = np.argsort(key)
    at = key[o]
    a, b = [], []
    for step in np.ndindex(3, 3, 3):
        if step <= (1, 1, 1):  # each pair once
            continue
        want = _number(co + (np.array(step) - 1))
        i = np.minimum(np.searchsorted(at, want), len(at) - 1)
        hit = np.nonzero(at[i] == want)[0]
        a.append(hit)
        b.append(o[i[hit]])
    i, j = np.concatenate(a), np.concatenate(b)
    n, part = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), (len(co), len(co))), directed=False)
    if n == 1:
        return np.ones(len(co), bool)
    col = co[:, :2] - co[:, :2].min(0) + 1
    have = np.zeros(col.max(0) + 2, bool)
    have[col[:, 0], col[:, 1]] = True
    edge = ~(have[col[:, 0] - 1, col[:, 1]] & have[col[:, 0] + 1, col[:, 1]] & have[col[:, 0], col[:, 1] - 1] & have[col[:, 0], col[:, 1] + 1])
    keep = np.zeros(n, bool)
    keep[part[edge]] = True
    return keep[part]


def _tuck(sh: Sheet, k: int, lv: int, co: np.ndarray, vox: np.ndarray, ends: tuple) -> np.ndarray:
    """The distances of a sheet with its rims bent down under the sheet that goes on there: ring ``k``'s inner rim under the finer
    ring, and a part's far sides (``ends``: x and y, or None) under the next part. The last cell of a sheet is drawn with a
    coarser level's corners, up to some millimetres off: lying on top, it would let a low camera look in under it."""
    c = sh.cells[k]
    b, cl = BRICK * c, c * (1 << lv)
    inner = sh.reach[k - 1] if k > 0 else 0.0
    cols, row = np.unique(co[:, :2], axis=0, return_inverse=True)
    p = (cols[:, None] * BRICK + np.stack(np.meshgrid(np.arange(BRICK), np.arange(BRICK)), -1).reshape(1, -1, 2)) * cl  # (n, 64, 2)
    low = np.zeros(p.shape[:2])
    if inner > 0:
        near = np.nonzero(sh.away(*((cols + 0.5) * BRICK * cl).T) < inner + BRICK * cl)[0]
        if len(near):
            q = p[near]
            low[near] = 1 - smoothstep(inner - 2 * b, inner - b, sh.away(q[..., 0].ravel(), q[..., 1].ravel())).reshape(q.shape[:2])
    for ax, end in enumerate(ends):
        if end is not None:
            low = np.maximum(low, smoothstep(end - 0.75 * b, end - c, p[..., ax]))
    low = np.rint(low * 2 * c / cl * 127.5 / 4).astype(np.int16)[row.ravel()]
    on = np.nonzero(low.any(1))[0]
    if len(on):
        vox = vox.copy()
        v = vox[on].reshape(len(on), BRICK, -1)
        vox[on] = np.minimum(v + low[on][:, None], 255).astype(vox.dtype).reshape(len(on), -1)
    return vox


def _store(sh: Sheet, k: int, ij: np.ndarray, z0: float, name: str, pool, ends: tuple | None = None) -> Any:
    """Ring ``k``'s bricks over the columns ``ij``. ``ends``: this sheet is one of several (``_tuck``); None: it lies alone."""
    from ..unified.bricks import BrickStore, Level, morton

    c = sh.cells[k]
    span = int((ij.max(0) - ij.min(0)).max()) + 1
    levels = max(1, int(math.ceil(math.log2(max(span, 1)))) - 2)  # the top level is at most 8 bricks across
    big = 1 << (levels - 1)
    org = np.floor(ij.min(0) / big).astype(np.int64) * big - big  # bricks; whole top-level bricks, so levels nest
    out = []
    jobs = []
    cols, get = ij, progress.carried(TILES.get)
    for lv in range(levels):
        tile = cols // TILE
        key = tile[:, 0] * (1 << 30) + tile[:, 1]
        order = np.argsort(key, kind="stable")
        cut = np.nonzero(np.diff(key[order]))[0] + 1
        jobs.append([pool.submit(get, sh, k, lv, cols[g], z0) for g in np.split(order, cut)])
        cols = np.unique(cols >> 1, axis=0)
    below = None
    total, done = sum(map(len, jobs)), 0
    for lv, js in enumerate(jobs):
        parts = []
        for j in js:
            try:
                while not j.done():
                    progress.check()
                    wait((j,), timeout=0.05)
            except progress.Stopped:
                for q in sum(jobs[lv:], []):
                    q.cancel()
                raise
            parts.append(j.result())
            done += 1
            progress.report(done, total, "Building the ground")
        if below is not None:  # a cliff's coarse blocks may lie elsewhere than its fine ones: every brick needs its parent
            have = np.concatenate([p[0] for p in parts])
            up = np.unique(below >> 1, axis=0)
            up = up[~np.isin(_number(up), _number(have))]
            if len(up):
                cols, row = np.unique(up[:, :2], axis=0, return_inverse=True)
                tile = cols // TILE
                for g in np.unique(tile, axis=0):
                    on = (tile == g).all(1)
                    new = np.cumsum(on) - 1
                    m = on[row.ravel()]
                    parts.append(_tile_bricks(sh, k, lv, cols[on], z0, np.stack([new[row.ravel()[m]], up[m, 2]], 1)))
        co, vox, chan = (np.concatenate([p[a] for p in parts]) for a in range(3))
        if sh.cliffs is not None and len(co):
            on = _held(co)
            co, vox, chan = co[on], vox[on], chan[on]
        below = co.copy()
        if ends is not None and len(co):
            vox = _tuck(sh, k, lv, co, vox, ends)
        co[:, :2] -= org >> lv
        o = np.argsort(morton(co), kind="stable")
        L = Level(co[o], vox[o])
        L.voxels[FG.CHANNEL] = chan[o]
        out.append(L)
    st = BrickStore(np.array([org[0] * BRICK * c, org[1] * BRICK * c, z0]), float(c), out, lipschitz=1.0, dense_top=False,
                    name=name)
    st.voxel_channels[FG.CHANNEL] = FG.channel()
    st.ground = FG.Surface(sh.spec.layers, float(c) if sh.spec.depth > 0 else 0.0)
    st.lipschitz = st.measured_slope()
    return st


def reader(t: Terrain, cell: float):
    """``height(x, y)`` of the terrain at any points, on top of its snow."""
    from .scatter import point_layers

    def height(x, y):
        got = point_layers(t, x, y, cell)
        return got["height"] + got.get("snow_depth", 0.0)

    return height


def _foot(st) -> float:
    """The height in a rock where it is nearly as wide as anywhere: a stone lies on its broad side, not on a corner."""
    lo, hi = (np.asarray(v, float) for v in st.bounds())
    ij = np.asarray(st.levels[0].coord, np.int64) if st.levels else np.zeros((0, 3), np.int64)
    if not len(ij):
        return float(lo[2])
    zs = np.unique(ij[:, 2])
    wide = np.array([np.prod(np.ptp(ij[ij[:, 2] == z][:, :2], axis=0) + 1.0) for z in zs])
    k = int(np.argmax(wide))
    while k > 0 and wide[k - 1] >= 0.7 * wide.max():  # down to where it narrows, whatever foot is under that
        k -= 1
    z = st.origin[2] + (zs[k] + 0.5) * BRICK * st.cell
    return float(np.clip(z, lo[2], lo[2] + 0.45 * (hi - lo)[2]))


def place_rocks(sh: Sheet, box, stores: list) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per rock model the (n, 3, 4) matrices Terrain Scatter gives it, and the ground's (n, 2) slope there: each rock stands on the finished ground, sunk by the
    stage's share of its own height. Rocks too small for the ground's cell where they lie are left out."""
    from .scatter import scatter

    t = sh.t
    lo = np.array([st.bounds()[0] for st in stores], np.float64)
    hi = np.array([st.bounds()[1] for st in stores], np.float64)
    big = np.max(hi - lo, axis=1)
    broad = np.array([_foot(st) for st in stores])
    out: list[list] = [[] for _ in stores]
    lean: list[list] = [[] for _ in stores]
    for si, s in enumerate(t.stages):
        if s["kind"] != "scatter":
            continue
        most = float(np.max(big)) * float(s.get("scale", (0.6, 1.4))[1])
        seen = next((k for k in range(len(sh.cells) - 1, -1, -1) if most >= 2 * sh.cells[k]), None)
        if seen is None:
            continue
        region = np.array(box, np.float64)
        if seen < len(sh.cells) - 1:  # small stones: only where the ground is fine enough to show them
            on = [(p, sh.reach[seen] - off) for p, off in sh.lines if off < sh.reach[seen]]
            if not on:
                continue
            region[:2] = np.maximum(region[:2], np.min([p.min(0) - r for p, r in on], axis=0))
            region[2:] = np.minimum(region[2:], np.max([p.max(0) + r for p, r in on], axis=0))
        if (region[2:] <= region[:2]).any():
            continue
        n = float(np.prod((region[2:] - region[:2]) / max(float(s.get("spacing", 8.0)), 0.05)))
        if n > 4e6:
            raise ValueError("Terrain Scatter would throw over 4 million rocks here: raise its Spacing or build a smaller tile")
        pts = scatter(t, tuple(region), si)
        pos = pts["position"]
        if not len(pos):
            continue
        which = pts["asset"] % len(stores)
        size = pts["pscale"]
        z, k = sh.stand(pos[:, 0], pos[:, 1])
        keep = big[which] * size >= 2 * np.array(sh.cells)[k]
        w, x, y, q = pts["orient"].T
        R = np.stack([1 - 2 * (y * y + q * q), 2 * (x * y - w * q), 2 * (x * q + w * y),
                      2 * (x * y + w * q), 1 - 2 * (x * x + q * q), 2 * (y * q - w * x),
                      2 * (x * q - w * y), 2 * (y * q + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
        foot = np.maximum(broad[which], lo[which, 2] + float(s.get("sink", 0.1)) * (hi - lo)[which, 2])  # the level of the rock that meets the ground
        mid = (lo + hi)[which] / 2
        mid[:, 2] = foot
        M = np.concatenate([R * size[:, None, None], np.zeros((len(pos), 3, 1))], 2)
        at = np.stack([pos[:, 0], pos[:, 1], z], 1)
        M[:, :, 3] = at - np.einsum("nij,nj->ni", M[:, :, :3], mid)
        for a in range(len(stores)):
            on = keep & (which == a)
            if on.any():
                out[a].append(M[on])
                lean[a].append(-pts["normal"][on, :2] / pts["normal"][on, 2:])
    if sh.stones is not None:
        _fallen(sh, box, lo, hi, broad, out, lean)
    got = [np.concatenate(m) if m else np.zeros((0, 3, 4)) for m in out]
    if sum(len(m) for m in got) > 200_000:
        raise ValueError("over 200,000 rocks on this tile: raise Terrain Scatter's Spacing or lower its Density")
    return got, [np.concatenate(m) if m else np.zeros((0, 2)) for m in lean]


def _fallen(sh: Sheet, box, lo, hi, broad, out: list, lean: list) -> None:
    """The loose pieces under cliffs, added to ``out`` and ``lean``: copies of the rock models with bounds ``lo``, ``hi``, each lying as
    it came to rest. A ring holds the pieces its cells can show."""
    assert sh.stones is not None
    rings = [k for k, c in enumerate(sh.cells) if sh.cliffs.fade(c) > 0]  # the finest first
    for k in rings:
        c, most = sh.cells[k], 1.5 * sh.cells[k + 1] if k < rings[-1] else np.inf  # the next ring, which reaches farther, has the larger
        region = np.array(box, np.float64)
        if k < len(sh.cells) - 1:
            on = [(p, sh.reach[k] - off) for p, off in sh.lines if off < sh.reach[k]]
            if not on:
                continue
            region[:2] = np.maximum(region[:2], np.min([p.min(0) - r for p, r in on], axis=0))
            region[2:] = np.minimum(region[2:], np.max([p.max(0) + r for p, r in on], axis=0))
        if (region[2:] <= region[:2]).any():
            continue
        # square by square, and only squares the ring reaches: a long way's box is mostly empty
        side = max(128 * c, 16.0)
        a, b = np.floor(region[:2] / side).astype(int), np.ceil(region[2:] / side).astype(int)
        I, J = (v.ravel() for v in np.meshgrid(np.arange(a[0], b[0]), np.arange(a[1], b[1])))
        if sh.lines and k < len(sh.cells) - 1:
            reached = sh.away((I + 0.5) * side, (J + 0.5) * side) < sh.reach[k] + 0.71 * side
            I, J = I[reached], J[reached]
        some = []
        for i, j in zip(I, J, strict=True):
            part = (max(i * side, region[0]), max(j * side, region[1]), min((i + 1) * side, region[2]), min((j + 1) * side, region[3]))
            some.append(sh.stones.thrown(part, 1.5 * c, most))
        some = [g for g in some if g is not None]
        if not some:
            continue
        got = {name: np.concatenate([g[name] for g in some]) for name in some[0]}
        if len(got["id"]) > MOST_PIECES:  # the smallest are missed least
            large = np.sort(np.argsort(-got["size"], kind="stable")[:MOST_PIECES])
            got = {name: v[large] for name, v in got.items()}
        z, at = sh.stand(got["x"], got["y"])
        keep = got["size"] >= 1.5 * np.array(sh.cells)[at]  # the box's corners lie in coarser rings
        P = np.stack([got["x"], got["y"], z], 1)
        square = np.unique(np.floor(P[:, :2] / 256.0), axis=0, return_inverse=True)[1].ravel()
        for q in range(int(np.max(square)) + 1):
            on = np.flatnonzero(square == q)
            skin = sh.skin(P[on, :2].min(0), P[on, :2].max(0) + c)
            if skin.any:  # where the cliff cuts blocks out, the ground a piece would lie on is gone
                keep[on] &= skin.at(P[on])[:, 5] < 0.02
        got, z = {name: v[keep] for name, v in got.items()}, z[keep]
        if not len(z):
            continue
        x, y = got["x"], got["y"]
        h = 0.5 * max(c, 0.25)
        gx, gy = ((sh.stand(x + h * a, y + h * b)[0] - sh.stand(x - h * a, y - h * b)[0]) / (2 * h) for a, b in ((1, 0), (0, 1)))
        rest = np.hypot(gx, gy) < REST
        got, x, y, z, gx, gy = {name: v[rest] for name, v in got.items()}, x[rest], y[rest], z[rest], gx[rest], gy[rest]
        which = got["id"] % len(out)
        size = got["size"] / (hi - lo).max(1)[which]
        # a turn about itself, then a lean with the ground and a little of its own
        n = np.stack([-0.7 * gx + 0.7 * (got["a"] - 0.5), -0.7 * gy + 0.7 * (got["b"] - 0.5), np.ones(len(x))], 1)
        n /= np.linalg.norm(n, axis=1)[:, None]
        turn = 2 * np.pi * got["c"]
        u = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(x))], 1)
        u -= (u * n).sum(1)[:, None] * n
        u /= np.linalg.norm(u, axis=1)[:, None]
        R = np.stack([u, np.cross(n, u), n], -1)
        mid = (lo + hi)[which] / 2
        mid[:, 2] = np.maximum(broad[which], lo[which, 2] + 0.15 * (hi - lo)[which, 2])
        M = np.concatenate([R * size[:, None, None], np.zeros((len(x), 3, 1))], 2)
        M[:, :, 3] = np.stack([x, y, z], 1) - np.einsum("nij,nj->ni", M[:, :, :3], mid)
        for a in range(len(out)):
            on = which == a
            if on.any():
                out[a].append(M[on])
                lean[a].append(np.stack([gx, gy], 1)[on])


def sheet_of(t: Terrain, box, cell: float, spec: GroundSpec, rocks=()) -> tuple[Sheet, bool, list, list]:
    """The ground's sheet with the dirt round its rocks, whether it has fine rings, and where each rock model stands."""
    hero = spec.path is not None and spec.near > 0 and spec.near < cell
    rings, _ = ring_cells(spec.near, cell) if hero else ([], cell)
    sh = Sheet(t, spec if hero else _without_path(spec), [*rings, cell])
    sh.box = box
    placed, lean = place_rocks(sh, box, list(rocks)) if len(rocks) else ([], [])
    if hero and spec.banks > 0 and any(len(m) for m in placed):
        sh.banks = Banks([Outline(st, _foot(st)) for st in rocks], placed, lean, spec.banks, t.seed)
    return sh, hero, placed, lean


class BuiltTerrain(Terrain):
    """The same terrain, which also knows the ground that was built from it, so that plants and things stand on that."""

    __slots__ = ("_sheet", "make")

    def __init__(self, t: Terrain, make):
        """``make()`` gives what ``sheet_of`` takes after the terrain; it is called when something first stands here."""
        super().__init__(t.world, t.macro_params, t.features, t.stages)
        self.make, self._sheet = make, None

    def __reduce__(self):
        return BuiltTerrain, (Terrain(self.world, self.macro_params, self.features, self.stages), self.make)

    def stand(self, x, y) -> np.ndarray:
        if self._sheet is None:
            self._sheet = sheet_of(self, *self.make())[0]
        return self._sheet.stand(np.asarray(x, float), np.asarray(y, float))[0]


def build(t: Terrain, box, cell: float, spec: GroundSpec, name: str = "terrain", rocks=()):
    """The ground over ``box`` (x0, y0, x1, y1) as an assembly store, with ``rocks`` (stores) where the terrain's scatter
    stages put them. Its ``view_store()`` is the whole tile at the
    far cell, for the Solid view; ``terrain_tile`` its heights, for the map card."""
    from ..unified.bricks import BrickStore

    cell = float(cell)
    sh, hero, placed, _ = sheet_of(t, box, cell, spec, rocks)
    far = len(sh.cells) - 1
    i0, j0, nx, ny = region_indices(box, cell)
    H = t.raster(i0, j0, nx, ny, cell, surface=False)["height"]
    top = BRICK * cell * 64
    z0 = math.floor((float(H.min()) - 0.05 * float(np.ptp(H)) - 20 * cell - 5) / top) * top  # one floor for every ring
    total = 0
    refs = []
    with ThreadPoolExecutor(max(1, min(os.cpu_count() or 1, 16))) as pool:
        whole = _store(sh, far, _columns(sh, far, box, hole=False), z0, f"{name}.far", pool)
        if hero:
            for k in range(far + 1):
                ij = _columns(sh, k, box)
                if not len(ij):
                    continue
                total += len(ij)
                if total > spec.max_bricks:
                    raise ValueError(f"the fine ground would take over {spec.max_bricks:,} bricks: use a smaller Fine "
                                     "radius, a larger Fine cell or a shorter camera path")
                last = ij.max(0)
                for g in _spans(ij):
                    ends = tuple((m + 1) * BRICK * sh.cells[k] if m < w else None for m, w in zip(g.max(0), last, strict=True))
                    refs.append(_store(sh, k, g, z0, f"{name}.{k}", pool, ends))
        else:
            refs = [whole]
    root = BrickStore(np.array([box[0], box[1], z0], np.float64), cell, [], lipschitz=1.0, dense_top=False, name=name)
    for r in refs:
        root.instance(r, np.eye(3, 4)[None])
    for st, M in zip(rocks, placed, strict=True):
        if len(M):
            root.instance(st, M)
    root.lipschitz = max(r.lipschitz for r in root.refs)
    root.view_store = SolidView(whole, list(rocks), placed)
    root.terrain_tile = HeightTile.encode(H, i0, j0, cell)
    whole.terrain_tile = root.terrain_tile
    return root


def _without_path(spec: GroundSpec) -> GroundSpec:
    from dataclasses import replace

    return replace(spec, path=None)


def _spans(ij: np.ndarray) -> list[np.ndarray]:
    """Columns split into stores of at most ``SPAN`` a side, neighbours sharing one column of bricks."""
    a = np.floor(ij.min(0) / SPAN).astype(int)
    b = np.floor(ij.max(0) / SPAN).astype(int)
    if (ij.max(0) - ij.min(0) < 2 * SPAN - 2).all():
        return [ij]
    out = []
    for i in range(a[0], b[0] + 1):
        for j in range(a[1], b[1] + 1):
            lo = np.array([i, j]) * SPAN
            g = ij[((ij >= lo - 1) & (ij <= lo + SPAN)).all(1)]
            if len(g):
                out.append(g)
    return out
