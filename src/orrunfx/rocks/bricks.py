# SPDX-License-Identifier: GPL-3.0-or-later
"""A rock as bricks: its shape with the scanned layers' height in it, and the layers' weights beside it."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..fields import ground as FG
from . import noise as N
from .shape import Rock, RockSpec

MAIN, BAND, FILL, MOSS, LICHEN, SNOW = range(6)
LIPSCHITZ = 1.9  # tests/rocks measures it
CRUST = (2.8, 2.5, 2.4)  # the lichen scan is of near-black rock: lifted to the pale grey-green of a crust, or a patch reads as a hole
VOLUME = 72  # cells along the longest side of the coarse volume lean and hollows are read from


@dataclass(frozen=True)
class RockLook:
    """What lies on the rock. Amounts 0..1."""

    dirt: float = 0.25  # in the cracks and on ledges
    moss: float = 0.0
    lichen: float = 0.1
    snow: float = 0.0
    fill: str = "dirt"
    depth: float = 1.0  # x the textures' own height
    midlevel: float = 0.5  # the height in a texture that stays on the shape's own surface
    fine: float = 1.0  # strength of the relief too small for the bricks, which is only shading
    texture_size: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)
    variation: float = 0.5  # patches of lighter and darker rock


def layers(spec: RockSpec, look: RockLook) -> tuple:
    t = spec.type
    m = np.asarray(look.tint, float)
    mats = (t.main, t.band, look.fill, "moss", "lichen", "snow")
    tints = (tuple(m * t.main_tint), tuple(m * t.band_tint), (1, 1, 1), (1, 1, 1), CRUST, (1, 1, 1))
    # the scans are of rock faces a metre or two wide: a stone smaller than that wears them smaller, relief and all
    g = float(np.prod(spec.size)) ** (1 / 3) * (0.35 if spec.form == "pile" else 1.0)
    return FG.layers_of(mats, tints, scale=look.texture_size * min(g / 0.9, 1.0), height=look.depth, midlevel=look.midlevel, fine=look.fine)


class _Volume:
    """The rock's shape on a coarse grid: where a surface point leans, and whether it sits in a hollow."""

    def __init__(self, rock: Rock, lo, hi, run):
        self.cell = float((hi - lo).max()) / VOLUME
        n = np.ceil((hi - lo) / self.cell).astype(int) + 3
        self.lo = lo - self.cell
        ax = [self.lo[a] + np.arange(n[a]) * self.cell for a in range(3)]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        d = run(rock.shape, P).reshape(tuple(n))
        g = np.stack(np.gradient(d, self.cell), -1)
        g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6)
        lap = sum(np.gradient(g[..., a], self.cell, axis=a) for a in range(3))
        hollow = np.clip(-lap * self.cell * 0.8, -1, 1)
        self.v = np.concatenate([g, hollow[..., None], d[..., None]], -1).astype(np.float32)

    def depth(self, p) -> np.ndarray:
        """The rock's coarse distance at points."""
        return self._at(p)[:, 4]

    def read(self, p):
        """(which way the surface leans, how hollow the place is) at points."""
        out = self._at(p)
        n = out[:, :3] / np.maximum(np.linalg.norm(out[:, :3], axis=1, keepdims=True), 1e-6)
        return n, out[:, 3]

    def _at(self, p) -> np.ndarray:
        q = (p - self.lo) / self.cell
        i = np.clip(np.floor(q).astype(int), 0, np.array(self.v.shape[:3]) - 2)
        f = np.clip(q - i, 0, 1).astype(np.float32)
        out = np.zeros((len(p), 5), np.float32)
        for c in range(8):
            o = np.array([c & 1, (c >> 1) & 1, c >> 2])
            w = np.where(o == 1, f, 1 - f).prod(1)
            j = i + o
            out += w[:, None] * self.v[j[:, 0], j[:, 1], j[:, 2]]
        return out


def _step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def weights(rock: Rock, look: RockLook, p, n, hollow, lift) -> tuple[np.ndarray, np.ndarray]:
    """(m, 6) layer weights and the tint at points, given the lean ``n``, how hollow the place is and ``lift``: how far
    the broken surface stands out there, in its own size."""
    s = rock.spec.seed
    size = max(min(rock.scale, 3.0), 0.05)
    a = N.smooth(p * np.float32(2.2 / size) + 9.1, s + 301) + 0.5 * N.smooth(p * np.float32(5.1 / size), s + 302)
    b = N.smooth(p * np.float32(3.7 / size) - 4.4, s + 303) + 0.6 * N.smooth(p * np.float32(11.0 / size), s + 304)
    up = n[:, 2]
    w = np.zeros((len(p), 6), np.float32)
    band = np.zeros(len(p), np.float32)
    if rock.t.bands > 0 and len(rock.hard) > 1:
        i, u, _th = rock.bed(p)
        pick = N.unit3(i, np.zeros_like(i), np.full(len(i), 3), s) < rock.t.bands
        band = pick * _step(0, 0.12, np.minimum(u, 1 - u))
    elif rock.t.bands > 0:
        band = _step(0.25, 0.75, a) * min(2 * rock.t.bands, 1.0)
    low = np.clip(hollow - 0.35 * lift, -1, 1)
    fill = look.dirt * np.clip(1.6 * _step(0.12, 0.5, low) + 1.2 * _step(0.6, 0.95, up) * _step(-0.3, 0.4, a), 0, 1)
    moss = _step(1 - 1.25 * look.moss, 1.35 - 1.25 * look.moss, 0.42 + 0.34 * up + 0.25 * a + 0.35 * low) if look.moss > 0 else 0
    lich = 0
    if look.lichen > 0:  # ragged crusts: patches broken up by ever finer noise, never round spots
        c = 0.5 * N.smooth(p * np.float32(27.0 / size), s + 305) + 0.35 * N.smooth(p * np.float32(61.0 / size) + 3.3, s + 306)
        lich = _step(1.05 - 0.95 * look.lichen, 1.25 - 0.95 * look.lichen, 0.5 + 0.4 * b + 0.45 * c + 0.12 * up)
    snow = _step(1 - look.snow, 1.18 - look.snow, up + 0.12 * b) if look.snow > 0 else 0
    left = np.ones(len(p), np.float32)
    for k, v in ((SNOW, snow), (MOSS, moss), (LICHEN, lich), (FILL, fill)):
        w[:, k] = left * v
        left = left * (1 - v)
    w[:, BAND], w[:, MAIN] = left * band, left * (1 - band)
    tint = 0.5 + 0.5 * look.variation * np.clip(0.55 * a + 0.35 * lift, -1, 1)
    return w, tint


def drop_crumbs(store, vol: _Volume, share: float = 0.02, limit: int = 80_000_000) -> int:
    """Takes away bits of rock that hang in the air: every piece smaller than ``share`` of the largest one. Returns
    how many went. A rock over ``limit`` cells is left as it is."""
    from scipy import ndimage

    L = store.levels[0]
    if not len(L):
        return 0
    b0 = L.coord.min(0)
    n = L.coord.max(0) - b0 + 1
    if int(np.prod(n, dtype=np.int64)) * 512 > limit:
        return 0
    # bricks that are not stored are all rock or all air: the coarse volume says which
    ctr = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    solid = (vol.depth(store.origin + (ctr + b0 + 0.5) * 8 * store.cell) < 0).reshape(tuple(n))
    c = L.coord - b0
    solid[c[:, 0], c[:, 1], c[:, 2]] = False
    on = np.repeat(np.repeat(np.repeat(solid, 8, 0), 8, 1), 8, 2)
    blocks = on.reshape(n[0], 8, n[1], 8, n[2], 8)
    blocks[c[:, 0], :, c[:, 1], :, c[:, 2], :] = (L.sdf < 128).reshape(-1, 8, 8, 8).transpose(0, 3, 2, 1)
    lab, count = ndimage.label(on)
    if count < 2:
        return 0
    size = np.bincount(lab.ravel())
    size[0] = 0
    small = size < share * int(np.max(size))
    small[0] = False
    if not small.any():
        return 0
    loose = ndimage.binary_dilation(small[lab], iterations=1)
    e = np.arange(8)
    for lv, V in enumerate(store.levels):
        if V.sdf is None:
            continue
        s = 1 << lv
        at = [((V.coord[:, a, None] * 8 + e) * s - b0[a] * 8) for a in range(3)]
        ok = [(q >= 0) & (q < on.shape[a]) for a, q in enumerate(at)]
        q = [np.clip(v, 0, on.shape[a] - 1) for a, v in enumerate(at)]
        hit = loose[q[0][:, None, None, :], q[1][:, None, :, None], q[2][:, :, None, None]]
        hit = hit & ok[0][:, None, None, :] & ok[1][:, None, :, None] & ok[2][:, :, None, None]
        flip = hit.reshape(-1, 512) & (V.sdf < 128)
        if flip.any():
            V.sdf = np.where(flip, 255 - V.sdf, V.sdf).astype(np.uint8)
    return int(small.sum())


def build(spec: RockSpec, look: RockLook | None = None, cell: float = 0.02, name: str = "rock", workers: int | None = None):
    """The rock as a brick store with its ground surface."""
    from ..look.ground import GEO_CELLS, displacement

    from ..unified.bricks import BrickStore

    look = look or RockLook()
    rock = Rock(spec)
    lo, hi = rock.bounds()
    lay = layers(spec, look)
    amp = max((x.amp * (1 + abs(x.lift)) for x in lay), default=0.0) if look.depth > 0 else 0.0
    lo, hi = lo - amp / 2, hi + amp / 2
    n = float(np.prod(np.ceil((hi - lo) / (8 * cell))))
    if (hi - lo).max() / (8 * cell) > 1000 or n > 6e7:
        raise ValueError(f"{(hi - lo).max():.1f} m of rock at {cell} m is more bricks than one rock can hold; raise Detail cell")
    with ThreadPoolExecutor(workers or max(1, min(os.cpu_count() or 1, 8))) as pool:
        def run(f, p, *rest, chunk=60_000):
            jobs = [pool.submit(f, p[i:i + chunk], *(r[i:i + chunk] for r in rest)) for i in range(0, len(p), chunk)]
            return np.concatenate([j.result() for j in jobs]) if jobs else np.zeros(0, np.float32)

        vol = _Volume(rock, lo, hi, run)
        big = max(rock.rough_size, 1e-6)
        band = 0.55 * amp

        def dist(p):
            d = rock.distance(p, cell)
            if look.depth > 0 and amp > 0:
                on = np.nonzero(np.abs(d) < band + 6 * cell)[0]
                if len(on):
                    q = p[on]
                    nr, hollow = vol.read(q)
                    w, _ = weights(rock, look, q, nr, hollow, rock.surface(q, 0.25 * big + 4 * cell) / big)
                    d[on] -= displacement(lay, w, FG.up_of(np.abs(nr[:, 2])), q, nr, GEO_CELLS * cell).astype(np.float32)
            return d

        store = BrickStore.from_distance(lambda p: run(dist, np.asarray(p, np.float32)), (lo, hi), float(cell), edges=None,
                                         lipschitz=LIPSCHITZ + amp / (16 * cell), name=name, keep=3.0)  # room for the textures' relief

        drop_crumbs(store, vol)

        def values(p):
            nr, hollow = vol.read(p)
            w, tint = weights(rock, look, p, nr, hollow, rock.surface(p, 0.25 * big + 4 * cell) / big)
            return FG.packed(w, tint, FG.up_of(np.abs(nr[:, 2])))

        FG.set_surface(store, FG.Surface(lay, float(cell) if look.depth > 0 else 0.0),
                       lambda p: run(values, np.asarray(p, np.float32)))
    store.lipschitz = store.measured_slope()  # texture depth makes it steep in places; the bound above only finds bricks
    return store
