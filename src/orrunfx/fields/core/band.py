# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin-band corrections (FS2): free-form surface change stored as sparse tiles on top of an exact field.

Melting, erosion and growth change a surface in ways no formula describes. A ``BandStore`` holds that change
as a correction added to the base field's distance (positive takes material away), only in 8 x 8 x 8 vertex
tiles near the surface, the same tile layout as the smoke solver and OpenVDB leaves. A tile spans 7 cells, so
neighbouring tiles share their border vertices and the correction is continuous; outside every tile it is 0.
Memory follows the surface that changed, never the volume: one tile is 2 KB.

A recipe uses a store through the ``band`` kind ({child, band: store id}). Stores live in ``STORES`` under a
content id (a new id whenever the tiles change), so recipes stay plain JSON and two fields with the same
correction share one key. ``STORES`` holds them weakly: a store lives as long as something that uses it holds
it (a field model, a melt result), so stores made for frames no longer played go away. ``save`` and ``load``
write a store to a small .npz file.
"""

from __future__ import annotations

import hashlib
import weakref
from pathlib import Path

import numpy as np

TILE = 8  # vertices per tile side
SPAN = TILE - 1  # cells per tile side (border vertices are shared)
STORES: weakref.WeakValueDictionary[str, BandStore] = weakref.WeakValueDictionary()


class BandStore:
    """Sparse tiles of a distance correction on a grid of ``cell`` metres."""

    def __init__(self, cell: float, tiles: dict | None = None):
        if not cell > 0:
            raise ValueError("band cell must be positive")
        self.cell = float(cell)
        self.tiles: dict[tuple[int, int, int], np.ndarray] = dict(tiles or {})
        self.ends: BandStore | None = None  # where a min or max join stops, on the same grid (``join``)

    # -- lookups ---------------------------------------------------------------------------------------------
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tiles.values())

    def sample(self, p: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """The correction at points p (N, 3), trilinear inside tiles, ``fill`` elsewhere."""
        p = np.asarray(p, np.float64)
        out = np.full(len(p), float(fill))
        if not self.tiles or not len(p):
            return out
        g = p / self.cell
        t = np.floor(g / SPAN).astype(np.int64)
        local = g - t * SPAN  # 0 .. 7
        i0 = np.clip(np.floor(local).astype(np.int64), 0, SPAN - 1)
        f = local - i0
        # which tile each point is in: a table over the tiles' own box (a sorted list when that box is huge)
        keys = np.array(list(self.tiles), np.int64).reshape(-1, 3)
        lo, dims = keys.min(0), np.ptp(keys, axis=0) + 1
        sel = np.flatnonzero(((t >= lo) & (t < lo + dims)).all(1))
        mul = np.array([int(dims[1]) * int(dims[2]), int(dims[2]), 1], np.int64)
        at, own = (t[sel] - lo) @ mul, (keys - lo) @ mul
        if int(dims.prod()) <= max(1 << 22, 8 * len(keys)):
            table = np.full(int(dims.prod()), -1, np.int64)
            table[own] = np.arange(len(keys))
            which = table[at]
        else:
            order = np.argsort(own)
            j = np.minimum(np.searchsorted(own[order], at), len(own) - 1)
            which = np.where(own[order][j] == at, order[j], -1)
        sel, which = sel[which >= 0], which[which >= 0]
        if not len(sel):
            return out
        used, which = np.unique(which, return_inverse=True)
        tiles = list(self.tiles.values())
        T = np.stack([tiles[i] for i in used]).reshape(len(used), -1)
        x, y, z = i0[sel].T
        fx, fy, fz = f[sel].T
        c = which * TILE**3 + (x * TILE + y) * TILE + z
        T = T.reshape(-1)

        def edge(dy, dz):
            a = c + dy * TILE + dz
            return T[a] * (1 - fx) + T[a + TILE * TILE] * fx

        out[sel] = (edge(0, 0) * (1 - fy) + edge(1, 0) * fy) * (1 - fz) + (edge(0, 1) * (1 - fy) + edge(1, 1) * fy) * fz
        return out

    def slope(self) -> float:
        """An upper bound on the correction's gradient (adds to the field's Lipschitz bound)."""
        m = 0.0
        for t in self.tiles.values():
            for ax in range(3):
                m = max(m, float(np.abs(np.diff(t, axis=ax)).max(initial=0.0)))
        return m / self.cell * np.sqrt(3.0)

    def steepest(self) -> float:
        """The steepest gradient inside any cell: tighter than ``slope``, for stores that hold whole distances."""
        m = 0.0
        for t in self.tiles.values():
            s = np.zeros((SPAN,) * 3)
            for ax in range(3):
                d = np.abs(np.diff(t.astype(np.float64), axis=ax))
                for b in range(3):
                    if b != ax:  # of the four edges of a cell that run along the axis
                        d = np.maximum(np.delete(d, -1, axis=b), np.delete(d, 0, axis=b))
                s += d * d
            m = max(m, float(s.max()))
        return float(np.sqrt(m)) / self.cell

    def vertices(self, key) -> np.ndarray:
        """World positions of a tile's 8 x 8 x 8 vertices, (8, 8, 8, 3)."""
        i = np.arange(TILE)
        g = np.stack(np.meshgrid(i, i, i, indexing="ij"), -1) + np.asarray(key) * SPAN
        return g * self.cell

    def tiles_near(self, lo, hi) -> list[tuple[int, int, int]]:
        """Keys of every tile touching the box [lo, hi] (made or not)."""
        a = np.floor(np.asarray(lo, np.float64) / self.cell / SPAN).astype(int)
        b = np.floor(np.asarray(hi, np.float64) / self.cell / SPAN).astype(int)
        return [(x, y, z) for x in range(a[0], b[0] + 1) for y in range(a[1], b[1] + 1) for z in range(a[2], b[2] + 1)]

    # -- changes ---------------------------------------------------------------------------------------------
    def tile(self, key) -> np.ndarray:
        """The tile at key, made (all zero) if missing. Write border vertices through ``add_at`` so the tiles
        sharing them stay equal."""
        t = self.tiles.get(tuple(key))
        if t is None:
            t = np.zeros((TILE, TILE, TILE), np.float32)
            self.tiles[tuple(key)] = t
        return t

    def set_vertices(self, key, values: np.ndarray) -> None:
        """Set a whole tile from values that are a function of world position (so shared borders agree)."""
        self.tile(key)[...] = np.asarray(values, np.float32)

    def sync(self, keys=None) -> None:
        """Make shared border vertices equal: a tile's far faces (index 7) take the values of the next tile's
        near faces (index 0), which own them. Call after changing tiles independently."""
        for k in list(self.tiles) if keys is None else keys:
            t = self.tiles.get(tuple(k))
            if t is None:
                continue
            for ax in range(3):
                nk = list(k)
                nk[ax] += 1
                n = self.tiles.get(tuple(nk))
                src = [slice(None)] * 3
                dst = [slice(None)] * 3
                src[ax], dst[ax] = 0, SPAN
                if n is not None:
                    t[tuple(dst)] = n[tuple(src)]

    def copy(self) -> BandStore:
        out = BandStore(self.cell, {k: v.copy() for k, v in self.tiles.items()})
        out.ends = self.ends.copy() if self.ends is not None else None
        return out

    # -- identity and files ----------------------------------------------------------------------------------
    def digest(self) -> str:
        h = hashlib.sha1(np.float64(self.cell).tobytes())
        for k in sorted(self.tiles):
            h.update(np.asarray(k, np.int64).tobytes())
            h.update(np.ascontiguousarray(self.tiles[k]).tobytes())
        if self.ends is not None:
            h.update(self.ends.digest().encode())
        return "band-" + h.hexdigest()[:20]

    def register(self) -> str:
        """Put the store in STORES under its content id and return the id."""
        sid = self.digest()
        STORES[sid] = self
        return sid

    def save(self, path) -> Path:
        if self.ends is not None:
            raise ValueError("a store with ends is made again from its field, never saved")
        path = Path(path)
        keys = np.asarray(sorted(self.tiles), np.int32).reshape(-1, 3)
        vals = np.stack([self.tiles[tuple(k)] for k in keys]) if len(keys) else np.zeros((0, TILE, TILE, TILE))
        np.savez_compressed(path, cell=self.cell, keys=keys, tiles=vals.astype(np.float32))
        return path

    @staticmethod
    def load(path) -> BandStore:
        with np.load(Path(path)) as z:
            return BandStore(
                float(z["cell"]),
                {tuple(int(v) for v in k): t.astype(np.float32) for k, t in zip(z["keys"], z["tiles"], strict=True)},
            )


OPS = ("add", "min", "max", "set")


def join(op: str, d: np.ndarray, st: BandStore, p: np.ndarray) -> np.ndarray:
    """The field ``d`` at ``p`` joined with a store of whole distances (not corrections): the smaller, the larger, or
    the store's own inside its tiles. A correction to a field with a crease carries that crease's kink through the
    new surface, half a cell deep; a store of its own distances does not know about it. A store's ``ends`` hold back
    a max (or a min) past them, as a sharp crease of its own."""
    v = st.sample(p, np.nan)
    at = ~np.isnan(v)
    if st.ends is not None:
        v = (np.maximum if op == "min" else np.minimum)(v, st.ends.sample(p, -np.inf if op == "min" else np.inf))
    out = np.array(d, np.float64)
    out[at] = v[at] if op == "set" else (np.minimum if op == "min" else np.maximum)(out[at], v[at])
    return out


def get(sid: str) -> BandStore:
    try:
        return STORES[sid]
    except KeyError:
        raise KeyError(f"band store {sid!r} is not loaded") from None


__all__ = ["OPS", "SPAN", "STORES", "TILE", "BandStore", "get", "join"]
