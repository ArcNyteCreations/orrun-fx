# SPDX-License-Identifier: GPL-3.0-or-later
"""The sculpt grid: a sparse correction on a regular lattice, kept in blocks of 7 x 7 x 7 vertices.

Vertex ``g`` (integer triple) sits at ``g * cell`` metres, the lattice ``orrunfx.fields.core.band`` uses, and each block
owns the vertices ``7 k .. 7 k + 6`` along each axis, so no vertex is stored twice and a brush can read and write
any box of vertices as one dense array (``gather`` / ``scatter``). ``to_band`` hands the grid to a field recipe as a
``BandStore`` (8 x 8 x 8 tiles sharing their border vertices), which the CPU field and the viewport's GPU trace
already read. Values are metres added to a signed distance: negative builds material up, positive carves it away.

``Lazy`` is the same layout filled on demand from a function of world points: the field under a layer, sampled once
per block while a layer's strokes replay.

A sculpt grid is not a brick store: a layer reaches bricks only through ``BrickStore.offset``
(``layer.to_brick_layer``). ``gather``/``scatter`` and ``brushes.dab`` are the per-voxel CPU code that moves to the
Rust brick core with it (thread "Rust brick core"); keep their signatures.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np

SPAN = 7  # vertices a block owns along each axis (a band tile is SPAN + 1, sharing its far faces)
EPS = 1e-7  # metres; a block whose values all stay under this is dropped


def _range(g0, g1):
    b0 = np.floor_divide(np.asarray(g0), SPAN)
    b1 = np.floor_divide(np.asarray(g1), SPAN)
    return [(x, y, z) for x in range(b0[0], b1[0] + 1) for y in range(b0[1], b1[1] + 1)
            for z in range(b0[2], b1[2] + 1)]  # fmt: skip


def _overlap(key, g0, g1):
    """Slices into the block and into the dense box [g0, g1] where they overlap (plain ints: this runs for every
    block under every dab)."""
    blk, box = [], []
    for k, a0, a1 in zip(key, g0.tolist() if hasattr(g0, "tolist") else g0,
                         g1.tolist() if hasattr(g1, "tolist") else g1, strict=True):  # fmt: skip
        k0 = k * SPAN
        lo, hi = max(k0, a0), min(k0 + SPAN - 1, a1)
        if hi < lo:
            return None
        blk.append(slice(lo - k0, hi - k0 + 1))
        box.append(slice(lo - a0, hi - a0 + 1))
    return tuple(blk), tuple(box)


class Canvas:
    """A sparse correction grid of ``cell`` metres."""

    def __init__(self, cell: float, blocks: dict | None = None):
        if not cell > 0:
            raise ValueError("sculpt cell must be positive")
        self.cell = float(cell)
        self.blocks: dict[tuple[int, int, int], np.ndarray] = dict(blocks or {})
        self._band = None

    # -- reading ---------------------------------------------------------------------------------------------
    def grid(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """The vertex range covering the world box [lo, hi]: (g0, g1) inclusive."""
        g0 = np.floor(np.asarray(lo, np.float64) / self.cell).astype(np.int64)
        g1 = np.ceil(np.asarray(hi, np.float64) / self.cell).astype(np.int64)
        return g0, g1

    def points(self, g0, g1) -> np.ndarray:
        """World positions of the vertices g0..g1, shape (nx, ny, nz, 3)."""
        ax = [np.arange(int(a), int(b) + 1) * self.cell for a, b in zip(g0, g1, strict=True)]
        return np.stack(np.meshgrid(*ax, indexing="ij"), -1)

    def gather(self, g0, g1) -> np.ndarray:
        """The values of vertices g0..g1 inclusive as a dense float32 array (0 where nothing is stored)."""
        g0, g1 = np.asarray(g0, np.int64), np.asarray(g1, np.int64)
        out = np.zeros(tuple(int(v) for v in g1 - g0 + 1), np.float32)
        for key in _range(g0, g1):
            b = self.blocks.get(key)
            if b is None:
                continue
            ov = _overlap(key, g0, g1)
            if ov is not None:
                out[ov[1]] = b[ov[0]]
        return out

    def sample(self, p: np.ndarray) -> np.ndarray:
        """The correction at world points (trilinear; 0 where nothing is stored)."""
        return self.to_band().sample(np.asarray(p, np.float64).reshape(-1, 3))

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.blocks:
            return None
        k = np.array(list(self.blocks), np.int64)
        return k.min(0) * SPAN * self.cell, (k.max(0) * SPAN + SPAN) * self.cell

    def reach(self) -> float:
        """How far the correction moves the surface outward at most (metres)."""
        return float(max((-float(b.min()) for b in self.blocks.values()), default=0.0) if self.blocks else 0.0)

    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.blocks.values())

    def __len__(self) -> int:
        return len(self.blocks)

    # -- writing ---------------------------------------------------------------------------------------------
    def scatter(self, g0, values: np.ndarray, where: np.ndarray | None = None) -> None:
        """Write a dense box of values whose first vertex is g0 (only where ``where`` is true, if given)."""
        g0 = np.asarray(g0, np.int64)
        values = np.asarray(values, np.float32)
        g1 = g0 + np.asarray(values.shape) - 1
        for key in _range(g0, g1):
            ov = _overlap(key, g0, g1)
            if ov is None:
                continue
            blk, box = ov
            v = values[box]
            m = None if where is None else where[box]
            b = self.blocks.get(key)
            if b is None:
                if (np.abs(v) < EPS).all() if m is None else not (m & (np.abs(v) >= EPS)).any():
                    continue
                b = self.blocks[key] = np.zeros((SPAN, SPAN, SPAN), np.float32)
            if m is None:
                b[blk] = v
            else:
                b[blk] = np.where(m, v, b[blk])
        self._band = None

    def prune(self) -> None:
        """Drop blocks that hold nothing any more."""
        for k in [k for k, b in self.blocks.items() if (np.abs(b) < EPS).all()]:
            del self.blocks[k]
        self._band = None

    def add(self, other: Canvas, weight: float = 1.0) -> None:
        """Add ``weight`` times another grid of the same cell (layers folded into one band)."""
        if abs(other.cell - self.cell) > 1e-12 * self.cell:
            raise ValueError("canvases of different cells cannot be added")
        for k, b in other.blocks.items():
            mine = self.blocks.get(k)
            if mine is None:
                self.blocks[k] = (b * np.float32(weight)).astype(np.float32)
            else:
                mine += np.float32(weight) * b
        self._band = None

    def copy(self) -> Canvas:
        return Canvas(self.cell, {k: v.copy() for k, v in self.blocks.items()})

    # -- identity, the recipe side, files -----------------------------------------------------------------------
    def digest(self) -> str:
        h = hashlib.sha1(np.float64(self.cell).tobytes())
        for k in sorted(self.blocks):
            h.update(np.asarray(k, np.int64).tobytes())
            h.update(np.ascontiguousarray(self.blocks[k]).tobytes())
        return h.hexdigest()[:20]

    def to_band(self):
        """The grid as a ``orrunfx.fields.core.band.BandStore`` (made once per change)."""
        if self._band is None:
            from ..fields.core.band import BandStore

            st = BandStore(self.cell)
            keys = set(self.blocks)
            # a band tile also holds the near faces of the blocks after it: tiles exist where a block or one of
            # the blocks it borders below holds something
            for k in list(keys):
                for d in ((-1, 0, 0), (0, -1, 0), (0, 0, -1), (-1, -1, 0), (-1, 0, -1), (0, -1, -1), (-1, -1, -1)):
                    keys.add((k[0] + d[0], k[1] + d[1], k[2] + d[2]))
            for k in keys:
                g0 = np.asarray(k, np.int64) * SPAN
                t = self.gather(g0, g0 + SPAN)
                if (np.abs(t) >= EPS).any():
                    st.tiles[k] = t
            self._band = st
        return self._band

    def to_bytes(self) -> bytes:
        keys = np.asarray(sorted(self.blocks), np.int32).reshape(-1, 3)
        vals = np.stack([self.blocks[(int(k[0]), int(k[1]), int(k[2]))] for k in keys]) if len(keys) else np.zeros((0, 7, 7, 7))
        buf = io.BytesIO()
        np.savez_compressed(buf, cell=self.cell, keys=keys, blocks=vals.astype(np.float32))
        return buf.getvalue()

    @staticmethod
    def from_bytes(data: bytes) -> Canvas:
        with np.load(io.BytesIO(data)) as z:
            return Canvas(float(z["cell"]), {tuple(int(v) for v in k): b.astype(np.float32)
                                             for k, b in zip(z["keys"], z["blocks"], strict=True)})


class Lazy(Canvas):
    """Values of ``fn`` (world points (N, 3) -> (N,)) on the same lattice, worked out a block at a time when first
    read. Never written."""

    def __init__(self, cell: float, fn):
        super().__init__(cell)
        self.fn = fn

    def gather(self, g0, g1) -> np.ndarray:
        g0, g1 = np.asarray(g0, np.int64), np.asarray(g1, np.int64)
        missing = [k for k in _range(g0, g1) if k not in self.blocks]
        if missing:
            pts = np.concatenate([self.points(np.asarray(k) * SPAN, np.asarray(k) * SPAN + SPAN - 1).reshape(-1, 3)
                                  for k in missing])  # fmt: skip
            vals = np.asarray(self.fn(pts), np.float32).reshape(len(missing), SPAN, SPAN, SPAN)
            for k, v in zip(missing, vals, strict=True):
                self.blocks[k] = v
        return super().gather(g0, g1)

    def scatter(self, *a, **kw):  # pragma: no cover - a guard
        raise TypeError("a lazy grid is read only")
