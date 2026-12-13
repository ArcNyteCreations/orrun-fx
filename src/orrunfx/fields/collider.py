# SPDX-License-Identifier: GPL-3.0-or-later
"""Field parts as colliders (docs/FIELD_MODELING.md, FS4).

A part's signed distance is sampled once into a sparse NanoVDB volume (``wp.Volume``) of 8^3-voxel tiles: the
tiles within a narrow band of the surface and every tile inside the part. Solvers read distance and normal
there with one trilinear lookup per point (``coupling.field_sdf``), so no mesh is ever made, and a part with 200
cutters costs a solver what a box costs.

The volume is filled on the device by the recipe's compiled program (``splatchar.model.gpu``) where it can be;
recipes the program does not cover (damage, thin bands, cages) are filled from the CPU recipe tile by tile.
When the part changes during a shot, ``FieldVolume.update`` refills only what changed where it can tell (new or
removed damage edits: a bullet hole refills the few tiles round it), and everything otherwise.
"""

from __future__ import annotations

import time

import numpy as np
import warp as wp
from splatchar.model.gpu import field as _program_distance
from splatchar.model.gpu import vecP

from ..coupling.field_sdf import field_query
from .model import FieldError, FieldModel

TILE = 8  # voxels per tile side (NanoVDB leaf)
RESOLUTION = 256  # default cells along the part's longest side
MAX_VOXELS = 96_000_000  # 384 MB of floats: past this, ask for a coarser cell
GROUP = 2  # the CPU recipe samples 2x2x2 tiles per call: small, close chunks keep its culling tight, and fixed
# groups make a local refill give exactly what sampling from scratch gives
DENT_REACH = 1.6  # a dent's lip reaches this many radii (fields/damage.py)

_OFFSETS = np.stack(np.meshgrid(*[np.arange(TILE)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.int32)


@wp.kernel
def _store_program(vol: wp.uint64, ijk: wp.array[wp.vec3i], cell: float, cap: float,
                   code: wp.array(dtype=wp.vec4i), params: wp.array(dtype=vecP),
                   rot: wp.array(dtype=wp.mat33), trans: wp.array(dtype=wp.vec3), scale: wp.array(dtype=wp.float32)):
    c = ijk[wp.tid()]
    p = wp.vec3(float(c[0]), float(c[1]), float(c[2])) * cell
    wp.volume_store_f(vol, c[0], c[1], c[2], wp.min(_program_distance(p, code, params, rot, trans, scale), cap))


@wp.kernel
def _store_values(vol: wp.uint64, ijk: wp.array[wp.vec3i], d: wp.array[float], cap: float):
    i = wp.tid()
    c = ijk[i]
    wp.volume_store_f(vol, c[0], c[1], c[2], wp.min(d[i], cap))


def _program(f: FieldModel):
    """The recipe's compiled GPU program, or None where it holds kinds only the CPU recipe knows."""
    from splatchar.model import gpu

    try:
        return gpu.compile_recipe(f.recipe())
    except NotImplementedError:
        return None


class FieldVolume:
    """One field part's sparse distance volume on ``device``. ``cell`` [m] is the voxel size (0: the part's
    longest side / ``RESOLUTION``); ``band`` [m] how far outside the surface distances are kept (at least three
    cells; further out every lookup reads ``band``)."""

    def __init__(self, f: FieldModel, device: str, cell: float = 0.0, band: float = 0.0):
        lo, hi = f.bounds()
        size = float(np.max(hi - lo))
        if not np.isfinite(size) or size <= 0:
            raise FieldError("the field is empty or unbounded: nothing to collide with")
        self.device = device
        self.cell = float(cell) if cell > 0 else size / RESOLUTION
        self.band = max(float(band), 3.0 * self.cell)
        self.field = None
        self.volume = None
        self.build(f)

    # -- building ------------------------------------------------------------------------------------------
    def build(self, f: FieldModel) -> None:
        """Sample the whole part again (new tiles, new volume)."""
        t0 = time.perf_counter()
        cell = self.cell
        lo, hi = f.bounds()
        pad = self.band + 2.0 * cell
        k0 = np.floor((lo - pad) / (TILE * cell)).astype(np.int64)
        k1 = np.ceil((hi + pad) / (TILE * cell)).astype(np.int64)
        nk = k1 - k0
        if int(np.prod(nk)) * TILE**3 > 8 * MAX_VOXELS:
            raise FieldError(f"cell {cell:.4g} m is too fine for a part this size; give a coarser cell")
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(k0, k1, strict=True)], indexing="ij"), -1)
        tiles = grid.reshape(-1, 3)
        centres = (tiles * TILE + (TILE - 1) * 0.5) * cell
        reach = self._reach(f)
        d = self._cpu(f, centres, chunk=4096)  # culled values are lower bounds, so this keeps too many, never too few
        tiles = tiles[d < reach]
        if len(tiles) * TILE**3 > MAX_VOXELS:
            raise FieldError(f"{len(tiles) * TILE**3:,} cells at {cell:.4g} m; give a coarser cell")
        if not len(tiles):
            raise FieldError("the field has no surface to collide with")
        self.tiles = tiles.astype(np.int32)
        self._groups: dict[tuple, list[int]] = {}
        for i, t in enumerate(self.tiles // GROUP):
            self._groups.setdefault(tuple(t), []).append(i)
        self.volume = wp.Volume.allocate_by_tiles(
            wp.array(self.tiles * TILE, dtype=wp.vec3i, device=self.device), voxel_size=cell, bg_value=self.band,
            translation=(0.0, 0.0, 0.0), device=self.device)
        self.lower = (self.tiles.min(0) * TILE - 1) * cell
        self.upper = ((self.tiles.max(0) + 1) * TILE) * cell
        self._fill(f, np.arange(len(self.tiles)))
        self.field = f
        self.build_seconds = time.perf_counter() - t0
        self.refilled_tiles = len(self.tiles)

    def _reach(self, f: FieldModel) -> float:
        """A tile whose centre is nearer the surface than this holds band or inside voxels."""
        return (TILE - 1) * 0.5 * self.cell * np.sqrt(3.0) * max(f.lipschitz(), 1.0) + self.band + self.cell

    def update(self, f: FieldModel) -> str:
        """Make the volume hold ``f``. Returns "same", "local" (only the tiles round changed damage were
        refilled) or "full"."""
        if self.field is not None and f.key() == self.field.key():
            return "same"
        t0 = time.perf_counter()
        boxes = changed_boxes(self.field, f, self.band + 2.0 * self.cell) if self.field is not None else None
        if boxes is None:
            self.build(f)
            return "full"
        pick, outside = set(), []
        held = {tuple(t) for t in self.tiles}
        for blo, bhi in boxes:
            a = np.floor(blo / (TILE * self.cell)).astype(np.int64)
            b = np.floor(bhi / (TILE * self.cell)).astype(np.int64)
            for t in np.stack(np.meshgrid(*[np.arange(x, y + 1) for x, y in zip(a, b, strict=True)],
                                          indexing="ij"), -1).reshape(-1, 3):
                if tuple(t) not in held:
                    outside.append(t)
                pick.update(self._groups.get(tuple(t // GROUP), ()))
        if outside:  # the change reaches tiles never stored: if new surface comes near one, store it too
            centres = (np.asarray(outside) * TILE + (TILE - 1) * 0.5) * self.cell
            if (f.distance(centres) < self._reach(f)).any():
                self.build(f)
                return "full"
        self._fill(f, np.array(sorted(pick), np.int64))
        self.field = f
        self.build_seconds = time.perf_counter() - t0
        self.refilled_tiles = len(pick)
        return "local"

    def _fill(self, f: FieldModel, which: np.ndarray) -> None:
        if not len(which):
            return
        ijk = (self.tiles[which][:, None, :] * TILE + _OFFSETS[None]).reshape(-1, 3).astype(np.int32)
        ijk_d = wp.array(ijk, dtype=wp.vec3i, device=self.device)
        prog = _program(f)
        if prog is not None:
            wp.launch(_store_program, len(ijk), [self.volume.id, ijk_d, self.cell, self.band,
                                                 *prog.arrays(self.device)], device=self.device)
            return
        d = np.empty(len(ijk))
        pos = {int(t): k for k, t in enumerate(which)}
        for members in self._groups.values():
            rows = [pos[i] for i in members if i in pos]
            if rows:
                sel = (np.asarray(rows)[:, None] * TILE**3 + np.arange(TILE**3)).ravel()
                d[sel] = f.distance(ijk[sel] * self.cell)
        wp.launch(_store_values, len(ijk), [self.volume.id, ijk_d, wp.array(d.astype(np.float32), dtype=float,
                                                                             device=self.device), self.band],
                  device=self.device)

    @staticmethod
    def _cpu(f: FieldModel, p: np.ndarray, chunk: int) -> np.ndarray:
        out = np.empty(len(p))
        for s in range(0, len(p), chunk):
            out[s : s + chunk] = f.distance(p[s : s + chunk])
        return out

    # -- reading -------------------------------------------------------------------------------------------
    def bytes(self) -> int:
        return len(self.tiles) * TILE**3 * 4

    def distance(self, p: np.ndarray) -> np.ndarray:
        """Distances read back from the volume at points of the part's own frame (tests, tools)."""
        p = np.asarray(p, np.float32).reshape(-1, 3)
        out = wp.zeros(len(p), dtype=wp.vec4, device=self.device)
        wp.launch(_k_read, len(p), [self.volume.id, wp.vec3(*self.lower), wp.vec3(*self.upper), self.band,
                                    wp.array(p, dtype=wp.vec3, device=self.device), out], device=self.device)
        return out.numpy()[:, 0].astype(np.float64)


@wp.kernel
def _k_read(vol: wp.uint64, lo: wp.vec3, hi: wp.vec3, band: float, p: wp.array[wp.vec3], out: wp.array[wp.vec4]):
    i = wp.tid()
    out[i] = field_query(vol, wp.transform_identity(), lo, hi, band, p[i])


# -- what changed -------------------------------------------------------------------------------------------
def _rows(n: dict | None, key: str) -> set:
    return {tuple(float(x) for x in r) for r in (n or {}).get(key, ())}


def changed_boxes(old: FieldModel, new: FieldModel, pad: float) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Boxes (own frame) holding every point whose distance differs between ``old`` and ``new``, grown by
    ``pad``, when all that changed is the damage at the root (holes and dents added or taken away). None when
    anything else changed: the caller samples the whole part again."""
    a, b = old.nodes, new.nodes
    ra, rb = old.root, new.root
    da = a[ra] if a[ra]["kind"] == "damage" else None
    db = b[rb] if b[rb]["kind"] == "damage" else None
    base_a = da["child"] if da else ra
    base_b = db["child"] if db else rb
    if base_a != base_b:
        return None
    rest_a = {k: v for k, v in a.items() if not (da and k == ra)}
    rest_b = {k: v for k, v in b.items() if not (db and k == rb)}
    if rest_a != rest_b:
        return None
    boxes = []
    for r in _rows(da, "cuts") ^ _rows(db, "cuts"):
        p, q, rad = np.array(r[:3]), np.array(r[3:6]), r[6]
        boxes.append((np.minimum(p, q) - rad - pad, np.maximum(p, q) + rad + pad))
    for r in _rows(da, "dents") ^ _rows(db, "dents"):
        at, rad, depth = np.array(r[:3]), r[6], r[7]
        reach = DENT_REACH * rad + depth + pad
        boxes.append((at - reach, at + reach))
    return boxes
