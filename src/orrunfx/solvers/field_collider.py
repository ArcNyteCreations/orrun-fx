# SPDX-License-Identifier: GPL-3.0-or-later
"""Field parts as colliders (docs/FIELD_MODELING.md, FS4).

Not simulated: like animated boxes, field colliders follow their placement or keys and push the solvers coupled
to them (one way). Each holds its part's signed distance as a brick store. At every new frame the part's graph node is
read again; when its field changed (a bullet hole, a dent, melting) its store is made again, so liquid runs through a
hole cut mid-shot on the next frame.

Driven by time (``substeps = 0``): the scheduler calls ``advance_to(t)`` at every sync point.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ..coupling.interfaces import FieldColliders
from ..fields.model import FieldError
from ..scene.scene import AnimatedBox, FieldCollider, Scene
from ..unified.bricks import BRICK
from .animated import _quat_from_euler, sample, velocity

RESOLUTION = 256  # default cells along a part's longest side
MAX_VOXELS = 400_000_000  # near its skin: past this a part needs a coarser cell


def contact_reach(scene: Scene) -> float:
    """How far outside a part's skin its consumers look [m]: a cloth vertex's radius (taken as 1 cm)."""
    return 0.01 if (scene.garments or scene.straps) else 0.0


def collider_field(scene: Scene, c: FieldCollider, frame: float, cache: dict):
    """The field that ``c`` reads from the scene's graph at ``frame``."""
    from ..core import nodegraph as G
    from ..fields.model import FieldModel
    from ..fields.physical import part_field

    graph = scene.graph
    if not graph or c.node not in graph["nodes"]:
        raise ValueError(f"field collider {c.name!r}: no node {c.node!r}")
    g = G.Graph(graph)
    outs = [s for s in g.type_of(c.node).outputs if s.type == "field"]
    if not outs:
        raise ValueError(f"field collider {c.name!r}: node {c.node!r} does not output a field")
    f = g.evaluate(c.node, cache, frame, float(scene.settings.fps))[outs[0].name]
    if not isinstance(f, FieldModel):
        raise TypeError(f"field collider {c.name!r}: node {c.node!r} gave no field")
    return part_field(f, c.part) if c.part else f


def start_place(c: FieldCollider) -> tuple:
    """(position, quaternion xyzw) of the field's own frame at the first frame."""
    if c.keys:
        return sample(AnimatedBox(c.name, (0.0, 0.0, 0.0), c.keys), 0.0)
    return c.position, _quat_from_euler(c.rotation)


def too_fine(size: np.ndarray, cell: float) -> str | None:
    """Why a part this large can't have cells this small; None where it can."""
    from ..unified.bricks import BRICK

    a, b, d = np.asarray(size, float) / cell
    if 2 * (a * b + b * d + d * a) * 2 * BRICK <= MAX_VOXELS:  # two bricks deep all over a box as large as the part
        return None
    return f"cell {cell:.4g} m is too fine for a part {float(np.max(size)):.3g} m across; give a coarser cell"


class FieldColliderSolver:
    substeps = 0  # driven by time, not stepped

    def __init__(self, name: str = "field"):
        self.name = name

    def build(self, scene: Scene) -> None:
        self.scene = scene
        self.items: list[FieldCollider] = [c for c in scene.field_colliders if c.solver == self.name]
        if self.items and not scene.graph:
            raise ValueError("field colliders read their fields from the node graph, and this scene has none")
        self.fps = float(scene.settings.fps)
        self._cache: dict = {}
        self._cache_size = None
        self._frame = None
        self.made_again = 0  # parts whose shape changed during the shot
        n = len(self.items)
        self._pad = [2.0 * (c.thickness + contact_reach(scene)) for c in self.items]
        thick = max((c.thickness for c in self.items), default=0.0)
        mu = float(np.mean([c.friction for c in self.items])) if n else 0.5
        self._cols = FieldColliders(n, np.zeros((n, 7), np.float32), np.zeros((n, 6), np.float32), np.zeros((n, 3), np.float32),
                                    np.zeros((n, 3), np.float32), np.array([c.temperature for c in self.items], np.float32),
                                    self.brick_stores, thickness=thick, friction=mu)
        self._parts = SimpleNamespace(keys=[""] * n, stores=[None] * n, cells=[0.0] * n)  # derived: checkpoints don't walk it
        for i, c in enumerate(self.items):
            self._store(i, self._field(c, 0.0))
        self.version = 0
        self.reset()

    def _store(self, i: int, f) -> bool:
        """Part ``i`` becomes the field ``f``; whether that changed it."""
        from ..unified.bricks import BrickStore

        parts, c, key = self._parts, self.items[i], f.key()
        if key == parts.keys[i]:
            return False
        lo, hi = f.bounds()
        size = float(np.max(hi - lo))
        if not np.isfinite(size) or size <= 0:
            raise FieldError("the field is empty or unbounded: nothing to collide with")
        if not parts.stores[i]:
            parts.cells[i] = float(c.cell) if c.cell > 0 else size / RESOLUTION
        if why := too_fine(hi - lo, parts.cells[i]):
            raise FieldError(why)
        store = BrickStore.from_field(f, parts.cells[i], edges=None, name=c.name)
        slo, shi = store.bounds()
        self._cols.lower[i], self._cols.upper[i] = np.minimum(slo, lo - self._pad[i]), np.maximum(shi, hi + self._pad[i])
        parts.keys[i], parts.stores[i] = key, store
        return True

    # -- the parts' fields ------------------------------------------------------------------------------
    def _field(self, c: FieldCollider, frame: float):
        f = collider_field(self.scene, c, frame, self._cache)
        if self._cache_size is None:
            self._cache_size = len(self._cache)
        elif len(self._cache) > 4 * self._cache_size + 64:  # time-dependent nodes add entries every frame
            self._cache.clear()
        return f

    def _refresh(self, frame: int) -> None:
        """Read every part's field at ``frame`` and make the stores of those that changed again."""
        changed = sum(self._store(i, self._field(c, float(frame))) for i, c in enumerate(self.items))
        if changed:
            self.made_again += changed
            self.version += 1
            self._cols.version = self.version

    # -- time ---------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self._frame = None
        self.advance_to(0.0)

    def advance_to(self, t: float) -> None:
        self.time = t
        if not self.items:
            return
        frame = math.floor(t * self.fps + 1e-6)
        if frame != self._frame:
            self._refresh(frame)
            self._frame = frame
        q, qd = self._cols.transform, self._cols.velocity
        for i, c in enumerate(self.items):
            if c.keys:
                box = AnimatedBox(c.name, (0.0, 0.0, 0.0), c.keys)
                q[i, :3], q[i, 3:] = sample(box, t)
                qd[i] = velocity(box, t)
            else:
                q[i, :3], q[i, 3:] = c.position, _quat_from_euler(c.rotation)

    def step(self, dt: float) -> None:
        self.advance_to(self.time + dt)

    # -- coupling -------------------------------------------------------------------------------------------
    def colliders(self) -> FieldColliders | None:
        return self._cols if self.items else None

    def brick_stores(self) -> list:
        """Each part's field as a brick store in its own frame."""
        return self._parts.stores

    def stats(self) -> dict:
        stores = self._parts.stores
        return {"parts": len(stores), "cells": sum(len(s.levels[0]) for s in stores) * BRICK**3, "version": self.version,
                "made_again": self.made_again}

    def after_restore(self) -> None:
        for i, c in enumerate(self.items):
            self._store(i, self._field(c, float(self._frame or 0)))

    def state_arrays(self) -> list:
        return []
