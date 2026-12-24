# SPDX-License-Identifier: GPL-3.0-or-later
"""Field parts as colliders (docs/FIELD_MODELING.md, FS4).

Not simulated: like animated boxes, field colliders follow their placement or keys and push the solvers coupled
to them (one way). Each holds its part's signed distance as a sparse volume on the device (fields/collider.py).
At every new frame the part's graph node is read again; when its field changed (a bullet hole, a dent, melting)
the volume is refilled in place, so liquid runs through a hole cut mid-shot on the next frame.

Driven by time (``substeps = 0``): the scheduler calls ``advance_to(t)`` at every sync point.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import warp as wp

from ..coupling.interfaces import FieldColliders
from ..scene.scene import AnimatedBox, FieldCollider, Scene
from .animated import _quat_from_euler, sample, velocity


def contact_reach(scene: Scene) -> float:
    """How far outside a part's skin its consumers look [m]: a fluid particle's radius plus the half spacing a
    mould heats over (one spacing), a cloth vertex's radius (taken as 1 cm). The stored band must reach past it,
    or a lookup there reads "clear" with no normal."""
    spacing = max((f.spacing for f in scene.fluids), default=0.0)
    cloth = 0.01 if (scene.garments or scene.straps) else 0.0
    return max(spacing, cloth)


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


class FieldColliderSolver:
    substeps = 0  # driven by time, not stepped

    def __init__(self, name: str = "field"):
        self.name = name

    def build(self, scene: Scene, device: str) -> None:
        from ..fields.collider import FieldVolume

        self.device = device
        self.scene = scene
        self.items: list[FieldCollider] = [c for c in scene.field_colliders if c.solver == self.name]
        if self.items and not scene.graph:
            raise ValueError("field colliders read their fields from the node graph, and this scene has none")
        self.fps = float(scene.settings.fps)
        self._cache: dict = {}
        self._cache_size = None
        self._frame = None
        self.refills = {"same": 0, "local": 0, "full": 0}
        reach = contact_reach(scene)
        self.volumes = [FieldVolume(self._field(c, 0.0), device, cell=c.cell, band=2.0 * (c.thickness + reach))
                        for c in self.items]
        n = len(self.items)
        vols = self.volumes
        self._vol_ids = wp.array(np.array([v.volume.id for v in vols], np.uint64), dtype=wp.uint64, device=device)
        self._lo = wp.array(np.array([v.lower for v in vols], np.float32).reshape(n, 3), dtype=wp.vec3, device=device)
        self._hi = wp.array(np.array([v.upper for v in vols], np.float32).reshape(n, 3), dtype=wp.vec3, device=device)
        self._band = wp.array(np.array([v.band for v in vols], np.float32), dtype=float, device=device)
        self._temp = wp.array(np.array([c.temperature for c in self.items], np.float32), dtype=float, device=device)
        self._q = wp.zeros(n, dtype=wp.transform, device=device)
        self._qd = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self.version = 0
        thick = max((c.thickness for c in self.items), default=0.0)
        mu = float(np.mean([c.friction for c in self.items])) if n else 0.5
        self._cols = FieldColliders(n, self._vol_ids, self._q, self._qd, self._lo, self._hi, self._band, self._temp,
                                    thickness=thick, friction=mu, keep=[v.volume for v in vols],
                                    bricks=self.brick_stores)
        self._stores = SimpleNamespace(version=-1, stores=[])  # not walked by checkpoints (derived)
        self.reset()

    # -- the parts' fields ------------------------------------------------------------------------------
    def _field(self, c: FieldCollider, frame: float):
        f = collider_field(self.scene, c, frame, self._cache)
        if self._cache_size is None:
            self._cache_size = len(self._cache)
        elif len(self._cache) > 4 * self._cache_size + 64:  # time-dependent nodes add entries every frame
            self._cache.clear()
        return f

    def _refresh(self, frame: int) -> None:
        """Read every part's field at ``frame``; refill the volumes whose field changed."""
        changed = False
        for c, v in zip(self.items, self.volumes, strict=True):
            how = v.update(self._field(c, float(frame)))
            self.refills[how] += 1
            changed |= how != "same"
        if changed:
            self.version += 1
            self._cols.version = self.version
            ids = np.array([v.volume.id for v in self.volumes], np.uint64)
            if not np.array_equal(ids, self._vol_ids.numpy()):  # a full refill makes a new volume
                self._vol_ids.assign(ids)
                self._lo.assign(np.array([v.lower for v in self.volumes], np.float32))
                self._hi.assign(np.array([v.upper for v in self.volumes], np.float32))
                self._cols.keep = [v.volume for v in self.volumes]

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
        q = np.zeros((len(self.items), 7), np.float32)
        qd = np.zeros((len(self.items), 6), np.float32)
        for i, c in enumerate(self.items):
            if c.keys:
                box = AnimatedBox(c.name, (0.0, 0.0, 0.0), c.keys)
                p, r = sample(box, t)
                q[i, :3], q[i, 3:] = p, r
                qd[i] = velocity(box, t)
            else:
                q[i, :3], q[i, 3:] = c.position, _quat_from_euler(c.rotation)
        self._q.assign(q)
        self._qd.assign(qd)

    def step(self, dt: float) -> None:
        self.advance_to(self.time + dt)

    # -- coupling -------------------------------------------------------------------------------------------
    def colliders(self) -> FieldColliders | None:
        return self._cols if self.items else None

    def brick_stores(self) -> list:
        """Each part's field as a brick store (own frame, at its volume's cell), made once per field version:
        what the Slang sims read (simkit SimBricks) where the Warp ones read the volumes."""
        from ..unified.bricks import BrickStore

        if self._stores.version != self.version:
            self._stores.stores = [BrickStore.from_field(v.field, v.cell, edges=None, name=c.name)
                                   for c, v in zip(self.items, self.volumes, strict=True)]
            self._stores.version = self.version
        return self._stores.stores

    def stats(self) -> dict:
        return {"parts": len(self.items), "cells": int(sum(len(v.tiles) for v in self.volumes) * 512),
                "bytes": int(sum(v.bytes() for v in self.volumes)), "version": self.version,
                "refills": dict(self.refills),
                "last_refill_seconds": float(max((v.build_seconds for v in self.volumes), default=0.0))}

    def state_arrays(self) -> list:
        return []
