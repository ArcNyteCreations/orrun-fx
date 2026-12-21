# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth <-> flesh: the body under tight garments (agreed contract, project files
orrun-fx/sims/cloth-lineup/DECISION.md "Cloth <-> flesh interface").

The flesh solver publishes a ``BodySurface`` (skin vertex positions and velocities, fixed triangles; the shape may
change every substep). The unified cloth solver collides with it as a deformable collider and hands back a
``BodyContact``: per skin vertex normal pressure (Pa, area weighted, capped at ``PRESSURE_CAP``), contact force (N,
friction included) and a contact mask. ``take_turns`` runs a bake substep by substep: cloth steps against the
skin, the flesh reads what the cloth pressed on it and steps, and publishes the skin the cloth sees next (one
substep lag), with optional inner rounds that re-step both until the skin moves less than ``SETTLE``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

PRESSURE_CAP = 8000.0  # Pa: no garment presses harder (bra pressures 2.4-4.7 kPa, Yick 2022); the cap is reported
SETTLE = 5e-4  # m: inner rounds stop once the skin moves less than this between rounds


@dataclass
class BodySurface:
    name: str
    x: np.ndarray  # (n, 3) m
    v: np.ndarray  # (n, 3) m/s
    triangles: np.ndarray  # (t, 3), fixed for the body's life


@dataclass
class BodyContact:
    name: str
    p: np.ndarray  # (n,) Pa, normal pressure, capped at PRESSURE_CAP
    f: np.ndarray  # (n, 3) N, contact force on the skin (friction included)
    mask: np.ndarray  # (n,) bool, in contact
    dt: float  # s the forces are averaged over
    capped: int = 0  # vertices whose pressure hit the cap (sim_health reports it)
    notes: list = field(default_factory=list)


def vertex_areas_normals(x: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each vertex's share of its triangles' area (a third of each) and its area-weighted unit normal."""
    x = np.asarray(x, np.float64)
    t = np.asarray(tris, np.int64)
    c = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    a = 0.5 * np.linalg.norm(c, axis=1)
    area = np.zeros(len(x))
    nrm = np.zeros((len(x), 3))
    for k in range(3):
        np.add.at(area, t[:, k], a / 3.0)
        np.add.at(nrm, t[:, k], c)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    return area, nrm


def contact_from_impulses(name: str, imp: np.ndarray, dt: float, x: np.ndarray, tris: np.ndarray) -> BodyContact:
    """A BodyContact from the impulse the cloth gave each skin vertex over ``dt``."""
    f = np.asarray(imp, np.float64).reshape(-1, 3) / max(dt, 1e-30)
    area, nrm = vertex_areas_normals(x, tris)
    pn = np.maximum(-(f * nrm).sum(1), 0.0) / np.maximum(area, 1e-12)  # pressing into the skin
    mask = np.linalg.norm(f, axis=1) > 0.0
    capped = int((pn > PRESSURE_CAP).sum())
    return BodyContact(name, np.minimum(pn, PRESSURE_CAP), f, mask, float(dt), capped)


class Flesh(Protocol):
    """What ``take_turns`` needs from a flesh solver (the breast-tissue thread's solver implements it)."""

    def body_surface(self) -> BodySurface: ...

    def apply_contact(self, contact: BodyContact) -> None: ...

    def step(self, dt: float) -> None: ...


def take_turns(cloth, flesh: Flesh, frames: int, fps: float = 24.0, substeps: int = 24, rounds: int = 1,
               on_frame=None) -> list[float]:
    """Bake cloth and flesh together. Per substep: the cloth steps against the skin as it is, the flesh reads what
    the cloth pressed on it and steps. With ``rounds`` > 1 (and ``snapshot``/``restore`` on both solvers) a substep
    is re-stepped until the skin moves less than SETTLE between rounds. Returns the skin's largest move between the
    last two rounds of each frame (0 with one round)."""
    h = 1.0 / (fps * substeps)
    can_redo = rounds > 1 and all(hasattr(o, "snapshot") and hasattr(o, "restore") for o in (cloth, flesh))
    moves = []
    for f in range(frames):
        worst = 0.0
        for _ in range(substeps):
            if can_redo:
                saved = cloth.snapshot(), getattr(flesh, "snapshot")()  # noqa: B009 - optional, checked above
            prev = None
            start = flesh.body_surface()
            for r in range(rounds if can_redo else 1):
                if r:
                    cloth.restore(saved[0])
                    getattr(flesh, "restore")(saved[1])  # noqa: B009
                # the cloth always meets the skin where it is at the substep's start; a later round only tells it
                # how the skin really moves during the substep (a skin placed at its end point would jump over
                # cloth resting on it)
                surf = start if prev is None else BodySurface(start.name, start.x, (prev.x - start.x) / h,
                                                              start.triangles)
                cloth.set_body_surface(surf)
                cloth.step(h)
                flesh.apply_contact(cloth.body_contact(surf.name))
                flesh.step(h)
                now = flesh.body_surface()
                if prev is not None:
                    d = float(np.abs(now.x - prev.x).max()) if len(now.x) else 0.0
                    worst = max(worst, d)
                    if d < SETTLE:
                        break
                prev = now
        moves.append(worst)
        if on_frame is not None:
            on_frame(f)
    return moves
