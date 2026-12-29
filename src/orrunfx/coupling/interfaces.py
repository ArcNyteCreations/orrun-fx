# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard interfaces every solver adapter implements.

Solvers never talk to each other directly. They expose what they offer
(colliders, reaction forces, fields) and accept what others send, and the
Coupler moves data between them at sync points. All data are float32 numpy
arrays (indices int32): each solver puts them on its own device as it needs them.
A transform is a position and a quaternion (x, y, z, w); a velocity is linear
and angular, in the world frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class BoxColliders:
    """Oriented boxes another solver must not penetrate.

    Boxes, or convex solids when ``planes`` is given (fracture pieces).
    Deforming meshes (a character's skin) come as :class:`MeshColliders`.
    ``body`` maps each collider to the owning solver's body index so reaction
    forces can be routed back.
    """

    count: int
    transform: np.ndarray  # (count, 7), world pose of the box centre
    half_extents: np.ndarray  # (count, 3)
    velocity: np.ndarray  # (count, 6), at the centre
    body: np.ndarray  # (count,), body index in the source solver
    mass: np.ndarray | None = None  # (count,); None or 0 = immovable (infinite mass)
    # Optional real shapes: each collider as a convex solid, the planes n . p <= d in its own frame ((n, 4):
    # nx, ny, nz, d), collider k using planes[plane_range[k][0] : plane_range[k][0] + plane_range[k][1]].
    # Consumers that understand them collide with the true shape (fracture pieces, not their bounding boxes).
    planes: np.ndarray | None = None
    plane_range: np.ndarray | None = None  # (count, 2) start, count
    # Optional: what each collider does in a fire, (count, 4) (char rate [m/s], ignition [K], heat its burning
    # gases give per volume charred [J/m^3], char depth at which it is burned through [m]); char rate 0 =
    # does not burn. A gas solver lights the ones its hot gas reaches and burns their gases (F3c-3).
    burn: np.ndarray | None = None
    # pieces that broke again (rigid/breaker.py): how many colliders at the end are parts that came later, and those gone
    late: int = 0
    gone: tuple = ()
    names: tuple = ()  # what each is in the scene ("wall/3": piece 3 of a breakable), for joints that hold another solver's things to it
    held: Callable[[], np.ndarray] | None = None  # which of them still hang on the world, through bonds that have not broken (count,)

    def first_only(self) -> BoxColliders:
        """Only the colliders there were from the start, those gone since far out of the way."""
        n = self.count - self.late
        q = self.transform[:n].copy()
        q[[i for i in self.gone if i < n], 2] = -1.0e4
        return BoxColliders(n, q, self.half_extents[:n], self.velocity[:n], self.body[:n],
                            self.mass[:n] if self.mass is not None else None, self.planes,
                            self.plane_range[:n] if self.plane_range is not None else None,
                            self.burn[:n] if self.burn is not None else None, names=self.names[:n])  # fmt: skip


@dataclass
class MeshColliders:
    """Deforming triangle meshes other solvers must stay outside of: characters' skin.

    One mesh holds every body. Immovable: nothing pushes these bodies back (one way). ``thickness`` [m] is a skin
    of contact around the surface; ``friction`` the Coulomb coefficient against it.
    """

    points: np.ndarray  # (n, 3), as they are now
    velocities: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3)
    thickness: float = 0.002
    friction: float = 0.5

    @property
    def count(self) -> int:
        return 1


@dataclass
class FieldColliders:
    """Solid parts given as signed distance fields (docs/FIELD_MODELING.md, FS4): no mesh in between.

    ``bricks()`` gives each part's distance as a brick store (unified/bricks.py: its own frame, metres, negative inside),
    made once per ``version``; consumers put them on their device with ``simkit.bricks.SimBricks``. ``transform`` places the
    own frame in the world, ``velocity`` is the frame's at its origin. ``version`` goes up whenever a part's shape
    changes (damage, melting). Immovable: nothing pushes these parts back (one way). ``temperature`` [K] per part is a
    mould's: liquid touching it gives off heat by contact (0 = no heat exchange).
    """

    count: int
    transform: np.ndarray  # (count, 7), own frame -> world
    velocity: np.ndarray  # (count, 6)
    lower: np.ndarray  # (count, 3), own-frame box outside which a part is never touched
    upper: np.ndarray  # (count, 3)
    temperature: np.ndarray  # (count,) [K], 0 = no heat exchange
    bricks: Callable[[], list]
    thickness: float = 0.0  # contact skin [m] added round every part
    friction: float = 0.5
    version: int = 0


@dataclass
class ForceBatch:
    """World-frame forces and torques about each body's centre of mass.

    Indexed by the receiving solver's body index.
    """

    force: np.ndarray  # (bodies, 3)
    torque: np.ndarray  # (bodies, 3)
    # Optional ((bodies,)): mass of fluid that has to move with the body when it accelerates
    # (the "added mass" of its wetted part). Receivers use it to keep light or tiny bodies stable.
    added_mass: np.ndarray | None = None
    # Optional (n, 12): what a solver that moved the bodies itself during this sync step changed about their flight: shift [m],
    # turn (rotation vector), and change of velocity and of spin. The receiver adds it at once, not over its next step.
    shift: np.ndarray | None = None


@runtime_checkable
class ColliderProvider(Protocol):
    def colliders(self) -> BoxColliders | None: ...


@runtime_checkable
class ColliderConsumer(Protocol):
    def set_colliders(self, source: str, colliders: BoxColliders | MeshColliders | FieldColliders) -> None: ...


@runtime_checkable
class ForceEmitter(Protocol):
    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Forces this solver pushes back onto the colliders received from ``source``."""
        ...


@runtime_checkable
class ForceReceiver(Protocol):
    def apply_forces(self, batch: ForceBatch) -> None: ...


@runtime_checkable
class FieldEmitter(Protocol):
    """Moving air: ``air_at`` gives its velocity at points (n, 3)."""

    def air_at(self, points: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class FieldConsumer(Protocol):
    """Takes a velocity field to feel (cloth in wind and smoke); wired by a coupling rule in "field" mode."""

    def set_velocity_field(self, source: str, field) -> None: ...


@runtime_checkable
class SolverAdapter(Protocol):
    name: str
    substeps: int  # substeps per frame

    def build(self, scene) -> None: ...

    def step(self, dt: float) -> None: ...

    def reset(self) -> None: ...

    def stats(self) -> dict: ...


def box_planes(half) -> list[tuple[float, float, float, float]]:
    """The six planes of a box of half extents ``half``, centred on its frame."""
    hx, hy, hz = (float(h) for h in half)
    return [(1, 0, 0, hx), (-1, 0, 0, hx), (0, 1, 0, hy), (0, -1, 0, hy), (0, 0, 1, hz), (0, 0, -1, hz)]


def hull_planes(points) -> list[tuple[float, float, float, float]]:
    """The face planes of the convex hull of ``points`` (coplanar facets merged)."""
    from scipy.spatial import ConvexHull

    from ..rigid.hull import MAX_CORNERS, thinned

    h = ConvexHull(np.asarray(points, float))
    if len(h.vertices) > MAX_CORNERS:  # a round shape: as few corners as the body itself is given
        h = ConvexHull(thinned(h.points[np.sort(h.vertices)], MAX_CORNERS))
    eq = h.equations  # n . x + off <= 0 inside
    out: list = []
    for n0, n1, n2, off in eq:
        if any(abs(n0 - a) < 1e-6 and abs(n1 - b) < 1e-6 and abs(n2 - c) < 1e-6 for a, b, c, _ in out):
            continue
        out.append((float(n0), float(n1), float(n2), float(-off)))
    return out


def moving_near(cols: BoxColliders, bounds, speed: float, ahead: float) -> bool:
    """Whether any collider moving faster than ``speed`` could reach the box ``bounds`` (lo, hi) within ``ahead``
    seconds: its centre lies within its bounding radius plus that much travel of the box."""

    v = cols.velocity
    sp = np.linalg.norm(v[:, :3], axis=1)
    fast = sp > speed
    if not fast.any():
        return False
    c = cols.transform[fast, :3]
    reach = np.linalg.norm(cols.half_extents[fast], axis=1) * 2.0 + sp[fast] * ahead + 0.05
    lo, hi = bounds
    d = np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi)), axis=1)
    return bool((d < reach).any())
