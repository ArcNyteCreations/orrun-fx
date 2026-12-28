# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard interfaces every solver adapter implements.

Solvers never talk to each other directly. They expose what they offer
(colliders, reaction forces, fields) and accept what others send, and the
Coupler moves data between them at sync points. All data are Warp arrays on
the simulation device, so nothing is copied to the host in the hot path.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
import warp as wp


@dataclass
class BoxColliders:
    """Oriented boxes another solver must not penetrate.

    Boxes, or convex solids when ``planes`` is given (fracture pieces).
    Deforming meshes (a character's skin) come as :class:`MeshColliders`.
    ``body`` maps each collider to the owning solver's body index so reaction
    forces can be routed back.
    """

    count: int
    transform: wp.array  # wp.transform, world pose of the box centre
    half_extents: wp.array  # wp.vec3
    velocity: wp.array  # wp.spatial_vector, (linear at centre, angular), world frame
    body: wp.array  # wp.int32, body index in the source solver
    mass: wp.array | None = None  # float per collider; None or 0 = immovable (infinite mass)
    # Optional real shapes: each collider as a convex solid, the planes n . p <= d in its own frame (wp.vec4
    # (nx, ny, nz, d)), collider k using planes[plane_range[k][0] : plane_range[k][0] + plane_range[k][1]].
    # Consumers that understand them collide with the true shape (fracture pieces, not their bounding boxes).
    planes: wp.array | None = None  # wp.vec4
    plane_range: wp.array | None = None  # wp.vec2i (start, count)
    # Optional: what each collider does in a fire, wp.vec4 (char rate [m/s], ignition [K], heat its burning
    # gases give per volume charred [J/m^3], char depth at which it is burned through [m]); char rate 0 =
    # does not burn. A gas solver lights the ones its hot gas reaches and burns their gases (F3c-3).
    burn: wp.array | None = None
    # pieces that broke again (rigid/breaker.py): how many colliders at the end are parts that came later, and those gone
    late: int = 0
    gone: tuple = ()
    names: tuple = ()  # what each is in the scene ("wall/3": piece 3 of a breakable), for joints that hold another solver's things to it
    held: Callable[[], np.ndarray] | None = None  # which of them still hang on the world, through bonds that have not broken (count,)

    def first_only(self) -> BoxColliders:
        """Only the colliders there were from the start, those gone since far out of the way."""
        n = self.count - self.late
        q = self.transform.numpy()[:n].copy()
        q[[i for i in self.gone if i < n], 2] = -1.0e4
        d = self.transform.device
        return BoxColliders(n, wp.array(q, dtype=wp.transform, device=d), self.half_extents[:n], self.velocity[:n], self.body[:n],
                            self.mass[:n] if self.mass is not None else None, self.planes,
                            self.plane_range[:n] if self.plane_range is not None else None,
                            self.burn[:n] if self.burn is not None else None, names=self.names[:n])  # fmt: skip


@dataclass
class MeshColliders:
    """Deforming triangle meshes other solvers must stay outside of: characters' skin.

    One Warp mesh holds every body (``mesh.points`` and ``mesh.velocities`` are refit by the source each
    frame), so a consumer needs one BVH query per point: ``wp.mesh_query_point_sign_normal`` gives the
    closest point and whether a point is inside, ``wp.mesh_eval_velocity`` the surface's velocity there.
    Immovable: nothing pushes these bodies back (one way). ``thickness`` [m] is a skin of contact
    around the surface; ``friction`` the Coulomb coefficient against it.
    """

    mesh: wp.Mesh
    thickness: float = 0.002
    friction: float = 0.5

    @property
    def count(self) -> int:
        return 1


@dataclass
class FieldColliders:
    """Solid parts given as signed distance fields (docs/FIELD_MODELING.md, FS4): no mesh in between.

    Each collider is a sparse NanoVDB volume (``wp.Volume``) of the part's signed distance in its own frame
    (metres, negative inside), held only in a narrow band round the surface and through the inside; far
    outside, every lookup reads ``band`` (clear). ``transform`` places the own frame in the world, ``velocity``
    is the frame's (linear at its origin, angular), so a consumer turns a point into the own frame, samples
    distance and gradient with ``coupling.field_sdf.field_query`` and pushes out along the normal.
    ``version`` goes up whenever a part's shape changes (damage, melting): the volumes are refilled in place,
    so consumers need do nothing. Immovable: nothing pushes these parts back (one way). ``temperature`` [K]
    per part is a mould's: liquid touching it gives off heat by contact (0 = no heat exchange).
    """

    count: int
    volumes: wp.array  # wp.uint64, one wp.Volume id per part
    transform: wp.array  # wp.transform, own frame -> world
    velocity: wp.array  # wp.spatial_vector, world frame
    lower: wp.array  # wp.vec3, own-frame box of the stored band (outside it a part is never touched)
    upper: wp.array  # wp.vec3
    band: wp.array  # float, the distance read outside the stored band
    temperature: wp.array  # float [K], 0 = no heat exchange
    thickness: float = 0.0  # contact skin [m] added round every part
    friction: float = 0.5
    version: int = 0
    keep: list | None = None  # the wp.Volume objects (their ids are only valid while these live)
    # Optional: the parts as brick stores (unified/bricks.py, own frame, metres), made on first call per version,
    # for consumers that read bricks on their own GPU device (the Slang sims: MPM) instead of the volumes
    bricks: Callable[[], list] | None = None


@dataclass
class ForceBatch:
    """World-frame forces and torques about each body's centre of mass.

    Indexed by the receiving solver's body index.
    """

    force: wp.array  # wp.vec3
    torque: wp.array  # wp.vec3
    # Optional (float per body): mass of fluid that has to move with the body when it accelerates
    # (the "added mass" of its wetted part). Receivers use it to keep light or tiny bodies stable.
    added_mass: wp.array | None = None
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
    """Velocity fields such as wind, smoke or water flow (the gas solver gives a ``gas.coupling.GasField``)."""

    def velocity_field(self): ...


@runtime_checkable
class FieldConsumer(Protocol):
    """Takes a velocity field to feel (cloth in wind and smoke); wired by a coupling rule in "field" mode."""

    def set_velocity_field(self, source: str, field) -> None: ...


@runtime_checkable
class SolverAdapter(Protocol):
    name: str
    substeps: int  # substeps per frame

    def build(self, scene, device: str) -> None: ...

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

    eq = ConvexHull(np.asarray(points, float)).equations  # n . x + off <= 0 inside
    out: list = []
    for n0, n1, n2, off in eq:
        if any(abs(n0 - a) < 1e-6 and abs(n1 - b) < 1e-6 and abs(n2 - c) < 1e-6 for a, b, c, _ in out):
            continue
        out.append((float(n0), float(n1), float(n2), float(-off)))
    return out


def moving_near(cols: BoxColliders, bounds, speed: float, ahead: float) -> bool:
    """Whether any collider moving faster than ``speed`` could reach the box ``bounds`` (lo, hi) within ``ahead``
    seconds: its centre lies within its bounding radius plus that much travel of the box."""

    v = cols.velocity.numpy()
    sp = np.linalg.norm(v[:, :3], axis=1)
    fast = sp > speed
    if not fast.any():
        return False
    c = cols.transform.numpy()[fast, :3]
    reach = np.linalg.norm(cols.half_extents.numpy()[fast], axis=1) * 2.0 + sp[fast] * ahead + 0.05
    lo, hi = bounds
    d = np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi)), axis=1)
    return bool((d < reach).any())
