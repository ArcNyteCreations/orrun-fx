# SPDX-License-Identifier: GPL-3.0-or-later
"""Bolts and nails through metal sheets: which points of a sheet each joint of the scene holds, to what, and how hard.

A bolt holds the points under its head (the nearest one, on a mesh coarser than that). What it goes into:

* the world, an animated box or a solid that is fixed to the world: the points stay on it;
* a loose solid: solved together with the sheet (solid.rigid.RideSet), so each feels the other's whole pull at once;
* only other sheets: the bolt itself is that solid, a few grams of steel.

Joints that share a point of a sheet are one bolt: one through two plates and a rib is two joints in the scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..destruction.joints import M12, check
from ..scene.scene import Joint, Scene

KINDS = ("bolt", "nail")
STEEL = 7850.0


def of_sheets(scene: Scene) -> list[Joint]:
    """The joints that hold a metal sheet."""
    return [j for j in scene.joints if holds_sheet(scene, j)]


def holds_sheet(scene: Scene, j: Joint) -> bool:
    return not {s.name for s in scene.metal_sheets}.isdisjoint((j.a.split("/")[0], j.b.split("/")[0]))


def check_joint(scene: Scene, j: Joint) -> None:
    check(j)
    if j.kind not in KINDS and holds_sheet(scene, j):
        raise ValueError(f"joint {j.name!r}: a metal sheet is held by a bolt or a nail, not by a {j.kind}")


def check_ends(scene: Scene, j: Joint) -> None:
    """The parts a joint names are there. An animated box holds only metal sheets: solids it pushes."""
    there = {o.name for o in (*scene.rigid_boxes, *scene.breakables, *scene.metal_sheets, *(scene.animated_boxes if holds_sheet(scene, j) else ()))}
    for end in (j.a, j.b):
        if end != "world" and end.split("/")[0] not in there:
            raise ValueError(f"joint {j.name!r}: no solid or metal sheet named {end.split('/')[0]!r}")


@dataclass
class Bolt:
    joints: tuple[str, ...]
    points: dict[str, np.ndarray]  # sheet -> its points held
    body: str  # the solid it goes into, by name ("wall/3": that piece); "" for the world or for sheets alone
    still: bool  # what it goes into does not give way
    limit: float  # N, the pull on one sheet that breaks it; 0: never
    size: float  # m
    at: np.ndarray


def anchored(scene: Scene) -> set[str]:
    """Solids no sheet can move: the animated ones, and those joined to the world for good."""
    still = {b.name for b in scene.animated_boxes}
    for j in scene.joints:
        if j.enabled and j.b == "world" and j.kind in ("fixed", "weld", "glue") and not (j.break_force or j.break_torque or j.force_per_metre):
            still.add(j.a)
    return still


def _solid(scene: Scene, name: str):
    """The outline of a solid of the scene (destruction.joints.Part)."""
    from ..destruction.build import world_mesh
    from ..destruction.joints import box_part, hull_part

    base = name.split("/")[0]
    for b in scene.rigid_boxes:
        if b.name == base:
            return box_part(0, b.position, b.half_extents, b.start_turn())
    for b in scene.breakables:
        if b.name == base:
            return hull_part(0, world_mesh(b)[0])
    for b in scene.animated_boxes:
        if b.name == base:
            return None
    raise ValueError(f"joint: there is no solid or metal sheet named {base!r}")


def _places(scene: Scene, j: Joint, one: str, other: str, points: dict[str, np.ndarray], thick: dict[str, float]) -> np.ndarray:
    """Where the bolts of a joint go: its point, or spread along where the two parts meet."""
    from scipy.spatial import KDTree

    from ..destruction.joints import _spread

    if j.point is not None:
        return np.asarray(j.point, float)[None]
    x = points[one]
    if other in points:
        far = KDTree(points[other]).query(x)[0]
        near = far <= max(far.min(), 0.5 * (thick[one] + thick[other])) + 0.002
        meet = far.min() < 0.02
    else:
        solid = _solid(scene, other) if other != "world" else None
        if solid is None:
            raise ValueError(f"joint {j.name!r}: give it the point where {one!r} is held")
        far = np.abs(solid.distance(x))
        near = far <= 0.5 * thick[one] + 0.004
        meet = near.any()
    if not meet:
        raise ValueError(f"joint {j.name!r}: {j.a!r} and {j.b!r} do not touch; move them together or give a point")
    x = x[near]
    length = _spread(x, 1)[1]
    return _spread(x, j.fasteners or (max(1, round(length / j.spacing)) if j.spacing > 0 else 4))[0]


def plan(scene: Scene, points: dict[str, np.ndarray], thick: dict[str, float], side: dict[str, float]) -> list[Bolt]:
    """The bolts of the scene. ``points``, ``thick``, ``side``: each sheet's points in the world, thickness and mesh width."""
    still = anchored(scene)
    made = []  # (joint, place, sheet -> points, solid or None)
    for j in of_sheets(scene):
        if not j.enabled:
            continue
        check_joint(scene, j)
        sheets = [e for e in (j.a, j.b) if e in points]
        if not sheets:
            raise ValueError(f"joint {j.name!r}: a metal sheet has no pieces to name")
        other = next((e for e in (j.a, j.b) if e not in points), None)
        if other not in (None, "world"):
            _solid(scene, other)  # it is there
        for at in _places(scene, j, sheets[0], next(e for e in (j.b, j.a) if e != sheets[0]), points, thick):
            held = {}
            for s in sheets:
                d = np.linalg.norm(points[s] - at, axis=1)
                if d.min() > side[s] + thick[s]:
                    raise ValueError(f"joint {j.name!r}: its point is {d.min():.3g} m from the sheet {s!r}")
                held[s] = np.flatnonzero(d <= max(j.diameter or M12, float(d.min())))  # a washer is twice as wide as its bolt
            made.append((j, at, held, other))
    group = list(range(len(made)))
    seen: dict[tuple[str, int], int] = {}

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i, (_, _, held, _) in enumerate(made):
        for s, ids in held.items():
            for v in ids.tolist():
                group[root(i)] = root(seen.setdefault((s, v), i))
    out = []
    for r in sorted({root(i) for i in range(len(made))}):
        mine = [m for i, m in enumerate(made) if root(i) == r]
        solids = sorted({m[3] for m in mine if m[3] is not None})
        fast = [s for s in solids if s == "world" or s in still]
        if not fast and len(solids) > 1:
            raise ValueError(f"joint {mine[0][0].name!r}: one bolt holds a sheet to {solids[0]!r} and {solids[1]!r}; join those two to each other")
        holds: dict[str, np.ndarray] = {}
        for _, _, held, _ in mine:
            for s, ids in held.items():
                holds[s] = np.union1d(holds.get(s, np.zeros(0, np.int64)), ids).astype(np.int64)
        by_place: dict[tuple, float] = {}  # two joints at one place are one bolt; at two places, too close for the mesh, they add up
        for j, at, _, _ in mine:
            key = tuple(np.round(at, 3).tolist())
            by_place[key] = max(by_place.get(key, 0.0), j.break_force or np.inf)
        limit = sum(by_place.values())
        body = (fast or solids or [""])[0]
        out.append(Bolt(tuple(dict.fromkeys(m[0].name for m in mine)), holds, "" if body == "world" else body, bool(fast),
                        float(limit) if np.isfinite(limit) else 0.0, max(m[0].diameter or M12 for m in mine), np.mean([m[1] for m in mine], 0)))
    return out


def own_body(bolt: Bolt):
    """A bolt that holds only sheets, as the solid that carries their points (solid.rigid.Body): three times as long as thick."""
    from ..solid.rigid import Body

    d = bolt.size
    mass = STEEL * np.pi / 4 * d * d * 3 * d
    return Body(-1, bolt.at.copy(), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), mass, np.eye(3) * mass * d * d * 0.8, np.zeros(3),
                False, np.zeros((0, 3)), ridden=True)
