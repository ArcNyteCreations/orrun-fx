# SPDX-License-Identifier: GPL-3.0-or-later
"""Ray casting for viewport tools: which object is under the cursor, and
where a ray meets a horizontal plane. Pure numpy, so it is easy to test."""

from __future__ import annotations

import numpy as np

from ..scene.scene import TAP_FLOWS
from .view_modes import water_dots
from .viewport import quat_to_matrix


def ray_aabb(o, d, lo, hi) -> float | None:
    """Distance along the ray to an axis-aligned box, or None if it misses."""
    o, d = np.asarray(o, float), np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(d == 0, 1e-12, d)
    t1, t2 = (np.asarray(lo) - o) * inv, (np.asarray(hi) - o) * inv
    tmin, tmax = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
    if tmax < max(tmin, 0.0):
        return None
    return float(tmin if tmin > 0 else tmax)


def ray_obb(o, d, centre, rotation, half) -> float | None:
    """Distance to an oriented box (rotation is a 3x3 matrix)."""
    R = np.asarray(rotation, float)
    lo = np.asarray(o, float) - centre
    return ray_aabb(lo @ R, np.asarray(d, float) @ R, -np.asarray(half), np.asarray(half))


def ray_plane_z(o, d, z: float):
    """Where the ray meets the plane at height z (None when parallel or behind)."""
    if abs(d[2]) < 1e-9:
        return None
    t = (z - o[2]) / d[2]
    return None if t <= 0 else np.asarray(o) + t * np.asarray(d)


def object_boxes(scene, snapshot=None, hidden=()) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(name, centre, rotation, half size) of every visible object, at the shown frame."""
    out = []
    bodies = getattr(snapshot, "bodies", None)
    for i, b in enumerate(scene.rigid_boxes):
        if b.name in hidden:
            continue
        if bodies is not None and i < len(bodies):
            c, R = bodies[i][:3], quat_to_matrix(bodies[i][3:])
        else:
            c, R = np.array(b.position, float), quat_to_matrix(np.array(b.start_turn()))
        out.append((b.name, np.asarray(c, float), R, np.array(b.half_extents, float)))
    waters = [b for b in getattr(scene, "liquid_bodies", ()) if b.flow == "body" and b.name not in hidden]
    now = water_dots(snapshot)[0] if len(waters) == 1 else ()  # (bodies of one solver mix: which is where is known only for one)
    for b in waters:
        lo, hi = (now.min(0), now.max(0)) if len(now) else (np.array(b.lo, float), np.array(b.hi, float))
        out.append((b.name, (lo + hi) / 2, np.eye(3), (hi - lo) / 2))
    if getattr(scene, "forces", None):  # wind, vortex, magnet: a small box where the drawing starts
        from .force_view import places

        frame = float(getattr(snapshot, "frame", 0) or 0)
        out += [(n, x, R, np.full(3, HANDLE)) for n, _p, x, R in places(scene, frame, rides(scene, snapshot, out)) if n not in hidden]
    if any(b.flow in TAP_FLOWS for b in (*getattr(scene, "liquid_bodies", ()), *getattr(scene, "mpm_bodies", ()))):  # taps, drains, pours: their shape's box
        from .tap_view import places as taps

        frame = float(getattr(snapshot, "frame", 0) or 0)
        out += [(n, x, R, 0.5 * np.abs(np.asarray(p["hi"], float) - np.asarray(p["lo"], float)))
                for n, p, x, R in taps(scene, frame, rides(scene, snapshot, out)) if n not in hidden]
    return out


HANDLE = 0.1  # m, half the box a force object is picked by


def rides(scene, snapshot, boxes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (position, rotation) of the rigid and animated boxes forces and taps ride on, at the shown frame."""
    want = {f.attach_to for f in (*getattr(scene, "forces", ()), *getattr(scene, "liquid_bodies", ())) if f.attach_to}
    out = {n: (c, R) for n, c, R, _half in boxes if n in want}
    moving = [b for b in scene.animated_boxes if b.name in want]
    if moving:
        from ..solvers.animated import sample

        t = float(getattr(snapshot, "frame", 0) or 0) / float(scene.settings.fps)
        for b in moving:
            x, q = sample(b, t)
            out[b.name] = (np.asarray(x, float), quat_to_matrix(q))
    for b in scene.rigid_boxes:  # one that is hidden is still ridden on
        if b.name in want - set(out):
            i = scene.rigid_boxes.index(b)
            bodies = getattr(snapshot, "bodies", None)
            here = bodies is not None and i < len(bodies)
            out[b.name] = (np.asarray(bodies[i][:3], float), quat_to_matrix(bodies[i][3:])) if here else (np.asarray(b.position, float), quat_to_matrix(np.array(b.start_turn())))
    return out


def pick(scene, snapshot, o, d, hidden=()) -> str | None:
    """Name of the nearest object the ray hits. Rigid bodies win over water
    when both are hit, because a body inside the water is what you aimed at."""
    best = None
    waters = {b.name for b in getattr(scene, "liquid_bodies", ()) if b.flow == "body"}
    for name, c, R, half in object_boxes(scene, snapshot, hidden):
        t = ray_obb(o, d, c, R, half)
        if t is None:
            continue
        key = (name in waters, t)
        if best is None or key < best[0]:
            best = (key, name)
    return best[1] if best else None


def ray_triangles(o, d, points, tris) -> float | None:
    """Distance along a ray to the nearest triangle it meets (Moller-Trumbore, all triangles at once), or None."""
    hit = ray_triangle_hit(o, d, points, tris)
    return None if hit is None else hit[0]


def ray_triangle_hit(o, d, points, tris) -> tuple[float, int] | None:
    """(distance, triangle index) of the nearest triangle a ray meets, or None."""
    pts = np.asarray(points, np.float64)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(t):
        return None
    o = np.asarray(o, np.float64)
    d = np.asarray(d, np.float64)
    a, b, c = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    dist = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist > 1e-6)
    if not hit.any():
        return None
    i = int(np.flatnonzero(hit)[np.argmin(dist[hit])])
    return float(dist[i]), i


def shape_of(mesh, tri: int) -> str | None:
    """The node that made triangle ``tri`` of a field's mesh (its ``shape`` per face), or None where none is named."""
    names = getattr(mesh, "tri_shape", None)
    if names is None or not len(names) or len(names) != len(mesh.tris):
        return None
    name = str(names[tri])
    return name if name and name != "bounds" else None


def pick_shape(mesh, o, d, scene_hit: float | None = None) -> str | None:
    """The node that made the displayed mesh where the ray first meets it (a field mesh's ``shape`` per
    face), or None when the ray misses it, or meets a scene object (``scene_hit``, its distance) first."""
    names = getattr(mesh, "tri_shape", None)
    if mesh is None or names is None or not len(names) or len(names) != len(mesh.tris):
        return None
    hit = ray_triangle_hit(o, d, mesh.points, mesh.tris)
    if hit is None or (scene_hit is not None and scene_hit < hit[0]):
        return None
    return shape_of(mesh, hit[1])
