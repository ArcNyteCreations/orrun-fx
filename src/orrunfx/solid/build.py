# SPDX-License-Identifier: GPL-3.0-or-later
"""A scene's sheets, rigid pieces and colliders as plain arrays, gathered one by one (``SceneBuilder``) and handed to the
solid solver as a ``SceneModel`` (solvers/cloth_scene.py builds one, ``solid.model.from_scene`` reads it)."""

from __future__ import annotations

import math

import numpy as np

from .model import GRID_CELLS, quat_matrix

ACTIVE = 1  # particle flag: the point takes part
UPRIGHT = (0.0, 0.0, 0.0, 1.0)  # quaternions are x, y, z, w
BOX, MESH, PLANE = "box", "mesh", "plane"  # kinds of collider


class Host(np.ndarray):
    """A host array that also answers as the device arrays of the other solvers do (``numpy``, ``assign``)."""

    def numpy(self) -> np.ndarray:
        return np.asarray(self)

    def assign(self, data) -> None:
        self[...] = np.asarray(data).reshape(self.shape)


def host(data, dtype=np.float32, shape=None) -> Host:
    a = np.array(data, dtype)
    return (a if shape is None else a.reshape(shape)).view(Host)


def quat_of(R: np.ndarray) -> np.ndarray:
    """The quaternion of a rotation matrix."""
    t = float(np.trace(R))
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 0.25 * s * s]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-30))
        q = np.empty(4)
        q[i], q[j], q[k], q[3] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return q / np.linalg.norm(q)


def box_inertia(mass: float, half) -> np.ndarray:
    x, y, z = (float(h) ** 2 for h in half)
    return np.diag([y + z, x + z, x + y]) * mass / 3.0


def solid_inertia(x: np.ndarray, tris: np.ndarray, density: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia about it of the solid a closed mesh encloses (either way it is wound)."""
    mid = 0.5 * (x.min(0) + x.max(0))
    a, b, c = (x[tris[:, k]] - mid for k in range(3))
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0  # of the tetrahedra to the middle
    total = float(vol.sum())
    if abs(total) < 1e-30:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = (vol[:, None] * (a + b + c)).sum(0) / (4.0 * total)
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", vol, p, p) for p in (a, b, c, s)) / 20.0  # integral of x x^T
    second -= total * np.outer(com, com)
    return density * abs(total), mid + com, density * np.sign(total) * (np.trace(second) * np.eye(3) - second)


def triangle_rest(x: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle of the flat rest shape: the inverse of its edges in its own plane (first edge along u), its area."""
    p, r = x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]
    along = np.linalg.norm(p, axis=1)
    twice = np.linalg.norm(np.cross(p, r), axis=1)
    safe = np.where(twice > 0, along, 1.0)
    u, height = np.einsum("ij,ij->i", p, r) / safe, twice / safe
    inv = np.zeros((len(tris), 2, 2))
    ok = twice > 0
    inv[ok, 0, 0], inv[ok, 1, 1] = 1.0 / along[ok], 1.0 / height[ok]
    inv[ok, 0, 1] = -u[ok] / (along[ok] * height[ok])
    return inv, 0.5 * twice


def mesh_edges(tris: np.ndarray) -> np.ndarray:
    """Every edge once, in the order the triangles meet it: the corners across it (-1: none, an open edge), then its ends
    (E, 4)."""
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(tris):
        return np.zeros((0, 4), np.int64)
    a, b, over = tris.ravel(), np.roll(tris, -1, 1).ravel(), np.roll(tris, -2, 1).ravel()
    key = np.minimum(a, b) * (int(np.max(tris)) + 1) + np.maximum(a, b)
    _, first, which = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    out = np.full((len(order), 4), -1, np.int64)
    out[:, 0], out[:, 2], out[:, 3] = over[first[order]], a[first[order]], b[first[order]]
    rest = np.setdiff1d(np.arange(len(key)), first)[::-1]  # the second triangle of each edge (of more, the first of them)
    out[rank[which[rest]], 1] = over[rest]
    return out


class SceneModel:
    """What ``SceneBuilder`` gathered, as arrays. Bodies' velocities are of their centre of mass, then the turning."""

    def __init__(self, b: SceneBuilder):
        self.particle_count, self.body_count, self.shape_count = len(b.particle_q), len(b.body_q), len(b.shapes)
        self.tri_count, self.edge_count, self.spring_count = len(b.tri), len(b.edge), len(b.spring)
        self.particle_q = host(b.particle_q, shape=(-1, 3))
        self.particle_mass = host(b.particle_mass)
        self.particle_inv_mass = host(np.where(self.particle_mass > 0, 1.0 / np.maximum(self.particle_mass, 1e-30), 0.0))
        self.particle_radius = host(b.particle_radius)
        self.particle_radii = host(b.particle_radii, shape=(-1, 3))
        self.particle_flags = host(b.particle_flags, np.int32)
        self.tri_indices = host(b.tri, np.int32, (-1, 3))
        self.tri_poses = host(b.tri_pose, shape=(-1, 2, 2))
        self.tri_areas = host(b.tri_area)
        self.tri_materials = host(b.tri_law, shape=(-1, 3))  # shear and area stiffness [N/m], damping
        self.edge_indices = host(b.edge, np.int32, (-1, 4))
        self.edge_length = host(b.edge_length)
        self.edge_rest = host(b.edge_rest)  # the angle each rests at
        self.edge_law = host(b.edge_law, shape=(-1, 2))  # stiffness, damping
        self.spring_indices = host(b.spring, np.int32, (-1, 2))
        self.spring_law = host(b.spring_law, shape=(-1, 2))
        self.spring_rest_length = host(np.zeros(len(b.spring)))
        self.body_q = host(b.body_q, shape=(-1, 7))
        self.body_mass, self.body_com = host(b.body_mass), host(b.body_com, shape=(-1, 3))
        self.body_inertia = host(b.body_inertia, shape=(-1, 3, 3))
        self.shape_kind = [s[0] for s in b.shapes]
        self.shape_body = host([s[1] for s in b.shapes], np.int32)
        self.shape_transform = host([s[2] for s in b.shapes], shape=(-1, 7))
        self.shape_scale = host([s[3] for s in b.shapes], shape=(-1, 3))
        self.shape_mu = host([s[4] for s in b.shapes])
        self.shape_mesh = [s[5] for s in b.shapes]  # (points, triangles, grid cells along its longest side) of a mesh, else None
        self.holds = list(b.holds)


class SceneBuilder:
    def __init__(self) -> None:
        self.particle_q: list = []
        self.particle_mass: list[float] = []
        self.particle_radius: list[float] = []
        self.particle_radii: list = []
        self.particle_flags: list[int] = []
        self.tri: list = []
        self.tri_pose: list = []
        self.tri_area: list = []
        self.tri_law: list = []
        self.edge: list = []
        self.edge_length: list = []
        self.edge_rest: list[float] = []
        self.edge_law: list = []
        self.spring: list = []
        self.spring_law: list = []
        self.body_q: list = []
        self.body_mass: list[float] = []
        self.body_com: list = []
        self.body_inertia: list = []
        self.shapes: list[tuple] = []
        self.holds: list[tuple] = []  # (particle, body, point in the body's frame, stiffness [N/m], inf for a hard hold)

    # -- cloth ------------------------------------------------------------------------------------------------------
    def particles(self, x, mass, radius, flags: int = ACTIVE, own=None, sheet: int = 0) -> None:
        """``radius``: the distance they keep from everything else, ``own`` (None: the same) from the rest of their ``sheet``."""
        self.particle_q += np.asarray(x, float).reshape(-1, 3).tolist()
        self.particle_mass += np.asarray(mass, float).tolist()
        radius = np.asarray(radius, float)
        self.particle_radius += radius.tolist()
        self.particle_radii += np.stack(np.broadcast_arrays(radius, radius if own is None else own, float(sheet)), 1).tolist()
        self.particle_flags += [flags] * len(mass)

    def triangles(self, tris: np.ndarray, law) -> None:
        """Triangles that rest as their points lie now; one without an area is left out."""
        inv, area = triangle_rest(np.asarray(self.particle_q, float), tris)
        ok = area > 0
        self.tri += tris[ok].tolist()
        self.tri_pose += inv[ok].tolist()
        self.tri_area += area[ok].tolist()
        self.tri_law += np.asarray(law, float).reshape(-1, 3)[ok].tolist()

    def edges(self, e: np.ndarray, law, rest=None) -> None:
        """Edges that fold, at rest flat (or turned by the angles ``rest``) and as long as they are now."""
        x = np.asarray(self.particle_q, float)
        self.edge += e.tolist()
        self.edge_length += np.linalg.norm(x[e[:, 3]] - x[e[:, 2]], axis=1).tolist()
        self.edge_law += np.asarray(law, float).reshape(-1, 2).tolist()
        self.edge_rest += [0.0] * len(e) if rest is None else np.asarray(rest, float).tolist()

    def join(self, i: int, j: int, stiffness: float, damping: float) -> None:
        self.spring.append((i, j))
        self.spring_law.append((stiffness, damping))

    # -- bodies and colliders ---------------------------------------------------------------------------------------
    def body(self, at=(0.0, 0.0, 0.0), turn=UPRIGHT) -> int:
        self.body_q.append([*map(float, at), *map(float, turn)])
        self.body_mass.append(0.0)
        self.body_com.append(np.zeros(3))
        self.body_inertia.append(np.zeros((3, 3)))
        return len(self.body_q) - 1

    def _weigh(self, body: int, mass: float, com: np.ndarray, inertia: np.ndarray) -> None:
        """Add a part of that mass, middle and inertia (about its middle, along the body's axes)."""
        if body < 0 or mass <= 0:
            return
        m0, c0 = self.body_mass[body], self.body_com[body]
        total = m0 + mass
        c = (m0 * c0 + mass * com) / total
        out = np.zeros((3, 3))
        for m, i, at in ((m0, self.body_inertia[body], c0), (mass, inertia, com)):
            d = at - c
            out += i + m * (d @ d * np.eye(3) - np.outer(d, d))
        self.body_mass[body], self.body_com[body], self.body_inertia[body] = total, c, out

    def box(self, body: int, half, at=(0.0, 0.0, 0.0), turn=UPRIGHT, mu: float = 0.5, density: float = 1000.0,
            meets=None) -> int:
        """A box on a body (-1: standing in the world). ``meets``: its half extents for contact, if not those it weighs by."""
        self.shapes.append((BOX, body, [*map(float, at), *map(float, turn)],
                            [float(h) for h in (half if meets is None else meets)], mu, None))
        mass, R = density * 8.0 * float(np.prod(np.asarray(half, float))), quat_matrix(turn)
        self._weigh(body, mass, np.asarray(at, float), R @ box_inertia(mass, half) @ R.T)
        return len(self.shapes) - 1

    def mesh(self, body: int, x, tris, mu: float = 0.5, density: float = 1000.0, cells: int = GRID_CELLS) -> int:
        """A closed mesh. On a body it meets the cloth by its distance on a grid of ``cells`` along its longest side."""
        x, tris = np.asarray(x, float).reshape(-1, 3), np.asarray(tris, np.int64).reshape(-1, 3)
        self.shapes.append((MESH, body, [0.0, 0.0, 0.0, *UPRIGHT], [1.0, 1.0, 1.0], mu, (x, tris, cells)))
        if body >= 0:
            self._weigh(body, *solid_inertia(x, tris, density))
        return len(self.shapes) - 1

    def ground(self, height: float, mu: float) -> int:
        """The half space under z = ``height``."""
        self.shapes.append((PLANE, -1, [0.0, 0.0, float(height), *UPRIGHT], [0.0, 0.0, 0.0], mu, None))
        return len(self.shapes) - 1

    def hold(self, particle: int, body: int, at, stiffness: float = math.inf) -> int:
        """Hold a cloth point at ``at`` in a body's frame; returns the hold's number."""
        self.holds.append((int(particle), int(body), tuple(map(float, at)), float(stiffness)))
        return len(self.holds) - 1

    def finish(self) -> SceneModel:
        return SceneModel(self)


__all__ = ["ACTIVE", "BOX", "Host", "MESH", "PLANE", "SceneBuilder", "SceneModel", "host", "mesh_edges", "quat_of"]
