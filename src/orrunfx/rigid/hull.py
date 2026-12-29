# SPDX-License-Identifier: GPL-3.0-or-later
"""Convex shapes for the rigid solver: corners, flat faces as corner loops, edges with their two faces, and the
mass, centre and inertia of the solid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_CORNERS = 64  # corners kept of a finer hull
MAX_LOOP = 24  # corners of one face (simkit/shaders/rigid.slang clips faces of up to this many)
FLAT = 1.0e-3  # faces whose normals differ by less than this (radians) are one face


@dataclass
class Hull:
    verts: np.ndarray  # (n, 3), relative to the centre of mass
    planes: np.ndarray  # (f, 4): outward normal, distance
    loops: list[np.ndarray]  # corner indices per face, counter-clockwise from outside
    edges: np.ndarray  # (e, 4): corner, corner, face, face
    volume: float
    com: np.ndarray  # centre of mass in the frame the points came in
    inertia: np.ndarray  # (3, 3) about it, at density 1


def _mass(v: np.ndarray, tri: np.ndarray):
    """Volume, centre of mass and inertia about it (density 1) of a closed triangle surface."""
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = det.sum() / 6.0
    com = ((a + b + c) * det[:, None]).sum(0) / (24.0 * vol)
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", det, p, p) for p in (a, b, c, s)) / 120.0
    second -= vol * np.outer(com, com)
    return float(vol), com, np.trace(second) * np.eye(3) - second


def thinned(p: np.ndarray, count: int) -> np.ndarray:
    """``count`` corners spread over a finer hull: each new one is the furthest from those already kept."""
    keep = [int(np.argmax(np.linalg.norm(p - p.mean(0), axis=1)))]
    d = np.linalg.norm(p - p[keep[0]], axis=1)
    while len(keep) < count:
        k = int(np.argmax(d))
        keep.append(k)
        d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
    return p[np.sort(keep)]


def convex_hull(points: np.ndarray, corners: int = MAX_CORNERS) -> Hull:
    from scipy.spatial import ConvexHull

    p = np.asarray(points, float).reshape(-1, 3)
    h = ConvexHull(p)
    p = p[np.sort(h.vertices)]
    if len(p) > corners:
        p = thinned(p, corners)
    h = ConvexHull(p)
    tri = h.simplices.copy()
    nrm = h.equations[:, :3]
    turn = np.einsum("ij,ij->i", np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), nrm) < 0
    tri[turn] = tri[turn][:, ::-1]
    vol, com, inertia = _mass(p, tri)
    # triangles of one flat face, joined across their shared edges
    group = np.arange(len(tri))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    size = float(np.ptp(p, axis=0).max())
    i, j = np.repeat(np.arange(len(tri)), 3), h.neighbors.ravel()
    flat = np.einsum("ij,ij->i", nrm[i], nrm[j]) > 1.0 - 0.5 * FLAT**2
    i, j = i[flat], j[flat]
    flat = np.abs(np.einsum("ikj,ij->ik", p[tri[j]], nrm[i]) + h.equations[i, 3:]).max(1) < 1e-5 * size
    for a, b in zip(i[flat].tolist(), j[flat].tolist(), strict=True):
        group[root(a)] = root(b)
    faces: dict[int, list[int]] = {}
    for i in range(len(tri)):
        faces.setdefault(root(i), []).append(i)
    loops, planes = [], []
    for members in faces.values():
        for part in _loops(tri, members):
            loops.append(part)
            q = p[part]
            u = q[1:] - q[0]
            a, b = u[:-1], u[1:]
            n = np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                          a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1).sum(0)
            n = n / np.linalg.norm(n)
            planes.append([*n, float((p @ n).max())])
    owner: dict[tuple[int, int], int] = {}
    for f, lp in enumerate(loops):
        ids = lp.tolist()
        for pair in zip(ids, ids[1:] + ids[:1], strict=True):
            owner[pair] = f
    edges = [(a, b, f, owner[(b, a)]) for (a, b), f in owner.items() if a < b]
    planes = np.array(planes)
    planes[:, 3] -= planes[:, :3] @ com
    return Hull(p - com, planes, loops, np.array(edges, np.int32), vol, com, inertia)


def _loops(tri: np.ndarray, members: list[int]) -> list[np.ndarray]:
    """The outline of a flat patch of triangles (or the triangles themselves where it has too many corners)."""
    half = {(int(t[k]), int(t[(k + 1) % 3])) for t in tri[members] for k in range(3)}
    step = {a: b for a, b in half if (b, a) not in half}
    if len(members) > 1 and len(step) == sum((b, a) not in half for a, b in half) and len(step) <= MAX_LOOP:
        start = min(step)
        out = [start]
        while step[out[-1]] != start and len(out) <= len(step):
            out.append(step[out[-1]])
        if len(out) == len(step):
            return [np.array(out, np.int32)]
    return [np.array(tri[m], np.int32) for m in members]


def box(half) -> Hull:
    h = np.asarray(half, float)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h
    return convex_hull(corners)
