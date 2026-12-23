# SPDX-License-Identifier: GPL-3.0-or-later
"""The test scene every format is checked with, and how two docs are compared."""

from __future__ import annotations

import numpy as np

from orrunfx.interchange import model as M


def turn(axis: int, deg) -> np.ndarray:
    """4x4 turn(s) about x, y or z."""
    a = np.radians(np.asarray(deg, float))
    m = np.zeros((*a.shape, 4, 4))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m[..., axis, axis] = m[..., 3, 3] = 1
    m[..., i, i] = m[..., j, j] = np.cos(a)
    m[..., j, i], m[..., i, j] = np.sin(a), -np.sin(a)
    return m


def shift(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = np.zeros((*p.shape[:-1], 4, 4))
    m[...] = np.eye(4)
    m[..., :3, 3] = p
    return m


def box(size=(1.0, 1.0, 1.0), at=(0, 0, 0)) -> M.Mesh:
    """Six quads with their own UVs and flat normals; two materials."""
    p = (np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) - 0.5) * size + at
    f = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = (np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)[None] * 0.3 + np.arange(6)[:, None, None] * 0.1).reshape(-1, 2)
    return M.Mesh(p, np.full(6, 4), f.ravel(), uv, np.repeat(n, 4, 0), np.array([0, 0, 0, 1, 1, 1]))


def make(frames: int = 5) -> M.Doc:
    t = np.arange(frames, dtype=float)
    d = M.Doc(frames=t + 1, fps=24.0)
    d.materials = [M.Material("red paint", (0.8, 0.1, 0.05), 0.0, 0.4), M.Material("steel", (0.6, 0.6, 0.65), 1.0, 0.25)]
    rig = d.add(M.Node("carrier", -1, shift(np.stack([0.2 * t, 0 * t, 1 + 0 * t], 1)) @ turn(2, 15 * t)))
    d.add(M.Node("crate", rig, shift([0.5, 0.25, 0.1]) @ turn(0, 30.0) @ np.diag([1, 2, 0.5, 1.0]), box((0.4, 0.3, 0.2))))
    g = np.stack(np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 5), indexing="ij"), -1).reshape(-1, 2)
    z = 0.1 * np.sin(3 * g[None, :, 0] + 0.7 * t[:, None])
    pts = np.concatenate([np.repeat(g[None], frames, 0), z[..., None]], -1)
    quads = [[5 * i + j, 5 * i + 5 + j, 5 * i + 6 + j, 5 * i + 1 + j] for i in range(3) for j in range(4)]
    d.add(M.Node("flag", -1, shift([-2, 0, 0.5]), M.Mesh(pts, np.full(12, 4), np.array(quads).ravel())))
    # an arm of three joints, each 0.5 m up the last, bending as it goes
    bind = shift(np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1.0]]))
    local = np.stack([shift(np.stack([0 * t, 0.1 * t, 0 * t], 1)) @ turn(2, 5 * t),
                      shift([0, 0, 0.5]) @ turn(1, 10 * t), shift([0, 0, 0.5]) @ turn(0, -12 * t)], 1)
    sk = d.add(M.Node("arm_rig", -1, shift([3.0, 1, 0]), M.Skeleton(["shoulder", "elbow", "hand"], np.array([-1, 0, 1]),
                                                                    bind, local)))
    rings = np.array([[0.1 * np.cos(a), 0.1 * np.sin(a), z] for z in np.linspace(0, 1.2, 7)
                      for a in np.arange(6) * np.pi / 3])
    sides = [[6 * r + k, 6 * r + (k + 1) % 6, 6 * r + 6 + (k + 1) % 6, 6 * r + 6 + k] for r in range(6) for k in range(6)]
    h = np.clip(rings[:, 2] / 0.5, 0, 2)
    lo = np.minimum(h.astype(int), 1)
    w = np.stack([1 - (h - lo), h - lo], 1)
    d.add(M.Node("arm", -1, np.eye(4), M.Mesh(rings, np.full(36, 4), np.array(sides).ravel(),
                                             skin=M.Skin(sk, np.stack([lo, lo + 1], 1), w, np.eye(4)))))
    cam = shift(np.stack([0 * t, -6 + 0.1 * t, 1.5 + 0 * t], 1)) @ turn(0, 85.0)
    d.add(M.Node("shot_cam", -1, cam, M.Camera(focal=np.linspace(35, 50, frames), width=36.0, height=20.25)))
    return d


def by_name(d: M.Doc, name: str) -> int:
    hit = [i for i, n in enumerate(d.nodes) if n.name == name]
    assert hit, f"no {name!r} among {[n.name for n in d.nodes]}"
    return next((i for i in hit if d.nodes[i].data is not None), hit[0])


def corners(d: M.Doc, name: str) -> np.ndarray:
    """A mesh as triangle corners in the scene, (F, T * 3, 3): the same whatever a format did to shared points."""
    i = by_name(d, name)
    m = d.nodes[i].data
    c, _ = M.triangles(m.counts, m.indices)
    p = d.world_points(i)
    p = np.broadcast_to(p, (len(d.frames), *p.shape[-2:]))
    return p[:, np.asarray(m.indices)[c.ravel()]]


def sorted_corners(d: M.Doc, name: str) -> np.ndarray:
    """``corners`` in an order that does not depend on how a format ordered its triangles."""
    p = corners(d, name)
    tri = p.reshape(len(p), -1, 9)
    mid = tri.reshape(*tri.shape[:2], 3, 3).mean(2)
    order = np.lexsort(np.round(mid[0], 5).T)
    out = tri[:, order].reshape(len(p), -1, 3, 3)
    start = np.array([min(range(3), key=lambda k: tuple(np.round(t[k], 5))) for t in out[0]])
    roll = (start[:, None] + np.arange(3)) % 3
    return np.take_along_axis(out, roll[None, :, :, None], 2)
