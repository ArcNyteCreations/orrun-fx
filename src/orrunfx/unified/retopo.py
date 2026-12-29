# SPDX-License-Identifier: GPL-3.0-or-later
"""Manual retopology on a field (Retopo mode, node Retopo): quads drawn on the surface, kept on it.

A retopo cage is plain JSON: ``verts`` [[x, y, z], ...] and ``faces`` [[i, j, k, l], ...] (quads; a triangle has
3). Every cook moves the vertices onto the field's surface (Newton steps along the gradient), so the cage follows
upstream changes. ``mirror`` (x, y or z) adds the mirrored half: vertices within ``tol`` of the plane are
shared, the copied faces' winding is reversed. ``radial`` copies turn that round an axis through the origin; where one
copy's border meets the next one's within ``weld``, the two are brought together and shared. Edits return a new cage: ``quad`` (four clicked points), ``extend``
(an edge pulled out into a new quad), ``move``, ``delete``, ``relax`` (Laplacian smoothing, re-projected) and
``merge`` (weld vertices closer than a distance). Exports: OBJ and glTF 2.0. docs/UV_RETOPO.md.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

MAX_VERTS = 200_000
AXES = {"x": 0, "y": 1, "z": 2}


def empty() -> dict:
    return {"verts": [], "faces": []}


def check(cage: dict) -> None:
    V, F = cage.get("verts", []), cage.get("faces", [])
    if len(V) > MAX_VERTS:
        raise ValueError(f"a retopo cage holds at most {MAX_VERTS} vertices")
    for f in F:
        if len(f) not in (3, 4) or any(not 0 <= int(i) < len(V) for i in f) or len(set(f)) != len(f):
            raise ValueError(f"face {f}: 3 or 4 different vertex indices below {len(V)}")


def project(field, V: np.ndarray, iters: int = 6) -> np.ndarray:
    V = np.asarray(V, np.float64).reshape(-1, 3)
    if not len(V):
        return V
    for _ in range(iters):
        g = field.gradient(V)
        gn = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
        V = V - (field.distance(V) / gn)[:, None] * (g / gn[:, None])
    return V


def _copy(cage):
    return {"verts": [list(map(float, v)) for v in cage["verts"]], "faces": [list(map(int, f)) for f in cage["faces"]]}


def quad(cage: dict, points, field=None, snap: float = 0.0) -> dict:
    """A new quad (or triangle) through clicked points; a point within ``snap`` of an existing vertex reuses it."""
    out = _copy(cage)
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if len(P) not in (3, 4):
        raise ValueError("a face needs 3 or 4 points")
    if field is not None:
        P = project(field, P)
    idx = []
    for p in P:
        V = np.asarray(out["verts"], np.float64).reshape(-1, 3)
        if snap > 0 and len(V):
            d = np.linalg.norm(V - p, axis=1)
            j = int(np.argmin(d))
            if d[j] < snap:
                idx.append(j)
                continue
        out["verts"].append([float(v) for v in p])
        idx.append(len(out["verts"]) - 1)
    if len(set(idx)) != len(idx):
        raise ValueError("two corners of the face are the same vertex")
    out["faces"].append(idx)
    return out


def extend(cage: dict, edge, points, field=None) -> dict:
    """Pull edge (i, j) out into a new quad whose far side is the two ``points`` (Ctrl-drag of an edge)."""
    i, j = (int(v) for v in edge)
    out = _copy(cage)
    P = np.asarray(points, np.float64).reshape(2, 3)
    if field is not None:
        P = project(field, P)
    a = len(out["verts"])
    out["verts"] += [[float(v) for v in P[0]], [float(v) for v in P[1]]]
    out["faces"].append([i, j, a + 1, a])
    return out


def move(cage: dict, index: int, co, field=None) -> dict:
    out = _copy(cage)
    p = np.asarray(co, np.float64).reshape(1, 3)
    if field is not None:
        p = project(field, p)
    out["verts"][int(index)] = [float(v) for v in p[0]]
    return out


def delete(cage: dict, faces) -> dict:
    """Remove faces (and the vertices no face uses any more)."""
    drop = {int(f) for f in faces}
    F = [f for k, f in enumerate(cage["faces"]) if k not in drop]
    used = sorted({i for f in F for i in f})
    remap = {o: n for n, o in enumerate(used)}
    return {"verts": [list(map(float, cage["verts"][o])) for o in used], "faces": [[remap[i] for i in f] for f in F]}


def relax(cage: dict, field=None, iters: int = 5, amount: float = 0.5) -> dict:
    """Even out the vertices (Laplacian, open borders held), keeping them on the surface."""
    V = np.asarray(cage["verts"], np.float64).reshape(-1, 3)
    if not len(V):
        return _copy(cage)
    nb: list[set] = [set() for _ in range(len(V))]
    for f in cage["faces"]:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            nb[a].add(b)
            nb[b].add(a)
    border = _border(cage["faces"])
    for _ in range(int(iters)):
        W = V.copy()
        for v in range(len(V)):
            if v in border or not nb[v]:
                continue
            W[v] = V[v] + amount * (V[list(nb[v])].mean(0) - V[v])
        V = project(field, W) if field is not None else W
    return {"verts": V.tolist(), "faces": [list(f) for f in cage["faces"]]}


def merge(cage: dict, distance: float) -> dict:
    V = np.asarray(cage["verts"], np.float64).reshape(-1, 3)
    remap = list(range(len(V)))
    for i in range(len(V)):
        if remap[i] != i:
            continue
        d = np.linalg.norm(V - V[i], axis=1)
        for j in np.flatnonzero(d < distance):
            if j > i and remap[j] == j:
                remap[j] = i
    F = []
    for f in cage["faces"]:
        g = []
        for i in f:
            if remap[i] not in g:
                g.append(remap[i])
        if len(g) >= 3:
            F.append(g)
    return delete({"verts": V.tolist(), "faces": F}, [])


def mirrored(V: np.ndarray, F: list, axis: str, tol: float) -> tuple[np.ndarray, list]:
    """The cage plus its mirror across the plane axis = 0: vertices on the plane shared, mirrored faces reversed."""
    if axis not in AXES:
        return V, F
    a = AXES[axis]
    on = np.abs(V[:, a]) < tol
    V = V.copy()
    V[on, a] = 0.0
    M = V.copy()
    M[:, a] *= -1
    remap = np.where(on, np.arange(len(V)), len(V) + np.cumsum(~on) - 1)
    V2 = np.concatenate([V, M[~on]])
    F2 = list(F) + [[int(remap[i]) for i in f][::-1] for f in F]
    return V2, F2


def turns(n: int, axis: str) -> list[np.ndarray]:
    """The rotations of n radial copies round an axis, the first one no turn at all."""
    a = AXES[axis]
    u, v = (a + 1) % 3, (a + 2) % 3
    out = []
    for k in range(max(int(n), 1)):
        c, s = np.cos(2 * np.pi * k / n), np.sin(2 * np.pi * k / n)
        R = np.eye(3)
        R[u, u], R[u, v], R[v, u], R[v, v] = c, -s, s, c
        out.append(R)
    return out


def repeated(V: np.ndarray, F: list, n: int, axis: str, weld: float) -> tuple[np.ndarray, list]:
    """The cage turned round ``axis`` n times. A vertex that lies within ``weld`` of the next copy's vertex is the
    same vertex as that one: both move to the middle, in every copy alike, so the seams close exactly."""
    if n < 2 or not len(V):
        return V, F
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    R = turns(n, axis)
    m = len(V)
    border = _border(F)
    pairs = []  # (i, j): vertex i is copy 1's vertex j
    if border:
        b = np.array(sorted(border))
        d, near = cKDTree(V[b] @ R[1].T).query(V[b])
        back = cKDTree(V[b]).query(V[b] @ R[1].T)[1]
        pairs = [(int(b[i]), int(b[near[i]])) for i in range(len(b)) if d[i] <= weld and back[near[i]] == i]
    # copy k of i is copy k + 1 of j: gather each set of vertices that are one
    root = np.arange(n * m)

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for k in range(n):
        for i, j in pairs:
            a, c = find(k * m + i), find(((k + 1) % n) * m + j)
            root[max(a, c)] = min(a, c)
    top = np.array([find(x) for x in range(n * m)])
    keep, label = np.unique(top, return_inverse=True)
    W = np.concatenate([V @ r.T for r in R])
    count = np.bincount(label)
    P = np.stack([np.bincount(label, W[:, c]) for c in range(3)], 1) / count[:, None]
    G = []
    for k in range(n):
        for f in F:
            g = list(dict.fromkeys(int(label[k * m + i]) for i in f))
            if len(g) >= 3:
                G.append(g)
    return P, G


def _border(F: list) -> set:
    count: dict = {}
    for f in F:
        for a, b in zip(f, [*f[1:], f[0]], strict=True):
            count[min(a, b), max(a, b)] = count.get((min(a, b), max(a, b)), 0) + 1
    return {v for e, c in count.items() if c == 1 for v in e}


def build(cage: dict, field=None, mirror: str = "none", tol: float = 1e-4, radial: int = 1, radial_axis: str = "z",
          weld: float | None = None) -> tuple[np.ndarray, list]:
    V = np.asarray(cage.get("verts", []), np.float64).reshape(-1, 3)
    if field is not None and len(V):
        V = project(field, V)
    V, F = mirrored(V, [list(f) for f in cage.get("faces", [])], mirror, tol)
    if radial > 1 and len(V):
        V, F = repeated(V, F, int(radial), radial_axis, 100.0 * tol if weld is None else weld)
        if field is not None:
            V = project(field, V)  # the seams' middles, back on the surface
    return V, F


# -- export -------------------------------------------------------------------------------------------------------
def write_obj(path, V: np.ndarray, F: list) -> Path:
    path = Path(path)
    lines = ["# Orrastra retopo cage"] + [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in V]
    lines += ["f " + " ".join(str(i + 1) for i in f) for f in F]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_gltf(path, V: np.ndarray, F: list) -> Path:
    """A glTF 2.0 file (embedded buffer) of the cage as triangles (quads split along their first diagonal)."""
    path = Path(path)
    tris = []
    for f in F:
        tris += [[f[0], f[1], f[2]]] + ([[f[0], f[2], f[3]]] if len(f) == 4 else [])
    pos = np.asarray(V, np.float32).reshape(-1, 3)
    idx = np.asarray(tris, np.uint32).reshape(-1)
    blob = pos.tobytes() + idx.tobytes()
    doc = {
        "asset": {"version": "2.0", "generator": "Orrastra retopo"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": path.stem, "rotation": [-0.7071067811865476, 0.0, 0.0, 0.7071067811865476]}],  # glTF is Y up
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": len(blob),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes, "target": 34962},
                        {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": idx.nbytes, "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
                       "min": pos.min(0).tolist() if len(pos) else [0, 0, 0],
                       "max": pos.max(0).tolist() if len(pos) else [0, 0, 0]},
                      {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
    }  # fmt: skip
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path
