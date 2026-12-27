# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware shapes: boxes, buckle frames a strap passes through, and modeled meshes.

A frame is a rectangular ring in its local xy plane with its opening along local z, ``bar`` wide;
with two slots a centre bar runs along x between them (a slide). Cloth meets it as its bars, boxes on one rigid body;
``frame_mesh`` is its surface, for pictures.

A mesh piece is read from an OBJ, USD or glTF/GLB file, or given inline, and must be a closed surface: every
edge shared by exactly two triangles that run opposite ways along it. Its winding is turned outward if
it was authored inside out.
"""

from __future__ import annotations

import itertools
import os
from functools import lru_cache

import numpy as np

from ..scene.scene import AnimatedBox, Hardware, Keyframe

SHAPES = ("box", "frame", "mesh")
MESH_SUFFIXES = (".obj", ".usd", ".usda", ".usdc", ".usdz", ".gltf", ".glb")


def _read_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(c) for c in parts[1:4]])
            elif parts[0] == "f":
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)  # OBJ counts from 1; negative counts back
                faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))  # fan
    return np.array(verts, float).reshape(-1, 3), np.array(faces, np.int64).reshape(-1, 3)


def _read_usd(path: str, prim: str) -> tuple[np.ndarray, np.ndarray]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError(f"cannot open {path}")
    if prim:
        p = stage.GetPrimAtPath(prim)
        if not p.IsValid() or not p.IsA(UsdGeom.Mesh):
            raise ValueError(f"{path} has no mesh at {prim}")
    else:
        p = next((q for q in stage.Traverse() if q.IsA(UsdGeom.Mesh)), None)
        if p is None:
            raise ValueError(f"{path} holds no mesh")
    mesh = UsdGeom.Mesh(p)
    t = Usd.TimeCode.Default()
    pts = np.array(mesh.GetPointsAttr().Get(t), float).reshape(-1, 3)
    counts = list(mesh.GetFaceVertexCountsAttr().Get(t))
    index = list(mesh.GetFaceVertexIndicesAttr().Get(t))
    m = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(t), float)  # row vectors: p @ m
    pts = pts @ m[:3, :3] + m[3, :3]
    pts *= UsdGeom.GetStageMetersPerUnit(stage)
    faces, k = [], 0
    for c in counts:
        faces.extend([index[k], index[k + j], index[k + j + 1]] for j in range(1, c - 1))
        k += c
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        faces = [[a, c, b] for a, b, c in faces]
    return pts, np.array(faces, np.int64).reshape(-1, 3)


def _check_source(source: str) -> str:
    ext = os.path.splitext(source)[1].lower()
    if ext not in MESH_SUFFIXES:
        raise ValueError(f"{source}: read OBJ, USD or glTF files ({', '.join(MESH_SUFFIXES)})")
    if not os.path.isfile(source):
        raise ValueError(f"{source}: no such file")
    return ext


def _gltf_parts(path: str) -> tuple[dict, list[bytes]]:
    """A glTF file's JSON and its buffers (.glb, or .gltf with .bin files or data: URIs beside it)."""
    import base64
    import json
    import struct

    raw = open(path, "rb").read()
    blob = b""
    if raw[:4] == b"glTF":
        if len(raw) < 20:
            raise ValueError(f"{path}: truncated glTF binary")
        doc, at = None, 12
        while at + 8 <= len(raw):
            size, kind = struct.unpack_from("<II", raw, at)
            chunk = raw[at + 8 : at + 8 + size]
            if kind == 0x4E4F534A:  # JSON
                doc = json.loads(chunk.decode("utf-8"))
            elif kind == 0x004E4942:  # BIN
                blob = chunk
            at += 8 + size
        if doc is None:
            raise ValueError(f"{path}: glTF binary without its JSON")
    else:
        doc = json.loads(raw.decode("utf-8"))
    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(blob)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote

            file = os.path.join(os.path.dirname(path), unquote(uri))
            if not os.path.isfile(file):
                raise ValueError(f"{path}: its buffer {uri} is missing")
            buffers.append(open(file, "rb").read())
    return doc, buffers


_GLTF_TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GLTF_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def _gltf_accessor(doc: dict, buffers: list[bytes], i: int) -> np.ndarray:
    a = doc["accessors"][i]
    if "sparse" in a or "bufferView" not in a:
        raise ValueError("glTF: sparse or empty accessors are not read; export the mesh plainly")
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype(_GLTF_TYPES[a["componentType"]])
    width = _GLTF_WIDTH[a["type"]]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    data = buffers[view["buffer"]]
    rows = [np.frombuffer(data, dtype, width, start + k * stride) for k in range(a["count"])]
    return np.array(rows).reshape(a["count"], width)


def _gltf_matrix(node: dict) -> np.ndarray:
    """A node's local transform (column vectors, 4x4)."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T  # stored column by column
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(node.get("scale", (1.0, 1.0, 1.0)), float)
    m[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return m


def _read_gltf(path: str, prim: str) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a glTF scene in metres, each mesh placed by its node's transform, turned Z up.

    glTF is Y up by definition; Orrastra is Z up, so the scene is turned a quarter about X ((x, y, z) to
    (x, -z, y)).

    ``prim`` names one node or mesh; empty takes every mesh in the scene.
    """
    doc, buffers = _gltf_parts(path)
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    roots = scenes[doc.get("scene", 0)]["nodes"] if scenes else range(len(nodes))
    verts, faces, found = [], [], False

    def visit(i: int, parent: np.ndarray, wanted: bool) -> None:
        nonlocal found
        node = nodes[i]
        m = parent @ _gltf_matrix(node)
        mesh = node.get("mesh")
        here = wanted or not prim or node.get("name") == prim or (
            mesh is not None and doc["meshes"][mesh].get("name") == prim)  # fmt: skip
        if mesh is not None and here:
            found = True
            for p in doc["meshes"][mesh]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue  # points and lines carry no surface
                pos = _gltf_accessor(doc, buffers, p["attributes"]["POSITION"]).astype(float)
                idx = (_gltf_accessor(doc, buffers, p["indices"]).ravel().astype(np.int64)
                       if "indices" in p else np.arange(len(pos)))  # fmt: skip
                base = sum(len(v) for v in verts)
                verts.append(pos @ m[:3, :3].T + m[:3, 3])
                faces.append(idx.reshape(-1, 3) + base)
        for c in node.get("children", []):
            visit(c, m, here and bool(prim))

    for r in roots:
        visit(r, np.eye(4), False)
    if not found:
        raise ValueError(f"{path} has no mesh named {prim!r}" if prim else f"{path} holds no mesh")
    if not faces:
        raise ValueError(f"{path}: its meshes have no triangles")
    v = np.concatenate(verts)
    return np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]), np.concatenate(faces)


def read_mesh(source: str, prim: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a mesh file (OBJ, USD or glTF); polygons are split into fans.

    ``prim`` picks one mesh: a USD prim path, or a glTF node or mesh name.
    """
    ext = _check_source(source)
    if ext == ".obj":
        return _read_obj(source)
    if ext in (".gltf", ".glb"):
        return _read_gltf(source, prim)
    return _read_usd(source, prim)


def closed_surface(verts, tris, name: str = "mesh") -> tuple[np.ndarray, np.ndarray]:
    """The surface with unused points dropped and its winding outward; ValueError unless it is closed.

    Points at the same place are merged first (files often split them along texture seams).
    """
    v = np.asarray(verts, float).reshape(-1, 3)
    f = np.asarray(tris, np.int64).reshape(-1, 3)
    if len(f) < 4 or len(v) < 4:
        raise ValueError(f"{name}: a closed surface needs at least 4 points and 4 triangles")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"{name}: a triangle names a point that does not exist")
    if not np.isfinite(v).all():
        raise ValueError(f"{name}: points must be finite")
    tol = 1e-9 * max(float(np.ptp(v, axis=0).max()), 1e-12)
    _, first, weld = np.unique(np.round(v / tol), axis=0, return_index=True, return_inverse=True)
    f = weld.ravel()[f]
    v = v[first]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    if (area <= tol * tol).any():
        raise ValueError(f"{name}: {(area <= tol * tol).sum()} triangles have no area")
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und, count = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    if (count != 2).any():
        open_edges, shared = int((count == 1).sum()), int((count > 2).sum())
        raise ValueError(
            f"{name}: the surface is not closed ({open_edges} open edges, {shared} edges shared by more than two "
            "triangles); fill the holes so the piece has a volume"
        )
    if len(np.unique(directed, axis=0)) != len(directed):
        raise ValueError(f"{name}: triangles are not wound consistently (flip the inverted ones)")
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]
    if _signed_volume(v, f) < 0:
        f = f[:, ::-1].copy()
    return v, f


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


@lru_cache(maxsize=32)
def _file_surface(source: str, prim: str, mtime: float) -> tuple[np.ndarray, np.ndarray]:
    return read_mesh(source, prim)


def mesh_surface(h: Hardware) -> tuple[np.ndarray, np.ndarray]:
    """A mesh piece's closed outward surface (points in metres, in its own coordinates; triangles)."""
    if h.source:
        try:
            _check_source(h.source)
            v, f = _file_surface(os.path.abspath(h.source), h.prim, os.path.getmtime(h.source))
        except (OSError, ValueError) as e:
            raise ValueError(f"hardware {h.name!r}: {e}") from None
    elif h.points and h.triangles:
        v, f = np.array(h.points, float), np.array(h.triangles, np.int64)
    else:
        raise ValueError(f"hardware {h.name!r}: a mesh piece needs a source file, or points and triangles")
    v, f = closed_surface(v * float(h.scale), f, f"hardware {h.name!r}")
    if not np.ptp(v, axis=0).min() > 0:
        raise ValueError(f"hardware {h.name!r}: the mesh is flat")
    return v, f


def mesh_bounds(h: Hardware) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half extents of a mesh piece's bounding box, in its own coordinates."""
    v, _ = mesh_surface(h)
    lo, hi = v.min(axis=0), v.max(axis=0)
    return (lo + hi) / 2, (hi - lo) / 2


def check(h: Hardware) -> None:
    """Raise ValueError if a hardware piece's shape cannot be built."""
    if h.shape not in SHAPES:
        raise ValueError(f"hardware {h.name!r}: unknown shape {h.shape!r}; choose from {list(SHAPES)}")
    if h.scale <= 0:
        raise ValueError(f"hardware {h.name!r}: scale must be positive")
    if h.shape == "mesh":
        if h.prong:
            raise ValueError(f"hardware {h.name!r}: only a frame has a prong")
        if h.source and (h.render_points or h.render_triangles):
            raise ValueError(f"hardware {h.name!r}: a render mesh goes with an inline mesh piece (points and "
                             "triangles), not a source file")
        mesh_surface(h)
    elif h.source or h.points or h.triangles:
        raise ValueError(f"hardware {h.name!r}: a source or points make a mesh piece; set shape 'mesh'")
    elif any(e <= 0 for e in h.half_extents):
        raise ValueError(f"hardware {h.name!r}: half extents must be positive")
    if h.shape == "frame":
        hx, hy, _ = h.half_extents
        if h.slots not in (1, 2):
            raise ValueError(f"hardware {h.name!r}: a buckle frame has one or two slots")
        bars_y = 2 if h.slots == 1 else 3
        if not (0 < h.bar < hx and bars_y * h.bar < 2 * hy):
            raise ValueError(f"hardware {h.name!r}: the frame's bars leave no opening")
        if h.prong and (h.slots != 1 or not 0 < h.prong < 2 * (hx - h.bar)):
            raise ValueError(f"hardware {h.name!r}: a prong goes across a one-slot frame and must leave room beside it")
    elif h.prong:
        raise ValueError(f"hardware {h.name!r}: only a frame has a prong")
    if h.keys and not h.fixed:
        raise ValueError(f"hardware {h.name!r}: keys move a fixed piece; free pieces move with the cloth")
    _check_render(h)


def _check_render(h: Hardware) -> None:
    """The render mesh and per-face looks (Hardware.looks, face_look, render_points, render_triangles)."""
    rp, rt = h.render_points, h.render_triangles
    if bool(rp) != bool(rt):
        raise ValueError(f"hardware {h.name!r}: render_points and render_triangles go together")
    if rp and (h.shape != "mesh" or h.source):
        raise ValueError(f"hardware {h.name!r}: a render mesh goes with an inline mesh piece (points and triangles), "
                         "not a source file")
    n_faces = len(h.triangles) if h.shape == "mesh" and not h.source else 0
    if rp:
        v, t = np.asarray(rp, float), np.asarray(rt, np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError(f"hardware {h.name!r}: render_points are x y z and render_triangles three indices each")
        if t.min() < 0 or t.max() >= len(v):
            raise ValueError(f"hardware {h.name!r}: render_triangles point past render_points")
        # same frame and origin as the collision copy: their bounds must agree to a quarter of the piece's size
        c = np.asarray(h.points, float)
        size = float(np.ptp(c, axis=0).max())
        if np.abs(v.min(axis=0) - c.min(axis=0)).max() > 0.25 * size or \
                np.abs(v.max(axis=0) - c.max(axis=0)).max() > 0.25 * size:
            raise ValueError(f"hardware {h.name!r}: the render mesh is not where the collision mesh is (same origin and "
                             "frame needed)")
        n_faces = len(t)
    if h.face_look:
        if not h.looks:
            raise ValueError(f"hardware {h.name!r}: face_look needs looks")
        if len(h.face_look) != n_faces:
            raise ValueError(f"hardware {h.name!r}: face_look needs one entry per {'render ' if rp else ''}triangle "
                             f"({n_faces}), not {len(h.face_look)}")
        f = np.asarray(h.face_look, np.int64)
        if f.min() < 0 or f.max() >= len(h.looks):
            raise ValueError(f"hardware {h.name!r}: face_look points past looks")
    elif len(h.looks) > 1:
        raise ValueError(f"hardware {h.name!r}: several looks need face_look to say which face takes which")


def opening(h: Hardware) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Each slot of a frame as ((x min, x max), (y min, y max)) in the frame's local coordinates."""
    hx, hy, _ = h.half_extents
    xr = (-hx + h.bar, hx - h.bar)
    if h.slots == 1 and h.prong:
        yr = (-hy + h.bar, hy - h.bar)
        return [((xr[0], -h.prong / 2), yr), ((h.prong / 2, xr[1]), yr)]
    if h.slots == 1:
        return [(xr, (-hy + h.bar, hy - h.bar))]
    return [(xr, (-hy + h.bar, -h.bar / 2)), (xr, (h.bar / 2, hy - h.bar))]


def nearest_on_piece(h: Hardware, p: np.ndarray) -> np.ndarray:
    """The point of the piece's surface nearest to ``p`` (both in its local coordinates)."""
    if h.shape == "mesh":
        from .walkers import nearest_on_triangles

        v, f = mesh_surface(h)
        k, w = nearest_on_triangles(p, v[f])
        return w @ v[f[k]]
    near = []
    for c, half in hardware_boxes(h):
        q = np.clip(p - c, -np.asarray(half), half)
        if np.array_equal(q, p - c):  # inside: out through the nearest side
            k = int(np.argmin(np.asarray(half) - np.abs(q)))
            q[k] = np.copysign(half[k], q[k])
        near.append(q + c)
    return min(near, key=lambda x: float(np.linalg.norm(x - p)))


def hardware_boxes(h: Hardware) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The piece as boxes (centre, half extents) in its local coordinates (a mesh piece: its bounds)."""
    check(h)
    if h.shape == "mesh":
        c, he = mesh_bounds(h)
        return [(tuple(map(float, c)), tuple(map(float, he)))]
    hx, hy, hz = h.half_extents
    if h.shape == "box":
        return [((0.0, 0.0, 0.0), (hx, hy, hz))]
    b = h.bar
    boxes = [
        ((-hx + b / 2, 0.0, 0.0), (b / 2, hy, hz)),  # sides along y
        ((hx - b / 2, 0.0, 0.0), (b / 2, hy, hz)),
        ((0.0, -hy + b / 2, 0.0), (hx - b, b / 2, hz)),  # ends along x, between the sides
        ((0.0, hy - b / 2, 0.0), (hx - b, b / 2, hz)),
    ]
    if h.slots == 2:
        boxes.append(((0.0, 0.0, 0.0), (hx - b, b / 2, hz)))
    if h.prong:
        boxes.append(((0.0, 0.0, 0.0), (h.prong / 2, hy - b, hz)))  # the tongue, between the end bars
    return boxes


def contact_boxes(h: Hardware) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """``hardware_boxes`` as cloth meets them: bars that end at another bar run on through it. Ending at its face, a bar
    has a face there that no cloth can reach, yet the nearest way out for cloth pressed into the joint: it was pushed along
    the prong instead of off it, and a belt's hole slid through."""
    boxes = hardware_boxes(h)
    if h.shape != "frame":
        return boxes
    hx, hy, hz = h.half_extents
    run = [(c, (hx, half[1], hz)) for c, half in boxes[2:]]  # the ends and a slide's centre bar, through the sides
    if h.prong:
        run[-1] = (boxes[-1][0], (h.prong / 2, hy, hz))
    return boxes[:2] + run


def volume(h: Hardware) -> float:
    """The piece's solid volume [m^3]."""
    if h.shape == "mesh":
        check(h)
        return _signed_volume(*mesh_surface(h))
    return float(sum(8.0 * he[0] * he[1] * he[2] for _, he in hardware_boxes(h)))


_BOX_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
# six tetrahedra sharing the (-,-,-) to (+,+,+) diagonal (corner index = 4x + 2y + z)
_BOX_TETS = np.array([[0, 4, 6, 7], [0, 4, 5, 7], [0, 2, 6, 7], [0, 2, 3, 7], [0, 1, 5, 7], [0, 1, 3, 7]])
_BOX_FACES = np.array(
    [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],  # x- and x+
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],  # y- and y+
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],  # z- and z+
    ]
)  # fmt: skip


def box_mesh(half_extents) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and outward surface triangles of a box centred at the origin."""
    v = _BOX_CORNERS * np.asarray(half_extents, float)
    return v, _BOX_FACES.copy()


def frame_mesh(half_extents, bar: float, slots: int = 1, prong: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and outward surface triangles of a buckle frame centred at the origin.

    The frame is a rectangular ring in the xy plane, ``bar`` wide, as deep as ``2 * half_extents[2]``
    along z, the way a strap passes through it. With two slots a centre bar runs along x between them
    (a slide or tri-glide). ``prong`` > 0 adds a bar that wide along y across the middle of a one-slot
    frame: the tongue of a belt buckle, which goes through a hole in the strap.
    Built from boxes on one grid, split the same way, so neighbours share faces.
    """
    hx, hy, hz = map(float, half_extents)
    if slots not in (1, 2):
        raise ValueError("a buckle frame has one or two slots")
    if not (0 < bar < hx and (2 if slots == 1 else 3) * bar < 2 * hy):
        raise ValueError("buckle frame: the bars leave no opening")
    if prong and (slots != 1 or not 0 < prong < 2 * (hx - bar)):
        raise ValueError("buckle frame: a prong goes across a one-slot frame and must leave room beside it")
    xs = [-hx, -hx + bar, *((-prong / 2, prong / 2) if prong else ()), hx - bar, hx]
    ys = [-hy, -hy + bar, hy - bar, hy] if slots == 1 else [-hy, -hy + bar, -bar / 2, bar / 2, hy - bar, hy]
    zs = [-hz, hz]
    open_rows = {1} if slots == 1 else {1, 3}  # cells inside the frame
    open_cols = {1, 3} if prong else {1}  # the prong's column stays solid
    index: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    tets = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if i in open_cols and j in open_rows:
                continue
            ids = []
            for c in _BOX_CORNERS.astype(int):  # corner order 4x + 2y + z, as in _BOX_TETS
                key = (i + (c[0] > 0), j + (c[1] > 0), int(c[2] > 0))
                if key not in index:
                    index[key] = len(verts)
                    verts.append((xs[key[0]], ys[key[1]], zs[key[2]]))
                ids.append(index[key])
            tets += [[ids[k] for k in t] for t in _BOX_TETS]
    v, t = np.array(verts), np.array(tets)
    count: dict[tuple, list] = {}
    for tet in t:
        for k in range(4):
            face = [tet[m] for m in range(4) if m != k]
            count.setdefault(tuple(sorted(face)), []).append((face, tet[k]))
    faces = []
    for entries in count.values():
        if len(entries) != 1:
            continue
        (a, b, c), opp = entries[0]
        n = np.cross(v[b] - v[a], v[c] - v[a])
        faces.append([a, b, c] if np.dot(n, v[opp] - v[a]) < 0 else [a, c, b])
    return v, np.array(faces)


def hardware_mesh(h: Hardware) -> tuple[np.ndarray, np.ndarray]:
    """A piece's closed surface in its own frame."""
    check(h)
    if h.shape == "frame":
        return frame_mesh(h.half_extents, h.bar, h.slots, h.prong)
    return mesh_surface(h) if h.shape == "mesh" else box_mesh(h.half_extents)


def hardware_path(h: Hardware) -> AnimatedBox | None:
    """A fixed piece with keys, as the keyframed box it moves like (held at its own pose until the first key)."""
    if not (h.fixed and h.keys):
        return None
    keys = sorted(h.keys, key=lambda k: k.time)
    if keys[0].time > 0:
        keys = [Keyframe(0.0, tuple(h.position), tuple(h.rotation)), *keys]
    half = h.half_extents
    if h.shape == "mesh":
        half = tuple(map(float, mesh_bounds(h)[1]))
    return AnimatedBox(h.name, half, keys)
