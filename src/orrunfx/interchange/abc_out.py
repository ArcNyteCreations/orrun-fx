# SPDX-License-Identifier: GPL-3.0-or-later
"""A :class:`~orrunfx.interchange.model.Doc` as an Alembic (.abc) file, in the Ogawa layout every current tool reads.

An Ogawa file is a tree of groups (lists of offsets) and data blocks. On it Alembic builds objects, each with
properties, each with samples. Alembic's own library has no Python package from its authors, so this writes the parts a
scene needs. Alembic is Y up, has no units (metres here) and keeps what moves as plain samples: no skeletons, no
materials beyond the names of face groups.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from hashlib import blake2b
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .files import whole
from .model import (Y_UP_TO_Z_UP, Camera, Curves, Doc, InterchangeError, Mesh, MeshFrames, Points, Skeleton, still,
                    unique_names)

DATA = 1 << 63  # marks an offset as a data block's
VERSION = 10803  # the Alembic release this layout is from
ACYCLIC = 1.7976931348623157e308 / 32  # "times are listed one by one"
PODS = {np.dtype(np.bool_): 0, np.dtype(np.uint8): 1, np.dtype(np.int32): 6, np.dtype(np.uint64): 7,
        np.dtype(np.float32): 10, np.dtype(np.float64): 11}


def _param(scope: str, kind: str, extent: int, pod: str = "float32_t") -> str:
    said = f"interpretation={kind};" if kind else ""
    return f"arrayExtent=1;geoScope={scope};{said}isGeomParam=true;podExtent={extent};podName={pod}"


# a property compound carries its schema; the object that holds it says the schema and where to find it
GEOM = "schema=AbcGeom_{0}_v{1};schemaBaseType=AbcGeom_GeomBase_v1"
XFORM = "schema=AbcGeom_Xform_v3"
CAMERA = "schema=AbcGeom_Camera_v1"


def _titled(meta: str, kind: str, at: str = ".geom") -> str:
    return f"{meta};schemaObjTitle=AbcGeom_{kind}:{at}"


class _File:
    """The blocks of an Ogawa file, written one after another; a block seen before is pointed to, not repeated."""

    def __init__(self, f: BinaryIO):
        self.f, self.at = f, 16
        self.seen: dict[bytes, int] = {}
        self.meta = [""]
        f.write(bytes(16))

    def _put(self, *parts: bytes) -> int:
        at = self.at
        for p in parts:
            self.f.write(p)
            self.at += len(p)
        return at

    def data(self, raw: bytes) -> int:
        return DATA | self._put(struct.pack("<Q", len(raw)), raw) if raw else DATA

    def sample(self, a: np.ndarray) -> int:
        """A property's value, after the 16 bytes that identify it."""
        raw = np.ascontiguousarray(a).tobytes()
        if not raw:
            return DATA
        key = blake2b(raw, digest_size=16, person=a.dtype.str.encode()).digest()
        if key not in self.seen:
            self.seen[key] = DATA | self._put(struct.pack("<Q", len(raw) + 16), key, raw)
        return self.seen[key]

    def group(self, inside: list[int]) -> int:
        return self._put(struct.pack(f"<Q{len(inside)}Q", len(inside), *inside)) if inside else 0

    def meta_index(self, text: str) -> int:
        if text not in self.meta:
            if len(self.meta) >= 254 or len(text) > 255:
                raise InterchangeError("too many kinds of Alembic property")  # the few kinds here never get there
            self.meta.append(text)
        return self.meta.index(text)


class _Props:
    """One compound property: its members' headers and blocks."""

    def __init__(self, f: _File):
        self.f, self.head, self.inside = f, bytearray(), []

    def compound(self, name: str, p: _Props, meta: str = "") -> None:
        raw = name.encode()
        self.head += struct.pack("<II", 2 << 2 | self.f.meta_index(meta) << 20, len(raw)) + raw
        self.inside.append(p.close())

    def scalar(self, name: str, a, dtype, extent: int = 1, meta: str = "") -> None:
        """``a``: one value (extent,), or one a frame (F, extent)."""
        a = np.asarray(a, dtype).reshape(-1, extent)
        self._samples(name, a, 1, extent, meta, np.dtype(dtype), len(a))

    def array(self, name: str, parts, dtype, extent: int = 1, meta: str = "", moving: bool = False) -> None:
        """``parts``: one array, or with ``moving`` one a frame, each (N, extent)."""
        parts = parts if moving else [parts]
        self._samples(name, (np.asarray(p, dtype) for p in parts), 2, extent, meta, np.dtype(dtype), len(parts))

    def _samples(self, name: str, parts: Iterable[np.ndarray], kind: int, extent: int, meta: str, dtype: np.dtype,
                 n: int) -> None:
        at = [self.f.sample(p) for p in parts]
        same = all(x == at[0] for x in at)
        info = kind | 2 << 2 | PODS[dtype] << 4 | extent << 12 | self.f.meta_index(meta) << 20 | (0x400 if kind == 1 else 0)
        moves = n > 1
        info |= (0x100 if moves else 0) | (0x800 if same else 0)
        raw = name.encode()
        self.head += struct.pack("<II", info, n) + (struct.pack("<I", 1) if moves else b"") + struct.pack("<I", len(raw)) + raw
        at = at[:1] if same else at
        self.inside.append(self.f.group(at if kind == 1 else [x for a in at for x in (a, DATA)]))

    def close(self) -> int:
        return self.f.group([*self.inside, self.f.data(bytes(self.head))]) if self.head else 0


class _Object:
    def __init__(self, f: _File, name: str, meta: str):
        self.f, self.name, self.meta = f, name, meta
        self.props = _Props(f)
        self.children: list[tuple[str, str, int]] = []

    def close(self) -> int:
        head = b"".join(struct.pack("<I", len(n.encode())) + n.encode() + bytes([self.f.meta_index(m)])
                        for n, m, _ in self.children)
        both = blake2b(self.props.head + head + self.name.encode()).digest()[:32]
        return self.f.group([self.props.close(), *(at for _, _, at in self.children), self.f.data(head + both)])

    def add(self, child: _Object) -> None:
        self.children.append((child.name, child.meta, child.close()))


def write(doc: Doc, path: str | Path) -> list[str]:
    """Write ``doc`` as an .abc. Returns what Alembic could not hold."""
    with whole(Path(path)) as f:
        w = _Writer(doc.in_basis(Y_UP_TO_Z_UP.T), _File(f))
        w.write()
        f.seek(0)
        f.write(b"Ogawa\xff\x00\x01" + struct.pack("<Q", w.root))
    return w.notes


class _Writer:
    def __init__(self, d: Doc, f: _File):
        self.d, self.f = d, f
        self.notes: list[str] = []
        self.many = len(d.frames)
        self.children: dict[int, list[int]] = {}
        for i, n in enumerate(d.nodes):
            self.children.setdefault(n.parent, []).append(i)

    def write(self) -> None:
        d, f = self.d, self.f
        top = _Object(f, "", "")
        apart = [i for i, n in enumerate(d.nodes) if isinstance(n.data, Mesh) and n.data.skin is not None]
        roots = [i for i in self.children.get(-1, []) if i not in apart or i in self.children]
        names = unique_names([d.nodes[i].name for i in [*apart, *roots]])
        for i, name in zip(apart, names, strict=False):  # a skinned mesh: its points where the bones put them
            pts = d.world_points(i)
            top.add(self._xform(name, np.eye(4), Mesh(pts, d.nodes[i].data.counts, d.nodes[i].data.indices, d.nodes[i].data.uv,
                                                     material=d.nodes[i].data.material), []))
        for i, name in zip(roots, names[len(apart):], strict=True):
            top.add(self._node(i, name))
        if any(isinstance(n.data, Skeleton) for n in d.nodes):
            self.notes.append("Alembic holds no skeletons; what they move is written as moving points")
        if any(m.images for m in d.materials):
            self.notes.append("Alembic holds no textures or material settings, only which faces share a material")
        root = top.close()
        t = np.asarray(d.frames, float) / d.fps
        times = struct.pack("<IdId", 1, 1.0, 1, 0.0)
        if self.many > 1:
            even = np.allclose(np.diff(d.frames), 1.0)
            times += (struct.pack("<IdId", self.many, 1 / d.fps, 1, t[0]) if even
                      else struct.pack(f"<IdI{len(t)}d", self.many, ACYCLIC, len(t), *t))
        about = f"FramesPerTimeUnit={d.fps:f};_ai_AlembicVersion=Alembic 1.8.3;_ai_Application=Orrun FX"
        kinds = b"".join(bytes([len(m)]) + m.encode() for m in f.meta[1:])
        self.root = f.group([f.data(struct.pack("<I", 0)), f.data(struct.pack("<I", VERSION)), root,
                             f.data(about.encode()), f.data(times), f.data(kinds)])

    def _node(self, i: int, name: str) -> _Object:
        n = self.d.nodes[i]
        data = None if isinstance(n.data, Mesh) and n.data.skin is not None else n.data
        below = [k for k in self.children.get(i, []) if not self._apart(k)]
        names = unique_names([f"{name}Shape", *(self.d.nodes[k].name for k in below)])[1:]
        return self._xform(name, np.asarray(n.matrix, float), data,
                           [self._node(k, m) for k, m in zip(below, names, strict=True)])

    def _apart(self, k: int) -> bool:
        data = self.d.nodes[k].data
        return isinstance(data, Mesh) and data.skin is not None and k not in self.children

    def _xform(self, name: str, m: np.ndarray, data, below: list[_Object]) -> _Object:
        o = _Object(self.f, name, _titled(XFORM, "Xform_v3", ".xform"))
        x = _Props(self.f)
        rows = np.swapaxes(m, -1, -2).reshape(-1, 16)
        x.scalar(".inherits", True, np.bool_)
        x.scalar(".ops", [0x30], np.uint8)  # one matrix
        x.scalar(".vals", rows[:1] if still(rows) else rows, np.float64, 16)
        if not np.array_equal(rows, np.broadcast_to(np.eye(4).ravel(), rows.shape)):
            x.scalar("isNotConstantIdentity", True, np.bool_)
        o.props.compound(".xform", x, XFORM)
        shape = f"{name}Shape"
        if isinstance(data, Camera):
            o.add(self._camera(shape, data))
        elif isinstance(data, (Mesh, MeshFrames)):
            o.add(self._mesh(shape, data))
        elif isinstance(data, Points):
            o.add(self._points(shape, data))
        elif isinstance(data, Curves):
            o.add(self._curves(shape, data))
        for b in below:
            o.add(b)
        return o

    def _shape(self, name: str, kind: str, version: int = 1, at: str = ".geom") -> tuple[_Object, _Props, str]:
        meta = GEOM.format(kind, version)
        return _Object(self.f, name, _titled(meta, f"{kind}_v{version}", at)), _Props(self.f), meta

    def _place(self, g: _Props, points, meta_point: str = "geoScope=vtx;interpretation=point") -> None:
        """Bounds and points: (N, 3), (F, N, 3), or a list of one array a frame."""
        many = isinstance(points, list) or np.ndim(points) == 3
        parts = list(points) if many else [points]
        box = np.array([np.concatenate([p.min(0), p.max(0)]) if len(p) else np.zeros(6) for p in map(np.asarray, parts)])
        g.scalar(".selfBnds", box, np.float64, 6, "interpretation=box")
        g.array("P", parts if many else parts[0], np.float32, 3, meta_point, many)

    def _mesh(self, name: str, m: Mesh | MeshFrames) -> _Object:
        o, g, meta = self._shape(name, "PolyMesh")
        frames = m.frames if isinstance(m, MeshFrames) else [m]
        many = isinstance(m, MeshFrames)
        turned = [_reversed(f) for f in frames]  # Alembic goes round a face the other way
        self._place(g, [np.asarray(f.points, float) for f in frames] if many else np.asarray(m.points, float))

        def put(where: _Props, key: str, parts: list, dtype, extent: int = 1, said: str = "") -> None:
            where.array(key, parts if many else parts[0], dtype, extent, said, many)

        put(g, ".faceIndices", [np.asarray(f.indices)[t] for f, t in zip(frames, turned, strict=True)], np.int32)
        put(g, ".faceCounts", [f.counts for f in frames], np.int32)
        if all(f.uv is not None for f in frames):
            put(g, "uv", [np.asarray(f.uv)[t] for f, t in zip(frames, turned, strict=True)], np.float32, 2,
                _param("fvr", "vector", 2))
        if all(f.normals is not None for f in frames) and (many or np.ndim(m.points) == 2):
            put(g, "N", [np.asarray(f.normals)[t] for f, t in zip(frames, turned, strict=True)], np.float32, 3,
                _param("fvr", "normal", 3))
        o.props.compound(".geom", g, meta)
        first = frames[0] if frames else None
        if first is not None and first.material is not None and not many:
            used = [int(k) for k in np.unique(first.material) if k >= 0]
            for k, group in zip(used, unique_names([self.d.materials[k].name for k in used]), strict=True):
                s, p, said = self._shape(group, "FaceSet", at=".faceset")
                p.scalar(".selfBnds", np.zeros(6), np.float64, 6, "interpretation=box")
                p.array(".faces", np.flatnonzero(np.asarray(first.material) == k), np.int32)
                s.props.compound(".faceset", p, said)
                o.add(s)
        return o

    def _points(self, name: str, d: Points) -> _Object:
        o, g, meta = self._shape(name, "Points")
        many = isinstance(d.points, list) or np.ndim(d.points) == 3
        self._place(g, d.points)
        parts = [np.arange(len(p)) for p in d.points] if many else np.arange(len(d.points))
        g.array(".pointIds", parts, np.uint64, moving=many)
        self._widths(g, ".widths", d.widths, d.points if many else [d.points], many)
        o.props.compound(".geom", g, meta)
        return o

    @staticmethod
    def _widths(g: _Props, key: str, widths, parts, many: bool) -> None:
        w = np.asarray(widths, float)
        if w.ndim == 0:  # one width for all
            g.array(key, w.reshape(1), np.float32, 1, _param("con", "", 1))
        elif w.ndim == 1 and all(len(p) == len(w) for p in parts):
            g.array(key, w, np.float32, 1, _param("vtx", "", 1))
        elif w.ndim == 2 and many:
            g.array(key, list(w), np.float32, 1, _param("vtx", "", 1), True)
        else:
            g.array(key, np.array([w.mean()]), np.float32, 1, _param("con", "", 1))

    def _curves(self, name: str, d: Curves) -> _Object:
        o, g, meta = self._shape(name, "Curve", 2)
        self._place(g, d.points)
        g.array("nVertices", d.counts, np.int32)
        g.scalar("curveBasisAndType", [1, 0, 0, 0], np.uint8, 4)  # straight, open
        self._widths(g, "width", d.widths, [d.points] if np.ndim(d.points) == 2 else d.points, np.ndim(d.points) == 3)
        o.props.compound(".geom", g, meta)
        return o

    def _camera(self, name: str, c: Camera) -> _Object:
        o, g = _Object(self.f, name, _titled(CAMERA, "Camera_v1")), _Props(self.f)
        focal = np.atleast_1d(np.asarray(c.focal, float))
        core = np.zeros((len(focal), 16))
        core[:, 0] = focal
        core[:, 1], core[:, 3], core[:, 5] = c.width / 10, c.height / 10, 1.0  # film in centimetres, no squeeze
        core[:, 10], core[:, 11], core[:, 13] = 5.6, 5.0, 0.0
        core[:, 14], core[:, 15] = c.near, c.far
        g.scalar(".core", core[:1] if still(core) else core, np.float64, 16)
        o.props.compound(".geom", g, CAMERA)
        return o


def _reversed(m: Mesh) -> np.ndarray:
    """Corner numbers with every polygon's corners in the opposite order."""
    counts = np.asarray(m.counts, np.int64)
    end = np.cumsum(counts)
    return np.repeat(end + end - counts - 1, counts) - np.arange(counts.sum())
