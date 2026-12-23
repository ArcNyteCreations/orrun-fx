# SPDX-License-Identifier: GPL-3.0-or-later
"""Alembic (.abc) files to a :class:`~orrunfx.interchange.model.Doc`. ``abc_out`` says how such a file is laid out.

Alembic stores no units: numbers are taken as metres. Its caches may hold any sampling; this reads each value once a
frame, straight between the samples on either side.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .model import (Y_UP_TO_Z_UP, Camera, Curves, Doc, InterchangeError, Material, Mesh, MeshFrames, Node, Points,
                    still)

PODS = {0: np.uint8, 1: np.uint8, 2: np.int8, 3: np.uint16, 4: np.int16, 5: np.uint32, 6: np.int32, 7: np.uint64,
        8: np.int64, 9: np.float16, 10: np.float32, 11: np.float64}
STRING = 12
MAX_FRAMES = 100_000
MAX_OBJECTS = 1_000_000
CHANNELS = {0: 3, 1: 3, 2: 4, 3: 16, 4: 1, 5: 1, 6: 1}  # transform op -> how many numbers it takes


def read(path: str | Path, fps: float | None = None, clip: str | None = None) -> Doc:
    """An .abc as a Doc. ``fps`` None uses the rate the file names, else the one its samples are spaced at, else 24."""
    path = Path(path)
    if clip is not None:
        raise InterchangeError("an Alembic file holds one animation; it has no clips to name")
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic[:4] == b"\x89HDF":
                raise InterchangeError(f"{path.name} is an old HDF5 Alembic file; save it again as Ogawa, the format "
                                       "every tool has written since 2013")
            if magic[:5] != b"Ogawa":
                raise InterchangeError(f"{path.name} is not an Alembic file")
            if magic[5] != 0xFF:
                raise InterchangeError(f"{path.name} was never finished: the tool writing it stopped part way")
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw, np.errstate(all="ignore"):
                r = _Reader(_File(raw, path.name), fps)
                doc = r.doc.in_basis(Y_UP_TO_Z_UP)
                del r
                return doc
    except InterchangeError:
        raise
    except OSError as e:
        raise InterchangeError(f"{path.name}: {e.strerror or e}") from None
    except (struct.error, IndexError, KeyError, ValueError, TypeError, RecursionError, OverflowError) as e:
        raise InterchangeError(f"{path.name} is not an Alembic file this can read ({type(e).__name__}: {e})") from None


def _meta(text: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in text.split(";") if "=" in p)


class _File:
    def __init__(self, raw: mmap.mmap, name: str):
        self.raw, self.name, self.size = raw, name, len(raw)
        root = self.group(struct.unpack_from("<Q", raw, 8)[0])
        if len(root) < 6:
            raise InterchangeError(f"{name} is cut short")
        self.about = _meta(self.data(root[3]).decode("utf-8", "replace"))
        self.times = self._times(self.data(root[4]))
        self.meta = [""]
        kinds, at = self.data(root[5]), 0
        while at < len(kinds):
            self.meta.append(kinds[at + 1:at + 1 + kinds[at]].decode("utf-8", "replace"))
            at += 1 + kinds[at]
        self.top = _Object(self, root[2], "", "")

    def _span(self, at: int, unit: int) -> int:
        """The count stored at ``at``, checked to fit in the file at ``unit`` bytes each."""
        if at + 8 > self.size:
            raise InterchangeError(f"{self.name} is cut short")
        n = struct.unpack_from("<Q", self.raw, at)[0]
        if n * unit > self.size - at - 8:
            raise InterchangeError(f"{self.name} is cut short")
        return n

    def group(self, at: int) -> tuple[int, ...]:
        if at >> 63:
            raise InterchangeError(f"{self.name} is damaged")
        return struct.unpack_from(f"<{n}Q", self.raw, at + 8) if at and (n := self._span(at, 8)) else ()

    def data(self, at: int) -> bytes:
        if not at >> 63:
            raise InterchangeError(f"{self.name} is damaged")
        at &= (1 << 63) - 1
        return self.raw[at + 8:at + 8 + self._span(at, 1)] if at else b""

    @staticmethod
    def _times(raw: bytes) -> list[tuple[float, np.ndarray]]:
        out, at = [], 0
        while at < len(raw):
            _, cycle, n = struct.unpack_from("<IdI", raw, at)
            out.append((cycle, np.array(struct.unpack_from(f"<{n}d", raw, at + 16))))
            at += 16 + 8 * n
        return out


@dataclass
class _Prop:
    f: _File
    name: str
    kind: int  # 0 holds others, 1 a value, 2 an array
    at: int
    meta: dict[str, str]
    pod: int = 0
    extent: int = 1
    count: int = 0  # samples
    first: int = 0  # the samples that differ from the one before are first..last
    last: int = 0
    time: int = 0
    inside: dict[str, _Prop] = field(default_factory=dict)

    def when(self) -> np.ndarray:
        """The time of each sample, seconds."""
        cycle, t = self.f.times[self.time]
        if cycle > 1e300:  # listed one by one
            return t[:self.count]
        k = np.arange(self.count)
        return t[k % len(t)] + cycle * (k // len(t))

    @property
    def moves(self) -> bool:
        return self.count > 1 and self.last > 0

    def sample(self, k: int) -> np.ndarray:
        """Sample ``k``: (extent,) for a value, (N, extent) or (N,) for an array."""
        if not 0 <= k < self.count:
            raise InterchangeError(f"{self.f.name}: {self.name} has no value")
        i = 0 if k < self.first or self.last == 0 else min(k, self.last) - self.first + 1
        raw = self.f.data(self.f.group(self.at)[i if self.kind == 1 else 2 * i])[16:]
        if self.pod == STRING:
            return np.array(raw.decode("utf-8", "replace").rstrip("\0").split("\0"))
        a = np.frombuffer(raw, PODS[self.pod])
        if self.kind == 1:
            if len(a) != self.extent:
                raise InterchangeError(f"{self.f.name}: {self.name} is cut short")
            return a
        return a.reshape(-1, self.extent) if self.extent > 1 else a


class _Object:
    def __init__(self, f: _File, at: int, name: str, meta: str):
        self.f, self.name, self.meta = f, name, _meta(meta)
        inside = f.group(at)
        self.children: list[tuple[int, str, str]] = []
        self.at = at
        self.props = _props(f, inside[0], 0) if inside else {}
        if len(inside) > 1:
            raw, p, k = f.data(inside[-1])[:-32], 0, 1
            while p < len(raw):
                n = struct.unpack_from("<I", raw, p)[0]
                name, p = raw[p + 4:p + 4 + n].decode("utf-8", "replace"), p + 4 + n
                m, p = raw[p], p + 1
                if m == 255:
                    n = struct.unpack_from("<I", raw, p)[0]
                    said, p = raw[p + 4:p + 4 + n].decode("utf-8", "replace"), p + 4 + n
                else:
                    said = f.meta[m]
                self.children.append((inside[k], name, said))
                k += 1

    def child(self, k: int) -> _Object:
        at, name, meta = self.children[k]
        return _Object(self.f, at, name, meta)

    @property
    def schema(self) -> str:
        return self.meta.get("schema", "").removeprefix("AbcGeom_").split("_v")[0]


def _props(f: _File, at: int, depth: int) -> dict[str, _Prop]:
    if depth > 32:
        raise InterchangeError(f"{f.name}: its properties are nested too deep")
    inside = f.group(at)
    if not inside or not inside[-1] >> 63:
        return {}
    raw, p, out = f.data(inside[-1]), 0, {}
    for block in inside[:-1]:
        info = struct.unpack_from("<I", raw, p)[0]
        p += 4
        form = "<" + "BHI"[info >> 2 & 3]
        size = struct.calcsize(form)

        def number() -> int:
            nonlocal p
            p += size  # noqa: B023 - used at once
            return struct.unpack_from(form, raw, p - size)[0]  # noqa: B023

        q = _Prop(f, "", min(info & 3, 2), block, {})
        if q.kind:
            q.pod, q.extent, q.count = info >> 4 & 15, info >> 12 & 255, number()
            if info & 0x200:
                q.first, q.last = number(), number()
            elif not info & 0x800:
                q.first, q.last = 1, q.count - 1
            q.time = number() if info & 0x100 else 0
            if q.time >= len(f.times) or (q.pod not in PODS and q.pod != STRING):
                raise InterchangeError(f"{f.name} is damaged")
        n = number()
        q.name, p = raw[p:p + n].decode("utf-8", "replace"), p + n
        m = info >> 20 & 255
        if m == 255:
            n = number()
            said, p = raw[p:p + n].decode("utf-8", "replace"), p + n
        else:
            said = f.meta[m]
        q.meta = _meta(said)
        if not q.kind:
            q.inside = _props(f, block, depth + 1)
        out[q.name] = q
    return out


class _Reader:
    def __init__(self, f: _File, fps: float | None):
        self.f = f
        self.doc = d = Doc()
        self.materials: dict[str, int] = {}
        self.unread: dict[str, int] = {}
        found: list[_Prop] = []
        self._walk(lambda o, _: self._moving(o.props, found) or 0)
        self._timeline(found, fps)
        self.hidden: set[int] = set()  # nodes that are hidden, with what is under them
        self.left = 0
        self._walk(self._object)
        if self.left:
            d.notes.append(f"{self.left} hidden object{'s' if self.left > 1 else ''} left out")
        for kind, n in self.unread.items():
            d.notes.append(f"{n} {kind} object{'s' if n > 1 else ''} not read")

    def _walk(self, visit) -> None:
        """Call ``visit(object, parent)`` for every object, parents first; its answer is the children's parent."""
        todo, seen = [(self.f.top, k, -1, 0) for k in range(len(self.f.top.children))][::-1], 0
        while todo:
            above, k, parent, depth = todo.pop()
            seen += 1
            if seen > MAX_OBJECTS or depth > 500:
                raise InterchangeError(f"{self.f.name}: its objects are nested without end")
            o = above.child(k)
            src = o.props.get(".instanceSource")
            if src is not None:  # a copy of another object: read that one here
                o = replace_object(self._find(str(src.sample(0)[0])), o.name)
            here = visit(o, parent)
            todo += [(o, j, here, depth + 1) for j in range(len(o.children))][::-1]

    def _find(self, path: str) -> _Object:
        o = self.f.top
        for name in path.strip("/").split("/"):
            k = next((k for k, c in enumerate(o.children) if c[1] == name), None)
            if k is None:
                raise InterchangeError(f"{self.f.name}: an instance names {path}, which is not there")
            o = o.child(k)
        return o

    # -- time
    def _moving(self, props: dict[str, _Prop], found: list[_Prop]) -> None:
        for p in props.values():
            if p.kind == 0 and p.name in (".xform", ".geom"):
                self._moving(p.inside, found)
            elif p.kind and p.moves:
                found.append(p)

    def _timeline(self, found: list[_Prop], fps: float | None) -> None:
        d = self.doc
        kinds = {p.time: p.count for p in sorted(found, key=lambda p: p.count)}
        whens = [replace(found[0], time=t, count=n).when() for t, n in kinds.items()]
        rate = fps
        if rate is None:
            try:
                rate = float(self.f.about.get("FramesPerTimeUnit", 0))
            except ValueError:
                rate = 0.0
            if not rate:
                steps = [float(np.median(np.diff(w))) for w in whens if len(w) > 1]
                rate = 1 / min(steps) if steps and min(steps) > 1e-6 else 24.0
            rate = round(rate, 3) if abs(rate - round(rate)) < 2e-3 else rate
        if not 0 < rate <= 1000:
            raise InterchangeError("the frame rate must be from 0 to 1000")
        d.fps = rate
        ends = [w[[0, -1]] * rate for w in whens if len(w)]
        if ends:
            first = np.floor(min(e[0] for e in ends) + 1e-3)
            n = int(np.ceil(max(e[1] for e in ends) - 1e-3) - first) + 1
            if not 0 < n <= MAX_FRAMES:
                raise InterchangeError(f"{self.f.name}: its animation is {n} frames long (at most {MAX_FRAMES})")
            d.frames = first + np.arange(n, dtype=float)
        self.t = d.frames / rate

    def _spots(self, p: _Prop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each frame: the samples on either side, and how far it is from the first to the second."""
        w = p.when()
        b = np.clip(np.searchsorted(w, self.t, side="right"), 1, max(p.count - 1, 1))
        a = b - 1
        b = np.minimum(b, p.count - 1)
        u = np.clip((self.t - w[a]) / np.where(w[b] > w[a], w[b] - w[a], 1.0), 0, 1)
        return a, b, np.where(u < 1e-4, 0.0, np.where(u > 1 - 1e-4, 1.0, u))

    def _value(self, p: _Prop) -> np.ndarray:
        """A value's samples at every frame (F, extent), or (extent,) when it holds still."""
        if not p.moves:
            return p.sample(0).astype(float)
        every = np.stack([p.sample(k) for k in range(p.count)]).astype(float)
        a, b, u = self._spots(p)
        out = every[a] * (1 - u[:, None]) + every[b] * u[:, None]
        return out[0] if still(out) else out

    def _array(self, p: _Prop, blend: bool = True) -> list[np.ndarray]:
        """An array at every frame, or a list of one when it holds still."""
        if not p.moves:
            return [p.sample(0)]
        out = []
        for a, b, u in zip(*self._spots(p), strict=True):
            x = p.sample(int(b if u >= 1 else a))
            if blend and 0 < u < 1 and len(y := p.sample(int(b))) == len(x):
                x = x * (1 - u) + y * u
            out.append(x)
        return out

    # -- objects
    def _object(self, o: _Object, parent: int) -> int:
        d, kind = self.doc, o.schema
        seen = o.props.get("visible")  # 0 hidden, 1 shown, -1 as its parent is
        said = int(seen.sample(0).ravel()[0]) if seen is not None and seen.kind == 1 and seen.count else -1
        if seen is not None and seen.moves:
            said = 1  # it comes and goes: kept, as the first frame does not speak for the rest
        hidden = said == 0 or (said != 1 and parent in self.hidden)
        if kind == "Xform":
            i = d.add(Node(o.name, *self._xform(o.props.get(".xform"), parent)))
            if hidden:
                self.hidden.add(i)
            return i
        if hidden and kind in ("PolyMesh", "SubD", "Points", "Curve"):
            self.left += 1
            i = d.add(Node(o.name, parent))
            self.hidden.add(i)
            return i
        g = o.props[".geom"].inside if ".geom" in o.props else {}
        if kind in ("PolyMesh", "SubD"):
            data = self._mesh(o, g)
        elif kind == "Points":
            data = self._points(g)
        elif kind == "Curve":
            data = self._curves(o.name, g)
        elif kind == "Camera":
            data = self._camera(g)
        elif kind == "FaceSet":
            return parent  # read with its mesh
        else:
            if kind:
                self.unread[kind] = self.unread.get(kind, 0) + 1
            return d.add(Node(o.name, parent))
        if parent >= 0 and d.nodes[parent].data is None:
            d.nodes[parent].data = data  # the shape of the transform above it
            return parent
        return d.add(Node(o.name, parent, np.eye(4), data))

    def _xform(self, x: _Prop | None, parent: int) -> tuple[int, np.ndarray]:
        if x is None or ".ops" not in x.inside or ".vals" not in x.inside:
            return parent, np.eye(4)
        ops, vals = x.inside[".ops"].sample(0).ravel(), x.inside[".vals"]
        if vals.kind == 1:
            v = self._value(vals)
        else:
            parts = [np.ravel(p).astype(float) for p in self._array(vals)]
            v = np.stack(parts) if len(parts) > 1 else parts[0]
        m, at = np.eye(4), 0
        for op in ops:
            kind = int(op) >> 4
            n = CHANNELS.get(kind)
            if n is None or at + n > v.shape[-1]:
                raise InterchangeError(f"{self.f.name}: a transform is damaged")
            m = m @ _op(kind, v[..., at:at + n])
            at += n
        inherits = x.inside.get(".inherits")
        return parent if inherits is None or inherits.sample(0)[0] else -1, m

    def _mesh(self, o: _Object, g: dict[str, _Prop]) -> Mesh | MeshFrames:
        counts, idx = self._array(g[".faceCounts"], False), self._array(g[".faceIndices"], False)
        pts = self._array(g["P"])
        n = max(len(counts), len(idx), len(pts))
        changes = len({len(p) for p in pts}) > 1 or len(counts) > 1 or len(idx) > 1
        if changes:
            changes = any(len(x) > 1 and any(not np.array_equal(x[0], y) for y in x[1:]) for x in (counts, idx)) \
                or len({len(p) for p in pts}) > 1
        uv = self._param(g.get("uv"), counts, idx, 2)
        normals = self._param(g.get("N"), counts, idx, 3)
        material = self._face_sets(o, len(counts[0]))

        def one(k: int, p: np.ndarray) -> Mesh:
            c, i = (np.asarray(x[min(k, len(x) - 1)], np.int64) for x in (counts, idx))
            if (c < 0).any() or c.sum() != len(i) or (len(i) and not 0 <= np.min(i) <= np.max(i) < p.shape[-2]):
                raise InterchangeError(f"{self.f.name}: the faces of {o.name} do not fit its points")
            end = np.cumsum(c)
            turned = np.repeat(end + end - c - 1, c) - np.arange(c.sum())  # Alembic goes round a face the other way
            q, r = (None if x is None or x[min(k, len(x) - 1)] is None else np.asarray(x[min(k, len(x) - 1)], float)[turned]
                    for x in (uv, normals))
            keep = c >= 3
            if not keep.all():
                on = np.repeat(keep, c)
                c, i, turned = c[keep], i[turned][on], None
                q, r = (None if x is None else x[on] for x in (q, r))
            else:
                i = i[turned]
            mat = material if material is not None and len(material) == len(keep) else None
            return Mesh(p, c, i, q, r, None if mat is None else mat[keep])

        if changes:
            return MeshFrames([one(k, np.asarray(pts[min(k, len(pts) - 1)], float)) for k in range(n)])
        p = np.stack(pts).astype(float)
        m = one(0, p[0] if still(p) else p)
        if m.points.ndim == 3:
            m.normals = None  # they would be the first frame's
        return m

    def _param(self, p: _Prop | None, counts, idx, width: int) -> list[np.ndarray | None] | None:
        """A per-corner array at every frame from any of Alembic's ways to store it, or None."""
        if p is None:
            return None
        where = None
        scope = p.meta.get("geoScope", "")
        if p.kind == 0:
            if ".vals" not in p.inside:
                return None
            scope = scope or p.inside[".vals"].meta.get("geoScope", "")
            where = self._array(p.inside[".indices"], False) if ".indices" in p.inside else None
            p = p.inside[".vals"]
        vals = self._array(p, where is None)
        out: list[np.ndarray | None] = []
        for k in range(max(len(vals), len(where or ()))):
            v = vals[min(k, len(vals) - 1)].reshape(-1, p.extent)
            if where is not None:
                v = v[where[min(k, len(where) - 1)]]
            i = idx[min(k, len(idx) - 1)]
            if len(v) != len(i):  # a value a point rather than a corner
                v = v[i] if len(i) and len(v) > i.max() else None
            out.append(v if v is not None and v.shape[1] == width else None)
        return out

    def _face_sets(self, o: _Object, faces: int) -> np.ndarray | None:
        out = None
        for k, (_, name, meta) in enumerate(o.children):
            if "FaceSet" not in meta:
                continue
            p = o.child(k).props.get(".faceset")
            f = p.inside.get(".faces") if p else None
            if f is None or not f.count:
                continue
            at = f.sample(0)
            if out is None:
                out = np.full(faces, -1)
            if name not in self.materials:
                self.materials[name] = len(self.doc.materials)
                self.doc.materials.append(Material(name))
            out[at[(at >= 0) & (at < faces)]] = self.materials[name]
        return out

    def _points(self, g: dict[str, _Prop]) -> Points:
        pts = [np.asarray(p, float) for p in self._array(g["P"], blend=not self._new_ids(g))]
        same = len({len(p) for p in pts}) == 1
        held = pts[0] if len(pts) == 1 else np.stack(pts) if same else pts
        return Points(held, self._width(g.get(".widths"), 0.01))

    @staticmethod
    def _new_ids(g: dict[str, _Prop]) -> bool:
        """Whether a point's number means another particle from sample to sample, so that nothing lies in between."""
        p = g.get(".pointIds")
        return p is not None and p.moves

    def _width(self, p: _Prop | None, other: float):
        if p is not None and p.kind == 0:
            p = p.inside.get(".vals")
        if p is None or not p.count:
            return other
        w = p.sample(0).astype(float).ravel()
        if not len(w):
            return other
        return float(w[0]) if len(w) == 1 else float(w.mean()) if p.moves else w

    def _curves(self, name: str, g: dict[str, _Prop]) -> Curves:
        counts = self._array(g["nVertices"], False)[0].astype(np.int64)
        pts = [np.asarray(p, float) for p in self._array(g["P"])]
        if {len(p) for p in pts} != {int(counts.sum())}:
            self.doc.notes.append(f"{name}: its curves change in number; only the first frame was read")
            pts = pts[:1]
        kind = g.get("curveBasisAndType")
        if kind is not None and kind.sample(0)[0] == 0:
            self.doc.notes.append(f"{name}: smooth curves came in as straight lines between their control points")
        return Curves(pts[0] if len(pts) == 1 else np.stack(pts), counts, self._width(g.get("width"), 0.001))

    def _camera(self, g: dict[str, _Prop]) -> Camera:
        c = self._value(g[".core"])
        first = c if c.ndim == 1 else c[0]
        width, height = first[1] * 10 * (first[5] or 1.0), first[3] * 10
        near = float(first[14]) if first[14] > 0 else 0.01
        focal = c[..., 0]
        return Camera(float(focal) if focal.ndim == 0 else focal, float(width) or 36.0, float(height) or 20.25, near,
                      float(first[15]) if first[15] > near else 10000.0)


def replace_object(o: _Object, name: str) -> _Object:
    """``o`` under another name."""
    return _Object(o.f, o.at, name, ";".join(f"{k}={v}" for k, v in o.meta.items()))


def _op(kind: int, v: np.ndarray) -> np.ndarray:
    """One transform step (Alembic writes rows; these are for columns)."""
    m = np.zeros((*v.shape[:-1], 4, 4))
    m[..., range(4), range(4)] = 1.0
    if kind == 0:
        m[..., range(3), range(3)] = v
    elif kind == 1:
        m[..., :3, 3] = v
    elif kind == 3:
        m = np.swapaxes(v.reshape(*v.shape[:-1], 4, 4), -1, -2)
    else:
        axis = v[..., :3] if kind == 2 else np.eye(3)[kind - 4]
        n = np.linalg.norm(axis, axis=-1, keepdims=True)
        axis = axis / np.where(n > 0, n, 1.0)
        a = np.radians(v[..., -1])[..., None]
        for j in range(3):  # Rodrigues, column by column
            e = np.eye(3)[j]
            m[..., :3, j] = (e * np.cos(a) + np.cross(axis, e) * np.sin(a) + axis * axis[..., j, None] * (1 - np.cos(a)))
    return m
