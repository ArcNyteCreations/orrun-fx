# SPDX-License-Identifier: GPL-3.0-or-later
"""A :class:`~orrunfx.interchange.model.Doc` as a binary FBX 7.4 file (7.5 when it is over 2 GB).

No free library writes FBX, so this does, by hand: a tree of named records, then the links between them. The layout
follows Blender's exporter (io_scene_fbx, GPL-2.0-or-later), which other tools are known to read. Files are Y up and in
centimetres, what most tools expect of FBX.

FBX has no vertex cache of its own, so a mesh whose points move is written as one blend shape a frame.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from . import images
from .fbx_in import CAMERA
from .files import replace_file
from .model import (Y_UP_TO_Z_UP, Camera, Curves, Doc, Image, InterchangeError, Material, Mesh, Node, Points, Skeleton, Skin,
                    first_faces, still, trs)

SECOND = 46186158000  # FBX's clock ticks in one second
MM_PER_INCH = 25.4
RATES = {120.0: 1, 100.0: 2, 60.0: 3, 50.0: 4, 48.0: 5, 30.0: 6, 25.0: 10, 24.0: 11, 24000 / 1001: 13}
CUSTOM_RATE = 14
_FOOT = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
_FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")  # goes with _TIME
_TIME = "1970-01-01 10:00:00:000"
_CODES = {np.dtype(np.float64): b"d", np.dtype(np.float32): b"f", np.dtype(np.int32): b"i", np.dtype(np.int64): b"l"}
_KINDS = {  # property type -> (type name, label, how its values are stored)
    "bool": ("bool", "", "i"), "int": ("int", "Integer", "i"), "double": ("double", "Number", "d"),
    "number": ("Number", "", "d"), "enum": ("enum", "", "i"), "vector": ("Vector", "", "d"),
    "vector3d": ("Vector3D", "Vector", "d"), "color": ("Color", "", "d"), "colorrgb": ("ColorRGB", "Color", "d"),
    "string": ("KString", "", "s"), "url": ("KString", "Url", "s"), "time": ("KTime", "Time", "l"),
    "Lcl Translation": ("Lcl Translation", "", "d"), "Lcl Rotation": ("Lcl Rotation", "", "d"),
    "Lcl Scaling": ("Lcl Scaling", "", "d"), "visibility": ("Visibility", "", "d"), "fov": ("FieldOfView", "", "d"),
}


class _I32(int):
    """An int stored in four bytes; plain ints take eight."""


class _Flag:
    """A one-byte "yes"."""


class Rec:
    """One record: its name, its values and the records inside it."""

    def __init__(self, name: str, *values, inside: list[Rec] | None = None):
        self.name, self.values = name.encode(), [_value(v) for v in values]
        self.inside = inside or []

    def add(self, name: str, *values) -> Rec:
        r = Rec(name, *values)
        self.inside.append(r)
        return r

    def prop(self, name: str, kind: str, *values, flags: str = "") -> None:
        """One line of a Properties70 record."""
        t, label, how = _KINDS[kind]
        cast = {"i": _I32, "l": int, "d": float, "s": str}[how]
        self.add("P", name, t, label, flags, *(cast(v) for v in values))

    def size(self, wide: bool) -> int:
        n = (25 if wide else 13) + len(self.name) + sum(map(len, self.values))
        return n + sum(r.size(wide) for r in self.inside) + (self._null(wide) if self._closed() else 0)

    def _closed(self) -> bool:
        """Whether an empty record ends this one's list. Readers want one after some records even when it is empty."""
        return bool(self.inside) or not self.values or self.name in (b"AnimationStack", b"AnimationLayer")

    @staticmethod
    def _null(wide: bool) -> int:
        return 25 if wide else 13

    def write(self, out: list[bytes], at: int, wide: bool) -> int:
        """Append this record's bytes, which start at file offset ``at``; returns the offset after it."""
        end = at + self.size(wide)
        out.append(struct.pack("<QQQB" if wide else "<IIIB", end, len(self.values), sum(map(len, self.values)),
                               len(self.name)))
        out.append(self.name)
        out += self.values
        at += (25 if wide else 13) + len(self.name) + sum(map(len, self.values))
        for r in self.inside:
            at = r.write(out, at, wide)
        if self._closed():
            out.append(bytes(self._null(wide)))
        return end


def _value(v) -> bytes:
    if isinstance(v, _Flag):
        return b"C\1"
    if isinstance(v, _I32):
        return struct.pack("<ci", b"I", v)
    if isinstance(v, (int, np.integer)):
        return struct.pack("<cq", b"L", int(v))
    if isinstance(v, (float, np.floating)):
        return struct.pack("<cd", b"D", float(v))
    if isinstance(v, str):
        v = v.encode()
        return struct.pack("<cI", b"S", len(v)) + v
    if isinstance(v, bytes):
        return struct.pack("<cI", b"R", len(v)) + v
    a = np.ascontiguousarray(v)
    raw = a.tobytes()
    packed = zlib.compress(raw, 1) if len(raw) > 128 else raw
    code = 1 if len(raw) > 128 else 0
    if len(raw) >= 1 << 32:
        raise InterchangeError("one array is over FBX's 4 GB; export fewer points, or use USD or Alembic")
    return _CODES[a.dtype] + struct.pack("<III", a.size, code, len(packed)) + packed


def _named(name: str, kind: str) -> str:
    return name.replace("\0", "").replace("\1", "") + "\0\1" + kind


def euler(m: np.ndarray) -> np.ndarray:
    """Rotation matrices (F, 3, 3) as FBX's XYZ angles in degrees (Rz Ry Rx), each close to the one before it."""
    y = np.arcsin(np.clip(-m[:, 2, 0], -1, 1))
    flat = np.hypot(m[:, 2, 1], m[:, 2, 2]) < 1e-9
    x = np.where(flat, np.arctan2(-m[:, 1, 2], m[:, 1, 1]), np.arctan2(m[:, 2, 1], m[:, 2, 2]))
    z = np.where(flat, 0.0, np.arctan2(m[:, 1, 0], m[:, 0, 0]))
    out = np.degrees(np.stack([x, y, z], 1))
    last = out[0]
    for f in range(1, len(out)):
        a = out[f]
        b = np.array([a[0] + 180, 180 - a[1], a[2] + 180])  # the same turn, said the other way
        a, b = (c + 360 * np.round((last - c) / 360) for c in (a, b))
        last = out[f] = a if np.abs(a - last).sum() <= np.abs(b - last).sum() else b
    return out


def write(doc: Doc, path: str | Path) -> list[str]:
    """Write ``doc`` as an .fbx. Returns what FBX could not hold."""
    w = _Writer(doc.in_basis(Y_UP_TO_Z_UP.T, 100.0))
    root = w.tree()
    body = sum(r.size(False) for r in root)
    wide = body > 1 << 31
    out = [b"Kaydara FBX Binary  \0\x1a\0", struct.pack("<I", 7500 if wide else 7400)]
    at = 27
    for r in root:
        at = r.write(out, at, wide)
    out.append(bytes(Rec._null(wide)))
    at += Rec._null(wide)
    out += [_FOOT, bytes(4)]
    at += 20
    out += [bytes(16 - at % 16), struct.pack("<I", 7500 if wide else 7400), bytes(120), _MAGIC]
    replace_file(Path(path), out)
    return w.notes


class _Writer:
    def __init__(self, d: Doc):
        self.d = d
        self.notes: list[str] = []
        d.nodes = first_faces(d, "FBX", self.notes)
        self.objects = Rec("Objects")
        self.links = Rec("Connections")
        self.next = 1_000_000
        self.moving = len(d.frames) > 1
        self.times = np.round(np.asarray(d.frames, float) / d.fps * SECOND).astype(np.int64)
        self.layer = 0

    # -- the file
    def tree(self) -> list[Rec]:
        d = self.d
        if self.moving:
            self._stack()
        self.materials = [self._material(m) for m in d.materials]
        self.plain = 0
        self.models = [0] * len(d.nodes)
        self.joints: dict[int, list[int]] = {}
        for i, n in enumerate(d.nodes):
            self._node(i, n)
        for i, n in enumerate(d.nodes):
            if isinstance(n.data, Mesh) and len(n.data.counts):
                self._mesh(i, n, n.data)
        head = Rec("FBXHeaderExtension")
        for k, v in (("FBXHeaderVersion", 1003), ("FBXVersion", 7400), ("EncryptionType", 0)):
            head.add(k, _I32(v))
        head.add("Creator", "Orrun FX")
        info = head.add("SceneInfo", _named("GlobalInfo", "SceneInfo"), "UserData")
        info.add("Type", "UserData")
        info.add("Version", _I32(100))
        p = info.add("Properties70")
        for who in ("Original", "LastSaved"):
            p.add("P", who, "Compound", "", "")
            p.prop(f"{who}|ApplicationName", "string", "Orrun FX")
        documents = Rec("Documents")
        documents.add("Count", _I32(1))
        one = documents.add("Document", self.id(), "Scene", "Scene")
        one.add("Properties70").prop("ActiveAnimStackName", "string", "shot" if self.moving else "")
        one.add("RootNode", 0)
        return [head, Rec("FileId", _FILE_ID), Rec("CreationTime", _TIME), Rec("Creator", "Orrun FX"), self._settings(),
                documents, Rec("References"), self._definitions(), self.objects, self.links, self._takes()]

    def id(self) -> int:
        self.next += 1
        return self.next

    def object(self, kind: str, name: str, what: str, tag: str = "") -> tuple[int, Rec]:
        k = self.id()
        return k, self.objects.add(kind, k, _named(name, tag or kind), what)

    def link(self, child: int, parent: int, prop: str = "") -> None:
        self.links.add("C", *(("OP", child, parent, prop) if prop else ("OO", child, parent)))

    def _settings(self) -> Rec:
        out = Rec("GlobalSettings")
        out.add("Version", _I32(1000))
        p = out.add("Properties70")
        for k, v in (("UpAxis", 1), ("UpAxisSign", 1), ("FrontAxis", 2), ("FrontAxisSign", 1), ("CoordAxis", 0),
                     ("CoordAxisSign", 1), ("OriginalUpAxis", -1), ("OriginalUpAxisSign", 1)):
            p.prop(k, "int", v)
        p.prop("UnitScaleFactor", "double", 1.0)
        p.prop("OriginalUnitScaleFactor", "double", 1.0)
        p.prop("TimeMode", "enum", next((m for r, m in RATES.items() if abs(r - self.d.fps) < 1e-4), CUSTOM_RATE))
        p.prop("TimeSpanStart", "time", int(self.times[0]))
        p.prop("TimeSpanStop", "time", int(self.times[-1]))
        p.prop("CustomFrameRate", "double", self.d.fps)
        return out

    def _definitions(self) -> Rec:
        out = Rec("Definitions")
        out.add("Version", _I32(100))
        kinds: dict[bytes, int] = {b"GlobalSettings": 1}
        for r in self.objects.inside:
            kinds[r.name] = kinds.get(r.name, 0) + 1
        out.add("Count", _I32(sum(kinds.values())))
        for k, n in kinds.items():
            out.add("ObjectType", k.decode()).add("Count", _I32(n))
        return out

    def _takes(self) -> Rec:
        out = Rec("Takes")
        out.add("Current", "shot" if self.moving else "")
        if self.moving:
            t = out.add("Take", "shot")
            t.add("FileName", "shot.tak")
            for k in ("LocalTime", "ReferenceTime"):
                t.add(k, int(self.times[0]), int(self.times[-1]))
        return out

    # -- motion
    def _stack(self) -> None:
        stack, r = self.object("AnimationStack", "shot", "", "AnimStack")
        p = r.add("Properties70")
        for k, t in (("LocalStart", 0), ("LocalStop", -1), ("ReferenceStart", 0), ("ReferenceStop", -1)):
            p.prop(k, "time", int(self.times[t]))
        self.layer, _ = self.object("AnimationLayer", "shot", "", "AnimLayer")
        self.link(self.layer, stack)

    def _curves(self, on: int, prop: str, short: str, parts: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
        """Animate property ``prop`` of object ``on``: a curve for each (channel, key times, values)."""
        node, r = self.object("AnimationCurveNode", short, "", "AnimCurveNode")
        p = r.add("Properties70")
        for ch, _, v in parts:
            p.prop(f"d|{ch}", "number", v[0], flags="A")
        self.link(node, self.layer)
        self.link(node, on, prop)
        for ch, t, v in parts:
            k, c = self.object("AnimationCurve", "", "", "AnimCurve")
            c.add("Default", float(v[0]))
            c.add("KeyVer", _I32(4008))
            c.add("KeyTime", np.asarray(t, np.int64))
            c.add("KeyValueFloat", np.asarray(v, np.float32))
            c.add("KeyAttrFlags", np.array([4], np.int32))  # straight lines between keys
            c.add("KeyAttrDataFloat", np.zeros(4, np.float32))
            c.add("KeyAttrRefCount", np.array([len(t)], np.int32))
            self.link(k, node, f"d|{ch}")

    def _place(self, model: int, props: Rec, m: np.ndarray, name: str) -> None:
        many = np.asarray(m, float).reshape(-1, 4, 4)
        t, _, s = trs(many)
        turn = many[:, :3, :3] / np.where(np.abs(s) < 1e-30, 1.0, s)[:, None, :]
        if np.abs(np.swapaxes(turn, 1, 2) @ turn - np.eye(3)).max() > 1e-5 and np.abs(s).min() > 1e-30:
            self.notes.append(f"{name}: FBX cannot hold its slanted (sheared) shape; it comes out straightened")
        for prop, short, v in (("Lcl Translation", "T", t), ("Lcl Rotation", "R", euler(turn)), ("Lcl Scaling", "S", s)):
            moves = self.moving and not still(v)
            props.prop(prop, prop, *v[0], flags="A+" if moves else "A")
            if moves:
                self._curves(model, prop, short, [(c, self.times, v[:, k]) for k, c in enumerate("XYZ")])

    # -- the scene
    def _model(self, name: str, what: str, parent: int, m: np.ndarray) -> int:
        k, r = self.object("Model", name, what)
        r.add("Version", _I32(232))
        p = r.add("Properties70")
        self._place(k, p, m, name)
        p.prop("DefaultAttributeIndex", "int", 0)
        p.prop("InheritType", "enum", 1)
        r.add("Shading", _Flag())
        r.add("Culling", "CullingOff")
        self.link(k, parent)
        return k

    def _node(self, i: int, n: Node) -> None:
        d = self.d
        up = self.models[n.parent] if n.parent >= 0 else 0
        m = np.asarray(n.matrix, float)
        if n.parent >= 0 and isinstance(d.nodes[n.parent].data, Camera):
            m = CAMERA.T @ m  # under a camera whose own axes were turned
        if isinstance(n.data, Camera):
            self.models[i] = self._model(n.name, "Camera", up, m @ CAMERA)
            self._camera(self.models[i], n.name, n.data)
        elif isinstance(n.data, Mesh) and len(n.data.counts) and n.data.skin is not None:
            # a skinned mesh stands where it was bound; a child of the node still needs the node itself
            if any(o.parent == i for o in d.nodes):
                self.models[i] = self._model(f"{n.name}_node", "Null", up, m)
        else:
            solid = isinstance(n.data, Mesh) and len(n.data.counts)
            self.models[i] = self._model(n.name, "Mesh" if solid else "Null", up, m)
            if not solid:
                a, r = self.object("NodeAttribute", n.name, "Null")
                r.add("TypeFlags", "Null")
                self.link(a, self.models[i])
            if isinstance(n.data, (Points, Curves)):
                self.notes.append(f"{n.name}: FBX holds no {type(n.data).__name__.lower()}; left out (USD and Alembic "
                                  "keep them)")
        if isinstance(n.data, Skeleton):
            sk, ids = n.data, []
            for j, name in enumerate(sk.names):
                p = int(sk.parents[j])
                k = self._model(name, "LimbNode", ids[p] if p >= 0 else self.models[i],
                                np.asarray(sk.local, float)[..., j, :, :])
                a, r = self.object("NodeAttribute", name, "LimbNode")
                r.add("Properties70").prop("Size", "double", 1.0)
                r.add("TypeFlags", "Skeleton")
                self.link(a, k)
                ids.append(k)
            self.joints[i] = ids
            if not any(isinstance(o.data, Mesh) and o.data.skin and o.data.skin.skeleton == i for o in d.nodes):
                home = d.world(i)
                home = home if home.ndim == 2 else home[0]
                self._pose(n.name, [*zip(ids, home @ sk.bind, strict=True)])  # only a skin says it otherwise

    def _camera(self, model: int, name: str, c: Camera) -> None:
        k, r = self.object("NodeAttribute", name, "Camera")
        p = r.add("Properties70")
        focal = np.atleast_1d(np.asarray(c.focal, float))
        fov = [float(np.degrees(2 * np.arctan(0.5 * x / focal[0]))) for x in (c.width, c.height)]
        moves = self.moving and not still(focal)
        p.prop("AspectRatioMode", "enum", 2)
        p.prop("AspectWidth", "double", 1000.0 * c.width / c.height)
        p.prop("AspectHeight", "double", 1000.0)
        p.prop("FilmWidth", "double", c.width / MM_PER_INCH)
        p.prop("FilmHeight", "double", c.height / MM_PER_INCH)
        p.prop("FilmAspectRatio", "double", c.width / c.height)
        p.prop("ApertureMode", "enum", 3)  # the lens is told by its focal length
        p.prop("GateFit", "enum", 2)
        p.prop("FieldOfView", "fov", fov[0])
        p.prop("FocalLength", "number", focal[0], flags="A+" if moves else "A")
        p.prop("CameraProjectionType", "enum", 0)
        p.prop("NearPlane", "double", c.near)
        p.prop("FarPlane", "double", c.far)
        r.add("TypeFlags", "Camera")
        r.add("GeometryVersion", _I32(124))
        self.link(k, model)
        if moves:
            self._curves(k, "FocalLength", "FocalLength", [("FocalLength", self.times, focal)])

    def _material(self, m: Material) -> int:
        k, r = self.object("Material", m.name, "")
        r.add("Version", _I32(102))
        r.add("ShadingModel", "Phong")
        r.add("MultiLayer", _I32(0))
        p = r.add("Properties70")
        shine = (10 * (1 - m.roughness)) ** 2  # how Blender and ufbx read roughness out of Phong
        peak = max(1.0, *m.emission)
        p.prop("ShadingModel", "string", "Phong")
        p.prop("DiffuseColor", "color", *m.colour, flags="A")
        p.prop("DiffuseFactor", "number", 1.0, flags="A")
        p.prop("EmissiveColor", "color", *(v / peak for v in m.emission), flags="A")
        p.prop("EmissiveFactor", "number", peak, flags="A")
        p.prop("TransparentColor", "color", 1.0, 1.0, 1.0, flags="A")
        p.prop("TransparencyFactor", "number", 1 - m.opacity, flags="A")
        p.prop("Opacity", "number", m.opacity, flags="A")
        p.prop("SpecularFactor", "number", 0.25, flags="A")
        p.prop("Shininess", "number", shine, flags="A")
        p.prop("ShininessExponent", "number", shine, flags="A")
        p.prop("ReflectionFactor", "number", m.metallic, flags="A")
        maps = [("DiffuseColor", m.images.get("colour")), ("NormalMap", m.images.get("normal")),
                ("EmissiveColor", m.images.get("emission"))]
        if "metal_rough" in m.images:
            rough, metal = images.split(m.images["metal_rough"])
            maps += [("ShininessExponent", rough), ("ReflectionFactor", metal)]
        for prop, im in maps:
            if im is not None:
                self._texture(k, prop, im)
        return k

    def _texture(self, material: int, prop: str, im: Image) -> None:
        data = images.data_of(im)
        ext = {"png": ".png", "jpeg": ".jpg"}.get(images.kind_of(data), Path(im.path).suffix)
        name = Path(im.name).stem + ext
        v, r = self.object("Video", im.name, "Clip")
        r.add("Type", "Clip")
        r.add("Properties70").prop("Path", "url", name)
        r.add("UseMipMap", _I32(0))
        r.add("Filename", name)
        r.add("RelativeFilename", name)
        r.add("Content", data)
        t, r = self.object("Texture", im.name, "")
        r.add("Type", "TextureVideoClip")
        r.add("Version", _I32(202))
        r.add("TextureName", _named(im.name, "Texture"))
        r.add("Media", _named(im.name, "Video"))
        r.add("FileName", name)
        r.add("RelativeFilename", name)
        r.add("Properties70").prop("UseMaterial", "bool", 1)
        self.link(v, t)
        self.link(t, material, prop)

    def _mesh(self, i: int, n: Node, m: Mesh) -> None:
        d = self.d
        pts = np.asarray(m.points, float)
        base = pts if pts.ndim == 2 else pts[0]
        if m.skin is not None:
            home = d.world(m.skin.skeleton)
            home = home if home.ndim == 2 else home[0]
            stand = home @ m.skin.bind
            model = self._model(n.name, "Mesh", 0, stand)
        else:
            model = self.models[i]
        geo, r = self.object("Geometry", n.name, "Mesh")
        self.link(geo, model)
        counts, idx = np.asarray(m.counts, np.int64), np.asarray(m.indices, np.int64)
        last = np.cumsum(counts) - 1
        ends = idx.copy()
        ends[last[counts > 0]] = ~ends[last[counts > 0]]  # a polygon's last corner is stored inverted
        r.add("GeometryVersion", _I32(124))
        r.add("Vertices", base.ravel())
        r.add("PolygonVertexIndex", ends.astype(np.int32))
        layer = [("LayerElementNormal", m.normals), ("LayerElementUV", m.uv)]
        if m.normals is not None:
            e = self._layer(r, "LayerElementNormal", "", "ByPolygonVertex", "Direct")
            e.add("Normals", np.asarray(m.normals, float).ravel())
        if m.uv is not None:
            e = self._layer(r, "LayerElementUV", "UVMap", "ByPolygonVertex", "IndexToDirect")
            uv, back = np.unique(np.asarray(m.uv, float), axis=0, return_inverse=True)
            e.add("UV", uv.ravel())
            e.add("UVIndex", back.ravel().astype(np.int32))
        if m.material is not None and len(d.materials):
            mat = np.asarray(m.material, np.int64)
            used, face = np.unique(mat, return_inverse=True)
            for u in used:
                self.link(self.materials[u] if u >= 0 else self._unset(), model)
            e = self._layer(r, "LayerElementMaterial", "", "ByPolygon", "IndexToDirect")
            e.add("Materials", face.ravel().astype(np.int32))
            layer.append(("LayerElementMaterial", mat))
        whole = Rec("Layer", _I32(0))
        whole.add("Version", _I32(100))
        for kind, there in layer:
            if there is not None:
                e = whole.add("LayerElement")
                e.add("Type", kind)
                e.add("TypedIndex", _I32(0))
        r.inside.append(whole)
        if self.moving and pts.ndim == 3 and not still(pts):
            self._shapes(geo, n.name, pts)
        elif m.shapes:
            self._named_shapes(geo, n.name, m.shapes)
        if m.skin is not None:
            self._skin(geo, model, n.name, m.skin, home, stand)

    @staticmethod
    def _layer(geo: Rec, kind: str, name: str, mapped: str, stored: str) -> Rec:
        e = geo.add(kind, _I32(0))
        e.add("Version", _I32(101))
        e.add("Name", name)
        e.add("MappingInformationType", mapped)
        e.add("ReferenceInformationType", stored)
        return e

    def _unset(self) -> int:
        """The material of faces that have none: FBX has no way to leave one out."""
        if not self.plain:
            self.plain = self._material(Material("no_material"))
        return self.plain

    def _blend(self, geo: int, name: str) -> int:
        blend, r = self.object("Deformer", name, "BlendShape")
        r.add("Version", _I32(100))
        self.link(blend, geo)
        return blend

    def _shape(self, blend: int, label: str, at: np.ndarray, delta: np.ndarray) -> int:
        """One blend shape, at weight 0: its channel's id."""
        shape, r = self.object("Geometry", label, "Shape")
        r.add("Version", _I32(100))
        r.add("Indexes", at.astype(np.int32))
        r.add("Vertices", delta.ravel())
        channel, r = self.object("Deformer", label, "BlendShapeChannel", "SubDeformer")
        r.add("Version", _I32(100))
        r.add("DeformPercent", 0.0)
        r.add("FullWeights", np.array([100.0]))
        self.link(shape, channel)
        self.link(channel, blend)
        return channel

    def _named_shapes(self, geo: int, name: str, shapes: dict) -> None:
        blend = self._blend(geo, name)
        for label, (at, delta) in shapes.items():
            self._shape(blend, label, np.asarray(at), np.asarray(delta, float))

    def _shapes(self, geo: int, name: str, pts: np.ndarray) -> None:
        blend = self._blend(geo, name)
        for f in range(1, len(pts)):
            delta = pts[f] - pts[0]
            at = np.flatnonzero(np.abs(delta).max(1) > 0)
            if not len(at):
                continue
            channel = self._shape(blend, f"{name}_{self.d.frames[f]:g}", at, delta[at])
            near = slice(max(f - 1, 0), f + 2)
            t = self.times[near]
            v = np.where(np.arange(len(pts))[near] == f, 100.0, 0.0)
            self._curves(channel, "DeformPercent", "DeformPercent", [("DeformPercent", t, v)])

    def _skin(self, geo: int, model: int, name: str, s: Skin, home: np.ndarray, stand: np.ndarray) -> None:
        sk, ids = self.d.nodes[s.skeleton].skeleton(), self.joints[s.skeleton]
        bind = home @ sk.bind
        skin, r = self.object("Deformer", name, "Skin")
        r.add("Version", _I32(101))
        r.add("Link_DeformAcuracy", 50.0)
        self.link(skin, geo)
        joints, weights = np.asarray(s.joints), np.asarray(s.weights, float)
        vertex = np.repeat(np.arange(len(joints)), joints.shape[1])
        on = weights.ravel() > 0
        vertex, joint, weight = vertex[on], joints.ravel()[on], weights.ravel()[on]
        for j in np.unique(joint):
            pick = joint == j
            v, back = np.unique(vertex[pick], return_inverse=True)  # a joint named twice for one point counts once
            c, r = self.object("Deformer", sk.names[j], "Cluster", "SubDeformer")
            r.add("Version", _I32(100))
            r.add("UserData", "", "")
            r.add("Indexes", v.astype(np.int32))
            r.add("Weights", np.bincount(back.ravel(), weight[pick]))
            r.add("Transform", (np.linalg.inv(bind[j]) @ stand).T.ravel())
            r.add("TransformLink", bind[j].T.ravel())
            self.link(c, skin)
            self.link(ids[j], c)
        self._pose(name, [(model, stand), *zip(ids, bind, strict=True)])

    def _pose(self, name: str, poses: list[tuple[int, np.ndarray]]) -> None:
        _, r = self.object("Pose", name, "BindPose")
        r.add("Type", "BindPose")
        r.add("Version", _I32(100))
        r.add("NbPoseNodes", _I32(len(poses)))
        for k, at in poses:
            q = r.add("PoseNode")
            q.add("Node", k)
            q.add("Matrix", at.T.ravel())
