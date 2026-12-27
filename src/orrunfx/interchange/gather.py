# SPDX-License-Identifier: GPL-3.0-or-later
"""What the engine holds, as a :class:`~orrunfx.interchange.model.Doc`: the recorded frames (or the frame it is on), the
displayed node, characters with their skeletons, and the render camera.

Recorded simulations go through the recorder's own USD writer and are read back, so every format gets exactly what
the USD cache holds and there is one place that says what a recording looks like.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import usd_io
from .model import (Camera, Curves, Doc, InterchangeError, Material, Mesh, MeshFrames, Node, Points, Skeleton, Skin)

FIELD_CELLS = 192  # cells along a displayed field's longest side when it is meshed for export
FILM = 36.0  # mm: the width of the film a render camera is written with


def gather(engine: Any, start: int | None = None, end: int | None = None, bones: bool = True,
           report: Callable[[int, int, str], None] = lambda *_: None) -> Doc:
    """The shot from frame ``start`` to ``end`` (default: every recorded frame, else the one the engine is on).
    ``bones``: a character goes out as its rest mesh bound to a moving skeleton; otherwise its simulated skin does."""
    rec = _recording(engine, start, end)
    if rec is not None:
        doc = _recorded(rec, engine.scene)
        if bones:
            _bind_characters(doc, engine.scene, rec.frames)
    else:
        a = 0 if start is None else start
        doc = Doc(frames=np.arange(a, (a if end is None else end) + 1, dtype=float), fps=float(engine.scene.settings.fps))
    _paint(doc, engine.scene, rec)
    report(1, 3, "reading the displayed node")
    _displayed(doc, engine)
    fx = [k for k in engine.effect_outputs() if k != (engine.scene.graph or {}).get("display")]
    if fx:
        doc.notes.append(f"{', '.join(fx)}: effects stay in Orrastra; render them here and lay them over")
    report(2, 3, "reading the camera")
    _camera(doc, engine.scene)
    return doc


def _recording(engine, start: int | None, end: int | None):
    """A recorder that holds only the wanted frames, or None in a scene without a simulation."""
    from ..core.cache import CacheRecorder

    if not engine.scene.object_names():
        return None
    src = engine.recorder
    if src is None or not len(src.frames):
        src = CacheRecorder()
        src.record(engine._ensure_sim())
    ids = src.frame_numbers()
    a = ids[0] if start is None else start
    b = ids[-1] if end is None else end
    at = [k for k, f in enumerate(ids) if a <= f <= b]
    if len(at) != b - a + 1:
        have = f"{ids[0]} to {ids[-1]}"
        raise InterchangeError(f"frames {a} to {b} are not all recorded (recorded: {have}); bake or record them first")
    out = CacheRecorder()
    out.frames, out.fps, out.faces = _Some(src.frames, at), src.fps, src.faces
    for k in ("sheet_faces", "cloth_faces", "cloth_parts", "cloth_rest"):
        if hasattr(src, k):
            setattr(out, k, getattr(src, k))
    return out


class _Some:
    """Some of a recording's frames, each loaded when it is asked for (a recording may be larger than memory)."""

    def __init__(self, frames, at: list[int]):
        self.frames, self.at = frames, at

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, i):
        return [self.frames[k] for k in self.at[i]] if isinstance(i, slice) else self.frames[self.at[i]]

    def __iter__(self):
        return (self.frames[k] for k in self.at)


def _recorded(rec, scene) -> Doc:
    with tempfile.TemporaryDirectory(prefix="orrunfx-export-") as tmp:
        p = Path(tmp) / "shot.usdc"
        rec.write_usda(str(p), scene)
        doc = usd_io.read(p, fps=rec.fps)
    a, b = rec.frames[0]["frame"], rec.frames[-1]["frame"]
    if len(doc.frames) == 1:  # nothing moved, or one frame was asked for: a file with one sample names no frame
        doc.frames = np.arange(a, b + 1, dtype=float)
    return doc


def _named(doc: Doc, name: str) -> int | None:
    return next((i for i, n in enumerate(doc.nodes) if n.name == name), None)


def _bind_characters(doc: Doc, scene, frames) -> None:
    """Replace each character's per-frame skin by its rest mesh bound to its skeleton."""
    from ..character import armory, wardrobe
    from ..core.cache import _unique_idents, uncovered
    from ..solvers.character import load_character

    for c in getattr(scene, "characters", None) or []:
        ident = _unique_idents([c.name])[0]
        rig, skin = _named(doc, f"{ident}_rig"), _named(doc, f"{ident}_skin")
        if rig is None or skin is None or not isinstance(doc.nodes[rig].data, Skeleton):
            continue
        try:
            ch = load_character(c)
        except Exception as e:  # noqa: BLE001 - its simulated skin is still there
            doc.notes.append(f"{c.name}: its character file cannot be read ({e}); its skin is written frame by frame")
            continue
        b = ch.body
        skeleton = doc.nodes[rig].skeleton()
        joints = skeleton.names
        if b.joint_indices is None or b.joint_weights is None or len(joints) != len(ch.skeleton.joints):
            doc.notes.append(f"{c.name}: no skin weights; its skin is written frame by frame")
            continue
        skeleton.names = list(ch.skeleton.joints)
        w = np.asarray(b.joint_weights, float)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-30)
        uv = None if b.uvs is None or len(b.uvs) != len(b.face_indices) else np.asarray(b.uvs, float)
        counts, indices = np.asarray(b.face_counts, np.int64), np.asarray(b.face_indices, np.int64)
        try:
            worn = wardrobe.make(c.package, c.outfit) if c.outfit else None
        except (OSError, ValueError, KeyError, TypeError, IndexError):  # it isn't in the recording either
            worn = None
        try:
            plates = armory.make(c.package, c.armor, c.outfit) if c.armor else None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            plates = None
        under = [x.hidden for x in (worn, plates) if x is not None]
        if under:  # the skin under the clothes stays out, as in the views
            hidden = np.any(under, axis=0)
            if uv is not None:
                uv = uv[np.repeat(~np.logical_and.reduceat(hidden[indices], np.cumsum(counts) - counts), counts)]
            counts, indices = uncovered((counts, indices), hidden)
            doc.notes.append(f"{c.name}: the {'clothes' if plates is None else 'armor' if worn is None else 'clothes and armor'} are written frame by frame")
        doc.nodes[skin].data = Mesh(np.asarray(b.points, float), counts, indices, uv,
                                    skin=Skin(rig, np.asarray(b.joint_indices, np.int64), w))
        doc.notes.append(f"{c.name}: written as a skeleton and skin weights, without the simulated movement of its flesh")


# -- looks ----------------------------------------------------------------------------------------------------------
def _paint(doc: Doc, scene, rec=None) -> None:
    """Give each object the plain colour, metal and roughness of its physical material."""
    from ..core.cache import _ident, linear, outfit_pieces
    from ..core.lighting_commands import scene_look

    look = scene_look(scene)
    named: dict[str, str] = {b.name: "plastic" for b in scene.rigid_boxes}
    named |= {b.name: b.material for b in getattr(scene, "breakables", [])}
    named |= {s.name: s.material for s in scene.metal_sheets}
    named |= {g.name: g.panels[0].material for g in scene.garments if g.panels}
    named |= {s.name: s.material for s in getattr(scene, "straps", [])}
    named |= {f"{c.name}_skin": "skin" for c in getattr(scene, "characters", [])}
    worn = outfit_pieces(scene)
    named |= {k: k for k in worn}
    parts = dict(getattr(rec, "cloth_parts", {}))
    from ..core.cache import stones_of

    for name, (_who, hide, bare) in stones_of(scene, getattr(rec, "faces", {})).items():  # files that keep no colour a point get the stones sorted by theirs
        named[name] = name
        worn[name], parts[name] = hide.palette(bare)
    by_ident = {_ident(k): v for k, v in named.items()}
    known: dict[str, int] = {}
    for i, n in enumerate(doc.nodes):
        if not isinstance(n.data, Mesh) or n.data.material is not None:
            continue
        up, name = i, None
        while up >= 0 and name is None:
            name = by_ident.get(doc.nodes[up].name)
            up = doc.nodes[up].parent
        if not name:
            continue
        uses = np.zeros(len(n.data.counts), np.int64)
        looks = worn.get(name, {"": (name, None, None)})
        for part, ids in parts.get(name, {"": slice(None)}).items():
            key = f"{name} {part}".strip()
            if key not in known:
                known[key] = len(doc.materials)
                fabric, colour, rough = looks.get(part, looks[""])
                mat = _plain(key, look.material(fabric))
                if colour is not None:
                    mat = replace(mat, colour=linear(colour))
                doc.materials.append(mat if rough is None else replace(mat, roughness=rough))
            uses[ids] = known[key]
        n.data.material = uses


def _plain(name: str, m) -> Material:
    get = lambda k, other: getattr(m, k, other)  # noqa: E731
    r, g, b = (float(x) for x in tuple(get("base_color", (0.8, 0.8, 0.8)))[:3])
    return Material(name, (r, g, b), float(get("metallic", 0.0)), float(get("roughness", 0.5)))


# -- the displayed node -----------------------------------------------------------------------------------------------
def _displayed(doc: Doc, engine) -> None:
    from ..core import nodegraph as G

    graph = engine.scene.graph or {}
    disp = graph.get("display")
    if not disp or disp not in graph.get("nodes", {}):
        return
    shown = {s.type for s in G.Graph(graph).type_of(disp).outputs}
    if not shown & {"geometry", "field"}:
        return  # objects: the simulation's own, which are already here
    got: list = []
    last = None
    for f in doc.frames:
        key = engine.node_key(disp, float(f), graph)
        if not got or not key or key != last:
            got.append(_shape_at(engine, disp, float(f), doc))
        else:
            got.append(got[-1])
        last = key
    kinds = {k: [g[k] for g in got] for k in ("mesh", "lines", "dots")}
    if any(m is not None for m in kinds["mesh"]):
        ms = [m if m is not None else Mesh(np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int)) for m in kinds["mesh"]]
        doc.add(Node(disp, -1, np.eye(4), _joined(ms)))
    lines = [x for x in kinds["lines"] if x is not None]
    if lines:
        if len(lines) == len(got) and all(np.array_equal(x.counts, lines[0].counts) for x in lines):
            p = np.stack([x.points for x in lines])
            doc.add(Node(f"{disp}_lines", -1, np.eye(4), Curves(p if len(p) > 1 else p[0], lines[0].counts, lines[0].widths)))
        else:
            doc.add(Node(f"{disp}_lines", -1, np.eye(4), lines[0]))
            doc.notes.append(f"{disp}: its lines change in number; the first frame is written")
    if any(x is not None for x in kinds["dots"]):
        dots = [x if x is not None else Points(np.zeros((0, 3))) for x in kinds["dots"]]
        parts = [np.asarray(x.points) for x in dots]
        if len({len(x) for x in parts}) == 1:
            doc.add(Node(f"{disp}_points", -1, np.eye(4), Points(np.stack(parts) if len(parts) > 1 else parts[0],
                                                                 dots[0].widths)))
        else:  # one size for all of them: a list of sizes holds only while the count does
            sizes = np.concatenate([np.broadcast_to(x.widths, len(p)) for x, p in zip(dots, parts, strict=True)])
            if np.ptp(sizes) > 1e-9:
                doc.notes.append(f"{disp}: its points change in number, so they are written with one average size")
            doc.add(Node(f"{disp}_points", -1, np.eye(4), Points(parts, float(sizes.mean()))))


def _joined(ms: list[Mesh]) -> Mesh | MeshFrames:
    a = ms[0]
    if all(m is a for m in ms):
        return a
    if all(np.array_equal(m.counts, a.counts) and np.array_equal(m.indices, a.indices) and m.points.shape == a.points.shape
           for m in ms):
        return Mesh(np.stack([m.points for m in ms]), a.counts, a.indices, a.uv, None, a.material)
    return MeshFrames(ms)


def _shape_at(engine, disp: str, frame: float, doc: Doc) -> dict:
    f = engine.field(disp, frame=frame)
    if f is not None:
        from ..core.field_nodes import field_geometry

        geo = field_geometry(f, FIELD_CELLS, quads=True, who=disp)
    else:
        from ..core.instances import real

        geo = real(engine.geometry(disp, frame=frame))  # copies as the shapes they stand for
    return shapes_of(geo, doc.materials)


def shapes_of(geo, materials: list[Material]) -> dict:
    """A Geometry's faces, open lines and loose points, each as interchange data (None where it has none).
    New materials it names are added to ``materials``."""
    P = np.asarray(geo.P, float)
    size = np.diff(geo.prim_start)
    closed = np.asarray(geo.prim_closed, bool)
    face, line = closed & (size >= 3), ~closed & (size >= 2)
    out: dict[str, Any] = {"mesh": None, "lines": None, "dots": None}
    corner_prim = np.repeat(np.arange(len(size)), size)
    vp = np.asarray(geo.vertex_point, np.int64)
    wide = 2.0 * np.asarray(geo.read("point", "pscale"), float).reshape(-1) if geo.has_attrib("point", "pscale") else None
    if face.any():
        at = face[corner_prim]
        used, idx = np.unique(vp[at], return_inverse=True)
        uv = np.asarray(geo.read("vertex", "uv"), float).reshape(len(vp), -1)[at][:, :2] if geo.has_attrib("vertex", "uv") else None
        n = None
        if geo.has_attrib("vertex", "N"):
            n = np.asarray(geo.read("vertex", "N"), float)[at]
        elif geo.has_attrib("point", "N"):
            n = np.asarray(geo.read("point", "N"), float)[vp[at]]
        out["mesh"] = Mesh(P[used], size[face], idx, uv, n, _materials_of(geo, face, materials))
    if line.any():
        ids = vp[line[corner_prim]]
        w = 0.001 if wide is None else wide[ids]
        out["lines"] = Curves(P[ids], size[line], w)
    loose = np.ones(len(P), bool)
    loose[vp] = False
    if loose.any():
        out["dots"] = Points(P[loose]) if wide is None else Points(P[loose], wide[loose])
    return out


def _materials_of(geo, face: np.ndarray, materials: list[Material]) -> np.ndarray | None:
    from ..core.file_nodes import face_materials
    from ..look import material

    if not any(geo.has_attrib("prim", k) for k in ("material", "file_material", "look")):
        return None
    which, found = face_materials(geo)
    if geo.has_attrib("prim", "look"):  # a material made of nodes: a plain one of about its colour
        from ..render.look_scene import shown_colours

        keys = np.asarray(geo.read("prim", "look"), object).reshape(-1)
        which = which.copy()
        for key, c in shown_colours(geo).items():
            which[keys == key] = len(found)
            found.append((key, Material(f"nodes_{key[:6]}", colour=tuple(float(x) ** 2.2 for x in c))))
    table = []
    for name, m in found:
        if m is None:
            m = _plain(name, material(name))
        same = (k for k, x in enumerate(materials) if x.name == m.name and x.colour == m.colour
                and (x.images is m.images or not (x.images or m.images)))
        k = next(same, None)
        if k is None:
            k = len(materials)
            materials.append(m)
        table.append(k)
    return np.array([*table, -1], np.int64)[which[face]]


# -- the camera -----------------------------------------------------------------------------------------------------
def _camera(doc: Doc, scene) -> None:
    from ..core.render_camera import camera_at, camera_of, matrix_of as look_matrix, moves

    if scene.render.camera is None and not camera_of(scene, float(doc.frames[0])):
        doc.notes.append("no camera: the render settings use the viewport's view")
        return
    seen = (camera_at(scene, float(f)) for f in (doc.frames if moves(scene) else doc.frames[:1]))
    cams = [c for c in seen if c is not None]
    m = np.stack([look_matrix(c) for c in cams])
    wide, tall = cams[0].get("size") or (scene.render.width, scene.render.height)  # (one film back: the first camera's)
    high = FILM * tall / wide
    focal = np.array([0.5 * high / np.tan(0.5 * np.radians(c.get("fov", 40.0))) for c in cams])
    if len(cams) == 1:
        m, focal = m[0], float(focal[0])
    elif np.ptp(focal) == 0:
        focal = float(focal[0])
    doc.add(Node("render_camera", -1, m, Camera(focal, FILM, high)))


__all__ = ["gather", "shapes_of"]
