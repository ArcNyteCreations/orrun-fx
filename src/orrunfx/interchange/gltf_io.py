# SPDX-License-Identifier: GPL-3.0-or-later
"""glTF 2.0 (.gltf, .glb) to and from a :class:`~orrunfx.interchange.model.Doc`.

glTF is metres and Y up, and holds triangles only. It has no vertex cache, so a mesh whose points move is written as
one morph target a frame, switched on in turn; both directions understand that. Points and curves whose count changes
cannot be said in glTF: the first frame is written and the doc's notes say so.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

from . import images
from .files import replace_file
from .model import (Y_UP_TO_Z_UP, Camera, Curves, Doc, Image, InterchangeError, Material, Mesh, Node, Points, Skeleton,
                    Skin, first_faces, matrix_of, still, triangles, trs)

DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
READS = {"KHR_texture_transform", "KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_mesh_quantization"}
MAX_FRAMES = 100_000


# -- writing --------------------------------------------------------------------------------------------------------
class _Out:
    def __init__(self) -> None:
        self.blob = bytearray()
        self.g: dict = {"asset": {"version": "2.0", "generator": "Orrastra"}, "bufferViews": [], "accessors": []}

    def view(self, data: bytes, target: int = 0) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        v = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.blob += data
        self.g["bufferViews"].append(v)
        return len(self.g["bufferViews"]) - 1

    def array(self, a, kind: str, dtype=np.float32, target: int = 0, bounds: bool = False) -> int:
        a = np.ascontiguousarray(np.asarray(a, dtype))
        code = next(c for c, d in DTYPES.items() if d is dtype)
        acc = {"bufferView": self.view(a.tobytes(), target), "componentType": code, "count": len(a), "type": kind}
        if bounds:
            flat = a.reshape(len(a), -1)
            acc["min"], acc["max"] = flat.min(0).tolist(), flat.max(0).tolist()
        self.g["accessors"].append(acc)
        return len(self.g["accessors"]) - 1

    def item(self, group: str, value: dict) -> int:
        self.g.setdefault(group, []).append(value)
        return len(self.g[group]) - 1


def write(doc: Doc, path: str | Path) -> list[str]:
    """Write ``doc`` as .glb (one file) or .gltf (with a .bin and its images beside it). Returns the notes."""
    path = Path(path)
    binary = path.suffix.lower() == ".glb"
    d = doc.in_basis(Y_UP_TO_Z_UP.T)
    notes: list[str] = []
    o = _Out()
    g = o.g
    times = None
    if len(d.frames) > 1:
        times = o.array((d.frames - d.frames[0]) / d.fps, "SCALAR", bounds=True)
    g["extras"] = {"fps": float(d.fps), "start_frame": float(d.frames[0])}
    channels: list[dict] = []
    samplers: list[dict] = []

    def animate(node: int, what: str, values, kind: str) -> None:
        samplers.append({"input": times, "output": o.array(values, kind), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": what}})

    def place(node: int, m: np.ndarray) -> None:
        t, q, s = trs(m)
        for key, v, rest, kind in (("translation", t, 0.0, "VEC3"), ("rotation", q, [0, 0, 0, 1.0], "VEC4"),
                                   ("scale", s, 1.0, "VEC3")):
            first = v if v.ndim == 1 else v[0]
            if not np.array_equal(first, np.broadcast_to(rest, first.shape)):
                g["nodes"][node][key] = first.tolist()
            if v.ndim == 2 and times is not None and not still(v):
                animate(node, key, v, kind)

    _materials(o, d, path, binary, notes)
    d.nodes = first_faces(d, "glTF", notes)
    rows: list[dict] = [{"name": n.name} for n in d.nodes]
    g["nodes"] = rows
    joint_nodes: dict[int, list[int]] = {}
    for i, n in enumerate(d.nodes):
        place(i, np.asarray(n.matrix, float))
        if n.parent >= 0:
            g["nodes"][n.parent].setdefault("children", []).append(i)
        if isinstance(n.data, Skeleton):
            sk = n.data
            ids = [o.item("nodes", {"name": name}) for name in sk.names]
            joint_nodes[i] = ids
            for j, p in enumerate(sk.parents):
                g["nodes"][i if p < 0 else ids[p]].setdefault("children", []).append(ids[j])
                place(ids[j], np.asarray(sk.local, float)[..., j, :, :])
    for i, n in enumerate(d.nodes):
        if isinstance(n.data, Camera):
            fov = np.atleast_1d(n.data.fov_y())
            if not still(fov):
                notes.append(f"{n.name}: glTF has no moving lens; the first frame's is used")
            g["nodes"][i]["camera"] = o.item("cameras", {"name": n.name, "type": "perspective", "perspective": {
                "yfov": float(fov[0]), "aspectRatio": n.data.width / n.data.height, "znear": max(n.data.near, 1e-6),
                "zfar": n.data.far}})
        elif isinstance(n.data, Mesh) and len(n.data.counts):
            _mesh(o, d, i, joint_nodes, times is not None, animate)
        elif isinstance(n.data, (Points, Curves)):
            _loose(o, n, i, notes)
    skinned = {n.data.skin.skeleton for n in d.nodes if isinstance(n.data, Mesh) and n.data.skin}
    for i in joint_nodes.keys() - skinned:  # only a skin says which nodes are joints, and how they stood at rest
        _joints(o, i, d.nodes[i].name, joint_nodes[i], np.linalg.inv(d.nodes[i].skeleton().bind))
    g["scenes"] = [{"nodes": [i for i, n in enumerate(d.nodes) if n.parent < 0]}]
    g["scene"] = 0
    if channels:
        g["animations"] = [{"name": "shot", "channels": channels, "samplers": samplers}]
    for k in ("nodes", "bufferViews", "accessors"):  # glTF does not allow empty lists
        if not g[k]:
            del g[k]
    if not g["scenes"][0]["nodes"]:
        del g["scenes"][0]["nodes"]
    _save(o, path, binary)
    return notes


def _save(o: _Out, path: Path, binary: bool) -> None:
    g, blob = o.g, bytes(o.blob) + b"\0" * (-len(o.blob) % 4)
    if blob:
        whole: dict = {"byteLength": len(blob)}
        g["buffers"] = [whole]
    if not binary:
        side = path.with_suffix(".bin")
        if blob:
            g["buffers"][0]["uri"] = quote(side.name)
            replace_file(side, blob)
        replace_file(path, json.dumps(g, allow_nan=False).encode())
        return
    text = json.dumps(g, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    parts = [struct.pack("<II", len(text), 0x4E4F534A), text]
    if blob:
        parts += [struct.pack("<II", len(blob), 0x004E4942), blob]
    body = b"".join(parts)
    if len(body) + 12 >= 1 << 32:
        raise InterchangeError("a .glb holds at most 4 GB; export fewer frames, or use USD or Alembic")
    replace_file(path, struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body)


def _materials(o: _Out, d: Doc, path: Path, binary: bool, notes: list[str]) -> None:
    done: dict[tuple, int] = {}

    def texture(im: Image) -> dict:
        key = (im.path, im.data)
        if key not in done:
            data = images.data_of(im)
            kind = images.kind_of(data)
            if binary:
                at = o.item("images", {"name": im.name, "mimeType": "image/" + kind, "bufferView": o.view(data)})
            else:
                file = f"{path.stem}_{len(done)}.{'png' if kind == 'png' else 'jpg'}"
                replace_file(path.with_name(file), data)
                at = o.item("images", {"name": im.name, "uri": quote(file)})
            done[key] = o.item("textures", {"source": at})
        return {"index": done[key]}

    for m in d.materials:
        ims, lost = images.for_web(m.images)
        notes += lost
        m = replace(m, images=ims)
        pbr = {"baseColorFactor": [*map(float, m.colour), float(m.opacity)], "metallicFactor": float(m.metallic),
               "roughnessFactor": float(m.roughness)}
        out: dict = {"name": m.name, "pbrMetallicRoughness": pbr}
        if "colour" in m.images:
            pbr["baseColorTexture"] = texture(m.images["colour"])
        if "metal_rough" in m.images:
            pbr["metallicRoughnessTexture"] = texture(m.images["metal_rough"])
        if "normal" in m.images:
            out["normalTexture"] = texture(m.images["normal"])
        if "emission" in m.images:
            out["emissiveTexture"] = texture(m.images["emission"])
        peak = max(m.emission)
        if peak > 0:
            out["emissiveFactor"] = [float(v) / max(peak, 1.0) for v in m.emission]
            if peak > 1:
                out["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": float(peak)}}
                o.g["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        if m.opacity < 1:
            out["alphaMode"] = "BLEND"
        o.item("materials", out)


def _mesh(o: _Out, d: Doc, i: int, joint_nodes: dict, moving: bool, animate) -> None:
    n = d.nodes[i]
    m = n.data
    assert isinstance(m, Mesh)
    pts = np.asarray(m.points, float)
    base = pts if pts.ndim == 2 else pts[0]
    corner, poly = triangles(m.counts, m.indices)
    mat = np.full(len(m.counts), -1) if m.material is None else np.asarray(m.material)
    morph = moving and pts.ndim == 3 and not still(pts)
    prims = []
    for k in np.unique(mat[poly]) if len(poly) else ():
        c = corner[mat[poly] == k].ravel()
        # one glTF vertex for each different (point, uv, normal) of the corners
        cols = [np.asarray(m.indices, np.int64)[c, None]]
        for extra in (m.uv, m.normals):
            if extra is not None:
                cols.append(np.asarray(extra, np.float32)[c].view(np.int32).reshape(len(c), -1))
        _, first, back = np.unique(np.concatenate(cols, 1), axis=0, return_index=True, return_inverse=True)
        src = c[first]
        p = np.asarray(m.indices, np.int64)[src]
        at = {"POSITION": o.array(base[p], "VEC3", target=34962, bounds=True)}
        if m.normals is not None:
            nn = np.asarray(m.normals, float)[src]
            length = np.linalg.norm(nn, axis=1, keepdims=True)
            at["NORMAL"] = o.array(np.where(length > 0, nn / np.where(length > 0, length, 1), [0, 0, 1.0]), "VEC3",
                                   target=34962)
        if m.uv is not None:
            uv = np.asarray(m.uv, float)[src]
            at["TEXCOORD_0"] = o.array(np.stack([uv[:, 0], 1 - uv[:, 1]], 1), "VEC2", target=34962)
        if m.skin is not None:
            _skin_attributes(o, at, m.skin, p)
        prim = {"attributes": at, "indices": o.array(back.ravel(), "SCALAR", np.uint32, 34963)}
        if k >= 0:
            prim["material"] = int(k)
        if morph:
            prim["targets"] = [{"POSITION": o.array(f[p] - base[p], "VEC3", target=34962, bounds=True)} for f in pts[1:]]
        prims.append(prim)
    if not prims:
        return
    mesh: dict = {"name": n.name, "primitives": prims}
    if morph:
        mesh["weights"] = [0.0] * (len(pts) - 1)
        animate(i, "weights", np.eye(len(pts))[:, 1:].ravel(), "SCALAR")
    g = o.g["nodes"][i]
    g["mesh"] = o.item("meshes", mesh)
    if m.skin is not None:
        sk = d.nodes[m.skin.skeleton].skeleton()
        ibm = np.linalg.inv(sk.bind) @ m.skin.bind
        g["skin"] = _joints(o, m.skin.skeleton, "", joint_nodes[m.skin.skeleton], ibm)


def _joints(o: _Out, skeleton: int, name: str, nodes: list[int], ibm: np.ndarray) -> int:
    skin = {"joints": nodes, "skeleton": skeleton,
            "inverseBindMatrices": o.array(np.swapaxes(ibm, 1, 2).reshape(-1, 16), "MAT4")}
    return o.item("skins", {"name": name, **skin} if name else skin)


def _skin_attributes(o: _Out, at: dict, skin: Skin, p: np.ndarray) -> None:
    j, w = np.asarray(skin.joints)[p], np.asarray(skin.weights, float)[p]
    order = np.argsort(-w, axis=1, kind="stable")[:, :8]  # the 8 strongest: two glTF sets
    j, w = np.take_along_axis(j, order, 1), np.take_along_axis(w, order, 1)
    sets = 1 if w.shape[1] <= 4 or not w[:, 4:].any() else 2
    pad = max(0, 4 * sets - w.shape[1])
    j, w = np.pad(j, ((0, 0), (0, pad)))[:, :4 * sets], np.pad(w, ((0, 0), (0, pad)))[:, :4 * sets]
    total = w.sum(1, keepdims=True)
    w = w / np.where(total > 0, total, 1)
    j = np.where(w > 0, j, 0)
    for s in range(sets):
        at[f"JOINTS_{s}"] = o.array(j[:, 4 * s:4 * s + 4], "VEC4", np.uint16, 34962)
        at[f"WEIGHTS_{s}"] = o.array(w[:, 4 * s:4 * s + 4], "VEC4", target=34962)


def _loose(o: _Out, n: Node, i: int, notes: list[str]) -> None:
    """Points as glTF points, curves as line strips; still only."""
    d = n.data
    assert isinstance(d, (Points, Curves))
    pts = d.points
    if isinstance(pts, list) or np.ndim(pts) == 3:
        if len(pts) > 1:
            notes.append(f"{n.name}: glTF cannot hold moving points or curves; the first frame is written")
        pts = pts[0] if len(pts) else np.zeros((0, 3))
    pts = np.asarray(pts, float)
    if not len(pts):
        return
    at = {"POSITION": o.array(pts, "VEC3", target=34962, bounds=True)}
    if isinstance(d, Points):
        prims = [{"attributes": at, "mode": 0}]
    else:
        ends = np.cumsum(d.counts)
        prims = [{"attributes": at, "mode": 3, "indices": o.array(np.arange(e - c, e), "SCALAR", np.uint32, 34963)}
                 for c, e in zip(d.counts, ends, strict=True) if c > 1]
    if prims:
        o.g["nodes"][i]["mesh"] = o.item("meshes", {"name": n.name, "primitives": prims})


# -- reading --------------------------------------------------------------------------------------------------------
def read(path: str | Path, fps: float | None = None, clip: str | None = None) -> Doc:
    """A .gltf or .glb as a Doc, its animation sampled once a frame. ``fps`` None uses the rate Orrastra wrote in the
    file, else 24. ``clip`` None plays every clip together (tools write one for each object); where two move the same
    thing the first is used."""
    path = Path(path)
    try:
        return _Reader(path, fps, clip).doc()
    except InterchangeError:
        raise
    except OSError as e:
        raise InterchangeError(f"{path.name}: {e.strerror or e}") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, struct.error, RecursionError) as e:
        raise InterchangeError(f"{path.name} is not a glTF file this can read ({type(e).__name__}: {e})") from None


class _Reader:
    def __init__(self, path: Path, fps: float | None, clip: str | None):
        self.path, self.clip = path, clip
        raw = path.read_bytes()
        self.chunk = b""
        if raw[:4] == b"glTF":
            at, text = 12, None
            while at + 8 <= len(raw):
                size, kind = struct.unpack_from("<II", raw, at)
                body = raw[at + 8:at + 8 + size]
                if len(body) != size:
                    raise InterchangeError(f"{path.name} is cut short")
                if kind == 0x4E4F534A and text is None:
                    text = body
                elif kind == 0x004E4942 and not self.chunk:
                    self.chunk = body
                at += 8 + size
            if text is None:
                raise InterchangeError(f"{path.name} is cut short")
            raw = text
        self.g = json.loads(raw.decode("utf-8-sig"))
        if str(self.g["asset"]["version"]).split(".")[0] != "2":
            raise InterchangeError(f"{path.name}: only glTF 2 is read, this is {self.g['asset']['version']}")
        missing = set(self.g.get("extensionsRequired", ())) - READS
        if missing:
            raise InterchangeError(f"{path.name} needs {', '.join(sorted(missing))}, which is not read here; export it "
                                   "without mesh or texture compression")
        extras = self.g.get("extras") or {}
        own = extras.get("fps") if isinstance(extras, dict) else None
        self.fps = float(fps or own or 24.0)
        if not 0 < self.fps <= 1000:
            raise InterchangeError("the frame rate must be from 0 to 1000")
        self.start = float(extras.get("start_frame", 0.0)) if own else 0.0
        self.buffers = [self._uri(b["uri"]) if "uri" in b else self.chunk for b in self.g.get("buffers", ())]

    def _file(self, uri: str) -> Path:
        """The file beside the scene that ``uri`` names (never one outside its folder)."""
        root = self.path.resolve().parent
        p = (root / unquote(uri)).resolve()
        if "://" in uri or not p.is_relative_to(root):
            raise InterchangeError(f"{self.path.name} points at {uri}, which is outside its own folder")
        return p

    def _uri(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        f = self._file(uri)
        if not f.is_file():
            raise InterchangeError(f"{self.path.name}: its file {unquote(uri)} is missing")
        return f.read_bytes()

    def _part(self, view: int, offset: int, dtype, width: int, count: int) -> np.ndarray:
        v = self.g["bufferViews"][view]
        size = np.dtype(dtype).itemsize * width
        stride = v.get("byteStride") or size
        data = self.buffers[v["buffer"]]
        at = v.get("byteOffset", 0) + offset
        if min(count, at, stride - size) < 0 or (count and at + stride * (count - 1) + size > len(data)):
            raise InterchangeError(f"{self.path.name} is cut short")
        if not count:
            return np.zeros((0, width), dtype)
        return np.ndarray((count, width), dtype, data, at, (stride, np.dtype(dtype).itemsize)).copy()

    def array(self, i: int) -> np.ndarray:
        """Accessor ``i`` as (count, width): normalized integers as floats, sparse values put in."""
        a = self.g["accessors"][i]
        dtype, width, n = DTYPES[a["componentType"]], WIDTHS[a["type"]], int(a["count"])
        if "bufferView" in a:
            out = self._part(a["bufferView"], a.get("byteOffset", 0), dtype, width, n)
        elif n > 50_000_000 or n < 0:
            raise InterchangeError(f"{self.path.name}: an array is too long")
        else:
            out = np.zeros((n, width), dtype)
        sp = a.get("sparse")
        if sp:
            at, val = sp["indices"], sp["values"]
            idx = self._part(at["bufferView"], at.get("byteOffset", 0), DTYPES[at["componentType"]], 1, sp["count"])
            out[idx.ravel()] = self._part(val["bufferView"], val.get("byteOffset", 0), dtype, width, sp["count"])
        if a.get("normalized") and out.dtype.kind in "iu":
            out = np.maximum(out.astype(np.float32) / np.iinfo(str(out.dtype)).max, -1.0)
        return out

    def doc(self) -> Doc:
        nodes = self.g.get("nodes", [])
        self.doc_ = d = Doc(fps=self.fps)
        self.uneven: set[int] = set()  # materials whose pictures are placed differently
        self._animation(d)
        for m in self.g.get("materials", ()):
            d.materials.append(self._material(m))
        parent = np.full(len(nodes), -1)
        for i, n in enumerate(nodes):
            for c in n.get("children", ()):
                if parent[c] >= 0 or c == i:
                    raise InterchangeError(f"{self.path.name}: a node has two parents")
                parent[c] = i
        scenes = self.g.get("scenes")
        roots = scenes[self.g.get("scene", 0)].get("nodes", []) if scenes else np.flatnonzero(parent < 0).tolist()
        order, todo, seen = [], list(reversed(roots)), set()
        while todo:  # parents before children, without recursion
            i = todo.pop()
            if i in seen:
                raise InterchangeError(f"{self.path.name}: its nodes form a loop")
            seen.add(i)
            order.append(i)
            todo += reversed(nodes[i].get("children", ()))
        self.at = {}
        joints = {j for s in self.g.get("skins", ()) for j in s["joints"]}
        for i in order:
            n = nodes[i]
            p = int(parent[i])
            self.at[i] = d.add(Node(str(n.get("name") or f"node_{i}"), self.at[p] if p in self.at else -1, self._local(i)))
            if "camera" in n:
                d.nodes[-1].data = self._camera(self.g["cameras"][n["camera"]])
        skins = [self._skeleton(d, s) for s in self.g.get("skins", ())]
        for i in order:
            n = nodes[i]
            if "mesh" in n:
                self._mesh(d, i, n, skins)
        out = d.in_basis(Y_UP_TO_Z_UP)
        return _without_joints(out, {self.at[j] for j in joints if j in self.at})

    # animation
    def _animation(self, d: Doc) -> None:
        self.tracks: dict[tuple[int, str], tuple] = {}
        end, begin = 0.0, np.inf
        clips = {str(a.get("name") or f"clip_{k}"): a for k, a in enumerate(self.g.get("animations", ()))}
        d.clips = list(clips)
        if self.clip is not None and self.clip not in clips:
            raise InterchangeError(f"{self.path.name} has no clip {self.clip!r}; it has: {', '.join(clips) or 'none'}")
        hidden = {}
        for name, a in clips.items() if self.clip is None else [(self.clip, clips[self.clip])]:
            for c in a["channels"]:
                node = c["target"].get("node")
                if node is None:
                    continue
                if (node, c["target"]["path"]) in self.tracks:
                    hidden[name] = True
                    continue
                s = a["samplers"][c["sampler"]]
                t = self.array(s["input"]).ravel().astype(float)
                if not len(t) or not np.isfinite(t).all() or (np.diff(t) < 0).any():
                    raise InterchangeError(f"{self.path.name}: an animation's times are out of order")
                self.tracks[node, c["target"]["path"]] = (t, self.array(s["output"]).astype(float),
                                                         s.get("interpolation", "LINEAR"))
                end, begin = max(end, float(t[-1])), min(begin, float(t[0]))
        if hidden:
            d.notes.append(f"clips {', '.join(hidden)} move what an earlier clip moves; name one as the clip to read it")
        first = max(0, int(np.floor(begin * self.fps + 1e-3))) if np.isfinite(begin) else 0
        n = int(np.ceil(end * self.fps - 1e-3)) + 1 - first
        if n > MAX_FRAMES:
            raise InterchangeError(f"{self.path.name}: its animation is {n} frames long (at most {MAX_FRAMES})")
        self.t = (first + np.arange(max(n, 1))) / self.fps
        d.frames = self.start + first + np.arange(max(n, 1), dtype=float)

    def _track(self, node: int, what: str) -> np.ndarray | None:
        """A channel's value at every frame, (F, width), or None."""
        got = self.tracks.get((node, what))
        if got is None:
            return None
        t, v, how = got
        per = 3 if how == "CUBICSPLINE" else 1
        v = v.reshape(len(t), per, -1)
        if len(t) == 1:
            return np.repeat(v[:, per // 2], len(self.t), 0)
        k = np.clip(np.searchsorted(t, self.t, side="right") - 1, 0, len(t) - 2)
        h = t[k + 1] - t[k]
        u = np.clip((self.t - t[k]) / np.where(h > 0, h, 1), 0, 1)[:, None]
        if how == "STEP":
            return v[np.where(u[:, 0] >= 1 - 1e-6, k + 1, k), 0]
        a, b = v[k, per // 2], v[k + 1, per // 2]
        if how == "CUBICSPLINE":
            h = h[:, None]
            u2, u3 = u * u, u * u * u
            return ((2 * u3 - 3 * u2 + 1) * a + h * (u3 - 2 * u2 + u) * v[k, 2] + (3 * u2 - 2 * u3) * b
                    + h * (u3 - u2) * v[k + 1, 0])
        if what != "rotation":
            return a + u * (b - a)
        dot = (a * b).sum(1, keepdims=True)  # slerp, the short way
        b = np.where(dot < 0, -b, b)
        ang = np.arccos(np.clip(np.abs(dot), 0, 1))
        s = np.sin(ang)
        near = s < 1e-6
        s = np.where(near, 1, s)
        return np.where(near, a + u * (b - a), (np.sin((1 - u) * ang) * a + np.sin(u * ang) * b) / s)

    def _local(self, i: int) -> np.ndarray:
        n = self.g["nodes"][i]
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        t, q, s = (self._track(i, k) for k in ("translation", "rotation", "scale"))
        return matrix_of(np.array(n.get("translation", (0.0, 0.0, 0.0)), float) if t is None else t,
                         np.array(n.get("rotation", (0.0, 0.0, 0.0, 1.0)), float) if q is None else q,
                         np.array(n.get("scale", (1.0, 1.0, 1.0)), float) if s is None else s)

    # what nodes hold
    def _camera(self, c: dict) -> Camera:
        if c["type"] != "perspective":
            self.doc_.notes.append(f"{c.get('name', 'camera')}: an orthographic camera came in as perspective")
            return Camera()
        p = c["perspective"]
        aspect = float(p.get("aspectRatio", 16 / 9))
        cam = Camera(width=36.0, height=36.0 / aspect, near=float(p["znear"]), far=float(p.get("zfar", 10000.0)))
        cam.focal = 0.5 * cam.height / np.tan(0.5 * float(p["yfov"]))
        return cam

    def _material(self, m: dict) -> Material:
        p = m.get("pbrMetallicRoughness", {})
        c = [float(v) for v in p.get("baseColorFactor", (1, 1, 1, 1))]
        k = float(m.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
        out = Material(str(m.get("name") or "material"), (c[0], c[1], c[2]), float(p.get("metallicFactor", 1.0)),
                       float(p.get("roughnessFactor", 1.0)), c[3] if m.get("alphaMode") == "BLEND" else 1.0)
        e = [k * float(v) for v in m.get("emissiveFactor", (0, 0, 0))]
        out.emission = (e[0], e[1], e[2])
        for key, ref in (("colour", p.get("baseColorTexture")), ("metal_rough", p.get("metallicRoughnessTexture")),
                         ("normal", m.get("normalTexture")), ("emission", m.get("emissiveTexture"))):
            if ref is not None:
                src = self.g["textures"][ref["index"]].get("source")
                if src is not None:
                    out.images[key] = self._image(src)
        return out

    def _image(self, i: int) -> Image:
        im = self.g["images"][i]
        name = str(im.get("name") or f"image_{i}")
        if "bufferView" in im:
            v = self.g["bufferViews"][im["bufferView"]]
            return Image(name, data=self._part(im["bufferView"], 0, np.uint8, 1, v["byteLength"]).tobytes())
        if im["uri"].startswith("data:"):
            return Image(name, data=self._uri(im["uri"]))
        return Image(name, path=str(self._file(im["uri"])))

    def _skeleton(self, d: Doc, s: dict) -> dict:
        """A skin's joints as a skeleton node at the scene's root, holding world matrices' chain."""
        ids = [self.at[j] for j in s["joints"]]
        order = sorted(range(len(ids)), key=lambda k: ids[k])  # doc order: parents first
        rank = {ids[k]: r for r, k in enumerate(order)}
        parents, local = [], []
        for k in order:
            m = np.asarray(d.nodes[ids[k]].matrix, float)
            p = d.nodes[ids[k]].parent
            while p >= 0 and p not in rank:  # plain nodes between joints, or above the root joint
                m = np.asarray(d.nodes[p].matrix, float) @ m
                p = d.nodes[p].parent
            parents.append(rank[p] if p >= 0 else -1)
            local.append(m)
        shape = np.broadcast_shapes(*(m.shape for m in local))
        ibm = (np.swapaxes(self.array(s["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4), 1, 2)
               if "inverseBindMatrices" in s else np.repeat(np.eye(4)[None], len(ids), 0))
        if len(ibm) < len(ids):
            raise InterchangeError(f"{self.path.name}: a skin has too few bind matrices")
        sk = Skeleton([d.nodes[ids[k]].name for k in order], np.array(parents), np.linalg.inv(ibm[order]),
                      np.stack([np.broadcast_to(m, shape) for m in local], axis=-3))
        node = d.add(Node(str(s.get("name") or "skeleton"), -1, np.eye(4), sk))
        back = np.empty(len(ids), np.int64)
        back[order] = np.arange(len(ids))  # the file's joint number -> ours
        return {"node": node, "map": back}

    def _mesh(self, d: Doc, i: int, n: dict, skins: list[dict]) -> None:
        mesh = self.g["meshes"][n["mesh"]]
        name = d.nodes[self.at[i]].name
        weights = self._track(i, "weights")
        surface, loose = [], []
        for p in mesh["primitives"]:
            pos = self.array(p["attributes"]["POSITION"]).astype(float)
            idx = self.array(p["indices"]).ravel().astype(np.int64) if "indices" in p else np.arange(len(pos))
            if len(idx) and np.max(idx) >= len(pos):
                raise InterchangeError(f"{self.path.name}: {name} names a point that does not exist")
            pos = self._morphed(pos, p, mesh, n, weights)
            mode = p.get("mode", 4)
            (surface if mode in (4, 5, 6) else loose).append((p, pos, _triangle_list(idx, mode), mode))
        if surface:
            data = self._surface(surface)
            if "skin" in n:
                data.skin = self._skin(surface, skins[n["skin"]])
            self._put(d, i, name, data)
        for _p, pos, idx, mode in loose:
            pts = pos[..., idx, :]
            if mode == 0:
                self._put(d, i, name, Points(pts))
            elif mode in (2, 3):
                pts = pts[..., [*range(len(idx)), 0], :] if mode == 2 and len(idx) else pts
                self._put(d, i, name, Curves(pts, np.array([pts.shape[-2]])))
            else:
                self._put(d, i, name, Curves(pts[..., :len(idx) // 2 * 2, :], np.full(len(idx) // 2, 2)))

    def _put(self, d: Doc, i: int, name: str, data) -> None:
        """Hold ``data`` on glTF node ``i``, or on a child of it when it already holds something."""
        node = d.nodes[self.at[i]]
        if node.data is None:
            node.data = data
        else:
            d.add(Node(name, self.at[i], np.eye(4), data))

    def _morphed(self, pos: np.ndarray, p: dict, mesh: dict, n: dict, weights) -> np.ndarray:
        targets = p.get("targets", [])
        if not targets:
            return pos
        w = weights if weights is not None else np.array(n.get("weights", mesh.get("weights", [0.0] * len(targets))), float)
        if w.shape[-1] != len(targets):
            raise InterchangeError(f"{self.path.name}: a mesh has {len(targets)} shapes but {w.shape[-1]} weights")
        out = np.repeat(pos[None], len(w), 0) if w.ndim == 2 else pos.copy()
        for k, t in enumerate(targets):
            if "POSITION" in t and np.any(w[..., k]):
                delta = self.array(t["POSITION"]).astype(float)
                out += w[..., k, None, None] * delta
        return out

    def _uv_of(self, p: dict) -> np.ndarray | None:
        """A primitive's texture coordinates as its pictures use them: the set its material names, moved, turned and
        scaled as KHR_texture_transform says."""
        k = p.get("material", -1)
        m = self.g["materials"][k] if k >= 0 else {}
        pbr = m.get("pbrMetallicRoughness", {})
        refs = [r for r in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), m.get("normalTexture"),
                            m.get("emissiveTexture")) if r is not None]
        ways = []
        for r in refs or [{}]:
            x = r.get("extensions", {}).get("KHR_texture_transform", {})
            ways.append((int(x.get("texCoord", r.get("texCoord", 0))), tuple(map(float, x.get("offset", (0, 0)))),
                         float(x.get("rotation", 0)), tuple(map(float, x.get("scale", (1, 1))))))
        if any(w != ways[0] for w in ways) and k not in self.uneven:
            self.uneven.add(k)
            self.doc_.notes.append(f"material {m.get('name', k)}: its pictures lie on it in different ways; all of them "
                                   "came in as the first one does")
        which, (ox, oy), r, (sx, sy) = ways[0]
        a = p["attributes"].get(f"TEXCOORD_{which}")
        if a is None:
            return None
        u, v = self.array(a).astype(float).T[:2]
        c, s = np.cos(r), np.sin(r)
        return np.stack([c * sx * u + s * sy * v + ox, c * sy * v - s * sx * u + oy], 1)

    def _surface(self, parts: list) -> Mesh:
        shape = np.broadcast_shapes(*(pos.shape[:-2] for _p, pos, _i, _m in parts))
        pts, idx, uv, nrm, mat, at = [], [], [], [], [], 0
        coords = [self._uv_of(p) for p, *_ in parts]
        has_uv = any(t is not None for t in coords)
        # normals of moving points would be the first frame's
        has_n = all("NORMAL" in p["attributes"] for p, *_ in parts) and not shape
        for (p, pos, tri, _mode), t in zip(parts, coords, strict=True):
            pts.append(np.broadcast_to(pos, (*shape, *pos.shape[-2:])))
            idx.append(tri + at)
            at += pos.shape[-2]
            if has_uv:
                t = np.zeros((pos.shape[-2], 2)) if t is None else t
                uv.append(np.stack([t[tri, 0], 1 - t[tri, 1]], 1))
            if has_n:
                nrm.append(self.array(p["attributes"]["NORMAL"]).astype(float)[tri])
            mat.append(np.full(len(tri) // 3, p.get("material", -1)))
        index = np.concatenate(idx)
        return Mesh(np.concatenate(pts, axis=-2), np.full(len(index) // 3, 3), index, np.concatenate(uv) if has_uv else None,
                    np.concatenate(nrm) if has_n else None, np.concatenate(mat))

    def _skin(self, parts: list, skin: dict) -> Skin:
        width = 8 if any("JOINTS_1" in p["attributes"] for p, *_ in parts) else 4
        joints, weights = [], []
        for p, pos, _tri, _mode in parts:
            a, n = p["attributes"], pos.shape[-2]
            j, w = np.zeros((n, width), np.int64), np.zeros((n, width))
            for s in range(width // 4):
                if f"JOINTS_{s}" in a:
                    j[:, 4 * s:4 * s + 4] = self.array(a[f"JOINTS_{s}"])
                    w[:, 4 * s:4 * s + 4] = self.array(a[f"WEIGHTS_{s}"])
            joints.append(skin["map"][j])
            total = w.sum(1, keepdims=True)
            weights.append(w / np.where(total > 0, total, 1))
        return Skin(skin["node"], np.concatenate(joints), np.concatenate(weights))


def _triangle_list(idx: np.ndarray, mode: int) -> np.ndarray:
    """Strips and fans as plain triangles; other modes unchanged."""
    if mode == 4:
        return idx[:len(idx) // 3 * 3]
    if mode not in (5, 6) or len(idx) < 3:
        return idx
    k = np.arange(len(idx) - 2)
    if mode == 6:
        t = np.stack([k + 1, k + 2, np.zeros_like(k)], 1)
    else:
        t = np.stack([k, k + 1 + k % 2, k + 2 - k % 2], 1)
    return idx[t].ravel()


def _without_joints(d: Doc, joints: set[int]) -> Doc:
    """The doc without the plain nodes that only stood for joints (the skeleton holds them now). A joint with
    something under it that is not a joint stays, so a prop held in a hand keeps its place."""
    keep = [i not in joints or n.data is not None for i, n in enumerate(d.nodes)]
    for i in range(len(d.nodes) - 1, -1, -1):
        p = d.nodes[i].parent
        if keep[i] and p >= 0:
            keep[p] = True
    if all(keep):
        return d
    new = np.cumsum(keep) - 1
    nodes = []
    for n, k in zip(d.nodes, keep, strict=True):
        if k:
            n.parent = int(new[n.parent]) if n.parent >= 0 else -1
            if isinstance(n.data, Mesh) and n.data.skin is not None:
                n.data.skin.skeleton = int(new[n.data.skin.skeleton])
            nodes.append(n)
    d.nodes = nodes
    return d
