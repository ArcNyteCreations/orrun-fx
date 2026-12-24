# SPDX-License-Identifier: GPL-3.0-or-later
"""Model: a ready-made model of the Library (library/props.py) as geometry, with its real surface on it (docs/LIBRARY.md).

The scene keeps the model's name. Its faces carry a look (core/looks.py) for each of its materials, so it renders with its own
pictures, takes any other material wired over it, and can be scattered."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..interchange import model as M
from ..library import props as LP
from . import look_nodes as LN
from . import looks as L
from . import values as V
from .evaluator import parallel_safe
from .file_nodes import _wanted, doc_geometry
from .geo_nodes import _rotation
from .geometry import Geometry
from .nodegraph import KEY_EXTRA, GraphError, Socket, node
from .params import ParamSpec
from .pictures import source
from .values import Value, to

KEEP = 24  # models held in memory, without their pictures
FEET = 12  # frames of a motion looked at to find the ground under it
CUT = 0.5  # a cut-out picture is there above this alpha
_KEPT: OrderedDict[tuple, _Model] = OrderedDict()
_LOCK = threading.Lock()


# -- surfaces ----------------------------------------------------------------------------------------------------------------------
def surface(m: dict, tint=(1.0, 1.0, 1.0)) -> L.Shader:
    """The look of one material as ``props.looks_of`` describes it: glTF's surface, which is a Principled one."""
    uv = V.attr("uv", 2)
    pic = lambda k, space: V.image(source("image", m["pictures"][k], space), uv)  # noqa: E731
    has, packed = m["pictures"], m["packed"]
    rgb = V.const(np.asarray(m["colour"], float) * np.asarray(tint, float), "colour")
    op = V.const(m["opacity"])
    rough, metal = V.const(m["roughness"]), V.const(m["metallic"])
    if "colour" in has or "clear" in has:
        c = pic("colour" if "colour" in has else "clear", "colour")
        rgb = (V.vec(c[0], c[1], c[2]) * rgb).as_("colour")
        if "rough" in packed:
            rough = rough * c[3]
        if "clear" in has:
            op = V.where(c[3] * op > CUT, 1.0, 0.0) if m["alpha"] == "cut" else op * c[3]
    if "rough" in has:
        r = pic("rough", "data")
        rough, metal = rough if "rough" in packed else rough * r[1], metal if "metal" in packed else metal * r[2]
    lobe: dict[str, Value] = {"base": rgb, "roughness": rough, "ior": V.const(m["ior"]), "n": LN.N(), "spec_level": V.const(m["specular"])}
    if "normal" in has:
        c = pic("normal", "data")
        if "metal" in packed:
            metal = metal * c[3]
        lobe["n"] = bent(c, m["normal"])
    if m["metallic"] > 0:
        lobe["metallic"] = metal
    if m["transmission"] > 0:
        lobe["transmission"] = V.const(m["transmission"])
    if m["coat"] > 0:
        lobe |= {"coat_w": V.const(m["coat"]), "coat_rough": V.const(m["coat_roughness"])}
    s = L.Shader([L.Lobe(to(op, 3), lobe)])
    if m["transmission"] > 0 and m["alpha"]:  # a see-through sheet; a bottle and the wine in it are solid, as in Blender
        lobe["thin"] = V.const(1.0)
        s.through = to(op * LN._through_thin({"normal": lobe["n"]}, rgb, V.const(m["ior"]), V.const(m["transmission"])), 3)
    if not LN.is_one(op):
        clear = to(1.0 - op, 3)
        s.through = clear if s.through is None else s.through + clear
    if max(m["emission"]) > 0:
        glow = V.const(m["emission"], "colour")
        if "emission" in has:
            e = pic("emission", "colour")
            glow = glow * V.vec(e[0], e[1], e[2])
        s.emit = (glow * op).as_("colour")
    return s


def bent(c: Value, scale: float) -> Value:
    """The surface's normal bent by a normal map's colours, ``scale`` on its slopes as glTF has it."""
    n = LN.N()
    t = LN.tangent(n, uv=True)
    x, y, z = ((c[k] * 2.0 - 1.0) for k in range(3))
    b = V.f("cross", n, t) * LN.seen("sh_tangent_sign", 1, 1.0)
    return V.f("normalize", t * (x * scale) + b * (y * scale) + n * z).as_("vector")


# -- shape -------------------------------------------------------------------------------------------------------------------------
@dataclass
class _Model:
    """One model as it was read: its geometry at the first frame, and what moves it."""

    doc: M.Doc
    still: Geometry
    lie: np.ndarray  # (3, 3) how it is turned and sized from its file, so that it lies or stands as such a thing does
    low: np.ndarray  # what stands at the origin: the middle of its underside
    looks: dict[str, dict]
    skins: list[tuple[_Skin, slice, slice]]  # (what a skeleton bends, its points, its corners)
    moves: bool

    def at(self, frame: float) -> Geometry:
        g = self.still.copy()
        if self.moves:
            s = self.doc.at(frame)
            if len(self.skins) < sum(isinstance(n.data, M.Mesh) for n in self.doc.nodes):
                g = doc_geometry(s, 0.0)
            P, N = np.array(g.P), np.array(g.read("vertex", "N"))
            for x, pts, cor in self.skins:
                P[pts], N[cor] = x.posed(s)
            g.attribs["point"]["P"] = P
            g.set_attrib("vertex", "N", N)
        g.attribs["point"]["P"] = np.asarray(g.P) @ self.lie.T - self.low
        n = np.asarray(g.read("vertex", "N")) @ self.lie.T
        g.set_attrib("vertex", "N", n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
        return g


class _Skin:
    """A skinned mesh made ready to be posed often: its weights as one sparse matrix, and each different normal once."""

    def __init__(self, x: M.Mesh):
        from scipy.sparse import csr_matrix

        self.skin, joints, w = x.skin, np.asarray(x.skin.joints), np.asarray(x.skin.weights, np.float32)
        n = len(joints)
        self.weights = csr_matrix((w.ravel(), (np.repeat(np.arange(n), joints.shape[1]), joints.ravel())), shape=(n, int(joints.max()) + 1))
        self.weights.eliminate_zeros()
        self.points = np.asarray(x.points, float).reshape(-1, n, 3)[0]
        at, normals = np.asarray(x.indices, np.int64), np.asarray(x.normals, np.float32)
        key = np.concatenate([at[:, None].astype(np.int32), normals.view(np.int32)], 1)
        _, first, back = np.unique(key.view(np.dtype((np.void, 16))).ravel(), return_index=True, return_inverse=True)
        self.normals, self.owner, self.back = normals[first], at[first], back.ravel()

    def posed(self, s: M.Doc) -> tuple[np.ndarray, np.ndarray]:
        """(points, corner normals) in the pose of ``s``. The file's normals turn with the bones."""
        sk = s.nodes[self.skin.skeleton].data
        m = s.world(self.skin.skeleton) @ sk.posed() @ np.linalg.inv(sk.bind) @ self.skin.bind
        B = (self.weights @ m[: self.weights.shape[1], :3, :].reshape(-1, 12)).reshape(-1, 3, 4)
        p = np.einsum("nij,nj->ni", B[..., :3], self.points) + B[..., 3]
        n = np.einsum("nij,nj->ni", B[self.owner, :, :3], self.normals)
        return p, (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))[self.back]


def model(file: Path, item: dict, clip: str = "") -> _Model:
    """A fetched model as ``item`` (of ``props.json``) has it, kept in memory while it is among the last ones used."""
    parts, turn, grown = item.get("parts", ""), tuple(item.get("rest", (0.0, 0.0, 0.0))), float(item.get("scale", 1.0))
    st = file.stat()
    key = (str(file), st.st_mtime_ns, st.st_size, parts, turn, grown, clip)
    with _LOCK:
        if key in _KEPT:
            _KEPT.move_to_end(key)
            return _KEPT[key]
    from ..interchange import read

    standing = clip == "idle" and "stand" in item
    doc = read(file, fps=30.0, **({"clip": item["stand"] if standing else clip} if clip else {}))
    if standing:
        stand(doc)
    if parts:
        on = set(_wanted(doc, parts))
        for i, n in enumerate(doc.nodes):
            if i not in on:
                n.data = None
    g, skins, pt, c = doc_geometry(doc, float(doc.frames[0])), [], 0, 0
    for i, n in enumerate(doc.nodes):
        x = n.data
        if not isinstance(x, M.Mesh):
            if isinstance(x, (M.Points, M.Curves)):
                n.data = None  # nothing of a prop
            continue
        size, corners = np.shape(x.points)[-2], len(x.indices)
        if x.skin is not None and x.normals is not None:
            n.data = M.facing(x, doc.at(doc.frames[0]).world(x.skin.skeleton) @ x.skin.bind)
            skins.append((_Skin(n.data), slice(pt, pt + size), slice(c, c + corners)))
        pt, c = pt + size, c + corners
    if not len(g.P):
        raise LP.PropError(f"{file.name} has nothing called {parts!r}" if parts else f"{file.name} holds no mesh")
    lie = _rotation(turn) * grown
    used = g.P[np.unique(g.vertex_point)] @ lie.T
    low, high = used.min(0), used.max(0)
    out = _Model(doc, g, lie, np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]), LP.looks_of(file), skins, len(doc.frames) > 1)
    if out.moves:  # the ground is where the lowest foot comes down; the middle stays the file's, so that every motion shares it
        out.low = np.zeros(3)
        out.low[2] = min(float(out.at(f).P[:, 2].min()) for f in np.linspace(doc.frames[0], doc.frames[-1], FEET, endpoint=False))
    with _LOCK:
        _KEPT[key] = out
        while len(_KEPT) > KEEP:
            _KEPT.popitem(last=False)
    return out


def stand(doc: M.Doc, seconds: float = 4.0, breath: float = 1.2) -> None:
    """Make ``doc``, which walks, stand and breathe: every joint at the middle of its walk (the legs come together under the body and
    the arms hang), and the back moving by ``breath`` degrees."""
    n = round(seconds * doc.fps)
    wave = np.sin(np.linspace(0.0, 2.0 * np.pi, n + 1)) * breath
    for x in doc.nodes:
        x.matrix = _middle(x.matrix)
        if isinstance(x.data, M.Skeleton) and np.ndim(x.data.local) == 4:
            local = np.repeat(_middle(x.data.local)[None], n + 1, 0)
            for j, name in enumerate(x.data.names):
                if "spine" in name.lower():
                    local[:, j, :3, :3] = local[:, j, :3, :3] @ np.stack([_rotation((a, 0.0, 0.0)) for a in wave])
            x.data.local = local
    doc.frames = np.arange(n + 1, dtype=float)


def _middle(m: np.ndarray) -> np.ndarray:
    """The mean of matrices (F, ..., 4, 4) over F, its turn made a turn again; one that does not move stays."""
    m = np.asarray(m, float)
    if m.ndim == 2 or len(m) == 0:
        return m
    m = m[:-1].mean(0) if len(m) > 1 else m[0]  # (a loop's last frame is its first)
    size = np.linalg.norm(m[..., :3, :3], axis=-2, keepdims=True)
    u, _s, v = np.linalg.svd(m[..., :3, :3] / np.where(size > 0, size, 1.0))
    m[..., :3, :3] = (u @ v) * size
    return m


def loop(doc: M.Doc, seconds: float) -> float:
    """The frame of a motion that starts over when it ends."""
    first, last = float(doc.frames[0]), float(doc.frames[-1])
    return first + (seconds * doc.fps) % (last - first) if last > first else first


def dressed(m: _Model, g: Geometry, tint=(1.0, 1.0, 1.0)) -> Geometry:
    """``g`` (changed in place) with the model's own surface on its faces."""
    names = np.asarray(g.read("prim", "file_material"), object).reshape(-1)
    for name in dict.fromkeys(names.tolist()):
        if name in m.looks:
            LN.put(g, L.dump(surface(m.looks[name], tint)), None if len(set(names)) == 1 else _is(g, names == name))
    del g.attribs["prim"]["file_material"]
    return g


def _is(g: Geometry, which: np.ndarray) -> Value:
    return V.host(1, lambda here: which.astype(np.float32), "yes/no")


# -- the node ----------------------------------------------------------------------------------------------------------------------
_V = {"unit": "m", "vector": True, "soft_min": -10.0, "soft_max": 10.0}


@node("library_model", "Model", "geometry", "geometry", outputs=[Socket("geometry", "geometry")], timed=lambda p: bool(LP.props().get(str(p["item"]).strip(), {}).get("clips")),
      params={"item": ParamSpec("Model", text=True, max_len=200, help="Its name in the Library (Library > Models)"),
              "detail": ParamSpec("Detail", choices=LP.RESOLUTIONS, help="Size of its pictures. 4k is for close-ups; each size is fetched once"),
              "position": ParamSpec("Position", **_V, help="Where the middle of its underside stands"),
              "rotation": ParamSpec("Rotation", "°", -36000.0, 36000.0, -180.0, 180.0, 1.0, 2, vector=True, help="Degrees about X, then Y, then Z"),
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.1, 4.0, 0.01, 3, help="1 is its real size"),
              "tint": ParamSpec("Tint", "", 0.0, 4.0, 0.0, 1.0, 0.01, 3, vector=True, help="Red, green and blue its own colours are multiplied by"),
              "motion": ParamSpec("Motion", text=True, max_len=200, help="What an animal does: the name of one of its motions (library_search lists them); empty is the first"),
              "speed": ParamSpec("Speed", "", 0.0, 100.0, 0.0, 4.0, 0.05, 2, help="Of the motion; 0 holds still"),
              "offset": ParamSpec("Start at", "s", -1e6, 1e6, 0.0, 10.0, 0.05, 2, help="Seconds into the motion at frame 0, so that two of a kind don't move as one")},
      defaults={"item": "", "detail": LP.DETAIL, "position": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0), "scale": 1.0, "tint": (1.0, 1.0, 1.0),
                "motion": "", "speed": 1.0, "offset": 0.0},
      summary="{item} at {position:pos}[, {?motion}{motion}]")  # fmt: skip
def _library_model(ctx, inputs, p):
    """A ready-made model from the Library, at its real size and with its real surface: furniture, tools, food, an animal that walks.
    Its faces get name and a look; corners get uv and N."""
    key = str(p["item"]).strip()
    if not key:
        raise GraphError(f"node {ctx.node_id!r}: pick a model from the Library (Model)")
    try:
        it = LP.prop(key)
        got = LP.nearest(key, p["detail"])
        if got is None:
            raise LP.PropError(f"{it['name']} is not on this computer yet: place it from the Library, or run library_fetch({key!r})")
        res, file = got
        clips = it.get("clips") or []
        want = str(p["motion"]).strip()
        clip = next((c for c in clips if c.lower() == want.lower()), None) if want else (clips[0] if clips else "")
        if clip is None:
            raise LP.PropError(f"{it['name']} has no motion {want!r}; " + (f"it has {', '.join(clips)}" if clips else "it stands still"))
        m = model(file, it, clip)
        g = dressed(m, m.at(loop(m.doc, ctx.time * p["speed"] + p["offset"])), p["tint"])
    except (LP.PropError, M.InterchangeError, V.ValueError_, OSError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    R = _rotation(p["rotation"])
    g.attribs["point"]["P"] = np.asarray(g.P) * float(p["scale"]) @ R.T + np.asarray(p["position"], float)
    g.set_attrib("vertex", "N", np.asarray(g.read("vertex", "N")) @ R.T)
    if res != LP.fetched_as(key, p["detail"]):
        g.set_attrib("detail", "note", np.array([f"{key}: shown at {res} until {p['detail']} is fetched"], object), type="string")
    return {"geometry": g}


def _key(run, node_id: str):
    """Which of its files are here: the node cooks again when a model arrives."""
    p = run.params_of(node_id)
    try:
        got = LP.nearest(str(p["item"]).strip(), p["detail"])
        return ("", 0) if got is None else (str(got[1]), got[1].stat().st_mtime_ns)
    except (LP.PropError, OSError):
        return ("", 0)


KEY_EXTRA["library_model"] = _key
parallel_safe("library_model")
__all__ = ["dressed", "loop", "model", "surface"]
