# SPDX-License-Identifier: GPL-3.0-or-later
"""Model: a ready-made model of the Library (library/props.py) as geometry, with its real surface on it (docs/LIBRARY.md).

The scene keeps the model's name. Its faces carry a look (core/looks.py) for each of its materials, so it renders with its own
pictures, takes any other material wired over it, and can be scattered."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..interchange import model as M
from ..library import props as LP
from . import file_nodes as FN  # (these two whole: whichever node module a program imports first loads the others)
from . import geo_nodes as GN
from . import look_nodes as LN
from . import looks as L
from . import values as V
from .evaluator import parallel_safe
from .geometry import Geometry
from .nodegraph import KEY_EXTRA, GraphError, Socket, node
from .params import ParamSpec
from .pictures import source
from .values import Value, to

KEEP = 1 << 30  # bytes of models held in memory, without their pictures; the last one used always stays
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
        elif m.get("glows"):  # a flame shines with its own colour
            glow = (glow * rgb).as_("colour")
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
    once: bool = False  # its motion doesn't come round to where it began: it plays once and holds its end
    held: int = 0  # bytes

    def at(self, frame: float, turn=None, size: float = 1.0, place=(0.0, 0.0, 0.0)) -> Geometry:
        """Its geometry at ``frame``, then turned (3, 3), sized and moved. (All in one go: an animal has a million corners to turn.)"""
        g, turn = self.still.copy(), np.eye(3) if turn is None else turn
        to = turn @ self.lie
        s = self.doc.at(frame) if self.moves else None
        if s is not None and len(self.skins) < sum(isinstance(n.data, M.Mesh) for n in self.doc.nodes):
            g = FN.doc_geometry(s, 0.0)
        P = np.array(g.P)
        if s is not None and self.skins and sum(c.stop - c.start for _x, _p, c in self.skins) == len(g.vertex_point):
            N = np.empty((len(g.vertex_point), 3), np.float32)  # (all of it is posed below)
        else:
            N = _unit(np.asarray(g.read("vertex", "N"), np.float32) @ to.T.astype(np.float32))
        if s is not None:
            for x, pts, cor in self.skins:
                P[pts], N[cor] = x.posed(s, to)
        g.attribs["point"]["P"] = P @ (size * to).T + (np.asarray(place, float) - size * (turn @ self.low))
        g.set_attrib("vertex", "N", N)
        return g


def _unit(n: np.ndarray) -> np.ndarray:
    return n / np.maximum(np.sqrt(np.einsum("ij,ij->i", n, n)), 1e-12)[:, None].astype(n.dtype)


class _Skin:
    """A skinned mesh made ready to be posed often: its weights as one sparse matrix, and each different normal once."""

    def __init__(self, x: M.Mesh):
        from scipy.sparse import csr_matrix

        assert x.skin is not None
        self.skin, joints, w = x.skin, np.asarray(x.skin.joints), np.asarray(x.skin.weights, np.float32)
        n = len(joints)
        self.weights = csr_matrix((w.ravel(), (np.repeat(np.arange(n), joints.shape[1]), joints.ravel())), shape=(n, int(joints.max()) + 1))
        self.weights.eliminate_zeros()
        self.points = np.asarray(x.points, float).reshape(-1, n, 3)[0]
        at, normals = np.asarray(x.indices, np.int64), np.asarray(x.normals, np.float32)
        key = np.concatenate([at[:, None].astype(np.int32), normals.view(np.int32)], 1)
        _, first, back = np.unique(key.view(np.dtype((np.void, 16))).ravel(), return_index=True, return_inverse=True)
        self.normals, self.owner, self.back = normals[first], at[first], back.ravel()

    def posed(self, s: M.Doc, to: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(points, corner normals turned by ``to``) in the pose of ``s``. The file's normals turn with the bones."""
        sk = s.nodes[self.skin.skeleton].data
        assert isinstance(sk, M.Skeleton)
        m = s.world(self.skin.skeleton) @ sk.posed() @ np.linalg.inv(sk.bind) @ self.skin.bind
        B = (self.weights @ m[: self.weights.shape[1], :3, :].reshape(-1, 12)).reshape(-1, 3, 4)
        p = np.einsum("nij,nj->ni", B[..., :3], self.points) + B[..., 3]
        n = np.einsum("nij,nj->ni", np.einsum("ij,njk->nik", to, B[..., :3]).astype(np.float32)[self.owner], self.normals)
        return p, np.take(_unit(n), self.back, axis=0)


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
    name = item["stand"] if standing else clip
    doc = read(file, fps=_rate(file, name), **({"clip": name} if name else {}))
    once = clip.lower() == "death" or not close(doc, 15 if clip.lower().startswith("idle") else 4, clip.lower().startswith("idle"))
    if standing:
        stand(doc)
    if parts:
        on = set(FN._wanted(doc, parts))
        for i, n in enumerate(doc.nodes):
            if i not in on:
                n.data = None
    g, skins, pt, c = FN.doc_geometry(doc, float(doc.frames[0])), [], 0, 0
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
    lie = GN._rotation(turn) * grown
    used = g.P[np.unique(g.vertex_point)] @ lie.T
    low, high = used.min(0), used.max(0)
    out = _Model(doc, g, lie, np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]), LP.looks_of(file), skins, len(doc.frames) > 1, once and not standing)
    out.held = _bytes(out)
    if out.moves:  # the ground is where the lowest foot comes down; the middle stays the file's, so that every motion shares it
        out.low = np.zeros(3)
        out.low[2] = min(float(out.at(f).P[:, 2].min()) for f in np.linspace(doc.frames[0], doc.frames[-1], FEET, endpoint=False))
    with _LOCK:
        _KEPT[key] = out
        while len(_KEPT) > 1 and sum(m.held for m in _KEPT.values()) > KEEP:
            _KEPT.popitem(last=False)
    return out


def _bytes(m: _Model) -> int:
    """About what a model takes in memory."""
    of = lambda *a: sum(x.nbytes for x in a if isinstance(x, np.ndarray))  # noqa: E731
    n = of(*(a for owner in m.still.attribs.values() for a in owner.values()), m.still.vertex_point, m.still.prim_start)
    n += sum(of(*vars(x.data).values()) for x in m.doc.nodes if x.data is not None)
    return n + sum(of(s.points, s.normals, s.owner, s.back, s.weights.data, s.weights.indices, s.weights.indptr) for s, _p, _c in m.skins)


def _rate(file: Path, clip: str, near: float = 30.0) -> float:
    """Samples a second for a motion, about ``near``, so that its end falls on one."""
    g = LP._json_of(file)
    a = next((a for a in g.get("animations", ()) if a.get("name") == clip), None)
    end = max((float(g["accessors"][s["input"]].get("max", [0.0])[0]) for s in a["samplers"]), default=0.0) if a else 0.0
    return max(1, round(end * near)) / end if end > 0 else near


def _moving(doc: M.Doc) -> list[np.ndarray]:
    """What turns and moves in ``doc``: matrices (F, ..., 4, 4)."""
    of = [x.matrix for x in doc.nodes if np.ndim(x.matrix) == 3]
    return of + [x.data.local for x in doc.nodes if isinstance(x.data, M.Skeleton) and np.ndim(x.data.local) == 4]


def close(doc: M.Doc, most: int = 4, always: bool = False) -> bool:
    """Make a motion come round: many leave out the step from their last pose to their first, and that is added at the pace the motion
    has there. False (and unchanged) when more than ``most`` steps are missing: such a motion, a death or a jump, plays once.
    ``always``: it comes round in ``most`` steps then (what stands goes on standing)."""
    n = len(doc.frames)
    tracks = _moving(doc)
    if n < 3 or not tracks:
        return True

    def way(i: int, j: int) -> float:  # how far all joints turn between two samples
        return sum(float(np.linalg.norm(t[i][..., :3, :3] - t[j][..., :3, :3], axis=(-2, -1)).sum()) for t in tracks)

    gap, step = way(-1, 0), 0.5 * (way(1, 0) + way(-1, -2))
    if gap <= max(0.25 * step, 1e-3):
        return True
    k = max(1, round(gap / max(step, 1e-9)))
    if k > most and not always:
        return False
    k = min(k, most)
    more = lambda a: np.concatenate([a, [M.between(a[-1], a[0], (i + 1) / k) for i in range(k)]])  # noqa: E731
    for x in doc.nodes:
        if np.ndim(x.matrix) == 3:
            x.matrix = more(np.asarray(x.matrix, float))
        if isinstance(x.data, M.Skeleton) and np.ndim(x.data.local) == 4:
            x.data.local = more(np.asarray(x.data.local, float))
    doc.frames = np.concatenate([doc.frames, doc.frames[-1] + 1.0 + np.arange(k)])
    return True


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
                    local[:, j, :3, :3] = local[:, j, :3, :3] @ np.stack([GN._rotation((a, 0.0, 0.0)) for a in wave])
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


def loop(doc: M.Doc, seconds: float, once: bool = False) -> float:
    """The frame of a motion that starts over when it ends, or with ``once`` holds its end."""
    first, last = float(doc.frames[0]), float(doc.frames[-1])
    if once:
        return min(max(first + seconds * doc.fps, first), last)
    return first + (seconds * doc.fps) % (last - first) if last > first else first


def dressed(m: _Model, g: Geometry, tint=(1.0, 1.0, 1.0)) -> Geometry:
    """``g`` (changed in place) with the model's own surface on its faces."""
    names = np.asarray(g.read("prim", "file_material"), object).reshape(-1)
    for name in dict.fromkeys(names.tolist()):
        if name in m.looks:
            LN.put(g, L.dump(surface(m.looks[name], tint)), None if len(set(names)) == 1 else _is(g, names == name))
    del g.attribs["prim"]["file_material"]
    g.set_attrib("prim", "ready_made", np.ones(len(names), bool))  # (the view draws no wires over it: app/geo_overlay.py)
    return g


def _is(g: Geometry, which: np.ndarray) -> Value:
    return V.host(1, lambda here: which.astype(np.float32), "yes/no")


# -- the node ----------------------------------------------------------------------------------------------------------------------
_V: dict[str, Any] = {"unit": "m", "vector": True, "soft_min": -10.0, "soft_max": 10.0}


@node("library_model", "Model", "geometry", "geometry", outputs=[Socket("geometry", "geometry")], timed=lambda p: bool(LP.props().get(str(p["item"]).strip(), {}).get("clips")),
      params={"item": ParamSpec("Model", text=True, max_len=200, help="Its name in the Library (Library > Models)"),
              "detail": ParamSpec("Resolution", choices=LP.RESOLUTIONS, help="Size of its pictures. 4k is for close-ups; each size is fetched once"),
              "position": ParamSpec("Location", **_V, help="Where the middle of its underside stands"),
              "rotation": ParamSpec("Rotation", "°", -36000.0, 36000.0, -180.0, 180.0, 1.0, 2, vector=True, help="Degrees about X, then Y, then Z"),
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.1, 4.0, 0.01, 3, help="1 is its real size"),
              "tint": ParamSpec("Tint", "", 0.0, 4.0, 0.0, 1.0, 0.01, 3, vector=True, help="Red, green and blue its own colors are multiplied by"),
              "motion": ParamSpec("Motion", text=True, max_len=200, help="What an animal does: the name of one of its motions (library_search lists them); empty is the first"),
              "speed": ParamSpec("Speed", "", 0.0, 100.0, 0.0, 4.0, 0.05, 2, help="Of the motion; 0 holds still"),
              "offset": ParamSpec("Start Frame", "s", -1e6, 1e6, 0.0, 10.0, 0.05, 2, help="Seconds into the motion at frame 0, so that two of a kind don't move as one")},
      defaults={"item": "", "detail": LP.DETAIL, "position": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0), "scale": 1.0, "tint": (1.0, 1.0, 1.0),
                "motion": "", "speed": 1.0, "offset": 0.0},
      summary="Library model[ {?item}{item}] at {position:pos}[, {?motion}{motion}]")  # fmt: skip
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
            raise LP.PropError(f"{it['name']} is not on this computer yet: press Get missing models in the Library")
        res, file = got
        clips = it.get("clips") or []
        want = str(p["motion"]).strip()
        clip = next((c for c in clips if c.lower() == want.lower()), None) if want else (clips[0] if clips else "")
        if clip is None:
            raise LP.PropError(f"{it['name']} has no motion {want!r}; " + (f"it has {', '.join(clips)}" if clips else "it stands still"))
        m = model(file, it, clip)
        g = m.at(loop(m.doc, ctx.time * p["speed"] + p["offset"], m.once), GN._rotation(p["rotation"]), float(p["scale"]), p["position"])
        g = dressed(m, g, p["tint"])
    except (LP.PropError, M.InterchangeError, V.ValueError_, OSError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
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
