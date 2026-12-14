# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on fields (M1): the Field Edit node's op list, applied on named features at cook time.

Hand edits on one object go into one Field Edit node after it: an ordered list of ops, each aimed at a named
feature (``fields.features``: ``hull.+z``, ``hull.+z|hull.-y``, ``hull.+x+y+z``, ``hull``). Every cook resolves
the names again on whatever comes in, so an upstream change (the hull gets taller) re-applies the whole list;
an op whose feature is gone, or that no longer fits, turns red with the reason and the rest keep working. Ops on
a shape a red op made are "blocked by op N".

Ops keep primitives parametric (the M1 tier): moving a face resizes its shape, extrude and inset add a box or
cylinder on a flat face, bevel cuts or fills an exact sliver along one edge, loop cut splits a box. An edit a
primitive can't express (moving one corner or edge, a sideways face move, a knife cut) needs the poly cage (M2):
its row is marked ``needs_cage`` and Edit mode puts a ``cage`` op before it, which turns that shape into a cage
with the same surface (``fields.cage_ops``). Ops on a cage's faces, edges and corners are Blender's box-modelling
verbs (``splatchar.model.cage_edit``); ``with`` lists an op's other features (a region extrude, the second face of
a bridge), ``path`` a knife's points.

Op dicts (JSON in the node's ``ops`` parameter)::

    {"id": "bracket_edit:3", "op": "extrude", "target": "hull.+z", "value": 0.02, "on": true,
     "anchor": {"p": [x, y, z], "n": [x, y, z]}, "keys": {"value": [[frame, value], ...]}, ...}

``id`` is stable for the life of the op (reorder, expand and collapse keep it); a shape the op makes is named
after it (``bracket_edit:3``, a loop cut's extra pieces ``bracket_edit:3-1`` ...). Values are metres and
degrees, in world axes.
"""

from __future__ import annotations

import copy
import json

import numpy as np

from . import features as F
from .model import FieldError, FieldModel

OPS = ("move", "rotate", "scale", "extrude", "inset", "bevel", "loopcut", "rip", "fill", "delete",
       "cage", "knife", "bridge", "slide", "merge", "dissolve", "spin", "crease")  # fmt: skip
CAGE_OPS = ("knife", "bridge", "slide", "merge", "dissolve", "spin", "crease")  # ops only a poly cage can do
MERGE_AT = ("centre", "first", "last")
PROFILES = ("round", "chamfer", "smooth", "curve")
MAX_OPS = 2000
MAX_SEGMENTS = 64
STATUS = ("ok", "moved", "red", "blocked", "off", "rolled back")
# which feature kinds each op takes
TAKES = {"move": ("face", "part", "edge", "corner"), "rotate": ("part", "face", "edge", "corner"),
         "scale": ("part", "face", "edge", "corner"), "extrude": ("face",), "inset": ("face",), "bevel": ("edge",),
         "loopcut": ("edge",), "rip": ("edge",), "fill": ("face", "part"), "delete": ("part",), "cage": ("part",),
         "knife": ("corner", "edge"), "bridge": ("face",), "slide": ("edge", "corner"), "merge": ("corner", "edge", "face", "part"),
         "dissolve": ("face", "edge", "corner"), "spin": ("face",), "crease": ("edge",)}  # fmt: skip
CAGE_ONLY = "needs a poly cage: a box, cylinder or sphere can't express it (Edit mode turns it into one)"


class OpError(FieldError):
    """An op that can't apply: its row turns red with this message."""


class NeedsCage(OpError):
    """An op a primitive can't express but its poly cage can: Edit mode promotes the shape and tries again."""


def _sdf():
    from splatchar.model import sdf

    return sdf


def _euler(R: np.ndarray) -> list[float]:
    from splatchar.model.gesture import _euler_xyz

    return _euler_xyz(R)


# -- reading and checking an op list --------------------------------------------------------------------
def parse(text: str) -> list[dict]:
    try:
        ops = json.loads(text or "[]")
    except ValueError:
        raise FieldError("ops must be a JSON list") from None
    if not isinstance(ops, list):
        raise FieldError("ops must be a JSON list")
    if len(ops) > MAX_OPS:
        raise FieldError(f"at most {MAX_OPS} ops in one Field Edit node (expand it into several)")
    for i, op in enumerate(ops):
        check(op, i)
    return ops


def _vec(v, name, i):
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)):
        raise FieldError(f"op {i + 1}: {name} must be three numbers")
    return [float(x) for x in v]


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def check(op: dict, i: int = 0) -> None:
    """Refuse an op that could not apply to any field (a bad kind, value or option), with the reason."""
    try:
        _check(op, i)
    except (TypeError, ValueError) as e:
        raise FieldError(f"op {i + 1}: {e}") from None


def _check(op: dict, i: int) -> None:
    """Refuse a malformed op (a red row is for ops that are well formed but don't fit the shape now)."""
    if not isinstance(op, dict):
        raise FieldError(f"op {i + 1} must be an object")
    kind = op.get("op")
    if kind not in OPS:
        raise FieldError(f"op {i + 1}: op must be one of {', '.join(OPS)}")
    if not isinstance(op.get("id"), str) or not op["id"]:
        raise FieldError(f"op {i + 1}: needs an id")
    tgt = op.get("target")
    if not isinstance(tgt, str):
        raise FieldError(f"op {i + 1}: target must be a feature name such as hull.+z")
    try:
        k = F.kind_of(tgt)
    except F.FeatureError as e:
        raise FieldError(f"op {i + 1}: {e}") from None
    if k not in TAKES[kind]:
        what = {"edge": "an edge", "face": "a face", "part": "a part", "corner": "a corner"}
        raise FieldError(f"op {i + 1}: {kind} takes {' or '.join(what[t] for t in TAKES[kind])}, not {what[k]}")
    v = op.get("value")
    if kind in ("rotate", "scale") or (kind == "move" and k == "part"):
        _vec(v, "value", i)
    elif kind in ("move", "extrude"):
        if isinstance(v, list):
            _vec(v, "value", i)
        elif not _num(v):
            raise FieldError(f"op {i + 1}: value must be a number of metres (or [x, y, z])")
    elif kind in ("inset", "bevel"):
        if not _num(v):
            raise FieldError(f"op {i + 1}: value must be a number of metres")
    _check_cage(op, kind, k, v, i)
    if kind == "bevel":
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0):
            raise FieldError(f"op {i + 1}: a bevel's radius must be more than 0")
        if op.get("profile", "round") not in PROFILES:
            raise FieldError(f"op {i + 1}: profile must be one of {', '.join(PROFILES)}")
        seg = op.get("segments", 0)
        if not (isinstance(seg, int) and not isinstance(seg, bool) and 0 <= seg <= MAX_SEGMENTS):
            raise FieldError(f"op {i + 1}: segments must be a whole number from 0 (exact) to {MAX_SEGMENTS}")
        if not 0.0 <= float(op.get("shape", 0.5)) <= 1.0:
            raise FieldError(f"op {i + 1}: profile shape must be from 0 to 1")
    if kind == "inset" and not float(op.get("thickness", 0.0)) >= 0:
        raise FieldError(f"op {i + 1}: inset thickness must be 0 or more")
    if kind == "loopcut":
        c = op.get("count", 1)
        if not (isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= 64):
            raise FieldError(f"op {i + 1}: count must be a whole number from 1 to 64")
        if not -1.0 < float(op.get("slide", 0.0)) < 1.0:
            raise FieldError(f"op {i + 1}: slide must be between -1 and 1")
    if "pivot" in op and op["pivot"] is not None:
        _vec(op["pivot"], "pivot", i)
    for ch, keys in (op.get("keys") or {}).items():
        if ch != "value" or not isinstance(keys, list) or not all(isinstance(k, list) and len(k) == 2 and _num(k[0])
                                                                  for k in keys):  # fmt: skip
            raise FieldError(f"op {i + 1}: keys must be {{\"value\": [[frame, value], ...]}}")
        for _f, kv in keys:  # each key holds what the op's value holds: 3 numbers for a part, else a number
            if isinstance(op.get("value"), list):
                _vec(kv, "a key's value", i)
            elif not _num(kv):
                raise FieldError(f"op {i + 1}: a key's value must be a number, like the op's value")


def _check_cage(op: dict, kind: str, k: str, v, i: int) -> None:
    """Options of the poly cage ops (M2)."""
    more = op.get("with")
    if more is not None:
        if not (isinstance(more, list) and len(more) <= 10_000 and all(isinstance(x, str) for x in more)):
            raise FieldError(f"op {i + 1}: with must be a list of feature names")
        for x in more:
            try:
                kx = F.kind_of(x)
            except F.FeatureError as e:
                raise FieldError(f"op {i + 1}: {e}") from None
            if kx != k:
                raise FieldError(f"op {i + 1}: with names {kx}s, but the target is a {k}: one op takes one kind")
    fo = op.get("falloff")
    if fo is not None:
        from splatchar.model.cage_edit import FALLOFFS

        if not isinstance(fo, dict) or not _num(fo.get("radius", 0.0)) or float(fo.get("radius", 0.0)) < 0 \
                or fo.get("curve", "smooth") not in FALLOFFS:  # fmt: skip
            raise FieldError(f"op {i + 1}: falloff is {{radius: metres, curve: {'/'.join(FALLOFFS)}, connected}}")
        if kind not in ("move", "rotate", "scale"):
            raise FieldError(f"op {i + 1}: proportional editing (falloff) goes with move, rotate and scale")
    if kind == "cage":
        seg = op.get("segments", 16)
        if not (isinstance(seg, int) and not isinstance(seg, bool) and 3 <= seg <= 256):
            raise FieldError(f"op {i + 1}: segments must be a whole number from 3 to 256")
    elif kind == "knife":
        path = op.get("path")
        if not (isinstance(path, list) and 2 <= len(path) <= 1000):
            raise FieldError(f"op {i + 1}: a knife cut needs a path of 2 to 1000 points")
        for p in path:
            if not (isinstance(p, dict) and isinstance(p.get("at"), str)):
                raise FieldError(f"op {i + 1}: each knife point is {{at: corner or edge name, t: 0-1 on an edge}}")
            kk = F.kind_of(p["at"])
            if kk not in ("corner", "edge"):
                raise FieldError(f"op {i + 1}: a knife point sits on a corner or an edge, not a {kk}")
            if kk == "edge" and not (_num(p.get("t", 0.5)) and 0.0 < float(p.get("t", 0.5)) < 1.0):
                raise FieldError(f"op {i + 1}: a knife point's t is between 0 and 1 (along the edge)")
    elif kind == "slide":
        if not (_num(v) and -1.0 < float(v) < 1.0):
            raise FieldError(f"op {i + 1}: slide's value is between -1 and 1")
    elif kind == "merge":
        if k == "part":
            if not (_num(v) and float(v) > 0):
                raise FieldError(f"op {i + 1}: merge by distance needs a distance in metres above 0")
        else:
            at = op.get("at", "centre")
            if isinstance(at, list):
                _vec(at, "at", i)
            elif at not in MERGE_AT:
                raise FieldError(f"op {i + 1}: at must be centre, first, last or a point [x, y, z]")
    elif kind == "spin":
        if not (_num(v) and 0 < abs(float(v)) < 360):
            raise FieldError(f"op {i + 1}: spin turns by more than 0 and less than 360 degrees")
        st = op.get("steps", 8)
        if not (isinstance(st, int) and not isinstance(st, bool) and 1 <= st <= 256):
            raise FieldError(f"op {i + 1}: steps must be a whole number from 1 to 256")
        if op.get("axis") is not None:
            ax = _vec(op["axis"], "axis", i)
            if not np.linalg.norm(ax) > 0:
                raise FieldError(f"op {i + 1}: the spin axis can't be zero")
    elif kind == "crease":
        if not (_num(v) and 0.0 <= float(v) <= 1.0):
            raise FieldError(f"op {i + 1}: a crease weight goes from 0 (smooth) to 1 (sharp)")


def targets_of(op: dict) -> list[str]:
    """Every feature name an op aims at: its target, the ``with`` list and a knife's path."""
    out = [op["target"], *(op.get("with") or [])]
    out += [p["at"] for p in op.get("path") or [] if isinstance(p, dict) and isinstance(p.get("at"), str)]
    return list(dict.fromkeys(out))


def keyed(ops_text) -> bool:
    """Whether any op in a Field Edit node's ops text has keys (then its result changes with the frame)."""
    if not isinstance(ops_text, str) or '"keys"' not in ops_text:
        return False
    try:
        ops = json.loads(ops_text)
    except ValueError:
        return False
    return isinstance(ops, list) and any(isinstance(o, dict) and o.get("keys") for o in ops)


def value_at(op: dict, frame: float):
    """The op's value at ``frame`` (its keys, linear between them and held past the ends)."""
    keys = sorted((op.get("keys") or {}).get("value") or [], key=lambda k: k[0])
    if not keys:
        return op.get("value")
    if frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    for (f0, v0), (f1, v1) in zip(keys[:-1], keys[1:], strict=True):
        if f0 <= frame <= f1:
            t = (frame - f0) / max(f1 - f0, 1e-12)
            if isinstance(v0, list):
                return [a + (b - a) * t for a, b in zip(v0, v1, strict=True)]
            return v0 + (v1 - v0) * t
    return keys[-1][1]


# -- the recipe being edited ---------------------------------------------------------------------------
class _Work:
    """The upstream recipe, edited one op at a time; nodes are replaced, never changed in place."""

    def __init__(self, nodes: dict, root: str):
        from splatchar.model.recipe import Recipe

        self.r = Recipe(name=root, nodes=dict(nodes), root=root)
        self.rename: dict[str, str] = {}

    def snapshot(self):
        return dict(self.r.nodes), self.r.root, dict(self.rename)

    def restore(self, snap) -> None:
        self.r.nodes, self.r.root, self.rename = dict(snap[0]), snap[1], dict(snap[2])
        self.r._cache.clear()

    def node(self, k: str) -> dict:
        return copy.deepcopy(self.r.nodes[k])

    def put(self, k: str, n: dict, new: bool = False) -> None:
        from splatchar.model.recipe import RecipeError, check_node

        if new and k in self.r.nodes:
            raise OpError(f"{k} is already in the field (two ops with one id?)")
        try:
            check_node(k, n, {kk: v for kk, v in self.r.nodes.items() if kk != k})
        except RecipeError as e:
            raise OpError(str(e)) from None
        self.r.nodes[k] = n
        self.r._cache.clear()

    def size(self) -> float:
        lo, hi = self.r.bounds()
        return float(np.max(np.asarray(hi) - np.asarray(lo)))

    def join(self, opid: str, shape: str, cut: bool) -> None:
        """Add a new shape on top of everything so far (later ops win, as in Blender)."""
        self.put(f"{opid}/join", {"kind": "subtract" if cut else "union", "children": [self.r.root, shape]}, True)
        self.r.root = f"{opid}/join"

    def parent_of(self, shape: str) -> tuple[str | None, str]:
        from splatchar.model.gesture import _path

        try:
            path = _path(self.r, shape)
        except Exception as e:  # noqa: BLE001
            raise OpError(str(e)) from None
        return (path[-2] if len(path) > 1 else None), shape

    def replace_child(self, parent: str | None, old: str, new: str | None) -> None:
        """Put ``new`` where ``old`` was under ``parent`` (``new`` None removes it)."""
        if parent is None:
            if new is None:
                raise OpError("that is the only shape left: nothing would remain")
            self.r.root = new
            self.r._cache.clear()
            return
        p = self.node(parent)
        if "children" in p:
            kids = p["children"]
            j = kids.index(old)
            if new is None:
                if len(kids) <= 1 or (j == 0 and p["kind"] == "subtract"):
                    raise OpError(f"removing {old} would leave {parent} with nothing to work on")
                kids.pop(j)
            else:
                kids[j] = new
        elif p.get("child") == old:
            if new is None:
                raise OpError(f"{old} is all that {parent} works on: delete {parent}'s whole part instead")
            p["child"] = new
        self.put(parent, p)


# -- the ops ----------------------------------------------------------------------------------------
def _move_face(w: _Work, feat: F.Feature, d: float) -> None:
    ref = feat.refs[0]
    shape, role = ref["shape"], ref["face"]
    n = w.node(shape)
    pol = -1.0 if ref.get("inside") else 1.0
    R, t, s = F.frame(n)
    delta = pol * float(d) / s
    k = n["kind"]

    def grow(key, by):
        v = float(n[key]) + by
        if v <= 0:
            raise OpError(f"that would shrink {shape}'s {key} to nothing")
        n[key] = v

    shift = np.zeros(3)
    if role in F.BOX_FACES and k == "box":
        ax, sgn = "xyz".index(role[1]), (1.0 if role[0] == "+" else -1.0)
        size = [float(v) for v in n["size"]]
        size[ax] += delta
        if size[ax] <= 0:
            raise OpError(f"that would close {shape} completely")
        if float(n.get("round", 0.0)) > 0.5 * min(size):
            raise OpError(f"{shape}'s corner radius would be bigger than the box")
        n["size"] = size
        shift[ax] = 0.5 * delta * sgn
    elif role in ("+z", "-z") and k in ("cylinder", "cone"):
        grow("height", delta)
        shift[2] = 0.5 * delta * (1.0 if role[0] == "+" else -1.0)
    elif role == "wall":
        grow("radius", delta)
    elif role == "side":
        raise NeedsCage(f"moving a cone's side {CAGE_ONLY}")
    elif k in ("sphere", "capsule"):
        grow("radius", delta)
    elif k == "torus":
        grow("minor", delta)
    else:
        raise OpError(f"{feat.name} can't be moved along its normal")
    if np.any(shift):
        tr = n.setdefault("transform", {})
        tr["translate"] = [float(v) for v in t + s * (R @ shift)]
    w.put(shape, n)


def _move_part(w: _Work, shape: str, vec) -> None:
    n = w.node(shape)
    _, t, _ = F.frame(n)
    n.setdefault("transform", {})["translate"] = [float(v) for v in t + np.asarray(vec, np.float64)]
    w.put(shape, n)


def _pivot(w: _Work, shape: str, op: dict) -> np.ndarray:
    if op.get("pivot") is not None:
        return np.asarray(op["pivot"], np.float64)
    return F.part(w.r, shape).point


def _rotate_part(w: _Work, shape: str, deg, pivot: np.ndarray) -> None:
    n = w.node(shape)
    R, t, _ = F.frame(n)
    _, off = F.placement(w.r, shape)
    Rd = _sdf().rotation_matrix(deg)
    c = off + t
    c2 = pivot + Rd @ (c - pivot)
    tr = n.setdefault("transform", {})
    tr["rotate"] = _euler(Rd @ R)
    tr["translate"] = [float(v) for v in c2 - off]
    w.put(shape, n)


def _scale_part(w: _Work, shape: str, fac, pivot: np.ndarray) -> None:
    fac = np.asarray(fac, np.float64)
    if not np.all(fac > 0):
        raise OpError("scale factors must be more than 0 (a negative scale would mirror: use Mirror)")
    n = w.node(shape)
    R, t, s = F.frame(n)
    _, off = F.placement(w.r, shape)
    uniform = bool(np.allclose(fac, fac[0]))
    A = np.abs(R)
    if not uniform and not np.allclose(A, np.round(A), atol=1e-6):
        raise NeedsCage(f"{shape} is turned off the axes: scaling it along other axes {CAGE_ONLY}")
    lf = np.array([fac[int(np.argmax(A[:, j]))] for j in range(3)])  # each local axis's world factor
    k = n["kind"]
    if k == "box":
        n["size"] = [float(a * b) for a, b in zip(n["size"], lf, strict=True)]
        if n.get("round"):
            n["round"] = float(n["round"]) * float(lf.min())
    elif k == "cylinder":
        if not np.isclose(lf[0], lf[1]):
            raise NeedsCage(f"{shape} is a cylinder: an oval {CAGE_ONLY}")
        n["radius"], n["height"] = float(n["radius"] * lf[0]), float(n["height"] * lf[2])
        if n.get("round"):
            n["round"] = float(n["round"]) * float(lf.min())
    elif k == "cone":
        if not np.isclose(lf[0], lf[1]):
            raise OpError(f"{shape} is a cone: scale its width evenly")
        n["radius1"], n["radius2"] = float(n["radius1"] * lf[0]), float(n["radius2"] * lf[0])
        n["height"] = float(n["height"] * lf[2])
    elif k == "capsule":
        if not np.isclose(lf[0], lf[1]):
            raise OpError(f"{shape} is a capsule: scale its width evenly")
        n["a"] = [float(v) for v in np.asarray(n["a"]) * lf]
        n["b"] = [float(v) for v in np.asarray(n["b"]) * lf]
        n["radius"] = float(n["radius"] * lf[0])
    elif k in ("sphere", "torus"):
        if not uniform:
            raise NeedsCage(f"{shape} is a {k}: squashing it {CAGE_ONLY}")
        for key in ("radius", "major", "minor"):
            if key in n:
                n[key] = float(n[key] * fac[0])
    else:
        raise OpError(f"{shape} is a {k}: scale it with its own parameters")
    c = off + t
    n.setdefault("transform", {})["translate"] = [float(v) for v in pivot + fac * (c - pivot) - off]
    w.put(shape, n)


def _grow_on_face(w: _Work, feat: F.Feature, opid: str, depth: float, inset: float) -> None:
    """Extrude (inset 0) or inset-and-extrude a flat face: a new box or cylinder in the face's own frame,
    joined on top (out) or cut in (``depth`` < 0). ``depth`` 0 makes the inset face itself, ready to pull."""
    ref = feat.refs[0]
    if not feat.info.get("flat"):
        raise NeedsCage(f"{feat.name} is curved: extruding it {CAGE_ONLY}")
    if ref.get("inside"):
        raise OpError(f"{feat.name} is the inside of a cut: move it (G) to make the cut deeper or shallower")
    src = w.r.nodes[ref["shape"]]
    R, t, s = F.frame(src)
    _, off = F.placement(w.r, ref["shape"])
    role = ref["face"]
    ax, sgn = "xyz".index(role[1]), (1.0 if role[0] == "+" else -1.0)
    he = F.half_extents(src)
    if he is None:
        raise OpError(f"{feat.name}: {src['kind']} faces cannot grow an extrude or inset")
    h = he * s  # world half sizes along the shape's axes
    if src["kind"] == "cone":
        h[0] = h[1] = s * float(src["radius2"] if sgn > 0 else src["radius1"])
    tiny = 1e-4 * w.size()
    d = float(depth)
    if abs(d) < tiny:  # the inset face alone: a sliver just under the face, invisible until it is pulled
        thick, centre_off, cut = tiny, -0.5 * tiny, False
    elif d > 0:
        thick, centre_off, cut = d, 0.5 * d, False
    else:  # a pocket: reach a little past the face so no skin is left on it
        thick, centre_off, cut = -d + tiny, -0.5 * (-d) + 0.5 * tiny, True
    others = [i for i in range(3) if i != ax]
    face_c = off + t + R @ (sgn * h[ax] * np.eye(3)[ax])
    centre = face_c + R @ (sgn * centre_off * np.eye(3)[ax])
    xf = {"translate": [float(v) for v in centre]}
    if "rotate" in (src.get("transform") or {}):
        xf["rotate"] = [float(v) for v in src["transform"]["rotate"]]
    if src["kind"] == "box":
        size = [0.0, 0.0, 0.0]
        size[ax] = thick
        for i in others:
            size[i] = 2.0 * h[i] - 2.0 * inset
            if size[i] <= tiny:
                raise OpError(f"an inset of {inset * 1000:g} mm is wider than {feat.name} "
                              f"({2 * h[i] * 1000:.4g} mm across)")  # fmt: skip
        new = {"kind": "box", "size": size, "transform": xf}
    else:  # a cap: a cylinder on it
        rad = h[0] - inset
        if rad <= tiny:
            raise OpError(f"an inset of {inset * 1000:g} mm is wider than {feat.name} ({2 * h[0] * 1000:.4g} mm across)")
        new = {"kind": "cylinder", "radius": float(rad), "height": float(thick), "transform": xf}
    w.put(opid, new, True)
    w.join(opid, opid, cut)


def _convex(w: _Work, E, d, n0, n1) -> bool:
    eps = 1e-3 * w.size()
    probe = E + eps * (n0 - n1) / max(np.linalg.norm(n0 - n1), 1e-12)
    return bool(w.r.distance(probe[None])[0] > 0)


def profile_points(T0, T1, E, profile: str, segments: int, shape: float) -> list[np.ndarray]:
    """The bevel's cross-section from T0 to T1 around the sharp corner E: a quarter superellipse in the
    parallelogram E, T0, T1 (a circle for round on a square edge; ``shape`` 0.25 straight, 0.5 round, towards
    1 square, towards 0 hollow)."""
    if profile == "chamfer":
        return [T0, T1]
    e = 2.0 if profile in ("round", "smooth") else float(2.0 ** ((float(shape) - 0.25) / 0.25))
    e = max(e, 0.3)
    n = segments or (48 if profile != "curve" else 12)
    O = T0 + T1 - E
    th = np.linspace(0.0, 0.5 * np.pi, n + 1)
    c, s = np.cos(th) ** (2.0 / e), np.sin(th) ** (2.0 / e)
    return [O + (T0 - O) * a + (T1 - O) * b for a, b in zip(c, s, strict=True)]


def _bevel(w: _Work, feat: F.Feature, opid: str, radius: float, profile: str, segments: int, shape: float) -> None:
    radius = float(radius)
    if feat.info.get("rim"):
        if profile not in ("round", "chamfer") or segments:
            raise OpError("a round rim takes Round or Chamfer with exact segments in M1")
        plane, wall = feat.info["plane"], feat.info["wall"]
        c, ax, rad = feat.info["centre"], feat.info["axis"], feat.info["radius"]
        n0 = np.asarray(feat.normal, np.float64)
        radial = F._perp(ax)
        probe = c + (rad + 1e-3 * w.size()) * radial - 1e-3 * w.size() * n0
        convex = bool(w.r.distance(probe[None])[0] > 0)
        if radius >= rad:
            raise OpError(f"a {radius * 1000:g} mm bevel is bigger than the {rad * 1000:.4g} mm rim")
        w.put(opid, {"kind": "edge", "faces": [plane, wall], "radius": radius, "mode": profile, "convex": convex}, True)
        w.join(opid, opid, convex)
        return
    E, d, n0, n1 = (feat.info[k] for k in ("E", "d", "n0", "n1"))
    s0, s1 = feat.info["s0"], feat.info["s1"]
    if s1 - s0 < 2.0 * radius:
        raise OpError(f"{feat.name} is {(s1 - s0) * 1000:.4g} mm long: too short for a {radius * 1000:g} mm bevel")
    convex = _convex(w, E + 0.5 * (s0 + s1) * d, d, n0, n1)
    mid = E + 0.5 * (s0 + s1) * d
    sg = 1.0 if convex else -1.0
    t0 = np.cross(d, n0)
    t0 *= (-sg if t0 @ n1 > 0 else sg) * 1.0
    t1 = np.cross(d, n1)
    t1 *= (-sg if t1 @ n0 > 0 else sg) * 1.0
    t0, t1 = t0 / np.linalg.norm(t0), t1 / np.linalg.norm(t1)
    if not segments and profile in ("round", "chamfer", "smooth"):  # exact: the same blend the seams use
        f0 = {"kind": "halfspace", "normal": [float(v) for v in n0], "offset": float(n0 @ E)}
        f1 = {"kind": "halfspace", "normal": [float(v) for v in n1], "offset": float(n1 @ E)}
        w.put(f"{opid}/f0", f0, True)
        w.put(f"{opid}/f1", f1, True)
        both = [f"{opid}/f0", f"{opid}/f1"]
        bkind = "intersect" if convex else "union"
        w.put(f"{opid}/sharp", {"kind": bkind, "children": both}, True)
        w.put(f"{opid}/soft", {"kind": bkind, "children": both, "blend": profile, "radius": radius}, True)
        kids = [f"{opid}/sharp", f"{opid}/soft"] if convex else [f"{opid}/soft", f"{opid}/sharp"]
        w.put(f"{opid}/sliver", {"kind": "subtract", "children": kids}, True)
        inward = -(n0 + n1) if convex else (n0 + n1)
        inward = inward / np.linalg.norm(inward)
        Rb = np.stack([d, inward, np.cross(d, inward)], 1)
        w.put(f"{opid}/extent", {"kind": "box", "size": [float(s1 - s0), 4.0 * radius, 4.0 * radius],
                                 "transform": {"translate": [float(v) for v in mid], "rotate": _euler(Rb)}}, True)  # fmt: skip
        w.put(opid, {"kind": "intersect", "children": [f"{opid}/sliver", f"{opid}/extent"]}, True)
    else:  # a polygon section swept along the edge: segments, or a custom profile shape
        T0, T1 = E + radius * t0, E + radius * t1
        pts = [E, *profile_points(T0, T1, E, profile, int(segments), float(shape))]
        X = t0
        Y = np.cross(d, X)
        p2 = [[float((p - E) @ X), float((p - E) @ Y)] for p in pts]
        Rb = np.stack([X, Y, d], 1)
        org = E + 0.5 * (s0 + s1) * d
        w.put(opid, {"kind": "profile", "points": p2, "depth": float(s1 - s0),
                     "transform": {"translate": [float(v) for v in org], "rotate": _euler(Rb)}}, True)  # fmt: skip
    w.join(opid, opid, convex)


def _loopcut(w: _Work, feat: F.Feature, opid: str, count: int, slide: float) -> list[str]:
    owners = {r["shape"] for r in feat.refs}
    if len(owners) != 1 or feat.info.get("rim"):
        raise OpError("a loop cut runs across one box's own edge: aim at an edge of a box")
    shape = feat.refs[0]["shape"]
    n = w.node(shape)
    if n["kind"] != "box":
        raise NeedsCage(f"{shape} is a {n['kind']}: a loop cut on it {CAGE_ONLY}")
    if float(n.get("round", 0.0)) > 0:
        raise OpError(f"{shape} has a corner radius: a loop cut would show a groove (bevel its edges instead)")
    R, t, s = F.frame(n)
    ax = int(np.argmax(np.abs(R.T @ feat.info["d"])))
    L = float(n["size"][ax])
    gap = 1.0 / (count + 1)
    cuts = [(k + 1) * gap + float(slide) * 0.5 * gap for k in range(count)]
    bounds = [0.0, *cuts, 1.0]
    names = [shape] + [f"{opid}-{k}" for k in range(1, count + 1)]
    pieces = []
    for k, nm in enumerate(names):
        a, b = bounds[k], bounds[k + 1]
        p = copy.deepcopy(n)
        size = [float(v) for v in n["size"]]
        size[ax] = (b - a) * L
        loc = np.zeros(3)
        loc[ax] = -0.5 * L + 0.5 * (a + b) * L
        p.setdefault("transform", {})["translate"] = [float(v) for v in t + s * (R @ loc)]
        p["size"] = size
        pieces.append((nm, p))
    parent, _ = w.parent_of(shape)
    w.put(shape, pieces[0][1])
    for nm, p in pieces[1:]:
        w.put(nm, p, True)
    w.put(opid, {"kind": "union", "children": names}, True)
    w.replace_child(parent, shape, opid)
    # lineage: the far face (and its corners) now belong to the last piece
    last, plus = names[-1], "+" + "xyz"[ax]
    w.rename[f"{shape}.{plus}"] = f"{last}.{plus}"
    for sx in "+-":
        for sy in "+-":
            for sz in "+-":
                role = f"{sx}x{sy}y{sz}z"
                if role[2 * ax] == "+":
                    w.rename[f"{shape}.{role}"] = f"{last}.{role}"
    return names


def _rip(w: _Work, feat: F.Feature) -> None:
    from splatchar.model.gesture import _path

    a, b = (r["shape"] for r in feat.refs)
    if a == b:
        raise OpError("rip opens the seam between two parts: aim at an edge where two shapes meet")
    pa, pb = _path(w.r, a), _path(w.r, b)
    common = [x for x, y in zip(pa, pb, strict=False) if x == y]
    if not common:
        raise OpError("those two shapes are not joined")
    j = common[-1]
    n = w.node(j)
    if n.get("blend", "sharp") == "sharp":
        raise OpError(f"the seam between {a} and {b} is already sharp: nothing to rip (it needs a cage to tear a face)")
    n["blend"], n["radius"] = "sharp", 0.0
    w.put(j, n)


def _remove(w: _Work, shape: str, need_cut: bool) -> None:
    pol, _ = F.placement(w.r, shape)
    if need_cut and pol > 0:
        raise OpError(f"{shape} adds material: Grid Fill closes a hole a cutter made (aim at the hole's wall)")
    parent, _ = w.parent_of(shape)
    w.replace_child(parent, shape, None)


# -- applying a list ---------------------------------------------------------------------------------
def _resolve(w: _Work, op: dict) -> tuple[F.Feature, str]:
    name = F.rename(op["target"], w.rename)
    try:
        return F.resolve(w.r, name), "ok"
    except F.FeatureError as first:
        a = op.get("anchor") or {}
        if "p" not in a:
            raise
        got = nearest(w.r, F.kind_of(name), np.asarray(a["p"], np.float64),
                      np.asarray(a["n"], np.float64) if a.get("n") else None, strict=True)  # fmt: skip
        if got is None:
            raise first from None
        return got, "moved"


def nearest(r, kind: str, p: np.ndarray, n: np.ndarray | None, strict: bool = False) -> F.Feature | None:
    """The feature of ``kind`` nearest point ``p`` (and facing along ``n``). Strict (the cook's fallback): within
    2% of the part's size and 5 degrees; loose (Rebind to nearest): anywhere, within 45 degrees."""
    lo, hi = r.bounds()
    size = float(np.max(np.asarray(hi) - np.asarray(lo)))
    reach, cos = (0.02 * size, np.cos(np.radians(5))) if strict else (np.inf, np.cos(np.radians(45)))
    best = None
    for f in F.all_features(r, kind):
        if n is not None and f.normal is not None and float(f.normal @ n) < cos:
            continue
        dist = float(np.linalg.norm(f.point - p))
        if dist <= reach and (best is None or dist < best[0]) and F.visible(r, f):
            best = (dist, f)
    return None if best is None else best[1]


def apply(f: FieldModel, ops: list[dict], node_id: str, frame: float = 0.0, rollback: int = -1
          ) -> tuple[FieldModel, list[dict]]:  # fmt: skip
    """Apply the op list to field ``f``: the edited field (root ``node_id``) and one report row per op
    ``{index, id, op, target, status, reason, resolved}``. ``rollback`` >= 0 applies only the ops before it."""
    w = _Work(f.nodes, f.root)
    report: list[dict] = []
    made: dict[str, int] = {}  # shape id -> the op (index) that made it
    for i, op in enumerate(ops):
        row = {"index": i, "id": op["id"], "op": op["op"], "target": op["target"], "status": "ok", "reason": ""}
        report.append(row)
        for k in _made_ids(op):
            made[k] = i
        if 0 <= rollback <= i:
            row.update(status="rolled back", reason=f"after the rollback bar (op {rollback + 1})")
            continue
        if op.get("on", True) is False:
            row.update(status="off", reason="turned off")
            continue
        owners = [o for t in targets_of(op) for o in F.owners_of(F.rename(t, w.rename))]
        blocker = next((made[o] for o in owners if o in made and made[o] < i
                        and report[made[o]]["status"] not in ("ok", "moved")), None)  # fmt: skip
        if blocker is not None:
            row.update(status="blocked", reason=f"blocked by op {blocker + 1} ({report[blocker]['status']})")
            continue
        snap = w.snapshot()
        try:
            feat, how = _resolve(w, op)
            row["resolved"] = feat.name
            if how == "moved":
                row.update(status="moved", reason=f"{op['target']} is gone: used {feat.name}, the same place")
            more = [F.resolve(w.r, F.rename(x, w.rename)) for x in op.get("with") or []]
            _run(w, op, feat, value_at(op, frame), more)
            w.r.evaluate(np.zeros((1, 3)))
            w.r.bounds()
        except (FieldError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as e:
            w.restore(snap)
            row.update(status="red", reason=str(e).replace("\n", " ") or type(e).__name__)
            if isinstance(e, NeedsCage) or (op["op"] in CAGE_OPS and "not a cage" in str(e)):
                row["needs_cage"] = True
    nodes = w.r.nodes
    root = {"kind": "union", "children": [w.r.root]}
    from splatchar.model.recipe import RecipeError, check_node

    try:
        check_node(node_id, root, nodes)
    except RecipeError as e:
        raise FieldError(str(e)) from None
    nodes = {**nodes, node_id: root}
    out = FieldModel(nodes, node_id, f.tags)
    out.cached("edit_report", lambda: report)
    return out, report


def _made_ids(op: dict) -> list[str]:
    if op["op"] == "cage":  # the cage: ops after it on that shape wait on it
        return [op["target"]]
    if op["op"] in ("extrude", "inset", "bevel"):
        return [op["id"]]
    if op["op"] == "loopcut":
        return [op["id"]] + [f"{op['id']}-{k}" for k in range(1, int(op.get("count", 1)) + 1)]
    return []


def on_cage(r, feat: F.Feature) -> bool:
    n = r.nodes.get(feat.owner)
    return n is not None and n.get("kind") == "cage"


def _run(w: _Work, op: dict, feat: F.Feature, v, more: list | None = None) -> None:
    kind = op["op"]
    more = more or []
    if kind == "cage" or (on_cage(w.r, feat) and not (feat.kind == "part" and kind in ("move", "rotate", "fill"))):
        from . import cage_ops

        if kind == "scale" and feat.kind == "part":
            cage_ops.part_scale(w, feat.owner, v, _pivot(w, feat.owner, op))
            return
        cage_ops.run(w, op, feat, more, v)
        return
    if kind in CAGE_OPS or (kind in ("move", "rotate", "scale") and feat.kind in ("edge", "corner")) or \
            (kind in ("rotate", "scale") and feat.kind == "face") or (kind == "move" and isinstance(v, list)
                                                                      and feat.kind != "part") or op.get("falloff") \
            or (kind == "extrude" and (isinstance(v, list) or more)):  # fmt: skip
        what = {"edge": "an edge", "face": "a face", "part": "a part", "corner": "a corner"}[feat.kind]
        raise NeedsCage(f"{kind} of {what} of {feat.owner} {CAGE_ONLY}")
    if kind == "move":
        if feat.kind == "face":
            _move_face(w, feat, float(v))
        else:
            _move_part(w, feat.owner, v)
    elif kind == "rotate":
        _rotate_part(w, feat.owner, v, _pivot(w, feat.owner, op))
    elif kind == "scale":
        _scale_part(w, feat.owner, v, _pivot(w, feat.owner, op))
    elif kind in ("extrude", "inset"):
        _grow_on_face(w, feat, op["id"], float(v), float(op.get("thickness", 0.0)) if kind == "inset" else 0.0)
    elif kind == "bevel":
        _bevel(w, feat, op["id"], float(v), op.get("profile", "round"), int(op.get("segments", 0)),
               float(op.get("shape", 0.5)))  # fmt: skip
    elif kind == "loopcut":
        _loopcut(w, feat, op["id"], int(op.get("count", 1)), float(op.get("slide", 0.0)))
    elif kind == "rip":
        _rip(w, feat)
    elif kind == "fill":
        _remove(w, feat.owner, need_cut=True)
    elif kind == "delete":
        _remove(w, feat.owner, need_cut=False)


def report_of(f: FieldModel) -> list[dict] | None:
    """The op report a Field Edit node's output carries (None for any other field)."""
    return f.cached("edit_report", lambda: None)


# -- readouts ---------------------------------------------------------------------------------------
def wall_thickness(f: FieldModel, point, normal, limit: float | None = None) -> float | None:
    """How thick the solid is behind a surface point, straight in along -normal (metres), or None if the ray
    never comes out (a closed solid always does)."""
    p = np.asarray(point, np.float64)
    n = np.asarray(normal, np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    lo, hi = f.bounds()
    size = float(np.max(hi - lo))
    limit = limit or 2.0 * size
    eps = 1e-5 * size
    t = 2.0 * eps
    for _ in range(400):
        d = float(f.distance((p - t * n)[None])[0])
        if d > 0:
            lo_t, hi_t = t - max(abs(d), eps) * 2.0, t  # refine the exit by bisection
            lo_t = max(lo_t, 0.0)
            for _ in range(30):
                m = 0.5 * (lo_t + hi_t)
                if float(f.distance((p - m * n)[None])[0]) > 0:
                    hi_t = m
                else:
                    lo_t = m
            return 0.5 * (lo_t + hi_t)
        t += max(abs(d), eps)
        if t > limit:
            return None
    return None


def stress_factor(height: float, radius: float) -> float:
    """Stress concentration at an inside corner, Kt = 1 + 2 sqrt(h / rho) (Inglis' notch estimate with the step
    height ``h`` as the notch depth and the fillet radius as the root radius); capped at 6 for sharp corners."""
    if radius <= 0:
        return 6.0
    return float(min(6.0, 1.0 + 2.0 * np.sqrt(max(height, 0.0) / radius)))
