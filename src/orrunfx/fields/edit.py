# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on fields (M1): the Edit Shape node's op list, applied on named features at cook time.

Hand edits on one object go into one Edit Shape node after it: an ordered list of ops, each aimed at a named
feature (``fields.features``: ``hull.+z``, ``hull.+z|hull.-y``, ``hull.+x+y+z``, ``hull``). Every cook resolves
the names again on whatever comes in, so an upstream change (the hull gets taller) re-applies the whole list;
an op whose feature is gone, or that no longer fits, turns red with the reason and the rest keep working. Ops on
a shape a red op made are "blocked by op N".

Ops keep primitives parametric (the M1 tier): moving a face resizes its shape, extrude and inset add a box or
cylinder on a flat face, bevel cuts or fills an exact sliver along one edge, loop cut splits a box. An edit a
primitive can't express (moving one corner or edge, a sideways face move) needs the poly cage, which is opt-in:
its row is marked ``needs_cage`` and the edit is refused until the user converts the shape (a ``cage`` op, which
turns a primitive into a clean, fully creased cage with the same surface: ``fields.cage_ops``). A knife on a flat
face stays a field edit: the cut-out region becomes a prism of its own whose cap can be pushed, extruded, inset or
bevelled like any face. Ops on a cage's faces, edges and corners are Blender's box-modelling
verbs (``orrunfx.fields.core.cage_edit``); ``with`` lists an op's other features (a region extrude, the second face of
a bridge, the other edges of one bevel), ``path`` a knife's points.

Op dicts (JSON in the node's ``ops`` parameter)::

    {"id": "bracket_edit:3", "op": "extrude", "target": "hull.+z", "value": 0.02, "on": true,
     "anchor": {"p": [x, y, z], "n": [x, y, z]}, "keys": {"value": [[frame, value], ...]}, ...}

``id`` is stable for the life of the op (reorder, expand and collapse keep it); a shape the op makes is named
after it (``bracket_edit:3``, a loop cut's extra pieces ``bracket_edit:3-1`` ...). Values are metres and
degrees, along the axes of the field that comes in: for an object that is turned or scaled, its own (its transform
step comes after its edits, as Blender keeps an object's transform outside its mesh).
"""

from __future__ import annotations

import copy
import json
from itertools import pairwise

import numpy as np

from . import features as F
from .model import FieldError, FieldModel
from .settle import settled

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
         "knife": ("corner", "edge", "face"), "bridge": ("face",), "slide": ("edge", "corner"), "merge": ("corner", "edge", "face", "part"),
         "dissolve": ("face", "edge", "corner"), "spin": ("face",), "crease": ("edge",)}  # fmt: skip
CAGE_ONLY = "needs a cage"


class OpError(FieldError):
    """An op that can't apply: its row turns red with this message."""


class NeedsCage(OpError):
    """An op a primitive can't express but its poly cage can: Edit mode promotes the shape and tries again."""


def _sdf():
    from .core import sdf

    return sdf


def _euler(R: np.ndarray) -> list[float]:
    from .core.gesture import _euler_xyz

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
        raise FieldError(f"at most {MAX_OPS} ops in one Edit Shape node (expand it into several)")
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
            raise FieldError(f"op {i + 1}: value must be a number of meters (or [x, y, z])")
    elif kind in ("inset", "bevel"):
        if not _num(v):
            raise FieldError(f"op {i + 1}: value must be a number of meters")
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
    if kind == "inset" and not _num(op.get("thickness", 0.0)):
        raise FieldError(f"op {i + 1}: inset thickness must be a number of metres (below 0: outwards)")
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
        from .core.cage_edit import FALLOFFS

        if not isinstance(fo, dict) or not _num(fo.get("radius", 0.0)) or float(fo.get("radius", 0.0)) < 0 \
                or fo.get("curve", "smooth") not in FALLOFFS:  # fmt: skip
            raise FieldError(f"op {i + 1}: falloff is {{radius: meters, curve: {'/'.join(FALLOFFS)}, connected}}")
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
        if k == "face":  # the field knife: points [x, y, z] on the face, a closed loop when the last is the first
            for p in path:
                _vec(p, "path", i)
            return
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
                raise FieldError(f"op {i + 1}: merge by distance needs a distance in meters above 0")
        else:
            at = op.get("at", "centre")
            if isinstance(at, list):
                _vec(at, "at", i)
            elif at not in MERGE_AT:
                raise FieldError(f"op {i + 1}: at must be center, first, last or a point [x, y, z]")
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
    """Whether any op in a Edit Shape node's ops text has keys (then its result changes with the frame)."""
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
        from .core.recipe import Recipe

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
        from .core.recipe import RecipeError, check_node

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
        from .core.gesture import _path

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
    if F.prism(n):
        if role not in ("+z", "-z"):
            raise OpError(f"{feat.name} is a side of a knife cut: push its cap ({shape}.+z or .-z) instead")
        grow("depth", delta)
        shift[2] = 0.5 * delta * (1.0 if role[0] == "+" else -1.0)
        if f"{shape}/hole" in w.r.nodes:
            _follow_cap(w, shape, n, role, R, t, s, shift)
    elif role in F.BOX_FACES and k == "box":
        ax, sgn = "xyz".index(role[1]), (1.0 if role[0] == "+" else -1.0)
        size = [float(v) for v in n["size"]]
        size[ax] += delta
        if size[ax] <= 0:
            raise OpError(f"that would close {shape} completely")
        if float(n.get("round", 0.0)) > 0.5 * min(size):
            raise OpError(f"{shape}'s corner radius would be bigger than the box")
        n["size"] = size
        shift[ax] = 0.5 * delta * sgn
        out = sgn * R[:, ax]
        _bevels_follow(w, shape, face=(out, float(out @ (t + 0.5 * s * float(w.r.nodes[shape]["size"][ax]) * out)), delta * s))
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


def _follow_cap(w: _Work, shape: str, n: dict, role: str, R, t, s: float, shift: np.ndarray) -> None:
    """Keep a knife region's hole starting at its cut-side cap: the hole runs from the cap out past the face, so
    the pocket's walls and floor are one solid's surface (no flush seam inside the part under the floor or the
    walls, which reads as specks along the edges)."""
    h = w.node(f"{shape}/hole")
    _, th, _ = F.frame(h)
    z = R[:, 2]
    sgn = 1.0 if float((th - t) @ z) > 0 else -1.0
    if role != ("+z" if sgn > 0 else "-z"):
        return  # the far cap: the hole stays where it is
    tp = t + s * (R @ shift)
    cap = tp + sgn * 0.5 * s * float(n["depth"]) * z
    outer = th + sgn * 0.5 * s * float(h["depth"]) * z
    length = float((outer - cap) @ (sgn * z))
    if length <= 1e-6 * s * float(n["depth"]):  # pushed out past the hole's far end: no hole is needed there
        length = 1e-6 * s * float(n["depth"])
        outer = cap + sgn * length * z
    h["depth"] = length / s
    h.setdefault("transform", {})["translate"] = [float(v) for v in 0.5 * (cap + outer)]
    w.put(f"{shape}/hole", h)


def _move_part(w: _Work, shape: str, vec) -> None:
    n = w.node(shape)
    _, t, _ = F.frame(n)
    n.setdefault("transform", {})["translate"] = [float(v) for v in t + np.asarray(vec, np.float64)]
    w.put(shape, n)
    _bevels_follow(w, shape, move=vec)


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
    _bevels_follow(w, shape, R=Rd, pivot=pivot - off)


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
    _bevels_follow(w, shape, scale=fac, pivot=pivot - off)


def _grow_on_face(w: _Work, feat: F.Feature, opid: str, depth: float, inset: float) -> None:
    """Extrude (inset 0) or inset-and-extrude a flat face: a new box or cylinder in the face's own frame,
    joined on top (out) or cut in (``depth`` < 0). ``depth`` 0 makes the inset face itself, ready to pull."""
    ref = feat.refs[0]
    if inset < 0 and depth < 0:
        raise OpError("an inset that goes outwards can only be raised, not pushed in")
    if not feat.info.get("flat"):
        raise NeedsCage(f"{feat.name} is curved: extruding it {CAGE_ONLY}")
    if ref.get("inside"):
        raise OpError(f"{feat.name} is the inside of a cut: move it (G) to make the cut deeper or shallower")
    src = w.r.nodes[ref["shape"]]
    R, t, s = F.frame(src)
    _, off = F.placement(w.r, ref["shape"])
    role = ref["face"]
    if F.prism(src):
        _grow_on_cap(w, feat, src, opid, depth, inset)
        return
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
                raise OpError(f"the inset is wider than {feat.name}")
        new = {"kind": "box", "size": size, "transform": xf}
    else:  # a cap: a cylinder on it
        rad = h[0] - inset
        if rad <= tiny:
            raise OpError(f"the inset is wider than {feat.name}")
        new = {"kind": "cylinder", "radius": float(rad), "height": float(thick), "transform": xf}
    w.put(opid, new, True)
    w.join(opid, opid, cut)


# -- the field knife: a cut along a curve on a flat face -----------------------------------------------------
_CYCLE = {0: (1, 2), 1: (2, 0), 2: (0, 1)}  # the box axes a knife prism's local x, y run along (z: the face's)


def _grow_on_cap(w: _Work, feat: F.Feature, src: dict, opid: str, depth: float, inset: float) -> None:
    """Extrude or inset-and-extrude a knife prism's cap: a new prism of the cap's outline (moved in by ``inset``)."""
    role = feat.refs[0]["face"]
    if role not in ("+z", "-z"):
        raise OpError(f"{feat.name} is a side of a knife cut: extrude or inset its cap instead")
    R, t, s = F.frame(src)
    _, off = F.placement(w.r, feat.refs[0]["shape"])
    sgn = 1.0 if role[0] == "+" else -1.0
    poly = np.asarray(src["points"], np.float64)
    if _area(poly) < 0:
        poly = poly[::-1]
    if inset:
        poly = _offset_poly(poly, float(inset) / s, float(inset))
    tiny = 1e-4 * w.size()
    d = float(depth)
    if abs(d) < tiny:
        thick, centre_off, cut = tiny, -0.5 * tiny, False
    elif d > 0:
        thick, centre_off, cut = d, 0.5 * d, False
    else:
        thick, centre_off, cut = -d + tiny, -0.5 * (-d) + 0.5 * tiny, True
    z = sgn * (0.5 * float(src["depth"]) + centre_off / s)
    xf = copy.deepcopy(src.get("transform") or {})
    xf["translate"] = [float(v) for v in off + t + s * (R @ np.array([0.0, 0.0, z]))]  # joined at the top
    new = {"kind": "profile", "mode": "extrude", "points": [[float(a), float(b)] for a, b in poly],
           "depth": thick / s, "named": True, "transform": xf}  # fmt: skip
    w.put(opid, new, True)
    w.join(opid, opid, cut)


def _knife_region(r, feat: F.Feature, path: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """The region a knife ``path`` fences off on a flat face: its counter-clockwise outline in the prism's own
    frame, that frame's axes in the shape's frame (columns, the last square to the face) and the shape's depth
    along it. On a box face an open line splits off the smaller side; on a knife prism's cap the loop must be
    closed."""
    ref = feat.refs[0]
    if ref.get("inside"):
        raise OpError(f"{feat.name} is the inside of a cut: knife the face it was cut into instead")
    shape, role = ref["shape"], ref["face"]
    n = r.nodes[shape]
    R, t, s = F.frame(n)
    _, off = F.placement(r, shape)
    if n["kind"] == "box" and role in F.BOX_FACES:
        if float(n.get("round", 0.0)) > 0:
            raise OpError(f"{shape} has a corner radius: a knife needs a sharp-edged face")
        ax = "xyz".index(role[1])
        o0, o1 = _CYCLE[ax]
        L = np.eye(3)[:, [o0, o1, ax]]  # prism frame in the box's own frame (a rotation: cyclic axes)
        size = np.asarray(n["size"], np.float64)
        hx, hy, depth = 0.5 * size[o0], 0.5 * size[o1], float(size[ax])
        outline = None
    elif F.prism(n) and role in ("+z", "-z"):
        L = np.eye(3)
        depth = float(n["depth"])
        outline = np.asarray(n["points"], np.float64)
        hx = hy = 0.0
    else:
        raise OpError(f"{feat.name}: the knife cuts flat box faces and the caps of earlier knife cuts")
    # the path in the prism's 2D frame (on the face plane)
    loc = np.array([((p - off - t) @ R) / s for p in path]) @ L
    pts = loc[:, :2]
    tol = 1e-4 * max(hx, hy, float(np.ptp(pts)) if len(pts) else 0.0, 1e-6)
    closed = len(pts) >= 4 and float(np.linalg.norm(pts[0] - pts[-1])) <= max(tol, 0.02 * float(np.ptp(pts, 0).max()))
    if closed:
        poly = pts[:-1]
        if len(poly) < 3:
            raise OpError("a closed knife loop needs at least three points")
        inside = (lambda q: _in_poly(q, outline)) if outline is not None else (
            lambda q: abs(q[0]) < hx - tol and abs(q[1]) < hy - tol)  # fmt: skip
        if not all(inside(q) for q in poly):
            raise OpError(f"the knife loop runs off {feat.name}: keep it inside the face")
    else:
        if outline is not None:
            raise OpError("on a knife cut's cap the knife draws a closed loop (click the first point again)")
        poly = _split_rect(pts, hx, hy)
    _simple(poly)
    return (poly[::-1] if _area(poly) < 0 else poly), L, depth


def knife_outline(r, name: str, path) -> np.ndarray:
    """What a knife ``path`` on face ``name`` would cut out, before it is cut: the region's outline on the face,
    world points (n, 3). Raises OpError or FeatureError with the reason when that path can't cut."""
    feat = F.resolve(r, name)
    poly, L, depth = _knife_region(r, feat, [np.asarray(p, np.float64) for p in path])
    ref = feat.refs[0]
    R, t, s = F.frame(r.nodes[ref["shape"]])
    _, off = F.placement(r, ref["shape"])
    z = (0.5 if ref["face"][0] == "+" else -0.5) * depth
    return off + t + s * np.column_stack([poly, np.full(len(poly), z)]) @ (R @ L).T


def _knife(w: _Work, feat: F.Feature, opid: str, path: list[np.ndarray]) -> None:
    """Cut a flat face along ``path`` (points on it; a closed loop when the last point is back on the first, else
    an open line from edge to edge). The region the cut fences off becomes a prism of its own (``opid``, caps
    ``+z``/``-z`` and sides ``s0``...) standing in a matching hole through the shape, so its cap is a face like
    any other: push it in for a pocket, out for a boss, inset, extrude or bevel it. The rest of the face keeps its
    name."""
    poly, L, depth = _knife_region(w.r, feat, path)
    shape, role = feat.refs[0]["shape"], feat.refs[0]["face"]
    R, t, s = F.frame(w.r.nodes[shape])
    Rw = R @ L
    xf = {"translate": [float(v) for v in t], "rotate": _euler(Rw)}
    if s != 1.0:
        xf["scale"] = s
    pl = [[round(float(a), 9), round(float(b), 9)] for a, b in poly]
    # the hole runs from the region's cut-side cap out past the face (pushing the cap moves its start along,
    # _follow_cap), so a pocket's floor and walls are the surface of one solid, with no flush seam inside
    sgn = 1.0 if role[0] == "+" else -1.0
    zc = sgn * 2.0 * depth
    hx_ = copy.deepcopy(xf)
    hx_["translate"] = [float(v) for v in t + s * (R @ (L @ np.array([0.0, 0.0, zc])))]
    w.put(f"{opid}/hole", {"kind": "profile", "mode": "extrude", "points": pl, "depth": 3.0 * depth,
                           "transform": hx_}, True)  # fmt: skip
    w.put(opid, {"kind": "profile", "mode": "extrude", "points": pl, "depth": depth, "named": True,
                 "transform": copy.deepcopy(xf)}, True)  # fmt: skip
    parent, _ = w.parent_of(shape)
    w.put(f"{opid}/rest", {"kind": "subtract", "children": [shape, f"{opid}/hole"]}, True)
    w.put(f"{opid}/u", {"kind": "union", "children": [f"{opid}/rest", opid]}, True)
    w.replace_child(parent, shape, f"{opid}/u")


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _in_poly(q, poly: np.ndarray) -> bool:
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    hit = ((y > q[1]) != (y2 > q[1])) & (q[0] < (x2 - x) * (q[1] - y) / np.where(y2 == y, 1e-30, y2 - y) + x)
    return bool(np.count_nonzero(hit) % 2)


def _simple(poly: np.ndarray) -> None:
    """Refuse a knife outline that crosses itself (its prism would be inside out)."""
    n = len(poly)
    if n < 3 or abs(_area(poly)) < 1e-14:
        raise OpError("the knife outline encloses nothing")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                raise OpError("the knife line crosses itself")


def _split_rect(pts: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """The smaller of the two regions an open line from edge to edge cuts a 2hx x 2hy rectangle into: its ends
    are carried straight on to the rectangle's edge, the points between must be inside."""
    if len(pts) < 2:
        raise OpError("an open knife cut needs at least two points")
    eps = 1e-6 * max(hx, hy)
    mid = [np.clip(q, [-hx + eps, -hy + eps], [hx - eps, hy - eps]) for q in pts[1:-1]]
    if any(np.linalg.norm(a - b) > 1e-3 * max(hx, hy) for a, b in zip(mid, pts[1:-1], strict=True)):
        raise OpError("the knife line leaves the face: keep the points between its ends on the face")

    def to_edge(p, q):  # from q through p on to the rectangle's edge
        d = p - q
        if np.linalg.norm(d) < 1e-15:
            raise OpError("two knife points are on top of each other")
        ts = [tt for tt in ((np.sign(d[0]) * hx - q[0]) / d[0] if abs(d[0]) > 1e-15 else np.inf,
                            (np.sign(d[1]) * hy - q[1]) / d[1] if abs(d[1]) > 1e-15 else np.inf) if tt > 0]
        return q + min(ts) * d

    a = to_edge(pts[0], pts[1] if len(pts) > 1 else pts[0])
    b = to_edge(pts[-1], pts[-2])
    line = [a, *mid, b]

    def per(p):  # position round the rectangle, counter-clockwise from the (-hx, -hy) corner
        x, y = float(p[0]), float(p[1])
        if abs(y + hy) <= eps:
            return x + hx
        if abs(x - hx) <= eps:
            return 2 * hx + y + hy
        if abs(y - hy) <= eps:
            return 2 * hx + 2 * hy + hx - x
        return 4 * hx + 2 * hy + hy - y

    corners = [((-hx, -hy), 0.0), ((hx, -hy), 2 * hx), ((hx, hy), 2 * hx + 2 * hy), ((-hx, hy), 4 * hx + 2 * hy)]
    full = 4 * hx + 4 * hy

    def walk(p_from, p_to):  # corners met going counter-clockwise from p_from to p_to
        s0, s1 = per(p_from), per(p_to)
        span = (s1 - s0) % full
        return [np.array(c) for c, sc in sorted(corners, key=lambda c: (c[1] - s0) % full)
                if 0 < (sc - s0) % full < span]

    if np.linalg.norm(a - b) < 1e-9:
        raise OpError("the knife line has to cross the face from one edge to another")
    left = np.array(line + walk(b, a))
    right = np.array(line[::-1] + walk(a, b))
    return left if abs(_area(left)) <= abs(_area(right)) else right


def _offset_poly(poly: np.ndarray, d: float, shown: float | None = None) -> np.ndarray:
    """A counter-clockwise outline moved in by ``d`` (mitred corners); refuses an inset that turns it inside out."""
    n = len(poly)
    e = np.roll(poly, -1, 0) - poly
    nrm = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-18)  # outward
    out = []
    for i in range(n):
        p0, n0 = poly[i - 1] - d * nrm[i - 1], nrm[i - 1]
        p1, n1 = poly[i] - d * nrm[i], nrm[i]
        A = np.stack([n0, n1])
        if abs(np.linalg.det(A)) < 1e-9:
            out.append(poly[i] - d * n1)
        else:
            out.append(np.linalg.solve(A, [n0 @ p0, n1 @ p1]))
    out = np.asarray(out)
    e2 = np.roll(out, -1, 0) - out
    if _area(out) <= 0 or np.any(np.einsum("ij,ij->i", e, e2) <= 0):
        raise OpError(f"an inset of {d if shown is None else shown:.4g} m is wider than the face")
    return out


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
    own = {r["shape"] for r in feat.refs} == {feat.owner} and w.r.nodes[feat.owner]["kind"] == "box"
    if own and not segments and profile in ("round", "chamfer", "smooth"):
        _bevel_own_edge(w, feat.owner, opid, E, n0, n1, radius, profile)
        return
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
        rim = profile_points(T0, T1, E, profile, int(segments), float(shape))
        if own and (profile != "curve" or shape >= 0.25):  # it bulges: flat cuts
            _bevel_own_edge(w, feat.owner, opid, E, n0, n1, radius, "flat", rim)
            return
        # past the two faces: where a cut's side lies in a face, what is left has no thickness and draws as teeth
        pad = sg * 0.5 * radius
        pts = [E + pad * (n0 + n1) / max(1.0 + float(n0 @ n1), 0.2), T0 + pad * n0, *rim, T1 + pad * n1]
        X = t0
        Y = np.cross(d, X)
        p2 = [[float((p - E) @ X), float((p - E) @ Y)] for p in pts]
        Rb = np.stack([X, Y, d], 1)
        org = E + 0.5 * (s0 + s1) * d
        w.put(opid, {"kind": "profile", "points": p2, "depth": float(s1 - s0),
                     "transform": {"translate": [float(v) for v in org], "rotate": _euler(Rb)}}, True)  # fmt: skip
    w.join(opid, opid, convex)


def _bevel_own_edge(w: _Work, shape: str, opid: str, E, n0, n1, radius: float, profile: str, rim: list | None = None) -> None:
    """A bevel between two faces of one box: the box is kept inside those two faces with their edge blended. A cut laid over the
    old corner instead leaves a surface of no thickness where the faces were, which draws as teeth along the bevel. ``rim``: the
    section's corners from one face to the other, one flat cut between each two."""
    pol, off = F.placement(w.r, shape)
    both = [f"{opid}/f0", f"{opid}/f1"]
    if rim is not None:
        d = np.cross(n0, n1)
        cuts = []
        for i, (a, b) in enumerate(pairwise(rim)):
            n = np.cross(d, b - a)
            size = float(np.linalg.norm(n))
            if size < 1e-12:
                continue
            n *= (1.0 if n @ (n0 + n1) > 0 else -1.0) * pol / size
            cuts.append(f"{opid}/s{i}")
            w.put(cuts[-1], {"kind": "halfspace", "normal": [float(v) for v in n], "offset": float(n @ (a - off))}, True)
    for k, n in zip(both, (n0, n1), strict=True):  # (a cutter's faces point into the hole it makes)
        n = pol * np.asarray(n, np.float64)
        w.put(k, {"kind": "halfspace", "normal": [float(v) for v in n], "offset": float(n @ (E - off))}, True)
    w.put(f"{opid}/fit", {"kind": "intersect", "children": both, "blend": profile, "radius": radius} if rim is None else
          {"kind": "intersect", "children": [both[0], *cuts, both[1]]}, True)
    parent, _ = w.parent_of(shape)
    w.put(opid, {"kind": "intersect", "children": [shape, f"{opid}/fit"]}, True)
    w.replace_child(parent, shape, opid)


def _bevels_follow(w: _Work, shape: str, R=None, scale=None, pivot=None, move=None, face: tuple | None = None) -> None:
    """The bevels on a box's own edges go with it: turned and scaled about ``pivot`` (in the box's space) and moved, or
    pushed along with one ``face`` (its outward normal and offset, and how far it went)."""
    at = shape
    while (at := w.parent_of(at)[0]) is not None and f"{at}/fit" in w.r.nodes:
        sides = [np.asarray(w.node(f"{at}/f{i}")["normal"], np.float64) for i in (0, 1)]
        shift = np.zeros(3)  # how the edge itself goes with a pushed face: along the other one
        for i in (0, 1):
            if face is not None and sides[i] @ face[0] > 1.0 - 1e-9 \
                    and abs(float(w.node(f"{at}/f{i}")["offset"]) - face[1]) < 1e-6 * max(1.0, abs(face[1])):
                along = sides[i] - (sides[i] @ sides[1 - i]) * sides[1 - i]
                shift = shift + face[2] * along / (along @ sides[i])
        for k in w.node(f"{at}/fit")["children"]:
            h = w.node(k)
            n, o = np.asarray(h["normal"], np.float64), float(h["offset"])
            if face is not None:
                o += float(n @ shift)
            else:
                p = np.zeros(3) if pivot is None else np.asarray(pivot, np.float64)
                was, n = n, (n if R is None else R @ n) / (1.0 if scale is None else np.asarray(scale, np.float64))
                size = float(np.linalg.norm(n))
                n = n / size
                o = (o - was @ p) / size + n @ p
                if move is not None:
                    o += n @ np.asarray(move, np.float64)
            w.put(k, {**h, "normal": [float(v) for v in n], "offset": float(o)})
        if scale is not None:
            fit = w.node(f"{at}/fit")
            if "radius" not in fit:
                continue
            w.put(f"{at}/fit", {**fit, "radius": float(fit["radius"]) * float(np.min(scale))})


def _whole_box(w: _Work, feat: F.Feature, more: list) -> bool:
    """Whether a bevel is on all twelve edges of one box with sharp corners."""
    n = w.r.nodes[feat.owner]
    if n["kind"] != "box" or float(n.get("round", 0.0)) > 0 or len(more) != 11:
        return False
    names = {feat.name, *(m.name for m in more)}
    return len(names) == 12 and all({r["shape"] for r in m.refs} == {feat.owner} for m in (feat, *more))


def _round_box(w: _Work, shape: str, radius: float, flat: bool) -> None:
    """All of a box's edges at once: the box's own corner radius, whose corners are balls and not three cuts meeting."""
    n = w.node(shape)
    r = radius / F.frame(n)[2]
    if 2.0 * r > min(float(v) for v in n["size"]):
        raise OpError(f"{shape} is too thin for a {radius * 1000:g} mm bevel on every edge")
    n["round"] = r
    if flat:
        n["flat"] = True
    w.put(shape, n)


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
    from .core.gesture import _path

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
        raise OpError("there is no hole here. Select the inside wall of a hole that a cutter made")
    parent, _ = w.parent_of(shape)
    while parent is not None and f"{parent}/fit" in w.r.nodes:  # the bevels on its own edges go with it: alone they are walls without end
        shape, (parent, _) = parent, w.parent_of(parent)
    w.replace_child(parent, shape, None)


# -- applying a list ---------------------------------------------------------------------------------
def _resolve(w: _Work, target: str, a: dict | None) -> tuple[F.Feature, str]:
    name = F.rename(target, w.rename)
    try:
        return F.resolve(w.r, name), "ok"
    except F.FeatureError as first:
        a = a or {}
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
    f = settled(f)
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
            feat, how = _resolve(w, op["target"], op.get("anchor"))
            row["resolved"] = feat.name
            if how == "moved":
                row.update(status="moved", reason=f"{op['target']} is gone: used {feat.name}, the same place")
            at = op.get("with_anchors") or []
            more = []
            for j, x in enumerate(op.get("with") or []):
                ft, how = _resolve(w, x, at[j] if j < len(at) else None)
                more.append(ft)
                if how == "moved":
                    row.update(status="moved", reason=f"{x} is gone: used {ft.name}, the same place")
            if more:
                row["with"] = [m.name for m in more]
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
    from .core.recipe import RecipeError, check_node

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
    if op["op"] == "bevel":
        return [op["id"], *(f"{op['id']}-{k}" for k in range(1, len(op.get("with") or ()) + 1))]
    if op["op"] in ("extrude", "inset") or (op["op"] == "knife" and F.kind_of(op["target"]) == "face"):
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
    if kind == "knife" and feat.kind == "face":
        _knife(w, feat, op["id"], [np.asarray(p, np.float64) for p in op["path"]])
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
        how = (float(v), op.get("profile", "round"), int(op.get("segments", 0)), float(op.get("shape", 0.5)))
        if _whole_box(w, feat, more) and how[1] in ("round", "chamfer") and not how[2]:
            _round_box(w, feat.owner, how[0], how[1] == "chamfer")
            return
        for k, name in enumerate([feat.name, *(m.name for m in more)]):
            _bevel(w, F.resolve(w.r, name), op["id"] if k == 0 else f"{op['id']}-{k}", *how)
    elif kind == "loopcut":
        _loopcut(w, feat, op["id"], int(op.get("count", 1)), float(op.get("slide", 0.0)))
    elif kind == "rip":
        _rip(w, feat)
    elif kind == "fill":
        _remove(w, feat.owner, need_cut=True)
    elif kind == "delete":
        _remove(w, feat.owner, need_cut=False)


def report_of(f: FieldModel) -> list[dict] | None:
    """The op report a Edit Shape node's output carries (None for any other field)."""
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
