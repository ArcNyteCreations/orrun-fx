# SPDX-License-Identifier: GPL-3.0-or-later
"""Named features of a field: the faces, edges, corners and parts that Edit mode selects and its ops address
(docs/FIELD_MODELING.md, "Feature names").

One spelling, everywhere (Edit Shape ops, selections, the agent, the status bar):

- part ``hull``: a whole shape, named by the recipe node that made it (the graph node for a plain shape, or
  ``edit_node:op`` for a shape an Edit op made, with ``-k`` for the k-th extra piece of a loop cut);
- face ``hull.+z``: ``+x -x +y -y +z -z`` for box faces and cylinder or cone caps (the shape's own axes, so a
  rotated box keeps its names), ``wall`` for a cylinder's side, ``side`` for a cone's, ``surface`` for spheres,
  capsules and tori;
- edge ``hull.+z|hull.-y``: the two faces that meet there, sorted, so one edge has one name (``boss.wall|plate.+z``
  is the seam where a boss stands on a plate);
- corner ``hull.+x+y+z``: a box corner, its three signs in x, y, z order; on a poly cage also the three or more
  faces that meet there, sorted and joined by ``|`` (``hull.+z|hull.e:3#0|hull.e:3#1``).

Poly cages (M2, ``fields.cage_features``) use the same spelling: a cage face has its own name, unique on the cage
(a promoted box keeps ``+x`` ... ``-z`` and its corners' sign names); faces an op made are ``<op id>#k``, and the
part before ``#`` names them as a group (a promoted cylinder's ``wall#0`` ... ``wall#15`` are ``hull.wall``).

A name says what the feature is, not where it is, so it survives any upstream change that keeps the shape: the
box gets bigger, moves, turns, gets cut. The geometric fallback is the anchor an op keeps (the point and
normal it was made on): if the name is gone, the nearest feature of the same kind facing the same way within a
reach is taken and the op is marked "moved" (see ``fields.edit``). Lineage (a loop cut hands a face on to a new
piece) is a rename table the op list keeps while it applies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .model import FieldError

BOX_FACES = ("+x", "-x", "+y", "-y", "+z", "-z")
CURVED = {"cylinder": ("wall",), "cone": ("side",), "sphere": ("surface",), "capsule": ("surface",),
          "torus": ("surface",)}  # fmt: skip
SELECT_MODES = ("vertex", "edge", "face", "part")
_CORNER = re.compile(r"^[+-]x[+-]y[+-]z$")


class FeatureError(FieldError):
    """A feature name that does not resolve: the message says why (the op turns red with it)."""


@dataclass
class Feature:
    """One resolved feature, as it is now. ``point`` is its middle (a face's centre, an edge's midpoint);
    ``normal`` the outward normal (faces), the edge's average normal (edges), the corner's diagonal (corners)."""

    name: str
    kind: str  # face | edge | corner | part
    owner: str  # the shape (part); an edge between two shapes has the first face's shape
    point: np.ndarray
    normal: np.ndarray | None = None
    refs: list[dict] = field(default_factory=list)  # recipe face refs {shape, face, offset?, inside?}
    info: dict = field(default_factory=dict)  # half extents u/v (faces), E/d/s0/s1 (edges), corners (parts)

    def describe(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "owner": self.owner, "point": [float(v) for v in self.point]}
        if self.normal is not None:
            out["normal"] = [float(v) for v in self.normal]
        for k in ("length", "area", "size"):
            if k in self.info:
                out[k] = self.info[k]
        return out


# -- names -----------------------------------------------------------------------------------------
def kind_of(name: str) -> str:
    """face, edge, corner or part, from the spelling alone."""
    if not isinstance(name, str) or not name:
        raise FeatureError("a feature name is text such as hull.+z")
    if "|" in name:
        return "edge" if name.count("|") == 1 else "corner"
    if "." not in name:
        return "part"
    role = name.rsplit(".", 1)[1]
    if _CORNER.match(role):
        return "corner"
    return "face"


def split(name: str) -> tuple[str, str]:
    """(owner, role) of a face or corner name."""
    owner, _, role = name.rpartition(".")
    return owner, role


def edge_name(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def owners_of(name: str) -> list[str]:
    """Every shape a name mentions."""
    k = kind_of(name)
    if k == "part":
        return [name]
    if "|" in name:
        return list(dict.fromkeys(split(f)[0] for f in name.split("|")))
    return [split(name)[0]]


def faces_at(name: str) -> frozenset[str]:
    """The faces that meet at a face (itself), an edge or a corner."""
    k = kind_of(name)
    if k == "part":
        return frozenset()
    if "|" in name:
        return frozenset(name.split("|"))
    owner, role = split(name)
    return frozenset(f"{owner}.{role[i:i + 2]}" for i in range(0, len(role), 2)) if k == "corner" else frozenset([name])


def convert(names: list[str], kind: str, among: list[str]) -> list[str]:
    """What stays selected when the select mode changes to ``kind``, as in Blender: a face gives its edges and corners, an edge its
    corners; the other way, whatever has every one of its corners or edges selected. ``among``: every feature there is."""
    size = {"face": 1, "edge": 2, "corner": 3}
    was = {kind_of(n) for n in names}
    if kind not in size or len(was) != 1 or not was <= set(size):
        return []
    was, have = was.pop(), set(names)
    if was == kind:
        return list(names)
    there = [(n, faces_at(n)) for n in among if kind_of(n) == kind]
    if size[was] < size[kind]:
        picked = [faces_at(n) for n in names]
        return [n for n, at in there if any(p <= at for p in picked)]
    parts = [(n, faces_at(n)) for n in among if kind_of(n) == was]
    out = []
    for n, at in there:
        own = [p for p, by in parts if at <= by]
        if own and have.issuperset(own):
            out.append(n)
    return out


def rename(name: str, table: dict) -> str:
    """The name after the lineage table (old face or part name -> new) has been applied to each face in it."""
    if not table:
        return name
    if "|" in name:
        return "|".join(sorted(table.get(f, f) for f in name.split("|")))
    return table.get(name, name)


# -- the recipe ------------------------------------------------------------------------------------
def _gesture():
    from .core import gesture

    return gesture


def _sdf():
    from .core import sdf

    return sdf


def placement(r, shape: str) -> tuple[int, np.ndarray]:
    """(+1 adds / -1 cuts, translation of everything above it) for a shape; raises if it sits under an
    operation that turns, scales, mirrors or repeats it (Edit mode can't name its faces there yet)."""
    G = _gesture()
    if shape not in r.nodes:
        raise FeatureError(f"there is no shape {shape!r} (renamed or deleted upstream?)")
    try:
        return G._polarity_and_offset(r, G._path(r, shape))
    except Exception as e:  # noqa: BLE001 - RecipeError: not in the model, or under a mirror/array/rotation
        raise FeatureError(f"{shape}: {e}") from None


def frame(n: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(rotation, translation, scale) of a recipe shape's own transform."""
    t = n.get("transform") or {}
    R = _sdf().rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    return R, np.asarray(t.get("translate", (0.0, 0.0, 0.0)), np.float64), float(t.get("scale", 1.0))


def half_extents(n: dict) -> np.ndarray | None:
    """Half sizes along the shape's own x, y, z for shapes with flat faces (box, cylinder, cone)."""
    k = n["kind"]
    if k == "box":
        return 0.5 * np.asarray(n["size"], np.float64)
    if k == "cylinder":
        return np.array([n["radius"], n["radius"], 0.5 * n["height"]], np.float64)
    if k == "cone":
        rr = max(float(n["radius1"]), float(n["radius2"]))
        return np.array([rr, rr, 0.5 * n["height"]], np.float64)
    return None


def prism(n: dict) -> bool:
    """A knife's cut-out region: an extruded profile whose faces are named (caps +z -z, sides s0...)."""
    return n["kind"] == "profile" and bool(n.get("named")) and n.get("mode", "extrude") == "extrude"


def roles(n: dict) -> tuple[str, ...]:
    k = n["kind"]
    if prism(n):
        return ("+z", "-z", *(f"s{i}" for i in range(len(n["points"]))))
    if k == "box":
        return BOX_FACES
    if k in ("cylinder", "cone"):
        return ("+z", "-z", *CURVED[k])
    return CURVED.get(k, ())


def face_ref(r, name: str) -> dict:
    """The recipe face reference ``{shape, face, offset?, inside?}`` of a face name, checked against the shape."""
    owner, role = split(name)
    n = r.nodes.get(owner)
    if n is None:
        raise FeatureError(f"there is no shape {owner!r} (renamed or deleted upstream?)")
    if role not in roles(n):
        raise FeatureError(f"{owner} is a {n['kind']}: it has no face {role!r} (faces: {', '.join(roles(n)) or 'none'})")
    pol, off = placement(r, owner)
    ref = {"shape": owner, "face": role}
    if np.any(off):
        ref["offset"] = [float(v) for v in off]
    if pol < 0:
        ref["inside"] = True
    return ref


def _flat(n: dict, role: str) -> bool:
    if prism(n):
        return True
    return role in BOX_FACES and (n["kind"] == "box" or (n["kind"] in ("cylinder", "cone") and role[1] == "z"))


def _cage(r, shape: str) -> bool:
    n = r.nodes.get(shape)
    return n is not None and n.get("kind") == "cage"


def face(r, name: str) -> Feature:
    if _cage(r, split(name)[0]):
        from . import cage_features as CF

        return CF.face(r, name)
    ref = face_ref(r, name)
    n = r.nodes[ref["shape"]]
    R, t, s = frame(n)
    off = np.asarray(ref.get("offset", (0, 0, 0)), np.float64)
    inside = -1.0 if ref.get("inside") else 1.0
    role = ref["face"]
    if _flat(n, role):
        if n["kind"] == "cone":
            ax_sgn = 1.0 if role[0] == "+" else -1.0
            rad = float(n["radius2"] if ax_sgn > 0 else n["radius1"])
            nrm = inside * (R @ np.array([0.0, 0.0, ax_sgn]))
            pt = off + t + s * (R @ np.array([0.0, 0.0, ax_sgn * 0.5 * n["height"]]))
            u, v = s * rad * R[:, 0], s * rad * R[:, 1]
        else:
            nrm, pt, u, v = r.face_plane(ref)
        area = 4.0 * float(np.linalg.norm(u) * np.linalg.norm(v))
        if prism(n) and role in ("+z", "-z"):
            x, y = np.asarray(n["points"], np.float64).T
            area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))) * s * s
        elif n["kind"] != "box":
            area *= np.pi / 4.0
        return Feature(name, "face", ref["shape"], pt, nrm, [ref], {"u": u, "v": v, "area": area, "flat": True})
    # a curved face: its middle is the shape's centre pushed out along local +x (any point names it)
    c = off + t
    if n["kind"] == "torus":
        rad = float(n["major"]) + float(n["minor"])
    elif n["kind"] in ("cylinder", "sphere", "capsule"):
        rad = float(n["radius"])
    else:
        rad = 0.5 * (float(n["radius1"]) + float(n["radius2"]))
    nrm = inside * R[:, 0]
    return Feature(name, "face", ref["shape"], c + s * rad * R[:, 0], nrm, [ref], {"flat": False, "centre": c,
                                                                                      "axis": R[:, 2]})


def edge(r, name: str) -> Feature:
    parts = name.split("|")
    if len(parts) != 2 or parts[0] == parts[1]:
        raise FeatureError(f"{name}: an edge is two different faces joined by | (hull.+z|hull.-y)")
    if any(_cage(r, split(p)[0]) for p in parts):
        from . import cage_features as CF

        return CF.edge(r, name)
    refs = [face_ref(r, p) for p in parts]
    node = {"kind": "edge", "faces": refs, "radius": 0.0}
    try:
        rim = r.rim_geometry(node)
        if rim is not None:
            plane, wall, centre, axis, rad, n0, p0 = rim
            c = centre + ((p0 - centre) @ axis) * axis
            info = {"rim": True, "centre": c, "axis": axis, "radius": rad, "length": float(2 * np.pi * rad)}
            info["plane"], info["wall"] = plane, wall
            return Feature(name, "edge", refs[0]["shape"], c + rad * _perp(axis), n0, refs, info)
        E, d, n0, n1, s0, s1 = r.edge_geometry(node)
    except FeatureError:
        raise
    except Exception as e:  # noqa: BLE001 - RecipeError / LinAlgError: parallel faces, a wall that isn't round
        raise FeatureError(f"{name}: {e}") from None
    if s1 - s0 <= 1e-9:
        raise FeatureError(f"{name}: those two faces don't meet")
    mid = E + 0.5 * (s0 + s1) * d
    nn = n0 + n1
    nn = nn / max(np.linalg.norm(nn), 1e-12)
    info = {"E": E, "d": d, "n0": n0, "n1": n1, "s0": float(s0), "s1": float(s1), "length": float(s1 - s0),
            "rim": False}  # fmt: skip
    return Feature(name, "edge", refs[0]["shape"], mid, nn, refs, info)


def _perp(axis: np.ndarray) -> np.ndarray:
    a = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    p = a - (a @ axis) * axis
    return p / np.linalg.norm(p)


def corner(r, name: str) -> Feature:
    if "|" in name or _cage(r, split(name)[0]):
        from . import cage_features as CF

        return CF.corner(r, name)
    owner, role = split(name)
    n = r.nodes.get(owner)
    if n is None:
        raise FeatureError(f"there is no shape {owner!r} (renamed or deleted upstream?)")
    if n["kind"] != "box":
        raise FeatureError(f"{owner} is a {n['kind']}: only boxes have corners")
    pol, off = placement(r, owner)
    sg = np.array([1.0 if role[i] == "+" else -1.0 for i in (0, 2, 4)])
    R, t, s = frame(n)
    h = 0.5 * np.asarray(n["size"], np.float64)
    pt = off + t + s * (R @ (sg * h))
    diag = R @ sg
    return Feature(name, "corner", owner, pt, pol * diag / np.linalg.norm(diag), [], {})


def part(r, name: str) -> Feature:
    from .core.recipe import SHAPES

    n = r.nodes.get(name)
    if n is None:
        raise FeatureError(f"there is no shape {name!r} (renamed or deleted upstream?)")
    if n["kind"] not in SHAPES:
        raise FeatureError(f"{name} is a {n['kind']} operation, not a shape")
    pol, off = placement(r, name)
    R, t, s = frame(n)
    return Feature(name, "part", name, off + t, None, [], {"cuts": pol < 0, "R": R})


def resolve(r, name: str) -> Feature:
    """The feature a name means in recipe ``r``, as it is now; raises FeatureError with the reason."""
    k = kind_of(name)
    return {"face": face, "edge": edge, "corner": corner, "part": part}[k](r, name)


# -- every feature of a shape (overlays, select all, nearest) -----------------------------------------
def shape_features(r, shape: str) -> list[Feature]:
    """The shape's own faces, edges and corners (not the seams it makes with other shapes)."""
    n = r.nodes[shape]
    if n["kind"] == "cage":
        from . import cage_features as CF

        try:
            return CF.shape_features(r, shape)
        except FeatureError:
            return []
    out: list[Feature] = []
    try:
        out.append(part(r, shape))
    except FeatureError:
        return out
    faces = [f"{shape}.{ro}" for ro in roles(n)]
    for f in faces:
        try:
            out.append(face(r, f))
        except FeatureError:
            pass
    if n["kind"] == "box":
        for i, a in enumerate(BOX_FACES):
            for b in BOX_FACES[i + 1 :]:
                if a[1] != b[1]:
                    try:
                        out.append(edge(r, edge_name(f"{shape}.{a}", f"{shape}.{b}")))
                    except FeatureError:
                        pass
        for sx in "+-":
            for sy in "+-":
                for sz in "+-":
                    out.append(corner(r, f"{shape}.{sx}x{sy}y{sz}z"))
    elif prism(n):
        for cap in ("+z", "-z"):
            for k in range(len(n["points"])):
                try:
                    out.append(edge(r, edge_name(f"{shape}.{cap}", f"{shape}.s{k}")))
                except FeatureError:
                    pass
    elif n["kind"] == "cylinder":
        for cap in ("+z", "-z"):
            try:
                out.append(edge(r, edge_name(f"{shape}.{cap}", f"{shape}.wall")))
            except FeatureError:
                pass
    return out


def all_features(r, kind: str | None = None) -> list[Feature]:
    out = []
    for s in r.shape_ids():
        n = r.nodes[s]
        if s.endswith(":bounds") or "/" in s or (n["kind"] in ("halfspace", "edge", "profile", "polyline", "lattice")
                                                  and not prism(n)):  # fmt: skip
            continue
        try:
            placement(r, s)
        except FeatureError:
            continue
        out += [f for f in shape_features(r, s) if kind is None or f.kind == kind]
    return out


def visible(r, feat: Feature, tol: float | None = None) -> bool:
    """Whether the feature is on the surface you see (a buried face of a union isn't)."""
    lo, hi = r.bounds()
    tol = tol or 2e-3 * float(np.max(hi - lo))
    if feat.kind == "part":
        return True
    if feat.info.get("cage"):
        pts = (feat.info["pts"][1::2] if feat.kind == "edge" else feat.point[None])
        return bool(np.any(np.abs(r.distance(np.asarray(pts, np.float64))) < tol))
    if feat.kind == "edge" and not feat.info.get("rim"):
        E, d, s0, s1 = feat.info["E"], feat.info["d"], feat.info["s0"], feat.info["s1"]
        pts = E + np.outer(np.linspace(s0, s1, 7)[1:-1], d)
    elif feat.kind == "face" and feat.info.get("flat") and "u" in feat.info:  # a hole may go through its middle
        ways = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7]]) * 0.8
        pts = feat.point + ways @ np.array([feat.info["u"], feat.info["v"]])
    else:
        pts = feat.point[None]
    return bool(np.any(np.abs(r.distance(np.asarray(pts, np.float64))) < tol))
