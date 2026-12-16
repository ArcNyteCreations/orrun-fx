# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode selection on a field (M1): pick a vertex, edge, face or part under a ray, and Blender's selection
set on named features: loop, ring, grow, shrink, select similar, select linked.

Everything here reads; a selection is a list of feature names (``fields.features``), so it can be saved, sent to
an agent or kept in a group, and it survives upstream changes the way the ops do.
"""

from __future__ import annotations

import numpy as np

from . import features as F
from .model import FieldError, FieldModel

SIMILAR = ("normal", "area", "length", "owner", "kind")


def pick(f: FieldModel, origin, direction, mode: str = "face") -> F.Feature:
    """The feature of ``mode`` (vertex, edge, face, part) under the ray from ``origin`` along ``direction``."""
    from .gestures import hit

    if mode not in F.SELECT_MODES:
        raise FieldError(f"mode must be one of {', '.join(F.SELECT_MODES)}")
    p, shape = hit(f, origin, direction)
    r = f.recipe()
    if "/" in shape:  # a helper of an Edit op (a bevel's sliver): the op's own shape
        shape = shape.split("/")[0]
    if mode == "part":
        return F.part(r, shape)
    n = r.nodes[shape]
    if n["kind"] == "cage":
        from . import cage_features as CF

        return CF.pick(r, shape, p, mode)
    if mode == "face":
        return _face_at(r, shape, n, p)
    if mode == "vertex":
        if n["kind"] != "box":
            raise FieldError(f"{shape} is a {n['kind']}: it has no corners to pick (pick its edges or faces)")
        corners = [c for c in F.shape_features(r, shape) if c.kind == "corner"]
        return min(corners, key=lambda c: float(np.linalg.norm(c.point - p)))
    return _edge_at(r, shape, p)


def _face_at(r, shape: str, n: dict, p: np.ndarray) -> F.Feature:
    from splatchar.model.gesture import _shape_normal

    _, off = F.placement(r, shape)
    ns = _shape_normal(r, shape, p, off)
    R, _, _ = F.frame(n)
    loc = R.T @ ns
    k = n["kind"]
    if k == "box":
        ax = int(np.argmax(np.abs(loc)))
        role = ("+" if loc[ax] > 0 else "-") + "xyz"[ax]
    elif k in ("cylinder", "cone"):
        role = ("+z" if loc[2] > 0 else "-z") if abs(loc[2]) > 0.7 else F.CURVED[k][0]
    elif k in F.CURVED:
        role = "surface"
    else:
        raise FieldError(f"{shape} is a {k}: Edit mode names its faces only for boxes, cylinders, cones, spheres, "
                         "capsules and tori (pick it as a part, 4)")  # fmt: skip
    return F.face(r, f"{shape}.{role}")


def _seg_dist(p: np.ndarray, feat: F.Feature) -> float:
    if feat.info.get("rim"):
        c, ax, rad = feat.info["centre"], feat.info["axis"], feat.info["radius"]
        q = p - c
        h = q @ ax
        rho = np.linalg.norm(q - h * ax)
        return float(np.hypot(h, rho - rad))
    E, d, s0, s1 = feat.info["E"], feat.info["d"], feat.info["s0"], feat.info["s1"]
    s = float(np.clip((p - E) @ d, s0, s1))
    return float(np.linalg.norm(p - (E + s * d)))


def _edge_at(r, shape: str, p: np.ndarray) -> F.Feature:
    """The nearest edge: the shape's own edges, or the seam where it meets another shape's flat face."""
    from splatchar.model import gesture as G

    own = [e for e in F.shape_features(r, shape) if e.kind == "edge" and F.visible(r, e)]
    best = min(own, key=lambda e: _seg_dist(p, e), default=None)
    lo, hi = r.bounds()
    reach = 0.03 * float(np.max(np.asarray(hi) - np.asarray(lo)))
    if best is not None and _seg_dist(p, best) < 0.3 * reach:
        return best
    try:  # a seam between two shapes: name it by the two faces that meet there
        e = G.edge_at(r, p, reach)
        refs = G._rim_refs(r, e, reach)
        if refs is None and e.get("planar"):
            refs = G._face_refs(r, e)
        if refs:
            seam = F.edge(r, F.edge_name(*(f"{x['shape']}.{x['face']}" for x in refs)))
            if best is None or _seg_dist(p, seam) < _seg_dist(p, best):
                return seam
    except Exception:  # noqa: BLE001 - RecipeError: no sharp edge there; fall back to the shape's own edges
        pass
    if best is None:
        raise FieldError("no edge there: click on or right next to an edge")
    return best


# -- Blender's selection set ---------------------------------------------------------------------------
def _on_cage(r, name: str) -> bool:
    owners = F.owners_of(name)
    return len(owners) == 1 and r.nodes.get(owners[0], {}).get("kind") == "cage"


def _box_axis(r, name: str) -> tuple[str, int] | None:
    """(shape, local axis) of a box's own edge, or None."""
    if F.kind_of(name) != "edge":
        return None
    a, b = name.split("|")
    sa, ra = F.split(a)
    sb, rb = F.split(b)
    if sa != sb or r.nodes.get(sa, {}).get("kind") != "box" or ra not in F.BOX_FACES or rb not in F.BOX_FACES:
        return None
    ax = ({0, 1, 2} - {"xyz".index(ra[1]), "xyz".index(rb[1])}).pop()
    return sa, ax


def _box_edges(shape: str, ax: int) -> list[str]:
    """A box's four edges along local axis ``ax``."""
    o = [i for i in range(3) if i != ax]
    return [F.edge_name(f"{shape}.{s0}{'xyz'[o[0]]}", f"{shape}.{s1}{'xyz'[o[1]]}") for s0 in "+-" for s1 in "+-"]


def ring(r, name: str) -> list[str]:
    """Ctrl+Alt click: an edge's ring (the parallel edges across its faces); a face's ring of faces around the
    axis of its shape that it doesn't face."""
    k = F.kind_of(name)
    if _on_cage(r, name):
        from . import cage_features as CF

        if k == "edge":
            return CF.ring_names(r, name)
        if k == "face":
            return CF.face_ring_names(r, name)
        return [name]
    if k == "edge":
        got = _box_axis(r, name)
        return _box_edges(*got) if got else [name]
    if k == "face":
        shape, role = F.split(name)
        if r.nodes.get(shape, {}).get("kind") == "box" and role in F.BOX_FACES:
            ax = "xyz".index(role[1])
            other = (ax + 1) % 3
            return [f"{shape}.{s}{'xyz'[i]}" for i in range(3) if i != other for s in "+-"]
    return [name]


def loop(r, name: str, face: str | None = None) -> list[str]:
    """Alt click: an edge's loop (round the face it borders on the clicked side, ``face``); a face's loop is its
    ring; a cylinder's rim is its own loop."""
    k = F.kind_of(name)
    if _on_cage(r, name):
        from . import cage_features as CF

        if k != "edge":
            return ring(r, name)
        got = CF.loop_names(r, name)
        if len(got) > 1:
            return got
        # no straight loop through corners of three edges (a box): round the face on the clicked side, as M1 does
        faces = name.split("|")
        side = face if face in faces else faces[0]
        cv = CF.view(r, F.owners_of(name)[0])
        fv = cv.cage.faces[cv.faces_named(F.split(side)[1])[0]]
        return [cv.edge_name(fv[i], fv[(i + 1) % len(fv)]) for i in range(len(fv))]
    if k == "edge":
        got = _box_axis(r, name)
        if not got:
            return [name]
        shape, _ = got
        faces = name.split("|")
        f = face if face in faces else faces[0]
        role = F.split(f)[1]
        ax = "xyz".index(role[1])
        o = [i for i in range(3) if i != ax]
        out = []
        for i in o:
            for s in "+-":
                out.append(F.edge_name(f, f"{shape}.{s}{'xyz'[i]}"))
        return out
    return ring(r, name)


def neighbours(r, name: str) -> list[str]:
    """Features of the same kind that share an edge (faces), a corner (edges) or an edge (corners) with it, on
    the same shape; parts that touch it."""
    k = F.kind_of(name)
    if k == "part":
        return touching(r, name)
    if _on_cage(r, name):
        from . import cage_features as CF

        return CF.neighbour_names(r, name)
    shape = F.owners_of(name)[0]
    n = r.nodes.get(shape)
    if n is None or n["kind"] != "box":
        return []
    if k == "face":
        ax = "xyz".index(F.split(name)[1][1])
        return [f"{shape}.{s}{'xyz'[i]}" for i in range(3) if i != ax for s in "+-"]
    if k == "corner":
        role = F.split(name)[1]
        out = []
        for i in range(3):
            flip = list(role)
            flip[2 * i] = "-" if role[2 * i] == "+" else "+"
            out.append(f"{shape}.{''.join(flip)}")
        return out
    # edges sharing a corner: the edges of its two faces
    got = _box_axis(r, name)
    if not got:
        return []
    out = []
    for f in name.split("|"):
        out += [e for e in loop(r, name, f) if e != name]
    return sorted(set(out))


def grow(r, names: list[str]) -> list[str]:
    out = list(dict.fromkeys(names))
    for nm in names:
        for x in neighbours(r, nm):
            if x not in out:
                out.append(x)
    return out


def shrink(r, names: list[str]) -> list[str]:
    """Drop the selection's border: features with a neighbour outside the selection."""
    keep = set(names)
    out = [nm for nm in names if all(x in keep for x in neighbours(r, nm))]
    return out if out else []


def touching(r, shape: str) -> list[str]:
    """Shapes whose bounds touch this one's (the parts it is linked to)."""
    try:
        lo, hi = r._node_bounds(shape)
    except Exception:  # noqa: BLE001
        return []
    lo, hi = np.asarray(lo), np.asarray(hi)
    tol = 1e-6 + 1e-4 * float(np.max(hi - lo))
    out = []
    for s in r.shape_ids():
        if s == shape or "/" in s or s.endswith(":bounds") or r.nodes[s]["kind"] in ("halfspace", "edge"):
            continue
        try:
            a, b = (np.asarray(v) for v in r._node_bounds(s))
            F.placement(r, s)
        except Exception:  # noqa: BLE001
            continue
        if np.all(a <= hi + tol) and np.all(b >= lo - tol):
            out.append(s)
    return out


def linked(r, names: list[str]) -> list[str]:
    """Ctrl+L: every feature of the selection's kind on every part connected to it."""
    if not names:
        return []
    kind = F.kind_of(names[0])
    seen, todo = set(), [o for nm in names for o in F.owners_of(nm)]
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        todo += touching(r, s)
    if kind == "part":
        return sorted(seen)
    return [f.name for s in sorted(seen) for f in F.shape_features(r, s) if f.kind == kind and F.visible(r, f)]


def similar(r, names: list[str], by: str = "normal", tol: float = 0.1) -> list[str]:
    """Shift+G: every visible feature like the selection by ``normal`` (5 degrees), ``area`` or ``length``
    (``tol`` relative), ``owner`` (same shapes) or ``kind`` (same shape type)."""
    if by not in SIMILAR:
        raise FieldError(f"similar by one of {', '.join(SIMILAR)}")
    if not names:
        return []
    sel = [F.resolve(r, nm) for nm in names]
    kind = sel[0].kind
    out = list(names)
    for f in F.all_features(r, kind):
        if f.name in out or not F.visible(r, f):
            continue
        for s in sel:
            if by == "normal" and s.normal is not None and f.normal is not None and float(s.normal @ f.normal) > 0.996:
                break
            if by in ("area", "length"):
                a, b = s.info.get(by), f.info.get(by)
                if a and b and abs(a - b) <= tol * max(a, b):
                    break
            if by == "owner" and f.owner == s.owner:
                break
            if by == "kind" and r.nodes[f.owner]["kind"] == r.nodes[s.owner]["kind"]:
                break
        else:
            continue
        out.append(f.name)
    return out
