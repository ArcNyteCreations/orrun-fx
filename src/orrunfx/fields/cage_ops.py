# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Edit ops on poly cages (Edit mode M2): promotion and Blender's box-modelling verbs on named features.

``fields.edit`` hands an op here when its feature sits on a cage (or the op is the promotion itself). The cage is
read from the recipe node, changed by ``splatchar.model.cage_edit`` in the shape's own frame, and written back
under the same node id, so the part keeps its name, its transform and its place in the tree (a rig's bind on the
part survives). Values are world metres and degrees, as everywhere in Edit mode; they are turned into the shape's
frame here. New faces are named after the op (``<op id>#k``), dissolved faces hand their name on through the op
list's rename table, so later ops still find what they aimed at.
"""

from __future__ import annotations

import numpy as np

from . import cage_features as CF
from . import features as F
from .model import FieldError

PROMOTABLE = ("box", "cylinder", "cone", "sphere", "capsule", "torus")
CAGE_LEVELS = 3


class _Err(FieldError):
    pass


def _ce():
    from splatchar.model import cage_edit

    return cage_edit


def _op_error(msg: str) -> Exception:
    from .edit import OpError

    return OpError(msg)


def _write(w, shape: str, cage) -> None:
    n = w.node(shape)
    n["cage"] = cage.to_dict()
    w.put(shape, n)


def promote(w, shape: str, segments: int = 16) -> None:
    """Turn a primitive into a cage with the same surface (a box exactly, round shapes fitted): same node id,
    same transform; a rounded box or cylinder keeps its round as the cage's ``round``."""
    n = w.node(shape)
    if n["kind"] == "cage":
        raise _op_error(f"{shape} is already a cage")
    if n["kind"] not in PROMOTABLE:
        raise _op_error(f"{shape} is a {n['kind']}: only boxes, cylinders, cones, spheres, capsules and tori can "
                        "become a cage in M2")  # fmt: skip
    CE = _ce()
    try:
        cage, rnd = CE.primitive(n, int(segments))
    except CE.CageError as e:
        raise _op_error(str(e)) from None
    out = {"kind": "cage", "cage": cage.to_dict(), "levels": CAGE_LEVELS}
    if rnd > 0:
        out["round"] = float(rnd)
    if n.get("transform"):
        out["transform"] = n["transform"]
    w.put(shape, out)


def _verts(feat: F.Feature, anchor=None) -> list[int]:
    if feat.kind == "face":
        return list(feat.info["verts"])
    if feat.kind == "edge":
        return sorted({v for e in feat.info["edges"] for v in e})
    if feat.kind == "corner":
        vs = feat.info["verts"]
        return [vs[0]]
    raise _op_error("that op takes faces, edges or corners of a cage")


def _weights(c, cv, verts: list[int], op: dict):
    fo = op.get("falloff")
    if not fo:
        return None
    CE = _ce()
    try:
        return CE.falloff_weights(c, verts, float(fo.get("radius", 0.0)) / cv.s, fo.get("curve", "smooth"),
                                  bool(fo.get("connected", False)))  # fmt: skip
    except CE.CageError as e:
        raise _op_error(str(e)) from None


def _feats(feat: F.Feature, more: list[F.Feature]) -> list[F.Feature]:
    return [feat, *more]


def _local_rot(cv, Rw: np.ndarray) -> np.ndarray:
    return cv.R.T @ Rw @ cv.R


def _pivot(cv, verts: list[int], op: dict) -> np.ndarray:
    if op.get("pivot") is not None:
        return cv.to_local(np.asarray(op["pivot"], np.float64))
    return cv.cage.verts[verts].mean(0)


def run(w, op: dict, feat: F.Feature, more: list[F.Feature], v) -> None:
    """Apply one op on cage ``feat.owner`` (``more``: the op's other features, from ``with``)."""
    from splatchar.model.sdf import rotation_matrix

    kind = op["op"]
    shape = feat.owner
    if kind == "cage":
        promote(w, shape, int(op.get("segments", 16)))
        return
    if kind == "delete":
        from .edit import _remove

        _remove(w, shape, need_cut=False)
        return
    if kind == "bevel":
        from .edit import _bevel

        if len(feat.info.get("edges", [])) != 1 or "E" not in feat.info:
            raise _op_error("a bevel on a cage takes one straight edge (select it alone)")
        cv = CF.view(w.r, shape)
        fs = cv.efaces[tuple(sorted(feat.info["edges"][0]))]
        if not all(CF._planar(cv, [f]) for f in fs):
            raise _op_error(f"{feat.name}: a bevel needs two flat faces; on a curved edge use a crease weight "
                            "(Shift+E) or a loop cut beside it")  # fmt: skip
        if fs[0] in fs[1:] or not _sharp(cv, feat.info["edges"][0]):
            raise _op_error(f"{feat.name} is smooth (not creased): crease it first (Shift+E 1) or set a crease weight")
        _bevel(w, feat, op["id"], float(v), op.get("profile", "round"), int(op.get("segments", 0)),
               float(op.get("shape", 0.5)))  # fmt: skip
        return
    cv = CF.view(w.r, shape)
    for m in more:
        if m.owner != shape:
            raise _op_error(f"{m.name} is on {m.owner}, not on {shape}: one op works on one cage")
    c = cv.cage.copy()
    CE = _ce()
    tag = op["id"]
    try:
        if kind in ("move", "rotate", "scale"):
            verts = sorted({x for f in _feats(feat, more) for x in (_part_verts(c) if f.kind == "part" else _verts(f))})
            wts = _weights(c, cv, verts, op)
            faces = [f for f in _feats(feat, more) if f.kind == "face"]
            if kind == "move" and not isinstance(v, list) and len(faces) > 1:
                # several faces by a distance: each along its own normal (shared corners: the mean), as Blender's
                # Shrink/Fatten does for a face region
                acc: dict[int, list] = {}
                for f in faces:
                    n = cv.to_local_vec(np.asarray(f.normal if f.normal is not None else np.zeros(3), np.float64))
                    n = n / max(float(np.linalg.norm(n)), 1e-12)
                    for x in _verts(f):
                        acc.setdefault(x, []).append(n)
                out = c.copy()
                for x, ns in acc.items():  # m / |m|^2 keeps every face's offset exact where faces meet at a corner
                    m = np.mean(ns, 0)
                    out.verts[x] = out.verts[x] + float(v) / cv.s * m / max(float(m @ m), 0.25)
            elif kind == "move":
                if isinstance(v, list):
                    off = cv.to_local_vec(np.asarray(v, np.float64))
                else:
                    nrm = feat.normal if feat.normal is not None else np.zeros(3)
                    off = cv.to_local_vec(float(v) * np.asarray(nrm, np.float64))
                out = CE.transform(c, verts, np.eye(3), np.zeros(3), off, wts)
            elif kind == "rotate":
                Rl = _local_rot(cv, rotation_matrix([float(x) for x in v]))
                out = CE.transform(c, verts, Rl, _pivot(cv, verts, op), np.zeros(3), wts)
            else:
                fac = np.asarray(v, np.float64)
                if not np.all(fac > 0):
                    raise _op_error("scale factors must be more than 0 (a negative scale would mirror: use Mirror)")
                Sl = cv.R.T @ np.diag(fac) @ cv.R
                out = CE.transform(c, verts, Sl, _pivot(cv, verts, op), np.zeros(3), wts)
        elif kind == "extrude":
            faces = _faces(feat, more)
            off = cv.to_local_vec(np.asarray(v, np.float64)) if isinstance(v, list) else float(v) * cv.pol / cv.s
            out = CE.extrude(c, faces, off, tag)
        elif kind == "inset":
            out = CE.inset(c, _faces(feat, more), float(op.get("thickness", 0.0)) / cv.s, tag,
                           depth=float(v or 0.0) * cv.pol / cv.s)  # fmt: skip
        elif kind == "loopcut":
            a, b = feat.info["edges"][0]
            out, _loops = CE.loopcut(c, a, b, int(op.get("count", 1)), float(op.get("slide", 0.0)), tag)
        elif kind == "knife":
            pts = []
            for p in op.get("path") or []:
                pf = F.resolve(w.r, F.rename(p["at"], w.rename))
                if pf.owner != shape:
                    raise _op_error(f"{p['at']} is not on {shape}: a cut stays on one cage")
                if pf.kind == "corner":
                    pts.append(("v", pf.info["verts"][0]))
                elif pf.kind == "edge" and len(pf.info["edges"]) == 1:
                    a, b = pf.info["edges"][0]
                    pts.append(("e", a, b, float(p.get("t", 0.5))))
                else:
                    raise _op_error(f"{p['at']}: a cut goes through corners and single edges")
            out = CE.knife(c, pts, tag)
        elif kind == "bridge":
            fs = _faces(feat, more)
            if len(fs) != 2:
                raise _op_error("bridge joins two faces (select two)")
            out = CE.bridge(c, fs[0], fs[1], tag)
        elif kind == "slide":
            out = CE.slide(c, sorted({x for f in _feats(feat, more) for x in _verts(f)}), float(v))
        elif kind == "merge":
            if feat.kind == "part":
                out, _gone = CE.merge_by_distance(c, float(v) / cv.s)
            else:
                order = [x for f in _feats(feat, more) for x in _verts(f)]
                at = op.get("at", "centre")
                if isinstance(at, list):
                    p = cv.to_local(np.asarray(at, np.float64))
                elif at == "first":
                    p = c.verts[order[0]]
                elif at == "last":
                    p = c.verts[order[-1]]
                else:
                    p = c.verts[sorted(set(order))].mean(0)
                out = CE.merge(c, order, p)
        elif kind == "dissolve":
            fl = _feats(feat, more)
            if feat.kind == "face":
                out, ren = CE.dissolve_faces(c, _faces(feat, more))
            elif feat.kind == "edge":
                out, ren = CE.dissolve_edges(c, [e for f in fl for e in f.info["edges"]])
            else:
                out, ren = CE.dissolve_verts(c, [f.info["verts"][0] for f in fl])
            ren = {f"{shape}.{old}": f"{shape}.{new}" for old, new in ren.items()}
            for k, val in list(w.rename.items()):  # earlier renames that pointed at a face this one joined
                if val in ren:
                    w.rename[k] = ren[val]
            w.rename.update(ren)
        elif kind == "spin":
            fs = _faces(feat, more)
            if len(fs) != 1:
                raise _op_error("spin sweeps one face")
            ax = np.asarray(op.get("axis") or [0.0, 0.0, 1.0], np.float64)
            centre = cv.to_local(np.asarray(op["pivot"], np.float64)) if op.get("pivot") is not None else \
                c.verts[c.faces[fs[0]]].mean(0)  # fmt: skip
            out = CE.spin(c, fs[0], cv.R.T @ ax, centre, float(v), int(op.get("steps", 8)), tag)
        elif kind == "crease":
            out = CE.crease(c, [e for f in _feats(feat, more) for e in f.info["edges"]], float(v))
        else:
            raise _op_error(f"{kind} does not work on a cage")
    except CE.CageError as e:
        raise _op_error(str(e)) from None
    _write(w, shape, out)


def _sharp(cv, e) -> bool:
    e = (min(e), max(e))
    return e in cv.cage.creases


def _part_verts(c) -> list[int]:
    return list(range(len(c.verts)))


def _faces(feat: F.Feature, more: list[F.Feature]) -> list[int]:
    out = []
    for f in _feats(feat, more):
        if f.kind != "face":
            raise _op_error(f"{f.name} is not a face")
        out += [x for x in f.info["faces"] if x not in out]
    return out


def part_scale(w, shape: str, fac, pivot) -> None:
    """Scale a whole cage by world factors about a world pivot (any direction: a cage has no axes to keep)."""
    from .edit import OpError

    fac = np.asarray(fac, np.float64)
    if not np.all(fac > 0):
        raise OpError("scale factors must be more than 0 (a negative scale would mirror: use Mirror)")
    cv = CF.view(w.r, shape)
    c = cv.cage.copy()
    Sl = cv.R.T @ np.diag(fac) @ cv.R
    out = _ce().transform(c, list(range(len(c.verts))), Sl, cv.to_local(np.asarray(pivot, np.float64)), np.zeros(3))
    _write(w, shape, out)
