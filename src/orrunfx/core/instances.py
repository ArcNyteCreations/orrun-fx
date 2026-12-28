# SPDX-License-Identifier: GPL-3.0-or-later
"""Copies that stay light (docs/VALUES.md "Copies"): points that each stand for a whole geometry.

A geometry holds the things copied in ``refs`` and one point for each copy. The point's ``P`` is where the copy sits,
``instance`` says which of ``refs`` it is (-1: a plain point), and ``axes_x``, ``axes_y``, ``axes_z`` are the rows of its
turn and scale. So whatever moves points moves copies, and a million copies cost a million points.

A node that doesn't know copies is given their real geometry (:func:`realize`); nodes in :data:`TAKES` get them as they are."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import GROUP_CLASSES, Geometry, GeometryError, _blank, _check_size
from .values import Matrix, attr, vec

REF = "instance"
AXES = ("axes_x", "axes_y", "axes_z")
OWN = (REF, *AXES)  # attributes that say what a copy is; the rest go onto its real geometry
TAKES = {"effect_output", "merge_geometry", "transform_geometry", "geometry_move", "attribute_create", "attribute_randomize", "group_create", "blast", "point_code", "point_noise",
         "point_math", "point_remap", "look_output", "sim_begin", "foreach_begin", "repeat_begin"}
MAX_DEPTH = 16


def is_copy(g: Geometry) -> np.ndarray:
    """Which points stand for a copy."""
    if not g.refs or not g.has_attrib("point", REF):
        return np.zeros(g.count("point"), bool)
    r = g.read("point", REF)
    return (r >= 0) & (r < len(g.refs))


def axes(g: Geometry) -> np.ndarray:
    """The turn and scale of every point, (n, 3, 3); points without one have none."""
    n = g.count("point")
    return np.stack([np.asarray(g.read("point", k), float) if g.has_attrib("point", k) else np.broadcast_to(np.eye(3)[i], (n, 3))
                     for i, k in enumerate(AXES)], 1) if n else np.zeros((0, 3, 3))  # fmt: skip


def matrices(g: Geometry) -> np.ndarray:
    """Where every copy is, (n, 4, 4)."""
    m = np.zeros((g.count("point"), 4, 4))
    m[:, :3, :3], m[:, :3, 3], m[:, 3, 3] = axes(g), g.P, 1.0
    return m


def matrix_value() -> Matrix:
    """Where a copy is, as a value."""
    one = np.eye(3)
    p = attr("P", 3, "vector")
    return Matrix([vec(attr(k, 3, "", one[i]), p[i]) for i, k in enumerate(AXES)] + [vec(0.0, 0.0, 0.0, 1.0)])


def make(points: Geometry, refs, which, A) -> Geometry:
    """``points`` as copies of ``refs``: ``which`` of them each is, and ``A`` its turn and scale (n, 3, 3)."""
    g = points.copy()
    g.refs = tuple(refs)
    n = g.count("point")
    g.set_attrib("point", REF, np.broadcast_to(np.asarray(which, np.int64), (n,)).copy(), type="int")
    A = np.broadcast_to(np.asarray(A, float), (n, 3, 3))
    for i, k in enumerate(AXES):
        g.set_attrib("point", k, A[:, i].copy(), type="float")
    return g


def place(g: Geometry, M: np.ndarray, where: np.ndarray | None = None) -> Geometry:
    """A copy of ``g`` with its copies put where the matrices ``M`` say."""
    out = g.copy()
    m = is_copy(g) if where is None else where & is_copy(g)
    P, A = np.array(g.P, float), np.array(axes(g))
    P[m], A[m] = M[m, :3, 3], M[m, :3, :3]
    out.attribs["point"]["P"] = P
    for i, k in enumerate(AXES):
        out.set_attrib("point", k, A[:, i].copy(), type="float")
    return out


def joined(geos: list[Geometry], out: Geometry) -> None:
    """After a merge: the copies of every input keep pointing at their own thing."""
    if not any(g.refs for g in geos):
        return
    refs, which, turn = [], [], []
    for g in geos:
        r = np.asarray(g.read("point", REF), np.int64) if g.has_attrib("point", REF) else np.full(g.count("point"), -1)
        which.append(np.where(is_copy(g), r + len(refs), -1))
        turn.append(axes(g))
        refs += g.refs
    out.refs = tuple(refs)
    out.attribs["point"][REF] = np.concatenate(which)
    A = np.concatenate(turn)
    for i, k in enumerate(AXES):
        out.attribs["point"][k] = A[:, i].copy()


def without_copies(g: Geometry, keep: np.ndarray | None = None) -> Geometry:
    """``g`` without the attributes and things of copies (``keep``: only these points)."""
    out = g.copy() if keep is None else g.delete("point", ~keep)
    out.refs = ()
    for k in OWN:
        if out.has_attrib("point", k):
            out.remove_attrib("point", k)
    return out


def real_count(g: Geometry, cls: str = "point", depth: int = MAX_DEPTH) -> int:
    """How many points the real geometry would have, without making it."""
    m = is_copy(g)
    n = int((~m).sum()) if cls == "point" else g.count(cls)
    if m.any():
        many = np.bincount(g.read("point", REF)[m], minlength=len(g.refs))
        n += sum(int(k) * (real_count(r, cls, depth - 1) if depth > 1 else r.count(cls)) for k, r in zip(many, g.refs, strict=True) if k)
    return n


def realize(g: Geometry, where: np.ndarray | None = None, depth: int = MAX_DEPTH) -> Geometry:
    """``g`` with its copies (those in ``where``) turned into real geometry. ``depth``: how many levels of copies of copies."""
    m = is_copy(g)
    if where is not None:
        m &= where
    if not m.any():
        return g if g.refs and (is_copy(g).any() or where is not None) else without_copies(g) if g.refs else g
    for cls in ("point", "vertex", "prim"):
        _check_size(real_count(g, cls))
    which, A, P = g.read("point", REF), axes(g), np.asarray(g.P, float)
    rest = g.delete("point", m) if not m.all() or g.count("prim") else None
    parts = []
    if rest is not None and rest.count("point"):
        parts.append(rest if is_copy(rest).any() else without_copies(rest))
    given = [i for i in g.attrib_info("point") if i.name not in OWN and i.name not in ("P", "N")]
    for k in np.unique(which[m]):
        src = g.refs[k]
        if depth > 1 and src.refs:
            src = realize(src, None, depth - 1)
        rows = np.flatnonzero(m & (which == k))
        if src.count("point"):
            parts.append(_spread(g, src, rows, A[rows], P[rows], given))
    out = Geometry.merge(_alike(parts)) if parts else Geometry()
    for name, a in dict.items(g.attribs["detail"]):
        out.attribs["detail"][name] = np.asarray(a).copy()
    return out


def real(g):
    """The real geometry of anything that may hold copies, kept for the next one who asks."""
    if not isinstance(g, Geometry) or not g.refs:
        return g
    if g.real is None:
        g.real = realize(g)
    return g.real


@dataclass
class Many:
    """One thing with no copies of its own, drawn at many places."""

    geo: Geometry
    M: np.ndarray  # (k, 3, 4)
    attrs: dict  # {name: a row a copy}: what the copies' points say, for what the thing does not say itself


def light(g: Geometry, stays) -> tuple[Geometry | None, list[Many]]:
    """``g`` for whoever can draw one thing many times: the part that has to be real, and the things that stay one.

    ``stays(thing, how many)`` says which. Copies of copies come out as one thing at all its places, with the numbers
    (``obj_random`` and so on) and attributes that :func:`realize` would have given them."""
    if not g.refs or not is_copy(g).any():
        return real(g), []
    out: list[Many] = []

    def walk(g, places, depth) -> list[tuple]:
        """(thing, matrices, attributes) of everything ``g`` holds, once for each of ``places`` (M, attrs), or for the scene."""
        m = is_copy(g)
        found = []
        if (~m).any() or g.count("prim"):
            rest = without_copies(g.delete("point", m) if m.any() else g)
            if rest.count("point"):
                found.append((rest, *places))
        which, A, P = g.read("point", REF), axes(g), np.asarray(g.P, float)
        names = [i.name for i in g.attrib_info("point") if i.name not in OWN and i.name not in ("P", "N")]
        M0, given = places
        for k in np.unique(which[m]):
            rows = np.flatnonzero(m & (which == k))
            n, h = len(rows), len(M0)
            M = np.zeros((h, n, 3, 4))
            M[..., :3] = np.einsum("hij,njk->hnik", M0[:, :, :3], A[rows])
            M[..., 3] = np.einsum("hij,nj->hni", M0[:, :, :3], P[rows]) + M0[:, None, :, 3]
            own = {x: np.asarray(g.read("point", x))[rows] for x in names}
            a = {x: np.tile(v, (h,) + (1,) * (v.ndim - 1)) for x, v in own.items() if v.dtype != object}
            a |= {"obj_random": np.tile(_random(g, rows), h), "obj_index": np.tile(_number(g, rows), h), "obj_place": np.tile(_middle(g, rows), (h, 1))}
            if VELOCITY in a or VELOCITY in given:  # both move it
                fast = np.zeros((h * n, 3)) if VELOCITY not in a else np.einsum("hij,nj->hni", M0[:, :, :3], np.asarray(own[VELOCITY], float)).reshape(-1, 3)
                a[VELOCITY] = fast + (np.repeat(given[VELOCITY], n, axis=0) if VELOCITY in given else 0.0)
            for x, v in given.items():  # the outer copy decides, as when it is made real from the inside out
                v = np.repeat(v, n, axis=0)
                if x == "obj_random":
                    a[x] = (a[x] + v) % 1.0
                elif x in ("obj_index", "obj_place") or x not in a:
                    a[x] = v
            src = g.refs[k]
            place = (M.reshape(-1, 3, 4), a)
            if src.refs and is_copy(src).any() and depth > 1:
                found += walk(src, place, depth - 1)
            elif src.count("point"):
                found.append((without_copies(src) if src.refs else src, *place))
        return found

    first = np.zeros((1, 3, 4))
    first[0, :, :3] = np.eye(3)
    m = is_copy(g)
    parts = []
    loose = without_copies(g.delete("point", m)) if not m.all() or g.count("prim") else None
    if loose is not None and loose.count("point"):
        parts.append(loose)
    held = g.delete("point", ~m) if not m.all() else g
    by: dict[int, list] = {}
    for thing, M, a in walk(held, (first, {}), MAX_DEPTH):
        by.setdefault(id(thing), []).append((thing, M, a))
    for rows in by.values():  # the same thing from different places
        thing = rows[0][0]
        M = np.concatenate([r[1] for r in rows])
        a = {k: np.concatenate([r[2][k] for r in rows]) for k in rows[0][2] if all(k in r[2] for r in rows)}
        if any(VELOCITY in r[2] for r in rows):
            a[VELOCITY] = np.concatenate([r[2].get(VELOCITY, np.zeros((len(r[1]), 3))) for r in rows])
        if stays(thing, len(M)):
            out.append(Many(thing, M, {k: v for k, v in a.items() if k == VELOCITY or k.startswith("obj_") or not any(thing.has_attrib(c, k) for c in ("point", "vertex", "prim"))}))
        else:
            parts.append(_laid(thing, M, a))
    if not out:
        return real(g), []
    if not parts:
        return None, out
    whole = Geometry.merge(_alike(parts)) if len(parts) > 1 else parts[0]
    for name, a in dict.items(g.attribs["detail"]):
        whole.attribs["detail"][name] = np.asarray(a).copy()
    return whole, out


def _laid(thing: Geometry, M: np.ndarray, attrs: dict) -> Geometry:
    """``thing`` made real at every place of ``M``."""
    for cls in ("point", "vertex", "prim"):
        _check_size(thing.count(cls) * len(M))
    pts = Geometry.from_points(M[:, :, 3])
    out = _spread(pts, thing, np.arange(len(M)), M[:, :, :3], M[:, :, 3], [])
    n = thing.count("point")
    asked = " ".join(str(v) for name, v in dict.items(thing.attribs["detail"]) if str(name).startswith("look_"))
    fast = _speed(thing, M[:, :, :3], attrs.get(VELOCITY))
    if fast is not None:
        out.attribs["point"][VELOCITY] = fast.reshape(-1, 3)
    for k, v in attrs.items():
        if k == VELOCITY:
            continue
        if f'"{k}"' in asked if k.startswith("obj_") else not any(thing.has_attrib(c, k) for c in ("point", "vertex", "prim")):
            out.attribs["point"][k] = np.repeat(v, n, axis=0)
    return out


def _number(g: Geometry, rows: np.ndarray) -> np.ndarray:
    return np.asarray(g.read("point", "id"), float).reshape(-1)[rows] if g.has_attrib("point", "id") else rows.astype(float)


def _random(g: Geometry, rows: np.ndarray) -> np.ndarray:
    """A number from 0 to 1 for each copy, the same in every frame."""
    return np.modf(np.abs(np.sin((_number(g, rows) + 1.0) * 12.9898)) * 43758.5453)[0]


def _middle(g: Geometry, rows: np.ndarray) -> np.ndarray:
    return np.asarray(g.P, float)[rows]


VELOCITY = "velocity"  # how fast each point moves, m/s in its geometry's own space: finals blur meshes and copies by it


def _speed(thing: Geometry, A: np.ndarray, outer: np.ndarray | None) -> np.ndarray | None:
    """How fast the points of ``thing`` move at places turned by ``A`` (k, 3, 3) that move at ``outer`` (k, 3) themselves:
    (k, n, 3), or None when nothing says."""
    own = np.asarray(thing.read("point", VELOCITY), float) if thing.has_attrib("point", VELOCITY) else None
    if own is None and outer is None:
        return None
    out = np.zeros((len(A), thing.count("point"), 3)) if own is None else np.einsum("kij,nj->kni", A, own)
    return out if outer is None else out + np.asarray(outer, float)[:, None]


def _spread(g: Geometry, src: Geometry, rows: np.ndarray, A: np.ndarray, P: np.ndarray, given) -> Geometry:
    """``src`` once for each of ``rows``, turned, scaled and moved."""
    k, n, nv = len(rows), src.count("point"), src.count("vertex")
    out = Geometry()
    for c in ("point", "vertex", "prim"):
        out.attribs[c] = {name: np.tile(np.asarray(a), (k,) + (1,) * (a.ndim - 1)) for name, a in ((x, src.read(c, x)) for x in src.attribs[c])}
    for c in GROUP_CLASSES:
        out.groups[c] = {name: np.tile(src._read_group(c, name), k) for name in src.groups[c]}
    out.attribs["detail"] = {name: np.asarray(a).copy() for name, a in dict.items(src.attribs["detail"])}
    out.vertex_point = (src.vertex_point[None, :] + np.arange(k)[:, None] * n).ravel().astype(np.int64)
    out.prim_start = np.concatenate([[0], (src.prim_start[None, 1:] + np.arange(k)[:, None] * nv).ravel()]).astype(np.int64)
    out.prim_closed = np.tile(src.prim_closed, k)
    out.attribs["point"]["P"] = (np.einsum("kij,nj->kni", A, np.asarray(src.P, float)) + P[:, None]).reshape(-1, 3)
    vectors = [(c, name) for c in ("point", "vertex", "prim") for name in ("N", "v") if src.has_attrib(c, name) and src.read(c, name).shape[1:] == (3,)]
    if vectors:
        flat = np.abs(np.linalg.det(A)) < 1e-30
        away = np.linalg.inv(np.where(flat[:, None, None], np.eye(3), A)).transpose(0, 2, 1)
        for c, name in vectors:
            a = np.asarray(src.read(c, name), float)
            v = np.einsum("kij,nj->kni", away if name == "N" else A, a).reshape(-1, 3)
            if name == "N":
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)
            out.attribs[c][name] = v
    fast = _speed(src, A, np.asarray(g.read("point", VELOCITY))[rows] if g.has_attrib("point", VELOCITY) else None)
    if fast is not None:
        out.attribs["point"][VELOCITY] = fast.reshape(-1, 3)
    if src.refs:  # copies of copies that stay copies
        B = np.einsum("kij,njl->knil", A, axes(src)).reshape(-1, 3, 3)
        out.refs = src.refs
        for i, name in enumerate(AXES):
            out.attribs["point"][name] = B[:, i].copy()
    back = np.flatnonzero(np.linalg.det(A) < 0)
    if len(back) and nv:  # mirrored: walk the corners the other way, so faces still face out
        own = src.vertex_prim()
        turned = src.prim_start[own] + src.prim_start[own + 1] - 1 - np.arange(nv)
        ix = np.arange(k * nv).reshape(k, nv)
        ix[back] = turned[None] + back[:, None] * nv
        ix = ix.ravel()
        out.vertex_point = out.vertex_point[ix]
        out.attribs["vertex"] = {name: a[ix] for name, a in out.attribs["vertex"].items()}
        out.groups["vertex"] = {name: a[ix] for name, a in out.groups["vertex"].items()}
    for i in given:  # what the copy's point says goes onto its geometry, unless that says it itself
        if i.name != VELOCITY and not any(src.has_attrib(c, i.name) for c in ("point", "vertex", "prim")):
            out.attribs["point"][i.name] = np.repeat(np.asarray(g.read("point", i.name))[rows], n, axis=0)
    asked = " ".join(str(v) for name, v in dict.items(src.attribs["detail"]) if str(name).startswith("look_")) if src.has_attrib("prim", "look") else ""
    for name, of in (("obj_random", _random), ("obj_index", _number), ("obj_place", _middle)):
        if f'"{name}"' in asked:  # what a look asks of its object is each copy's own
            a = np.repeat(of(g, rows), n, axis=0)
            out.attribs["point"][name] = (a + np.asarray(out.attribs["point"][name])) % 1.0 if name == "obj_random" and name in out.attribs["point"] else a
    for name in g.groups["point"]:
        if name not in out.groups["point"]:
            out.groups["point"][name] = np.repeat(g._read_group("point", name)[rows], n)
    return out


def _alike(parts: list[Geometry]) -> list[Geometry]:
    """Parts whose attributes of one name have one type, so that they join: the first part's type wins."""
    seen: dict[tuple, tuple] = {}
    for g in parts:
        for i in g.attrib_info():
            if i.cls == "detail":
                g.attribs["detail"].pop(i.name, None) if seen.get((i.cls, i.name), (i.type, i.size)) != (i.type, i.size) else None
            kind = seen.setdefault((i.cls, i.name), (i.type, i.size))
            if kind != (i.type, i.size) and i.cls != "detail":
                old, new = np.asarray(g.read(i.cls, i.name)), _blank(*kind, g.count(i.cls))
                if kind[0] != "string" and i.type != "string":
                    a = old.reshape(len(old), -1)
                    a = np.repeat(a, kind[1], 1) if a.shape[1] == 1 else np.pad(a, ((0, 0), (0, max(0, kind[1] - a.shape[1]))))[:, :kind[1]]
                    new = a.reshape(new.shape).astype(new.dtype)
                g.attribs[i.cls][i.name] = new
    return parts


def box_of(g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """The box round a geometry, its copies too, without making them real."""
    m = is_copy(g)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    if (~m).any():
        lo, hi = g.P[~m].min(0), g.P[~m].max(0)
    if m.any():
        a, b = bounds(g)
        lo, hi = np.minimum(lo, a[m].min(0)), np.maximum(hi, b[m].max(0))
    return (lo, hi) if np.isfinite(lo).all() else (np.zeros(3), np.zeros(3))


def bounds(g: Geometry, local: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The box round every copy, (n, 3) twice: in the scene, or as the thing itself lies (``local``)."""
    m = is_copy(g)
    lo, hi = np.array(g.P, float), np.array(g.P, float)
    if local:
        lo[:], hi[:] = 0.0, 0.0
    if not m.any():
        return lo, hi
    which, A = g.read("point", REF), axes(g)
    for k in np.unique(which[m]):
        a, b = box_of(g.refs[k])
        rows = np.flatnonzero(m & (which == k))
        if local:
            lo[rows], hi[rows] = a, b
            continue
        mid, half = (a + b) / 2, (b - a) / 2
        c = A[rows] @ mid + g.P[rows]
        h = np.abs(A[rows]) @ half
        lo[rows], hi[rows] = c - h, c + h
    return lo, hi


def each(g: Geometry, change) -> Geometry:
    """``g`` with ``change`` made to the plain geometry and to every thing copied, however deep."""
    out = change(g)
    if g.refs:
        out.refs = tuple(each(r, change) for r in g.refs)
    return out


def need_copies(g: Geometry, node: str) -> None:
    if g.count("point") and not is_copy(g).any():
        raise GeometryError(f"{node} changes copies, and there are none here; make them with Instance on Points or Geometry to Instance")


__all__ = ["TAKES", "axes", "bounds", "box_of", "each", "is_copy", "light", "make", "matrices", "place", "real", "realize"]
