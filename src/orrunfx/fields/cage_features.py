# SPDX-License-Identifier: GPL-3.0-or-later
"""Named features of a poly cage (Edit mode M2; docs/FIELD_MODELING.md "Feature names", cages).

A cage is a recipe node ``{"kind": "cage", "cage": {verts, faces, creases, weights?, names?, vnames?}, "levels",
"round"?}`` (``splatchar.model.cage``). Its features use the same spelling as the primitives':

- face ``hull.+z``: a cage face by its own name. Names are unique on a cage; a name ``wall#3`` also belongs to the
  group ``wall``, and ``hull.wall`` names the whole group (a promoted cylinder's side keeps the name it had);
- edge ``hull.+z|hull.-y``: every cage edge between those two faces (or groups): one edge, or a chain such as a
  cylinder's rim ``hull.+z|hull.wall``;
- corner ``hull.+x+y+z`` (a promoted box's corner keeps its name) or ``hull.A|hull.B|hull.C``: the vertex shared
  by those three or more faces (sorted, as edges are);
- part ``hull``: the cage itself.

Points and normals are where the cage's subdivided surface is (the field's surface), not the cage's own corners:
a face's middle is its subdivided face point, an edge's middle its subdivided edge point, a corner the subdivided
vertex. Faces are drawn through their corners and edge middles on the surface.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import features as F

if TYPE_CHECKING:
    from splatchar.model.cage import Cage


@dataclass
class CageView:
    """One cage as Edit mode sees it: the oriented cage, names, and where its parts land in the world."""

    shape: str
    cage: Cage  # oriented
    names: list[str]
    edges: list[tuple[int, int]]
    efaces: dict
    vfaces: list[list[int]]
    R: np.ndarray
    t: np.ndarray
    s: float
    off: np.ndarray
    pol: int
    round: float
    P: np.ndarray  # world points of the subdivided surface rows: V verts, E edge middles, F face middles
    N: np.ndarray  # their outward normals
    sub: Cage  # the subdivided cage (local), for picking

    # -- frames ----------------------------------------------------------------------------------------
    def to_world(self, x: np.ndarray) -> np.ndarray:
        return self.off + self.t + self.s * (np.asarray(x, np.float64) @ self.R.T)

    def to_local_vec(self, d: np.ndarray) -> np.ndarray:
        return (np.asarray(d, np.float64) @ self.R) / self.s

    def to_local(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.off - self.t) @ self.R / self.s

    # -- rows of P ------------------------------------------------------------------------------------
    def vrow(self, v: int) -> int:
        return v

    def erow(self, a: int, b: int) -> int:
        return len(self.cage.verts) + self.eindex[(min(a, b), max(a, b))]

    def frow(self, f: int) -> int:
        return len(self.cage.verts) + len(self.edges) + f

    @property
    def eindex(self) -> dict:
        ei = getattr(self, "_ei", None)
        if ei is None:
            ei = {e: i for i, e in enumerate(self.edges)}
            self._ei = ei
        return ei

    # -- names ----------------------------------------------------------------------------------------
    def face_name(self, f: int) -> str:
        return f"{self.shape}.{self.names[f]}"

    def edge_name(self, a: int, b: int) -> str:
        fs = self.efaces[(min(a, b), max(a, b))]
        return F.edge_name(self.face_name(fs[0]), self.face_name(fs[1]))

    def corner_name(self, v: int) -> str:
        vn = self.cage.vnames.get(v)
        if vn:
            return f"{self.shape}.{vn}"
        return "|".join(sorted(self.face_name(f) for f in self.vfaces[v]))

    def faces_named(self, role: str) -> list[int]:
        """The face of that name, or every face of the group."""
        exact = [i for i, n in enumerate(self.names) if n == role]
        if exact:
            return exact
        return [i for i, n in enumerate(self.names) if n.split("#", 1)[0] == role]

    def face_verts(self, faces: list[int]) -> list[int]:
        return sorted({v for f in faces for v in self.cage.faces[f]})

    def edges_between(self, fa: list[int], fb: list[int]) -> list[tuple[int, int]]:
        A, B = set(fa), set(fb)
        return [e for e in self.edges if (lambda fs: (fs[0] in A and fs[1] in B) or (fs[0] in B and fs[1] in A))(
            self.efaces[e])]

    def face_normal(self, f: int) -> np.ndarray:
        n = self.R @ self.cage.face_normal(f)
        return self.pol * n / max(np.linalg.norm(n), 1e-18)


_SUBDIVIDED: dict = {}  # cage text and levels -> its subdivision (the costly part of a view), most recent last
_SUBDIVIDED_VERTS = 2_000_000  # replaying an op list meets every intermediate cage again: keep them up to this
_LOCK = threading.Lock()


def _subdivided(text: str, levels: int):
    """(oriented cage, edge map, edges, faces per vertex, subdivided cage, unit normals at its vertices), kept for
    the last few cages: every op on a cage re-reads it several times, and an edit must show in under 200 ms."""
    from splatchar.model.cage import Cage

    key = (text, levels)
    with _LOCK:
        got = _SUBDIVIDED.pop(key, None)
        if got is not None:
            _SUBDIVIDED[key] = got
            return got
    if got is None:
        c = Cage.from_dict(json.loads(text)).oriented()
        emap = c.edges()
        vfaces: list[list[int]] = [[] for _ in range(len(c.verts))]
        for fi, f in enumerate(c.faces):
            for v in f:
                vfaces[v].append(fi)
        sub, _ = c.subdivision(levels)
        SV = sub.verts
        nrm = np.zeros_like(SV)
        by_len: dict[int, list] = {}
        for f in sub.faces:
            by_len.setdefault(len(f), []).append(f)
        for k, fs in by_len.items():  # area-weighted corner normals, one numpy pass per face size
            Fa = np.asarray(fs, np.int64)
            p = SV[Fa]
            for i in range(k):
                np.add.at(nrm, Fa[:, i], np.cross(p[:, (i + 1) % k] - p[:, i], p[:, i - 1] - p[:, i]))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        got = (c, emap, list(emap), vfaces, sub, nrm)
    with _LOCK:
        _SUBDIVIDED[key] = got
        total = sum(len(g[4].verts) for g in _SUBDIVIDED.values())
        while total > _SUBDIVIDED_VERTS and len(_SUBDIVIDED) > 1:
            total -= len(_SUBDIVIDED.pop(next(iter(_SUBDIVIDED)))[4].verts)
    return got


def view(r, shape: str) -> CageView:
    """The CageView of cage ``shape`` in recipe ``r`` (cached on the recipe)."""

    n = r.nodes.get(shape)
    if n is None:
        raise F.FeatureError(f"there is no shape {shape!r} (renamed or deleted upstream?)")
    if n["kind"] != "cage":
        raise F.FeatureError(f"{shape} is a {n['kind']}, not a cage")
    pol, off = F.placement(r, shape)
    key = ("cageview", shape, json.dumps(n, sort_keys=True), tuple(np.round(off, 12)), pol)
    got = r._cache.get(key)
    if got is not None:
        return got
    levels = int(n.get("levels", 2))
    c, emap, edges, vfaces, sub, nrm = _subdivided(json.dumps(n["cage"], sort_keys=True), levels)
    names = c.names if c.names is not None else [f"f#{i}" for i in range(len(c.faces))]
    R, t, s = F.frame(n)
    rnd = float(n.get("round", 0.0))
    SV = sub.verts
    rows = len(c.verts) + len(edges) + len(c.faces)
    Pl = SV[:rows] + rnd / max(s, 1e-12) * nrm[:rows]
    cv = CageView(shape, c, list(names), edges, emap, vfaces, R, t, s, off, pol, rnd, np.zeros((0, 3)), np.zeros((0, 3)), sub)
    cv.P = cv.to_world(Pl)
    cv.N = pol * (nrm[:rows] @ R.T)
    r._cache[key] = cv
    return cv


def is_cage(r, shape: str) -> bool:
    n = r.nodes.get(shape)
    return n is not None and n.get("kind") == "cage"


def _loop_pts(cv: CageView, f: int) -> np.ndarray:
    fv = cv.cage.faces[f]
    pts = []
    for i, v in enumerate(fv):
        w = fv[(i + 1) % len(fv)]
        pts.append(cv.P[cv.vrow(v)])
        pts.append(cv.P[cv.erow(v, w)])
    return np.asarray(pts)


def _planar(cv: CageView, faces: list[int]) -> bool:
    V = cv.cage.verts[cv.face_verts(faces)]
    n0 = cv.cage.face_normal(faces[0])
    if any(float(cv.cage.face_normal(f) @ n0) < 1 - 1e-6 for f in faces):
        return False
    d = (V - V[0]) @ n0
    size = float(np.max(np.ptp(cv.cage.verts, axis=0))) or 1.0
    return bool(np.max(np.abs(d)) < 1e-6 * size)


def face(r, name: str) -> F.Feature:
    shape, role = F.split(name)
    cv = view(r, shape)
    faces = cv.faces_named(role)
    if not faces:
        raise F.FeatureError(f"{shape} is a cage: it has no face {role!r} (renamed or dissolved upstream?)")
    pts = np.asarray([cv.P[cv.frow(f)] for f in faces])
    nrm = np.asarray([cv.N[cv.frow(f)] for f in faces]).sum(0)
    nrm /= max(np.linalg.norm(nrm), 1e-18)
    area = 0.0
    for f in faces:
        P = cv.to_world(cv.cage.verts[cv.cage.faces[f]])
        area += 0.5 * float(np.linalg.norm(sum(np.cross(P[i], P[(i + 1) % len(P)]) for i in range(len(P)))))
    info = {"cage": True, "faces": faces, "loop": _loop_pts(cv, faces[0]), "flat": _planar(cv, faces), "area": area,
            "verts": cv.face_verts(faces)}  # fmt: skip
    return F.Feature(name, "face", shape, pts.mean(0), nrm, [{"shape": shape, "face": role}], info)


def edge(r, name: str) -> F.Feature:
    a, b = name.split("|")
    sa, ra = F.split(a)
    sb, rb = F.split(b)
    if sa != sb:
        raise F.FeatureError(f"{name}: a seam between a cage and another shape can't be named yet (M2 names a "
                             "cage's own edges)")  # fmt: skip
    cv = view(r, sa)
    fa, fb = cv.faces_named(ra), cv.faces_named(rb)
    if not fa or not fb:
        raise F.FeatureError(f"{name}: {sa} has no face {ra if not fa else rb!r} (renamed or dissolved upstream?)")
    es = cv.edges_between(fa, fb)
    if not es:
        raise F.FeatureError(f"{name}: those two faces don't meet")
    return _edge_feature(cv, name, es, fa)


def _edge_feature(cv: CageView, name: str, es: list, fa: list[int]) -> F.Feature:
    # the edges in the winding of the first face: a direction that survives upstream changes
    first = []
    for a, b in es:
        f = next(x for x in cv.efaces[(a, b)] if x in set(fa))
        fv = cv.cage.faces[f]
        i = fv.index(a)
        first.append((a, b) if fv[(i + 1) % len(fv)] == b else (b, a))
    chain = _order(first)
    pts = [cv.P[cv.vrow(chain[0][0])]]
    for a, b in chain:
        pts += [cv.P[cv.erow(a, b)], cv.P[cv.vrow(b)]]
    pts = np.asarray(pts)
    closed = chain[0][0] == chain[-1][1]
    mid_e = chain[len(chain) // 2]
    mid = cv.P[cv.erow(*mid_e)]
    nn = cv.N[cv.erow(*mid_e)]
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    f0, f1 = cv.efaces[(min(mid_e), max(mid_e))]
    n0, n1 = cv.face_normal(f0), cv.face_normal(f1)
    if f1 in set(fa) and f0 not in set(fa):
        n0, n1 = n1, n0
    info = {"cage": True, "edges": chain, "pts": pts, "closed": closed, "length": length, "rim": False,
            "n0": n0, "n1": n1}  # fmt: skip
    ws = [1.0 if (min(e), max(e)) in cv.cage.creases else float(cv.cage.weights.get((min(e), max(e)), 0.0))
          for e in chain]  # fmt: skip
    info["weight"] = max(ws)  # the crease weight (Shift+E starts from it)
    if len(chain) == 1:
        E = cv.to_world(cv.cage.verts[chain[0][0]])
        Bp = cv.to_world(cv.cage.verts[chain[0][1]])
        d = Bp - E
        L = float(np.linalg.norm(d))
        info.update(E=E, d=d / max(L, 1e-18), s0=0.0, s1=L)
        if cv.round:
            info["round"] = cv.round
    return F.Feature(name, "edge", cv.shape, mid, nn, [], info)


def _order(es: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Directed edges into one chain where they join (a rim comes out as a closed loop)."""
    if len(es) <= 1:
        return list(es)
    nxt = {a: (a, b) for a, b in es}
    starts = [e for e in es if not any(x[1] == e[0] for x in es)]
    cur = starts[0] if starts else es[0]
    out, seen = [cur], {cur}
    while cur[1] in nxt and nxt[cur[1]] not in seen:
        cur = nxt[cur[1]]
        out.append(cur)
        seen.add(cur)
    out += [e for e in es if e not in seen]
    return out


def corner(r, name: str) -> F.Feature:
    if "|" in name:
        parts = name.split("|")
        shapes = {F.split(p)[0] for p in parts}
        if len(shapes) != 1:
            raise F.FeatureError(f"{name}: a corner names faces of one cage")
        shape = shapes.pop()
        cv = view(r, shape)
        sets = []
        for p in parts:
            fs = cv.faces_named(F.split(p)[1])
            if not fs:
                raise F.FeatureError(f"{name}: {shape} has no face {F.split(p)[1]!r} (renamed or dissolved upstream?)")
            sets.append(set(cv.face_verts(fs)))
        vs = sorted(set.intersection(*sets))
        if not vs:
            raise F.FeatureError(f"{name}: those faces don't share a corner")
    else:
        shape, role = F.split(name)
        cv = view(r, shape)
        vs = [v for v, n in cv.cage.vnames.items() if n == role]
        if not vs:
            raise F.FeatureError(f"{shape} is a cage: it has no corner {role!r}")
    v = vs[0]
    return F.Feature(name, "corner", shape, cv.P[cv.vrow(v)], cv.N[cv.vrow(v)], [],
                     {"cage": True, "vert": v, "verts": vs})  # fmt: skip


def shape_features(r, shape: str) -> list[F.Feature]:
    """Every face, edge and corner of a cage, named one by one (groups are only used by name)."""
    cv = view(r, shape)
    out = [F.part(r, shape)]
    for f in range(len(cv.cage.faces)):
        out.append(face(r, cv.face_name(f)))
    for a, b in cv.edges:
        fa = cv.efaces[(a, b)][0]
        out.append(_edge_feature(cv, cv.edge_name(a, b), [(a, b)], [fa]))
    for v in range(len(cv.cage.verts)):
        out.append(F.Feature(cv.corner_name(v), "corner", shape, cv.P[v], cv.N[v], [], {"cage": True, "vert": v,
                                                                                         "verts": [v]}))  # fmt: skip
    return out


# -- what a click hits --------------------------------------------------------------------------------------
def pick(r, shape: str, p: np.ndarray, mode: str) -> F.Feature:
    """The face, edge or corner of cage ``shape`` nearest the surface point ``p``."""
    cv = view(r, shape)
    if mode == "face":
        cen = cv.P[len(cv.cage.verts) + len(cv.edges):]
        sub = cv.sub
        SP = cv.to_world(sub.verts)
        cents = np.asarray([SP[f].mean(0) for f in sub.faces])
        i = int(np.argmin(np.linalg.norm(cents - p, axis=1)))
        role = sub.names[i] if sub.names is not None else None
        if role is None:
            f = int(np.argmin(np.linalg.norm(cen - p, axis=1)))
            return face(r, cv.face_name(f))
        return face(r, f"{shape}.{role}")
    if mode == "vertex":
        V = cv.P[: len(cv.cage.verts)]
        v = int(np.argmin(np.linalg.norm(V - p, axis=1)))
        return F.Feature(cv.corner_name(v), "corner", shape, cv.P[v], cv.N[v], [], {"cage": True, "vert": v,
                                                                                     "verts": [v]})  # fmt: skip
    best = None
    for a, b in cv.edges:
        seg = [cv.P[a], cv.P[cv.erow(a, b)], cv.P[b]]
        d = min(_seg(p, seg[0], seg[1]), _seg(p, seg[1], seg[2]))
        if best is None or d < best[0]:
            best = (d, (a, b))
    if best is None:
        raise F.FeatureError(f"{shape} has no edges to pick")
    a, b = best[1]
    return _edge_feature(cv, cv.edge_name(a, b), [(a, b)], [cv.efaces[(a, b)][0]])


def _seg(p, a, b) -> float:
    d = b - a
    t = float(np.clip((p - a) @ d / max(d @ d, 1e-30), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * d)))


# -- topology for Blender's selection set ----------------------------------------------------------------------
def edges_of(r, name: str) -> tuple[CageView, list[tuple[int, int]]]:
    feat = edge(r, name)
    return view(r, F.owners_of(name)[0]), feat.info["edges"]


def ring_names(r, name: str) -> list[str]:
    from splatchar.model.cage_edit import ring

    cv, es = edges_of(r, name)
    out = []
    for a, b in ring(cv.cage, *es[0]):
        out.append(cv.edge_name(a, b))
    return list(dict.fromkeys(out))


def loop_names(r, name: str) -> list[str]:
    """An edge loop: through each valence-4 corner, the edge straight across (Blender's Alt click)."""
    cv, es = edges_of(r, name)
    a, b = es[0]
    adj = defaultdict(set)
    for u, v in cv.edges:
        adj[u].add(v)
        adj[v].add(u)
    out = [(min(a, b), max(a, b))]
    for prev, cur in ((a, b), (b, a)):
        while len(adj[cur]) == 4:
            fs_prev = set(cv.efaces[(min(prev, cur), max(prev, cur))])
            # the edge across: shares no face with the one we came along
            nxt = [w for w in adj[cur] if w != prev and not (set(cv.efaces[(min(cur, w), max(cur, w))]) & fs_prev)]
            if len(nxt) != 1:
                break
            e = (min(cur, nxt[0]), max(cur, nxt[0]))
            if e in out:
                break
            out.append(e)
            prev, cur = cur, nxt[0]
    return list(dict.fromkeys(cv.edge_name(*e) for e in out))


def face_ring_names(r, name: str) -> list[str]:
    """A face loop: the quads crossed going over the face's edge ring (from the clicked face's first edge)."""
    shape, role = F.split(name)
    cv = view(r, shape)
    fs = cv.faces_named(role)
    f = cv.cage.faces[fs[0]]
    from splatchar.model.cage_edit import ring

    out = []
    for a, b in ring(cv.cage, f[0], f[1]):
        out += cv.efaces[(min(a, b), max(a, b))]
    return list(dict.fromkeys(cv.face_name(x) for x in out))


def neighbour_names(r, name: str) -> list[str]:
    k = F.kind_of(name)
    shape = F.owners_of(name)[0]
    cv = view(r, shape)
    if k == "face":
        fs = set(cv.faces_named(F.split(name)[1]))
        vs = set(cv.face_verts(list(fs)))
        out = {cv.face_name(f) for e, ff in cv.efaces.items() for f in ff if (set(e) & vs) and f not in fs and
               any(x in fs for x in ff)}  # fmt: skip
        return sorted(out)
    if k == "corner":
        v = corner(r, name).info["vert"]
        return sorted({cv.corner_name(w) for e in cv.edges if v in e for w in e if w != v})
    es = edge(r, name).info["edges"]
    vs = {x for e in es for x in e}
    return sorted({cv.edge_name(*e) for e in cv.edges if set(e) & vs and e not in {(min(a, b), max(a, b))
                                                                                    for a, b in es}})  # fmt: skip
