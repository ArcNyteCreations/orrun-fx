# SPDX-License-Identifier: GPL-3.0-or-later
"""Control cages: box-model a low-poly cage with polygon verbs, get a smooth solid field.

A cage is a closed polygon mesh (any n-gons) plus optional crease edges. Catmull-Clark
subdivision (with infinitely sharp creases) gives the limit-like surface; its signed
distance is the field. Orientation is repaired before use, so a cage with flipped faces
still gives a clean solid: the artist never sees a bad normal.

Polygon verbs (all return a new Cage): extrude, inset, move, scale, mirror, crease.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np


def _ekey(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


@dataclass
class Cage:
    verts: np.ndarray  # (V, 3)
    faces: list[list[int]]
    creases: set[tuple[int, int]] = field(default_factory=set)  # infinitely sharp edges
    # semi-sharp edges: crease weight in (0, 1); sharpness = weight x levels, so 1 would be fully sharp (in creases)
    weights: dict[tuple[int, int], float] = field(default_factory=dict)
    names: list[str] | None = None  # one name per face (Edit mode's named features), or None
    vnames: dict[int, str] = field(default_factory=dict)  # extra names of vertices (a box corner's +x+y+z)

    # ---------------------------------------------------------------- io

    def to_dict(self) -> dict:
        d = {
            "verts": np.round(self.verts, 9).tolist(),
            "faces": [list(map(int, f)) for f in self.faces],
            "creases": sorted([list(e) for e in self.creases]),
        }
        if self.weights:  # optional keys: a cage without them reads and subdivides exactly as before
            d["weights"] = sorted([[int(a), int(b), round(float(w), 6)] for (a, b), w in self.weights.items()])
        if self.names is not None:
            d["names"] = [str(n) for n in self.names]
        if self.vnames:
            d["vnames"] = {str(int(k)): str(v) for k, v in sorted(self.vnames.items())}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Cage:
        names = d.get("names")
        verts = np.asarray(d["verts"], np.float64).reshape(-1, 3)
        faces = [list(map(int, f)) for f in d["faces"]]
        if any(len(f) < 3 or min(f) < 0 or max(f) >= len(verts) for f in faces):
            raise ValueError("a face has fewer than 3 corners or a corner index out of range")
        if names is not None and len(names) != len(faces):
            raise ValueError(f"{len(names)} face names for {len(faces)} faces")
        return cls(
            verts,
            faces,
            {_ekey(int(a), int(b)) for a, b in d.get("creases", [])},
            {_ekey(int(a), int(b)): float(w) for a, b, w in d.get("weights", [])},
            None if names is None else [str(n) for n in names],
            {int(k): str(v) for k, v in (d.get("vnames") or {}).items()},
        )

    @classmethod
    def cube(cls, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Cage:
        h = 0.5 * np.asarray(size, np.float64)
        c = np.asarray(center, np.float64)
        v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], np.float64) * h + c
        faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        return cls(v, faces)

    def copy(self) -> Cage:
        return Cage(
            self.verts.copy(),
            [list(f) for f in self.faces],
            set(self.creases),
            dict(self.weights),
            None if self.names is None else list(self.names),
            dict(self.vnames),
        )

    def _named(self, count: int, tag: str) -> None:
        """Give ``count`` faces just appended a name each (``tag#k``), when the cage keeps names."""
        if self.names is not None:
            base = len(self.names)
            self.names += [f"{tag}#{base + k}" for k in range(count)]

    # ---------------------------------------------------------------- topology

    def edges(self) -> dict[tuple[int, int], list[int]]:
        out: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, f in enumerate(self.faces):
            for i in range(len(f)):
                out[_ekey(f[i], f[(i + 1) % len(f)])].append(fi)
        return out

    def open_edges(self) -> list[tuple[int, int]]:
        return [e for e, fs in self.edges().items() if len(fs) != 2]

    def oriented(self) -> Cage:
        """Make face winding consistent (BFS over shared edges) and outward (positive volume)."""
        c = self.copy()
        if not c.faces:
            return c
        emap = c.edges()
        seen = [False] * len(c.faces)
        for start in range(len(c.faces)):
            if seen[start]:
                continue
            seen[start] = True
            dq = deque([start])
            while dq:
                fi = dq.popleft()
                f = c.faces[fi]
                directed = {(f[i], f[(i + 1) % len(f)]) for i in range(len(f))}
                for i in range(len(f)):
                    a, b = f[i], f[(i + 1) % len(f)]
                    for gj in emap[_ekey(a, b)]:
                        if seen[gj]:
                            continue
                        g = c.faces[gj]
                        gd = {(g[k], g[(k + 1) % len(g)]) for k in range(len(g))}
                        if (a, b) in gd:  # same direction on a shared edge: flipped neighbour
                            c.faces[gj] = g[::-1]
                        seen[gj] = True
                        dq.append(gj)
                del directed
        if c.signed_volume() < 0:
            c.faces = [f[::-1] for f in c.faces]
        return c

    def signed_volume(self) -> float:
        vol = 0.0
        for f in self.faces:
            p0 = self.verts[f[0]]
            for i in range(1, len(f) - 1):
                vol += np.dot(p0, np.cross(self.verts[f[i]], self.verts[f[i + 1]])) / 6.0
        return float(vol)

    def face_normal(self, fi: int) -> np.ndarray:
        f = self.faces[fi]
        p = self.verts[f]
        n = np.zeros(3)
        for i in range(len(f)):  # Newell
            a, b = p[i], p[(i + 1) % len(f)]
            n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
        return n / max(np.linalg.norm(n), 1e-18)

    # ---------------------------------------------------------------- polygon verbs

    def extrude(self, faces: list[int], distance: float) -> Cage:
        """Extrude faces (as one region) along their average normal; side walls are added."""
        c = self.oriented()
        sel = set(int(f) for f in faces)
        n = np.mean([c.face_normal(f) for f in sel], axis=0)
        n /= max(np.linalg.norm(n), 1e-18)
        boundary: dict[tuple[int, int], int] = {}
        for fi in sel:
            f = c.faces[fi]
            for i in range(len(f)):
                e = (f[i], f[(i + 1) % len(f)])
                if (e[1], e[0]) in boundary:
                    del boundary[(e[1], e[0])]
                else:
                    boundary[e] = fi
        region = sorted({v for fi in sel for v in c.faces[fi]})
        newv = {v: len(c.verts) + i for i, v in enumerate(region)}
        c.verts = np.vstack([c.verts, c.verts[region] + distance * n])
        for fi in sel:
            c.faces[fi] = [newv[v] for v in c.faces[fi]]
        for a, b in boundary:
            c.faces.append([a, b, newv[b], newv[a]])
        c._named(len(boundary), "extrude")
        c.creases = {_ekey(newv.get(a, a), newv.get(b, b)) for a, b in c.creases}
        c.weights = {_ekey(newv.get(a, a), newv.get(b, b)): w for (a, b), w in c.weights.items()}
        return c

    def inset(self, faces: list[int], amount: float) -> Cage:
        """Inset each face individually by ``amount`` (fraction 0..1 toward its centre)."""
        c = self.copy()
        for fi in faces:
            f = c.faces[fi]
            centre = c.verts[f].mean(0)
            base = len(c.verts)
            c.verts = np.vstack([c.verts, c.verts[f] + amount * (centre - c.verts[f])])
            inner = list(range(base, base + len(f)))
            for i in range(len(f)):
                j = (i + 1) % len(f)
                c.faces.append([f[i], f[j], inner[j], inner[i]])
            c._named(len(f), "inset")
            c.faces[fi] = inner
        return c

    def move(self, verts: list[int], delta) -> Cage:
        c = self.copy()
        c.verts[np.asarray(verts, int)] += np.asarray(delta, np.float64)
        return c

    def scale(self, verts: list[int], factor, center=None) -> Cage:
        c = self.copy()
        idx = np.asarray(verts, int)
        ctr = c.verts[idx].mean(0) if center is None else np.asarray(center, np.float64)
        c.verts[idx] = ctr + (c.verts[idx] - ctr) * np.asarray(factor, np.float64)
        return c

    def crease(self, edges: list[list[int]], sharp: bool = True) -> Cage:
        c = self.copy()
        for a, b in edges:
            (c.creases.add if sharp else c.creases.discard)(_ekey(int(a), int(b)))
        return c

    def crease_faces(self, faces: list[int]) -> Cage:
        """Crease every edge of the given faces (a hard rim, like a bevel-free hard edge)."""
        es = [[f[i], f[(i + 1) % len(f)]] for fi in faces for f in [self.faces[fi]] for i in range(len(f))]
        return self.crease(es)

    def mirror(self, axis: int = 0, merge_tol: float = 1e-6) -> Cage:
        """Mirror across the plane axis=0, welding vertices that lie on it."""
        c = self.copy()
        on = np.abs(c.verts[:, axis]) <= merge_tol
        mv = c.verts.copy()
        mv[:, axis] *= -1
        idx = np.arange(len(c.verts))
        remap = np.where(on, idx, len(c.verts) + np.cumsum(~on) - 1)
        c.verts = np.vstack([c.verts, mv[~on]])
        mirrored = [[int(remap[v]) for v in f[::-1]] for f in self.faces]
        # drop faces that lie entirely on the mirror plane (they would be internal)
        keep = [f for f in self.faces if not all(on[v] for v in f)]
        c.faces = keep + [f for f, o in zip(mirrored, self.faces, strict=True) if not all(on[v] for v in o)]
        c.creases = set(self.creases) | {_ekey(int(remap[a]), int(remap[b])) for a, b in self.creases}
        c.weights = {**self.weights, **{_ekey(int(remap[a]), int(remap[b])): w for (a, b), w in self.weights.items()}}
        if self.names is not None:
            kept = [n for f, n in zip(self.faces, self.names, strict=True) if not all(on[v] for v in f)]
            c.names = kept + [n + "~" for n in kept]
        c.vnames = {}
        return c

    # ---------------------------------------------------------------- subdivision

    def subdivide(self, levels: int = 2) -> Cage:
        c = self.oriented()
        for k in range(levels):
            c, _ = _catmull_clark(c, levels - k)
        return c

    def subdivision(self, levels: int = 2):
        """(subdivided cage, sparse matrix M) with ``subdivided.verts == M @ self.oriented().verts``. Catmull-Clark
        is linear in the cage's points, so M fits cages to a target (``orrunfx.fields.core.cage_edit.fit``) and tells
        where each cage vertex, edge middle and face centre ends up: vertex ``v`` stays row ``v``, edge ``e``
        (in ``edges()`` order) is row ``V + e``, face ``f`` is row ``V + E + f``, at every level."""
        import scipy.sparse as sp

        c = self.oriented()
        M = sp.identity(len(c.verts), format="csr")
        for k in range(levels):
            c, S = _catmull_clark(c, levels - k)
            M = S @ M
        return c, M.tocsr()

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        tris = []
        for f in self.faces:
            for i in range(1, len(f) - 1):
                tris.append([f[0], f[i], f[i + 1]])
        return self.verts.copy(), np.asarray(tris, np.int64).reshape(-1, 3)


def _catmull_clark(c: Cage, left: int = 1):
    """One Catmull-Clark step with infinitely sharp creases (``c.creases``, open edges) and semi-sharp ones
    (``c.weights``: sharpness = weight x the levels still to go, ``left``; DeRose, Kass and Truong 1998: the sharp
    rule while sharpness >= 1, blended below it, child edges one less). Returns (cage, sparse S) with
    ``new verts = S @ old verts``."""
    import scipy.sparse as sp

    V = c.verts
    nv = len(V)
    emap = c.edges()
    eidx = {e: i for i, e in enumerate(emap)}
    ne = len(eidx)
    # sharpness per edge: inf for creases and open edges, weight x levels left for semi-sharp ones
    sharp: dict[tuple[int, int], float] = {}
    for e, fs in emap.items():
        if len(fs) != 2 or e in c.creases:
            sharp[e] = np.inf
        elif c.weights.get(e, 0.0) > 0:
            sharp[e] = float(c.weights[e]) * left
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    def put(r, ws: dict):
        for k, w in ws.items():
            rows.append(r)
            cols.append(k)
            vals.append(w)

    # face points
    fw = []
    for f in c.faces:
        w = 1.0 / len(f)
        fw.append({v: w for v in f})

    def add(dst: dict, src: dict, s: float) -> None:
        for k, w in src.items():
            dst[k] = dst.get(k, 0.0) + s * w

    # edge points
    ew = []
    for e in emap:
        a, b = e
        hard = {a: 0.5, b: 0.5}
        s = sharp.get(e, 0.0)
        if s >= 1.0:
            ew.append(hard)
            continue
        f0, f1 = emap[e]
        soft: dict = {}
        add(soft, {a: 0.25, b: 0.25}, 1.0)
        add(soft, fw[f0], 0.25)
        add(soft, fw[f1], 0.25)
        if s > 0:
            mix: dict = {}
            add(mix, soft, 1.0 - s)
            add(mix, hard, s)
            soft = mix
        ew.append(soft)
    vfaces: dict[int, list[int]] = defaultdict(list)
    for fi, f in enumerate(c.faces):
        for v in f:
            vfaces[v].append(fi)
    vedges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for e in emap:
        vedges[e[0]].append(e)
        vedges[e[1]].append(e)
    for v in range(nv):
        es = vedges.get(v, [])
        if not es:
            put(v, {v: 1.0})
            continue
        n = len(es)
        smooth: dict = {}
        for fi in vfaces[v]:
            add(smooth, fw[fi], 1.0 / (len(vfaces[v]) * n))
        for e in es:
            add(smooth, {e[0]: 0.5, e[1]: 0.5}, 2.0 / (n * n))
        add(smooth, {v: 1.0}, (n - 3.0) / n)
        sh = [e for e in es if sharp.get(e, 0.0) > 0]
        if len(sh) < 2:
            put(v, smooth)
            continue
        if len(sh) == 2:
            o = [e[0] if e[1] == v else e[1] for e in sh]
            rule = {v: 0.75}
            add(rule, {o[0]: 0.125}, 1.0)
            add(rule, {o[1]: 0.125}, 1.0)
        else:
            rule = {v: 1.0}
        avg = float(np.mean([min(sharp[e], 1e9) for e in sh]))
        if avg >= 1.0:
            put(v, rule)
        else:  # a semi-sharp vertex: between the smooth and the sharp rule
            mix = {}
            add(mix, smooth, 1.0 - avg)
            add(mix, rule, avg)
            put(v, mix)
    for i, w in enumerate(ew):
        put(nv + i, w)
    for fi, w in enumerate(fw):
        put(nv + ne + fi, w)
    S = sp.csr_matrix((vals, (rows, cols)), shape=(nv + ne + len(c.faces), nv))
    verts = S @ V
    faces = []
    names = [] if c.names is not None else None
    for fi, f in enumerate(c.faces):
        k = len(f)
        fp = nv + ne + fi
        for i in range(k):
            a, b, pv = f[i], f[(i + 1) % k], f[i - 1]
            faces.append([a, nv + eidx[_ekey(a, b)], fp, nv + eidx[_ekey(pv, a)]])
            if names is not None:
                names.append(c.names[fi])
    creases = set()
    weights: dict[tuple[int, int], float] = {}
    for e in emap:
        m = nv + eidx[e]
        if e in c.creases:
            creases.add(_ekey(e[0], m))
            creases.add(_ekey(e[1], m))
        elif sharp.get(e, 0.0) > 1.0 and left > 1:  # one sharper level used up: the same weight for fewer levels
            w = (sharp[e] - 1.0) / (left - 1)
            weights[_ekey(e[0], m)] = weights[_ekey(e[1], m)] = w
    return Cage(verts, faces, creases, weights, names), S


# ---------------------------------------------------------------- signed distance to a closed triangle mesh


class MeshField:
    """Signed distance to a closed, consistently oriented triangle mesh.

    Unsigned distance is exact (the k triangles whose centroids are nearest, widened until no other triangle can
    be closer); the sign
    comes from the angle-weighted pseudo-normal of the closest feature (Baerentzen and Aanaes),
    which is exact for closed oriented meshes.
    """

    def __init__(self, points: np.ndarray, tris: np.ndarray, k: int = 12):
        from scipy.spatial import cKDTree

        self.P = np.asarray(points, np.float64)
        self.T = np.asarray(tris, np.int64)
        p = self.P[self.T]
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-18)
        # angle-weighted vertex normals
        vn = np.zeros_like(self.P)
        for i in range(3):
            a = p[:, (i + 1) % 3] - p[:, i]
            b = p[:, (i + 2) % 3] - p[:, i]
            ang = np.arccos(
                np.clip(
                    np.einsum("ij,ij->i", a, b)
                    / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-18),
                    -1,
                    1,
                )
            )
            np.add.at(vn, self.T[:, i], self.fn * ang[:, None])
        self.vn = vn
        # edge normals: sum of the two adjacent face normals, indexed per (tri, local edge)
        en_map: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(3))
        for t, (a, b, c) in enumerate(self.T):
            for u, v in ((a, b), (b, c), (c, a)):
                en_map[_ekey(int(u), int(v))] = en_map[_ekey(int(u), int(v))] + self.fn[t]
        self.en = np.zeros((len(self.T), 3, 3))  # edge j of tri t: (v_j, v_{j+1})
        for t, tri in enumerate(self.T):
            for j in range(3):
                self.en[t, j] = en_map[_ekey(int(tri[j]), int(tri[(j + 1) % 3]))]
        cen = p.mean(1)
        self.tree = cKDTree(cen)
        self.k = min(k, len(self.T))
        # how far a triangle reaches from its centroid: the bound that makes the k-nearest search exact
        self.reach = (
            float(np.sqrt(np.einsum("tij,tij->ti", p - cen[:, None], p - cen[:, None]).max())) if len(p) else 0.0
        )

    def smooth_normal(self, q: np.ndarray) -> np.ndarray:
        """Vertex normals interpolated at the closest point (Phong), for shading without facets."""
        q = np.asarray(q, np.float64)
        _, cand = self.tree.query(q, k=self.k)
        cand = cand.reshape(len(q), -1)
        best = np.full(len(q), np.inf)
        bt = np.zeros(len(q), np.int64)
        bcp = np.zeros((len(q), 3))
        for j in range(cand.shape[1]):
            t = cand[:, j]
            cp, _, _ = closest_point_triangle(q, self.P[self.T[t, 0]], self.P[self.T[t, 1]], self.P[self.T[t, 2]])
            d2 = np.einsum("ij,ij->i", q - cp, q - cp)
            better = d2 < best
            best = np.where(better, d2, best)
            bt = np.where(better, t, bt)
            bcp[better] = cp[better]
        a, b, c = (self.P[self.T[bt, i]] for i in range(3))
        v0, v1, v2 = b - a, c - a, bcp - a
        d00, d01, d11 = (np.einsum("ij,ij->i", x, y) for x, y in ((v0, v0), (v0, v1), (v1, v1)))
        d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        vn = self.vn / np.maximum(np.linalg.norm(self.vn, axis=1, keepdims=True), 1e-30)
        n = (
            (1 - w1 - w2)[:, None] * vn[self.T[bt, 0]]
            + w1[:, None] * vn[self.T[bt, 1]]
            + w2[:, None] * vn[self.T[bt, 2]]
        )
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        # at creases the shared vertex normal would soften the edge: keep the face normal there
        hard = np.einsum("ij,ij->i", n, self.fn[bt]) < np.cos(np.radians(25.0))
        n[hard] = self.fn[bt[hard]]
        return n

    def __call__(self, q: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        q = np.asarray(q, np.float64)
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            out[s : s + chunk] = self._eval(q[s : s + chunk])
        return out

    def _eval(self, q: np.ndarray) -> np.ndarray:
        """Exact: a point is settled once the nearest triangle found is closer than any unchecked triangle can be
        (its centroid is at least the k-th centroid distance away, less the largest centroid-to-corner reach);
        the rest are asked again with four times as many candidates."""
        out = np.empty(len(q))
        todo = np.arange(len(q))
        k = self.k
        while len(todo):
            d, kth = self._eval_k(q[todo], k)
            ok = (np.abs(d) <= kth - self.reach) | (k >= len(self.T))
            out[todo[ok]] = d[ok]
            todo = todo[~ok]
            k = min(4 * k, len(self.T))
        return out

    def _eval_k(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        dist, cand = self.tree.query(q, k=k)
        cand = cand.reshape(len(q), -1)
        kth = np.asarray(dist, np.float64).reshape(len(q), -1)[:, -1]
        best = np.full(len(q), np.inf)
        bsign_n = np.zeros((len(q), 3))
        bcp = np.zeros((len(q), 3))
        for j in range(cand.shape[1]):
            t = cand[:, j]
            cp, region, li = closest_point_triangle(q, self.P[self.T[t, 0]], self.P[self.T[t, 1]], self.P[self.T[t, 2]])
            d2 = np.einsum("ij,ij->i", q - cp, q - cp)
            better = d2 < best
            if not better.any():
                continue
            n = self.fn[t].copy()
            m_e = region == 1
            n[m_e] = self.en[t[m_e], li[m_e]]
            m_v = region == 2
            n[m_v] = self.vn[self.T[t[m_v], li[m_v]]]
            best = np.where(better, d2, best)
            bsign_n[better] = n[better]
            bcp[better] = cp[better]
        s = np.where(np.einsum("ij,ij->i", q - bcp, bsign_n) < 0, -1.0, 1.0)
        return s * np.sqrt(best), kth


def closest_point_triangle(p, a, b, c):
    """Vectorised closest point on triangles (Ericson). Returns (point, region, local index):
    region 0 = face, 1 = edge (local edge index j means vertices j, j+1), 2 = vertex (local index)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp_ = p - c
    d5 = np.einsum("ij,ij->i", ab, cp_)
    d6 = np.einsum("ij,ij->i", ac, cp_)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    n = len(p)
    out = np.empty((n, 3))
    region = np.zeros(n, np.int64)
    li = np.zeros(n, np.int64)
    done = np.zeros(n, bool)

    def put(mask, pt, reg, idx):
        m = mask & ~done
        out[m] = pt[m] if np.ndim(pt) == 2 else pt
        region[m] = reg
        li[m] = idx
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a, 2, 0)
    put((d3 >= 0) & (d4 <= d3), b, 2, 1)
    put((d6 >= 0) & (d5 <= d6), c, 2, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab, 1, 0)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac, 1, 2)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b), 1, 1)
        denom = 1.0 / (va + vb + vc)
        vv = vb * denom
        ww = vc * denom
        put(np.ones(n, bool), a + ab * vv[:, None] + ac * ww[:, None], 0, 0)
    return out, region, li
