# SPDX-License-Identifier: GPL-3.0-or-later
"""An imported mesh as pieces that have an inside, so its field grows nothing that isn't in the file.

``meshsdf`` signs a distance by the side of the nearest face the point is on. That is only right for a closed piece whose
faces look outward. A model made to be looked at has other pieces too: bolt caps with no bottom, plates that are a single
sheet, pieces with their faces turned in, pieces pushed through each other. Signed as they are they grow stalks and
sheets past their open edges (Arc's cryo pod, 2026-12-27: 472 open bolt caps, 236 pieces inside out).

``repair`` reads each piece (faces joined over their edges, open ones over shared corners too) by what it is, and never moves a face of it:

- closed: a solid. Its faces are made to look outward, or into the hollow when it is the wall of one (it lies in another
  piece and looks the other way). Pieces that may touch are kept in separate groups, each with its own sign, so one
  piece's buried faces can't open a hole in another.
- open and only a few cells across (a bolt head): closed with a lid, then a solid.
- open: a plate. Its front is the mesh's face and it is ``PLATE_CELLS`` cells of the bake thick behind it.
- closed but flat (a sheet folded on itself): a shell, half as thick to each side, since neither side is its back.

The file isn't changed. ``Repaired.nodes`` is the field program (``sdf_native``) that reads it, ``Repaired.dress`` the mesh
its textures are read from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np

from . import meshsdf
from ..core import native

HALF_CELLS = 1.25  # half a plate's thickness in cells of the bake: at 0.75 and 1.0 both walls fell in one cell and showed as dashes
SINK_CELLS = 1.0  # how far behind its face a plate's middle lies: under HALF_CELLS, so the front is always the face itself
PLATE_CELLS = HALF_CELLS + SINK_CELLS
CAP_CELLS = 8  # an open piece smaller than this gets a lid: it has no room for two plates and a gap between them
RIM = 0.2  # a cap's rim lies this near to a plane, in its own radii
COARSE = 64  # cells across the mesh in the coarsest bake whose caps are looked for
VIEW_CELLS = 256  # cells across the mesh in the view's bake (field_store.VIEW_CELLS): plates that may touch at that size are told apart
FLAT = 1e-4  # a closed piece with less volume than this times its area times its size has no inside
GROUPS = 8  # groups of pieces at most (each is one more distance to ask)
GROUPED = 4000  # the largest pieces are told apart by group; smaller ones past this many share the last group


@dataclass
class Repaired:
    """A mesh's pieces: ``solids`` (points, triangles) each with its own sign, ``plates`` (points, triangles, the way out at
    each point) and ``flats`` (points, triangles)."""

    solids: list = field(default_factory=list)
    plates: list = field(default_factory=list)
    flats: tuple | None = None
    closed: int = 0  # small caps given a lid
    turned: int = 0  # pieces whose faces looked to the wrong side
    sheets: int = 0  # pieces read as plates or shells
    waiting: np.ndarray = field(default_factory=lambda: np.zeros(0))  # sizes of the caps too large for a lid at this cell
    raw: tuple | None = None  # the mesh itself, while caps wait: a coarser bake closes more of them (``at``)
    source: dict | None = None  # what ``dress`` needs (not saved)
    _at: dict = field(default_factory=dict, repr=False)

    @property
    def thin(self) -> bool:
        """Whether part of it is as thick as the cell being baked."""
        return bool(self.plates) or self.flats is not None

    def reach(self, cell: float) -> float:
        """How far it can stick out of the mesh's box."""
        return PLATE_CELLS * cell if self.thin else 0.0

    def at(self, cell: float) -> Repaired:
        """This mesh for a bake with cells of ``cell``: caps that are only a few of those across are closed too."""
        more = int((self.waiting < CAP_CELLS * cell).sum())
        if not more or self.raw is None:
            return self
        got = self._at.get(more)
        if got is None:
            got = self._at[more] = repair(*self.raw, cell)
        return got

    def nodes(self, out: list, meshes: list, cell: float) -> int:
        """Append this mesh's program nodes to ``out`` and the triangles they read to ``meshes``; the root's index."""
        me = self.at(cell)

        def add(e: dict) -> int:
            out.append(e)
            return len(out) - 1

        def mesh(V, T) -> int:
            meshes.append((np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.int64)))
            return add({"kind": "mesh", "mesh": len(meshes) - 1, "xf": None})

        half = HALF_CELLS * cell
        kids = [mesh(V, T) for V, T in me.solids]
        for V, T, N in me.plates:
            slab = add({"kind": "shell", "child": mesh(V - N * (SINK_CELLS * cell), T), "half": half})
            # nothing stands out in front of the face. Asked in full: past a margin the core answers with an intersect's
            # first child alone, the slab, front and all
            kids.append(add({"kind": "intersect", "children": [slab, mesh(V, T)], "blend": "sharp", "radius": 0.0, "margin": 1e300}))
        if me.flats is not None:
            kids.append(add({"kind": "shell", "child": mesh(*me.flats), "half": half}))
        if len(kids) == 1:
            return kids[0]
        return add({"kind": "union", "children": kids, "blend": "sharp", "radius": 0.0, "margin": 1e-5})

    def program(self, cell: float) -> tuple[str, list]:
        """(field program, meshes it reads) for this mesh alone, plates as thick as ``cell`` asks."""
        out: list = []
        meshes: list = []
        root = self.nodes(out, meshes, cell)
        return json.dumps({"nodes": out, "root": root}), meshes

    def distance(self, cell: float):
        """``distance(p) -> (m,)`` for this mesh alone."""
        prog, meshes = self.program(cell)
        return lambda p: native.core("sdf_eval").sdf_eval(prog, np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)), meshes)

    def __bool__(self) -> bool:
        return bool(self.solids) or self.thin

    def dress(self, part, cell: float):
        """The mesh (``colour.Part``) as its textures are to be read: turned faces look the way their piece does, and a
        plate's back wears what its face does. ``part`` itself when nothing was turned and there are no plates."""
        if self.source is None or not (self.source["turned"].any() or len(self.source["sheet"])):
            return part
        T = np.asarray(part.tris, np.int64)
        P = np.asarray(part.points, np.float64)

        def corners(tris: np.ndarray, off):
            """Those triangles with corners of their own, run the other way round, moved by ``off``, normals to match."""
            c = tris[:, ::-1]
            X = P[c] + off
            n = t = None
            if part.normals is not None:
                n = np.asarray(part.normals, np.float64)[c]
                face = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
                flip = np.where(np.einsum("ijk,ik->ij", n, face) < 0, -1.0, 1.0)  # a file may have the normals right already
                n = n * flip[..., None]
                if part.tangents is not None:
                    t = np.asarray(part.tangents, np.float64)[c].copy()
                    t[..., 3] *= flip  # the bitangent stays where the texture has it
            elif part.tangents is not None:
                t = np.asarray(part.tangents, np.float64)[c].copy()
                t[..., 3] *= -1
            return X.reshape(-1, 3), np.asarray(part.uv)[c].reshape(-1, 2), n, t

        turned, sheet, N = self.source["turned"], self.source["sheet"], self.source["normal"]
        # a plate's face as it looks after turning; its back is that turned once more
        extra = [corners(T[turned], 0.0)] if turned.any() else []
        if len(sheet):
            base = np.where(turned[sheet][:, None], T[sheet][:, ::-1], T[sheet])
            extra.append(corners(base, -N[:, ::-1] * (PLATE_CELLS * cell)))
        points, uv = [P], [np.asarray(part.uv)]
        tris = [T[~turned]]
        normals = None if part.normals is None else [np.asarray(part.normals, np.float64)]
        tangents = None if part.tangents is None else [np.asarray(part.tangents, np.float64)]
        n = len(P)
        for X, u, nn, tt in extra:
            points.append(X)
            uv.append(u)
            tris.append(np.arange(n, n + len(X)).reshape(-1, 3))
            n += len(X)
            if normals is not None:
                normals.append(nn.reshape(-1, 3))
            if tangents is not None:
                tangents.append(tt.reshape(-1, 4))
        return replace(part, points=np.concatenate(points), uv=np.concatenate(uv), tris=np.concatenate(tris),
                       normals=None if normals is None else np.concatenate(normals),
                       tangents=None if tangents is None else np.concatenate(tangents))

    def arrays(self) -> dict[str, np.ndarray]:
        """Its arrays by name, to save (``load``)."""
        a = {"counts": np.array([len(self.solids), len(self.plates), self.closed, self.turned, self.sheets], np.int64)}
        for i, (V, T) in enumerate(self.solids):
            a[f"solid{i}V"], a[f"solid{i}T"] = V, T
        for i, (V, T, N) in enumerate(self.plates):
            a[f"plate{i}V"], a[f"plate{i}T"], a[f"plate{i}N"] = V, T, N
        if self.flats is not None:
            a["flatV"], a["flatT"] = self.flats
        if len(self.waiting) and self.raw is not None:
            a["waiting"] = self.waiting
            a["rawV"], a["rawT"] = self.raw
        return a

    @classmethod
    def load(cls, a: dict[str, np.ndarray]) -> Repaired:
        n, m, closed, turned, sheets = (int(x) for x in a["counts"])
        got = cls([(a[f"solid{i}V"], a[f"solid{i}T"]) for i in range(n)],
                  [(a[f"plate{i}V"], a[f"plate{i}T"], a[f"plate{i}N"]) for i in range(m)],
                  (a["flatV"], a["flatT"]) if "flatV" in a else None, closed, turned, sheets)
        if "waiting" in a:
            got.waiting, got.raw = a["waiting"], (a["rawV"], a["rawT"])
        return got


def said(parts: list[Repaired]) -> str:
    """One line on what was repaired in an import's meshes, or nothing."""
    did = []
    for k, one, many in ((sum(p.closed for p in parts), "open cap closed", "open caps closed"),
                         (sum(p.turned for p in parts), "inside-out piece turned", "inside-out pieces turned"),
                         (sum(p.sheets for p in parts), "sheet read as a thin plate", "sheets read as thin plates")):  # fmt: skip
        if k:
            did.append(f"{k:,} {one if k == 1 else many}")
    return ", ".join(did)


def _alone(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles with only the points they use."""
    used, inv = np.unique(T, return_inverse=True)
    return V[used], inv.reshape(-1, 3).astype(np.int64)


def _edges(T: np.ndarray, n: int):
    """Each triangle side's edge number, whether it runs from the lower point, and the triangles on each edge."""
    a, b = T, np.roll(T, -1, axis=1)
    _, inv, cnt = np.unique((np.minimum(a, b) * n + np.maximum(a, b)).ravel(), return_inverse=True, return_counts=True)
    return inv.reshape(-1), (a < b).ravel(), cnt


def _pairs(side: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """The two triangle sides on each plain edge."""
    order = np.argsort(side, kind="stable")
    return order[cnt[side[order]] == 2].reshape(-1, 2)


def _agree(T: np.ndarray, side: np.ndarray, up: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Triangles to flip so that faces that share an edge look to the same side: they run along it in opposite directions.
    Most of a sheet keeps the way it has; one that can't agree (a Moebius strip) stays as it is."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(T)
    order = _pairs(side, cnt)
    t, same = order // 3, up[order[:, 0]] == up[order[:, 1]]
    if not same.any():
        return np.zeros(m, bool)
    # every triangle twice, as it is and flipped: neighbours that agree join like with like, the others crosswise
    i = np.concatenate([t[:, 0], t[:, 0] + m])
    j = np.concatenate([np.where(same, t[:, 1] + m, t[:, 1]), np.where(same, t[:, 1], t[:, 1] + m)])
    _, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), (2 * m, 2 * m)), directed=False)
    sheet = np.minimum(lab[:m], lab[m:])
    flip = lab[:m] != sheet
    more = np.bincount(sheet, flip, 2 * m) * 2 > np.bincount(sheet, minlength=2 * m)
    return (flip ^ more[sheet]) & (lab[:m] != lab[m:])


def _twice(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(triangles to leave out, triangles folded on another): of triangles on the same three points one stays; when they look
    both ways it is a sheet folded on itself."""
    first = np.argmin(T, axis=1)
    R = np.take_along_axis(T, (first[:, None] + np.arange(3)) % 3, 1)  # from the lowest point on, the way it runs
    way = R[:, 1] < R[:, 2]
    _, at, inv, cnt = np.unique(np.sort(T, 1), axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    ways = np.bincount(inv, way, len(cnt))
    out = np.ones(len(T), bool)
    out[at] = False
    return out, (ways > 0)[inv] & (ways < cnt)[inv]


def _boxes(X: np.ndarray, of: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full((k, 3), np.inf), np.full((k, 3), -np.inf)
    np.minimum.at(lo, of, X.min(1))
    np.maximum.at(hi, of, X.max(1))
    return lo, hi


def _lids(V: np.ndarray, T: np.ndarray, of: np.ndarray, size: np.ndarray, rim: np.ndarray, small: float, most: float):
    """What closes the small caps (bolt heads, rivets, buttons with nothing underneath), pieces with one opening: (points,
    triangles and pieces) of lids for those under ``small`` across, and the sizes of the others up to ``most``."""
    a, b = T.ravel(), np.roll(T, -1, axis=1).ravel()
    p = np.repeat(of, 3)
    e = np.flatnonzero(rim & (size[p] < most))
    e = e[np.argsort(p[e], kind="stable")]
    by = np.argsort(of, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(of, minlength=len(size)))])
    mids, tris, whose, wait, n = [], [], [], [], len(V)
    for i, first, many in zip(*np.unique(p[e], return_index=True, return_counts=True), strict=True):
        A, B = a[e[first:first + many]], b[e[first:first + many]]
        if many < 3 or len(np.unique(A)) < many or not np.array_equal(np.sort(A), np.sort(B)):
            continue  # not plain rings
        nxt = dict(zip(A.tolist(), B.tolist(), strict=True))
        at, steps = nxt[int(A[0])], 1
        while at != int(A[0]):
            at, steps = nxt[at], steps + 1
        if steps != many:
            continue  # more than one opening
        ln = np.linalg.norm(V[B] - V[A], axis=1)[:, None]
        mid = (0.5 * (V[A] + V[B]) * ln).sum(0) / ln.sum()
        out = np.cross(V[B] - mid, V[A] - mid).sum(0)  # out of the opening
        area = float(np.linalg.norm(out))
        if area <= 0:
            continue
        wide = float(np.linalg.norm(V[A] - mid, axis=1).max())
        if np.abs((V[A] - mid) @ (out / area)).max() > RIM * wide:  # a crumpled scrap: its lid would fold through it
            continue
        deep = np.abs((V[np.unique(T[by[start[i]:start[i + 1]]])] - mid) @ (out / area)).max()
        if deep < 0.02 * wide:  # flat: a lid would lie on it
            continue
        if size[i] >= small:
            wait.append(size[i])
            continue
        mids.append(mid)
        tris.append(np.stack([B, A, np.full(many, n)], 1))
        whose.append(np.full(many, i))
        n += 1
    return mids, tris, whose, np.sort(np.array(wait, np.float64))


def _groups(lo: np.ndarray, hi: np.ndarray, size: np.ndarray) -> np.ndarray:
    """A group for each box so that boxes that overlap are in different ones, largest first."""
    k = len(lo)
    out = np.full(k, -1)
    order = np.argsort(-size, kind="stable")
    big = order[:GROUPED]
    L, H = lo[big], hi[big]
    for a, i in enumerate(big):
        near = ((L[:a] < H[a]) & (H[:a] > L[a])).all(1)
        used = set(out[big[:a][near]].tolist())
        out[i] = next((g for g in range(GROUPS) if g not in used), GROUPS - 1)
    if k > GROUPED:
        out[order[GROUPED:]] = min(int(np.max(out)) + 1, GROUPS - 1)
    return out


def _inside(V: np.ndarray, T: np.ndarray, of: np.ndarray, solid: np.ndarray, vol: np.ndarray, lo: np.ndarray, hi: np.ndarray,
            size: np.ndarray) -> np.ndarray:
    """The smallest closed piece each closed piece lies wholly inside of, or -1."""
    k = len(solid)
    parent = np.full(k, -1)
    ids = np.flatnonzero(solid)
    by = np.argsort(of, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(of, minlength=k))])
    for o in ids[np.argsort(-size[ids], kind="stable")][:GROUPED][::-1]:  # smallest first: the first that holds it is its own
        kids = ids[((lo[ids] > lo[o]) & (hi[ids] < hi[o])).all(1) & (parent[ids] < 0)]
        if not len(kids):
            continue
        d = meshsdf.distance(*_alone(V, T[by[start[o]:start[o + 1]]]))[0]
        rows = np.concatenate([by[start[i]:start[i + 1]] for i in kids])
        out = (d(V[T[rows]].reshape(-1, 3)) * np.sign(vol[o]) >= 0).reshape(-1, 3).any(1)
        bad = np.bincount(of[rows], out, k) > 0
        parent[kids[~bad[kids]]] = o
    return parent


def repair(points: np.ndarray, tris: np.ndarray, cell: float) -> Repaired:
    """The mesh's pieces as solids, plates and flats (module docstring) for a bake with cells of ``cell``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V, T, src = meshsdf.welded(points, tris)
    if not len(T):
        return Repaired()
    raw = (V, T)
    twice, fold = _twice(T)
    folded = T[fold & ~twice]
    T, src = T[~(twice | fold)], src[~(twice | fold)]
    ext = float(np.max(V.max(0) - V.min(0)))
    got = Repaired(sheets=int(len(folded) > 0))
    turned = np.zeros(len(tris), bool)
    got.source = {"turned": turned, "sheet": np.zeros(0, np.int64), "normal": np.zeros((0, 3, 3))}
    if not len(T):
        got.flats = _alone(V, folded)
        return got

    side, up, cnt = _edges(T, len(V))
    flip = _agree(T, side, up, cnt)
    T = np.where(flip[:, None], T[:, ::-1], T)
    side, _, cnt = _edges(T, len(V))
    t = _pairs(side, cnt) // 3
    k, of = connected_components(coo_matrix((np.ones(len(t), np.int8), (t[:, 0], t[:, 1])), (len(T), len(T))), directed=False)
    # a closed piece stands alone even where a corner of it touches another. Open ones that share a corner are one piece: at
    # a seam where the two sides are cut up differently, faces meet at corners only (the pod's armor)
    ends = np.zeros(k, bool)
    ends[np.repeat(of, 3)[cnt[side] != 2]] = True
    loose = np.flatnonzero(ends[of])
    a, b = np.repeat(np.arange(len(loose)), 3), T[loose].ravel()
    _, at = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, len(loose) + b)), (len(loose) + len(V),) * 2), directed=False)
    of[loose] = k + at[:len(loose)]
    of = np.unique(of, return_inverse=True)[1].reshape(-1)
    k = int(np.max(of)) + 1
    p = np.repeat(of, 3)
    _, inv, own = np.unique(side * k + p, return_inverse=True, return_counts=True)
    rim = own[inv.reshape(-1)] == 1  # the sides where a piece ends, also when it ends on another piece
    lo, hi = _boxes(V[T], of, k)
    size = (hi - lo).max(1)

    mids, lids, whose, wait = _lids(V, T, of, size, rim, CAP_CELLS * cell, CAP_CELLS * max(cell, ext / COARSE))
    opened = np.zeros(k, bool)
    opened[p[rim]] = True
    if lids:
        V = np.concatenate([V, mids])
        T, of = np.concatenate([T, *lids]), np.concatenate([of, *whose])
        src, flip = (np.concatenate([x, np.full(len(T) - len(x), fill)]) for x, fill in ((src, -1), (flip, False)))
        opened[np.concatenate(whose)] = False
    got.closed = len(lids)
    if len(wait):
        got.waiting, got.raw = wait, raw

    X = V[T]
    Y = X - (0.5 * (lo + hi))[of][:, None]
    vol = np.bincount(of, np.einsum("ij,ij->i", Y[:, 0], np.cross(Y[:, 1], Y[:, 2])), k) / 6
    area = np.bincount(of, np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1), k) / 2
    flat = ~opened & (np.abs(vol) <= FLAT * area * size)
    solid = ~opened & ~flat

    # a piece in another that looks the other way is the wall of a hollow in it, whichever way the two look in the file
    owner = np.arange(k)
    inward = np.zeros(k, bool)
    if solid.sum() > 1:
        parent = _inside(V, T, of, solid, vol, lo, hi, size)
        for i in np.flatnonzero(parent >= 0)[np.argsort(-size[parent >= 0], kind="stable")]:
            o = parent[i]
            if not inward[o] and (vol[i] < 0) != (vol[o] < 0):
                inward[i], owner[i] = True, o
    turn = solid & ((vol < 0) != inward)
    T = np.where(turn[of][:, None], T[:, ::-1], T)
    here = src >= 0
    turned[src[here]] = (flip ^ turn[of])[here]
    got.turned = int(turn.sum())
    got.sheets += int((opened | flat).sum())

    if solid.any():
        s = np.flatnonzero(solid & (owner == np.arange(k)))
        g = np.full(k, -1)
        g[s] = _groups(lo[s] - 1e-3 * ext, hi[s] + 1e-3 * ext, size[s])
        g = np.where(solid, g[owner], -1)  # a hollow goes with the piece it is in
        got.solids = [_alone(V, T[g[of] == c]) for c in np.unique(g[solid])]
    if opened.any():
        s = np.flatnonzero(opened)
        pad = PLATE_CELLS * max(cell, ext / VIEW_CELLS)
        g = np.full(k, -1)
        g[s] = _groups(lo[s] - pad, hi[s] + pad, size[s])
        rows, ns = [], []
        for c in np.unique(g[s]):
            r = np.flatnonzero(g[of] == c)
            W, S = _alone(V, T[r])
            N = np.zeros_like(W)
            np.add.at(N, S.ravel(), np.repeat(np.cross(W[S[:, 1]] - W[S[:, 0]], W[S[:, 2]] - W[S[:, 0]]), 3, 0))
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
            got.plates.append((W, S, N))
            rows.append(src[r])
            ns.append(N[S])
        got.source.update(sheet=np.concatenate(rows), normal=np.concatenate(ns))
    if flat.any() or len(folded):
        got.flats = _alone(V, np.concatenate([T[flat[of]], folded]))
    return got
