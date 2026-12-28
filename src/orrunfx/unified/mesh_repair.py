# SPDX-License-Identifier: GPL-3.0-or-later
"""An imported mesh as pieces that have an inside, so its field grows nothing that isn't in the file.

``meshsdf`` signs a distance by the side of the nearest face the point is on. That is only right for a closed piece whose
faces look outward. A model made to be looked at has other pieces too: bolt caps with no bottom, plates that are a single
sheet, pieces with their faces turned in, pieces pushed through each other. Signed as they are they grow stalks and
sheets past their open edges (Arc's cryo pod, 2026-12-27: 472 open bolt caps, 236 pieces inside out).

``repair`` reads each connected piece by what it is, and never moves a face of it:

- closed: a solid. Faces are made to look outward, except round a hollow (a piece wholly inside another one). Pieces that
  may touch are kept in separate groups, each with its own sign, so one piece's buried faces can't open a hole in another.
- open and only a few cells across (a bolt head): closed with a lid, then a solid.
- open: a plate. Its front is the mesh's face and it is ``PLATE_CELLS`` cells of the bake thick behind it.
- closed but flat (a sheet folded on itself): a shell, half as thick to each side, since neither side is its back.

The file isn't changed. ``Repaired.nodes`` is the field program (``sdf_native``) that reads it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import meshsdf
from ..core import native

HALF_CELLS = 1.25  # half a plate's thickness in cells of the bake: at 0.75 and 1.0 both walls fell in one cell and showed as dashes
SINK_CELLS = 1.0  # how far behind its face a plate's middle lies: under HALF_CELLS, so the front is always the face itself
PLATE_CELLS = HALF_CELLS + SINK_CELLS
CAP_CELLS = 8  # an open piece smaller than this gets a lid: it has no room for two plates and a gap between them
FLAT = 1e-4  # a closed piece with less volume than this times its area times its size has no inside
GROUPS = 8  # groups of solids at most (each is one more distance to ask)
GROUPED = 4000  # the largest pieces are told apart by group; smaller ones past this many share the last group


@dataclass
class Repaired:
    """A mesh's pieces: ``solids`` (points, triangles) each with its own sign, ``plates`` (points, triangles, the way out at
    each point) and ``flats`` (points, triangles)."""

    solids: list = field(default_factory=list)
    plates: tuple | None = None
    flats: tuple | None = None
    closed: int = 0  # small caps given a lid
    turned: int = 0  # pieces whose faces looked inward
    sheets: int = 0  # pieces read as plates or shells

    @property
    def thin(self) -> bool:
        """Whether part of it is as thick as the cell being baked."""
        return self.plates is not None or self.flats is not None

    def reach(self, cell: float) -> float:
        """How far it can stick out of the mesh's box."""
        return PLATE_CELLS * cell if self.thin else 0.0

    def nodes(self, out: list, meshes: list, cell: float) -> int:
        """Append this mesh's program nodes to ``out`` and the triangles they read to ``meshes``; the root's index."""

        def add(e: dict) -> int:
            out.append(e)
            return len(out) - 1

        def mesh(V, T) -> int:
            meshes.append((np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.int64)))
            return add({"kind": "mesh", "mesh": len(meshes) - 1, "xf": None})

        def join(kind: str, kids: list) -> int:
            return kids[0] if len(kids) == 1 else add({"kind": kind, "children": kids, "blend": "sharp", "radius": 0.0,
                                                       # an intersect is asked in full: past a margin the core
                                                       # answers with its first child alone, the slab, front and all
                                                       "margin": 1e-5 if kind == "union" else 1e300})

        half = HALF_CELLS * cell
        kids = [mesh(V, T) for V, T in self.solids]
        if self.plates is not None:
            V, T, N = self.plates
            slab = add({"kind": "shell", "child": mesh(V - N * (SINK_CELLS * cell), T), "half": half})
            kids.append(join("intersect", [slab, mesh(V, T)]))  # nothing stands out in front of the face
        if self.flats is not None:
            kids.append(add({"kind": "shell", "child": mesh(*self.flats), "half": half}))
        return join("union", kids)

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

    def arrays(self) -> dict[str, np.ndarray]:
        """Its arrays by name, to save (``load``)."""
        a = {"counts": np.array([len(self.solids), self.closed, self.turned, self.sheets], np.int64)}
        for i, (V, T) in enumerate(self.solids):
            a[f"solid{i}V"], a[f"solid{i}T"] = V, T
        if self.plates is not None:
            a["plateV"], a["plateT"], a["plateN"] = self.plates
        if self.flats is not None:
            a["flatV"], a["flatT"] = self.flats
        return a

    @classmethod
    def load(cls, a: dict[str, np.ndarray]) -> Repaired:
        n, *did = (int(x) for x in a["counts"])
        return cls([(a[f"solid{i}V"], a[f"solid{i}T"]) for i in range(n)],
                   (a["plateV"], a["plateT"], a["plateN"]) if "plateV" in a else None,
                   (a["flatV"], a["flatT"]) if "flatV" in a else None, *did)  # fmt: skip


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


def _agree(T: np.ndarray, side: np.ndarray, up: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Triangles to flip so that faces that share an edge look to the same side: they run along it in opposite directions.
    Most of a sheet keeps the way it has; one that can't agree (a Moebius strip) stays as it is."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(T)
    order = np.argsort(side, kind="stable")
    order = order[cnt[side[order]] == 2].reshape(-1, 2)  # the two sides on each plain edge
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


def _lids(V: np.ndarray, T: np.ndarray, of: np.ndarray, k: int, side: np.ndarray, cnt: np.ndarray, small: float):
    """Points and triangles that close the small caps (bolt heads, rivets, buttons with nothing underneath): pieces under
    ``small`` across with one opening."""
    a, b = T.ravel(), np.roll(T, -1, axis=1).ravel()
    e = np.flatnonzero(cnt[side] == 1)
    X = V[T]
    lo, hi = np.full((k, 3), np.inf), np.full((k, 3), -np.inf)
    np.minimum.at(lo, of, X.min(1))
    np.maximum.at(hi, of, X.max(1))
    p = np.repeat(of, 3)[e]
    e, p = e[((hi - lo).max(1) < small)[p]], p[((hi - lo).max(1) < small)[p]]
    e = e[np.argsort(p, kind="stable")]
    p = np.sort(p)
    mids, tris, n = [], [], len(V)
    by = np.argsort(of, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(of, minlength=k))])
    for i, first, many in zip(*np.unique(p, return_index=True, return_counts=True), strict=True):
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
        wide = float(np.linalg.norm(V[A] - mid, axis=1).max())
        area = float(np.linalg.norm(out))
        if area <= 0:
            continue
        deep = np.abs((V[np.unique(T[by[start[i]:start[i + 1]]])] - mid) @ (out / area)).max()
        if deep < 0.02 * wide:  # flat: a lid would lie on it
            continue
        mids.append(mid)
        tris.append(np.stack([B, A, np.full(many, n)], 1))
        n += 1
    return mids, tris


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
    out[order[GROUPED:]] = np.max(out)
    return out


def repair(points: np.ndarray, tris: np.ndarray, cell: float = 0.0) -> Repaired:
    """The mesh's pieces as solids, plates and flats (module docstring). ``cell``: the size of the bake's cells."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V, T = meshsdf.weld(points, tris)
    if not len(T):
        return Repaired()
    n = len(V)
    side, up, cnt = _edges(T, n)
    a, b = T.ravel(), np.roll(T, -1, axis=1).ravel()
    _, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), (n, n)), directed=False)
    _, of = np.unique(lab[T[:, 0]], return_inverse=True)
    k = int(np.max(of)) + 1
    flip = _agree(T, side, up, cnt)
    T = np.where(flip[:, None], T[:, ::-1], T)

    mids, lids = _lids(V, T, of, k, side, cnt, CAP_CELLS * cell)
    if lids:
        V = np.concatenate([V, mids])
        of = np.concatenate([of, *[np.full(len(x), of[np.flatnonzero((T == x[0, 0]).any(1))[0]]) for x in lids]])
        T = np.concatenate([T, *lids])
        side, _, cnt = _edges(T, len(V))
    opened = np.zeros(k, bool)
    opened[np.repeat(of, 3)[cnt[side] == 1]] = True
    X = V[T]
    lo, hi = np.full((k, 3), np.inf), np.full((k, 3), -np.inf)
    np.minimum.at(lo, of, X.min(1))
    np.maximum.at(hi, of, X.max(1))
    Y = X - (0.5 * (lo + hi))[of][:, None]
    face = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    vol = np.bincount(of, np.einsum("ij,ij->i", Y[:, 0], np.cross(Y[:, 1], Y[:, 2])), k) / 6
    area = np.bincount(of, np.linalg.norm(face, axis=1), k) / 2
    size = (hi - lo).max(1)
    flat = ~opened & (np.abs(vol) <= FLAT * area * size)
    solid = ~opened & ~flat

    # a piece that looks inward is a hollow when it lies wholly inside one that looks outward; else it is inside out
    inward = np.flatnonzero(solid & (vol < 0))
    outer = np.flatnonzero(solid & (vol > 0))
    owner = np.arange(k)
    by = np.argsort(of, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(of, minlength=k))])
    mine = lambda i: T[by[start[i]:start[i + 1]]]  # noqa: E731
    asked: dict[int, Callable] = {}
    for i in inward:
        for o in outer[((lo[outer] < lo[i]) & (hi[outer] > hi[i])).all(1)]:
            if o not in asked:
                asked[o] = meshsdf.distance(*_alone(V, mine(o)))[0]
            if (asked[o](V[np.unique(mine(i))]) < 0).all():
                owner[i] = o
                break
    turn = np.zeros(k, bool)
    turn[inward] = owner[inward] == inward
    T = np.where(turn[of][:, None], T[:, ::-1], T)

    got = Repaired(closed=len(lids), turned=int(turn.sum()), sheets=int((opened | flat).sum()))
    if solid.any():
        s = np.flatnonzero(solid & (owner == np.arange(k)))
        pad = 1e-3 * float((hi.max(0) - lo.min(0)).max())
        g = np.full(k, -1)
        g[s] = _groups(lo[s] - pad, hi[s] + pad, size[s])
        g = g[owner]  # a hollow goes with the piece it is in
        g[~solid] = -1
        got.solids = [_alone(V, T[g[of] == c]) for c in range(int(g.max()) + 1) if (g[of] == c).any()]
    if opened.any():
        W, S = _alone(V, T[opened[of]])
        N = np.zeros_like(W)
        f = np.cross(W[S[:, 1]] - W[S[:, 0]], W[S[:, 2]] - W[S[:, 0]])
        np.add.at(N, S.ravel(), np.repeat(f, 3, 0))
        got.plates = (W, S, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30))
    if flat.any():
        got.flats = _alone(V, T[flat[of]])
    return got
