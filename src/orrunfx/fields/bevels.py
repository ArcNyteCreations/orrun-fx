# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat bevels on every edge of a field at once (Fillet Edges: chamfer, chamfer_inside).

The edges are found on the field itself (``filters.creases``) and joined into runs. Each run stores the flat cut
along it as distances to the bevel's own plane, which a grid holds exactly, and the cut is a sharp max (outside edges)
or min (inside corners) with the untouched field. So the faces stay as they are and both rims of the bevel are exact
creases, never a corner smeared over a grid cell. Runs that meet, as at a box's corner, go to different stores, which
keeps the mitre between two bevels sharp as well.
"""

from __future__ import annotations

import numpy as np

from .filters import _CREASE, _normals, creases, grid

MAX_STORES = 8  # runs that share a tile need stores of their own; past this many they share (soft mitres)
FADE = 4.0  # the deepest a cut is stored, in bevel widths (a right angle needs 2.42)


class _Flipped:
    """The field inside out: its outside edges are the inside corners of the field."""

    def __init__(self, f):
        self.f = f

    def distance(self, p: np.ndarray) -> np.ndarray:
        return -self.f.distance(p)


def edge_runs(f, near: np.ndarray, cell: float) -> list[dict]:
    """The outside edges of ``f`` near the points ``near``, as runs of points along one edge: ``x`` on the edge, ``t``
    along it, ``n0`` and ``n1`` the normals of its two faces, and ``ends`` [(point, direction out), ...]."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    _, _, x, t, n0, n1, outside = creases(f, 0.0, near, cell)
    x, t, n0, n1 = x[outside], t[outside], n0[outside], n1[outside]
    if not len(x):
        return []
    _, one = np.unique(np.floor(x / (0.5 * cell)).astype(np.int64), axis=0, return_index=True)
    # two edges can pass one spot (a corner): keep a point of each
    tree = cKDTree(x)
    keep = np.zeros(len(x), bool)
    keep[one] = True
    for i in np.flatnonzero(~keep):
        by = [j for j in tree.query_ball_point(x[i], 0.6 * cell) if keep[j]]
        if not by or max(_alike(n0[i], n1[i], n0[by], n1[by])) < 2 * _CREASE:
            keep[i] = True
    x, t, n0, n1 = x[keep], t[keep], n0[keep], n1[keep]
    tree = cKDTree(x)
    a, b = tree.query_pairs(1.9 * cell, output_type="ndarray").T
    same = (_alike(n0[a], n1[a], n0[b], n1[b]) > 2 * _CREASE) & (np.abs((t[a] * t[b]).sum(1)) > _CREASE)
    v = x[b] - x[a]
    size = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
    same &= (np.abs((v * t[a]).sum(1)) > 0.9 * size) | (size < 0.05 * cell)  # one after the other, not side by side
    a, b = a[same], b[same]
    n, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(x), len(x))), directed=False)
    runs = []
    for i in range(n):
        at = label == i
        run = {"x": x[at], "t": t[at], "n0": n0[at], "n1": n1[at]}
        run["ends"] = _ends(f, run, cell)
        if run["ends"]:  # a corner point where three faces meet can pass for an edge between a mix of them
            at = np.array([e[0] for e in run["ends"]])
            if np.ptp(at, axis=0).max() < 0.5 * cell:
                continue
        runs.append(run)
    return runs


def _alike(a0, a1, b0, b1):
    """How alike two pairs of face normals are, whichever way round: 2 for the same edge."""
    return np.maximum((a0 * b0).sum(-1) + (a1 * b1).sum(-1), (a0 * b1).sum(-1) + (a1 * b0).sum(-1))


def _ends(f, run: dict, cell: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where a run stops, found on the field: (point, direction pointing out of the run). A closed rim has none."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    x, t = run["x"], run["t"]
    near = cKDTree(x).query_ball_point(x, 1.9 * cell)
    out = []
    for i, by in enumerate(near):
        along = (x[by] - x[i]) @ t[i]
        for s in (1.0, -1.0):
            if (s * along > 0.02 * cell).any():
                continue
            d, h = s * t[i], 0.004 * cell
            to0 = run["n0"][i] - run["n1"][i]
            to0 = to0 / np.linalg.norm(to0)

            def holds(u, i=i, d=d, h=h, to0=to0):
                q = x[i] + u * d
                got = _normals(f, np.stack([q + h * to0, q - h * to0]), 0.2 * h)
                return abs(float(f.distance(q[None])[0])) < 0.2 * h and got[0] @ run["n0"][i] > 0.99 \
                    and got[1] @ run["n1"][i] > 0.99

            lo, hi = 0.0, 0.0
            while hi < 3 * cell and holds(hi + 0.25 * cell):
                hi += 0.25 * cell
            lo, hi = hi, hi + 0.25 * cell
            for _ in range(18):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if holds(m) else (lo, m)
            out.append((x[i] + lo * d, d))
    return out


def _cut(run: dict, tree, width: float, slack: float, q: np.ndarray) -> tuple:
    """The distance to the flat cut along a run at ``q``: positive in the sliver the bevel takes away. It stops
    ``slack`` past the faces, so nothing else of the part is touched. Also the distance to the two faces alone."""
    if _alike(run["n0"], run["n1"], run["n0"][0], run["n1"][0]).min() > 2 - 1e-10:
        i = np.zeros(1, np.int64)  # a straight edge: any of its points tells the same
    else:
        i = tree.query(q, workers=-1)[1]
    n0, n1, v = run["n0"][i], run["n1"][i], q - run["x"][i]
    v = v - (v * run["t"][i]).sum(1)[:, None] * run["t"][i]
    m = n0 + n1
    m /= np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]
    half = 0.5 * np.linalg.norm(n0 - n1, axis=1)  # the sine of half the turn: ``width`` is measured along each face
    d = (v * m).sum(1) + width * half
    f = np.maximum((v * n0).sum(1), (v * n1).sum(1))  # the two faces, without the cut
    deep = _deep(run, width)
    if deep >= FADE * width:  # a shallow edge: past here the cut sinks below the faces with no step
        d = d - np.maximum(-(v * m).sum(1) - 0.75 * deep, 0.0) * 1.2 * half
    return np.minimum(d, slack - f), f


def _deep(run: dict, width: float) -> float:
    """How far from the edge, into the part, the cut is still nearer than both faces: an offset or a shell made
    after the bevel reads the field that far in."""
    half = float(np.max(0.5 * np.linalg.norm(run["n0"] + run["n1"], axis=1)))  # the cosine of half the turn
    return width * min(np.sqrt((1.0 + half) / max(1.0 - half, 1e-9)), FADE)


def _stops(f, run: dict, cell: float, slack: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The planes (point, normal the bevel is kept on) at a run's ends: the wall an edge runs into, or a little past an
    end in the open, where there is nothing to cut."""
    out = []
    for k, (at, way) in enumerate(run["ends"]):
        if k in run["mitres"]:
            out.append((at, run["mitres"][k][0]))
            continue
        if f.distance((at + 0.05 * cell * way)[None])[0] > 0.01 * cell:
            out.append((at + slack * way, -way))
            continue
        i = int(np.argmin(np.linalg.norm(run["x"] - at, axis=1)))
        m = run["n0"][i] + run["n1"][i]
        q = at + 0.1 * cell * m / np.linalg.norm(m)  # beside the wall, out of both faces
        n = _normals(f, q[None], 0.01 * cell)[0]
        out.append((at, n if n @ way < -0.3 else -way))
    return out


def _mitres(runs: list[dict], cell: float) -> None:
    """Where two edges meet at a corner that turns into the part, as round a pocket's mouth, each bevel goes on past its
    end up to the plane halfway between them. Puts the plane's normal (kept on the run's side) and how far a bevel
    one wide reaches past the end, in ``run["mitres"]`` by the end's number."""
    for r in runs:
        r["mitres"] = {}
    ends = [(r, i, *e, int(np.argmin(np.linalg.norm(r["x"] - e[0], axis=1)))) for r in runs for i, e in enumerate(r["ends"])]
    for k, (r, i, at, way, x) in enumerate(ends):
        for s, _, at2, way2, x2 in ends[k + 1:] + ends[:k]:
            if s is r or np.linalg.norm(at - at2) > 0.6 * cell:
                continue
            for mine, o in ((r["n0"][x], r["n1"][x]), (r["n1"][x], r["n0"][x])):
                if max(mine @ s["n0"][x2], mine @ s["n1"][x2]) < _CREASE or -way2 @ o < 0.05:
                    continue  # no face in common, or a corner that sticks out: there both cuts simply go on
                n = way2 - way
                half = 0.5 * np.linalg.norm(n)  # the sine of half the corner's angle
                r["mitres"][i] = (n / (2 * half), 1.0 / max(half, 0.25))


def _surface_runs(f, cell: float, inside: bool = False) -> list[dict]:
    """The outside edges of the whole part, or its inside corners."""
    i0, d = grid(f, cell, 4 * cell)
    near = np.argwhere(np.abs(d) < cell)
    return edge_runs(_Flipped(f) if inside else f, (near + i0) * cell, cell) if len(near) else []


def turn_of(run: dict) -> float:
    """Degrees the surface turns at an edge (90 at a box's)."""
    return float(np.degrees(np.median(np.arccos(np.clip((run["n0"] * run["n1"]).sum(1), -1.0, 1.0)))))


def corner_cuts(f, cell: float, width: float, angle: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where three or more outside edges meet: the flat cut across that corner, ``width`` along each edge, as (point of the
    corner, the plane as normal and offset). The edges themselves stay sharp."""
    ends = []  # (corner, along the edge away from it), read a little way off: at the corner itself three faces mix
    for r in _surface_runs(f, cell):
        for at, way in r["ends"] if turn_of(r) > angle else ():
            i = int(np.argmin(np.abs(np.linalg.norm(r["x"] - at, axis=1) - 2.0 * cell)))
            ends.append((at, -r["t"][i] * np.sign(r["t"][i] @ way)))
    out, left = [], list(range(len(ends)))
    while left:
        at = ends[left[0]][0]
        mine = [i for i in left if np.linalg.norm(ends[i][0] - at) < 0.6 * cell]
        left = [i for i in left if i not in mine]
        ways = []
        for i in mine:
            if all(ends[i][1] @ w < 0.99 for w in ways):
                ways.append(ends[i][1])
        if len(ways) < 3:
            continue
        x, w = np.mean([ends[i][0] for i in mine], 0), np.array(ways)
        n = -np.linalg.lstsq(w, np.ones(len(w)), rcond=None)[0]  # the plane through the point ``width`` along each edge
        n /= np.linalg.norm(n)
        out.append((x, np.array([*n, float(np.mean((x + width * w) @ n))])))
    return out


def chamfered(f, inside: bool, cell: float, width: float, angle: float = 0.0) -> tuple[list, str]:
    """Flat bevels ``width`` wide along each face on every outside edge (``inside``: every inside corner) that turns by more
    than ``angle`` degrees: (stores, op). Join each store with the field by ``op``, one after the other."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]
    from .core.band import SPAN, TILE, BandStore

    g = _Flipped(f) if inside else f
    op = "min" if inside else "max"
    if width <= 0:
        return [], op
    runs = [r for r in _surface_runs(f, cell, inside) if turn_of(r) > angle]
    # edges that run the same way rarely meet: taken together they fill the fewest stores (three for a box)
    runs.sort(key=lambda r: (int(np.argmax(np.abs(r["t"]).mean(0))), -len(r["x"])))
    _mitres(runs, cell)
    fine = max(0.5 * cell, width / 8)  # a bevel is flat across: a wide one needs no finer grid
    size = SPAN * fine
    loc = np.stack(np.meshgrid(*[np.arange(TILE)] * 3, indexing="ij"), -1).reshape(-1, 3)
    stores: list = []
    held: list[set] = []
    for run in runs:
        x = run["x"]
        tree = cKDTree(x)
        far = max([1.02 * _deep(run, width), *(1.1 * m[1] * width for m in run["mitres"].values())]) + 2 * fine
        lo, hi = (np.floor(v / size).astype(np.int64) for v in (x.min(0) - far, x.max(0) + far))
        t = np.stack(np.meshgrid(*[np.arange(lo[a], hi[a] + 1) for a in range(3)], indexing="ij"), -1).reshape(-1, 3)
        t = t[tree.query((t.astype(np.float64) + 0.5) * size, distance_upper_bound=far + 0.87 * size, workers=-1)[0]
              < np.inf]
        # most of those hold nothing nearer than the faces: one look at each tile's middle tells (3 is above the
        # steepest the two can part)
        d, f_ = _cut(run, tree, width, 2 * fine, (t + 0.5) * size)
        t = t[(d > np.minimum(f_, -2 * fine) - 3 * 0.87 * size)]
        if not len(t):
            continue
        v = ((t[:, None] * SPAN + loc[None]).reshape(-1, 3)) * fine
        vals, faces = (a.reshape(len(t), -1) for a in _cut(run, tree, width, 2 * fine, v))
        some = (vals > faces).any(1) | (vals.max(1) > -2 * fine)
        t, vals, v = t[some], vals[some], v.reshape(len(t), -1, 3)[some]
        stop = np.full(vals.shape, np.inf)
        for at, n in _stops(g, run, cell, 2 * fine):
            by = np.linalg.norm(v - at, axis=-1) < 5 * width + 2 * size
            stop = np.where(by.any(1)[:, None], np.minimum(stop, (v - at) @ n), stop)
        keys = {(int(k[0]), int(k[1]), int(k[2])) for k in t}
        at = next((i for i, h in enumerate(held) if not h & keys), None)
        if at is None and len(stores) < MAX_STORES:
            stores.append(BandStore(fine))
            held.append(set())
            at = len(stores) - 1
        at = len(stores) - 1 if at is None else at
        st = stores[at]
        for k, b, e in zip(t, vals, stop, strict=True):
            key = (int(k[0]), int(k[1]), int(k[2]))
            if key in held[at]:  # out of stores: this run's own end is folded in, then the two share
                b = np.maximum(np.minimum(b, e).reshape(TILE, TILE, TILE), (-1.0 if inside else 1.0) * st.tiles[key])
            elif np.isfinite(e).all():
                if st.ends is None:
                    st.ends = BandStore(fine)
                st.ends.set_vertices(key, (-e if inside else e).reshape(TILE, TILE, TILE))
            st.set_vertices(key, (-b if inside else b).reshape(TILE, TILE, TILE))
        held[at] |= keys
    return stores, op


__all__ = ["chamfered", "corner_cuts", "edge_runs"]
