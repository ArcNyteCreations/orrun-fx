"""Layer order for garments: inner layers first, each outer one starting clear of what is under it.

Marvelous Designer lets a pattern be put on a layer: 0 next to the body, higher numbers outside. Here a
garment has a ``layer`` (and a panel may override it). Before a simulation starts, every vertex of a
higher layer that its placement left inside, or too close to, a lower layer is pushed out along the
direction away from the body, until it is ``gap`` clear of the highest lower layer at that spot. The
push is spread over the vertex's neighbours, fading out, so the cloth moves as a sheet and does not
spike. The solver then keeps the order: ZOZO's contact never lets cloth pass through cloth.

"Away from the body" is measured from the nearest point on the obstacles (a character's collision
mesh, collider boxes). With none, from the vertical axis through the garments' middle. A lower layer
counts at a vertex where it covers the same spot of the body from the same side: its own nearest body
point is close and its direction from the body agrees.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

LAYER_CLEARANCE = 4.0e-3  # clearance between a layer and the one under it at the start [m]
SAME_SIDE = 0.7  # cosine: a lower layer counts where its direction from the body is this close to ours
BAND = 0.2  # a piece no taller than this that goes all round the body is a belt or sash [m]
BESIDE = 0.08  # cloth further out than this from where a belt starts hangs beside it [m]
OUT_STEP, MOST_STEPS = 0.006, 40  # over cloth that is draped already: how far a piece moves out where it still cuts through, and how often [m]
SPREAD_DISTANCE = 0.06  # a push fades out over this much cloth around it [m]


def closest_on_triangles(p: np.ndarray, points: np.ndarray, tris: np.ndarray, k: int = 24) -> np.ndarray:
    """Nearest point on a triangle mesh for each of ``p`` (checked against the triangles nearest each)."""
    p = np.asarray(p, float).reshape(-1, 3)
    a, b, c = (points[tris[:, i]] for i in range(3))
    centre = (a + b + c) / 3.0
    k = min(k, len(tris))
    _, cand = cKDTree(centre).query(p, k=k)
    cand = np.asarray(cand).reshape(len(p), k)
    q = np.repeat(p, k, axis=0)
    best = _closest_point_triangle(q, a[cand.ravel()], b[cand.ravel()], c[cand.ravel()]).reshape(len(p), k, 3)
    d = np.linalg.norm(best - p[:, None, :], axis=2)
    return best[np.arange(len(p)), np.argmin(d, axis=1)]


def _closest_point_triangle(p, a, b, c) -> np.ndarray:
    """Vectorised closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v[:, None] + ac * w[:, None]  # inside the face
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    on_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(on_bc[:, None], b + (c - b) * np.nan_to_num(t_bc)[:, None], out)
    out = np.where(on_ac[:, None], a + ac * np.nan_to_num(t_ac)[:, None], out)
    out = np.where(on_ab[:, None], a + ab * np.nan_to_num(t_ab)[:, None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return out


def _anchors(x: np.ndarray, obstacles: Sequence[tuple[np.ndarray, np.ndarray]], axis: np.ndarray) -> np.ndarray:
    """The point each of ``x`` is measured out from: the nearest obstacle point, or the axis."""
    if not obstacles:
        return np.column_stack([np.full(len(x), axis[0]), np.full(len(x), axis[1]), x[:, 2]])
    best, dist = None, None
    for pts, tris in obstacles:
        q = closest_on_triangles(x, np.asarray(pts, float), np.asarray(tris, np.int64))
        d = np.linalg.norm(q - x, axis=1)
        if best is None:
            best, dist = q, d
        else:
            closer = d < dist
            best[closer], dist[closer] = q[closer], d[closer]
    return best


def _neighbours(triangles: np.ndarray, n: int) -> sparse.csr_matrix:
    """Row-normalised vertex adjacency (each row averages a vertex's neighbours)."""
    t = np.asarray(triangles, np.int64)
    i = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
    j = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
    a = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(deg, 1.0)) @ a


def stack_layers(
    sheets: Sequence[dict],
    obstacles: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    clearance: float = LAYER_CLEARANCE,
) -> dict[str, float]:
    """Push higher layers out until each starts clear of the layers under it. Changes positions in place.

    ``sheets``: one dict per garment with ``name``, ``positions`` (N, 3), ``triangles`` (M, 3),
    ``layers`` (N,) the layer of each vertex, ``resolution`` (edge length) and ``offset`` (its contact
    offset), and ``worn`` true for one that lies as it was draped: it counts for those over it and stays put. ``obstacles``: (points, triangles) of the bodies the garments are worn on.
    Returns the largest push given to each garment [m].
    """
    moved = {s["name"]: 0.0 for s in sheets}
    if len({int(v) for s in sheets for v in np.unique(s["layers"])}) < 2:
        return moved
    allx = np.concatenate([np.asarray(s["positions"], float) for s in sheets])
    axis = allx.mean(axis=0)
    info = []
    for s in sheets:
        x = np.asarray(s["positions"], float)
        info.append({"nb": _neighbours(s["triangles"], len(x)), "layers": np.asarray(s["layers"], int)})
    levels = sorted({int(v) for s in sheets for v in np.unique(s["layers"])})
    for lv in levels[1:]:
        # everything under this layer, where it is now (lower layers were settled first)
        lower_x, lower_h, lower_off = [], [], []
        for s, inf in zip(sheets, info, strict=True):
            sel = inf["layers"] < lv
            if np.any(sel):
                lower_x.append(np.asarray(s["positions"], float)[sel])
                lower_off.append(np.full(int(sel.sum()), float(s["offset"])))
                lower_h.append(np.full(int(sel.sum()), float(s["resolution"])))
        if not lower_x:
            continue
        lx = np.concatenate(lower_x)
        lb = _anchors(lx, obstacles, axis)
        ld = np.linalg.norm(lx - lb, axis=1)
        ln = (lx - lb) / np.maximum(ld, 1e-12)[:, None]
        loff = np.concatenate(lower_off)
        tree = cKDTree(lb)
        reach = 1.5 * max(np.concatenate(lower_h).max(), max(float(s["resolution"]) for s in sheets))
        for s, inf in zip(sheets, info, strict=True):
            sel = np.flatnonzero(inf["layers"] == lv)
            if not len(sel) or s.get("worn"):
                continue
            x = np.asarray(s["positions"], float)
            b = _anchors(x[sel], obstacles, axis)
            d = np.linalg.norm(x[sel] - b, axis=1)
            n = (x[sel] - b) / np.maximum(d, 1e-12)[:, None]
            need = np.zeros(len(x))
            gap = clearance + float(s["offset"])
            for k, near in enumerate(tree.query_ball_point(b, reach)):
                if not near:
                    continue
                near = np.asarray(near)
                same = near[ln[near] @ n[k] > SAME_SIDE]
                if not len(same):
                    continue
                top = float(np.max(ld[same] + loff[same]))
                need[sel[k]] = max(top + gap - d[k], 0.0)
            if not np.any(need > 0):
                continue
            # spread the push over the sheet within this layer, fading to 5% over SPREAD_DISTANCE
            rings = max(int(np.ceil(SPREAD_DISTANCE / float(s["resolution"]))), 1)
            keep = 0.05 ** (1.0 / rings)
            push = need.copy()
            mask = inf["layers"] == lv
            for _ in range(rings):
                push = np.where(mask, np.maximum(need, keep * (inf["nb"] @ push)), 0.0)
            push[push < 0.05 * need.max()] = 0.0
            idx = np.flatnonzero(push > 0)
            bi = _anchors(x[idx], obstacles, axis)
            di = np.linalg.norm(x[idx] - bi, axis=1)
            ni = (x[idx] - bi) / np.maximum(di, 1e-12)[:, None]
            x[idx] += ni * push[idx][:, None]
            s["positions"][...] = x
            moved[s["name"]] = max(moved[s["name"]], float(push.max()))
    return moved


def _round(tris: np.ndarray, x: np.ndarray, close) -> np.ndarray:
    """Of the triangles at a belt's height, those of the parts that lie under it: of each part that hangs together there, more than half has to be
    ``close``. A sleeve hangs beside a belt, even where its folds touch it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(tris):
        return tris
    ids, t = np.unique(tris, return_inverse=True)
    t = t.reshape(-1, 3)
    part = connected_components(coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(len(ids), len(ids))), directed=False)[1]
    share = np.bincount(part, close(x[ids])) / np.bincount(part)
    return tris[share[part[t[:, 0]]] > 0.5]


def _wrap(sheet: dict, worn: Sequence[dict]) -> float:
    """Widen a belt or sash that lies round the body until it goes round the folds under it, as if pulled tight over them. The same step out
    for all of it in one direction, so it stays a flat band. Returns the widest step [m]."""
    from scipy.spatial import ConvexHull

    x = np.asarray(sheet["positions"], float)
    low, high = x[:, 2].min() - 0.02, x[:, 2].max() + 0.02
    mid = 0.5 * (x[:, :2].min(axis=0) + x[:, :2].max(axis=0))
    turn = np.linspace(-np.pi, np.pi, 361)

    def polar(p):
        return np.arctan2(p[:, 1] - mid[1], p[:, 0] - mid[0]), np.linalg.norm(p[:, :2] - mid, axis=1)

    angle, far = polar(x)
    near = np.array([far[np.abs((angle - t + np.pi) % (2 * np.pi) - np.pi) < 0.2].min(initial=np.inf) for t in turn])  # its inner side
    if high - low > BAND or not np.isfinite(near).all():
        return 0.0
    under = []
    for w in worn:
        p, t = np.asarray(w["positions"], float), np.asarray(w["triangles"], int)
        t = _round(t[((p[t][:, :, 2] > low) & (p[t][:, :, 2] < high)).any(axis=1)], p, lambda q: polar(q)[1] < np.interp(polar(q)[0], turn, near) + BESIDE)
        p = p[np.unique(t)] if len(t) else p[:0]
        t = np.searchsorted(np.unique(t), t)
        under += [p, p[t].mean(axis=1), 0.5 * (p[t[:, 0]] + p[t[:, 1]]), 0.5 * (p[t[:, 1]] + p[t[:, 2]]), 0.5 * (p[t[:, 2]] + p[t[:, 0]])]
    u = np.concatenate(under)
    u = u[(u[:, 2] > low) & (u[:, 2] < high)]
    if len(u) < 3:
        return 0.0
    corners = u[ConvexHull(u[:, :2]).vertices, :2]
    ring = np.stack([corners, np.roll(corners, -1, axis=0)], 1)
    ray = np.column_stack([np.cos(turn), np.sin(turn)])
    along = ring[:, 1] - ring[:, 0]
    across = np.column_stack([along[:, 1], -along[:, 0]])  # the hull's sides face out; a ray from inside leaves by the nearest of them
    speed = ray @ across.T
    reach = ((ring[:, 0] - mid) * across).sum(1)[None] / np.where(speed > 1e-12, speed, np.nan)
    step = np.maximum(np.nanmin(reach, axis=1) + 1.5 * LAYER_CLEARANCE + float(sheet["offset"]) - near, 0.0)
    step = np.interp(angle, turn, step)
    x[:, :2] += step[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    sheet["positions"][...] = x
    return float(step.max())


def _girded(sheet: dict, worn: Sequence[dict]) -> float:
    """``_wrap``, laid lower where a sleeve hangs in the way at the hip: a belt is put on under the sleeves, not round them."""
    from ..solvers.skin_folds import folded_over

    cut = np.array(sheet["positions"], float)
    step = _wrap(sheet, worn)
    if np.ptp(cut[:, 2]) + 0.04 > BAND or not np.ptp(np.unwrap(np.sort(np.arctan2(*(cut[:, 1::-1] - cut[:, :2].mean(axis=0)).T)))) > 5.8:
        return step  # no belt: it is laid out as it was cut
    first = np.array(sheet["positions"], float)
    sheets = [sheet, *worn]
    at = np.cumsum([0, *(len(s["positions"]) for s in sheets)])
    tris = np.concatenate([np.asarray(s["triangles"], np.int64) + n for s, n in zip(sheets, at, strict=False)])
    new = np.arange(at[-1]) < len(cut)
    best: tuple[float, float, np.ndarray] | None = None
    for down in np.arange(0.0, LOWER + 1e-9, 0.02):
        if down:
            sheet["positions"][...] = cut - (0.0, 0.0, down)
            step = _wrap(sheet, worn)
        if best is not None and step + 0.3 * down >= best[0]:
            continue
        if not folded_over(np.concatenate([s["positions"] for s in sheets]), tris, new).any() and not _too_close(sheets, at).any():
            best = (step + 0.3 * down, max(step, float(down)), np.array(sheet["positions"], float))  # the tightest: wide enough to go round the arm too is no belt
    if best is not None:
        sheet["positions"][...] = best[2]
        return best[1]
    sheet["positions"][...] = first
    return float(np.linalg.norm(first - cut, axis=1).max())


LOWER = 0.14  # how much lower than cut a belt is laid at most, to pass under what hangs beside it [m]
CLOSE = 1.5e-3  # solvers keep two sheets a millimetre apart, and start from nothing closer [m]


def _too_close(sheets: Sequence[dict], at: np.ndarray) -> np.ndarray:
    """Which points (of all sheets, ``at``: where each begins) of what is put on now lie closer to what is worn than the solver can start from."""
    from scipy.spatial import KDTree

    close = np.zeros(at[-1], bool)
    for s, a in zip(sheets, at, strict=False):
        if s.get("worn"):
            continue
        x, t = np.asarray(s["positions"], float), np.asarray(s["triangles"], np.int64)
        for under in (k for k in sheets if k.get("worn")):
            y, u = np.asarray(under["positions"], float), np.asarray(under["triangles"], np.int64)
            need = float(s["offset"]) + float(under["offset"]) + CLOSE
            for (p, q, tq), mine in (((x, y, u), True), ((y, x, t), False)):  # points against triangles
                size = float(np.linalg.norm(q[tq] - q[tq].mean(1, keepdims=True), axis=2).max())
                some = np.flatnonzero(KDTree(q).query(p, distance_upper_bound=2.0 * size + need)[0] < np.inf)
                if not len(some):
                    continue
                on = closest_on_triangles(p[some], q, tq)
                bad = np.linalg.norm(p[some] - on, axis=1) < need
                if mine:
                    close[a + some[bad]] = True
                elif bad.any():
                    close[a + KDTree(x).query(on[bad], k=3)[1].ravel()] = True
            e, f = (np.unique(np.sort(np.concatenate([k[:, [0, 1]], k[:, [1, 2]], k[:, [2, 0]]]), axis=1), axis=0) for k in (t, u))
            half, half_f = (0.5 * np.linalg.norm(p[k[:, 0]] - p[k[:, 1]], axis=1) for p, k in ((x, e), (y, f)))  # and edges against edges
            near = KDTree(y[f].mean(1)).query_ball_point(x[e].mean(1), half + half_f.max(initial=0.0) + need)
            i, j = np.repeat(np.arange(len(e)), [len(k) for k in near]), np.concatenate([np.zeros(0, int), *(np.asarray(k, int) for k in near)])
            c, d, g, h = x[e[i, 0]], x[e[i, 1]], y[f[j, 0]], y[f[j, 1]]
            w = _between(c, d, g, h)
            bad = np.linalg.norm(c + w[:, :1] * (d - c) - g - w[:, 1:] * (h - g), axis=1) < need
            close[a + e[i[bad]].ravel()] = True
    return close


def _between(p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """How far along edges ``p``-``q`` and ``r``-``s`` their nearest points lie: (K, 2), 0 to 1."""
    u, v, w = q - p, s - r, p - r
    a, b, c, d, e = ((m * n).sum(1) for m, n in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    det = a * c - b * b
    at = np.clip(np.where(det > 1e-14, (b * e - c * d) / np.maximum(det, 1e-14), 0.0), 0.0, 1.0)
    to = np.clip((b * at + e) / np.maximum(c, 1e-18), 0.0, 1.0)
    return np.column_stack([np.clip((b * to - d) / np.maximum(a, 1e-18), 0.0, 1.0), to])


def _near_itself(x: np.ndarray, tris: np.ndarray, need: float) -> tuple[np.ndarray, np.ndarray]:
    """Where a sheet comes within ``need`` of itself, points over triangles and edges over edges: the four points of
    each pair (K, 4) and their weights, the first side's adding up to 1 and the other's to -1."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    size = float(np.linalg.norm(x[tris] - x[tris].mean(1, keepdims=True), axis=2).max(initial=0.0))
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    mid, half = 0.5 * (x[e[:, 0]] + x[e[:, 1]]), 0.5 * np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    pairs = cKDTree(mid).query_pairs(2.0 * half.max(initial=0.0) + need, output_type="ndarray")
    i, j = pairs[np.linalg.norm(mid[pairs[:, 0]] - mid[pairs[:, 1]], axis=1) < half[pairs].sum(1) + need].T
    keep = (e[i][:, :, None] != e[j][:, None, :]).all((1, 2))
    i, j = i[keep], j[keep]
    f = _between(x[e[i, 0]], x[e[i, 1]], x[e[j, 0]], x[e[j, 1]])
    four, w = np.column_stack([e[i], e[j]]), np.column_stack([1 - f[:, 0], f[:, 0], f[:, 1] - 1, -f[:, 1]])
    spots = np.unique(tris)
    pairs = [np.column_stack([np.repeat(k, len(n)), n]) for k, n in zip(spots, cKDTree(x[tris].mean(1)).query_ball_point(x[spots], size + need), strict=True) if len(n)]
    k, t = np.concatenate([np.zeros((0, 2), int), *pairs]).T.astype(int)
    keep = (tris[t] != k[:, None]).all(1)
    k, t = k[keep], t[keep]
    a, u, v = x[tris[t, 0]], x[tris[t, 1]] - x[tris[t, 0]], x[tris[t, 2]] - x[tris[t, 0]]
    d = x[k] - a
    uu, uv, vv, du, dv = ((m * n).sum(1) for m, n in ((u, u), (u, v), (v, v), (d, u), (d, v)))
    det = np.maximum(uu * vv - uv * uv, 1e-18)
    b, c = (vv * du - uv * dv) / det, (uu * dv - uv * du) / det
    inside = (b >= 0) & (c >= 0) & (b + c <= 1)  # over a side or a corner, the edges say so already
    k, t, b, c = k[inside], t[inside], b[inside], c[inside]
    four = np.concatenate([four, np.column_stack([k, tris[t]])])
    w = np.concatenate([w, np.column_stack([np.ones(len(k)), b + c - 1, -b, -c])])
    close = np.linalg.norm((x[four] * w[:, :, None]).sum(1), axis=1) < need
    return four[close], w[close]


def _part(sheet: dict) -> bool:
    """Move the cloth of one garment apart where it lies closer together than it is thick: an armpit's two sides, both pushed out, a sleeve
    pushed into folds or up the arm. Cut finer than that, it can't lie further apart than in its pattern (``rest``). Whether there was any."""
    if not sheet["offset"]:
        return False
    x, need = np.array(sheet["positions"], float), 2.0 * float(sheet["offset"]) + CLOSE
    four, w = _near_itself(x, np.asarray(sheet["triangles"], np.int64), need)
    along = (x[four] * w[:, :, None]).sum(1)
    d, want = np.linalg.norm(along, axis=1), np.full(len(four), need)
    if (rest := sheet.get("rest")) is not None:
        want = np.minimum(want, 0.99 * np.linalg.norm((np.asarray(rest, float)[four] * w[:, :, None]).sum(1), axis=1))
    keep = d < want - 1e-5
    if not keep.any():
        return False
    four, w, along, by = four[keep], w[keep], along[keep], (want - d)[keep]
    move = (1.05 * by / (w * w).sum(1) / np.maximum(d[keep], 1e-12))[:, None] * along
    step, count = np.zeros_like(x), np.zeros(len(x))
    np.add.at(step, four, w[:, :, None] * move[:, None])
    np.add.at(count, four, (w != 0).astype(float))
    sheet["positions"][...] = x + step / np.maximum(count, 1.0)[:, None]
    return True


def lay_over(sheets: Sequence[dict], obstacles: Sequence[tuple[np.ndarray, np.ndarray]] = ()) -> dict[str, float]:
    """:func:`stack_layers`, with more room until nothing new goes through what is worn already: draped cloth stands out in folds, and a flat
    piece laid over their points can still cut through a fold between them. Returns the push given to each garment [m]."""
    worn = [s for s in sheets if s.get("worn")]
    if len(worn) in (0, len(sheets)):
        if worn:
            return {s["name"]: 0.0 for s in sheets}
        out = stack_layers(sheets, obstacles)
        for s in sheets:
            for _ in range(MOST_STEPS):
                if not _part(s):
                    break
        return out
    cut_at = [np.array(s["positions"], float) for s in sheets]
    bands = {s["name"]: _girded(s, worn) for s in sheets if not s.get("worn")}
    pushed = {**stack_layers([s for s in sheets if not bands.get(s["name"])], obstacles), **{n: v for n, v in bands.items() if v}}
    from ..solvers.skin_folds import folded_over

    at = np.cumsum([0, *(len(s["positions"]) for s in sheets)])
    tris = np.concatenate([np.asarray(s["triangles"], np.int64) + n for s, n in zip(sheets, at, strict=False)])
    new = np.concatenate([np.full(len(s["positions"]), not s.get("worn")) for s in sheets])
    axis = np.concatenate([s["positions"] for s in sheets]).mean(axis=0)
    webs = [None if s.get("worn") else _neighbours(s["triangles"], len(s["positions"])) for s in sheets]

    def clear(narrower: bool) -> bool:
        """Push out what cuts through. ``narrower``: a sleeve is drawn in to its arm there instead."""
        wider = {s["name"]: np.zeros(len(s["positions"])) for s in sheets}
        for _ in range(MOST_STEPS):
            cut = folded_over(np.concatenate([s["positions"] for s in sheets]), tris, new)
            hit = np.bincount(tris[cut].ravel(), minlength=at[-1]) > 0
            if not cut.any():
                hit = _too_close(sheets, at)
                if not hit.any() and not any([_part(s) for s in sheets if not s.get("worn")]):
                    return True
            for s, web, a in zip(sheets, webs, at, strict=False):
                here = hit[a : a + len(s["positions"])]
                if web is None or not here.any():
                    continue
                rings = max(int(np.ceil(SPREAD_DISTANCE / float(s["resolution"]))), 1)
                push = need = OUT_STEP * here
                for _ in range(rings):
                    push = np.maximum(need, 0.05 ** (1.0 / rings) * (web @ push))
                x = np.asarray(s["positions"], float)
                out = x - _anchors(x, obstacles, axis)
                if narrower and s.get("cores") is not None:
                    tube = np.isfinite(s["cores"][:, 0])
                    out = (x - axis) * (1.0, 1.0, 0.0)
                    out[tube] = _snug(s, tube, worn, wider[s["name"]][tube]) - x[tube]
                    far_off = np.linalg.norm(out, axis=1)
                    wider[s["name"]][tube & here & (far_off < 0.5 * OUT_STEP)] += 0.25 * OUT_STEP  # there already, and still in the way
                    push = np.where(tube, np.minimum(push, far_off), push)
                s["positions"][...] = x + push[:, None] * out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
                pushed[s["name"]] += OUT_STEP
        return False

    before = dict(pushed)
    if not clear(False) and any(s.get("cores") is not None for s in sheets if not s.get("worn")):
        # a fold at the hip that stands into a sleeve: pushed away from the body, the sleeve would be driven onto its own arm
        far = [np.array(s["positions"], float) for s in sheets], dict(pushed)
        for s, x in zip(sheets, cut_at, strict=True):
            if s.get("cores") is not None and not s.get("worn"):
                s["positions"][...] = x
        pushed.update(before)
        if not clear(True):
            for s, x in zip(sheets, far[0], strict=True):
                s["positions"][...] = x
            pushed.update(far[1])
    return pushed


def _snug(sheet: dict, tube: np.ndarray, worn: Sequence[dict], wider: np.ndarray) -> np.ndarray:
    """Where each sleeve point lies when its sleeve is drawn in to the arm there: just outside the sleeves under it, or four fifths of the way
    in to a bare arm's line from where it is. ``wider``: how much further out than that, for each."""
    from scipy.spatial import cKDTree

    x, c = np.asarray(sheet["positions"], float)[tube], sheet["cores"][tube]
    r = np.linalg.norm(x - c, axis=1)
    d = (x - c) / np.maximum(r, 1e-9)[:, None]
    least = np.zeros(len(x))
    size = float(sheet["resolution"])
    for w in worn:
        if w.get("cores") is None:
            continue
        y = np.asarray(w["positions"], float)[np.isfinite(w["cores"][:, 0])]
        core = c[cKDTree(c).query(y)[1]]  # the drape has slid along the arm: measured from the new sleeve's own line
        ry = np.linalg.norm(y - core, axis=1)
        dy = (y - core) / np.maximum(ry, 1e-9)[:, None]
        room = float(sheet["offset"]) + float(w["offset"]) + CLOSE + 0.12 * size * size / 0.05  # (flat triangles cut the corner of a round arm)
        for k, near in enumerate(cKDTree(core).query_ball_point(c, 1.2 * size)):
            near = np.asarray(near, int)
            near = near[dy[near] @ d[k] > 0.8]
            if len(near):
                least[k] = max(least[k], ry[near].max() + room)
    return c + d * (np.where(least > 0, least, 0.2 * r) + wider)[:, None]


def tube_cores(garment, mesh) -> np.ndarray | None:
    """For each point of a sleeve laid round an arm, the point of the arm's line it lies round (nan: not on a sleeve; None: no sleeve)."""
    out = np.full((len(mesh.positions), 3), np.nan)
    for i, p in enumerate(garment.panels):
        if getattr(p, "spine", None):
            line, on = np.asarray(sorted(p.spine), float), np.asarray(mesh.vertex_panel) == i
            out[on] = np.stack([np.interp(np.asarray(mesh.rest)[on, 1], line[:, 0], line[:, k]) for k in (1, 2, 3)], 1)
    return out if np.isfinite(out).any() else None


def vertex_layers(garment, vertex_panel: np.ndarray) -> np.ndarray:
    """Layer of each vertex of a built garment: its panel's, or the garment's."""
    per_panel = np.array([garment.layer if p.layer is None else p.layer for p in garment.panels], int)
    return per_panel[np.asarray(vertex_panel, int)]


def check_layers(garments) -> None:
    for g in garments:
        if not isinstance(g.layer, (int, np.integer)) or isinstance(g.layer, bool):
            raise ValueError(f"garment {g.name!r}: layer must be a whole number")
        for p in g.panels:
            if p.layer is not None and (not isinstance(p.layer, (int, np.integer)) or isinstance(p.layer, bool)):
                raise ValueError(f"garment {g.name!r} panel {p.name!r}: layer must be a whole number")
        if not 0.0 <= g.contact_offset <= 0.02:
            raise ValueError(f"garment {g.name!r}: contact_offset must be between 0 and 0.02 m")


_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # fmt: skip


def box_obstacle(centre, half_extents, rotation=None) -> tuple[np.ndarray, np.ndarray]:
    """A box as (points, triangles), for ``stack_layers``."""
    r = np.eye(3) if rotation is None else np.asarray(rotation, float)
    return (_CORNERS * np.asarray(half_extents, float)) @ r.T + np.asarray(centre, float), _FACES.copy()
