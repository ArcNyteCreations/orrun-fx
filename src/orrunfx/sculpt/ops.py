# SPDX-License-Identifier: GPL-3.0-or-later
"""Layer operations that are not brush strokes: mask filters, masks made from the surface (cavity, slope, a face
set), Expand, screen gestures (box, lasso, line, polyline) for the mask, face sets and hiding, and hide / show by
face set (docs/SCULPT_MODE.md "Masks, face sets and gestures").

An op is plain data kept in the Sculpt Layer's ``strokes`` list beside the strokes (``{"op": ...}``), so it replays,
undoes and saves exactly like a stroke. Ops change only the layer's mask (``LayerGens.mask``), its face sets
(``LayerGens.sets``, a canvas of set ids, 0 = none) and which sets are hidden (``LayerGens.hidden``); hidden sets are
protected like masked ones. They never move the surface.

Ops that read the surface (``mask_from``, ``expand``, ``gesture``) carry the world box they act in (``lo``, ``hi``,
filled in by the command from the field's bounds or the seed), and visit only the 7-cell canvas blocks the surface
passes through: a block's centre distance is at most its half diagonal plus two cells away (distances are 1-Lipschitz).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .brushes import StrokeError
from .canvas import SPAN, Canvas

OPS = ("mask_filter", "mask_from", "expand", "gesture", "hide", "show")
FILTERS = ("grow", "shrink", "smooth", "sharpen", "contrast", "invert", "clear")
SOURCES = ("cavity", "slope", "set")
COMBINE = ("replace", "add", "subtract", "intersect")
SHAPES = ("box", "lasso", "line", "polyline")
TARGETS = ("mask", "unmask", "set", "hide")
MAX_GESTURE_POINTS = 4096
MAX_EXPAND_VOXELS = 4_000_000
MAX_SET = 255


@dataclass
class Op:
    op: str
    data: dict = field(default_factory=dict)
    radius: float = 0.0  # ops reach no farther than their own box (``support`` reads strokes' radii)

    def to_dict(self) -> dict:
        return dict(self.data)


def _num(d: dict, k: str, default=None, lo=-math.inf, hi=math.inf) -> float:
    v = d.get(k, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise StrokeError(f"{k} must be a number") from None
    if not math.isfinite(v):
        raise StrokeError(f"{k} must be finite")
    return min(max(v, lo), hi)


def _vec(d: dict, k: str, n: int = 3) -> list[float]:
    try:
        v = [float(x) for x in d[k]]
    except (KeyError, TypeError, ValueError):
        raise StrokeError(f"{k} is {n} numbers") from None
    if len(v) != n or not all(math.isfinite(x) for x in v):
        raise StrokeError(f"{k} is {n} finite numbers")
    return v


def parse(d: dict) -> Op:
    """Check one op (the command and the layer both call this); raises StrokeError with the reason."""
    kind = str(d.get("op", ""))
    if kind not in OPS:
        raise StrokeError(f"unknown op {kind!r}; one of {', '.join(OPS)}")
    out = {"op": kind}
    if kind == "mask_filter":
        mode = str(d.get("mode", ""))
        if mode not in FILTERS:
            raise StrokeError(f"mask filter is one of {', '.join(FILTERS)}")
        out.update(mode=mode, amount=int(_num(d, "amount", 1, 1, SPAN)))
        if mode == "invert":
            out.update(lo=_vec(d, "lo"), hi=_vec(d, "hi"))
    elif kind in ("mask_from", "expand", "gesture"):
        lo, hi = _vec(d, "lo"), _vec(d, "hi")
        out.update(lo=lo, hi=hi)
        if not all(a < b for a, b in zip(lo, hi, strict=True)):
            raise StrokeError("lo must be below hi on every axis")
        combine = str(d.get("combine", "replace"))
        if combine not in COMBINE:
            raise StrokeError(f"combine is one of {', '.join(COMBINE)}")
        out["combine"] = combine
        if kind == "mask_from":
            src = str(d.get("source", ""))
            if src not in SOURCES:
                raise StrokeError(f"mask source is one of {', '.join(SOURCES)}")
            out["source"] = src
            if src == "cavity":
                out["amount"] = _num(d, "amount", 0.5, -1.0, 1.0)
            elif src == "slope":
                v = np.asarray(_vec(d, "direction"))
                if np.linalg.norm(v) < 1e-9:
                    raise StrokeError("direction must not be zero")
                out.update(direction=list(v / np.linalg.norm(v)), angle=_num(d, "angle", 45.0, 0.5, 180.0))
            else:
                out["set"] = int(_num(d, "set", 1, 1, MAX_SET))
        elif kind == "expand":
            out.update(seed=_vec(d, "seed"), distance=_num(d, "distance", None, 1e-6, 100.0),
                       target=str(d.get("target", "mask")), set=int(_num(d, "set", 1, 1, MAX_SET)))
            if out["target"] not in ("mask", "set"):
                raise StrokeError("expand target is mask or set")
        else:
            shape, target = str(d.get("shape", "")), str(d.get("target", "mask"))
            if shape not in SHAPES:
                raise StrokeError(f"gesture shape is one of {', '.join(SHAPES)}")
            if target not in TARGETS:
                raise StrokeError(f"gesture target is one of {', '.join(TARGETS)}")
            pts = np.asarray(d.get("points") or [], np.float64)
            need = 2 if shape in ("box", "line") else 3
            if pts.ndim != 2 or pts.shape[1] != 2 or not need <= len(pts) <= MAX_GESTURE_POINTS or \
                    not np.isfinite(pts).all():  # fmt: skip
                raise StrokeError(f"a {shape} gesture is {need} to {MAX_GESTURE_POINTS} screen points [[x, y], ...]")
            m = np.asarray(d.get("matrix") or [], np.float64)
            if m.shape not in ((16,), (4, 4)) or not np.isfinite(m).all():
                raise StrokeError("matrix is the view's 4x4 world-to-clip matrix (16 numbers, rows first)")
            out.update(shape=shape, target=target, points=pts.round(6).tolist(),
                       matrix=[round(float(v), 9) for v in m.reshape(-1)], set=int(_num(d, "set", 1, 1, MAX_SET)))
    else:  # hide / show
        sets = d.get("sets") or []
        try:
            out["sets"] = sorted({int(s) for s in sets})
        except (TypeError, ValueError):
            raise StrokeError("sets is a list of face set numbers") from None
        if any(not 1 <= s <= MAX_SET for s in out["sets"]):
            raise StrokeError(f"face sets are numbered 1 to {MAX_SET}")
    return Op(kind, out)


# -- where the surface is -------------------------------------------------------------------------------------------
def _field(lg, key, base_fn):
    from .gens import Correction

    w = lg.works.get(key)
    corr = Correction(w, lg.base) if w is not None else None

    def f(q):
        q = np.asarray(q, np.float64).reshape(-1, 3)
        d = np.asarray(base_fn(q), np.float64).reshape(-1)
        return d + corr.sample(q) if corr is not None else d

    return f


def surface_blocks(f, cell: float, lo, hi, near: float = 2.0):
    """Canvas blocks (key, g0, g1, points, distances) in the world box that the surface ``f`` passes through,
    with every vertex's distance; ``near`` cells either side count as on it."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    b0 = np.floor(lo / cell / SPAN).astype(np.int64)
    b1 = np.floor(hi / cell / SPAN).astype(np.int64)
    if np.prod(b1 - b0 + 1) > 8_000_000:
        raise StrokeError("the op's box is too big for the layer's cell; mask a smaller area")
    keys = np.stack(np.meshgrid(*[np.arange(b0[k], b1[k] + 1) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    centre = (keys.astype(np.float64) * SPAN + (SPAN - 1) / 2.0) * cell
    half = math.sqrt(3) * (SPAN - 1) / 2.0 * cell
    keep = np.abs(f(centre)) <= half + near * cell
    out = []
    span = np.arange(SPAN)
    for k in keys[keep]:
        g0 = k * SPAN
        g = np.stack(np.meshgrid(*[g0[a] + span for a in range(3)], indexing="ij"), -1)
        P = g.reshape(-1, 3) * cell
        out.append((tuple(int(v) for v in k), g0, g0 + SPAN - 1, P, f(P).reshape(SPAN, SPAN, SPAN)))
    return out


def _normals(f, P: np.ndarray, cell: float) -> np.ndarray:
    e = np.eye(3) * (0.5 * cell)
    g = np.stack([f(P + e[a]) - f(P - e[a]) for a in range(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def _combine(old: np.ndarray, new: np.ndarray, how: str) -> np.ndarray:
    if how == "add":
        return np.maximum(old, new)
    if how == "subtract":
        return np.minimum(old, 1.0 - new)
    if how == "intersect":
        return np.minimum(old, new)
    return new


# -- the ops --------------------------------------------------------------------------------------------------------
def apply(lg, key, op: Op, base_fn) -> None:
    """Apply ``op`` to layer state ``lg`` (its mask, face sets or hidden sets) on the field ``base_fn``."""
    d, cell = op.data, lg.cell
    if op.op == "hide":
        lg.hidden = frozenset(lg.hidden | set(d["sets"])) if d["sets"] else frozenset(_all_sets(lg.sets))
        return
    if op.op == "show":
        lg.hidden = frozenset(lg.hidden - set(d["sets"])) if d["sets"] else frozenset()
        return
    if op.op == "mask_filter":
        _filter(lg, op, base_fn, key)
        return
    f = _field(lg, key, base_fn)
    if op.op == "expand":
        _expand(lg, op, f)
        return
    for _k, g0, g1, P, D in surface_blocks(f, cell, d["lo"], d["hi"]):
        on = np.abs(D) <= 1.5 * cell
        if not on.any():
            continue
        if op.op == "mask_from":
            src = d["source"]
            if src == "cavity":
                lap = _laplacian(f, P, cell).reshape(D.shape)
                cav = np.clip(-lap * cell * 4.0 * np.sign(d["amount"] or 1.0), 0.0, 1.0)
                val = np.clip(cav * abs(d["amount"]) * 4.0, 0.0, 1.0)
            elif src == "slope":
                n = _normals(f, P, cell)
                ang = np.degrees(np.arccos(np.clip(n @ np.asarray(d["direction"]), -1.0, 1.0)))
                val = np.clip((d["angle"] - ang) / 10.0 + 0.5, 0.0, 1.0).reshape(D.shape)
            else:
                val = (np.rint(lg.sets.gather(g0, g1)) == d["set"]).astype(np.float64)
            old = lg.mask.gather(g0, g1).astype(np.float64)
            lg.mask.scatter(g0, _combine(old, val, d["combine"]), where=on)
        else:
            inside = _gesture_inside(d, P).reshape(D.shape) & on
            t = d["target"]
            if t in ("mask", "unmask"):
                old = lg.mask.gather(g0, g1).astype(np.float64)
                val = inside.astype(np.float64) if t == "mask" else np.zeros_like(old)
                where = on if (t == "mask" and d["combine"] == "replace") else inside
                lg.mask.scatter(g0, _combine(old, val, d["combine"]) if t == "mask" else val, where=where)
            elif t == "set":
                lg.sets.scatter(g0, np.full(D.shape, float(d["set"])), where=inside)
            else:  # hide: everything inside goes into a set of its own, which is hidden
                lg.sets.scatter(g0, np.full(D.shape, float(d["set"])), where=inside)
                lg.hidden = frozenset(lg.hidden | {d["set"]})
    lg.mask.prune()


def _all_sets(c: Canvas) -> set[int]:
    out: set[int] = set()
    for b in c.blocks.values():
        out |= {int(v) for v in np.unique(np.rint(b)) if v > 0}
    return out


def _laplacian(f, P: np.ndarray, cell: float) -> np.ndarray:
    e = np.eye(3) * cell
    c = f(P)
    return sum(f(P + e[a]) + f(P - e[a]) - 2 * c for a in range(3)) / (cell * cell)


def project(matrix, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points through a row-major 4x4 world-to-clip matrix: (ndc xy (n, 2), in front (n,))."""
    M = np.asarray(matrix, np.float64).reshape(4, 4)
    h = np.c_[P, np.ones(len(P))] @ M.T
    w = h[:, 3]
    front = w > 1e-9
    xy = h[:, :2] / np.where(front, w, 1.0)[:, None]
    return xy, front


def inside_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points against a closed polygon (both (n, 2))."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), bool)
    px, py = poly[:, 0], poly[:, 1]
    qx, qy = np.roll(px, 1), np.roll(py, 1)
    for ax, ay, bx, by in zip(px, py, qx, qy, strict=True):
        cross = (ay > y) != (by > y)
        if not cross.any():
            continue
        xi = ax + (y - ay) * (bx - ax) / np.where(by - ay == 0, 1e-300, by - ay)
        inside ^= cross & (x < xi)
    return inside


def _gesture_inside(d: dict, P: np.ndarray) -> np.ndarray:
    xy, front = project(d["matrix"], P)
    pts = np.asarray(d["points"], np.float64)
    if d["shape"] == "box":
        lo, hi = pts.min(0), pts.max(0)
        hit = np.all((xy >= lo) & (xy <= hi), axis=1)
    elif d["shape"] == "line":  # everything left of the line from the first point to the second
        a, b = pts[0], pts[1]
        hit = (b[0] - a[0]) * (xy[:, 1] - a[1]) - (b[1] - a[1]) * (xy[:, 0] - a[0]) > 0
    else:
        hit = inside_polygon(xy, pts)
    return hit & front


def _filter(lg, op: Op, base_fn, key) -> None:
    from scipy import ndimage as ndi

    d = op.data
    mode, n = d["mode"], int(d["amount"])
    m = lg.mask
    if mode == "clear":
        m.blocks.clear()
        m.prune()
        return
    if mode == "invert":
        f = _field(lg, key, base_fn)
        for _k, g0, g1, _P, D in surface_blocks(f, lg.cell, d["lo"], d["hi"]):
            on = np.abs(D) <= 1.5 * lg.cell
            m.scatter(g0, 1.0 - m.gather(g0, g1).astype(np.float64), where=on)
        m.prune()
        return
    keys = set(m.blocks)
    if mode == "grow":  # a mask can grow into the blocks around it
        keys |= {(k[0] + i, k[1] + j, k[2] + l) for k in list(keys) for i in (-1, 0, 1) for j in (-1, 0, 1)
                 for l in (-1, 0, 1)}  # fmt: skip
    out = {}
    for k in keys:
        g0 = np.asarray(k, np.int64) * SPAN
        g1 = g0 + SPAN - 1
        v = m.gather(g0 - n, g1 + n).astype(np.float64)
        if mode == "grow":
            r = ndi.maximum_filter(v, size=2 * n + 1, mode="nearest")
        elif mode == "shrink":
            r = ndi.minimum_filter(v, size=2 * n + 1, mode="nearest")
        elif mode == "smooth":
            r = ndi.uniform_filter(v, size=2 * n + 1, mode="nearest")
        elif mode == "sharpen":
            r = np.clip(v + (v - ndi.uniform_filter(v, size=2 * n + 1, mode="nearest")) * 2.0, 0.0, 1.0)
        else:  # contrast
            r = np.clip((v - 0.5) * (1.0 + n) + 0.5, 0.0, 1.0)
        out[k] = (g0, r[n:-n, n:-n, n:-n] if n else r)
    for g0, r in out.values():
        m.scatter(g0, r)
    m.prune()


def _expand(lg, op: Op, f) -> None:
    """Mask (or a face set) grown from the seed over the surface, out to ``distance`` measured along it
    (Dijkstra over the surface voxels' 26 neighbours), fading over the last fifth."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    d, cell = op.data, lg.cell
    seed, dist = np.asarray(d["seed"]), float(d["distance"])
    lo, hi = np.maximum(seed - dist - 2 * cell, d["lo"]), np.minimum(seed + dist + 2 * cell, d["hi"])
    blocks = surface_blocks(f, cell, lo, hi)
    if not blocks:
        return
    P = np.concatenate([b[3] for b in blocks])
    D = np.concatenate([b[4].reshape(-1) for b in blocks])
    on = np.abs(D) <= 0.9 * cell
    if on.sum() > MAX_EXPAND_VOXELS:
        raise StrokeError("expand reaches too many cells; use a shorter distance")
    G = np.rint(P[on] / cell).astype(np.int64)
    if not len(G):
        return
    # each cell packed into one integer (its box padded by a cell, so a neighbour outside never aliases a cell)
    g0 = G.min(0) - 1
    ny, nz = (int(x) for x in (G.max(0) + 2 - g0)[1:])
    key = ((G[:, 0] - g0[0]) * ny + (G[:, 1] - g0[1])) * nz + (G[:, 2] - g0[2])
    order = np.argsort(key)  # the graph numbers the cells by their packed integer
    key = key[order]
    rows, cols, w = [], [], []
    for i, j, k in [(i, j, k) for i in (0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]:
        want = key + (i * ny + j) * nz + k
        at = np.minimum(np.searchsorted(key, want), len(key) - 1)
        hit = np.nonzero(key[at] == want)[0]
        rows += [hit, at[hit]]  # there and back
        cols += [at[hit], hit]
        w.append(np.full(2 * len(hit), math.sqrt(i * i + j * j + k * k) * cell))
    n = len(key)
    graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    start = int(np.argmin(np.linalg.norm(G * cell - seed, axis=1)))
    geo = np.empty(n)
    geo[order] = dijkstra(graph, indices=int(np.nonzero(order == start)[0][0]))
    val = np.clip((dist - geo) / (0.2 * dist), 0.0, 1.0)
    val[~np.isfinite(geo)] = 0.0
    full = np.zeros(len(P))
    full[on] = val
    i = 0
    for _k, g0, _g1, Pb, Db in blocks:
        n = len(Pb)
        v = full[i:i + n].reshape(Db.shape)
        hit = v > 0
        if d["target"] == "mask":
            old = lg.mask.gather(g0, _g1).astype(np.float64)
            lg.mask.scatter(g0, _combine(old, v, d["combine"]), where=np.abs(Db) <= 1.5 * cell)
        elif hit.any():
            lg.sets.scatter(g0, np.full(Db.shape, float(d["set"])), where=v >= 0.5)
        i += n
    lg.mask.prune()


def hidden_mask(lg, g0, g1) -> np.ndarray | None:
    """1 where a hidden face set is, over a box (None when nothing is hidden)."""
    if not lg.hidden or not lg.sets.blocks:
        return None
    s = np.rint(lg.sets.gather(g0, g1))
    return np.isin(s, list(lg.hidden)).astype(np.float64)
