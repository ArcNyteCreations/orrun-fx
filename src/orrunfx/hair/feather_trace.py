# SPDX-License-Identifier: GPL-3.0-or-later
"""A feather type from what you draw or from a picture of a real feather (docs/FEATHERS.md)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import feather_card
from .feather import EPS, STATIONS, Barbs, FeatherType, even_line, make_type, on_shaft, unit

LONG = 0.5  # a drawn line at least this long (as a share of the longest) is the shaft or an edge; shorter ones show how barbs run
ROWS = 600  # a traced feather is read at this many places along its length


class TraceError(ValueError):
    """What is drawn or pictured can't be read as a feather (the message says why)."""


# -- drawn --------------------------------------------------------------------------------------------------------------
def _lines_to_flat(lines: list[np.ndarray]) -> list[np.ndarray]:
    """Drawn lines in the plane they lie in: (across, along)."""
    P = np.concatenate(lines)
    c = P.mean(0)
    _, w, V = np.linalg.svd(P - c, full_matrices=False)
    if w[1] < 1e-6 * max(w[0], EPS):
        raise TraceError("the drawn lines all lie on one straight line; draw the edges to both sides of the shaft")
    up = V[2] if len(V) > 2 else np.array([0.0, 0.0, 1.0])
    k = int(np.argmax(np.abs(up)))
    up = up if up[k] > 0 else -up
    y = V[0]
    return [np.column_stack([(q - c) @ np.cross(y, up), (q - c) @ y]) for q in lines]


def type_from_lines(name: str, lines: list[np.ndarray], closed: list[bool], spec: Barbs, paint=None, length: float = 0.0,
                    radius=(1.2e-3, 0.15e-3), cup: float = 0.0) -> FeatherType:
    """From drawn lines, each (k, 3), in any order: the shaft with an edge on each side; two edges; or one closed outline, with or
    without a shaft. Shorter lines from the shaft out show how barbs run there. The shaft's (or an edge's) first point is the quill
    end. ``length`` (m): 0 keeps the size it is drawn at."""
    lines = [np.asarray(q, float) for q in lines if len(q) >= 2]
    if not lines:
        raise TraceError("nothing is drawn: it needs a shaft and an edge on each side, or an outline")
    flat = _lines_to_flat(lines)
    size = [float(np.ptp(q[:, 1])) for q in flat]
    outline = [k for k in range(len(flat)) if closed[k] or np.linalg.norm(flat[k][0] - flat[k][-1]) < 0.05 * max(size)]
    if len(outline) > 1:
        raise TraceError("there are two closed outlines; a feather has one")
    long_ = [k for k in range(len(flat)) if k not in outline and size[k] >= LONG * max(size)]
    short = [flat[k] for k in range(len(flat)) if k not in outline and k not in long_]
    lead = flat[(long_ or outline)[0]]
    if len(long_) == 3:  # the shaft, not an edge, says which end is the quill
        lead = sorted((flat[k] for k in long_), key=lambda q: _mean_across(_up(q)))[1]
    if long_ and lead[-1, 1] < lead[0, 1]:  # drawn from the quill to the tip: that way is up
        flat = [-q for q in flat]
        short = [-q for q in short]
    if outline:
        ring = flat[outline[0]]
        if len(long_) > 1:
            raise TraceError("beside a closed outline only the shaft may be a long line")
        shaft = _up(flat[long_[0]]) if long_ else None
        left, right = _halves(ring, shaft)
    else:
        if len(long_) not in (2, 3):
            raise TraceError(f"{len(long_)} long lines are drawn; it needs three (edge, shaft, edge) or two (the edges)")
        q = sorted((_up(flat[k]) for k in long_), key=_mean_across)
        left, right = q[0], q[-1]
        shaft = q[1] if len(q) == 3 else None
    if shaft is None:
        lo, hi = min(left[0, 1], right[0, 1]), max(left[-1, 1], right[-1, 1])
        y = np.linspace(lo, hi, 65)
        x = 0.5 * (np.interp(y, left[:, 1], left[:, 0]) + np.interp(y, right[:, 1], right[:, 0]))
        x = _soft(x)
        shaft = np.column_stack([x, y])
    L = float(np.linalg.norm(np.diff(shaft, axis=0), axis=1).sum())
    edges = [_edge(shaft, left, L, -1), _edge(shaft, right, L, 1)]
    along = _drawn_barbs(shaft, short, L)
    line = np.column_stack([shaft - shaft[0], np.zeros(len(shaft))])
    line = _stand(line)
    return make_type(name, length or L, edges, spec, paint, line, radius, cup, along)


def _soft(x: np.ndarray) -> np.ndarray:
    k = np.pad(x, 4, mode="edge")
    return np.convolve(k, np.full(9, 1 / 9), "valid")


def _up(q: np.ndarray) -> np.ndarray:
    return q if q[-1, 1] >= q[0, 1] else q[::-1]


def _mean_across(q: np.ndarray) -> float:
    d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    return float((0.5 * (q[1:, 0] + q[:-1, 0]) * d).sum() / max(d.sum(), EPS))


def _stand(line: np.ndarray) -> np.ndarray:
    """A shaft line turned so that it leaves its root along +y."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    first = np.array([np.interp(0.12 * s[-1], s, line[:, k]) for k in range(2)]) - line[0, :2]
    a = np.arctan2(first[0], first[1])
    c, si = np.cos(a), np.sin(a)
    return np.column_stack([c * line[:, 0] - si * line[:, 1], si * line[:, 0] + c * line[:, 1], line[:, 2]])


def _halves(ring: np.ndarray, shaft: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """A closed outline as a left and a right edge, each from the quill to the tip."""
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    if shaft is None:
        a, b = int(np.argmin(ring[:, 1])), int(np.argmax(ring[:, 1]))
    else:
        a = int(np.argmin(np.linalg.norm(ring - shaft[0], axis=1)))
        b = int(np.argmin(np.linalg.norm(ring - shaft[-1], axis=1)))
    if a == b:
        raise TraceError("the outline has no length along the shaft")
    n = len(ring)
    one = ring[np.arange(a, a + (b - a) % n + 1) % n]
    two = ring[np.arange(a, a - (a - b) % n - 1, -1) % n]
    return (one, two) if _mean_across(one) < _mean_across(two) else (two, one)


def _on_line(shaft: np.ndarray, q: np.ndarray, L: float) -> np.ndarray:
    """(u, x) of points beside a flat shaft line: how far along and to which side (+ right), shares of ``L``. Past an end: on."""
    a, d = shaft[:-1], np.diff(shaft, axis=0)
    l2 = np.maximum((d * d).sum(1), EPS)
    s = np.concatenate([[0.0], np.cumsum(np.sqrt(l2))])
    t = ((q[:, None] - a[None]) * d[None]).sum(-1) / l2
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    lo[0], hi[-1] = -np.inf, np.inf
    t = np.clip(t, lo, hi)
    near = a[None] + t[..., None] * d[None]
    off = q[:, None] - near
    k = np.argmin((off**2).sum(-1), axis=1)
    i = np.arange(len(q))
    e = unit(d)[k]
    return np.column_stack([s[k] + t[i, k] * np.sqrt(l2[k]), off[i, k, 0] * e[:, 1] - off[i, k, 1] * e[:, 0]]) / L


def _edge(shaft: np.ndarray, line: np.ndarray, L: float, side: int) -> np.ndarray:
    """A drawn edge as (u, x) from the vane's base to its tip, starting and ending on the shaft."""
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.linspace(0.0, d[-1], 257)
    e = _on_line(shaft, np.column_stack([np.interp(at, d, line[:, k]) for k in range(2)]), L)
    e[:, 1] = side * np.maximum(side * e[:, 1], 0.0)
    begin = float(np.clip(e[0, 0], 0.0, 0.9))
    if side * e[0, 1] > 0.02:  # it starts out in the open: the barbs there grow from a little further down
        begin = max(begin - side * e[0, 1], 0.0)
    e = np.vstack([[begin, 0.0], e, [max(1.0, float(e[-1, 0])) if side * e[-1, 1] > 1e-3 else float(e[-1, 0]), 0.0]])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(e, axis=0), axis=1) > 1e-9])
    return e[keep]


def _drawn_barbs(shaft: np.ndarray, short: list[np.ndarray], L: float):
    """(left, right) rows of (u, degrees) from lines drawn along barbs."""
    got: tuple[list, list] = ([], [])
    for q in short:
        e = _on_line(shaft, q, L)
        if abs(e[-1, 1]) < abs(e[0, 1]):
            e = e[::-1]
        d = e[-1] - e[0]
        if abs(d[1]) < 1e-4:
            continue
        got[int(d[1] > 0)].append((float(e[0, 0] - d[0] / abs(d[1]) * abs(e[0, 1])), float(np.degrees(np.arctan2(abs(d[1]), d[0])))))
    rows = [np.array(sorted(r)) if r else None for r in got]
    # what is drawn on one side only holds for both
    return tuple(r if r is not None else rows[1 - k] for k, r in enumerate(rows))


# -- traced ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Traced:
    """A feather found in a picture. ``shaft`` (STATIONS, 2) pixels from quill to tip, y up; ``edges`` in shares of its length."""

    shaft: np.ndarray
    edges: tuple[np.ndarray, np.ndarray]
    length: float  # pixels
    mask: np.ndarray


def _apart(rgba: np.ndarray, shadow: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(how far each pixel is from the backdrop, the backdrop's colours, the backdrop's noise, the value that best parts the two)."""
    from scipy import ndimage as ND

    rgb = ND.gaussian_filter(rgba[..., :3], (1.0, 1.0, 0.0))
    h, w = rgba.shape[:2]
    b = max(2, min(h, w) // 50)
    rim = np.zeros((h, w), bool)
    rim[:b], rim[-b:], rim[:, :b], rim[:, -b:] = True, True, True, True
    y, x = np.mgrid[0:h, 0:w]
    A = np.column_stack([np.ones(h * w), x.ravel() / w, y.ravel() / h])  # the backdrop may be brighter on one side
    r = rim.ravel()
    px = rgb.reshape(-1, 3)
    keep = r.copy()
    fit = np.zeros((3, 3))
    for _ in range(4):
        fit = np.linalg.lstsq(A[keep], px[keep], rcond=None)[0]
        err = np.linalg.norm(px - A @ fit, axis=1)
        keep = r & (err <= 2.5 * np.median(err[r]) + 0.01)
    err = np.linalg.norm(px - A @ fit, axis=1)
    back = A @ fit
    if shadow:
        lit = np.maximum(back, 1e-3)
        dim = np.clip((px * lit).sum(1) / (lit * lit).sum(1), 0.55, 1.0)
        err = np.minimum(err, np.linalg.norm(px - dim[:, None] * lit, axis=1))
    d = err.reshape(h, w)
    return d, back.reshape(h, w, 3), 5.0 * float(np.median(d[rim])), _otsu(d)


def _cut_out(rgba: np.ndarray) -> bool:
    return bool((rgba[..., 3] < 0.5).mean() > 0.02)


def find_mask(rgba: np.ndarray, threshold: float = 0.0, shadow: bool = True) -> np.ndarray:
    """Where the feather is in a (h, w, 4) picture (screen values): by its see-through part when it has one, else by how far a
    pixel is from the colours round the picture's rim. ``threshold`` 0: found by itself. ``shadow``: a mere darkening of the backdrop
    is the feather's shadow (turn it off for a grey feather on white)."""
    from scipy import ndimage as ND

    if _cut_out(rgba):
        m = rgba[..., 3] > (threshold or 0.5)
    else:
        d, _back, noise, cut = _apart(rgba, shadow)
        if d.max() < 0.01:  # one flat colour: what is left is rounding, which differs between machines
            raise TraceError("no feather stands out from the background; try a picture with a plain backdrop, or change Threshold")
        m = d > (threshold or min(max(noise, 0.05), 0.35 * cut))
        if not threshold:  # a pale quill or tip counts where it hangs on to what clearly stands out, the soft rim doesn't
            sure = d > max(cut, noise)
            m = ND.binary_propagation(sure, mask=m)
            pale = m & ~ND.binary_dilation(sure, iterations=3)
            m = sure | (m & ND.binary_dilation(pale, iterations=4))
    m = ND.binary_closing(m, iterations=2, border_value=0) | m
    label, n = ND.label(m)
    if not n:
        raise TraceError("no feather stands out from the background; try a picture with a plain backdrop, or change Threshold")
    size = np.bincount(label.ravel())
    size[0] = 0
    m = ND.binary_fill_holes(label == int(np.argmax(size)))
    if m.mean() < 0.002:
        raise TraceError("what stands out from the background is too small to be the feather")
    if m.mean() > 0.95:
        raise TraceError("the whole picture stands out; it needs a plain backdrop round the feather")
    return m


def cut_out(rgba: np.ndarray, mask: np.ndarray, shadow: bool = True) -> np.ndarray:
    """The feather alone, (h, w, 4): thin barbs and gaps get an alpha between 0 and 1 and lose the backdrop that shines through."""
    from scipy import ndimage as ND

    near = ND.binary_dilation(mask, iterations=max(2, mask.shape[0] // 60))
    if _cut_out(rgba):
        return np.concatenate([rgba[..., :3], np.where(near, rgba[..., 3], 0.0)[..., None]], -1)
    d, back, noise, cut = _apart(rgba, shadow)
    low, full = min(max(noise, 0.02), 0.3 * cut), 0.8 * cut
    a = np.clip((d - low) / max(full - low, 1e-6), 0.0, 1.0)
    # well inside, a dark stripe is a colour and no gap: only what is wholly backdrop is a hole there
    deep = np.clip(ND.distance_transform_edt(mask) / (0.09 * np.sqrt(mask.sum())) - 0.5, 0.0, 1.0)
    # a thread thinner than a pixel is as far from the backdrop as its share of the pixel says, set against how far the feather is around it
    size = 0.03 * np.sqrt(mask.sum())
    w = np.where(near, d * d, 0.0)
    own = ND.gaussian_filter(w * d, size) / np.maximum(ND.gaussian_filter(w, size), 1e-9)
    a = np.minimum(a, np.clip((d - low) / np.maximum(0.7 * own - low, 0.25 * cut), 0.0, 1.0))
    a = np.where(near, np.maximum(a, deep * np.clip((d - low) / max(0.3 * full, 1e-6), 0.0, 1.0)), 0.0)
    rgb = (rgba[..., :3] - (1.0 - a[..., None]) * back) / np.maximum(a[..., None], 0.15)
    return np.concatenate([np.clip(rgb, 0.0, 1.0), a[..., None]], -1)


def _otsu(d: np.ndarray) -> float:
    """The value that parts numbers best into two groups (Otsu 1979)."""
    n, e = np.histogram(d, 256)
    c = 0.5 * (e[1:] + e[:-1])
    w = np.cumsum(n).astype(float)
    m = np.cumsum(n * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return float(c[int(np.nanargmax(np.where(np.isfinite(s), s, -1.0)))])


def trace(rgba: np.ndarray, threshold: float = 0.0, turn_round: bool = False, middle: bool = False, shadow: bool = True) -> Traced:
    """Find the feather, its quill end, its shaft and its edges in a (h, w, 4) picture of screen values, row 0 at the bottom."""
    from scipy import ndimage as ND

    m = find_mask(rgba, threshold, shadow)
    y, x = np.nonzero(m)
    P = np.column_stack([x, y]).astype(float)
    c = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - c).T))
    ax = V[:, 1]
    h = (P - c) @ ax
    lo, hi = float(h.min()), float(h.max())
    if hi - lo < 40:
        raise TraceError("the feather is under 40 pixels long in this picture; use a larger one")
    wide = np.histogram(h, 60, (lo, hi))[0]
    if (wide[:8].sum() > wide[-8:].sum()) != turn_round:  # the bare quill is the thin end
        ax, lo, hi = -ax, -hi, -lo
    side = np.array([ax[1], -ax[0]])  # right of a feather that points up
    reach = float(np.abs((P - c) @ side).max()) + 3.0
    rows = min(ROWS, int(hi - lo) + 1)
    step = (hi - lo) / (rows - 1)
    cols = 2 * int(np.ceil(reach / step)) + 1
    at_y, at_x = lo + step * np.arange(rows), step * (np.arange(cols) - cols // 2)
    G = c + at_y[:, None, None] * ax + at_x[None, :, None] * side
    where = [G[..., 1], G[..., 0]]
    near = ND.distance_transform_edt(~ND.binary_erosion(m, iterations=2), return_distances=False, return_indices=True)
    grey = rgba[..., :3].mean(-1)[near[0], near[1]]  # (the feather carried out past its rim: the rim itself is no shaft)
    lum = ND.map_coordinates(ND.gaussian_filter(grey, max(0.5 * step, 0.5)), where, order=1, mode="nearest")
    M = ND.map_coordinates(m.astype(float), where, order=1) > 0.5
    M[~M.any(1), cols // 2] = True
    first, last = M.argmax(1), cols - 1 - M[:, ::-1].argmax(1)
    path = _shaft_path(lum, M, first, last, middle)
    flat = np.column_stack([at_x[0] + step * path, at_y])
    leaves = np.flatnonzero((path <= first) | (path >= last))  # it ends where it comes out of a tip that leans over, not at the topmost place
    leaves = leaves[leaves > int(0.85 * rows)]
    flat = flat[: int(leaves[0]) + 1] if len(leaves) else flat
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))])
    even = np.linspace(0.0, s[-1], STATIONS)
    line = np.column_stack([np.interp(even, s, flat[:, k]) for k in range(2)])
    edges = []
    for k, sgn in ((first, -1), (last, 1)):
        e = _on_line(line, np.column_stack([at_x[k] + sgn * 0.5 * step, at_y]), s[-1])
        e[:, 1] = sgn * np.maximum(sgn * e[:, 1], 0.0)
        edges.append(e)
    full = np.abs(edges[0][:, 1]) + np.abs(edges[1][:, 1])
    quill = max(3.0 * step / s[-1], 1.6 * float(np.median(full[2 : rows // 25 + 3])))
    begin = []
    for e in edges:  # the vane begins where it is clearly wider than the quill, for good
        thin = np.flatnonzero(np.abs(e[: int(0.7 * rows), 1]) < 0.65 * quill)
        lead = thin[np.cumsum(np.diff(np.r_[-1, thin]) > max(3, rows // 60)) == 0] if len(thin) else thin
        begin.append(int(lead[-1]) + 1 if len(lead) else 0)
    out = []
    for e, b in zip(edges, begin, strict=True):
        q = e[b:]
        q = q[np.concatenate([[True], q[1:, 0] > np.maximum.accumulate(q[:, 0])[:-1]])]  # edges that fold back
        out.append(np.vstack([[max(q[0, 0] - abs(q[0, 1]), 0.0), 0.0], q, [max(float(q[-1, 0]), 1.0), 0.0]]))
    return Traced(c + line[:, 1:] * ax + line[:, :1] * side, (out[0], out[1]), float(s[-1]), m)


def _shaft_path(lum: np.ndarray, M: np.ndarray, first: np.ndarray, last: np.ndarray, middle: bool) -> np.ndarray:
    """The shaft's column in each row: the smooth way along the strongest thin line, light or dark, from end to end."""
    from scipy import ndimage as ND

    rows, cols = lum.shape
    mid = 0.5 * (first + last)
    if middle:
        return ND.gaussian_filter1d(mid, rows / 40, mode="nearest")
    w = last - first + 1
    x = np.arange(cols)[None]
    inside = (x - first[:, None] + 0.5) / w[:, None]
    parts = _barbs_part(lum, M)
    best = None
    scale = max(1.0, rows / 250.0)
    fine = ND.gaussian_filter1d(lum, scale, axis=1) - ND.gaussian_filter1d(lum, 3.5 * scale, axis=1)
    # a shaft is judged against what lies beside it: bright down must not outshout a faint shaft in a dark vane
    near = [ND.gaussian_filter(v, (rows / 25, rows / 25)) for v in (np.where(M, fine**2, 0.0), M.astype(float))]
    busy = np.sqrt(near[0] / np.maximum(near[1], 1e-3))
    fine = np.where(M, fine, 0.0) / np.maximum(busy, 0.15 * float(np.median(busy[M])) + 1e-6)
    for sign in (1.0, -1.0):
        ridge = _along(sign * fine, rows / 60)
        ridge = ridge / max(float(np.percentile(np.abs(ridge[M]), 95)), 1e-6)
        cost = -np.clip(ridge, -1.0, 2.0) + 0.6 * np.clip((np.abs(inside - 0.5) - 0.38) / 0.12, 0.0, 3.0) ** 2 + np.where(M, 0.0, 6.0)
        cost -= 4.0 * parts
        value, curve = _stiff_curve(cost, first, last)
        if best is None or value < best[0]:
            best = value, _cheapest(cost + 4.0 * np.minimum(((x - curve[:, None]) / (0.05 * np.median(w))) ** 2, 9.0))
    path = ND.gaussian_filter1d(best[1], rows / 50, mode="nearest")
    return np.clip(path, first, last)


def _cheapest(cost: np.ndarray) -> np.ndarray:
    """The way from the first row to the last with the least cost, at most one column aside per row."""
    rows, cols = cost.shape
    total, back = cost.copy(), np.zeros((rows, cols), np.int8)
    for r in range(1, rows):
        p = np.pad(total[r - 1], 1, constant_values=np.inf)
        three = np.stack([p[:-2] + 0.15, p[1:-1], p[2:] + 0.15])
        k = three.argmin(0)
        back[r] = k - 1
        total[r] += three[k, np.arange(cols)]
    j = int(total[-1].argmin())
    path = np.empty(rows)
    for r in range(rows - 1, -1, -1):
        path[r] = j
        j = int(np.clip(j + int(back[r, j]), 0, cols - 1))
    return path


def _stiff_curve(cost: np.ndarray, first: np.ndarray, last: np.ndarray) -> tuple[float, np.ndarray]:
    """The cubic from end to end with the least cost: (its cost, a column for each row). A shaft is stiff, so of all bright lines in a
    ruffled feather it is the one that such a curve can follow the whole way. Every coarse curve is tried, the best are then honed."""
    from scipy import ndimage as ND

    rows, cols = cost.shape
    at = np.linspace(0, rows - 1, min(rows, 120)).round().astype(int)
    knots = np.array([0.03, 0.35, 0.67, 0.95])
    t = at / (rows - 1)
    A = np.stack([np.prod([(t - knots[j]) / (knots[k] - knots[j]) for j in range(4) if j != k], axis=0) for k in range(4)])

    def worth(q, c):
        X = np.clip((q @ A).round().astype(int), 0, cols - 1)
        return c[np.arange(len(at)), X].mean(1)

    r = np.round(knots * (rows - 1)).astype(int)
    lo, hi = (np.array([np.median(e[max(k - rows // 50, 0) : k + rows // 50 + 1]) for k in r]) for e in (first, last))
    share = np.linspace(0.08, 0.92, 15)
    q = (lo + (hi - lo) * np.stack(np.meshgrid(share[::3], share, share, share[::2], indexing="ij"), -1).reshape(-1, 4))
    wide = float(np.median(last - first + 1)) / len(share)
    q = q[np.argsort(worth(q, ND.gaussian_filter1d(cost, 0.5 * wide, axis=1)[at]), kind="stable")[:200]]
    step = 0.5 * wide
    while step > 0.4:
        c = ND.gaussian_filter1d(cost, 0.5 * step, axis=1)[at]
        now = worth(q, c)
        for _ in range(3):
            for k in range(4):
                for d in (-step, step):
                    new = q.copy()
                    new[:, k] += d
                    w = worth(new, c)
                    better = w < now
                    q[better], now = new[better], np.minimum(now, w)
        step *= 0.6
    now = worth(q, cost[at])
    k = int(now.argmin())
    u = np.arange(rows) / (rows - 1)
    full = np.stack([np.prod([(u - knots[j]) / (knots[k2] - knots[j]) for j in range(4) if j != k2], axis=0) for k2 in range(4)])
    return float(now[k]), np.clip(q[k] @ full, 0, cols - 1)


def _along(v: np.ndarray, reach: float) -> np.ndarray:
    """The strongest mean of ``v`` along a short line that leans up to 30 degrees: a shaft goes on along the feather, barbs don't."""
    out = np.full(v.shape, -np.inf)
    for a in np.radians(np.arange(-30.0, 31.0, 7.5)):
        t = np.arange(-int(2 * reach), int(2 * reach) + 1)
        k = np.exp(-0.5 * (t / reach) ** 2)
        lean = np.tan(a)
        half = int(np.ceil(abs(lean) * t[-1])) + 1
        line = np.zeros((len(t), 2 * half + 1))
        at = lean * t + half
        lo = np.floor(at).astype(int)
        i = np.arange(len(t))
        line[i, lo] += k * (1.0 - (at - lo))
        line[i, np.minimum(lo + 1, 2 * half)] += k * (at - lo)
        out = np.maximum(out, _convolve(v, line / line.sum()))
    return out


def _convolve(v: np.ndarray, k: np.ndarray) -> np.ndarray:
    from scipy import signal

    return signal.fftconvolve(v, k[::-1, ::-1], mode="same")


def _barbs_part(lum: np.ndarray, M: np.ndarray) -> np.ndarray:
    """How well each place parts barbs that lean left from barbs that lean right, up to 1: they lean away from the shaft on both sides,
    so it is 1 at the shaft of a feather whose barbs can be made out, and 0 everywhere where they can't."""
    from scipy import ndimage as ND

    rows = len(lum)
    soft = ND.gaussian_filter(lum, 1.0)
    gy, gx = np.gradient(soft)
    deep = ND.binary_erosion(M, iterations=max(3, rows // 100))  # (the rim says nothing of barbs)
    r = max(2.0, rows / 120)
    xy, both = (ND.gaussian_filter(np.where(deep, v, 0.0), r) for v in (gx * gy, gx * gx + gy * gy))
    floor = 0.02 * float(np.median(both[deep])) + 1e-7 if deep.any() else 1.0
    lean = np.where(deep, 2.0 * xy / (both + floor), 0.0)  # + : barbs that go up to the left
    left = np.cumsum(lean, axis=1)
    score = (2.0 * left - left[:, -1:]) / np.maximum(deep.sum(1), 1)[:, None]
    return np.where(M, ND.gaussian_filter1d(score, rows / 60, axis=0), 0.0)


def type_from_picture(name: str, rgba: np.ndarray, spec: Barbs, length: float, threshold: float = 0.0, turn_round: bool = False,
                      middle: bool = False, shadow: bool = True, radius=(1.2e-3, 0.15e-3), cup: float = 0.0, keep: bool = False) -> FeatherType:
    """From a (h, w, 4) picture of one feather (screen values, row 0 at the bottom), with its colours. ``keep``: with the photo itself,
    cut out, as its picture."""
    from scipy import ndimage as ND

    t = trace(rgba, threshold, turn_round, middle, shadow)
    step = max(1.0, t.length / 800.0)
    inside = ND.binary_erosion(t.mask, iterations=max(1, round(t.length / 400)))
    inside = inside if inside.any() else t.mask
    near = ND.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    solid = rgba[..., :3][near[0], near[1]]  # the feather's colours carried out past its rim, so no backdrop shows
    solid = ND.gaussian_filter(solid, (0.5 * step, 0.5 * step, 0.0))
    d = unit(np.gradient(t.shaft, axis=0))
    u_at = np.linspace(0.0, 1.0, STATIONS)

    def paint(uv):
        u = np.clip(uv[:, 0], 0.0, 1.0)
        at = np.column_stack([np.interp(u, u_at, t.shaft[:, k]) for k in range(2)])
        e = unit(np.column_stack([np.interp(u, u_at, d[:, k]) for k in range(2)]))
        at = at + (uv[:, 0] - u)[:, None] * t.length * e + uv[:, 1:] * t.length * np.column_stack([e[:, 1], -e[:, 0]])
        return np.column_stack([ND.map_coordinates(solid[..., k], [at[:, 1], at[:, 0]], order=1, mode="nearest") for k in range(3)])

    line = _stand(np.column_stack([t.shaft - t.shaft[0], np.zeros(STATIONS)]))
    ft = make_type(name, length, t.edges, spec, paint, even_line(line, STATIONS), radius, cup)
    return replace(ft, picture=feather_card.keep(_straightened(ft, t, cut_out(rgba, t.mask, shadow)))) if keep else ft


def _straightened(ft: FeatherType, t: Traced, own: np.ndarray) -> np.ndarray:
    """The photo's feather laid out along a straight shaft, as :mod:`feather_card` lays its pictures out."""
    from scipy import ndimage as ND

    low, high, half = feather_card.frame(ft)
    H = int(np.clip(t.length * (high - low), 256, 3072))
    W = max(32, 2 * round(H * half / (high - low)))
    u, x = low + (np.arange(H) + 0.5) / H * (high - low), ((np.arange(W) + 0.5) / W * 2.0 - 1.0) * half
    U, X = (v.ravel() for v in np.meshgrid(u, x, indexing="ij"))
    P3, up = np.column_stack([t.shaft, np.zeros(STATIONS)])[None], np.tile([0.0, 0.0, 1.0], (1, STATIONS, 1))
    at = on_shaft(P3, up, np.column_stack([U, X])[None], np.zeros(1))[0]
    solid = own[..., 3] > 0.3
    i = ND.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    rgb = np.where(solid[..., None], own[..., :3], own[..., :3][i[0], i[1]])
    got = [ND.map_coordinates(v, [at[:, 1], at[:, 0]], order=1, mode="constant").reshape(H, W) for v in (*np.moveaxis(rgb, -1, 0), own[..., 3])]
    return np.stack(got, -1)
