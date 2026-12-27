# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading a pattern of stones, scales or cobbles out of a picture (docs/PATTERNS.md): every one's outline and colours.

Dark seams say about where the stones are, and SAM (``models``), asked at each, says what the edge is. A stone is kept as a
middle and radii round it, the form ``character.stones`` grows and copies; people join, split, add and remove by click."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..character.stones import AROUND, SIDES, area_of
from . import models as M
from .outline import lab

LEAST = 60  # px: anything smaller is grain
FULL = 0.86  # a stone fills this much of its hull, or it is two stones or a seam
SURE = 0.55  # SAM's score under which an outline is not one
STONES_ACROSS = 11  # of the picture's stones in what SAM looks at at once
Progress = Callable[[float, str], None]


def _nothing(_done: float, _what: str) -> None:
    pass


def polar(mask: np.ndarray, corner=(0, 0)) -> dict | None:
    """A mask as {"at": [x, y], "r": radii} in the picture's pixels; ``corner``: where the mask's first pixel is."""
    from scipy.ndimage import distance_transform_edt, map_coordinates

    m = np.pad(np.asarray(mask, bool), 2)
    if m.sum() < 9:
        return None
    ys, xs = np.nonzero(m)
    mid = np.array([xs.mean(), ys.mean()])
    inside = distance_transform_edt(m)
    if not m[int(round(mid[1])), int(round(mid[0]))]:
        mid = np.array(np.unravel_index(inside.argmax(), m.shape))[::-1].astype(float)
    d = np.where(m, inside - 0.5, 0.5 - distance_transform_edt(~m))
    far = np.arange(0, np.hypot(*m.shape), 0.25)
    at = mid[None, None] + AROUND[:, None] * far[None, :, None]
    v = map_coordinates(d, [at[..., 1], at[..., 0]], order=1, mode="constant", cval=-9.0)
    out = v <= 0
    i = np.maximum(out.argmax(1), 1)
    rows = np.arange(SIDES)
    a, b = v[rows, i - 1], v[rows, i]
    r = far[i - 1] + 0.25 * np.clip(a / np.maximum(a - b, 1e-9), 0, 1)
    r = np.maximum(0.25 * np.roll(r, 1) + 0.5 * r + 0.25 * np.roll(r, -1), 0.7)
    r *= np.sqrt(m.sum() / area_of(r))
    return {"at": [float(mid[0] - 2 + corner[0]), float(mid[1] - 2 + corner[1])], "r": [float(x) for x in r]}


def _inside(s: dict, x, y) -> np.ndarray:
    dx, dy = np.asarray(x, float) - s["at"][0], np.asarray(y, float) - s["at"][1]
    at = np.arctan2(dy, dx) / (2 * np.pi) * SIDES
    i = np.floor(at).astype(int)
    t, r = at - i, np.asarray(s["r"], float)
    return np.hypot(dx, dy) <= (1 - t) * r[i % SIDES] + t * r[(i + 1) % SIDES]


def labels(stones: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """(h, w) int32: 0 between them, k + 1 where stone k is."""
    h, w = shape
    out = np.zeros((h, w), np.int32)
    for k, s in enumerate(stones):
        far = max(s["r"]) + 1
        x0, x1 = max(int(s["at"][0] - far), 0), min(int(s["at"][0] + far) + 2, w)
        y0, y1 = max(int(s["at"][1] - far), 0), min(int(s["at"][1] + far) + 2, h)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        part = out[y0:y1, x0:x1]
        part[_inside(s, xs, ys) & (part == 0)] = k + 1
    return out


def seams(rgb: np.ndarray, size: float) -> np.ndarray:
    """How much of a dark line each place is (0 none), for stones about ``size`` pixels across."""
    from scipy.ndimage import gaussian_filter, grey_closing

    g = gaussian_filter(lab(rgb)[..., 0], max(0.07 * size, 0.6))
    out = np.zeros_like(g)
    for k in (0.35, 0.7):
        n = max(int(k * size) | 1, 3)
        out += grey_closing(g, (n, n)) - g
    return out / (g + 0.1)


def size_of(rgb: np.ndarray, area: np.ndarray) -> float:
    """About how many pixels across the stones in ``area`` are: the size at which its seams lie the way seams do, a stone apart."""
    from scipy.ndimage import distance_transform_edt, maximum_filter

    side = np.sqrt(max(area.sum(), 1.0))
    best = (-np.inf, 0.08 * side)
    for size in np.geomspace(max(8.0, side / 45), side / 4, 12):
        v = seams(rgb, size)
        line = v > np.quantile(v[area], 0.72)
        d = distance_transform_edt(~line) * area
        top = (d == maximum_filter(d, max(int(0.6 * size), 3))) & (d > 0.12 * size)
        if top.sum() < 3:
            continue
        across = 2.4 * float(np.median(d[top]))
        score = -abs(np.log(across / size)) + 0.25 * float(v[line & area].mean() - v[~line & area].mean())
        best = max(best, (score, size))
    return float(best[1])


def _tried(rgb: np.ndarray, key: str, area: np.ndarray, tries: int = 24) -> float | None:
    """How large SAM finds the stones to be where it is asked here and there; None when it finds too few. Fine texture on a stone
    doesn't fool it as it does ``size_of``."""
    ys, xs = np.nonzero(area)
    wide = float(max(np.ptp(ys), np.ptp(xs)) + 1)
    got = []
    for i in np.random.default_rng(0).choice(len(ys), min(tries, len(ys)), replace=False):
        there = _ask(rgb, key, float(xs[i]), float(ys[i]), wide, area, wide / 6)
        if there:
            got.append(2 * np.sqrt(max(there, key=lambda g: g[0])[1].sum() / np.pi))
    return float(np.median(got)) if len(got) >= 4 else None


def _full(m: np.ndarray) -> float:
    """How much of its hull a mask fills."""
    from scipy.spatial import ConvexHull, QhullError

    ys, xs = np.nonzero(m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)))
    p = np.stack([xs, ys], 1).astype(float)
    p = np.concatenate([p + d for d in ((-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5))])
    try:
        return float(m.sum() / ConvexHull(p).volume)
    except QhullError:
        return 0.0


def _whole(m: np.ndarray) -> np.ndarray:
    """The largest piece of a mask without its hairs and holes."""
    from scipy.ndimage import binary_fill_holes, binary_opening, label

    m = binary_opening(m, iterations=1)
    lab_, n = label(m)
    if n > 1:
        m = lab_ == 1 + np.argmax(np.bincount(lab_.ravel())[1:])
    return binary_fill_holes(m)


def _ask(rgb: np.ndarray, key: str, x: float, y: float, side: float, area: np.ndarray, size: float) -> list[tuple[float, np.ndarray, tuple[int, int]]]:
    """What SAM says the stone at (x, y) is: [(score, mask, its corner)]. It looks at one tile of a fixed grid at a time, so
    that neighbours share its first, slow look."""
    h, w = rgb.shape[:2]
    side = int(min(max(side, 48), max(h, w)))
    step = side / 2
    x0 = int(np.clip(round(x / step - 1) * step, 0, max(w - side, 0)))
    y0 = int(np.clip(round(y / step - 1) * step, 0, max(h - side, 0)))
    near = rgb[y0 : y0 + side, x0 : x0 + side]
    nh, nw = near.shape[:2]
    tile = f"{key}/stones/{x0}/{y0}/{side}"
    seen = M.look(near, tile)
    p = np.array([[(x - x0) * M.SIDE / nw, (y - y0) * M.SIDE / nh]], np.float32)
    iou, masks = M._net("prompt_encoder_mask_decoder.onnx").run(["iou_scores", "pred_masks"], {  # type: ignore[attr-defined]
        "input_points": p[None, None], "input_labels": np.ones((1, 1, 1), np.int64), "input_boxes": np.zeros((1, 0, 4), np.float32), **seen})  # fmt: skip
    out = []
    for q, v in zip(iou[0, 0], masks[0, 0], strict=True):
        if q < SURE or (v > 0).sum() < 30:
            continue
        steady = (v > 1).sum() / max((v > -1).sum(), 1)
        if steady < 0.5:
            continue
        m = M.grown(v, nw, nh) > 0
        n = m.sum()
        edge = (m[0].any() and y0 > 0) or (m[-1].any() and y0 + nh < h) or (m[:, 0].any() and x0 > 0) or (m[:, -1].any() and x0 + nw < w)
        if edge or n < max(LEAST, 0.03 * size * size) or n > 12 * size * size or (area[y0 : y0 + nh, x0 : x0 + nw][m]).mean() < 0.7:
            continue
        ys, xs = np.nonzero(m)
        a, b = (ys.min(), xs.min()), (ys.max() + 1, xs.max() + 1)
        m = _whole(np.pad(m[a[0] : b[0], a[1] : b[1]], 1))[1:-1, 1:-1]
        full = _full(m) if m.any() else 0.0
        if full >= FULL:
            out.append((float(q * full * steady**0.5), m, (x0 + int(a[1]), y0 + int(a[0]))))
    return out


def _rest(rgb, area, taken: np.ndarray, size: float) -> list[np.ndarray]:
    """What lies between dark seams where nothing was found yet: boolean pictures."""
    from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, label, maximum_filter, watershed_ift

    v = seams(rgb, size)
    left = area & ~binary_dilation(taken > 0, iterations=1)
    line = np.quantile(v[area], 0.75)
    d = distance_transform_edt(left & (v < line))
    top = (d == maximum_filter(d, max(int(0.55 * size), 3))) & (d > 0.13 * size)
    marks, n = label(top)
    if not n:
        return []
    marks = marks.astype(np.int32)
    marks[~left] = -1
    got = watershed_ift((np.clip(v / max(4 * line, 1e-6), 0, 1) * 60000).astype(np.uint16), marks)
    out = []
    for k in range(1, n + 1):
        m = binary_opening((got == k) & (v < 1.5 * line) & left, iterations=max(int(0.06 * size), 1))
        if m.sum() > max(LEAST, 0.08 * size * size):
            m = _whole(m)
            if m.any() and _full(m) > 0.8:
                out.append(m)
    return out


def read(rgb: np.ndarray, key: str, area: np.ndarray, size: float = 0.0, progress: Progress = _nothing) -> tuple[list[dict], float]:
    """Every stone inside the mask ``area``: ([{"at", "r", "by"}], about how many pixels across they are). ``size``: that size, when it is
    known. ``by``: "sam", or "seams" for the ones only their dark borders show, which want a look."""
    from scipy.ndimage import distance_transform_edt, maximum_filter

    area = np.asarray(area, bool)
    if area.sum() < 4 * LEAST:
        raise ValueError("circle a larger part of the picture")
    progress(0.0, "Looking for seams")
    given = size > 0
    size = float(size) if given else _tried(rgb, key, area) or size_of(rgb, area)
    h, w = area.shape
    found: list = []
    taken, known = np.zeros((h, w), np.int32), np.zeros((h, w), np.int32)
    for turn in range(2):
        v = seams(rgb, size)
        line = np.quantile(v[area], 0.75)
        free = area & (taken == 0)
        d = distance_transform_edt(free & (v < line))
        top = (d == maximum_filter(d, max(int((0.5 if turn == 0 else 0.35) * size), 3))) & (d > (0.1 if turn == 0 else 0.07) * size)
        asks = np.argwhere(top)
        if turn == 0 or len(found) < 0.5 * area.sum() / size**2:  # an even grid too: seams don't show everywhere
            g = np.mgrid[size / 3 : h : 0.8 * size, size / 3 : w : 0.8 * size].reshape(2, -1).T.astype(int)
            asks = np.concatenate([asks, g[free[g[:, 0], g[:, 1]]]])
        side = STONES_ACROSS * size
        order = np.lexsort((np.round(asks[:, 1] / (side / 2)), np.round(asks[:, 0] / (side / 2))))  # tile by tile
        for i, (y, x) in enumerate(asks[order].tolist()):
            if i % 8 == 0:
                progress(0.05 + 0.45 * (turn + i / len(asks)), f"Outlining stones, {'first' if turn == 0 else 'second'} pass")
            if known[y, x] >= 2:  # two clicks have shown what is here
                continue
            for one in _ask(rgb, key, float(x), float(y), side, area, size):
                found.append(one)
                _s, m, (x0, y0) = one
                known[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]] += m
        stones, taken = _sorted_out(found, (h, w))
        if turn == 0 and len(stones) > 8 and not given:
            size = float(np.median([2 * np.sqrt(m.sum() / np.pi) for m, _c in stones]))
    out = [{**p, "by": "sam"} for m, c in stones if (p := polar(m, c)) is not None]
    progress(0.95, "Filling in between")
    for m in _rest(rgb, area, taken, size):
        ys, xs = np.nonzero(m)
        p = polar(m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], (int(xs.min()), int(ys.min())))
        if p is not None:
            out.append({**p, "by": "seams"})
    progress(1.0, "")
    return out, size


def _sorted_out(found: list, shape: tuple[int, int]) -> tuple[list, np.ndarray]:
    """Of all the outlines SAM gave, the best for each place. One that holds several good smaller ones is a group, not a stone."""
    order = sorted(range(len(found)), key=lambda i: -found[i][0])
    first: list[int] = []  # one of each: many clicks give the same outline
    boxes = []
    for i in order:
        _s, m, (x, y) = found[i]
        h, w = m.shape
        n = m.sum()
        same = False
        for j, (x2, y2, w2, h2, n2) in zip(first, boxes, strict=True):
            if not (0.7 < n / n2 < 1.43) or max(x, x2) >= min(x + w, x2 + w2) or max(y, y2) >= min(y + h, y2 + h2):
                continue
            if _common(found[i], found[j]) > 0.7 * max(n, n2):
                same = True
                break
        if not same:
            first.append(i)
            boxes.append((x, y, w, h, n))
    areas = {i: int(found[i][1].sum()) for i in first}
    keep = []
    for i in first:
        inside, held = 0, 0
        for j in first:
            if areas[j] < 0.6 * areas[i] and found[j][0] > 0.8 * found[i][0]:
                c = _common(found[i], found[j])
                if c > 0.85 * areas[j]:
                    inside += 1
                    held += c
        if inside < 2 or held < 0.45 * areas[i]:
            keep.append(i)
    taken = np.zeros(shape, np.int32)
    out = []
    for i in keep:
        _s, m, (x, y) = found[i]
        there = taken[y : y + m.shape[0], x : x + m.shape[1]]
        over = m & (there > 0)
        if over.sum() > 0.2 * areas[i]:
            continue
        m = _whole(np.pad(m & (there == 0), 1))[1:-1, 1:-1]
        if m.sum() < LEAST:
            continue
        out.append((m, (x, y)))
        there[m] = len(out)
    return out, taken


def _common(a, b) -> int:
    (_s, m, (x, y)), (_t, n, (u, v)) = a, b
    x0, y0, x1, y1 = max(x, u), max(y, v), min(x + m.shape[1], u + n.shape[1]), min(y + m.shape[0], v + n.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0
    return int((m[y0 - y : y1 - y, x0 - x : x1 - x] & n[y0 - v : y1 - v, x0 - u : x1 - u]).sum())


# -- by hand ----------------------------------------------------------------------------------------------------------
def at(stones: list[dict], x: float, y: float) -> int | None:
    """Which stone is there."""
    return next((k for k, s in enumerate(stones) if _inside(s, x, y)), None)


def _mask(s: dict, shape) -> np.ndarray:
    return labels([s], shape) > 0


def add(rgb: np.ndarray, key: str, stones: list[dict], x: float, y: float, size: float) -> list[dict]:
    """The stone clicked at (x, y) outlined, over what was there."""
    h, w = rgb.shape[:2]
    whole = np.ones((h, w), bool)
    got = [g for k in (STONES_ACROSS, 5) for g in _ask(rgb, key, x, y, k * size, whole, size)]
    got = [g for g in got if (c := g[2]) is not None and 0 <= int(y) - c[1] < g[1].shape[0] and 0 <= int(x) - c[0] < g[1].shape[1] and g[1][int(y) - c[1], int(x) - c[0]]]
    if not got:
        raise ValueError("no stone's edge was found there: draw round it instead")
    # near the usual size counts as much as SAM's own score
    score, m, c = max(got, key=lambda g: g[0] - 0.25 * abs(np.log(2 * np.sqrt(g[1].sum() / np.pi) / size)))
    return _put(stones, m, c, (h, w))


def draw(stones: list[dict], ring, shape: tuple[int, int]) -> list[dict]:
    """A stone drawn by hand: ``ring`` [(x, y)]."""
    from .outline import filled

    m = filled([np.asarray(ring, float)], shape) > 0.5
    if m.sum() < 9:
        raise ValueError("draw round the whole stone")
    ys, xs = np.nonzero(m)
    return _put(stones, m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], (int(xs.min()), int(ys.min())), shape)


def _put(stones, m, corner, shape) -> list[dict]:
    new = polar(m, corner)
    if new is None:
        raise ValueError("that is too small for a stone")
    on, out = _mask(new, shape), []
    for s in stones:
        old = _mask(s, shape)
        over = (old & on).sum()
        if over > 0.5 * old.sum():
            continue
        if over > 0.05 * old.sum():
            left = _whole(old & ~on)
            s = {**(polar(left) or s), "by": s.get("by", "hand")}
        out.append(s)
    return [*out, {**new, "by": "hand"}]


def join(stones: list[dict], these: list[int], shape: tuple[int, int]) -> list[dict]:
    """Several stones made one, with the seam between them."""
    from scipy.ndimage import binary_closing

    these = sorted(set(these))
    if len(these) < 2:
        raise ValueError("choose two stones or more")
    m = np.isin(labels(stones, shape), [k + 1 for k in these])
    n = 2
    while n < 64:
        c = binary_closing(np.pad(m, n + 1), iterations=n)[n + 1 : -n - 1, n + 1 : -n - 1]
        from scipy.ndimage import label

        if label(c)[1] == 1:
            break
        n *= 2
    else:
        raise ValueError("those stones are not beside each other")
    new = polar(_whole(c))
    if new is None:
        raise ValueError("those stones do not join into one")
    return [s for k, s in enumerate(stones) if k not in these] + [{**new, "by": "hand"}]


def split(stones: list[dict], a, b, shape: tuple[int, int], gap: float = 2.0) -> list[dict]:
    """Cuts every stone the line from ``a`` to ``b`` goes right through."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    way = b - a
    long = np.hypot(*way)
    if long < 2:
        raise ValueError("draw a line across the stone")
    n = np.array([-way[1], way[0]]) / long
    out, cut = [], 0
    for s in stones:
        m = _mask(s, shape)
        ys, xs = np.nonzero(m)
        far = (xs - a[0]) * n[0] + (ys - a[1]) * n[1]
        t = ((xs - a[0]) * way[0] + (ys - a[1]) * way[1]) / long**2
        on = np.abs(far) < 1
        parts = []
        # the line must reach from one side of it to the other, near enough
        if on.any() and t[on].min() > -0.15 and t[on].max() < 1.15 and min((far > 0).sum(), (far < 0).sum()) > 0.08 * len(xs):
            for side in (far > 0.5 * gap, far < -0.5 * gap):
                half = np.zeros(shape, bool)
                half[ys[side], xs[side]] = True
                parts.append(polar(_whole(half)) if side.sum() > 12 else None)
        whole = [p for p in parts if p is not None]
        if len(whole) == 2:
            out += [{**p, "by": "hand"} for p in whole]
            cut += 1
        else:
            out.append(s)
    if not cut:
        raise ValueError("the line must cross a stone from side to side")
    return out


# -- what they are like -----------------------------------------------------------------------------------------------
def gap_of(stones: list[dict], shape: tuple[int, int]) -> float:
    """The usual width of the seams, in pixels: from rim to the nearest other rim, where the neighbour is close."""
    from scipy.spatial import KDTree

    if len(stones) < 2:
        return 0.0
    rim = np.concatenate([np.asarray(s["at"]) + AROUND * np.asarray(s["r"])[:, None] for s in stones])
    who = np.repeat(np.arange(len(stones)), SIDES)
    size = np.repeat([np.mean(s["r"]) for s in stones], SIDES)
    far, near = KDTree(rim).query(rim, min(3 * SIDES // 2, len(rim)))
    far = np.where(who[near] == who[:, None], np.inf, far).min(1)
    close = far < 0.35 * size  # (further off a neighbour is missing, not a wide seam)
    return float(np.quantile(far[close], 0.25)) if close.any() else 0.0  # (where one stone was missed the rest stand far apart)


def colours(rgb: np.ndarray, stones: list[dict]) -> np.ndarray:
    """(n, 3, 3) linear: what most of each stone is, its bands and its lightest lines, with the picture's light and shade taken out."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    if not stones:
        return np.zeros((0, 3, 3))
    h, w = rgb.shape[:2]
    who = labels(stones, (h, w))
    c = lab(rgb)
    on = who > 0
    size = 2 * np.median([np.mean(s["r"]) for s in stones])
    blur = lambda a: gaussian_filter(a, 2.0 * size)  # noqa: E731
    light = blur(np.where(on, c[..., 0], 0)) / np.maximum(blur(on.astype(np.float32)), 1e-3)
    even = c.copy()
    even[..., 0] = c[..., 0] - 0.7 * (light - np.median(light[on]))
    inner = who * binary_erosion(who > 0, iterations=max(int(0.05 * size), 1))
    out = np.zeros((len(stones), 3, 3))
    for k in range(len(stones)):
        x0, y0 = (int(max(stones[k]["at"][i] - max(stones[k]["r"]) - 1, 0)) for i in (0, 1))
        x1, y1 = (int(stones[k]["at"][i] + max(stones[k]["r"]) + 2) for i in (0, 1))
        mine = inner[y0:y1, x0:x1] == k + 1
        if mine.sum() < 9:
            mine = who[y0:y1, x0:x1] == k + 1
        px = even[y0:y1, x0:x1][mine]
        if not len(px):
            px = even[on]
        top = np.quantile(px[:, 0], 0.95)  # what shines tells nothing of the stone
        dull = px[px[:, 0] <= top] if (px[:, 0] <= top).sum() > 4 else px
        mid = np.median(dull, 0)
        far = np.linalg.norm((dull - mid) * [0.6, 2, 2], axis=1)
        other = dull[far >= np.quantile(far, 0.85)]
        out[k] = mid, np.median(other, 0), np.median(dull[dull[:, 0] >= np.quantile(dull[:, 0], 0.9)], 0)
    return np.clip(_from_lab(out), 0.003, 0.95)


def _from_lab(c: np.ndarray) -> np.ndarray:
    m2 = np.array([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728], [1, -0.0894841775, -1.2914855480]])
    m1 = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965], [-0.0041960863, -0.7034186147, 1.7076147010]])
    return (c @ m2.T) ** 3 @ m1.T
