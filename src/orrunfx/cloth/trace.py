# SPDX-License-Identifier: GPL-3.0-or-later
"""Image to pattern: trace the pieces in a picture (a scanned or photographed pattern sheet, a garment laid
flat, a drawing) into panel outlines with straight and curved edges. No AI: it reads shapes, not meaning.

The background is the colour round the picture's border; every blob that differs from it is a piece. Each
piece's outline is followed pixel by pixel, smoothed, cut at its corners, and each stretch between two
corners becomes one edge: a straight line, or one cubic Bézier when it bends (split again where one curve
cannot follow it). An agent that can see may then name the pieces, sew them (``auto_sew``) and place them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CORNER_DEG = 35.0  # a turn sharper than this along the outline is a corner (an edge ends there)


class TraceError(ValueError):
    pass


@dataclass
class Piece:
    outline: list[tuple[float, float]]  # (u, v) metres, counter-clockwise, centred on the piece's middle
    curves: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    centre: tuple[float, float] = (0.0, 0.0)  # where its middle sits in the picture, metres (v up)
    size: tuple[float, float] = (0.0, 0.0)
    holes: int = 0  # holes inside the piece the trace left out


def load_rgb(path: str) -> np.ndarray:
    """(H, W, 3) floats 0..1 from any picture Qt reads (PNG, JPEG, BMP, WebP...). Transparent pixels read as
    white, so a cut-out on a clear background traces like one on paper."""
    from PySide6.QtGui import QColor, QImage, QPainter

    from ..render.preview import ensure_qt

    ensure_qt()
    img = QImage(str(path))
    if img.isNull():
        raise TraceError(f"could not read a picture from {path!r}")
    flat = QImage(img.size(), QImage.Format_RGB888)
    flat.fill(QColor(255, 255, 255))
    p = QPainter(flat)
    p.drawImage(0, 0, img)
    p.end()
    w, h, bpl = flat.width(), flat.height(), flat.bytesPerLine()
    a = np.frombuffer(flat.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, : 3 * w]
    return a.reshape(h, w, 3).astype(np.float32) / 255.0


def mask_of(rgb: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """True where a piece is: pixels whose colour differs from the border's by more than ``threshold``
    (0..1 colour distance; None picks it from the picture, between the background and the pieces)."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=2)
    if threshold is None:
        noise = float(np.percentile(np.linalg.norm(border - bg, axis=1), 95))
        fg = dist[dist > noise + 0.04]
        threshold = max(noise + 0.04, 0.5 * float(np.median(fg))) if fg.size else noise + 0.04
    return dist > threshold


def _boundary(mask: np.ndarray) -> np.ndarray:
    """The outer outline of one blob as (x, y) pixel-corner points in order (square tracing on the pixel
    grid's corners, so a one-pixel blob still has a 1x1 outline)."""
    h, w = mask.shape
    m = np.zeros((h + 2, w + 2), bool)
    m[1:-1, 1:-1] = mask
    ys, xs = np.nonzero(m)
    y0 = ys.min()
    x0 = xs[ys == y0].min()
    # walk the cracks between filled and empty pixels with the blob on the right
    start = (x0, y0)  # top-left corner of the top-left pixel
    pt, d = start, (1, 0)  # moving right along its top edge
    pts = [start]
    filled = lambda x, y: m[y, x] if 0 <= x < w + 2 and 0 <= y < h + 2 else False
    for _ in range(4 * (h + 2) * (w + 2)):
        x, y = pt
        # the two pixels ahead of corner (x, y) in direction d: left-hand and right-hand
        dx, dy = d
        if d == (1, 0):
            right, left = filled(x, y), filled(x, y - 1)
        elif d == (0, 1):
            right, left = filled(x - 1, y), filled(x, y)
        elif d == (-1, 0):
            right, left = filled(x - 1, y - 1), filled(x - 1, y)
        else:
            right, left = filled(x, y - 1), filled(x - 1, y - 1)
        # the blob stays on the right (y down): turn left into a filled left-hand pixel, go on along a filled
        # right-hand one, else turn right round the blob's corner
        if left:
            d = (dy, -dx)
        elif not right:
            d = (-dy, dx)
        dx, dy = d
        pt = (x + dx, y + dy)
        if pt == start:
            break
        pts.append(pt)
    return np.array(pts, float) - 1.0  # undo the padding


def _smooth(p: np.ndarray, k: int) -> np.ndarray:
    if k < 1 or len(p) < 2 * k + 3:
        return p
    ext = np.concatenate([p[-k:], p, p[:k]])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(ext[:, i], ker, mode="valid") for i in range(2)], 1)


def _dp(p: np.ndarray, tol: float) -> list[int]:
    """Douglas-Peucker on an open run: indices kept."""
    keep = [0, len(p) - 1]
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        ab = p[b] - p[a]
        n = float(np.hypot(*ab))
        seg = p[a + 1 : b] - p[a]
        dist = np.abs(seg[:, 0] * ab[1] - seg[:, 1] * ab[0]) / n if n > 1e-12 else np.hypot(seg[:, 0], seg[:, 1])
        i = int(np.argmax(dist))
        if dist[i] > tol:
            keep.append(a + 1 + i)
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(keep)


def _corners(p: np.ndarray, tol: float) -> list[int]:
    """Indices of corners on a closed outline: points where it turns sharper than CORNER_DEG over a short
    reach. At least three, spread round the piece, so the outline makes a panel."""
    n = len(p)
    reach = max(2, round(3 * tol / max(float(np.mean(np.hypot(*(np.roll(p, -1, 0) - p).T))), 1e-9)))
    a, b = p - np.roll(p, reach, 0), np.roll(p, -reach, 0) - p
    ang = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    cand = [i for i in range(n) if ang[i] > CORNER_DEG and ang[i] >= ang[(i - 1) % n] and ang[i] >= ang[(i + 1) % n]]
    out: list[int] = []
    for i in sorted(cand, key=lambda i: -ang[i]):  # strongest first, one per reach
        if all(min(abs(i - j), n - abs(i - j)) > reach for j in out):
            out.append(i)
    if not out:  # a round piece: split it in four
        return [k * n // 4 for k in range(4)]
    out.sort()
    while len(out) < 4:  # keep every real corner; split the longest smooth run until the piece has four edges
        runs = [((out[(i + 1) % len(out)] - out[i]) % n or n, i) for i in range(len(out))]
        length, i = max(runs)
        out.append((out[i] + length // 2) % n)
        out.sort()
    return out


def _fit_bezier(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares cubic through ``q`` with its ends fixed: (c1, c2, worst distance)."""
    t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t /= max(t[-1], 1e-12)
    a, b = q[0], q[-1]
    b1, b2 = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2
    rhs = q - np.outer((1 - t) ** 3, a) - np.outer(t**3, b)
    A = np.stack([b1, b2], 1)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    c1, c2 = sol
    from .pattern import _bezier

    dense = _bezier(a, c1, c2, b, np.linspace(0, 1, max(64, 4 * len(q))))
    err = float(np.linalg.norm(q[:, None, :] - dense[None], axis=2).min(1).max())
    return c1, c2, err


def _edges(p: np.ndarray, tol: float, corners: list[int]) -> tuple[list[np.ndarray], list]:
    """Cut the closed outline at its corners; each run becomes a straight edge or Bézier edges.
    Returns outline points and curve rows (edge index, c1 u, c1 v, c2 u, c2 v)."""
    n = len(p)
    pts: list[np.ndarray] = []
    curves: list = []
    for k, c in enumerate(corners):
        nxt = corners[(k + 1) % len(corners)]
        idx = np.arange(c, nxt + (n if nxt <= c else 0) + 1) % n
        run = p[idx]
        stack = [run]
        while stack:
            q = stack.pop(0)
            chord = q[-1] - q[0]
            seg = q - q[0]
            cn = float(np.hypot(*chord))
            off = np.abs(seg[:, 0] * chord[1] - seg[:, 1] * chord[0]) / cn if cn > 1e-12 else np.hypot(*seg.T)
            if len(q) < 4 or float(off.max()) <= tol:
                pts.append(q[0])
                continue
            c1, c2, err = _fit_bezier(q)
            if err <= tol or len(q) < 8:
                curves.append((len(pts), *c1, *c2))
                pts.append(q[0])
                continue
            mid = int(np.argmax(off))
            mid = min(max(mid, 2), len(q) - 3)
            stack[0:0] = [q[: mid + 1], q[mid:]]
    return pts, curves


def trace(rgb: np.ndarray, width: float, threshold: float | None = None, detail: float = 0.003,
          min_area: float = 0.002) -> tuple[list[Piece], list[str]]:  # fmt: skip
    """Pieces in a picture ``width`` metres across. ``detail``: how closely edges follow the outline (m).
    ``min_area``: smaller blobs (m²) are specks, not pieces. Pieces come largest first."""
    from scipy import ndimage

    if not (width > 0):
        raise TraceError("width must be the picture's real width in metres, more than 0")
    h, w, _ = rgb.shape
    if min(h, w) < 16:
        raise TraceError("the picture is too small to trace (at least 16 pixels each way)")
    mpp = float(width) / w  # metres per pixel
    ink = mask_of(rgb, threshold)
    # fill first, so a piece drawn as a thin outline survives the opening that clears specks and stray lines
    mask = ndimage.binary_opening(ndimage.binary_fill_holes(ink), iterations=1)
    labels, n = ndimage.label(mask)
    notes: list[str] = []
    if n == 0:
        raise TraceError("found no pieces: the picture looks like one colour (pieces must differ from the "
                         "background round its border)")  # fmt: skip
    areas = ndimage.sum(mask, labels, range(1, n + 1)) * mpp * mpp
    order = [i + 1 for i in np.argsort(-areas) if areas[i] >= min_area]
    if not order:
        raise TraceError(f"every piece found is smaller than min_area ({min_area} m²): give the picture's real "
                         "width, or lower min_area")  # fmt: skip
    if len(order) < n:
        notes.append(f"left out {n - len(order)} specks smaller than {min_area} m²")
    tol_px = max(detail / mpp, 0.75)
    out = []
    for lab in order:
        filled = ndimage.binary_fill_holes(labels == lab)
        inside = ndimage.binary_erosion(filled, iterations=2)
        gaps = ndimage.binary_opening(inside & ~ink, iterations=2)  # a hole, not the paper inside an outline drawing
        holes = int(ndimage.label(gaps)[1]) if (inside & ink).sum() > 0.5 * inside.sum() else 0
        bnd = _boundary(filled)
        bnd = _smooth(bnd, max(1, round(min(tol_px, 6))))
        # resample to an even spacing about a pixel apart, then work in metres with v up
        seg = np.hypot(*np.diff(np.vstack([bnd, bnd[:1]]), axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        m = max(16, int(s[-1]))
        ss = np.linspace(0, s[-1], m, endpoint=False)
        loop = np.vstack([bnd, bnd[:1]])
        res = np.stack([np.interp(ss, s, loop[:, i]) for i in range(2)], 1)
        uv = np.stack([res[:, 0], h - res[:, 1]], 1) * mpp
        from .pattern import polygon_area

        if polygon_area(uv) < 0:
            uv = uv[::-1]
        corners = _corners(uv, detail)
        pts, curves = _edges(uv, detail, corners)
        P = np.array(pts)
        lo, hi = uv.min(0), uv.max(0)
        mid = (lo + hi) / 2
        P -= mid
        curves = [(e, c1u - mid[0], c1v - mid[1], c2u - mid[0], c2v - mid[1]) for e, c1u, c1v, c2u, c2v in curves]
        r = lambda x: round(float(x), 5)
        out.append(Piece([(r(a), r(b)) for a, b in P], [(int(e), *map(r, rest)) for e, *rest in curves],
                         (r(mid[0]), r(mid[1])), (r(hi[0] - lo[0]), r(hi[1] - lo[1])), holes))  # fmt: skip
        if holes:
            notes.append(f"piece {len(out)} has {holes} hole(s) inside it; traced without them (add_hole for "
                         "small square ones)")  # fmt: skip
    return out, notes
