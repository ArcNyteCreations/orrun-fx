# SPDX-License-Identifier: GPL-3.0-or-later
"""Masks and outlines: following an edge at the photo's own size, everything of one colour, and closed rings round a mask."""

from __future__ import annotations

import functools

import numpy as np


def read(path: str) -> np.ndarray:
    """A photo as (h, w, 3) uint8 sRGB, turned the way it was held (EXIF), its own colour profile applied. Raises OSError."""
    from PySide6.QtGui import QColorSpace, QImage, QImageReader

    r = QImageReader(str(path))
    r.setAutoTransform(True)
    r.setAllocationLimit(1024)  # MB: a 100 megapixel photo is fine
    im = r.read()
    if im.isNull():
        raise OSError(f"can't read the photo {path}: {r.errorString()}")
    srgb = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    if im.colorSpace().isValid() and im.colorSpace() != srgb:
        im.convertToColorSpace(srgb)
    im = im.convertToFormat(QImage.Format.Format_RGB888)
    h, w = im.height(), im.width()
    return np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * h).reshape(h, -1)[:, : 3 * w].reshape(h, w, 3).copy()


def lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> Oklab (Ottosson 2020) as float32, where equal steps look about equally far apart; lightness runs 0 to 1."""
    lin = _LINEAR[rgb]
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    return np.cbrt(lin @ m1.T) @ m2.T


_C = np.arange(256) / 255.0
_LINEAR = np.where(_C <= 0.04045, _C / 12.92, ((_C + 0.055) / 1.055) ** 2.4).astype(np.float32)


def follow_edges(value: np.ndarray, rgb: np.ndarray, radius: int, eps: float = 1e-4) -> np.ndarray:
    """A soft mask ``value`` (0..1) whose edge is moved onto the photo's own edges within ``radius`` pixels: the guided filter
    with a colour guide (He, Sun and Tang 2013)."""
    from scipy.ndimage import uniform_filter

    if radius < 1:
        return value
    band = (uniform_filter(value.astype(np.float32), 4 * radius + 1) % 1.0 > 1e-3)  # only near the edge is there something to do
    if not band.any():
        return value
    ys, xs = np.flatnonzero(band.any(1)), np.flatnonzero(band.any(0))
    pad = 3 * radius
    y0, y1, x0, x1 = max(ys[0] - pad, 0), ys[-1] + pad + 1, max(xs[0] - pad, 0), xs[-1] + pad + 1
    I, p = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0, value[y0:y1, x0:x1].astype(np.float32)
    box = lambda a: uniform_filter(a, 2 * radius + 1)  # noqa: E731
    m = np.stack([box(I[..., c]) for c in range(3)], -1)
    mp = box(p)
    cov = np.stack([box(I[..., c] * p) - m[..., c] * mp for c in range(3)], -1)
    S = np.empty((*p.shape, 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            S[..., a, b] = S[..., b, a] = box(I[..., a] * I[..., b]) - m[..., a] * m[..., b]
        S[..., a, a] += eps
    k = np.linalg.solve(S.astype(np.float64), cov[..., None].astype(np.float64))[..., 0].astype(np.float32)
    off = mp - (k * m).sum(-1)
    out = value.astype(np.float32).copy()
    out[y0:y1, x0:x1] = sum(box(k[..., c]) * I[..., c] for c in range(3)) + box(off)
    return np.clip(out, 0.0, 1.0)


def same_colour(rgb: np.ndarray, yes, no=(), reach: float = 0.1, size: int = 2) -> np.ndarray:
    """0..1, over a half where the photo looks like one of the places ``yes`` (pixels) more than like any of ``no``, and no
    further from it than ``reach`` in Oklab."""
    L = lab(rgb)
    h, w = L.shape[:2]

    def kind(px):
        x, y = int(np.clip(px[0], 0, w - 1)), int(np.clip(px[1], 0, h - 1))
        return np.median(L[max(y - size, 0) : y + size + 1, max(x - size, 0) : x + size + 1].reshape(-1, 3), 0)

    far = lambda pts: functools.reduce(np.minimum, (np.linalg.norm(L - kind(p), axis=-1) for p in pts))  # noqa: E731
    d = far(yes)
    limit = np.full((h, w), reach, np.float32)
    if len(no):
        away = far(no)
        limit = np.minimum(limit, 0.5 * (d + away))  # half way between the two kinds
    return np.clip(0.5 + (limit - d) / max(0.2 * reach, 1e-6), 0.0, 1.0).astype(np.float32)


# -- rings --------------------------------------------------------------------------------------------------------------------
_T, _R, _B, _L = 0, 1, 2, 3  # a square's sides; its corners count tl 1, tr 2, br 4, bl 8; what is inside lies to the left
_WAYS = {1: ((_L, _T),), 2: ((_T, _R),), 3: ((_L, _R),), 4: ((_R, _B),), 5: ((_L, _T), (_R, _B)), 6: ((_T, _B),), 7: ((_L, _B),), 8: ((_B, _L),),
         9: ((_B, _T),), 10: ((_T, _R), (_B, _L)), 11: ((_B, _R),), 12: ((_R, _L),), 13: ((_R, _T),), 14: ((_T, _L),),
         16 + 5: ((_R, _T), (_L, _B)), 16 + 10: ((_T, _L), (_B, _R))}  # fmt: skip


def rings(value: np.ndarray, level: float = 0.5, smallest: float = 0.0, slack: float = 0.05) -> list[np.ndarray]:
    """Closed outlines (n, 2) (column, row) round where ``value`` is over ``level``, by marching squares. They never cross; a ring
    inside another is a hole. ``smallest``: rings with less area are left out. ``slack``: how far (in steps of the grid) a point may
    be off the line its neighbours make and still be dropped."""
    v = np.pad(np.where(np.isfinite(value), value, -1e9).astype(np.float64) - level, 1, constant_values=-1.0)
    v[v == 0] = 1e-12
    h, w = v.shape
    on = v > 0
    case = on[:-1, :-1] * 1 + on[:-1, 1:] * 2 + on[1:, 1:] * 4 + on[1:, :-1] * 8
    ys, xs = np.nonzero((case > 0) & (case < 15))
    if not len(ys):
        return []
    c = case[ys, xs].astype(int)
    saddle = (c == 5) | (c == 10)
    mid = np.clip(v[ys, xs], -1, 1) + np.clip(v[ys, xs + 1], -1, 1) + np.clip(v[ys + 1, xs], -1, 1) + np.clip(v[ys + 1, xs + 1], -1, 1)
    c = c + 16 * (saddle & (mid > 0))
    side = np.stack([ys * w + xs, h * w + ys * w + xs + 1, (ys + 1) * w + xs, h * w + ys * w + xs], 1)  # each side's own number
    a, b = [], []
    for k, ways in _WAYS.items():
        at = np.flatnonzero(c == k)
        for s, e in ways:
            a.append(side[at, s])
            b.append(side[at, e])
    a, b = np.concatenate(a), np.concatenate(b)
    ids = np.sort(a)
    order = np.argsort(a)
    after = np.searchsorted(ids, b)[order]
    flat = ids < h * w
    n = np.where(flat, ids, ids - h * w)
    y, x = n // w, n % w
    p, q = v[y, x], np.where(flat, v[y, np.minimum(x + 1, w - 1)], v[np.minimum(y + 1, h - 1), x])
    t = np.clip(p / (p - q), 1e-3, 1 - 1e-3)
    P = np.stack([x + np.where(flat, t, 0.0) - 1.0, y + np.where(flat, 0.0, t) - 1.0], 1)
    todo, nxt, out = np.ones(len(ids), bool), after.tolist(), []
    for start in range(len(nxt)):
        if not todo[start]:
            continue
        ring, i = [], start
        while todo[i]:
            todo[i] = False
            ring.append(i)
            i = nxt[i]
        r = P[ring]
        if len(r) >= 3 and abs(area(r)) >= max(smallest, 1e-9):
            r = thinned(r, slack)
            if len(r) >= 3:
                out.append(r)
    return out


def area(ring: np.ndarray) -> float:
    q = np.roll(ring, -1, 0)
    return 0.5 * float((ring[:, 0] * q[:, 1] - q[:, 0] * ring[:, 1]).sum())


def thinned(r: np.ndarray, slack: float) -> np.ndarray:
    """Without the points that say nothing: every second one goes while it is within ``slack`` of the line between its neighbours."""
    for _ in range(4):
        n = len(r)
        if slack <= 0 or n < 8:
            break
        a, b = np.roll(r, 1, 0), np.roll(r, -1, 0)
        d = b - a
        off = np.abs(d[:, 0] * (r[:, 1] - a[:, 1]) - d[:, 1] * (r[:, 0] - a[:, 0])) / np.maximum(np.hypot(*d.T), 1e-12)
        drop = (off < slack) & (np.arange(n) % 2 == 1)
        if n % 2:
            drop[-1] = False
        if not drop.any() or n - drop.sum() < 4:
            break
        r = r[~drop]
    return r


def filled(rs, shape: tuple[int, int]) -> np.ndarray:
    """Rings given in pixels of a picture (h, w) as a soft mask: how much of each pixel is inside, 0..1 (even-odd)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF

    im = QImage(shape[1], shape[0], QImage.Format.Format_Grayscale8)
    im.fill(0)
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    for r in rs:
        if len(r) >= 3:
            path.addPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in r]))
            path.closeSubpath()
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillPath(path, QColor(255, 255, 255))
    p.end()
    return np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * shape[0]).reshape(shape[0], -1)[:, : shape[1]].astype(np.float32) / 255.0
