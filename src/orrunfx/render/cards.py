# SPDX-License-Identifier: GPL-3.0-or-later
"""See-through cards (lashes, brows, hair with a picture of colour and opacity) for Rendered's moving view, which reads no
pictures: each card cut into small triangles, and only those kept that the picture covers. The still view and Render Image
draw the card itself."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

FINEST = 7.0e-5  # metres a cut triangle's side is, where the count allows (a brow hair is about as wide: coarser, and hairs are dots)
MOST = 1_200_000  # triangles of a card, the clear ones gone
TONES = 6  # colours a card keeps


_KEPT: OrderedDict = OrderedDict()  # cards already cut: a pose moves the pieces, it doesn't cut them again
_KEEP = 16


def cut_out(pts, tris, uv, src: tuple, wrap: int) -> list[tuple[np.ndarray, tuple[float, ...]]]:
    """[(corners (n, 3, 3), their linear colour)] of the card's covered parts. Where the picture is half clear, half the
    triangles stay."""
    t = np.asarray(tris, np.int64)
    p, at = np.asarray(pts, np.float64)[t], np.asarray(uv, np.float64)[t]
    size = round(4.0 * np.log2(max(_longest(p).max(), 1e-9))) if len(p) else 0  # grown or shrunk, it is cut anew
    key = (tuple(src), wrap, size, hashlib.sha1(t.tobytes()).digest(), hashlib.sha1(at.tobytes()).digest())
    if key not in _KEPT:
        _KEPT[key] = _pieces(p, at, src, wrap)
        while len(_KEPT) > _KEEP:
            _KEPT.popitem(last=False)
    else:
        _KEPT.move_to_end(key)
    return [(np.einsum("nvw,nwk->nvk", w, p[whose]), colour) for whose, w, colour in _KEPT[key]]


def _pieces(p: np.ndarray, at: np.ndarray, src: tuple, wrap: int) -> list[tuple[np.ndarray, np.ndarray, tuple[float, ...]]]:
    """[(which triangle (n,), the weights of its corners at each piece's corners (n, 3, 3), linear colour)]."""
    from ..core import pictures

    whose, w = _cut(p, at, _Covered(pictures.texels(src)[..., 3], wrap))
    if not len(whose):
        return []
    c = pictures.read(src, wrap, 1, np.einsum("nw,nwk->nk", w.mean(1), at[whose]))
    chance = (np.arange(len(c)) * 0.6180339887498949) % 1.0  # evenly spread, the same every time
    on = np.flatnonzero(c[:, 3] > chance)
    if not len(on):
        return []
    on = on[np.argsort(c[on, :3].sum(1), kind="stable")]
    return [(whose[g], w[g].astype(np.float32), tuple(c[g, :3].mean(0).tolist())) for g in np.array_split(on, min(TONES, len(on)))]


def _cut(p: np.ndarray, at: np.ndarray, covered) -> tuple[np.ndarray, np.ndarray]:
    """Triangles (n, 3, 3) and their (n, 3, 2) places in the picture, halved across their longest side until it is FINEST or
    there are MOST: (which triangle, its corners' weights) of each piece. Those over a clear part go on the way, so that the
    count is spent on what is seen."""
    whose, w, side = np.arange(len(p)), np.broadcast_to(np.eye(3), (len(p), 3, 3)), _longest(p)
    keep = covered(at)
    whose, w, side = whose[keep], w[keep], side[keep]
    while len(w) and (long := side.max()) > FINEST:
        big = side > max(long / np.sqrt(2.0), FINEST)  # the longest first: what the count ends is cut evenly
        if len(w) + np.count_nonzero(big) > MOST:
            break
        a = _halves(np.einsum("nvw,nwk->nvk", w[big], p[whose[big]]), w[big])
        of = np.tile(whose[big], 2)
        keep = covered(np.einsum("nvw,nwk->nvk", a, at[of]))
        a, of = a[keep], of[keep]
        whose, w = np.concatenate([whose[~big], of]), np.concatenate([w[~big], a])
        side = np.concatenate([side[~big], _longest(np.einsum("nvw,nwk->nvk", a, p[of]))])
    return whose, w


def _longest(p: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p - np.roll(p, -1, 1), axis=2).max(1)


def _halves(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The weights of each triangle's two halves, first all the one half, wound as it is."""
    k = np.linalg.norm(p - np.roll(p, -1, 1), axis=2).argmax(1)[:, None] + np.arange(3)  # from the longest side's start
    w = np.take_along_axis(w, (k % 3)[..., None], 1)
    mid = 0.5 * (w[:, 0] + w[:, 1])
    return np.concatenate([np.stack([w[:, 0], mid, w[:, 2]], 1), np.stack([mid, w[:, 1], w[:, 2]], 1)])


class _Covered:
    """Whether a picture's ``cover`` (h, w) is more than nothing anywhere in the box round a triangle, a texel more on each side."""

    def __init__(self, cover: np.ndarray, wrap: int):
        self.wrap, (self.h, self.w) = wrap, cover.shape
        self.sums = np.pad((cover > 0).cumsum(0, np.int64).cumsum(1), ((1, 0), (1, 0)))

    def __call__(self, at: np.ndarray) -> np.ndarray:
        size = np.array([self.w, self.h])
        lo = np.floor(np.clip(at.min(1) * size - 0.5, -1e6, 1e6)).astype(np.int64)
        hi = np.floor(np.clip(at.max(1) * size - 0.5, -1e6, 1e6)).astype(np.int64) + 2
        if self.wrap:  # the picture's edge goes on past it
            lo, hi = np.clip(lo, 0, size - 1), np.clip(hi, 1, size)
        (x0, y0), (x1, y1) = lo.T, hi.T
        return self._upto(x1, y1) - self._upto(x0, y1) - self._upto(x1, y0) + self._upto(x0, y0) > 0

    def _upto(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Covered texels left of ``x`` and above ``y``, the picture repeated."""
        s, (i, a), (j, b) = self.sums, np.divmod(x, self.w), np.divmod(y, self.h)
        return i * j * s[-1, -1] + j * s[-1, a] + i * s[b, -1] + s[b, a]
