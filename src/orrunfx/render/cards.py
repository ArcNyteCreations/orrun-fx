# SPDX-License-Identifier: GPL-3.0-or-later
"""See-through cards (lashes, brows, hair with a picture of colour and opacity) for Rendered's moving view, which reads no
pictures: each card cut into small triangles, and only those kept that the picture covers. The still view and Render Image
draw the card itself."""
from __future__ import annotations

import numpy as np

FINEST = 1.0e-4  # metres a cut triangle's side is, where the count allows (a brow hair is about as wide: coarser, and hairs come out as dots)
MOST = 1_200_000  # triangles all of a card's are cut into, before the clear ones go
TONES = 6  # colours a card keeps


def cut_out(pts, tris, uv, src: tuple, wrap: int) -> list[tuple[np.ndarray, tuple[float, ...]]]:
    """[(corners (n, 3, 3), their linear colour)] of the card's covered parts. Where the picture is half clear, half the
    triangles stay."""
    from ..core import pictures

    p, t = np.asarray(pts, np.float64), np.asarray(tris, np.int64)
    corner, at = p[t], np.asarray(uv, np.float64)[t]
    side = np.linalg.norm(corner - np.roll(corner, 1, 1), axis=2).max(1)
    step = FINEST
    while (n := np.maximum(np.ceil(side / step), 1.0)) @ n > max(MOST, len(t)):
        step *= 1.25
    kept, colours, start = [], [], 0
    for k in np.unique(n).astype(int):
        these = np.flatnonzero(n == k)
        cut = _cuts(k)  # (k * k, 3, 3) weights
        middle = np.einsum("cw,twk->tck", cut.mean(1), at[these]).reshape(-1, 2)
        c = pictures.read(src, wrap, 1, middle)
        chance = ((start + np.arange(len(c))) * 0.6180339887498949) % 1.0  # evenly spread, the same every time
        start += len(c)
        on = np.flatnonzero(c[:, 3] > chance)
        whose, which = these[on // len(cut)], on % len(cut)
        kept.append(np.einsum("nvw,nwk->nvk", cut[which], corner[whose]))
        colours.append(c[on, :3])
    if not kept or not (total := sum(map(len, kept))):
        return []
    q, c = np.concatenate(kept), np.concatenate(colours)
    order = np.argsort(c.sum(1), kind="stable")
    return [(q[g], tuple(c[g].mean(0).tolist())) for g in np.array_split(order, min(TONES, total))]


def _cuts(k: int) -> np.ndarray:
    """A triangle cut into k * k like it: (k * k, 3 corners, 3 weights), wound as it is."""
    i, j = (a.ravel() for a in np.meshgrid(np.arange(k), np.arange(k), indexing="ij"))
    up, down = i + j < k, i + j < k - 1
    put = lambda a, b: np.stack([k - a - b, a, b], -1)  # noqa: E731
    one = np.stack([put(i, j), put(i + 1, j), put(i, j + 1)], 1)[up]
    two = np.stack([put(i + 1, j), put(i + 1, j + 1), put(i, j + 1)], 1)[down]
    return np.concatenate([one, two]) / k
