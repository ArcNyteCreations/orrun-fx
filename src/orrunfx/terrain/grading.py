# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground that people have levelled: flat pads for buildings and paths cut into a slope.

A ``grading`` feature: ``pads`` [[x, y, turn, half wide, half deep, height, blend], ...] and ``paths`` [{"points": [[x, y, z], ...],
"width": m, "blend": m}, ...]. Heights are absolute and are laid over the finished land at full detail, so the land's own shape (its
rivers, its erosion) stays as it was."""

from __future__ import annotations

import numpy as np

BIN = 32.0


def _bins(x, y):
    """Finds points near a box fast: gives ``near(x0, y0, x1, y1)`` -> indices."""
    i, j = np.floor(x / BIN).astype(np.int64), np.floor(y / BIN).astype(np.int64)
    if not len(x):
        return lambda *b: np.zeros(0, np.int64)
    i0, j0 = i.min(), j.min()
    ni, nj = int(i.max() - i0) + 1, int(j.max() - j0) + 1
    key = (i - i0) * nj + (j - j0)
    order = np.argsort(key, kind="stable")
    at = np.searchsorted(key[order], np.arange(ni * nj + 1))

    def near(x0, y0, x1, y1):
        a, b = max(int(np.floor(x0 / BIN) - i0), 0), min(int(np.floor(x1 / BIN) - i0), ni - 1)
        c, d = max(int(np.floor(y0 / BIN) - j0), 0), min(int(np.floor(y1 / BIN) - j0), nj - 1)
        if a > b or c > d:
            return np.zeros(0, np.int64)
        return np.concatenate([order[at[r * nj + c] : at[r * nj + d + 1]] for r in range(a, b + 1)])

    return near


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def graded(f: dict, x, y, h) -> np.ndarray:
    """The heights ``h`` at (x, y) with the feature's paths and then its pads laid over them."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    shape = np.broadcast(x, y, h).shape
    X, Y, H = (np.broadcast_to(np.asarray(v, float), shape).ravel().copy() for v in (x, y, h))
    if not len(X):
        return np.asarray(h, float)
    near = _bins(X, Y)
    was = H.copy()
    lo = np.array([X.min(), Y.min()])
    hi = np.array([X.max(), Y.max()])
    best = np.zeros(len(X))  # of all paths near a place the closest one counts, so crossings don't step
    want = np.zeros(len(X))
    total = np.zeros(len(X))
    for p in f.get("paths", ()):
        Q = np.asarray(p["points"], float)
        half, soft = 0.5 * float(p["width"]), max(float(p.get("blend", 1.5)), 0.05)
        r = half + soft
        if len(Q) < 2 or (Q[:, :2].min(0) - r > hi).any() or (Q[:, :2].max(0) + r < lo).any():
            continue
        d = np.full(len(X), np.inf)
        z = np.zeros(len(X))
        seen = []
        for a, b in zip(Q[:-1], Q[1:], strict=True):
            i = near(min(a[0], b[0]) - r, min(a[1], b[1]) - r, max(a[0], b[0]) + r, max(a[1], b[1]) + r)
            if not len(i):
                continue
            u = b[:2] - a[:2]
            L2 = max(float(u @ u), 1e-12)
            t = np.clip(((X[i] - a[0]) * u[0] + (Y[i] - a[1]) * u[1]) / L2, 0, 1)
            e = np.hypot(X[i] - a[0] - t * u[0], Y[i] - a[1] - t * u[1])
            m = e < d[i]
            d[i[m]] = e[m]
            z[i[m]] = a[2] + t[m] * (b[2] - a[2])
            seen.append(i[m])
        if not seen:
            continue
        i = np.unique(np.concatenate(seen))
        w = 1.0 - smooth((d[i] - half) / soft)
        w3 = w**3 + 1e-12 * (w > 0)
        best[i] = np.maximum(best[i], w)
        want[i] += w3 * z[i]
        total[i] += w3
    on = total > 0
    H[on] = was[on] + best[on] * (want[on] / total[on] - was[on])
    was = H.copy()
    best, want, total = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X))  # as with paths: on a pad its own height counts, between two both
    for cx, cy, turn, hx, hy, z, soft in f.get("pads", ()):
        r = float(np.hypot(hx, hy) + soft)
        if cx - r > hi[0] or cx + r < lo[0] or cy - r > hi[1] or cy + r < lo[1]:
            continue
        i = near(cx - r, cy - r, cx + r, cy + r)
        c, s = np.cos(turn), np.sin(turn)
        dx, dy = X[i] - cx, Y[i] - cy
        e = np.hypot(np.maximum(np.abs(dx * c + dy * s) - hx, 0), np.maximum(np.abs(-dx * s + dy * c) - hy, 0))
        w = 1.0 - smooth(e / max(soft, 0.05))
        near_ = w / (e + 0.02) ** 3
        best[i] = np.maximum(best[i], w)
        want[i] += near_ * z
        total[i] += near_
    on = total > 0
    H[on] = was[on] + best[on] * (want[on] / total[on] - was[on])
    return H.reshape(shape)


def check(f: dict) -> dict:
    """The feature with plain numbers, or an error that says what is wrong with it."""
    from .shapes import TerrainError

    pads = [[float(v) for v in p] for p in f.get("pads", ())]
    if any(len(p) != 7 for p in pads):
        raise TerrainError("a pad is [x, y, turn, half wide, half deep, height, blend]")
    paths: list[dict] = [{"points": [[float(v) for v in q] for q in p["points"]], "width": float(p["width"]), "blend": float(p.get("blend", 1.5))} for p in f.get("paths", ())]
    if not np.isfinite([v for p in pads for v in p] + [v for p in paths for q in p["points"] for v in q]).all():
        raise TerrainError("levelled ground needs real numbers")
    return {"kind": "grading", "pads": pads, "paths": paths}
