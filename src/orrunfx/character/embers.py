# SPDX-License-Identifier: GPL-3.0-or-later
"""Eyes that glow like embers (docs/plans/stone-hide.md): a dark crust over the front of the eyeball with molten cracks in the iris,
which gives off its own light. It lies a hair above whatever eyeball a body has and moves with it."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .marble import _step, cloud, noise

IRIS = np.arcsin(0.0059 / 0.012)  # how far from the middle an iris reaches, radians
OVER = 1.012  # times the eyeball's own radius
LIGHT = 5.0  # how bright the hottest place is


def heat(q: np.ndarray, seed: int) -> np.ndarray:
    """0 to 1 at directions ``q`` (n, 3) from the eye's middle, +z ahead: cracks that run out from a dark pupil, hottest beside it."""
    far = np.arccos(np.clip(q[:, 2], -1, 1)) / IRIS
    a = np.arctan2(q[:, 1], q[:, 0])
    ring = np.stack([np.cos(a) * 2.2, np.sin(a) * 2.2, 1.1 * far], 1)
    bent = ring + 0.35 * np.stack([cloud(ring * 1.7 + 9.0 * k, seed + k, 2) for k in range(3)], 1)
    crack = np.zeros(len(q))
    for k, (size, wide, much) in enumerate(((1.6, 0.13, 1.0), (3.6, 0.17, 0.6))):
        crack = np.maximum(crack, much * np.exp(-((noise(bent * size, seed + 20 + k) / wide) ** 2)))
    bed = 0.34 + 0.22 * cloud(ring * 1.3, seed + 30, 3)  # the glow under the crust
    pupil = _step(0.15, 0.30, far + 0.05 * noise(ring * 2.0, seed + 40))
    hot = np.clip(bed + 0.75 * crack * (1.15 - 0.45 * far) + 0.35 * np.exp(-(((far - 0.33) / 0.11) ** 2)), 0, 1)
    return hot * pupil * _step(1.12, 0.78, far + 0.06 * cloud(ring * 2.0, seed + 45, 2))


def light(h: np.ndarray) -> np.ndarray:
    """The light (n, 3), linear, of coals this hot: deep red, orange, then yellow."""
    h = np.asarray(h, float)
    at = [0.0, 0.25, 0.5, 0.75, 1.0]
    rgb = np.array([[0, 0, 0], [0.045, 0.002, 0.0003], [0.26, 0.022, 0.0015], [0.62, 0.115, 0.008], [1.0, 0.36, 0.045]])
    return np.stack([np.interp(h, at, rgb[:, k]) for k in range(3)], 1)


@lru_cache(maxsize=4)
def cap(seed: int, rings: int = 80, round_: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(directions from the eye's middle, triangles, how hot) of the front of an eyeball of radius 1, +z ahead."""
    f = np.arange(1, rings + 1) / rings * 1.45
    t = 2 * np.pi * np.arange(round_) / round_
    q = np.stack([np.outer(np.sin(f), np.cos(t)), np.outer(np.sin(f), np.sin(t)), np.repeat(np.cos(f)[:, None], round_, 1)], -1).reshape(-1, 3)
    q = np.vstack([[0.0, 0.0, 1.0], q])
    k = np.arange(round_)
    j = (k + 1) % round_
    tris = [np.stack([0 * k, 1 + k, 1 + j], 1)]
    for i in range(rings - 1):
        lo, hi = 1 + i * round_, 1 + (i + 1) * round_
        tris += [np.stack([lo + k, hi + k, hi + j], 1), np.stack([lo + k, hi + j, lo + j], 1)]
    return q, np.concatenate(tris), heat(q, seed)


def _round(v: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(middle, radius) of points that lie on a ball as big as an eye."""
    if len(v) < 12:
        return None
    x = np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], (v**2).sum(1), rcond=None)[0]
    r = float(np.sqrt(max(x[3] + x[:3] @ x[:3], 0)))
    return (x[:3], r) if 0.008 < r < 0.05 and np.abs(np.linalg.norm(v - x[:3], axis=1) - r).max() < 0.15 * r else None


def _pieces(tris: np.ndarray, n: int) -> np.ndarray:
    """Which piece of the mesh each of its ``n`` points is of."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i, j = tris[:, [0, 1]].ravel(), tris[:, [1, 2]].ravel()
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1]


def eyeballs(body) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """(its points, its middle, its radius) of each eyeball in a resting body's own mesh; none where it has no round ones. An imported
    body's eyes may hang on the head and not on a joint of their own: there the round piece at the eye is meant."""
    out, pieces = [], None
    for side in "lr":
        if f"{side}_eye" not in body.joints:
            continue
        ids = np.nonzero(body.share(f"{side}_eye") > 0.5)[0]
        ball = _round(body.points[ids])
        if ball is None:
            pieces = _pieces(body.tris, len(body.points)) if pieces is None else pieces
            at = body.at(f"{side}_eye")
            for k in np.unique(pieces[np.linalg.norm(body.points - at, axis=1) < 0.025]):
                own = np.nonzero(pieces == k)[0]
                got = _round(body.points[own])
                if got is not None and np.linalg.norm(got[0] - at) < 0.02 and (ball is None or len(own) > len(ids)):
                    ids, ball = own, got
        if ball is not None:
            out.append((ids, *ball))
    return out


AHEAD = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]).T  # eye frame to body: +z looks to the body's front


def placed(rest: np.ndarray, posed: np.ndarray, ball) -> np.ndarray:
    """(3, 4): a unit eye, +z ahead, to where this eyeball of the posed body is."""
    ids, mid, r = ball
    a, b = rest[ids] - rest[ids].mean(0), posed[ids] - posed[ids].mean(0)
    u, _s, vt = np.linalg.svd(b.T @ a)
    u[:, 2] *= np.sign(np.linalg.det(u @ vt))
    turn = u @ vt
    return np.c_[turn @ AHEAD * r, posed[ids].mean(0) + turn @ (mid - rest[ids].mean(0))]


def meshes(places: list[np.ndarray], much: float, seed: int) -> list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    """(points, triangles, attributes N, tint and glow) of the embers on eyes at ``places``, each a unit eye's (3, 4)."""
    out = []
    for i, m in enumerate(places):
        q, tris, hot = cap(seed + i)
        n = q @ m[:, :3].T
        crust = np.array([0.012, 0.008, 0.007]) * (1 + 2.5 * hot[:, None])
        out.append((OVER * n + m[:, 3], tris, {"N": (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32), "tint": crust.astype(np.float32),
                                                "glow": (LIGHT * much * light(hot)).astype(np.float32)}))  # fmt: skip
    return out
