# SPDX-License-Identifier: GPL-3.0-or-later
"""Eyes that glow like embers (docs/plans/stone-hide.md): magma all the way through where an iris would be, with no pupil, and dark
round it. It gives off its own light. It lies a hair above whatever eyeball a body has and moves with it."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .marble import _step, cloud, noise

IRIS = np.arcsin(0.0059 / 0.012)  # how far from the middle an iris reaches, radians
OVER = 1.004  # times the eyeball's own radius, its cornea with it: under a shut lid (``face.LID_OVER``)
WIDE = 1.9  # how far the magma reaches, times an iris: over all of the eye that the lids leave open
LIGHT = 5.0  # how bright the hottest place is


def heat(q: np.ndarray, seed: int) -> np.ndarray:
    """0 to 1 at directions ``q`` (n, 3) from the eye's middle, +z ahead: molten all the way through, with no pupil. Lumps of cooler
    crust drift on it, brightest where they part, and it cools to black at the rim."""
    q = np.asarray(q, float)
    far = np.arccos(np.clip(q[:, 2], -1, 1)) / IRIS
    x = np.stack([2.1 * q[:, 0], 2.1 * q[:, 1], 0 * far], 1) / IRIS
    far = far / WIDE
    bent = x + 0.3 * np.stack([cloud(x * 1.2 + 9.0 * k + 3.3, seed + k, 3) for k in range(3)], 1)
    crack = np.zeros(len(q))
    for k, (size, wide, much) in enumerate(((1.1, 0.16, 1.0), (2.5, 0.20, 0.55))):
        crack = np.maximum(crack, much * np.exp(-((noise(bent * size + 1.7, seed + 20 + k) / wide) ** 2)))
    bed = 0.60 + 0.16 * cloud(bent * 0.9 + 5.1, seed + 30, 3)
    hot = bed * (1.05 - 0.45 * np.clip(far, 0, 1) ** 2) + 0.42 * crack * (1 - 0.35 * np.clip(far, 0, 1))
    return np.clip(hot, 0, 1) * _step(1.12, 0.72, far + 0.07 * cloud(x * 1.1, seed + 45, 2))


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


def stands(points: np.ndarray, ball) -> float:
    """How far this eyeball's cornea stands out of its round, of its radius."""
    ids, mid, r = ball
    return float(np.clip(np.linalg.norm(points[ids] - mid, axis=1).max() / r - 1, 0, 0.25))


def form(cornea: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(angles from straight ahead, how far out the surface is there, of the ``radius``) of an eye whose cornea has these points, about
    the eyeball's middle with +z ahead. Past the cornea's rim, which may stand off the eyeball, it comes down to that."""
    far = np.linalg.norm(cornea, axis=1)
    away = np.arccos(np.clip(cornea[:, 2] / far, -1, 1))
    i = np.argsort(away)
    return np.r_[away[i], away[i[-1]] + 0.06], np.r_[far[i] / radius, 1.0]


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


def meshes(places: list[np.ndarray], much: float, seed: int, out_by: list) -> list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    """(points, triangles, attributes N, tint and glow) of the embers on eyes at ``places``, each a unit eye's (3, 4).
    ``out_by``: how far each one's cornea ``stands`` out, or its whole ``form``; the embers go over it, or the painted pupil
    would show through."""
    out = []
    for i, m in enumerate(places):
        q, tris, hot = cap(seed + i)
        n = q @ m[:, :3].T
        away = np.arccos(np.clip(q[:, 2:], -1, 1))
        if isinstance(out_by[i], tuple):
            rise = np.interp(away, *out_by[i])
        else:
            rise = 1 + out_by[i] * np.clip(1.25 - 0.95 * (away / IRIS) ** 2, 0, 1)
        crust = np.array([0.012, 0.008, 0.007]) * (1 + 2.5 * hot[:, None])
        out.append((OVER * rise * n + m[:, 3], tris, {"N": (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32), "tint": crust.astype(np.float32),
                                                "glow": (LIGHT * much * light(hot)).astype(np.float32)}))  # fmt: skip
    return out
