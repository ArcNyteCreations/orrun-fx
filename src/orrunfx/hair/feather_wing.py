# SPDX-License-Identifier: GPL-3.0-or-later
"""Wings, tails and crests (docs/FEATHERS.md): a few main feathers along an arm, the rest worked out from them.

Every feather is a line of points with ``N``, the way its face looks. Lines are taken apart into steps (a direction and a length
each) before they are mixed, so what is worked out from two feathers keeps a feather's length however far apart they point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feather import EPS, even_shafts, squared, tangents, unit


@dataclass(frozen=True)
class Wing:
    """How main feathers stand on an arm. Angles in degrees: 0 points outward along the arm, 90 straight back."""

    count: int = 7
    first: float = 0.12  # share of the arm where the first stands
    fold: float = 0.0
    spread: float = 1.0
    inner_angle: float = 95.0
    outer_angle: float = 18.0
    folded_angle: float = 88.0
    inner_length: float = 0.16
    outer_length: float = 0.3
    bend: float = 12.0  # how far a feather bows back along its length
    droop: float = 10.0  # and down
    other_side: bool = False  # a right wing: back is on the other side of the arm
    points: int = 13


ARM = (0.12, 0.16, 0.12)  # upper arm, forearm, hand [m]
OPEN, FOLDED = (12.0, -18.0, 8.0), (48.0, -42.0, 62.0)  # their angles


def arm_line(size: float = 1.0, fold: float = 0.0, points: int = 25) -> np.ndarray:
    """A plain wing arm from the shoulder at 0, outward along +x, back along +y, up +z; joints are a little rounded."""
    a = np.radians([o + (f - o) * fold for o, f in zip(OPEN, FOLDED, strict=True)])
    step = np.column_stack([np.cos(a), np.sin(a), np.zeros(3)]) * np.asarray(ARM)[:, None] * size
    joint = np.vstack([np.zeros(3), np.cumsum(step, 0)])
    s = np.concatenate([[0.0], np.cumsum(np.asarray(ARM) * size)])
    at = np.linspace(0.0, s[-1], 97)
    line = np.column_stack([np.interp(at, s, joint[:, k]) for k in range(3)])
    for _ in range(12):
        line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    return line[np.linspace(0, 96, points).round().astype(int)]


def _at(line: np.ndarray, t: np.ndarray) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.column_stack([np.interp(t * s[-1], s, line[:, k]) for k in range(line.shape[1])])


def main_feathers(arm: np.ndarray, up: np.ndarray, w: Wing, out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P, N, share of the arm) of the main feathers on ``arm`` (k, 3), whose upper side looks along ``up``.
    ``out``: which way is outward (from the arm's first to its last point when left out)."""
    chord = arm[-1] - arm[0] if out is None else np.asarray(out, float)
    up = unit(np.asarray(up, float))
    out = chord - (chord @ up) * up
    if np.linalg.norm(out) < 1e-9:
        raise ValueError("the arm runs straight along Up; give another Up")
    n = max(int(w.count), 1)
    t = np.linspace(w.first, 1.0, n) if n > 1 else np.array([1.0])
    k = (t - w.first) / max(1.0 - w.first, EPS)
    mid = 0.5 * (w.inner_angle + w.outer_angle)
    # the fan opens slowly along the forearm and quickly along the hand, as wings do
    wide = w.inner_angle + (w.outer_angle - w.inner_angle) * k**1.6
    ang = mid + (wide - mid) * w.spread
    f = float(np.clip(w.fold, 0.0, 1.0))
    ang = ang + (w.folded_angle + 6.0 * (k - 0.5) - ang) * f
    out = unit(out)
    back = np.cross(up, out) * (-1.0 if w.other_side else 1.0)
    L = w.inner_length + (w.outer_length - w.inner_length) * k
    u = np.linspace(0.0, 1.0, w.points)
    um = 0.5 * (u[1:] + u[:-1])
    a = np.radians(ang[:, None] + w.bend * (1.0 - 0.5 * f) * (um[None] - 0.3))
    d = np.radians(-w.droop * (um[None] - 0.2) * np.ones((n, 1)))
    step = (np.cos(a) * np.cos(d))[..., None] * out + (np.sin(a) * np.cos(d))[..., None] * back + np.sin(d)[..., None] * up
    step = step * (L / (w.points - 1))[:, None, None]
    P = _at(arm, t)[:, None] + np.concatenate([np.zeros((n, 1, 3)), np.cumsum(step, 1)], 1)
    N = squared(np.broadcast_to(up, P.shape).copy(), tangents(P))
    return P, N, t


def _smooth_mix(A: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Rows of ``A`` read at places ``t`` between them, on a smooth curve through every row (monotone enough: Catmull-Rom)."""
    M = len(A)
    if M == 1:
        return np.repeat(A, len(t), 0)
    i = np.clip(t.astype(int), 0, M - 2)
    f = (t - i).reshape(-1, *([1] * (A.ndim - 1)))
    a, b = A[i], A[i + 1]
    before = np.where((i > 0).reshape(f.shape), A[np.maximum(i - 1, 0)], 2 * a - b)
    after = np.where((i < M - 2).reshape(f.shape), A[np.minimum(i + 2, M - 1)], 2 * b - a)
    m0, m1 = 0.5 * (b - before), 0.5 * (after - a)
    f2, f3 = f * f, f * f * f
    return (2 * f3 - 3 * f2 + 1) * a + (f3 - 2 * f2 + f) * m0 + (3 * f2 - 2 * f3) * b + (f3 - f2) * m1


def between(P: np.ndarray, N: np.ndarray, t: np.ndarray, length: np.ndarray | float = 1.0,
            arm: np.ndarray | None = None, arm_at: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Feathers at places ``t`` (0 the first main feather, 1 the second, ...) between the main ones ``P``, ``N`` (M, K, 3); at a whole
    number exactly that one. ``length``: times this long. ``arm`` with ``arm_at`` (M,): roots follow this line, not a curve through
    the main feathers' roots."""
    d = np.diff(P, axis=1)
    size = np.linalg.norm(d, axis=2)
    e = unit(_smooth_mix(unit(d), t))
    s = np.maximum(_smooth_mix(size, t), 0.0) * np.broadcast_to(np.asarray(length, float), t.shape)[:, None]
    if arm is None or arm_at is None:
        root = _smooth_mix(P[:, 0], t)
    else:
        off = P[:, 0] - _at(arm, arm_at)
        root = _at(arm, np.interp(t, np.arange(len(P)), arm_at)) + _smooth_mix(off, t)
    Q = root[:, None] + np.concatenate([np.zeros((len(t), 1, 3)), np.cumsum(e * s[..., None], 1)], 1)
    return Q, squared(unit(_smooth_mix(N, t)), tangents(Q))


# -- carried along by main feathers --------------------------------------------------------------------------------------------------------
def shares(root: np.ndarray, main: np.ndarray, near: int = 4) -> np.ndarray:
    """(S, M) how much each feather goes by each main one: more the nearer its root, all of it at a main feather's own root, none past
    the ``near``-th (modified Shepard: smooth everywhere)."""
    d = np.linalg.norm(root[:, None] - main[None], axis=2)
    M = len(main)
    if M == 1:
        return np.ones((len(root), 1))
    k = min(near, M - 1)
    R = np.partition(d, k, axis=1)[:, k : k + 1] * (1.0 + 1e-9) if M > near else d.max(1, keepdims=True) * 1.5
    w = (np.maximum(R - d, 0.0) / (R * np.maximum(d, 1e-9))) ** 2
    return w / np.maximum(w.sum(1, keepdims=True), EPS)


def _frames(P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """(M, K - 1, 3, 3) a frame for each step of each line, rows: along, face, side."""
    T = unit(np.diff(P, axis=1))
    n = squared(0.5 * (N[:, 1:] + N[:, :-1]), T)
    return np.stack([T, n, np.cross(T, n)], 2)


def follow(P: np.ndarray, N: np.ndarray, rest: tuple[np.ndarray, np.ndarray], now: tuple[np.ndarray, np.ndarray], roots: bool = True,
           near: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Feathers ``P``, ``N`` (S, K, 3) as the main ones carry them from ``rest`` to ``now`` (each (M, K, 3) points and normals at the same
    even stations). They keep their lengths, but for what the main ones themselves stretch."""
    A, B = _frames(*rest), _frames(*now)
    turn = np.einsum("mkai,mkaj->mkij", B, A)  # rest -> now, for each step
    w = shares(P[:, 0], rest[0][:, 0], near)
    a, b = np.linalg.norm(np.diff(rest[0], axis=1), axis=2), np.linalg.norm(np.diff(now[0], axis=1), axis=2)
    grow = w @ (b / np.maximum(a, EPS))
    d = np.diff(P, axis=1)
    size = np.linalg.norm(d, axis=2)
    mix = np.einsum("sm,mkij->skij", w, turn)
    step = unit(np.einsum("skij,skj->ski", mix, d)) * (size * grow)[..., None]
    before, after = np.einsum("skij,skj->ski", mix, N[:, :-1]), np.einsum("skij,skj->ski", mix, N[:, 1:])
    if roots:
        root = np.einsum("sm,smi->si", w, now[0][None, :, 0] + np.einsum("mij,smj->smi", turn[:, 0], P[:, None, 0] - rest[0][None, :, 0]))
    else:
        root = P[:, 0]
    Q = root[:, None] + np.concatenate([np.zeros((len(P), 1, 3)), np.cumsum(step, 1)], 1)
    n = np.concatenate([before[:, :1], 0.5 * (before[:, 1:] + after[:, :-1]), after[:, -1:]], 1)
    return Q, squared(n, tangents(Q))


def at_stations(P: np.ndarray, N: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    Q, M, _ = even_shafts(P, N, K)
    return Q, M
