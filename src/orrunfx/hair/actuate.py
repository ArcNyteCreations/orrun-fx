# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibres that move on their own (hair H6): raising (piloerection) and curling.

Both change a fibre's REST shape, the "ghost" shape the solver's bending and hold springs pull toward, so the
fibre gets there by physics. It is never placed there. A raised quill still swings when the body jolts, and a
curling tendril still sags if it is too soft to hold itself up.

- **Raise** turns the whole fibre about its follicle, around a hinge axis that lies in the skin. The angle of
  the first segment above the skin goes from its groomed lift toward the kind's ``erect`` angle:
  ``lift + raise * (erect - lift)``. A rig drives ``raise`` from a ``piloerection:<region>`` channel.
- **Curl** adds a turn of ``curvature * segment length`` at every joint. The turn is about an axis carried down
  the fibre with minimal twist, so a straight fibre becomes a circular arc of exactly that curvature.
  ``direction`` (degrees about the root tangent) picks which way: 0 curls away from the skin and 180 toward it,
  which is how an arm curls under.
"""

from __future__ import annotations

import numpy as np

from .kinds import KINDS


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rotate(v: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues: rotate vectors v (S, ..., 3) about unit axes (S, 3) by angles (S,) radians."""
    shape = (len(axis),) + (1,) * (v.ndim - 2) + (3,)
    k = axis.reshape(shape)
    c = np.cos(angle).reshape(shape[:-1] + (1,))
    s = np.sin(angle).reshape(shape[:-1] + (1,))
    return v * c + np.cross(np.broadcast_to(k, v.shape), v) * s + k * np.sum(k * v, -1, keepdims=True) * (1 - c)


def elevation(P: np.ndarray, skin_n: np.ndarray) -> np.ndarray:
    """Angle (degrees) of each fibre's first segment above the skin plane. P (S, n, 3), skin_n (S, 3)."""
    t0 = _unit(P[:, 1] - P[:, 0])
    return np.degrees(np.arcsin(np.clip(np.sum(t0 * _unit(skin_n), 1), -1.0, 1.0)))


def raise_fibres(P: np.ndarray, N: np.ndarray, skin_n: np.ndarray, kinds, amount) -> tuple[np.ndarray, np.ndarray]:
    """Rest points and normals with each fibre turned about its root toward its kind's erect angle.
    ``amount`` 0..1, one value or one per fibre. Returns (P, N) with the same shapes as given."""
    S = len(P)
    amount = np.broadcast_to(np.clip(np.asarray(amount, np.float64), 0.0, 1.0), (S,))
    erect = np.array([KINDS[str(k)].erect if str(k) in KINDS else 0.0 for k in kinds], np.float64)
    e0 = elevation(P, skin_n)
    target = np.where(erect > e0, e0 + amount * (erect - e0), e0)  # never lowers a fibre groomed above erect
    t0 = _unit(P[:, 1] - P[:, 0])
    n = _unit(skin_n)
    axis = np.cross(t0, n)
    ok = np.linalg.norm(axis, axis=1) > 1e-9  # a fibre standing straight up has no hinge direction
    axis = _unit(np.where(ok[:, None], axis, [1.0, 0.0, 0.0]))
    ang = np.where(ok, np.radians(target - e0), 0.0)
    root = P[:, :1]
    return root + _rotate(P - root, axis, ang), _rotate(N, axis, ang)


def curl_fibres(P: np.ndarray, N: np.ndarray, curvature, direction=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Rest points and normals with ``curvature`` (1/m, one value or one per fibre) added at every joint, bending
    toward the root normal ``N[:, 0]`` turned by ``direction`` degrees about the root tangent."""
    P = np.array(P, np.float64)
    N = np.array(N, np.float64)
    S, n, _ = P.shape
    k = np.broadcast_to(np.asarray(curvature, np.float64), (S,))
    if not np.any(k):
        return P, N
    phi = np.radians(np.broadcast_to(np.asarray(direction, np.float64), (S,)))
    t = _unit(P[:, 1] - P[:, 0])
    d = _unit(N[:, 0] - np.sum(N[:, 0] * t, 1, keepdims=True) * t)
    d = _unit(_rotate(d[:, None], t, phi)[:, 0])
    seg = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=2)
    for i in range(1, n - 1):
        t_new = _unit(P[:, i + 1] - P[:, i])
        d = _unit(d - np.sum(d * t_new, 1, keepdims=True) * t_new)  # carry the bend direction with no twist
        axis = _unit(np.cross(t_new, d))
        ang = k * 0.5 * (seg[:, i - 1] + seg[:, i])  # turn = curvature x the length this joint stands for
        pivot = P[:, i:i + 1]
        P[:, i + 1:] = pivot + _rotate(P[:, i + 1:] - pivot, axis, ang)
        N[:, i + 1:] = _rotate(N[:, i + 1:], axis, ang)
        d = _rotate(d[:, None], axis, ang)[:, 0]
    T = np.zeros_like(P)  # each point's tangent toward the next (the tip copies the one before), as Strands
    T[:, :-1] = P[:, 1:] - P[:, :-1]
    T[:, -1] = T[:, -2]
    T = _unit(T)
    return P, _unit(N - np.sum(N * T, 2, keepdims=True) * T)


def turning(P: np.ndarray) -> np.ndarray:
    """Discrete curvature (1/m) at each inner joint: turn angle over the mean of the two segment lengths."""
    a, b = P[:, 1:-1] - P[:, :-2], P[:, 2:] - P[:, 1:-1]
    la, lb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    cos = np.clip(np.sum(a * b, 2) / np.maximum(la * lb, 1e-30), -1.0, 1.0)
    return np.arccos(cos) / np.maximum(0.5 * (la + lb), 1e-30)


def actuate(P: np.ndarray, N: np.ndarray, skin_n: np.ndarray, kinds, raise_amount=0.0, curl=0.0,
            curl_direction=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Raise, then curl (both no-ops at 0). Shapes: P, N (S, n, 3), skin_n (S, 3)."""
    P = np.asarray(P, np.float64)
    N = np.asarray(N, np.float64)
    if np.any(np.asarray(raise_amount)):
        P, N = raise_fibres(P, N, skin_n, kinds, raise_amount)
    if np.any(np.asarray(curl)):
        P, N = curl_fibres(P, N, curl, curl_direction)
    return P, N
