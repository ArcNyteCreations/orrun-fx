# SPDX-License-Identifier: GPL-3.0-or-later
"""The rays cloth/tuck.py casts at skin and cloth."""

from __future__ import annotations

import numpy as np

from ..unified.meshquery import MeshQuery


def hits(x: np.ndarray, n: np.ndarray, start: np.ndarray, far: float, cloth: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each point's normal, from ``start`` beneath it to ``far`` above it: how far to the first cloth (-1: none)."""
    return MeshQuery(cloth, tris, "core").ray(x - n * start[:, None], n, start + far)[0]


def ways_out(x: np.ndarray, n: np.ndarray, body: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The share of the directions in front of each point that leave the body without meeting skin: about none inside the mouth."""
    k = np.arange(32) + 0.5
    up, turn = 1.0 - 0.9 * k / 32, np.pi * (1.0 + 5.0**0.5) * k
    ways = np.stack([np.sqrt(1.0 - up**2) * np.cos(turn), np.sqrt(1.0 - up**2) * np.sin(turn), up], 1)
    side = np.cross(n, np.where(np.abs(n[:, 2:]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-30)
    d = np.einsum("wk,kvc->vwc", ways, np.stack([side, np.cross(n, side), n])).reshape(-1, 3)
    hit = MeshQuery(body, tris, "core").ray(np.repeat(x, len(ways), axis=0) + d * 5.0e-4, d, 1.0)[1]
    return (hit < 0).reshape(-1, len(ways)).mean(1)


def comes_through(skin: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray, x: np.ndarray, d: np.ndarray, within: float) -> np.ndarray:
    """The skin triangle that each ray from ``x`` along ``d`` sees lying in front of cloth it should be under (-1: none)."""
    both = MeshQuery(np.concatenate([skin, cloth]), np.concatenate([tris, cloth_tris + len(skin)]), "core")
    out = np.full(len(x), -1)
    t, hit, _w = both.ray(x, d, 10.0)
    i = np.flatnonzero((hit >= 0) & (hit < len(tris)))
    # cloth inside the body: the ray meets it before it comes out of the skin again (an arm held in front of a cloak is no fault)
    behind = both.ray(x[i] + np.asarray(d) * (t[i, None] + 1.0e-4), d, within)[1] >= len(tris)
    out[i[behind]] = hit[i[behind]]
    return out


def depth(points: np.ndarray, body: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How deep each point lies inside the closed body (negative: how far outside)."""
    from scipy.spatial import KDTree

    if not len(points):
        return np.zeros(0)
    d = KDTree(np.concatenate([body, body[tris].mean(1)])).query(points)[0]
    return d * np.where(MeshQuery(body, tris, "core").winding(points) > 0.5, 1.0, -1.0)
