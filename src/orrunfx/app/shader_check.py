# SPDX-License-Identifier: GPL-3.0-or-later
"""Shader Check: a rack of material spheres beside the scene, one per library material.

Spheres show what a flat panel can't: how a material answers the light from every angle (falloff,
highlight size, Fresnel, metal tint). Turn it on from View > Shading > Shader Check to see at a glance
whether Lit is shading materials as the material library (orrunfx.look) says. The rack sits on the
ground in front of the scene, sized to it, so it never covers what you are working on.
"""

from __future__ import annotations

import numpy as np

# dielectrics on the front row, then metals and harder surfaces behind
MATERIALS = ("plastic", "rubber", "clay", "skin", "cotton", "denim", "silk",
             "leather", "wood", "concrete", "steel", "aluminium", "copper", "gold")  # fmt: skip
PER_ROW = 7


def layout(
    lo, hi, ground: float = 0.0, names=MATERIALS
) -> list[tuple[str, np.ndarray, float]]:
    """(material, centre, radius) for each sphere, in front of the box lo..hi (the scene), on the ground.

    The rack is as wide as the scene (at least 1.4 m), so its spheres read at the scene's scale."""
    if lo is None or hi is None:
        lo, hi = np.array([-0.7, -0.5, ground]), np.array([0.7, 0.5, ground + 1.0])
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    width = max(hi[0] - lo[0], 1.4)
    r = width / (PER_ROW * 2.6)
    cx = 0.5 * (lo[0] + hi[0])
    out = []
    for i, name in enumerate(names):
        row, col = divmod(i, PER_ROW)
        x = cx + (col - (PER_ROW - 1) / 2) * r * 2.6
        y = lo[1] - r * 2.5 - row * r * 3.6  # room for the labels between rows
        out.append((name, np.array([x, y, ground + r]), r))
    return out


def bounds(spheres) -> tuple[np.ndarray, np.ndarray] | None:
    if not spheres:
        return None
    c = np.array([s[1] for s in spheres])
    r = max(s[2] for s in spheres)
    return c.min(0) - r, c.max(0) + r


def uv_sphere(seg: int = 48, rings: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere as a triangle list: (positions, normals), float32, n x 3 each."""
    th = np.linspace(0.0, np.pi, rings + 1)
    ph = np.linspace(0.0, 2.0 * np.pi, seg + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    grid = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    tris = np.concatenate([np.stack([a, c, b], 2), np.stack([b, c, d], 2)], 0).reshape(
        -1, 3
    )
    return tris.astype(np.float32), tris.astype(np.float32).copy()
