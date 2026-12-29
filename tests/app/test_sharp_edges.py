# SPDX-License-Identifier: GPL-3.0-or-later
"""A mesh is shaded with crisp edges where its faces meet sharply, and smooth where they don't (Blender's Auto Smooth)."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from orrunfx.app.geo_overlay import OverlayMesh, shaded  # noqa: E402

BOX = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
SIDES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def test_a_box_is_flat_on_every_side():
    tris = np.array([t for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))], np.uint32)
    P, N, T = shaded(OverlayMesh(points=BOX, tris=tris))
    assert np.allclose(P[T], BOX[tris]) and T.dtype == tris.dtype
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    assert np.allclose(N[T], (n / np.linalg.norm(n, axis=1)[:, None])[:, None], atol=1e-4)


def test_a_ball_stays_smooth():
    a, b = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 32, endpoint=False), indexing="ij")
    P = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3).astype(np.float32)
    i = np.arange(17 * 32).reshape(17, 32)
    p, q, r, s = i[:-1], i[1:], np.roll(i[1:], -1, 1), np.roll(i[:-1], -1, 1)
    tris = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((p, q, r), (p, r, s))]).astype(np.uint32)
    assert len(shaded(OverlayMesh(points=P, tris=tris))[0]) == len(P)
