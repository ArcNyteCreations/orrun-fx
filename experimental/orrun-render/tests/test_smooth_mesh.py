# SPDX-License-Identifier: GPL-3.0-or-later
"""Meshes with normals at their vertices are shaded smooth (scene.Mesh.normals)."""
from __future__ import annotations

import numpy as np
import pytest

from orrunrender.scene import Camera, Scene, quad, uv_sphere


def _ball(n: int, smooth: bool) -> np.ndarray:
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    cam = Camera(position=(0, -3.2, 0.4), target=(0, 0, 0), up=(0, 0, 1), fov_deg=26, width=48, height=48)
    sc = Scene(camera=cam, max_bounces=1)
    v, t = uv_sphere((0, 0, 0), 0.6, n, n // 2)
    out = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    side = np.sign((out * v[t].mean(1)).sum())
    sc.add_mesh("ball", v, t, sc.add_material(albedo=(0.7, 0.7, 0.7)), side * v if smooth else None)
    sc.add_mesh("lamp", *quad((-3, -3, 3), (0, 2, 0), (2, 0, 0)),
                sc.add_material(albedo=(0, 0, 0), emission=(9.0, 9.0, 9.0)))
    r = FilmRenderer(sc, "vulkan")
    r.render(48, seed=3)
    return np.asarray(r.image("srgb"), np.float64).mean(-1)[14:34, 14:34]  # inside the ball's outline


def test_a_coarse_ball_with_normals_is_shaded_as_a_fine_one():
    fine = _ball(96, False)
    flat, smooth = _ball(12, False), _ball(12, True)
    err = [np.sqrt(((a - fine) ** 2).mean()) for a in (flat, smooth)]
    assert err[1] < 0.5 * err[0], err


def test_normals_must_match_the_vertices_and_are_saved(tmp_path):
    sc = Scene()
    m = sc.add_material(albedo=(0.5, 0.5, 0.5))
    v, t = quad((0, 0, 0), (1, 0, 0), (0, 1, 0))
    with pytest.raises(ValueError, match="normals"):
        sc.add_mesh("bad", v, t, m, np.zeros((len(v) + 1, 3)))
    sc = Scene()
    m = sc.add_material(albedo=(0.5, 0.5, 0.5))
    sc.add_mesh("a", v, t, m)
    sc.add_mesh("b", v, t, m, np.tile((0.0, 0.0, 1.0), (len(v), 1)))
    sc.save(tmp_path / "s.npz")
    back = Scene.load(tmp_path / "s.npz")
    assert back.meshes[0].normals is None and np.allclose(back.meshes[1].normals, (0, 0, 1))
