# SPDX-License-Identifier: GPL-3.0-or-later
"""Lit viewport quality (Tora, Dec 12: jagged, "tearing" mesh edges; hard to tell if shaders work):
Shader Check."""

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app import shader_check as SC


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_shader_check_rack_sits_in_front_of_the_scene_on_the_ground():
    lo, hi = np.array([-2.0, -1.0, 0.0]), np.array([3.0, 2.0, 2.5])
    rack = SC.layout(lo, hi, ground=0.0)
    assert [n for n, _, _ in rack] == list(SC.MATERIALS)
    from orrunfx.look import LIBRARY

    assert all(n in LIBRARY for n in SC.MATERIALS)
    for _, c, r in rack:
        assert c[1] + r < lo[1]  # never inside or behind the scene
        assert c[2] == pytest.approx(r)  # resting on the floor
    cs = np.array([c for _, c, _ in rack])
    d = np.linalg.norm(cs[:, None] - cs[None], axis=-1) + np.eye(len(cs)) * 1e9
    assert d.min() > 2 * rack[0][2]  # no two spheres touch
    blo, bhi = SC.bounds(rack)
    assert (bhi - blo)[0] >= hi[0] - lo[0] - 1e-9 or (bhi - blo)[0] >= 1.4
    assert SC.layout(None, None)  # an empty scene still gets a rack


def test_uv_sphere_is_a_unit_sphere():
    v, n = SC.uv_sphere(16, 8)
    assert v.shape[1] == 3 and len(v) % 3 == 0
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(v, n)


def test_window_shader_check_action_and_search(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(settings=None)
    w.set_shader_check(True)
    assert w.viewport.shader_check and w.act_shader_check.isChecked()
    assert w.viewport.shading in ("lit", "solid")
    assert "Turn Shader Check off" in [e.title for e in w.palette_entries()]
    w.act_shader_check.setChecked(False)
    assert not w.viewport.shader_check
    w.close()
