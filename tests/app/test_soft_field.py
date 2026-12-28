# SPDX-License-Identifier: GPL-3.0-or-later
"""The software fallback view draws fields as closed surfaces, not dots, and says why it is there
(docs/plans/modeling-round-two.md part F)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from orrunfx.app import soft_field as SF
from orrunfx.app.viewport import OrbitCamera
from orrunfx.core.commands import Engine
from orrunfx.unified import bricks as B
from orrunfx.unified.views import surface


@pytest.mark.parametrize("zoom", [1.0, 0.35])
def test_a_field_covers_its_silhouette(zoom):
    e = Engine()
    box = e.create_node("field_box", params={"size": [0.3, 0.2, 0.25], "corner_radius": 0.01})["id"]
    f = e.field(box)
    s = surface(B.build(f, 0.006))
    cam = OrbitCamera()
    half = np.full(3, 0.2 * zoom)
    cam.frame(-half, half)
    w, h = 480, 360
    some, wide = SF.thinned(s.P, s.N, s.cell, SF.even_width([(len(s.P), s.cell)]))
    N = s.N[some].astype(float)
    _shade, on = SF.splat(cam, s.P[some], N, np.ones(len(N)), wide, w, h)
    # the true silhouette: rays through every third pixel against the field
    yy, xx = np.mgrid[1:h:3, 1:w:3]
    fwd, right, up = (np.asarray(v, float) for v in cam.basis())
    k = np.tan(0.5 * cam.fov) / (0.5 * h)
    d = fwd + ((xx + 0.5 - w / 2) * k)[..., None] * right - ((yy + 0.5 - h / 2) * k)[..., None] * up
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    p = np.repeat(np.asarray(cam.eye(), float)[None], len(d), 0)
    hit = np.zeros(len(d), bool)
    for _ in range(80):
        v = f.distance(p)
        hit |= v < 1e-4
        p += np.maximum(v, 0)[:, None] * d
    drawn = on[yy, xx].ravel()
    assert hit.mean() > 0.1
    assert (drawn & hit).sum() >= 0.99 * hit.sum()  # main's dots: 0.2 to 0.5 of it
    assert (drawn & ~hit).sum() <= 0.05 * hit.sum()  # and no fatter than a cell round the edge


def test_the_back_does_not_show_through():
    """Two sheets a hand apart, the far one darker: only the near one's shade is seen."""
    g = np.stack(np.meshgrid(np.linspace(-0.1, 0.1, 41), np.linspace(-0.1, 0.1, 41)), -1).reshape(-1, 2)
    cam = OrbitCamera()
    cam.frame(np.full(3, -0.1), np.full(3, 0.1))
    f, r, u = (np.asarray(v, float) for v in cam.basis())
    near = g[:, :1] * r + g[:, 1:] * u - 0.05 * f
    P = np.concatenate([near, near + 0.1 * f])
    shade = np.repeat([1.0, 0.0], len(g))
    out, on = SF.splat(cam, P, np.repeat(-f[None], len(P), 0), shade, 0.005, 300, 300)
    assert on[150, 150] and on[130:170, 130:170].all()
    assert out[130:170, 130:170].min() == 1.0


def test_the_fallback_says_why(monkeypatch):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app import main_window as MW
    from orrunfx.app.vk import surface as VS

    monkeypatch.delenv("ORRUNFX_VIEWPORT", raising=False)

    def no_device():
        raise RuntimeError("no Vulkan device\nmore")

    monkeypatch.setattr(VS, "render_device", no_device)
    vp = MW.make_viewport()
    assert vp.fallback == "no Vulkan device"
    monkeypatch.setenv("ORRUNFX_VIEWPORT", "software")
    assert MW.make_viewport().fallback == ""
    app.processEvents()


def test_a_coarse_solid_just_behind_a_fine_one_stays_behind():
    """The base shape behind a panel has wider cells than the panel is deep; each still shows its own colour."""
    cam = OrbitCamera()
    cam.frame(np.full(3, -0.1), np.full(3, 0.1))
    f, r, u = (np.asarray(v, float) for v in cam.basis())

    def sheet(cell, back):
        a = np.arange(-0.1, 0.1 + 0.5 * cell, cell)
        g = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
        return g[:, :1] * r + g[:, 1:] * u + back * f

    fine, coarse = sheet(0.004, 0.0), sheet(0.02, 0.02)
    P = np.concatenate([fine, coarse])
    colour = np.concatenate([np.tile([1.0, 0.5, 0.0], (len(fine), 1)), np.tile([0.0, 0.0, 1.0], (len(coarse), 1))])
    cell = np.concatenate([np.full(len(fine), 0.004), np.full(len(coarse), 0.02)])
    out, on = SF.splat(cam, P, np.repeat(-f[None], len(P), 0), colour, cell, 300, 300)
    assert on[130:170, 130:170].all() and np.allclose(out[130:170, 130:170], [1.0, 0.5, 0.0])
