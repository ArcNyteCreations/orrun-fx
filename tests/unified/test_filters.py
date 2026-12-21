# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Filter and field health (docs/plans/modeling-build.md acceptance 3 and 6)."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.fields import filters as FL


def _plates(e: Engine, name="corner"):
    # an L of two plates: the inside corner runs along y at x = z = 0.05 (the plates' inner faces)
    e.create_node("field_box", "floor", {"size": [0.4, 0.2, 0.1]})
    e.create_node("field_box", "wall", {"size": [0.1, 0.2, 0.4], "center": [-0.15, 0.0, 0.15]})
    e.create_node("field_boolean", name, {"mode": "union"})
    e.connect("floor", "field", name, "a")
    e.connect("wall", "field", name, "b")


def _filtered(e, src, filt, radius=0.0, cell=0.002, steps=8):
    e.create_node("field_filter", "flt", {"filter": filt, "radius": radius, "cell": cell, "steps": steps})
    e.connect(src, "field", "flt", "field")
    return e.field("flt")


def test_fillet_rounds_the_inside_corner_to_the_radius():
    e = Engine()
    _plates(e)
    r = 0.03
    f = _filtered(e, "corner", "fillet", r, cell=0.003)
    # inside corner at (-0.1, y, 0.05); a fillet of radius r has its arc centre at (-0.1 + r, 0.05 + r)
    c = np.array([-0.1 + r, 0.0, 0.05 + r])
    ang = np.linspace(0.05, np.pi / 2 - 0.05, 30)
    arc = c + r * np.stack([-np.cos(ang), np.zeros_like(ang), -np.sin(ang)], 1)
    assert np.abs(f.distance(arc)).max() < 0.15 * r
    # outside corners untouched: the floor's far top edge stays sharp
    edge = np.array([[0.2, 0.0, 0.05], [0.199, 0.0, 0.0499]])
    assert np.abs(f.distance(edge) - e.field("corner").distance(edge)).max() < 5e-4


def test_round_rounds_outside_corners_only():
    e = Engine()
    e.create_node("field_box", "b", {"size": [0.2, 0.2, 0.2]})
    r = 0.02
    f = _filtered(e, "b", "round", r)
    corner_dir = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    centre = np.array([0.1 - r, 0.0, 0.1 - r])
    assert abs(f.distance((centre + r * corner_dir)[None])[0]) < 0.15 * r
    assert abs(f.distance(np.array([[0.1, 0.0, 0.0]]))[0]) < 5e-4  # a face centre stays put


def test_dilate_by_offset_moves_the_radius_exactly():
    e = Engine()
    e.create_node("field_sphere", "s", {"radius": 0.1})
    e.create_node("field_offset", "o", {"amount": 0.01})
    e.connect("s", "field", "o", "field")
    assert abs(e.field("o").distance(np.array([[0.11, 0.0, 0.0]]))[0]) < 1e-9


def test_smooth_halves_curvature_spread_on_a_noisy_sphere():
    e = Engine()
    e.create_node("field_sphere", "s", {"radius": 0.15})
    e.create_node("field_texture_displace", "n", {"amplitude": 0.01, "scale": 0.05, "octaves": 2})
    e.connect("s", "field", "n", "field")
    noisy = e.field("n")
    smooth = _filtered(e, "n", "smooth", radius=0.02, cell=0.003, steps=4)
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]

    def radius_spread(f):
        t = np.linspace(0.12, 0.18, 601)
        P = dirs[:, None, :] * t[None, :, None]
        d = f.distance(P.reshape(-1, 3)).reshape(len(dirs), -1)
        return np.std(t[np.argmin(np.abs(d), axis=1)])

    assert radius_spread(smooth) < 0.5 * radius_spread(noisy)


@pytest.mark.parametrize("filt", ["redistance", "gaussian", "median", "laplacian"])
def test_filters_keep_the_distance_bound(filt):
    e = Engine()
    _plates(e)
    f = _filtered(e, "corner", filt, 0.004, cell=0.004, steps=4)
    h = FL.measure(f, cell=0.004)
    assert h["lipschitz_excess"] <= 0.05 + 1e-9
    if filt == "redistance":
        assert h["grad_ok_share"] > 0.9


def test_measure_reports_volume_and_area_of_a_box():
    e = Engine()
    e.create_node("field_box", "b", {"size": [0.2, 0.1, 0.05]})
    h = FL.measure(e.field("b"), cell=0.0025)
    assert h["volume"] == pytest.approx(0.2 * 0.1 * 0.05, rel=0.03)
    assert h["area"] == pytest.approx(2 * (0.02 + 0.01 + 0.005), rel=0.05)


def test_field_health_command():
    e = Engine()
    e.create_node("field_sphere", "s", {"radius": 0.1})
    h = e.field_health("s")
    assert h["lipschitz_excess"] <= 0.05 and h["grad_ok_share"] > 0.9
    assert h["volume"] == pytest.approx(4 / 3 * np.pi * 0.1**3, rel=0.03)
