# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Filter and field health (docs/plans/modeling-build.md acceptance 3 and 6)."""

import numpy as np
import pytest

from orrunfx.core import native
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


def test_fillet_round_a_post_is_the_exact_arc():
    """A post on a plate: the fillet is a ring's arc. It came out up to 1.1 mm off with its slope 27 degrees out
    (streaks and a false crease), because a correction carries the old corner's kink through the new surface."""
    e = Engine()
    R, r = 0.06, 0.02
    e.create_node("field_box", "slab", {"size": [0.4, 0.25, 0.08]})
    e.create_node("field_cylinder", "post", {"radius": R, "height": 0.3, "center": [0, 0, 0.1]})
    e.create_node("field_boolean", "u", {"mode": "union"})
    e.connect("slab", "field", "u", "a")
    e.connect("post", "field", "u", "b")
    f = _filtered(e, "u", "fillet", r, cell=0.004)
    th, ph = (a.ravel() for a in np.meshgrid(np.linspace(0, 2 * np.pi, 200), np.linspace(0.03, np.pi / 2 - 0.03, 40)))
    out = np.c_[np.cos(th), np.sin(th), 0 * th]
    n = out * np.cos(ph)[:, None] + np.array([0, 0, 1.0]) * np.sin(ph)[:, None]  # out of the solid
    P = out * (R + r) + [0, 0, 0.04 + r] - r * n
    assert np.abs(f.distance(P)).max() < 0.1e-3
    tilt = np.degrees(np.arccos(np.clip((FL._normals(f, P, 0.0016) * n).sum(1), -1, 1)))
    assert tilt.max() < 3.0
    # every other corner is the plate's own, to the last bit
    y = np.linspace(-0.12, 0.12, 50)
    edge = np.concatenate([np.c_[0 * y + 0.2 + a, y, 0 * y + 0.04 + b] for a in (-1e-3, 0, 1e-3) for b in (-1e-3, 0, 1e-3)])
    assert (f.distance(edge) == e.field("u").distance(edge)).all()
    assert f.recipe().lipschitz() < 4  # no steps inside (the view marches by it)


@pytest.mark.skipif(not native.has("FIELD_PROGRAM"), reason="orrunfx_core (compiled core) not installed")
def test_the_compiled_core_reads_whole_bands_the_same():
    from orrunfx.unified import sdf_native

    e = Engine()
    _plates(e)
    p = np.random.default_rng(2).uniform(-0.25, 0.35, (20_000, 3))
    for kind in ("fillet", "round", "gaussian"):
        f = _filtered(e, "corner", kind, 0.02, cell=0.005, steps=2)
        assert f.nodes[f.root]["op"] == {"fillet": "min", "round": "max", "gaussian": "set"}[kind]
        assert sdf_native.compile_model(f) is not None
        assert np.abs(sdf_native.distance(f)(p) - f.distance(p)).max() < 1e-9
        e.delete_node("flt")


def test_an_old_filter_node_keeps_its_shape():
    """Version 1 in a saved scene cooks as before; Upgrade gives the new surface (docs/SCENE_FORMAT.md)."""
    e = Engine()
    _plates(e)
    _filtered(e, "corner", "fillet", 0.03, cell=0.005)
    e.scene.graph["nodes"]["flt"]["version"] = 1
    e.set_node_param("flt", "steps", 7)
    old = e.field("flt")
    assert "op" not in old.nodes[old.root]
    e.upgrade_node("flt")
    new = e.field("flt")
    assert new.nodes[new.root]["op"] == "min"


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
