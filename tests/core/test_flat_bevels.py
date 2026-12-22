# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat bevels: every edge at once (Field Filter chamfer, chamfer_inside) and a box's or cylinder's own edges, against
their closed forms (docs/plans/live-cutter.md, gates 1 to 4)."""

import numpy as np
import pytest

pytest.importorskip("splatchar.model.recipe")

from orrunfx.core.commands import CommandError, Engine

S = np.sqrt(0.5)
W, CELL = 0.012, 0.004


def make(shape, params, kind=None, width=W):
    e = Engine()
    e.create_node(shape, "part", params)
    e.set_node_flag("part", "display")
    if kind:
        n = e.field_bevel_all("part", width, kind)["node"]
        e.set_node_param(n, "cell", CELL)
        return e, e.field(n)
    return e, e.field("part")


def grad(f, p, h=2e-5):
    p = np.asarray(p, float)
    return np.stack([f.distance(p + h * a) - f.distance(p - h * a) for a in np.eye(3)], -1) / (2 * h)


def strip(rng, n=400):
    """Points on the flat bevel along the box's edge x = 0.2, z = 0.05, and its two rims."""
    y, u = rng.uniform(-0.12, 0.12, n), rng.uniform(0, W, n)
    return np.stack([0.2 - u, y, 0.05 - W + u], 1)


@pytest.mark.parametrize("own", [False, True])
def test_a_bevelled_box_is_the_exact_one_with_sharp_rims(own):
    size = [0.4, 0.3, 0.1]
    _, f = make("field_box", {"size": size, "corner_radius": W, "corner_style": "flat"} if own else {"size": size},
                None if own else "chamfer")
    rng = np.random.default_rng(1)
    assert np.abs(f.distance(strip(rng))).max() < 2e-5
    flat = np.stack([rng.uniform(-0.18, 0.18, 400), rng.uniform(-0.13, 0.13, 400), np.full(400, 0.05)], 1)
    assert np.abs(f.distance(flat)).max() < 1e-9
    # a tenth of a cell to each side of a rim the normal is already the flat face's, and the bevel's
    y = rng.uniform(-0.1, 0.1, 50)
    d = 0.1 * CELL
    top = grad(f, np.stack([np.full(50, 0.2 - W - d), y, np.full(50, 0.05)], 1))
    slope = grad(f, np.stack([np.full(50, 0.2 - W + d), y, np.full(50, 0.05 - d)], 1))
    np.testing.assert_allclose(top, np.tile([0, 0, 1.0], (50, 1)), atol=0.02)
    np.testing.assert_allclose(slope, np.tile([S, 0, S], (50, 1)), atol=0.02)


@pytest.mark.parametrize("own", [False, True])
def test_a_cylinders_rim_becomes_a_cone(own):
    p = {"radius": 0.1, "height": 0.1}
    _, f = make("field_cylinder", {**p, "edge_radius": W, "edge_style": "flat"} if own else p, None if own else "chamfer")
    rng = np.random.default_rng(2)
    a, u = rng.uniform(0, 2 * np.pi, 400), rng.uniform(0, W, 400)
    r = 0.1 - u
    assert np.abs(f.distance(np.stack([r * np.cos(a), r * np.sin(a), 0.05 - W + u], 1))).max() < 5e-5


def bracket(kind):
    e = Engine()
    e.create_node("field_box", "foot", {"size": [0.4, 0.2, 0.05], "center": [0, 0, 0.025]})
    e.create_node("field_box", "wall", {"size": [0.05, 0.2, 0.3], "center": [-0.175, 0, 0.15]})
    e.create_node("field_boolean", "u", {"mode": "union"})
    e.connect("foot", "field", "u", "a")
    e.connect("wall", "field", "u", "b")
    e.set_node_flag("u", "display")
    n = e.field_bevel_all("u", W, kind)["node"]
    e.set_node_param(n, "cell", CELL)
    return e.field("u"), e.field(n)


def test_an_edge_that_runs_into_a_wall_does_not_notch_it():
    before, after = bracket("chamfer")
    rng = np.random.default_rng(3)  # the wall's inner face, over the foot and past the foot's own bevels' ends
    y, z = rng.uniform(-0.085, 0.085, 500), rng.uniform(0.052, 0.28, 500)
    p = np.stack([np.full(500, -0.15), y, z], 1)
    np.testing.assert_allclose(after.distance(p), before.distance(p), atol=1e-9)


def test_inside_corners_get_a_flat_too_and_outside_edges_stay():
    before, after = bracket("chamfer_inside")
    y, u = np.linspace(-0.08, 0.08, 50), np.linspace(0, W, 50)
    p = np.stack([-0.15 + u, y, 0.05 + W - u], 1)
    assert np.abs(after.distance(p)).max() < 5e-5
    edge = np.stack([np.full(50, 0.2), y, np.full(50, 0.05)], 1)
    np.testing.assert_allclose(after.distance(edge), before.distance(edge), atol=1e-9)


def test_the_compiled_core_and_the_recipe_agree():
    from orrunfx.unified import sdf_native

    pytest.importorskip("orrunfx_core")
    rng = np.random.default_rng(4)
    parts = [make("field_box", {"size": [0.4, 0.3, 0.1]}, "chamfer")[1],
             make("field_box", {"size": [0.4, 0.3, 0.1], "corner_radius": W, "corner_style": "flat"})[1],
             make("field_cylinder", {"radius": 0.1, "height": 0.1, "edge_radius": W, "edge_style": "flat"})[1]]
    for f in parts:
        run = sdf_native.compiled(f.recipe())
        assert run is not None
        p = rng.uniform(-0.23, 0.23, (20000, 3))
        np.testing.assert_allclose(run(p), f.recipe().distance(p), atol=1e-12)


def test_bevelling_every_edge_refuses_nonsense():
    e, _ = make("field_box", {"size": [0.4, 0.3, 0.1]})
    for bad in ({"kind": "wavy", "width": 0.01}, {"width": 0.0}, {"width": True}):
        with pytest.raises(CommandError):
            e.field_bevel_all("part", **bad)


def test_a_pockets_corners_are_mitred():
    e = Engine()
    e.create_node("field_box", "part", {"size": [0.4, 0.3, 0.1]})
    e.create_node("field_box", "pocket", {"size": [0.1, 0.08, 0.1], "center": [0, 0, 0.05]})
    e.create_node("field_boolean", "b", {"mode": "subtract"})
    e.connect("part", "field", "b", "a")
    e.connect("pocket", "field", "b", "b")
    e.set_node_flag("b", "display")
    f = e.field(e.field_bevel_all("b", 0.01)["node"])
    p = np.random.default_rng(5).uniform([-0.08, -0.07, 0.035], [0.08, 0.07, 0.05], (100_000, 3))
    grown = np.clip(0.01 - (0.05 - p[:, 2]), 0, None)  # the mouth is wider by what is left of the bevel
    void = (np.abs(p[:, 0]) < 0.05 + grown) & (np.abs(p[:, 1]) < 0.04 + grown)
    d = f.distance(p)
    assert not (((d > 0) != void) & (np.abs(d) > 2e-5)).any()


def test_a_wide_bevel_costs_no_more_than_a_narrow_one():
    _, f = make("field_box", {"size": [0.4, 0.3, 0.25]}, "chamfer", 0.1)
    recipe = f.recipe()
    from splatchar.model import band

    tiles = sum(len(band.get(n["band"]).tiles) for n in recipe.nodes.values() if n["kind"] == "band")
    u = np.linspace(0, 0.1, 50)
    assert np.abs(f.distance(np.stack([0.2 - u, 0 * u, 0.025 + u], 1))).max() < 5e-5
    assert tiles < 20_000


def test_an_offset_or_shell_after_the_bevel_follows_it():
    """The bevel's own plane is the nearest face for 2.4 widths into a right-angled edge, so that much is stored."""
    size = [0.4, 0.3, 0.1]
    _, own = make("field_box", {"size": size, "corner_radius": W, "corner_style": "flat"})
    _, f = make("field_box", {"size": size}, "chamfer")
    u = np.random.default_rng(3).uniform([0.0, -0.1, 0.0], [0.045, 0.1, 0.045], (4000, 3))
    p = np.stack([0.2 - u[:, 0], u[:, 1], 0.05 - u[:, 2]], 1)
    assert np.abs(f.distance(p) - own.distance(p))[own.distance(p) < 0].max() < 1e-4


def test_an_older_compiled_core_never_reads_a_flat_bevel_as_round(monkeypatch):
    from orrunfx.core import native
    from orrunfx.unified import sdf_native

    _, f = make("field_box", {"size": [0.4, 0.3, 0.1], "corner_radius": W, "corner_style": "flat"})
    had = native.has
    monkeypatch.setattr(native, "has", lambda name: name != "FIELD_PROGRAM" and had(name))
    assert sdf_native.compile_model(f) is None and sdf_native.compiled(f) is None


@pytest.mark.parametrize("node", [{"kind": "box", "size": [1, 1, 1]}, {"kind": "cylinder", "radius": 1, "height": 1}])
def test_a_flat_bevel_is_not_turned_round_by_a_cage(node):
    from splatchar.model import cage_edit as CE

    with pytest.raises(CE.CageError, match="flat bevels"):
        CE.primitive({**node, "round": 0.1, "flat": True})
    CE.primitive({**node, "round": 0.1})
