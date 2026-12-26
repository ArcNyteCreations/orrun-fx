# SPDX-License-Identifier: GPL-3.0-or-later
"""Deforms (recipe kind ``deform``): identity at zero, distance bound kept (|grad| <= 1.05), bend keeps the
centre line's length, lattice at rest is identity, curve deform lays a cylinder on the curve
(docs/plans/modeling-build.md acceptance 3 and 5)."""

import json

import numpy as np
import pytest

from orrunfx.fields.core.recipe import Recipe

BAR = {"kind": "box", "size": [1.0, 0.1, 0.1]}  # long along x


def _model(op: dict, child=BAR) -> Recipe:
    r = Recipe()
    r.add("c", dict(child), make_root=True)
    r.add("d", {"kind": "deform", "child": "c", **op}, make_root=True)
    return r


def _grid(lo, hi, n=36):
    axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), (np.asarray(hi) - lo) / (n - 1)


def _max_slope(r: Recipe, n=36) -> float:
    lo, hi = r.bounds()
    pad = 0.3 * (hi - lo)
    p, h = _grid(lo - pad, hi + pad, n)
    d = r.distance(p).reshape(n, n, n)
    g = [np.abs(np.diff(d, axis=a)) / h[a] for a in range(3)]
    return float(max(x.max() for x in g))


OPS = {
    "bend": {"op": "bend", "angle": 90.0, "length": 1.0, "axis": 0, "toward": 2},
    "twist": {"op": "twist", "angle": 180.0, "axis": 0},
    "taper": {"op": "taper", "amount": 1.0, "axis": 0},
    "stretch": {"op": "stretch", "factor": 1.5, "axis": 0},
    "wave": {"op": "wave", "amplitude": 0.05, "wavelength": 0.5, "axis": 0, "toward": 2},
    "lattice": {"op": "lattice", "lo": [-0.5, -0.05, -0.05], "hi": [0.5, 0.05, 0.05], "counts": [3, 2, 2],
                "offsets": [[0, 0, 0], [0, 0, 0.15], [0, 0, 0]] * 4},
    "curve": {"op": "curve", "axis": 0,
              "points": [[np.cos(t) - 1.0, np.sin(t), 0.0] for t in np.linspace(0, 1.2, 40)]},
    "noise": {"op": "noise", "amplitude": 0.01, "scale": 0.1, "octaves": 3, "seed": 2},
    "image": {"op": "image", "amplitude": 0.01, "extent": 1.2, "axis": 2,
              "pixels": (np.add.outer(np.sin(np.linspace(0, 6, 32)), np.cos(np.linspace(0, 4, 32))) * 0.25 + 0.5).tolist()},
}  # fmt: skip
ZERO = {"bend": {"angle": 0.0}, "twist": {"angle": 0.0}, "taper": {"amount": 0.0}, "stretch": {"factor": 1.0},
        "wave": {"amplitude": 0.0}, "lattice": {"offsets": [[0, 0, 0]] * 12}, "noise": {"amplitude": 0.0},
        "image": {"amplitude": 0.0}}  # fmt: skip


@pytest.mark.parametrize("op", sorted(ZERO))
def test_zero_amount_is_identity(op):
    plain = Recipe()
    plain.add("c", dict(BAR), make_root=True)
    p, _ = _grid([-0.8, -0.3, -0.3], [0.8, 0.3, 0.3], 14)
    r = _model({**OPS[op], **ZERO[op]})
    assert np.abs(r.distance(p) - plain.distance(p)).max() < 1e-9


@pytest.mark.parametrize("op", sorted(OPS))
def test_distance_bound_kept(op):
    assert _max_slope(_model(OPS[op])) <= 1.05


@pytest.mark.parametrize("op", sorted(OPS))
def test_deform_moves_the_surface_and_bounds_hold(op):
    r = _model(OPS[op])
    lo, hi = r.bounds()
    p, _ = _grid(lo - 0.05, hi + 0.05, 30)
    d = r.distance(p)
    inside = p[d < 0]
    assert len(inside) and np.all(inside >= lo - 1e-6) and np.all(inside <= hi + 1e-6)


def test_bend_keeps_centre_line_length():
    r = _model(OPS["bend"])
    # the bent bar's centre line: a quarter arc of radius 1 / k = length / angle
    R = 1.0 / (np.pi / 2)
    t = np.linspace(-0.45, 0.45, 181) / R
    centre = np.stack([R * np.sin(t), np.zeros_like(t), R - R * np.cos(t)], 1)
    assert np.abs(r.distance(centre) + 0.05).max() < 1e-6  # on the centre line: half the bar's thickness inside
    length = np.linalg.norm(np.diff(centre, axis=0), axis=1).sum()
    assert abs(length - 0.9) < 0.009
    # the ends sit where the arc of the original length ends
    end = r.distance(np.array([[R * np.sin(0.5 / R), 0.0, R - R * np.cos(0.5 / R)]]))
    assert abs(end[0]) < 1e-6  # the end face's centre


def test_curve_deform_lays_a_cylinder_on_the_curve():
    cyl = {"kind": "capsule", "a": [0.0, 0.0, 0.0], "b": [1.0, 0.0, 0.0], "radius": 0.05}
    r = _model(OPS["curve"], cyl)
    pts = np.asarray(OPS["curve"]["points"])
    # sample the curve itself up to the capsule's length: all at -radius
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    on = pts[(s > 0.02) & (s < 0.98)]
    assert np.abs(r.distance(on) + 0.05).max() < 0.01  # within one cell (1 cm)


def test_twist_keeps_volume():
    sq = {"kind": "box", "size": [1.0, 0.3, 0.1]}
    p = np.random.default_rng(3).uniform([-0.6, -0.4, -0.4], [0.6, 0.4, 0.4], (400_000, 3))
    v0 = (_model(ZERO["twist"] | {"op": "twist", "axis": 0}, sq).distance(p) < 0).mean()
    v1 = (_model(OPS["twist"], sq).distance(p) < 0).mean()
    assert abs(v1 / v0 - 1) < 0.03


# -- nodes ------------------------------------------------------------------------------------------------------
NODES = [
    ("field_simple_deform", {"mode": "bend", "angle": 90.0}),
    ("field_simple_deform", {"mode": "twist", "angle": 180.0}),
    ("field_simple_deform", {"mode": "taper", "factor": -0.5}),
    ("field_simple_deform", {"mode": "stretch", "factor": 0.5}),
    ("field_wave", {}),
    ("field_lattice_deform", {"counts": [3, 2, 2], "offsets": json.dumps([[0, 0, 0], [0, 0, 0.1], [0, 0, 0]] * 4)}),
    ("field_texture_displace", {"amplitude": 0.004, "scale": 0.05}),
]  # fmt: skip


@pytest.mark.parametrize(("kind", "params"), NODES, ids=[f"{k}-{p.get('mode', '')}" for k, p in NODES])
def test_deform_nodes_cook_and_keep_a_distance_bound(kind, params):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "bar", {"size": [1.0, 0.1, 0.1]})
    e.create_node(kind, "d", params)
    e.connect("bar", "field", "d", "field")
    f = e.field("d")
    r = f.recipe()
    assert _max_slope(r, 30) <= 1.05
    p, _ = _grid([-0.5, -0.05, -0.05], [0.5, 0.05, 0.05], 8)
    assert np.abs(r.distance(p) - Recipe.from_dict(e.field("bar").recipe().to_dict()).distance(p)).max() > 1e-3


def test_shrinkwrap_lays_a_skin_on_the_target():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.3})
    e.create_node("field_box", "strap", {"size": [0.1, 1.0, 1.0]})
    e.create_node("field_shrinkwrap", "w", {"offset": 0.001, "thickness": 0.004})
    e.connect("strap", "field", "w", "field")
    e.connect("ball", "field", "w", "target")
    r = e.field("w").recipe()
    assert r.distance(np.array([[0.0, 0.0, 0.303]]))[0] < 0  # inside the skin, just outside the ball
    assert r.distance(np.array([[0.0, 0.0, 0.31]]))[0] > 0
    assert r.distance(np.array([[0.0, 0.0, 0.29]]))[0] > 0  # the ball itself is not part of the result
    assert r.distance(np.array([[0.0, 0.303, 0.0]]))[0] < 0
    assert r.distance(np.array([[0.2, 0.0, 0.225]]))[0] > 0  # outside the strap's width
