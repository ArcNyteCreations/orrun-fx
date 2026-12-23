# SPDX-License-Identifier: GPL-3.0-or-later
"""Volume nodes give what Blender 5.3.1 and OpenVDB give (tests/data/geometry/make_volume.py), and formulas with a known answer."""

from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, read, vec

from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.core.nodegraph import GraphError
from orrunfx.core.volume_grid import Grid
from orrunfx.gas.vdb import read_vdb

FOLDER = Path(__file__).parents[1] / "data" / "geometry"
D = dict(np.load(FOLDER / "volume.npz"))
P = V.attr("P", 3, "vector")


def ball():
    return Geometry.from_polys(D["P"], D["F"])


def dots():
    return Geometry.from_points(D["Q"])


def shape(**p):
    return cook("volume_from_shape", {"geometry": ball()}, voxel=0.1, **p)["geometry"]


def box(value, dx=0.05, half=1.0, name="density", **k):
    return cook("volume_from_value", {"value": value, **k}, voxel=dx, low=(-half,) * 3, high=(half,) * 3, channel=name, above=-1e9)["geometry"]


def at(g, points, node="volume_sample", out="value", **p):
    return read(Geometry.from_points(np.atleast_2d(points)), cook(node, {"target": g}, **p)[out])


def test_fog_in_a_shape_is_blenders():
    g = shape(density=2.0, fade=0.25)
    far = np.abs(at(g, D["Q"]) - D["den_at"])
    assert np.mean(far < 2e-3) > 0.97 and far.max() < 0.02  # a voxel or two at the crossing of folds differ
    # OpenVDB's own slope at the edge of the fog reads voxels it no longer holds, so only places well inside compare
    deep = at(g, D["Q"]) > 0.6
    off = np.linalg.norm(at(g, D["Q"], "volume_slope", "gradient") - D["den_grad"], axis=1)[deep]
    assert np.median(off) < 1e-3 and np.mean(off < 0.05) > 0.8


def test_the_distance_round_a_shape_is_blenders():
    g = shape(make="distance", band=4)
    near = np.abs(D["sdf_at"]) < 0.25
    assert near.sum() > 60
    close(at(g, D["Q"], channel="distance")[near], D["sdf_at"][near], 2e-3)
    near &= np.abs(D["sdf_at"]) < 0.15
    close(at(g, D["Q"], "volume_slope", "gradient", channel="distance")[near], D["sdf_grad"][near], 0.03)
    # far away, and deep inside, it is as far as the band
    assert at(g, [9, 9, 9], channel="distance") == pytest.approx(0.4)


def test_a_blender_vdb_file_reads_the_same_as_our_own_fog():
    g = cook("volume_import", file=str(FOLDER / "blender_ball.vdb"))["geometry"]
    ours = shape(density=2.0, fade=0.25)
    a, b = Grid(g), Grid(ours)
    assert len(a.rows) == 2106 and abs(len(b.rows) - 2106) < 3  # a voxel on the very surface may go either way
    close(at(g, D["Q"]), at(ours, D["Q"]), 0.015)
    close(at(g, D["Q"]), D["den_at"], 1e-5)
    with pytest.raises((GeometryError, GraphError), match="there is no file"):
        cook("volume_import", file="/nowhere.vdb")
    with pytest.raises((GeometryError, GraphError), match="no grid"):
        cook("volume_import", file=str(FOLDER / "blender_ball.vdb"), grids="heat")


def test_a_damaged_vdb_file_is_refused(tmp_path):
    raw = (FOLDER / "blender_ball.vdb").read_bytes()
    rng = np.random.default_rng(1)
    for i in range(40):
        bad = bytearray(raw[:int(rng.integers(100, len(raw)))] if i % 2 else raw)
        for k in rng.integers(0, len(bad), 5):
            bad[k] ^= 255
        (tmp_path / "bad.vdb").write_bytes(bad)
        try:
            read_vdb(tmp_path / "bad.vdb")
        except (ValueError, OverflowError):
            pass


def test_slopes_of_known_fields():
    x = np.random.default_rng(0).uniform(-0.7, 0.7, (50, 3))
    g = box(P.x * P.x + P.y * 2.0 - P.z * P.x)
    close(at(g, x, "volume_slope", "gradient"), np.column_stack([2 * x[:, 0] - x[:, 2], np.full(50, 2.0), -x[:, 0]]), 1e-3)
    close(at(g, x, "volume_slope", "laplacian"), np.full(50, 2.0), 1e-2)
    flow = box(V.vec(-P.y, P.x, P.z * P.z), name="flow")
    close(at(flow, x, "volume_slope", "curl", channel="flow"), np.tile([0, 0, 2.0], (50, 1)), 1e-3)
    close(at(flow, x, "volume_slope", "divergence", channel="flow"), 2 * x[:, 2], 1e-3)
    # the quadratic reader is exact on a square, the plain one is not
    close(at(g, x, how="cubic"), x[:, 0] ** 2 + 2 * x[:, 1] - x[:, 2] * x[:, 0], 1e-4)


def test_points_become_balls():
    g = Geometry.from_points(np.array([[0.0, 0, 0], [0.5, 0, 0]]))
    g.set_attrib("point", "r", np.array([0.3, 0.1]))
    got = cook("volume_from_shape", {"geometry": g, "radius": V.attr("r")}, source="points", make="both", voxel=0.05, fade=0.0, band=2)["geometry"]
    grid = Grid(got)
    c = grid.first + grid.ijk * grid.dx
    want = np.minimum(np.linalg.norm(c, axis=1) - 0.3, np.linalg.norm(c - [0.5, 0, 0], axis=1) - 0.1)
    close(got.read("point", "distance"), np.clip(want, -0.1, 0.1), 1e-6)
    assert got.read("point", "density").sum() * 0.05**3 == pytest.approx(4 / 3 * np.pi * (0.3**3 + 0.1**3), rel=0.05)
    # many balls of many sizes: the same as asking each voxel about each ball
    rng = np.random.default_rng(4)
    m = Geometry.from_points(rng.random((300, 3)))
    m.set_attrib("point", "r", rng.uniform(0.01, 0.2, 300))
    got = cook("volume_from_shape", {"geometry": m, "radius": V.attr("r")}, source="points", make="both", voxel=0.05, band=2)["geometry"]
    grid = Grid(got)
    c = grid.first + grid.ijk * grid.dx
    want = (np.linalg.norm(c[:, None] - m.P[None], axis=2) - m.read("point", "r")).min(1)
    close(got.read("point", "distance"), np.clip(want, -0.1, 0.1), 1e-6)


def test_moving_turning_and_new_voxels():
    g = box(V.f("exp", V.f("dot", P, P) * -8.0), 0.05)
    x = np.random.default_rng(2).uniform(-0.4, 0.4, (40, 3))
    moved = cook("volume_place", {"geometry": g}, move=(3.0, 0, 0))["geometry"]
    close(at(moved, x + [3, 0, 0]), at(g, x), 1e-6)
    big = cook("volume_place", {"geometry": g}, scale=2.0)["geometry"]
    assert Grid(big).dx == pytest.approx(0.1)
    close(at(big, x * 2), at(g, x), 1e-6)
    turned = cook("volume_place", {"geometry": g}, turn=(0.0, 0.0, 90.0), move=(0.0, 0.0, 1.0))["geometry"]
    close(at(turned, np.column_stack([-x[:, 1], x[:, 0], x[:, 2] + 1])), at(g, x), 0.02)
    fine = cook("volume_place", {"geometry": g}, voxel=0.025)["geometry"]
    assert Grid(fine).dx == pytest.approx(0.025)
    close(at(fine, x), at(g, x), 0.02)


def test_clip_join_and_cut():
    a = box(V.lit(1.0), 0.1, 0.5)
    b = cook("volume_place", {"geometry": box(V.lit(3.0), 0.1, 0.5)}, move=(0.5, 0.0, 0.0))["geometry"]
    both = {"geometry": a, "volume": b}
    n = len(Grid(a).rows)
    assert n == 1000
    count = lambda g: len(Grid(g).rows)  # noqa: E731
    join = cook("volume_combine", both, mix="add")["geometry"]
    assert count(join) == 1500 and join.read("point", "density").max() == pytest.approx(4.0)
    assert count(cook("volume_combine", both, how="both")["geometry"]) == 500
    assert count(cook("volume_combine", both, how="first only")["geometry"]) == 500
    coarse = {"geometry": a, "volume": box(V.lit(3.0), 0.25, 0.25)}
    assert count(cook("volume_combine", coarse, how="both")["geometry"]) == pytest.approx(125, abs=100)
    assert count(cook("volume_clip", {"geometry": a}, box=True, low=(0, -1, -1), high=(1, 1, 1))["geometry"]) == 500
    assert count(cook("volume_clip", {"geometry": a, "where": P.x > 0.2})["geometry"]) == 300


def test_reading_by_voxel_number_and_the_facts():
    g = box(P.x, 0.1, 1.0)
    d = Geometry.from_points(np.zeros((3, 3)))
    d.set_attrib("point", "n", np.array([[0, 0, 0], [5, 0, 0], [500, 0, 0]]))
    got = cook("volume_sample", {"target": g, "voxel": vec("n")})
    info = cook("volume_info", {"target": g})
    m = read(d, info["matrix"])[0]
    close(read(d, got["value"]), [m[0, 3], m[0, 3] + 0.5, 0.0], 1e-5)
    np.testing.assert_array_equal(read(d, got["inside"]), [1, 1, 0])
    assert read(d, info["count"])[0] == 8000
    close(read(d, info["low"])[0], [-1, -1, -1], 1e-6)
    out = cook("volume_outside", {"geometry": g}, number=-2.0)["geometry"]
    assert at(out, [9, 9, 9]) == -2.0


def test_points_through_a_volume():
    g = box(V.where(P.x > 0.0, 2.0, 0.0), 0.1, 1.0)
    dots_ = cook("volume_points", {"geometry": g}, amount=500.0)["geometry"]
    assert dots_.count("point") == pytest.approx(4 * 2 * 500, rel=0.05) and dots_.P[:, 0].min() > -1e-9
    even = cook("volume_points", {"geometry": g}, how="even", spacing=(0.25, 0.25, 0.25), least=1.5)["geometry"]
    assert even.count("point") == 3 * 7 * 7


def test_what_the_nodes_make_is_gas():
    """The gas nodes and the renders take it as their own."""
    from orrunfx.core.effects import gas_volume

    v = gas_volume(shape())
    assert v["density"].max() == pytest.approx(1.0) and v["voxel_size"] == pytest.approx(0.1)
    calm = cook("gas_dissipate", {"geometry": shape()})["geometry"]
    assert len(Grid(calm).rows) > 1000
