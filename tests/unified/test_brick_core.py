# SPDX-License-Identifier: GPL-3.0-or-later
"""The Rust brick core (native/orrunfx-core: bricks.rs, sdf.rs, mesh.rs).

* ``brick_build`` gives the same bits as ``BrickStore.from_distance`` sampling the same field program in the same
  batches, and (on the reference objects) the same bricks as sampling the recipe itself.
* ``sdf_eval`` agrees with the recipe to float rounding for every node kind it compiles, culling included.
* the mesh distance is exact, with the right sign on open meshes.

Sharp edges and the mesh distance also have saved answers (tests/core/test_native_reference.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.unified import bricks as B
from orrunfx.unified import meshsdf as MS
from orrunfx.unified import sdf_native as S
from orrunfx.unified.baseline import reference_field

def _same(a: B.BrickStore, b: B.BrickStore) -> bool:
    return len(a.levels) == len(b.levels) and all(
        np.array_equal(x.coord, y.coord) and np.array_equal(x.sdf, y.sdf) for x, y in zip(a.levels, b.levels))


def _recipe(nodes: dict, root: str):
    from splatchar.model.recipe import Recipe

    return Recipe(name=root, nodes=nodes, root=root)


def every_kind():
    """A recipe using every node kind the core compiles, with transforms on shapes and on operations."""
    rot = {"rotate": [10, 25, -40], "translate": [0.05, -0.02, 0.01]}
    n = {
        "bx": {"kind": "box", "size": [0.6, 0.4, 0.3], "round": 0.03, "transform": rot},
        "sp": {"kind": "sphere", "radius": 0.25, "transform": {"translate": [0.3, 0, 0], "scale": 1.2}},
        "cy": {"kind": "cylinder", "radius": 0.05, "height": 0.8, "transform": {"rotate": [90, 0, 0]}},
        "cy2": {"kind": "cylinder", "radius": 0.04, "height": 0.8, "transform": {"translate": [0.15, 0, 0]}},
        "cy3": {"kind": "cylinder", "radius": 0.04, "height": 0.8, "transform": {"translate": [-0.15, 0, 0]}},
        "to": {"kind": "torus", "major": 0.2, "minor": 0.04, "transform": {"translate": [0, 0, 0.2]}},
        "ca": {"kind": "capsule", "a": [-0.3, 0, 0], "b": [0.3, 0.1, 0], "radius": 0.05},
        "co": {"kind": "cone", "radius1": 0.1, "radius2": 0.03, "height": 0.3, "transform": {"translate": [0, 0.2, 0]}},
        "hs": {"kind": "halfspace", "normal": [0, 0.3, 1], "offset": 0.1},
        "pr": {"kind": "profile", "points": [[0, 0], [0.2, 0], [0.25, 0.1], [0.05, 0.2]], "depth": 0.1, "round": 0.01},
        "rv": {"kind": "profile", "mode": "revolve", "points": [[0.02, -0.1], [0.12, -0.05], [0.08, 0.1], [0.02, 0.1]]},
        "pl": {"kind": "polyline", "points": [[-0.2, -0.2, 0], [0, -0.25, 0.1], [0.2, -0.2, 0]], "radius": 0.02},
        "la": {"kind": "lattice", "pattern": "cubic", "cell": 0.1, "thickness": 0.02},
        "u1": {"kind": "union", "children": ["bx", "sp"], "blend": "smooth", "radius": 0.05},
        "u2": {"kind": "union", "children": ["u1", "to", "ca"], "blend": "round", "radius": 0.02},
        "s1": {"kind": "subtract", "children": ["u2", "cy", "cy2", "cy3"], "blend": "chamfer", "radius": 0.01},
        "i1": {"kind": "intersect", "children": ["s1", "hs"], "blend": "smooth", "radius": 0.02},
        "mo": {"kind": "morph", "children": ["co", "rv"], "amount": 0.3},
        "gr": {"kind": "groove", "children": ["i1", "pl"], "depth": 0.01, "width": 0.01},
        "sh": {"kind": "shell", "child": "pr", "thickness": 0.02},
        "of": {"kind": "offset", "child": "mo", "amount": 0.01},
        "mi": {"kind": "mirror", "child": "sh", "axis": 0},
        "ar": {"kind": "array", "child": "of", "count": 3, "step": [0.1, 0, 0]},
        "ra": {"kind": "radial", "child": "mi", "count": 5, "axis": 2},
        "dp": {"kind": "displace", "child": "gr", "amplitude": 0.004, "scale": 0.05, "pattern": "knurl"},
        "li": {"kind": "intersect", "children": ["la", "sp"]},
        "all": {"kind": "union", "children": ["dp", "ar", "ra", "li"], "transform": {"rotate": [0, 0, 15],
                                                                                    "scale": 0.9}},
    }
    return _recipe(n, "all")


@pytest.mark.parametrize("n", [100, 255, 256, 5000, 40_000])
def test_field_program_agrees_with_the_recipe(n):
    """Every node kind, batches below and above the recipe's culling size (256 points)."""
    r = every_kind()
    prog = S.compile_model(r)
    assert prog is not None
    p = np.random.default_rng(n).uniform(-0.6, 0.6, (n, 3))
    want = r.distance(p)
    got = native._core.sdf_eval(prog, p)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_unsupported_nodes_fall_back_to_the_recipe():
    r = _recipe({"c": {"kind": "cage", "cage": {"verts": [[0, 0, 0]], "faces": []}}}, "c")
    assert S.compile_model(r) is None
    assert S.distance(r) == r.distance


@pytest.mark.parametrize("obj,res", [("hard", 64), ("hard", 160), ("smooth", 96)])
def test_native_build_has_the_bits_of_sampling_from_python(obj, res):
    m = reference_field(obj)
    lo, hi = m.bounds()
    cell = float((hi - lo).max()) / res
    prog = S.compile_model(m)
    rust = B.BrickStore.from_field(m, cell, edges=None)
    sampled = B.BrickStore.from_distance(S.distance(m, prog), m.bounds(), cell, lipschitz=m.lipschitz(), edges=None)
    assert _same(rust, sampled)
    # and on these objects the very bricks the recipe gives (its matmul rounding never flips a u8)
    assert _same(rust, B.BrickStore.from_distance(m.distance, m.bounds(), cell, lipschitz=m.lipschitz(), edges=None))
    # small batches change where the recipe culls: both follow
    small = B.BrickStore.from_field(m, cell, edges=None, batch=3000)
    assert _same(small, B.BrickStore.from_distance(S.distance(m, prog), m.bounds(), cell, lipschitz=m.lipschitz(),
                                                   edges=None, batch=3000))


@pytest.mark.parametrize("res,batch", [(96, 2_000_000), (160, 2_000_000), (96, 3000)])
def test_edges_are_the_same_sampled_from_rust_or_python(res, batch):
    """A sculpted layer has no program: ``brick_edges`` then asks its Python distance, with the same outcome."""
    m = reference_field("hard")
    lo, hi = m.bounds()
    cell = float((hi - lo).max()) / res
    a = B.BrickStore.from_field(m, cell, batch=batch)
    b = B.BrickStore.from_distance(S.distance(m), m.bounds(), cell, lipschitz=m.lipschitz(), batch=batch)
    assert len(a.levels[0].edge_cell) > 0
    assert np.array_equal(a.levels[0].edge_cell, b.levels[0].edge_cell)
    assert np.array_equal(a.levels[0].edge_planes, b.levels[0].edge_planes)


def test_an_error_in_a_python_field_comes_through():
    m = reference_field("smooth")
    store = B.BrickStore.from_field(m, 0.05, edges=None)

    def broken(p):
        raise ZeroDivisionError("no field")

    with pytest.raises(ZeroDivisionError, match="no field"):
        B.find_edges(store, broken)


def _uv_sphere(n=24):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij")
    P = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    i = (np.arange(n - 1)[:, None] * (2 * n) + np.arange(2 * n - 1)[None]).ravel()
    T = np.concatenate([np.stack([i, i + 2 * n, i + 1], 1), np.stack([i + 1, i + 2 * n, i + 2 * n + 1], 1)])
    return P, T


def test_weld_joins_uv_seams_and_drops_slivers():
    P, T = _uv_sphere()
    V, Tw = MS.weld(P, T)
    assert len(V) < len(P) and len(Tw) < len(T)
    # every edge of a closed welded sphere has exactly two triangles
    e = np.sort(np.concatenate([Tw[:, [0, 1]], Tw[:, [1, 2]], Tw[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt == 2).all()


def test_mesh_distance_is_exact_and_signed():
    P, T = _uv_sphere()
    dist, V, Tw = MS.distance(P, T)
    q = np.random.default_rng(3).normal(size=(2000, 3)) * 0.8
    d = dist(q)
    np.testing.assert_allclose(d, np.linalg.norm(q, axis=1) - 1, atol=0.02)  # a 24 x 48 sphere is within 1.2%
    assert np.array_equal(np.sign(d), np.sign(np.linalg.norm(q, axis=1) - 1)) or \
        np.abs(np.linalg.norm(q, axis=1) - 1)[np.sign(d) != np.sign(np.linalg.norm(q, axis=1) - 1)].max() < 0.02


def test_open_mesh_takes_the_sign_of_the_side():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    dist, _, _ = MS.distance(V, np.array([[0, 1, 2], [0, 2, 3]]))
    d = dist(np.array([[0.5, 0.5, 0.3], [0.5, 0.5, -0.3], [2.0, 0.5, 0.1], [-1.0, -1.0, -0.1]]))
    np.testing.assert_allclose(d, [0.3, -0.3, np.hypot(1.0, 0.1), -np.sqrt(2.01)], atol=1e-12)


def test_a_mesh_store_has_the_bits_of_sampling_the_mesh():
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    P, T = _uv_sphere(16)
    part = C.Part(P * 0.3, T, np.zeros((len(P), 2)), np.zeros((4, 4, 3), np.uint8))
    bounds = part.points.min(0), part.points.max(0)
    sampled = B.BrickStore.from_distance(MS.distance(part.points, T)[0], bounds, 0.04, edges=None)
    assert _same(M.part_store(part, 0.04), sampled)
