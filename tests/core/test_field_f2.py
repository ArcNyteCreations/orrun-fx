# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling F2 (docs/FIELD_MODELING.md): profiles from curves, tubes along lines, copies on points,
lattices, and the F2 gate pod."""

from __future__ import annotations

import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine


def _tris(g):
    return g.P, g.vertex_point.reshape(-1, 3)


def _closed(T: np.ndarray) -> bool:
    """Every edge is used once in each direction: closed, consistently wound, manifold."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = e[:, 0] * (T.max() + 1) + e[:, 1]
    rev = e[:, 1] * (T.max() + 1) + e[:, 0]
    return len(np.unique(key)) == len(key) and np.array_equal(
        np.sort(key), np.sort(rev)
    )


def _watertight(T: np.ndarray, max_nonmanifold: float) -> bool:
    """Closed and consistently wound (every directed edge has its reverse as often), with at most this
    fraction of edges shared by four faces: one-vertex-per-cell dual contouring joins two sheets that pass
    through one cell, which happens where a feature is thinner than about two cells (F7 splits them)."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    n = T.max() + 1
    fwd = np.sort(e[:, 0] * n + e[:, 1])
    rev = np.sort(e[:, 1] * n + e[:, 0])
    if not np.array_equal(fwd, rev):
        return False
    und = np.sort(e, 1)
    _, c = np.unique(und[:, 0] * n + und[:, 1], return_counts=True)
    return set(np.unique(c)) <= {2, 4} and float(np.mean(c == 4)) <= max_nonmanifold


def _volume(V, T) -> float:
    return float(
        np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0
    )


def _mesh(e: Engine, src: str, res: int = 96):
    e.create_node("field_to_mesh", src + "_m", {"resolution": res})
    e.connect(src, "field", src + "_m", "field")
    return e.geometry(src + "_m")


def _square(e: Engine, name: str, plane: str, size=(0.4, 0.2), center=(0.0, 0.0, 0.0)):
    e.create_node(
        "grid",
        name,
        {
            "rows": 2,
            "columns": 2,
            "size": [size[0], size[1], 0.0],
            "plane": plane,
            "center": list(center),
        },
    )


def test_profile_extrude_makes_a_slab_of_the_outline():
    e = Engine()
    _square(e, "sq", "XY")
    e.create_node(
        "field_profile", "slab", {"mode": "extrude", "plane": "XY", "depth": 0.1}
    )
    e.connect("sq", "geometry", "slab", "geometry")
    V, T = _tris(_mesh(e, "slab"))
    assert _closed(T)
    assert _volume(V, T) == pytest.approx(0.4 * 0.2 * 0.1, rel=0.01)
    lo, hi = V.min(0), V.max(0)
    assert np.allclose(hi - lo, [0.4, 0.2, 0.1], atol=0.004)


def test_profile_revolve_makes_a_washer():
    e = Engine()
    # outline in XZ from radius 0.2 to 0.4, height 0.1: spun round Z it is a washer
    _square(e, "sq", "XZ", size=(0.2, 0.1), center=(0.3, 0.0, 0.0))
    e.create_node("field_profile", "ring", {"mode": "revolve", "plane": "XZ"})
    e.connect("sq", "geometry", "ring", "geometry")
    V, T = _tris(_mesh(e, "ring", 128))
    assert _closed(T)
    assert _volume(V, T) == pytest.approx(np.pi * (0.4**2 - 0.2**2) * 0.1, rel=0.02)
    r = np.linalg.norm(V[:, :2], axis=1)
    assert r.min() == pytest.approx(0.2, abs=0.005) and r.max() == pytest.approx(
        0.4, abs=0.005
    )


def test_curve_tubes_every_line_and_owns_its_faces():
    e = Engine()
    e.create_node(
        "line",
        "a",
        {"origin": [0, 0, 0], "direction": [1, 0, 0], "length": 1.0, "points": 2},
    )
    e.create_node(
        "line",
        "b",
        {"origin": [0, 0.3, 0], "direction": [1, 0, 0], "length": 1.0, "points": 2},
    )
    e.create_node("merge_geometry", "ab", {})
    e.connect("a", "geometry", "ab", "geometry")
    e.connect("b", "geometry", "ab", "geometry")
    e.create_node("field_curve", "tubes", {"radius": 0.05})
    e.connect("ab", "geometry", "tubes", "geometry")
    g = _mesh(e, "tubes", 128)
    V, T = _tris(g)
    assert _closed(T)
    cap = 4.0 / 3.0 * np.pi * 0.05**3
    assert _volume(V, T) == pytest.approx(2 * (np.pi * 0.05**2 * 1.0 + cap), rel=0.02)
    assert set(g.attribs["prim"]["shape"]) == {"tubes"}


def test_copy_to_points_puts_a_sized_copy_on_every_point():
    e = Engine()
    e.create_node("grid", "pts", {"rows": 3, "columns": 3, "size": [1.0, 1.0, 0.0]})
    e.create_node("field_sphere", "ball", {"radius": 0.1})
    e.create_node("field_copy_to_points", "balls", {"scale": 1.0})
    e.connect("ball", "field", "balls", "field")
    e.connect("pts", "geometry", "balls", "points")
    V, T = _tris(_mesh(e, "balls", 128))
    assert _closed(T)
    assert _volume(V, T) == pytest.approx(9 * 4.0 / 3.0 * np.pi * 0.1**3, rel=0.02)


def test_scatter_is_exact_near_copies_and_never_overestimates_far():
    from orrunfx.fields.core.recipe import Recipe

    rng = np.random.default_rng(0)
    pos = rng.uniform(-1, 1, (300, 3))
    inst = np.concatenate(
        [pos, rng.uniform(0.5, 1.5, (300, 1)), rng.uniform(-180, 180, (300, 3))], 1
    )
    r = Recipe()
    r.nodes = {
        "b": {"kind": "box", "size": [0.06, 0.04, 0.02]},
        "s": {"kind": "scatter", "child": "b", "instances": inst.tolist()},
    }
    r.root = "s"
    p = rng.uniform(-1.3, 1.3, (20000, 3))
    d = r.distance(p)
    # brute force: every copy at every point
    r2 = Recipe()
    r2.nodes = {"b": {"kind": "box", "size": [0.06, 0.04, 0.02]}}
    r2.root = "b"
    from orrunfx.fields.core import sdf

    best = np.full(len(p), np.inf)
    for t in inst:
        R = sdf.rotation_matrix(t[4:])
        best = np.minimum(best, r2.distance((p - t[:3]) @ R / t[3]) * t[3])
    assert np.all(d <= best + 1e-12)  # never too large
    near = best < 0.03
    assert near.any()
    assert np.allclose(
        d[near], best[near], atol=1e-12
    )  # exact in the band the mesher reads
    assert np.all(np.sign(d) == np.sign(best))


def test_lattice_infill_inside_a_part_is_closed():
    e = Engine()
    e.create_node("field_box", "part", {"size": [0.3, 0.3, 0.3]})
    e.create_node(
        "field_lattice", "lat", {"pattern": "gyroid", "cell": 0.1, "thickness": 0.01}
    )
    e.create_node("field_boolean", "infill", {"mode": "intersect"})
    e.connect("part", "field", "infill", "a")
    e.connect("lat", "field", "infill", "b")
    V, T = _tris(_mesh(e, "infill", 128))
    assert _watertight(
        T, 1e-4
    )  # grazing cuts where the gyroid meets the box faces make a few thin slivers
    vol = _volume(V, T)
    assert 0.0 < vol < 0.3**3 * 0.5


@pytest.mark.parametrize("pattern", ["schwarz_p", "cubic"])
def test_other_lattices_cook(pattern):
    e = Engine()
    e.create_node("field_sphere", "part", {"radius": 0.2})
    e.create_node(
        "field_lattice", "lat", {"pattern": pattern, "cell": 0.1, "thickness": 0.01}
    )
    e.create_node("field_boolean", "infill", {"mode": "intersect"})
    e.connect("part", "field", "infill", "a")
    e.connect("lat", "field", "infill", "b")
    _, T = _tris(_mesh(e, "infill", 96))
    assert len(T) > 100 and _watertight(
        T, 0.005
    )  # grazing cuts at the sphere make thin slivers


def test_lattice_alone_needs_bounds():
    e = Engine()
    e.create_node("field_lattice", "lat", {})
    e.create_node("field_to_mesh", "m", {})
    e.connect("lat", "field", "m", "field")
    with pytest.raises(CommandError, match="endless"):
        e.geometry("m")


def test_sharp_boolean_with_zero_radius_cooks():
    e = Engine()
    e.create_node("field_box", "a", {})
    e.create_node("field_sphere", "b", {"radius": 0.3})
    e.create_node(
        "field_boolean", "u", {"mode": "union", "seam": "sharp", "radius": 0.0}
    )
    e.connect("a", "field", "u", "a")
    e.connect("b", "field", "u", "b")
    assert e.describe_geometry("u")["counts"]["point"] > 0  # its surface points from bricks (no mesh)


def test_profile_needs_an_outline():
    e = Engine()
    e.create_node("line", "l", {"points": 2})
    e.create_node("field_profile", "p", {})
    e.connect("l", "geometry", "p", "geometry")
    with pytest.raises(CommandError, match="three points"):
        e.geometry("p")


def _gate_pod(e: Engine, res: int = 256):
    e.create_node(
        "field_capsule", "hull", {"length": 1.2, "radius": 0.35, "rotation": [0, 90, 0]}
    )
    e.create_node("field_shell", "skin", {"thickness": 0.02})
    e.connect("hull", "field", "skin", "field")
    e.create_node(
        "field_lattice",
        "infill",
        {"pattern": "gyroid", "cell": 0.12, "thickness": 0.01},
    )
    e.create_node("field_boolean", "inside", {"mode": "intersect"})
    e.connect("hull", "field", "inside", "a")
    e.connect("infill", "field", "inside", "b")
    e.create_node("field_boolean", "body", {"mode": "union"})
    e.connect("skin", "field", "body", "a")
    e.connect("inside", "field", "body", "b")
    for i, x in enumerate((0.3, -0.3)):
        e.create_node(
            "line",
            f"seam{i}",
            {"origin": [x, -1, 0], "direction": [0, 1, 0], "length": 2, "points": 2},
        )
    e.create_node("merge_geometry", "seams", {})
    e.connect("seam0", "geometry", "seams", "geometry")
    e.connect("seam1", "geometry", "seams", "geometry")
    e.create_node("field_curve", "seam_tubes", {"radius": 0.5})
    e.connect("seams", "geometry", "seam_tubes", "geometry")
    e.create_node("field_groove", "panels", {"depth": 0.006, "width": 0.003})
    e.connect("body", "field", "panels", "field")
    e.connect("seam_tubes", "field", "panels", "guide")
    e.create_node("field_to_mesh", "proxy", {"resolution": 32})
    e.connect("hull", "field", "proxy", "field")
    e.create_node("scatter", "pts", {"count": 200, "seed": 3})
    e.connect("proxy", "geometry", "pts", "geometry")
    e.create_node(
        "field_box", "greeble", {"size": [0.04, 0.03, 0.03], "corner_radius": 0.004}
    )
    e.create_node("field_copy_to_points", "greebles", {"spin": 180, "seed": 1})
    e.connect("greeble", "field", "greebles", "field")
    e.connect("pts", "geometry", "greebles", "points")
    e.create_node(
        "field_boolean", "pod", {"mode": "union", "seam": "round", "radius": 0.004}
    )
    e.connect("panels", "field", "pod", "a")
    e.connect("greebles", "field", "pod", "b")
    e.create_node("field_to_mesh", "m", {"resolution": res})
    e.connect("pod", "field", "m", "field")


@pytest.mark.serial  # a speed gate: it needs the machine to itself
def test_gate_pod_with_panel_lines_lattice_and_200_greebles():
    """F2 gate: cooks and meshes under 10 s at 256 cells (a speed limit: strict on the nightly machine)."""
    e = Engine()
    _gate_pod(e)
    t = time.perf_counter()
    g = e.geometry("m")
    assert_fast(time.perf_counter() - t, 10.0, "F2 gate pod at 256 cells")
    _, T = _tris(g)
    # the 3 mm panel lines and 1 cm lattice walls are under two 7.4 mm cells wide
    assert _watertight(T, 0.01)
    assert set(g.attribs["prim"]["shape"]) == {
        "hull",
        "infill",
        "seam_tubes",
        "greeble",
    }
    # every greeble shows: copies own faces near most of the 200 points
    own = np.asarray(g.attribs["prim"]["shape"]) == "greeble"
    assert own.sum() > 200 * 20


def test_field_f2_nodes_are_registered():
    assert {
        "field_profile",
        "field_curve",
        "field_copy_to_points",
        "field_lattice",
    } <= set(G.NODE_TYPES)
