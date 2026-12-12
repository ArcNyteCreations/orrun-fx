# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H1: kinds, fibres on a geometry wire, the groom field, growth, the graph nodes and the gate."""

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core.commands import CommandError, Engine
from orrunfx.hair import (
    KINDS,
    GroomField,
    MeshSurface,
    SdfSurface,
    Strands,
    Stroke,
    gate,
    grow,
    kind,
    scatter_roots,
)


@pytest.fixture(scope="module")
def head():
    V, F = gate.icosphere(gate.HEAD_R, 4)
    return V, F, MeshSurface(V, F)


def test_kinds_are_physical():
    for k in KINDS.values():
        assert 0 < k.radius_tip <= k.radius_root < 0.01, k.name
        assert k.length > 0 and k.segments >= 1 and k.youngs > 0 and 500 <= k.density <= 2000
        assert k.section in ("round", "ribbon", "plate")
        assert (k.width > 0) == (k.section != "round")
    assert {"hair", "fur", "mane", "feather", "quill", "spine", "scale", "tendril", "whisker"} <= set(KINDS)
    with pytest.raises(ValueError, match="unknown fibre kind"):
        kind("antenna")


def test_mesh_surface_signed_distance(head):
    _V, _F, surf = head
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 3))
    x = x / np.linalg.norm(x, axis=1, keepdims=True) * rng.uniform(0.05, 0.3, (500, 1))
    d, n, _c = surf.query(x)
    exact = np.linalg.norm(x, axis=1) - gate.HEAD_R
    assert np.abs(d - exact).max() < 1.5e-3  # facets of a level-4 sphere are ~0.5 mm in
    assert np.all(np.einsum("nd,nd->n", n, x / np.linalg.norm(x, axis=1, keepdims=True)) > 0.98)


def test_sdf_surface_normalises_an_inexact_field():
    s = SdfSurface(lambda p: (np.linalg.norm(p, axis=1) - 1.0) * 3.0)  # 3x too steep
    d, n, _ = s.query(np.array([[0.0, 0.0, 1.2]]))
    assert d[0] == pytest.approx(0.2, rel=1e-3) and n[0] == pytest.approx([0, 0, 1], abs=1e-6)


def test_partings_and_comb_strokes_turn_the_flow(head):
    _V, _F, surf = head
    top = np.array([[0.0, -0.05, 0.0866], [0.0, 0.05, 0.0866]])
    f = GroomField(surf, flow=(0.0, 1.0, 0.0), strokes=[Stroke(top, radius=0.03, parting=True)])
    x = np.array([[0.005, 0.0, 0.1], [-0.005, 0.0, 0.1]])
    _d, n, _ = surf.query(x)
    t = f.tangent_flow(x, n)
    assert t[0, 0] > 0.9 and t[1, 0] < -0.9  # away from the parting, either side
    comb = GroomField(surf, flow=(0.0, 1.0, 0.0), strokes=[Stroke(np.array([[0.1, -0.02, 0.0], [0.1, 0.0, -0.02]]))])
    tc = comb.tangent_flow(np.array([[0.1, -0.01, -0.01]]), np.array([[1.0, 0.0, 0.0]]))
    assert tc[0] == pytest.approx(np.array([0, 1, -1]) / 2**0.5, abs=0.05)
    far = comb.tangent_flow(np.array([[-0.1, 0.0, 0.0]]), np.array([[-1.0, 0.0, 0.0]]))
    assert far[0] == pytest.approx([0, 1, 0], abs=1e-9)  # out of reach: the flow alone


def test_grow_stays_out_keeps_length_and_is_repeatable(head):
    V, F, surf = head
    f = GroomField(surf)
    roots = scatter_roots(V, F, 3000, seed=4)
    st = grow(roots, f, kind("hair"), length=0.12, length_jitter=0.0)
    P = st.grid().astype(float)
    assert P.shape == (3000, 17, 3)
    assert (np.linalg.norm(P[:, 1:], axis=2) - gate.HEAD_R).min() > -0.5e-3
    assert np.abs(st.arc_lengths() / 0.12 - 1).max() < 0.02
    styled = {"clump_size": 10, "clump": 0.7, "curl_radius": 0.003, "curl_turns": 4, "frizz": 0.001, "seed": 2}
    a, b = grow(roots, f, kind("hair"), **styled), grow(roots, f, kind("hair"), **styled)
    assert a.points.tobytes() == b.points.tobytes()
    assert (np.linalg.norm(a.grid()[:, 1:].astype(float), axis=2) - gate.HEAD_R).min() > -0.5e-3
    assert "clump" in a.prim_extra and a.prim_extra["clump"].max() < 3000
    c = grow(roots, f, kind("hair"), **{**styled, "seed": 3})
    assert c.points.tobytes() != a.points.tobytes()


def test_clumping_gathers_tips(head):
    V, F, surf = head
    f = GroomField(surf)
    roots = scatter_roots(V, F, 2000, seed=1)
    loose = grow(roots, f, kind("fur"), length_jitter=0.0)
    tight = grow(roots, f, kind("fur"), length_jitter=0.0, clump_size=20, clump=0.9)
    lead = tight.prim_extra["clump"]

    def spread(s):
        tips = s.grid()[:, -1].astype(float)
        return np.linalg.norm(tips - tips[lead], axis=1).mean()

    assert spread(tight) < 0.3 * spread(loose)


def test_strands_round_trip_and_from_plain_curves(head):
    V, F, surf = head
    st = grow(scatter_roots(V, F, 200, seed=0), GroomField(surf), kind("feather"), clump_size=5, clump=0.5)
    back = Strands.from_geometry(st.to_geometry())
    assert np.array_equal(back.points, st.points) and np.array_equal(back.root_tri, st.root_tri)
    assert np.array_equal(back.prim_extra["clump"], st.prim_extra["clump"])
    assert set(back.kind) == {"feather"} and back.nbytes == st.nbytes
    # ribbon normals face off the skin and are square to the fibre
    N, T = st.normal.astype(float), st.tangents()
    assert np.abs(np.einsum("nd,nd->n", N, T)).max() < 1e-3
    from orrunfx.core.geometry import Geometry
    plain = Geometry.from_polys(np.array([[0, 0, 0], [0, 0, 1.0], [0, 1, 1.0], [1, 0, 0], [1, 1, 0], [2, 0, 0]]),
                                [[0, 1, 2], [3, 4, 5]], closed=[False, True])
    s = Strands.from_geometry(plain)
    assert len(s) == 1 and s.kind[0] == "hair" and s.width[0] == pytest.approx(KINDS["hair"].radius_root)
    assert s.arc_lengths()[0] == pytest.approx(2.0)


def test_empty_and_zero_density():
    V, F = gate.icosphere(0.1, 1)
    r = scatter_roots(V, F, 0)
    assert len(r) == 0
    r = scatter_roots(V, F, 100, density=np.zeros(len(V)))
    assert len(r) == 0
    st = grow(r, GroomField(MeshSurface(V, F)), kind("hair"))
    assert len(st) == 0 and st.to_geometry().count("prim") == 0


def test_density_map_thins_fibres():
    V, F = gate.icosphere(0.1, 3)
    dens = (V[:, 2] > 0).astype(float)  # only the top half
    r = scatter_roots(V, F, 2000, density=dens, seed=2)
    assert (r.positions[:, 2] > -0.02).all()


def test_groom_graph_nodes():
    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 0]})
    e.create_node("hair_roots", "roots", {"count": 1500, "seed": 1})
    e.create_node("line", "part", {"origin": [0.0, -0.05, 0.0866], "direction": [0, 1, 0], "length": 0.1, "points": 6})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.1, "clump_size": 10, "clump": 0.4})
    e.connect("head", "geometry", "roots", "skin")
    e.connect("roots", "roots", "groom", "roots")
    e.connect("head", "geometry", "groom", "skin")
    e.connect("part", "geometry", "groom", "strokes")
    roots = e.describe_geometry("roots")
    assert roots["counts"]["point"] == 1500
    names = {a["name"] for a in roots["attributes"]}
    assert {"N", "root_tri", "root_uvw", "id", "length_scale"} <= names
    geo = e.geometry("groom")
    assert geo.count("prim") == 1500 and not geo.prim_closed.any()
    st = Strands.from_geometry(geo)
    assert np.allclose(st.arc_lengths().mean(), 0.1, rtol=0.15)
    assert set(st.kind) == {"hair"}
    e.set_node_param("groom", "kind", "quill")
    q = Strands.from_geometry(e.geometry("groom"))
    assert set(q.kind) == {"quill"} and q.uniform() == KINDS["quill"].segments + 1
    with pytest.raises(CommandError, match="kind"):
        e.set_node_param("groom", "kind", "antenna")


def test_groom_node_errors():
    e = Engine()
    e.create_node("groom_fibres", "groom")
    with pytest.raises(CommandError, match="nothing is wired"):
        e.geometry("groom")
    e.create_node("line", "l")
    e.create_node("hair_roots", "roots", {"density": "nope"})
    e.connect("l", "geometry", "roots", "skin")
    with pytest.raises(CommandError, match="no closed faces"):
        e.geometry("roots")
    e.create_node("box_mesh", "b")
    e.connect("b", "geometry", "roots", "skin")
    with pytest.raises(CommandError, match="no number point attribute 'nope'"):
        e.geometry("roots")


def test_h1_gate_small():
    res = gate.run(fibres=5000, creature_fibres=3000, kinds_each=100, voxel=0.03)
    checks = dict(res["checks"])
    fast, small = checks.pop("fast"), checks.pop("small")
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    check_speed(fast, f"5k fibres took {res['grow_s']:.2f} s")
    check_speed(small, f"5k fibres peaked at {res['peak_mb']:.0f} MB")
    assert res["follow_deg"] < 2.0 and res["parting_ok"] > 0.95
