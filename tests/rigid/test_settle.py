# SPDX-License-Identifier: GPL-3.0-or-later
"""Things that fall until they lie still (rigid/settle.py), on shapes the box tests of tests/core/test_placing.py don't have."""

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.rigid import settle as S
from orrunfx.rigid.field_parts import _hull, convex_parts


def boxes(*parts):
    """One mesh of boxes: (centre, half sizes) each."""
    P, T = [], []
    for c, h in parts:
        g = G.Graph(G.empty())
        m = g.evaluate(g.add_node("box_mesh", None, {"size": [2 * a for a in h], "center": list(c)}))["geometry"]
        T.append(m.triangles()[0] + sum(map(len, P)))
        P.append(np.asarray(m.P))
    return np.concatenate(P), np.concatenate(T)


def land(span=4.5, n=60):
    x = np.linspace(-span, span, n)
    X, Y = np.meshgrid(x, x)
    i = np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None]
    q = np.stack([i, i + 1, i + n + 1, i + n], -1).reshape(-1, 4)
    return S.MeshShape(np.stack([X, Y, 0.15 * np.sin(1.5 * X) * np.cos(1.3 * Y)], -1).reshape(-1, 3), np.concatenate([q[:, :3], q[:, [0, 2, 3]]]))


def test_inside_and_outside_of_a_closed_mesh_and_of_land():
    s = S.MeshShape(*boxes(((0, 0, 0), (0.5, 0.5, 0.5))))
    d = s.distance(np.array([[0.0, 0, 0], [0.4, 0, 0], [0.7, 0, 0], [0, 0, -0.6]]))
    np.testing.assert_allclose(d, [-0.5, -0.1, 0.2, 0.1], atol=0.03)
    g = land()
    assert g.land and g.distance(np.array([[0.0, 0.0, -0.3]]))[0] < 0 < g.distance(np.array([[0.0, 0.0, 0.3]]))[0]


def test_a_chair_keeps_its_hollows_and_comes_to_rest_on_uneven_land():
    from scipy.spatial.transform import Rotation

    legs = [((x, y, 0.215), (0.02, 0.02, 0.215)) for x in (-0.18, 0.18) for y in (-0.18, 0.18)]
    P, T = boxes(((0, 0, 0.45), (0.2, 0.2, 0.02)), ((0, 0.18, 0.67), (0.2, 0.02, 0.2)), *legs)
    turned = (P - [0, 0, 0.4]) @ Rotation.from_euler("xyz", (35, 20, 0), degrees=True).as_matrix().T + [0, 0, 0.9]
    chair = S.Thing("chair", S.MeshShape(turned, T))
    got = S.settle([chair], [land()], plane=None)
    M = got.moves[0]
    assert got.still and got.gap[0] < 2e-3 and got.overlap[0] < 2e-3
    np.testing.assert_allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3), atol=1e-9)  # turned and moved, its shape as it was
    assert len(S.solids(chair.shape)) >= 6  # the seat, the back and each leg collide by themselves


def test_a_few_points_nearly_on_one_plane_make_a_sound_solid_or_none():
    rng = np.random.default_rng(1)
    for thin in (1e-3, 1e-7, 1e-12, 0.0):
        p = rng.uniform(-1, 1, (40, 3)) * [1.0, 1.0, thin]
        h = _hull(p)
        assert h is None or (np.isfinite(h.planes).all() and h.volume > 0)


def test_a_sliver_is_not_cut_for_ever():
    class Sliver:
        def bounds(self):
            return np.array([-1.0, -0.01, -0.01]), np.array([1.0, 0.01, 0.01])

        def distance(self, p):
            q = np.abs(np.asarray(p)) - [1.0, 0.01, 0.01]
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)

    assert 1 <= len(convex_parts(Sliver())) <= 32


def test_with_nothing_below_it_says_so():
    P, T = boxes(((0, 0, 0), (0.05, 0.05, 0.05)))
    with pytest.raises(S.SettleError, match="nothing under"):
        S.settle([S.Thing("cube", S.MeshShape(P, T))], [], plane=None)


@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_an_empty_shape_is_refused(bad):
    P, T = boxes(((0, 0, 0), (0.05, 0.05, 0.05)))
    with pytest.raises((S.SettleError, ValueError)):
        S.settle([S.Thing("cube", S.MeshShape(P * bad, T))], [], plane=0.0)


def test_solids_that_drift_go_back_to_their_places_with_the_same_momentum_and_spin():
    from scipy.spatial.transform import Rotation

    from orrunfx.rigid.core import Part, RigidCore

    rng = np.random.default_rng(3)
    hulls = [h for lo, hi in (((0, 0, 0), (0.3, 0.04, 0.03)), ((0.3, -0.05, -0.02), (0.36, 0.09, 0.05)), ((0.1, 0.04, 0.0), (0.13, 0.08, 0.03)))
             for h in S.solids(S.MeshShape(*boxes((lo, hi))))]  # fmt: skip
    hulls += S.solids(S.MeshShape(*boxes(((0, 0, 0), (0.1, 0.1, 0.1)))))
    bodies = [Part(h, h.com + [40.0, -30.0, 5.0]) for h in hulls]
    n = len(hulls) - 1
    core = RigidCore(bodies, [])
    try:
        turn = Rotation.from_rotvec([0.7, -1.1, 2.0])
        off = Rotation.from_rotvec(rng.normal(0, 0.02, (n + 1, 3)))
        x = turn.apply([h.com for h in hulls]) + rng.normal(0, 1e-3, (n + 1, 3)) + [40.0, -30.0, 5.0]
        q, v = (off * turn).as_quat(), rng.normal(0, 1.0, (n + 1, 6))
        for name, a in (("x", x), ("lo", x - x.astype(np.float32)), ("q", q), ("v", v)):
            core.write(name, a)
        whole = S.Whole(core, bodies, [list(range(n)), [n]], np.zeros(n + 1))
        rec = core.rp.record()
        whole.record(rec, core.info.device_address, 1e-3, 0)
        rec.end()
        rec.submit()
        rows = lambda k, w: S._rows(core, k, w)[: n + 1].astype(float)  # noqa: E731
        X, Q, V = rows("x", 3) + rows("lo", 3), Rotation.from_quat(rows("q", 4)), rows("v", 6)
    finally:
        core.close()
    m = np.array([h.volume for h in hulls])[:n]

    def kept(x, R, v):
        c = m @ x[:n] / m.sum()
        world = np.einsum("nij,njk,nlk->nil", R[:n], [h.inertia for h in hulls[:n]], R[:n])
        return c, m @ v[:n, :3], (np.cross(x[:n] - c, m[:, None] * v[:n, :3]) + np.einsum("nij,nj->ni", world, v[:n, 3:])).sum(0)

    for now, was in zip(kept(X, Q.as_matrix(), V), kept(x, (off * turn).as_matrix(), v), strict=True):
        np.testing.assert_allclose(now, was, rtol=2e-3, atol=1e-7)
    for i in range(1, n):  # a whole again
        np.testing.assert_allclose(Q[0].inv().apply(X[i] - X[0]), hulls[i].com - hulls[0].com, atol=1e-6)
        np.testing.assert_allclose(V[i, 3:], V[0, 3:])
    assert (Q[0] * turn.inv()).magnitude() < 0.03
    np.testing.assert_allclose(X[n], x[n], atol=1e-6)  # what is one solid is left alone
    np.testing.assert_allclose(V[n], v[n], atol=1e-6)


def test_a_mesh_met_before_is_not_worked_out_again(monkeypatch):
    from scipy.spatial.transform import Rotation

    P, T = boxes(((0, 0, 0), (0.4, 0.3, 0.02)), ((0.35, 0, 0.3), (0.02, 0.3, 0.3)))
    first = S.mesh_shape(P, T)
    hulls = S.solids(first)
    R, t = Rotation.from_euler("xyz", (0.4, -1.1, 2.0)).as_matrix(), np.array([3.0, -2.0, 0.7])
    there = P @ R.T + t
    monkeypatch.setattr(S, "convex_parts", None)  # (it would fail if it were asked)
    assert S.solids(S.mesh_shape(P, T)) == hulls
    again = S.mesh_shape(there, T)
    fresh = S.MeshShape(there, T)
    q = np.random.default_rng(1).uniform(there.min(0) - 0.1, there.max(0) + 0.1, (2000, 3))
    a, b = again.signed(q), fresh.signed(q)
    assert np.allclose(np.abs(a), np.abs(b), atol=1e-7) and (np.sign(a) == np.sign(b)).mean() > 0.99  # (their grids lie differently)
    assert np.allclose([again.lo, again.hi], [fresh.lo, fresh.hi])
    for a, b in zip(S.solids(again), hulls, strict=True):
        assert np.allclose(a.verts + a.com, (b.verts + b.com) @ R.T + t)
        assert (a.verts @ a.planes[:, :3].T).max(0) == pytest.approx(a.planes[:, 3], abs=1e-9)
        assert np.allclose(a.inertia, R @ b.inertia @ R.T)
    assert isinstance(S.mesh_shape(there * [1.0, 1.0, 1.01], T), S.MeshShape)  # stretched: another thing


def test_tiles_are_kept_for_the_next_fall(monkeypatch):
    s = S.MeshShape(*boxes(((0, 0, 0), (1.0, 0.7, 0.05))))
    lo, hi = np.array([-0.5, -0.5, -np.inf]), np.array([0.5, 0.5, 1.0])
    hulls = S.tiles(s, lo, hi, 0.4, 500)
    p = np.random.default_rng(0).uniform([-0.45, -0.45, -0.045], [0.45, 0.45, 0.045], (500, 3))
    inside = np.any([np.all((p - h.com) @ h.planes[:, :3].T <= h.planes[:, 3] + 1e-3, axis=1) for h in hulls], axis=0)
    assert inside.all()
    assert max((h.verts + h.com)[:, 2].max() for h in hulls) == pytest.approx(0.05, abs=1e-3)
    monkeypatch.setattr(S, "convex_parts", None)
    assert S.tiles(s, lo, hi, 0.4, 500) == hulls


def test_every_place_in_a_thin_board_is_inside():
    s = S.MeshShape(*boxes(((0, 0, 0.01), (0.27, 0.27, 0.01))))
    p = np.random.default_rng(0).uniform(s.lo - 0.004, s.hi + 0.004, (20000, 3))
    out = np.maximum(s.lo - p, p - s.hi).max(1)
    d = s.signed(p)
    assert (d[out < -1e-6] < 0).all() and (d[out > 1e-6] > 0).all()


def test_what_is_wedged_between_two_others_makes_them_give_way():
    cube = boxes(((0, 0, 0), (0.05, 0.05, 0.05)))
    walls = [S.MeshShape(*boxes(((x, 0, 0.1), (0.02, 0.3, 0.1)))) for x in (-0.175, 0.175)]  # 0.31 m for three of 0.1 m
    things = [S.Thing(n, S.MeshShape(*cube)) for n in "abc"]
    for t, x, z in zip(things, (-0.098, 0.098, 0.0), (0.05, 0.05, 0.0501), strict=True):
        t.skin = t.shape.skin()
        t.M[:3, 3] = x, 0.0, z
    gap, overlap = S.touch_up(things, walls, lambda p: p[:, 2])
    assert max(overlap) <= 2e-4 and max(gap) < 1e-3
    assert max(abs(t.M[2, 3] - 0.05) for t in things) < 1e-3  # none climbed out
