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
