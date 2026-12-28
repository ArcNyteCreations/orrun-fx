# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh queries (unified/meshquery.py): the GPU (Slang on Vulkan, lavapipe here) and the compiled core
find the same distances, closest points and ray hits (the triangle may differ only between equally near
ones, so closest points and hit points are compared, not triangle numbers)."""

import numpy as np
import pytest

from orrunfx.unified.meshquery import MeshQuery


def _ball():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 32, endpoint=False), np.linspace(0.1, np.pi - 0.1, 16))
    r = 1.0 + 0.1 * np.sin(3 * u) * np.cos(2 * v)
    V = np.stack([r * np.sin(v) * np.cos(u), r * np.sin(v) * np.sin(u), r * np.cos(v)], -1).reshape(-1, 3)
    V = np.vstack([V, [[0, 0, 1.2]], [[0, 0, -1.2]]])
    m, top, bot = 32, len(V) - 2, len(V) - 1
    T = []
    for i in range(15):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            T += [[a, c, b], [b, c, d]]
    T += [[top, j, (j + 1) % m] for j in range(m)] + [[bot, 15 * m + (j + 1) % m, 15 * m + j] for j in range(m)]
    return V, np.array(T)


def _vulkan() -> bool:
    try:
        from orrunfx.core import vulkan_backend

        return vulkan_backend.pick().usable
    except Exception:  # noqa: BLE001  (no slangpy / Vulkan)
        return False


def _answers(engine):
    V, T = _ball()
    mq = MeshQuery(V, T, engine_=engine)
    rng = np.random.default_rng(3)
    p = rng.uniform(-1.6, 1.6, (3000, 3))
    d, _f, _b = mq.query(p)
    cp = mq.closest(p)[0]
    t, f, b = mq.ray(p, rng.normal(size=(3000, 3)), 4.0)
    hit = np.einsum("mk,mkc->mc", b, V[T[np.maximum(f, 0)]])
    return d, cp, t, np.where((f >= 0)[:, None], hit, 0.0)


@pytest.mark.skipif(not _vulkan(), reason="no usable Vulkan device")
def test_the_gpu_agrees_with_the_core():
    want, got = _answers("core"), _answers("gpu")
    for a, b in zip(want, got, strict=True):
        np.testing.assert_allclose(b, a, atol=1e-6)


def test_the_core_is_exact_on_a_cube():
    from test_colour import _cube

    from orrunfx.unified import materials as M

    p = np.random.default_rng(1).uniform(-0.9, 0.9, (2000, 3))
    q = np.abs(p) - 0.5
    want = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    np.testing.assert_allclose(MeshQuery(*_weld(M, _cube(8)), engine_="core")(p), want, atol=1e-12)


def test_a_ray_through_a_corner_or_along_a_side_meets_the_mesh():
    n = 9
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, n), np.linspace(-0.2, 0.2, n))
    V = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)])
    a = (np.arange(n - 1) + n * np.arange(n - 1)[:, None]).ravel()
    T = np.concatenate([np.column_stack([a, a + 1, a + n + 1]), np.column_stack([a, a + n + 1, a + n])])
    t, face, _ = MeshQuery(V, T, "core").ray(V - [0, 0, 1.0], [0.0, 0.0, 1.0], 2.0)  # straight through every corner
    assert (face >= 0).all() and np.allclose(t, 1.0)


def test_the_winding_number_adds_up_the_triangles_solid_angles():
    V, T = _ball()
    V, T = np.concatenate([V, V + [0.5, 0, 0]]), np.concatenate([T, T + len(V)])  # two balls, half in each other
    p = np.random.default_rng(2).uniform(-1.6, 1.8, (400, 3))
    a, b, c = (V[T[:, k]][None] - p[:, None] for k in range(3))  # van Oosterom and Strackee 1983
    la, lb, lc = (np.linalg.norm(q, axis=2) for q in (a, b, c))
    over = (a * np.cross(b, c)).sum(2)
    under = la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb
    want = np.arctan2(over, under).sum(1) / (2 * np.pi)
    got = MeshQuery(V, T, "core").winding(p)
    np.testing.assert_allclose(got, want, atol=0.02)  # far triangles are taken together
    assert set(np.unique(np.round(got))) == {0.0, 1.0, 2.0}


def test_the_triangles_that_cut_each_other_are_those_an_edge_goes_through():
    rng = np.random.default_rng(4)
    V = np.repeat(rng.uniform(-1, 1, (150, 1, 3)), 3, axis=1).reshape(-1, 3) + rng.uniform(-0.3, 0.3, (450, 3))
    T = np.arange(450).reshape(-1, 3)
    some = np.arange(50)
    x = V[T]

    def goes_through(p, q, t):  # the signed volumes: p and q on two sides of t, and the line inside its three edges
        vol = lambda a, b, c, d: np.dot(b - a, np.cross(c - a, d - a))  # noqa: E731
        sides = [vol(p, q, t[k], t[(k + 1) % 3]) for k in range(3)]
        return vol(*t, p) * vol(*t, q) < 0 and (min(sides) > 0 or max(sides) < 0)

    def cross(i, j):
        return any(goes_through(x[m][k], x[m][(k + 1) % 3], x[n]) for m, n in ((i, j), (j, i)) for k in range(3))

    pairs = [(i, j) for i in some for j in range(150) if i != j and (x[i].min(0) <= x[j].max(0)).all() and (x[j].min(0) <= x[i].max(0)).all() and cross(i, j)]
    want = np.zeros(150, bool)
    want[np.unique(pairs)] = True
    got = MeshQuery(V, T, "core").cut(some)
    np.testing.assert_array_equal(got, want)
    assert 20 < want.sum() < 140


def _weld(M, part):
    from orrunfx.unified import meshsdf

    return meshsdf.weld(part.points, part.tris)
