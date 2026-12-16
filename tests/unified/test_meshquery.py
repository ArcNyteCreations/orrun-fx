# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh queries (unified/meshquery.py): the GPU (Slang on Vulkan, lavapipe here), the compiled core and the numpy
twin find the same distances, closest points and ray hits (the triangle may differ only between equally near
ones, so closest points and hit points are compared, not triangle numbers)."""

import numpy as np
import pytest

from orrunfx.core import native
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


def _engines():
    out = ["numpy"]
    if native.has("MeshBvh"):
        out.append("core")
    try:
        from orrunfx.core import vulkan_backend

        if vulkan_backend.pick().usable:
            out.append("gpu")
    except Exception:  # noqa: BLE001  (no slangpy / Vulkan)
        pass
    return out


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


@pytest.mark.parametrize("engine", _engines(), ids=lambda e: {"gpu": "vulkan"}.get(e, e))
def test_engines_agree_with_the_numpy_twin(engine):
    want = _answers("numpy")
    got = _answers(engine)
    for a, b in zip(want, got, strict=True):
        np.testing.assert_allclose(b, a, atol=1e-6)


def test_the_twin_is_exact_on_a_cube():
    from test_colour import _cube

    from orrunfx.unified import materials as M

    p = np.random.default_rng(1).uniform(-0.9, 0.9, (2000, 3))
    q = np.abs(p) - 0.5
    want = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    np.testing.assert_allclose(MeshQuery(*_weld(M, _cube(8)), engine_="numpy")(p), want, atol=1e-12)


def _weld(M, part):
    from orrunfx.unified import meshsdf

    return meshsdf.weld(part.points, part.tris)
