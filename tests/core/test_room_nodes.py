# SPDX-License-Identifier: GPL-3.0-or-later
"""Window Room: the room behind a flat window is where a real one would be."""

from __future__ import annotations

import numpy as np

from orrunfx.core import nodegraph  # noqa: F401  (registers the nodes)
from orrunfx.core import room_nodes as R
from orrunfx.core import values as V

SIZE = (4.0, 2.8, 4.5)


def _inputs(**kw):
    s = {"width": SIZE[0], "height": SIZE[1], "depth": SIZE[2], "seed": 0.0, "variety": 0.6, "daylight": 0.3, "lamps": 1.0, "lit": 0.4,
         "warmth": 2800.0, "curtains": 0.0} | kw
    return {k: V.const(float(v)) for k, v in s.items()} | {
        "at": None, "move": V.const((0.0, 0.0, 0.0), "vector"), "walls": V.const((0.7, 0.7, 0.6), "colour"), "floor": V.const((0.3, 0.2, 0.1), "colour")}


def _look(p, eye, n, furniture=False, **kw):
    d = p - eye
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ng = np.broadcast_to(np.asarray(n, float), p.shape)
    out = V.evaluate(list(R._room(_inputs(**kw), {"furniture": furniture}, None)), len(p), {"P": p, "N": ng, "sh_ng": ng, "sh_view": -d})
    return d, out


def test_walls_are_where_a_built_rooms_are():
    """From any eye the ray's end lies on a wall of the 4 x 4.5 x 2.8 m room behind that piece of the front, on all four fronts."""
    rng = np.random.default_rng(0)
    for n in ((0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0)):
        n = np.asarray(n, float)
        across = np.cross([0, 0, 1], n)
        a, b = rng.uniform(-20, 20, 4000), rng.uniform(0, 14, 4000)
        p = a[:, None] * across + b[:, None] * np.array([0, 0, 1.0])
        eye = n * 7 + across * 3 + np.array([0, 0, 1.7])
        d, (_light, far, _lit, _r) = _look(p, eye, n)
        lo = np.stack([np.floor(a / 4.0) * 4.0, np.floor(b / 2.8) * 2.8], 1)
        q = p + d * far[:, None]
        x, z, y = q @ across - lo[:, 0], q[:, 2] - lo[:, 1], -(q @ n)
        ends = np.stack([x, 4.0 - x, z, 2.8 - z, 4.5 - y], 1)
        assert ends.min() > -2e-3 and y.min() > 0 and np.abs(ends).min(1).max() < 2e-3


def test_rooms_differ_and_the_share_with_light_on_holds():
    a, b = (v.ravel().astype(float) for v in np.meshgrid(np.arange(60) * 4.0 + 2.0, np.arange(40) * 2.8 + 1.4))
    p = np.stack([a, 0 * a, b], 1)
    _, (light, _t, lit, rnd) = _look(p, np.array([0.0, -50.0, 5.0]), (0, -1, 0))
    assert abs(lit.mean() - 0.4) < 0.04 and len(np.unique(rnd)) > 2300
    assert light[lit > 0.5].mean() > 2 * light[lit < 0.5].mean()
    # one room is one room: both halves of a window agree
    _, (_l, _t, lit2, rnd2) = _look(p + [1.2, 0, 0.6], np.array([0.0, -50.0, 5.0]), (0, -1, 0))
    assert np.array_equal(rnd, rnd2) and np.array_equal(lit, lit2)
    assert not np.array_equal(_look(p, np.array([0.0, -50.0, 5.0]), (0, -1, 0), seed=3)[1][3], rnd)


def test_furniture_stands_in_the_room_and_curtains_hang_in_front():
    rng = np.random.default_rng(1)
    p = np.stack([rng.uniform(0, 40, 20000), np.zeros(20000), rng.uniform(0, 14, 20000)], 1)
    eye = np.array([20.0, -9.0, 5.0])
    _, bare = _look(p, eye, (0, -1, 0))
    _, full = _look(p, eye, (0, -1, 0), furniture=True)
    assert np.isfinite(full[0]).all() and (full[0] >= 0).all()
    nearer = full[1] < bare[1] - 1e-3
    assert 0.05 < nearer.mean() < 0.6 and (full[1] <= bare[1] + 1e-3).all()
    _, hung = _look(p, eye, (0, -1, 0), furniture=True, curtains=1.0)
    assert (hung[1] < 0.2).mean() > 0.95  # drawn shut
