# SPDX-License-Identifier: GPL-3.0-or-later
"""Animal trails: they take the easy way, and growth gives way to them."""

import numpy as np
import pytest

from orrunfx.scatter import Ground, ScatterError, scatter, trails
from orrunfx.usermaps import value


class Hill(Ground):
    """A hill in the middle, 30 m high, and a pool east of it."""

    def at(self, x, y):
        P, N, know = super().at(x, y)
        P[:, 2] = 30 * np.exp(-(x**2 + y**2) / 400)
        know["under_water"] = np.where(np.hypot(x - 45, y) < 12, 1.0, 0.0)
        return P, N, know


HILL = Hill((-80.0, -80.0, 80.0, 80.0))


def long(line):
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()


def test_goes_round_a_hill_and_water():
    (line,) = trails.easiest(HILL, [[-60, 0], [70, 5]])
    assert np.allclose(line[0], [-60, 0]) and np.allclose(line[-1], [70, 5])
    assert np.hypot(*line.T).min() > 12  # not over the top
    assert np.hypot(line[:, 0] - 45, line[:, 1]).min() > 11
    assert 130 < long(line) < 185


def test_straight_on_flat_ground():
    (line,) = trails.easiest(Ground((-50, -50, 50, 50)), [[-40, -20], [40, 10]])
    assert long(line) < 1.05 * np.hypot(80, 30)


def test_trails_join():
    g = Ground((-60, -60, 60, 60))
    a = trails.easiest(g, [[-50, 0], [50, 0], [-50, 30]], follow=0.9)
    b = trails.easiest(g, [[-50, 0], [50, 0], [-50, 30]], follow=0.0)
    near = lambda L: np.mean(np.abs(L[1][:, 1]) < 1.0)  # noqa: E731
    assert near(a) > near(b) + 0.2


def test_goes_round_what_it_is_told_to_avoid():
    (line,) = trails.easiest(Ground((-50, -50, 50, 50)), [[-40, 0], [40, 0]], avoid=lambda x, y: (np.hypot(x, y) < 15) * 1.0)
    assert np.hypot(*line.T).min() > 13


def test_growth_gives_way():
    m = trails.trail([[[-50, 0], [50, 0]]], width=1.0, use=1.0, wander=0.0)
    p = scatter(Ground((-40, -10, 40, 10)), dict(density=4.0))
    how, way = trails.trodden(p.P, m)
    assert how[np.abs(p.P[:, 1]) < 0.15].min() > 0.9 and how[np.abs(p.P[:, 1]) > 1.4].max() == 0
    side = (np.abs(p.P[:, 1]) > 0.35) & (np.abs(p.P[:, 1]) < 1.0)
    assert (way[side, 1] * np.sign(p.P[side, 1]) > 0.9).all()  # pushed away from the middle
    A = trails.press(p.A, how, way)
    up = A[:, 2, 2] / p.scale
    assert np.allclose(up[how == 0], 1) and up[how > 0.95].max() < 0.35
    bare = scatter(Ground((-40, -10, 40, 10)), dict(density=4.0, where=[{"what": "trail", "high": 0.5, "soft": 0.2}]), maps=lambda n, x, y: value(m, x, y) if n == "trail" else None)
    assert np.abs(bare.P[:, 1]).min() > 0.2 and len(bare) > 0.9 * len(p)


def test_footprints_go_left_and_right():
    P, N, turn = trails.steps([[0, 0], [0, 20]], Ground((-5, -5, 5, 25)), stride=0.8, side=0.12)
    assert (np.sign(P[:-1, 0]) != np.sign(P[1:, 0])).mean() > 0.9 and np.abs(turn).max() < 0.5
    assert len(P) == 25


def test_mistakes():
    with pytest.raises(ScatterError, match="two places"):
        trails.easiest(HILL, [[0, 0]])
    with pytest.raises(ScatterError, match="place 2 of the trail is off the land"):
        trails.easiest(HILL, [[0, 0], [500, 0]])
