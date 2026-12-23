# SPDX-License-Identifier: GPL-3.0-or-later
"""Whitecaps (docs/LIQUID.md "Whitecaps"), gate W1 of docs/plans/large-water.md."""

import numpy as np
import pytest

from orrunfx.flip import sheet
from orrunfx.flip.ocean import Ocean
from orrunfx.flip.whitecaps import EVERY, LIFE, Whitecaps, cover


@pytest.mark.parametrize("wind", [8.0, 12.0, 20.0])
def test_a_wind_covers_as_much_of_the_sea_as_measured(wind):
    """W1: over places and times that did not set the threshold, within a factor 1.5 of Monahan and O'Muircheartaigh."""
    caps = Whitecaps(Ocean(wind=wind, fetch=200_000.0, shortest=2.0, seed=4))
    rng = np.random.default_rng(7)
    got = np.mean([caps.covered(rng.uniform(-2000, 2000, (15_000, 2)), t).mean() for t in (3.0, 27.1, 61.4, 118.0)])
    assert 1 / 1.5 < got / cover(wind) < 1.5, got / cover(wind)


def test_foam_is_the_same_however_its_time_is_reached_and_does_not_pop():
    o = Ocean(wind=14.0, fetch=100_000.0, shortest=2.0, seed=4)
    a, b = Whitecaps(o), Whitecaps(o)
    flat = sheet.build(lambda xy: np.zeros(len(xy)), 0.25, (-40, -40), (40, 40))
    for t in (5.0, 5.1, 5.6):
        a.mesh(flat, t, (0, 0))
    first, tris = a.mesh(flat, 6.0, (0, 0))
    b.mesh(flat, 9.0, (0, 0))
    again, same = b.mesh(flat, 6.0, (0, 0))
    assert len(tris) > 100 and np.array_equal(first, again) and np.array_equal(tris, same)

    def area(p, t):
        e = p[t]
        return 0.5 * np.abs(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])[:, 2]).sum()

    # its area is the share covered, and it changes a little from frame to frame
    rng = np.random.default_rng(1)
    assert area(first, tris) / 80**2 == pytest.approx(a.covered(rng.uniform(-40, 40, (60_000, 2)), 6.0).mean(), rel=0.15)
    steps = np.array([area(*a.mesh(flat, 6.0 + k / 24, (0, 0))) for k in range(13)])
    assert np.abs(np.diff(steps)).max() < 0.25 * steps.mean(), steps
    assert LIFE > EVERY


def test_no_wind_no_foam():
    assert cover(2.0) < 1e-4
    caps = Whitecaps(Ocean(wind=8.0, fetch=100_000.0, shortest=2.0), amount=0.0)
    flat = sheet.build(lambda xy: np.zeros(len(xy)), 0.25, (-40, -40), (40, 40))
    assert len(caps.mesh(flat, 1.0, (0, 0))[1]) == 0
