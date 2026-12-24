# SPDX-License-Identifier: GPL-3.0-or-later
"""Fallen trees and other signs of life: they lie on the ground, and rot the way wood rots."""

import numpy as np
import pytest

import orrunfx.core.nodegraph  # noqa: F401  (first: the nodes import each other)
from orrunfx.plants import signs as S
from orrunfx.plants.presets import preset


def points(ps, *names):
    return np.concatenate([p.P for p in ps if not names or p.name in names])


@pytest.mark.parametrize("how", S.HOWS)
@pytest.mark.parametrize("stage", S.STAGES)
def test_a_fallen_tree_lies_down(how, stage):
    f = S.fallen(preset("beech"), 70, 4, stage, how)
    P = points(f.pieces, "wood")
    assert f.length > 10 and np.isfinite(P).all()
    far = P[P[:, 0] > 0.7 * f.length]
    assert np.median(far[:, 2]) < 3.0  # its top is on the ground
    if stage == 5:
        lying = P[P[:, 0] > 2]
        assert lying[:, 2].max() < 0.35


def test_rot_takes_the_branches_then_the_trunk():
    n = [sum(len(p.T) for p in S.fallen(preset("oak"), 80, 2, k, "uprooted").pieces if p.name == "wood") for k in S.STAGES]
    assert all(a > b for a, b in zip(n, n[1:], strict=False))
    moss = [len(S.fallen(preset("oak"), 80, 2, k).grows["moss"][0]) for k in (1, 4)]
    assert moss[0] == 0 < moss[1]


def test_years_to_stage():
    assert S.stage_of(1) == 1 and S.stage_of(80) == 5
    assert S.stage_of(25, warm=25) > S.stage_of(25, warm=0) and S.stage_of(25, girth=0.1) > S.stage_of(25, girth=0.8)


def test_what_grows_on_it_is_on_its_surface():
    f = S.fallen(preset("beech"), 70, 4, 3)
    P, N = f.grows["bracket fungus"]
    from scipy.spatial import cKDTree

    d = cKDTree(points(f.pieces, "wood")).query(P)[0]
    assert len(P) > 3 and np.median(d) < 0.2 and np.allclose(np.linalg.norm(N, axis=1), 1)


def test_small_things():
    oak = preset("oak")
    assert points(S.stump(oak, 80, 1, 1).pieces)[:, 2].max() < 0.7
    assert points(S.burrow(oak, 0.12))[:, 2].min() < -0.15  # it goes into the ground
    assert np.hypot(*points(S.nest(oak, 0.1))[:, :2].T).max() < 0.2
    assert points(S.litter(oak, 1.0))[:, 2].max() < 0.15
    for k in S.MARKS:
        P = points(S.track(oak, k, 0.1))
        assert np.ptp(P[:, 1]) < 0.21 and P[:, 2].max() < 0.05
    burnt, plain = S.snag(oak, 60, 1, 2, charred=1.0), S.snag(oak, 60, 1, 2)
    assert sum(burnt[0].seen) < 0.2 * sum(plain[0].seen)


def test_mistakes():
    with pytest.raises(ValueError, match="stage of rot"):
        S.fallen(preset("oak"), stage=6)
    with pytest.raises(ValueError, match="a tree falls"):
        S.fallen(preset("oak"), how="pushed")
