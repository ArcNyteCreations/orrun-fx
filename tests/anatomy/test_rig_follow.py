# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A8 part 3: follow-through. Tails are found on any skeleton; a tail swings after the body when it
stops and settles again; amount 0 changes nothing; poses stay in limits; spare arm pairs (wings) follow."""

from __future__ import annotations

import numpy as np
import pytest
from orrunfx_walk import walk

from orrunfx.character.core.rig import build_plan
from orrunfx.character.core.rig.follow import FOLLOW, swing, tails_of
from orrunfx.character.core.rig.limits import JointLimits
from orrunfx.character.core.rig.retarget import auto_mapping, limbs_of, retarget

FPS = 30.0


@pytest.fixture(scope="module")
def stop():
    """A biped walks for 2 s, then stands still for 2 s (a sudden stop)."""
    lim = JointLimits(build_plan("biped").character)
    m = walk(lim, frames=60, fps=FPS, turn=20.0).motion
    m.positions = np.concatenate([m.positions, np.repeat(m.positions[-1:], 60, 0)])
    return m


def _rest(lim):
    return lim.world(np.zeros((1, lim.D)))[1][0]


def test_tails_on_templates():
    for plan, want in (("quadruped", ["tail01", "tail_end"]), ("centaur", ["tail01", "tail_end"]),
                       ("biped", None), ("winged", None), ("hexapod", None)):  # fmt: skip
        lim = JointLimits(build_plan(plan).character)
        rest = _rest(lim)
        tails = tails_of(list(lim.sk.joints), lim.parents, rest, limbs_of(list(lim.sk.joints), lim.parents, rest))
        if want is None:
            assert tails == [], plan
        else:
            names = [lim.sk.joints[j] for j in tails[0].joints]
            assert len(tails) == 1 and names[1] == want[0] and names[-1] == want[1], plan


def test_swing_is_still_for_a_still_or_steady_chain():
    """A chain carried still, or carried at one steady speed, is not swung (damping is against the carried
    velocity): follow-through comes only from a change of motion."""
    K = np.zeros((40, 4, 3))
    K[:, :, 1] = np.arange(4) * 0.1
    assert np.allclose(swing(K, np.full(3, 0.1), FPS, 1.0), K)
    moving = K + (np.arange(40) * 0.02)[:, None, None] * np.array([1.0, 0.0, 0.0])
    out = swing(moving, np.full(3, 0.1), FPS, 1.0)
    assert np.abs(out[5:] - moving[5:]).max() < 1e-3


def test_tail_swings_after_a_stop_and_settles(stop):
    lim = JointLimits(build_plan("quadruped").character)
    tip = lim.sk.index("tail_end")
    r0 = retarget(stop, lim)
    r1 = retarget(stop, lim, follow=0.8)
    d = np.linalg.norm(r1.world(lim)[:, tip] - r0.world(lim)[:, tip], axis=1)
    after = d[60:]
    assert after[:20].max() > 0.02  # metres: the tail swings on after the body stops
    assert after[-15:].max() < 0.002  # and comes to rest within the 2 s
    assert lim.allowed(r1.q).all()
    assert np.array_equal(retarget(stop, lim, follow=0.0).q, r0.q)
    # the legs are the clip's: follow-through moves only the tail
    tail = {k for k, (j, _d) in enumerate(lim.dofs) if j.startswith("tail")}
    other = [k for k in range(lim.D) if k not in tail]
    assert np.abs(r1.q[:, other] - r0.q[:, other]).max() < 1e-9


def test_wings_follow_by_default_under_a_human_clip(stop):
    lim = JointLimits(build_plan("winged").character)
    rest = _rest(lim)
    tgt = limbs_of(list(lim.sk.joints), lim.parents, rest)
    m = auto_mapping(limbs_of(stop.names, stop.parents, stop.rest), tgt)
    wing = [lb.key for lb in tgt if lim.sk.joints[lb.joints[0]].startswith("wing")]
    assert wing and all(m[k] == (FOLLOW, 0.0) for k in wing)
    r = retarget(stop, lim, follow=0.7)
    assert all(r.stats["follow_m"][k] > 0.005 for k in wing) and lim.allowed(r.q).all()
