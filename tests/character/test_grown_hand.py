# SPDX-License-Identifier: GPL-3.0-or-later
"""P1: a family member's left hand grown from anatomy (bones from CT data, sized by heritable traits; tissue
envelope; the skin a fixed-topology sheet fitted to it) and posed by its bones. The shape gate checks the grown
hand against ANSUR II, so a hand that is mechanically sound but the wrong shape fails. Full numbers and labelled
pictures: python -m orrunrender.bench.grown_hand (docs/characters/grown)."""

import time

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("splatchar")

from orrunfx.character import grown_bench as B  # noqa: E402
from orrunfx.character import grown_hand as G  # noqa: E402
from tests.orrunfx_testing import assert_fast  # noqa: E402


@pytest.fixture(scope="module")
def member():
    return B.founder()


@pytest.fixture(scope="module")
def model(member):
    return G.grow_member_hand(member)


def test_grown_hand_has_a_real_hands_shape(member, model):
    gate = G.shape_gate(model, G.member_params(member).sex)
    assert gate["pass"], gate


def test_skin_covers_every_bone_at_rest(model):
    c = B.bone_clearance(model, model.skin)
    assert c["pass"], c


def test_trait_change_regrows_bones_live(member):
    from splatchar.grown import GrownHand, hand_params

    p = G.member_params(member)
    GrownHand.grow(p)
    t = time.perf_counter()
    h = GrownHand.grow(hand_params(p.sex, traits={"hand_length": 1.5, "digit_ratio": 0.92}))
    assert_fast(time.perf_counter() - t, 0.1, "regrowing the hand's bones")
    assert h.params.hand_length > p.hand_length


def test_grown_bones_are_the_rig(member, model):
    """The grown joints are the skeleton the pose tools drive: every hand joint of the member is there, at the
    grown bone's own joint centre."""
    gs = G.grown_source(member, model)
    want = model.to_world(model.hand.joint_pos)
    for k, j in enumerate(model.hand.joints):
        i = gs.joint_names.index(f"l_{j}")
        assert np.allclose(gs.joints[i], want[k], atol=1e-9)


@pytest.mark.slow
def test_fist_closes_on_the_palm_without_bones_through_skin(member, model):
    shell = pytest.importorskip("orrunrender.shell")
    gs = G.grown_source(member, model)
    cp = G.GrownHandPose.for_model(gs, model, shell_map=shell.ShellMap)
    W = G.fist(gs, model)
    maps = cp.hand_world(W)
    ctrl = model.to_hand(cp.member_points(W)[0])
    assert B.tips_reach_palm(model, ctrl)["pass"]
    assert B.bone_clearance(model, ctrl, maps)["pass"]
    assert np.isfinite(ctrl).all()
