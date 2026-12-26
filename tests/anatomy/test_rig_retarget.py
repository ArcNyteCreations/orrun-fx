# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A8: BVH, limbs found on any skeleton, and retargeting on the control rig (gate A8). The source
clips come from our own walking rig (``rig.walk``), so no outside mocap is needed."""

from __future__ import annotations

import numpy as np
import pytest
from orrunfx_walk import clip_of, walk

from orrunfx.character.core.rig import build_plan
from orrunfx.character.core.rig.bvh import read_bvh, write_bvh
from orrunfx.character.core.rig.limits import JointLimits
from orrunfx.character.core.rig.retarget import foot_slide, limbs_of, pelvis_of, retarget

FRAMES = 90


def _lim(name, **kw):
    return JointLimits(build_plan(name, **kw).character)


@pytest.fixture(scope="module")
def source():
    lim = _lim("biped")
    return lim, walk(lim, frames=FRAMES)


def _rest(lim):
    return lim.world(np.zeros((1, lim.D)))[1][0]


def _legs(lim):
    return [lb for lb in limbs_of(list(lim.sk.joints), lim.parents, _rest(lim)) if lb.kind == "leg"]


def test_limbs_on_templates():
    from orrunfx.character.core.rig.plans import skeleton_of, template

    want = {
        "biped": {"leg.L.0": "foot.L", "arm.R.0": "hand.R"},
        "quadruped": {"leg.L.0": "hindpaw.L", "leg.R.1": "forepaw.R"},
        "hexapod": {"leg.L.2": "tarsus_front.L", "leg.R.1": "tarsus_mid.R"},
        "centaur": {"leg.L.1": "forepaw.L", "arm.L.0": "hand.L"},
    }
    for name, eff in want.items():
        sk, *_ = skeleton_of(template(name))
        limbs = {lb.key: lb for lb in limbs_of(list(sk.joints), sk.parents, sk.bind[:, :3, 3])}
        for key, joint in eff.items():
            assert sk.joints[limbs[key].effector] == joint, (name, key)


def test_bvh_round_trip_and_axes(source):
    lim, w = source
    clip = clip_of(lim, w.q, w.root, w.yaw, w.motion.fps)
    back = read_bvh(write_bvh(clip))
    assert sorted(back.names) == sorted(clip.names) and back.frames.shape == clip.frames.shape
    m = back.motion(unit=1.0, up="z")  # the file lists joints depth first: compare by name
    order = [m.names.index(n) for n in w.motion.names]
    assert np.abs(m.positions[:, order] - w.motion.positions).max() < 1e-4
    # a Y-up file in centimetres facing +Z: one step forward lands at -Y in metres, left stays +X
    text = """HIERARCHY
ROOT Hips
{
  OFFSET 0 90 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -85 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 90 0 0 0 0 0 0 0
0 90 50 0 0 0 0 0 0
"""
    mo = read_bvh(text).motion()
    assert mo.names == ["Hips", "LeftUpLeg", "LeftUpLeg_end"]
    assert np.allclose(mo.positions[0, 0], [0.0, 0.0, 1.8]) and np.allclose(mo.positions[0, 1], [0.1, 0.0, 1.8])
    assert np.allclose(mo.positions[1, 0] - mo.positions[0, 0], [0.0, -0.5, 0.0])
    with pytest.raises(ValueError):
        read_bvh(text.replace("Frames: 2", "Frames: 3"))


def test_bvh_turns_are_right_handed_about_every_axis():
    """Known motion, by hand: +90 degrees takes y to z about X, z to x about Y and x to y about Z (the standard BVH
    reading; Blender's importer places these joints the same)."""
    text = """HIERARCHY
ROOT a
{{
  OFFSET 0 0 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT b
  {{
    OFFSET 1 2 3
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {{
      OFFSET 1 2 3
    }}
  }}
}}
MOTION
Frames: 1
Frame Time: 0.04
{} {}
"""
    want = {"0 90 0": [1, -3, 2], "0 0 90": [3, 2, -1], "90 0 0": [-2, 1, 3]}
    for turn, tip in want.items():
        _, t = read_bvh(text.format(turn, "0 0 0")).world()
        assert np.allclose(t[0, 1], tip) and np.allclose(t[0, 2], 2 * np.array(tip)), turn
    # Zrotation Xrotation Yrotation is R = Rz Rx Ry: Y turns first, then X, then Z
    _, t = read_bvh(text.format("90 90 90", "0 0 0")).world()
    assert np.allclose(t[0, 1], [-1, 3, 2])  # (1,2,3) -> (3,2,-1) -> (3,1,2) -> (-1,3,2)


def test_bvh_of_a_turning_walk_puts_every_joint_where_the_walk_had_it(source):
    """The walk's own joint positions are the truth. A turning walk swings the thighs about Y; a straight
    walk leaves every Y channel at zero."""
    lim, _ = source
    w = walk(lim, frames=30, turn=30.0)
    clip = clip_of(lim, w.q, w.root, w.yaw, w.motion.fps)
    y = [cols.start + k for cols, ch in zip(clip._columns(), clip.channels, strict=True)
         for k, c in enumerate(ch) if c == "Yrotation"]  # fmt: skip
    assert np.abs(clip.frames[:, y]).max() > 10.0  # the motion does use the Y channels
    m = read_bvh(write_bvh(clip)).motion(unit=1.0, up="z")
    order = [m.names.index(n) for n in w.motion.names]
    assert np.abs(m.positions[:, order] - w.motion.positions).max() < 1e-4


def _gate(lim_t, r, src_motion, src_lim):
    W = r.world(lim_t)
    slide = {lb.key: foot_slide(W, lb.effector, r.contact[lb.key]) for lb in _legs(lim_t) if lb.key in r.contact}
    share = {k: float(c.mean()) for k, c in r.contact.items()}
    violations = int((~np.asarray(lim_t.allowed(r.q)).reshape(-1)).sum())
    # root path: the target pelvis over the ground versus the scaled source pelvis, as a share of the path
    tp = pelvis_of(lim_t.parents, _legs(lim_t))
    sp = pelvis_of(src_lim.parents, _legs(src_lim))
    src = r.scale * (src_motion.positions[:, sp, :2] - src_motion.positions[0, sp, :2])
    tgt = W[:, tp, :2] - W[0, tp, :2]
    length = float(np.linalg.norm(np.diff(src, axis=0), axis=1).sum())
    root_err = float(np.linalg.norm(tgt - src, axis=1).max()) / max(length, 1e-9)
    return slide, share, violations, root_err


def test_gate_biped_to_biped_of_other_proportions(source):
    lim_s, w = source
    lim_t = _lim("biped", scale=0.8, arm=1.2, spine=2)
    r = retarget(w.motion, lim_t)
    slide, share, violations, root_err = _gate(lim_t, r, w.motion, lim_s)
    print(
        "A8 biped->biped:", {k: round(1000 * v, 2) for k, v in slide.items()}, "mm,", round(r.seconds, 2), "s", r.stats
    )
    assert set(r.mapping) == {"leg.L.0", "leg.R.0", "arm.L.0", "arm.R.0"}
    assert max(slide.values()) < 0.005  # gate: < 5 mm
    assert violations == 0
    assert root_err < 0.01  # gate: < 1 % of the path


def test_gate_biped_to_quadruped_walk(source):
    lim_s, w = source
    lim_t = _lim("quadruped")
    r = retarget(w.motion, lim_t)
    slide, share, violations, root_err = _gate(lim_t, r, w.motion, lim_s)
    print(
        "A8 biped->quadruped:",
        {k: round(1000 * v, 2) for k, v in slide.items()},
        "mm,",
        share,
        round(r.seconds, 2),
        "s",
    )
    assert r.mapping["leg.L.1"] == ("leg.L.0", 0.25)  # the fore pair follows a quarter cycle behind
    assert len(slide) == 4 and max(slide.values()) < 0.008  # gate: < 8 mm
    assert min(share.values()) >= 0.4  # gate: each foot planted >= 40 % of the cycle
    assert violations == 0
    assert root_err < 0.01


def test_turning_walk_keeps_heading_and_feet(source):
    lim_s, _ = source
    w = walk(lim_s, frames=60, turn=30.0)  # 30 degrees a second
    lim_t = _lim("biped", scale=1.15)
    r = retarget(w.motion, lim_t)
    assert abs((r.yaw[-1] - r.yaw[0]) - (w.yaw[-1] - w.yaw[0])) < 2.0
    slide, _, violations, _ = _gate(lim_t, r, w.motion, lim_s)
    assert max(slide.values()) < 0.005 and violations == 0
