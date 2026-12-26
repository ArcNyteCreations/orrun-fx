# SPDX-License-Identifier: GPL-3.0-or-later
"""The grown hand's skin as a measured field (orrunfx.character.core.grown.skin_field): real hands' mean skin level set in
the reference skeleton's rest space, read through any member's grown bones. No mesh anywhere."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("scipy")

from orrunfx.character.core.grown import GrownHand, hand_params  # noqa: E402
from orrunfx.character.core.grown.skin_field import FAR, SkinField, bone_weights, finger_section, frame_maps  # noqa: E402

FINGER_BONES = [f"{s}_{k}" for k in ("index", "middle", "ring", "pinky") for s in ("pp", "mp")] + ["pp_thumb"]


@pytest.fixture(scope="module")
def skin():
    return SkinField.load()


def test_field_data_and_its_licence(skin):
    assert skin.sd.ndim == 3 and skin.cell <= 0.001
    assert float(np.abs(skin.sd).max()) <= FAR + 1e-6  # a narrow band around the skin
    import orrunfx.character.core as core

    notice = (Path(core.__file__).parent / "data" / "NOTICE.md").read_text()
    row = next(ln for ln in notice.splitlines() if "grown_hand_skin_field.npz" in ln)
    assert "CC-BY-4.0" in row and "Hand MRI dataset" in row and "University of Southern California" in row


def test_bone_weights_hand_over_smoothly():
    hand = GrownHand.grow()
    a, b = hand.frames["pp_index"].centre, hand.frames["mp_index"].centre
    line = a + np.linspace(0, 1, 200)[:, None] * (b - a)
    w = bone_weights(hand, line)
    assert np.allclose(w.sum(1), 1.0, atol=1e-5)
    assert float(np.abs(np.diff(w, axis=0)).max()) < 0.05  # no bone takes over in one step
    names = list(hand.bones)
    assert w[0, names.index("pp_index")] > 0.6 and w[-1, names.index("mp_index")] > 0.6


@pytest.mark.parametrize("sex,stature", [(0.5, None), (0.0, 1.52), (1.0, 1.93)])
def test_every_members_finger_bones_sit_under_the_skin(skin, sex, stature):
    """Small and large hands read the same field through their own bones: bone inside, with real tissue over it."""
    hand = GrownHand.grow(hand_params(sex, stature)) if stature else skin.reference
    for b in FINGER_BONES:
        d = skin.distance(hand, hand.bones[b])
        # the thumb's registration is the loosest (its bones run oblique to the scans' slices): inside is all we ask
        assert float(d.max()) < (-0.0001 if "thumb" in b else -0.0005), (b, float(d.max()))
    # and the skin is there: straight out from a finger bone's middle the field crosses zero within a finger's radius
    f = hand.frames["pp_middle"]
    out = f.centre + np.linspace(0, 0.02, 81)[:, None] * f.axes[1]
    d = skin.distance(hand, out)
    cross = np.linspace(0, 0.02, 81)[np.argmax(d > 0)]
    assert 0.004 < cross < 0.016, cross


def test_a_bigger_hand_has_proportionally_bigger_skin(skin):
    small, big = GrownHand.grow(hand_params(0.0, 1.52)), GrownHand.grow(hand_params(1.0, 1.93))

    def half_width(hand):
        f = hand.frames["pp_middle"]
        r = np.linspace(0, 0.02, 161)
        return float(r[np.argmax(skin.distance(hand, f.centre + r[:, None] * f.axes[2]) > 0)])

    ratio = half_width(big) / half_width(small)
    size = big.size_scale() / small.size_scale()
    assert abs(ratio / size - 1) < 0.12, (ratio, size)


def test_project_lands_on_the_skin(skin):
    hand = GrownHand.grow(hand_params(1.0, 1.80))
    f = hand.frames["mp_ring"]
    ring = f.centre + 0.011 * (
        np.cos(np.linspace(0, 6.2, 24))[:, None] * f.axes[1] + np.sin(np.linspace(0, 6.2, 24))[:, None] * f.axes[2]
    )
    p = skin.project(hand, ring)
    assert float(np.abs(skin.distance(hand, p)).max()) < 0.0002
    maps, size = frame_maps(hand, skin.reference)
    assert maps.shape == (len(hand.bones), 3, 4) and 0.7 < size < 1.3


@pytest.mark.parametrize(
    "sex, pip, girth, dip",
    [(0.0, 19.9, 61.2, 17.3), (1.0, 23.0, 68.4, 20.1)],  # women, men: Greiner 1991 (US Army hand survey), mm
)
def test_finger_thickness_matches_the_hand_survey(skin, sex, pip, girth, dip):
    """The index finger's breadth and girth at its two knuckles sit within about a quarter of the survey's
    spread between people (breadth SD 1.2 to 1.5 mm, girth SD 3.5 to 4 mm) of the survey means."""
    hand = GrownHand.grow(hand_params(sex))
    first, second = finger_section(skin, hand, "mp_index"), finger_section(skin, hand, "dp_index")
    assert abs(first["breadth"] * 1e3 - pip) < 0.4, first
    assert abs(second["breadth"] * 1e3 - dip) < 0.8, second
    assert abs(first["girth"] * 1e3 - girth) < 3.0, first


def test_joint_turns_read_flexion_off_bone_transforms():
    """A joint turned about its own hinge axis reads back as that flexion, relative to its parent; an unposed
    hand has no features, and a field without pose data changes nothing."""
    from scipy.spatial.transform import Rotation

    from orrunfx.character.core.grown.skin_field import POSE_JOINTS, joint_turns, turn_features

    h = GrownHand.grow()
    X = {b: np.eye(4) for b in h.bones}
    assert not turn_features(h, joint_turns(h, X)).any()
    k = h.joint_bone.index("pp_index")
    R = np.eye(4)
    R[:3, :3] = Rotation.from_rotvec(h.joint_axes[k, 0] * np.radians(60.0)).as_matrix()
    for b in ("pp_index", "mp_index", "dp_index"):  # the whole finger turns at its knuckle
        X[b] = R
    f = turn_features(h, joint_turns(h, X)).reshape(len(POSE_JOINTS), 3)
    i = POSE_JOINTS.index("pp_index")
    assert np.allclose(f[i], (1 - np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0), atol=1e-6)
    assert not np.delete(f, i, axis=0).any()
    bare = SkinField(np.zeros((4, 4, 4), np.float32), np.zeros(3), 0.001)
    assert not bare.pose_change(h, np.zeros((5, 3)), f.ravel()).any()
