# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 grown hand: bones from measured data, hand sizes from heritable traits, a tissue envelope around the bones.
The whole-hand gates (shape against ANSUR II, containment, knuckles, fist) are in tests/character/test_grown_hand.py
and docs/characters/grown (grown_bench)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")

from orrunfx.character.core.grown import GrownHand, HandBones, hand_params, hand_skeleton_traits  # noqa: E402
from orrunfx.character.core.grown.hand import ANSUR, DIGIT_RATIO, SKIN, reference  # noqa: E402


@pytest.fixture(scope="module")
def hand():
    return GrownHand.grow(hand_params(1.0))


def test_bone_data_and_its_licence():
    b = HandBones.load()
    assert len(b.verts) == 29 and len(b.joints) == 21
    for k in ("index", "middle", "ring", "pinky"):
        for s in ("pp", "mp", "dp"):
            assert f"{s}_{k}" in b.verts
    import orrunfx.character.core as core

    notice = (Path(core.__file__).parent / "data" / "NOTICE.md").read_text()
    assert "grown_hand_bones.npz" in notice and "CC-BY-SA-4.0" in notice


def test_traits_are_appended_and_heritable():
    t = hand_skeleton_traits()
    from orrunfx.character.core.family.species import _human_traits
    from orrunfx.character.core.grown.skeleton import skeleton_traits

    names = list(_human_traits())
    tail = len(skeleton_traits())  # the whole-skeleton traits (P2) come after these, also appended
    assert names[-(len(t) + tail) : -tail] == list(t)  # after every older trait, so seeded founders keep their draws
    assert all(0.4 <= s.heritability <= 0.9 for s in t.values())


def test_hand_size_follows_stature_and_sex():
    tall = hand_params(1.0, stature=1.90)
    short = hand_params(1.0, stature=1.60)
    assert tall.hand_length > short.hand_length
    f, m = hand_params(0.0), hand_params(1.0)
    assert abs(f.hand_length - ANSUR["female"]["hand_length"][0]) < 1e-9
    assert abs(m.hand_breadth - ANSUR["male"]["hand_breadth"][0]) < 1e-9
    assert f.digit_ratio > m.digit_ratio  # 2D:4D is higher in women
    mid = np.mean([DIGIT_RATIO["female"][0], DIGIT_RATIO["male"][0]])
    assert reference(0.5, "digit_ratio")[0] == pytest.approx(mid)


def test_bones_are_inside_the_skin(hand):
    """Containment by construction: every bone vertex is at least the skin's own thickness inside the envelope."""
    for b in hand.bones:
        e = hand.envelope(np.asarray(hand.bones[b], np.float64))
        assert e.max() < -SKIN, (b, float(e.max()))
