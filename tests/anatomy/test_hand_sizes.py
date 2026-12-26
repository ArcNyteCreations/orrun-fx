# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand sizes from heritable traits and the ANSUR II survey."""

import numpy as np
import pytest

from orrunfx.character.core.grown import hand_params, hand_skeleton_traits
from orrunfx.character.core.grown.hand import ANSUR, DIGIT_RATIO, reference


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
