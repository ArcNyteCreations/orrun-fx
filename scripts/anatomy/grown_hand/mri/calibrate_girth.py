# SPDX-License-Identifier: GPL-3.0-or-later
"""Calibrate the fingers' thickness factors (``skin_field.FINGER_GIRTH``) against the US Army hand survey
(Greiner 1991): index finger breadth at the first knuckle, 19.9 mm women and 23.0 mm men. Prints the factors and
the other survey measures the field then gives, as a check.
Usage: calibrate_girth.py [field.npz]"""

import sys

import numpy as np

from orrunfx.character.core.grown import GrownHand, hand_params
from orrunfx.character.core.grown.skin_field import DATA, SkinField, finger_section

SURVEY = {0.0: {"pip": 19.9, "girth": 61.2, "dip": 17.3}, 1.0: {"pip": 23.0, "girth": 68.4, "dip": 20.1}}
d = np.load(sys.argv[1] if len(sys.argv) > 1 else DATA)
skin = SkinField.from_arrays(d)
out = []
for sex, want in SURVEY.items():
    hand = GrownHand.grow(hand_params(sex))
    k = 1.0
    for _ in range(4):
        skin.girth = k
        k *= want["pip"] / (finger_section(skin, hand, "mp_index")["breadth"] * 1e3)
    skin.girth = k
    pip, dip = finger_section(skin, hand, "mp_index"), finger_section(skin, hand, "dp_index")
    print(
        f"sex {sex}: factor {k:.3f}; index first-knuckle breadth {pip['breadth'] * 1e3:.1f} (survey {want['pip']}), "
        f"girth {pip['girth'] * 1e3:.1f} ({want['girth']}), "
        f"second-knuckle breadth {dip['breadth'] * 1e3:.1f} ({want['dip']})"
    )
    out.append(round(k, 3))
print("FINGER_GIRTH =", tuple(out))
