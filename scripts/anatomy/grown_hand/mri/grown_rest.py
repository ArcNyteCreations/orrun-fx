# SPDX-License-Identifier: GPL-3.0-or-later
"""The reference grown hand's bone frames as a plain file, for the steps that run without the character core.
Usage: grown_rest.py grown_rest.npz"""

import sys

import numpy as np

from orrunfx.character.core.grown import GrownHand

h = GrownHand.grow()
np.savez(
    sys.argv[1],
    bones=np.array(list(h.frames)),
    centre=np.stack([f.centre for f in h.frames.values()]),
    axes=np.stack([f.axes for f in h.frames.values()]),
    half=np.array([f.length for f in h.frames.values()]),
)
