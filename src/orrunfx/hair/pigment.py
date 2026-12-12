# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair colour from pigment (melanin and its red share), as Principled Hair (Chiang) reads it."""

from __future__ import annotations

import numpy as np


def preview_colour(melanin: float, redness: float, u: np.ndarray) -> np.ndarray:
    """A viewport colour per point from pigment, the way Principled Hair reads melanin and redness (Cycles'
    melanin to absorption mapping), lightened a little toward the tip."""
    qty = -np.log(max(1.0 - melanin, 1e-4))
    eu, pheo = qty * (1.0 - redness), qty * redness
    sigma = eu * np.array([0.506, 0.841, 1.653]) + pheo * np.array([0.343, 0.733, 1.924])
    base = np.exp(-sigma * 4.0)  # many fibres deep: darker than one fibre
    tip = 1.0 + 0.25 * np.asarray(u)[:, None]
    return np.clip(base[None, :] * tip, 0.0, 1.0)
