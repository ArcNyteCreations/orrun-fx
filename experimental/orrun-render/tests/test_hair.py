"""Hair: the Huang 2022 hair BSDF (energy, sampling against evaluation), the white furnace, pigment, the hair
tool's curves, and agreement with Cycles' Principled Hair (Huang model). Strand geometry: test_strands.py."""

from pathlib import Path

import numpy as np
import pytest

from orrunrender import hair as H

FIXTURE = Path(__file__).parent / "data" / "hair_small.usda"


def test_energy_table_matches_fresh_monte_carlo():
    tab = H.energy_table()
    for k, eta in ((0, H.HAIR_IOR), (1, 1.0 / H.HAIR_IOR)):
        for i, j in ((8, 16), (16, 8), (24, 28)):
            sr, mu = i / (H.E_RES - 1), j / (H.E_RES - 1)
            fresh = H.glass_albedo(eta, sr * sr, np.array([mu]), n=1 << 14, seed=99)[0]
            assert 1.0 / tab[k, i, j] == pytest.approx(fresh, rel=0.01)


