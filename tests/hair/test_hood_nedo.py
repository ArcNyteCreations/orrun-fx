# SPDX-License-Identifier: GPL-3.0-or-later
"""The hood-over-hair gates on the NeDO preview cloth backend (solvers/cloth_nedo.py), on the 4090: the same scenes
and limits as the VBD gates in test_hair_cloth.py. Needs the `nedo` component (gpu-tests.yml installs it)."""

import numpy as np
import pytest
from test_hair_cloth import SEEDS, _hood, _run_hood, _through

from orrunfx.solvers import cloth_nedo

pytestmark = [pytest.mark.gpu, pytest.mark.nedo, pytest.mark.slow,
              pytest.mark.skipif(not cloth_nedo.available()[0], reason=cloth_nedo.available()[1])]


def _on_nedo(e):
    e.scene.settings.cloth_backend = "nedo"
    e.scene.settings.device = "cuda:0"
    e._invalidate()
    return e


def _ran_on_nedo(e):
    st = e.get_scene_stats()["cloth"]
    assert st["backend"] == "nedo", st["nedo"]["fallback"]
    assert st["nedo"]["steps"] > 0


@pytest.mark.gpu_repeat
@pytest.mark.parametrize("seed", SEEDS)
def test_nedo_hood_falls_over_long_hair_and_the_hair_stays_under_it(seed):
    """One way: under 5% of the fibre points beside the hood end up through it (0.00% measured on the pod)."""
    e = _on_nedo(_hood(True))
    _run_hood(e, seed)
    _ran_on_nedo(e)
    v = _through(e)
    print(f"NeDO hood one-way seed {seed}: through {v:.4%} (worst must stay under 5%)")
    assert v < 0.05, f"NeDO hood one-way seed {seed}: through {v:.4%}, worst allowed 5%"


@pytest.mark.gpu_repeat
@pytest.mark.parametrize("seed", SEEDS)
def test_nedo_hood_rests_on_the_hair_when_the_hair_pushes_back(seed):
    """Two way (the hair's pushes come in as a velocity kick): under 1% through and the cloth settles (0% x4
    measured on the pod)."""
    e = _on_nedo(_hood(True, "lagged", 600.0))
    _run_hood(e, seed)
    _ran_on_nedo(e)
    v = _through(e)
    print(f"NeDO hood two-way seed {seed}: through {v:.4%} (worst must stay under 1%)")
    assert v < 0.01, f"NeDO hood two-way seed {seed}: through {v:.4%}, worst allowed 1%"
    assert np.abs(e.sim.solvers["cloth"].surface()[1]).max() < 5.0
