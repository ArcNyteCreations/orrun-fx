# SPDX-License-Identifier: GPL-3.0-or-later
"""TEMPORARY (issue 221): measure the fold test's free-edge height per frame on this machine's ZOZO build.
Removed before the PR merges; the numbers set the limit in test_folds.py."""

import os
import platform
import warnings

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene
from orrunfx.solvers import cloth_zozo as Z

SQ = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]


@pytest.mark.skipif(not Z.available()[0], reason="no ZOZO")
@pytest.mark.zozo
@pytest.mark.slow
@pytest.mark.parametrize("run", range(3))
def test_measure_fold_spread(run):
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.settings.gravity = (0.0, 0.0, 0.0)
    p = Panel("p", SQ, position=(0, 0, 1.0), material="canvas", folds=[(0.1, 0.0, 0.1, 0.2, 90.0)])
    s.garments.append(Garment("g", [p], [], resolution=0.02, sew_time=0.0))
    s.attachments.append(Attachment("g", "p:1", "world", length=0.0))
    sim = Simulation(s)
    zs = []
    try:
        x = sim.solvers["cloth"].positions("g")
        zs.append(round(float(x[np.argsort(x[:, 0])[:5]][:, 2].mean()), 4))
        for _ in range(16):
            sim.step(6)
            x = sim.solvers["cloth"].positions("g")
            zs.append(round(float(x[np.argsort(x[:, 0])[:5]][:, 2].mean()), 4))
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    finally:
        sim.close()
    warnings.warn(f"FOLDMEASURE run={run} host={platform.node()} cuda_visible={dev} frames0..96/6={zs}", stacklevel=1)
