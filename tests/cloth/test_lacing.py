# SPDX-License-Identifier: GPL-3.0-or-later
"""Seam behaviour from the stitch style: laced seams keep their gap, stitch styles set seam stiffness."""

import numpy as np
import pytest

from orrunfx.cloth import stitching as S
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, Seam

SQ = [(0.0, 0.0), (0.12, 0.0), (0.12, 0.2), (0.0, 0.2)]


def laced(gap: float | None, backend: str) -> Scene:
    """Two hung panels side by side, their facing edges laced (or plainly sewn), 3 cm apart at the start."""
    s = Scene()
    s.settings.cloth_backend = backend
    stitch = {"style": "leather_cord", "gap": gap} if gap is not None else None
    s.garments.append(Garment("g", [Panel("l", SQ, position=(-0.135, 0, 1.0), rotation=(90, 0, 0)),
                                    Panel("r", SQ, position=(0.015, 0, 1.0), rotation=(90, 0, 0))],
                              [Seam("l", 1, "r", 3, stitch=stitch)], resolution=0.02, sew_time=0.5))  # fmt: skip
    for p in ("l", "r"):
        s.attachments += [Attachment("g", f"{p}:2:{k}", "world") for k in (0, -1)]
    return s


def seam_gap(sim) -> float:
    c = sim.solvers["cloth"]
    o = c.objects["g"]
    x = c.positions()
    pairs = np.asarray(o["seam_pairs"])
    return float(np.median(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)))


def test_rest_lengths_and_stiffness_follow_the_style():
    g = laced(0.012, "vbd").garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution)
    rest = S.seam_rest(g, gm, 0.001)
    assert rest is not None and np.allclose(rest, 0.012)
    g.seams[0].stitch = {"style": "thread"}
    assert S.seam_rest(g, gm, 0.001) is None
    assert S.seam_stiffness(Seam("a", 0, "b", 0, stitch={"style": "wire"})) == S.STITCH_STYLES["wire"].stiffness
    assert S.seam_stiffness(Seam("a", 0, "b", 0, stiffness=900.0, stitch={"style": "wire"})) == 900.0
    assert S.seam_stiffness(Seam("a", 0, "b", 0)) == 2.0e3


def test_vbd_lacing_keeps_its_gap():
    gaps = {}
    for gap in (None, 0.012):
        sim = Simulation(laced(gap, "vbd"))
        try:
            sim.step(24)
            gaps[gap] = seam_gap(sim)
        finally:
            sim.close()
    assert gaps[None] < 0.004, gaps
    assert abs(gaps[0.012] - 0.012) < 0.004, gaps


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_lacing_keeps_its_gap():
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    gaps = {}
    for gap in (None, 0.012):
        sim = Simulation(laced(gap, "zozo"))
        try:
            sim.step(24)
            gaps[gap] = seam_gap(sim)
        finally:
            sim.close()
    assert gaps[None] < 0.004, gaps
    assert abs(gaps[0.012] - 0.012) < 0.003, gaps
