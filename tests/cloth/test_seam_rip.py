# SPDX-License-Identifier: GPL-3.0-or-later
"""A partly ripped seam: Seam.open leaves stretches unsewn, and its stitches stop there."""

import numpy as np
import pytest

from orrunfx.cloth import stitching as S
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, Seam

SQ = [(0.0, 0.0), (0.12, 0.0), (0.12, 0.2), (0.0, 0.2)]


def pair(open_=None, stitch=None, backend="vbd"):
    """Two hung panels side by side, 3 cm apart, sewn along their facing edges (l's edge 1 runs upwards)."""
    s = Scene()
    s.settings.cloth_backend = backend
    s.garments.append(Garment("g", [Panel("l", SQ, position=(-0.135, 0, 1.0), rotation=(90, 0, 0)),
                                    Panel("r", SQ, position=(0.015, 0, 1.0), rotation=(90, 0, 0))],
                              [Seam("l", 1, "r", 3, stitch=stitch, open=open_)], resolution=0.02, sew_time=0.5))  # fmt: skip
    # hung by their outer top corners, so nothing holds the seam open but the rip
    s.attachments += [Attachment("g", "l:2:-1", "world"), Attachment("g", "r:2:0", "world")]
    return s


def test_open_stretches_drop_their_seam_pairs():
    g = pair().garments[0]
    whole = build_garment(g.panels, g.seams, g.resolution)
    g.seams[0].open = [(0.0, 0.5)]
    half = build_garment(g.panels, g.seams, g.resolution)
    assert 0.4 * len(whole.seam_pairs) <= len(half.seam_pairs) <= 0.6 * len(whole.seam_pairs)
    v = half.rest[half.seam_pairs[:, 0], 1]
    assert v.min() > 0.1 - 1e-9  # only the upper half (edge 1 runs from v = 0 to v = 0.2) is still sewn
    assert len(half.positions) == len(whole.positions)  # no point moved or was added
    for bad in ([(0.5, 0.2)], [(-0.1, 0.5)], [(0.2,)]):
        g.seams[0].open = bad
        with pytest.raises(ValueError):
            build_garment(g.panels, g.seams, g.resolution)


def test_stitches_stop_at_the_rip():
    g = pair(stitch={"style": "thread", "spacing": 0.01}).garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution)
    whole = S.stitch_layout(gm, g.panels, g.seams)
    g.seams[0].open = [(0.3, 0.6)]
    ripped = S.stitch_layout(gm, g.panels, g.seams)
    assert len(ripped) == 2 * len(whole)  # each thread broken in two
    for r in ripped:
        uv = np.einsum("nk,nkd->nd", r.anchors.w, gm.rest[r.anchors.tri])
        assert not np.any((uv[:, 1] > 0.3 * 0.2 + 1e-6) & (uv[:, 1] < 0.6 * 0.2 - 1e-6))


def test_scene_round_trip():
    s = pair(open_=[(0.25, 0.5)])
    back = Scene.from_dict(s.to_dict())
    assert back.garments[0].seams[0].open == [(0.25, 0.5)]


def gaps(sim) -> tuple[float, float]:
    """Gap between the panels' facing edges in the lower and the upper half (clear of the rip's end), after the run."""
    c = sim.solvers["cloth"]
    o = c.objects["g"]
    x = c.positions("g")
    el, er = o["edges"]["l"][1], o["edges"]["r"][3][::-1]
    d = np.linalg.norm(x[el] - x[er], axis=1)
    v = o["rest_uv"][el, 1]
    return float(np.median(d[v < 0.08])), float(np.median(d[v > 0.14]))


def _check(backend):
    sim = Simulation(pair(open_=[(0.0, 0.5)], backend=backend))
    try:
        sim.step(24)
        low, high = gaps(sim)
    finally:
        sim.close()
    assert high < 0.008, (low, high)  # still sewn (the panels hang apart from their outer corners)
    assert low > 0.015 and low > 3 * high, (low, high)  # ripped: left apart


def test_vbd_leaves_the_ripped_stretch_open():
    _check("vbd")


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_leaves_the_ripped_stretch_open():
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    _check("zozo")
