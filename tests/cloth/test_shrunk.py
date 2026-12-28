# SPDX-License-Identifier: GPL-3.0-or-later
"""How a garment's rest shape shrinks."""

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment, clipped, shrunk
from orrunfx.scene.scene import Attachment, Garment, Hardware, Panel, Scene


def _belt(shrink: float, holes=((0.3, 0.02, 0.007),)):
    band = Panel("band", [(-0.7, 0.0), (0.7, 0.0), (0.7, 0.04), (-0.7, 0.04)], holes=list(holes))
    g = Garment("belt", [band], [], resolution=0.02, shrink_weft=shrink)
    return build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners), g


@pytest.mark.parametrize("shrink", [0.4, 0.8, 1.0, 1.2])
def test_a_band_comes_out_as_long_as_asked(shrink):
    gm, g = _belt(shrink)
    x = shrunk(gm, g)
    assert np.ptp(x[:, 0]) == pytest.approx(1.4 * shrink, abs=1e-6)
    assert np.allclose(x[:, 1], gm.rest[:, 1])
    order = np.argsort(gm.rest[:, 0])
    assert (np.diff(x[order, 0]) >= -1e-9).all()  # nothing folds over


def test_the_prongs_hole_keeps_its_size():
    gm, g = _belt(0.4)
    near = (np.abs(gm.rest[:, 0] - 0.3) < 0.0036) & (np.abs(gm.rest[:, 1] - 0.02) < 0.0036)
    assert near.sum() >= 4
    assert np.ptp(shrunk(gm, g)[near, 0]) == pytest.approx(np.ptp(gm.rest[near, 0]), rel=1e-6)


def test_without_a_hole_it_is_the_plain_factor():
    gm, g = _belt(0.4, holes=())
    assert np.allclose(shrunk(gm, g)[:, 0], 0.4 * gm.rest[:, 0], atol=1e-6)


def test_the_belt_behind_a_pouch_is_not_stretched_by_its_clips():
    """The pouch holds three points of the belt where they were laid: shrunk with the rest, the leather between them was stretched by all
    the belt was drawn in."""
    gm, g = _belt(0.6)
    s = Scene(garments=[g], hardware=[Hardware("pouch", (0, 0, 1), (0.03, 0.02, 0.03))])
    ks = [10, 11, 12]
    s.attachments += [Attachment("belt", f"band:0:{k}", "pouch") for k in ks] + [Attachment("belt", "band:0:30", "world")]
    clips = clipped(gm, g, s)
    held = np.array(gm.panel_edges[0][0])[ks]
    assert [(k, at.tolist()) for k, at in clips] == [(0, held.tolist())]
    x = shrunk(gm, g, clips)
    assert np.ptp(x[held, 0]) == pytest.approx(np.ptp(gm.rest[held, 0]), rel=1e-6)
    assert np.ptp(x[:, 0]) == pytest.approx(1.4 * 0.6, abs=1e-6)
