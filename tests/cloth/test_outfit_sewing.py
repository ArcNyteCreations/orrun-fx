# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits sewn on: shrinking, gathering, one-point pins and the outfit gate."""

import numpy as np
import pytest

from orrunfx.cloth.outfit import Outfit, dress
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Keyframe, Panel, Scene

pytestmark = pytest.mark.usefixtures("vulkan")


def test_one_point_pin_on_a_still_collider_stays_put():
    s = Scene()
    s.animated_boxes.append(AnimatedBox("post", (0.05, 0.05, 0.5), [Keyframe(0.0, (0.0, 0.0, 0.5))]))
    s.garments.append(Garment("flag", [Panel("p", [(0, 0), (0.3, 0), (0.3, 0.2), (0, 0.2)], position=(0.06, 0.0, 0.8),
                                             rotation=(90, 0, 0))], resolution=0.03, sew_time=0.0))  # fmt: skip
    s.attachments += [Attachment("flag", "p:3:0", "post"), Attachment("flag", "p:3:1", "post")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    start = sim.solvers["cloth"].positions("flag").copy()
    sim.step(24)
    x = sim.solvers["cloth"].positions("flag")
    ids = sim.solvers["cloth"].select("flag", "p:3:0") + sim.solvers["cloth"].select("flag", "p:3:1")
    pinned = [i - sim.solvers["cloth"].objects["flag"]["start"] for i in ids]
    assert np.abs(x[pinned] - start[pinned]).max() < 1e-3
    assert np.ptp(x[:, 1]) > 0.02  # the rest of the flag folds over: it was laid out flat, but does not stand like a board
    sim.close()


@pytest.mark.slow
def test_belt_shrinks_across_but_not_along():
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.04, "pieces": [{"kind": "belt", "buckle": None}]}))
    belt = s.garments[0]
    belt.shrink_weft = 0.8
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    r0 = np.hypot(*c.positions(belt.name)[:, :2].T).mean()
    h0 = np.ptp(c.positions(belt.name)[:, 2])
    sim.step(24)
    x = c.positions(belt.name)
    assert np.hypot(*x[:, :2].T).mean() < 0.9 * r0  # cinched in to the waist
    assert np.ptp(x[:, 2]) == pytest.approx(h0, abs=0.01)  # as tall as it was cut
    sim.close()


@pytest.mark.parametrize("over", [[], [{"kind": "top"}]], ids=["alone", "over a top being sewn"])
def test_a_belt_is_drawn_tight_gently_and_after_the_seams_beside_it(over):
    """Drawn in at full speed to the end, a belt met the waist with a jerk that pulled its hole off the buckle's prong, and it slid down.
    Drawn in while a tunic's seams still close, it held the tunic down and stretched its shoulders."""
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.05, "pieces": [*over, {"kind": "belt", "buckle": "steel"}]}))
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    tight = []
    for t in np.linspace(0.0, c.sew_time, 21):
        c.time = float(t)
        c._ease_rest()
        tight.append(c._eased[1])
    c.time = 0.0
    begins = 10 if over else 0
    assert tight[begins] == 0.0 and tight[-1] == 1.0
    pace = np.diff(tight)
    assert (pace[begins:] > 0).all() and pace[-1] < 0.25 * pace.max()  # it slows down before it lands
    sim.close()


@pytest.mark.slow
def test_skirt_waist_gathers_onto_the_waist():
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.05, "pieces": [{"kind": "skirt", "length": "knee"}]}))
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    sim.step(18)
    assert c.attachment_error() < 3e-3  # the gathered pins reached their targets
    assert c.seam_gap("character_skirt") < 0.02
    sim.close()


@pytest.mark.slow
@pytest.mark.gpu  # minutes on a processor
def test_outfit_gate_passes():
    import asyncio

    from orrunfx.cloth.outfit_gate import check, run_gate

    engine, dressed, stats, track, _ = asyncio.run(run_gate(1.5, resolution=0.04, motion="still"))
    failed = [(n, d) for n, ok, d in check(engine, dressed, stats, track) if not ok]
    engine._invalidate()
    assert not failed, failed


@pytest.mark.slow
@pytest.mark.gpu  # minutes on a processor
@pytest.mark.parametrize("material", ["cotton", "canvas"])
def test_trousers_sew_closed_and_stay_up(material):
    # each leg starts in its own tube and the crotch under the body; the rest shape is the flat pattern.
    # Canvas needs the stronger stitches stiff cloth gets, or its crotch seams spring open
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.05, "pieces": [{"kind": "pants", "length": "knee", "material": material}]}))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(30)  # sewing (0.8 s) and a little hanging
        name = "character_pants"
        assert c.seam_gap(name) < 0.02
        assert c.attachment_error() < 3e-3  # the waistband reached the waist
        x = c.positions(name)
        waist = next(b for b in s.animated_boxes if b.name == "character_waist")
        assert x[:, 2].max() > waist.keys[0].position[2] - waist.half_extents[2]  # still up on the waist
        # relaxed to the cut, not held in the start pose: nearly all of the cloth is within 12 % of its length
        g = s.garments[0]
        gm = build_garment(g.panels, g.seams, g.resolution)
        t = gm.triangles
        ratio = np.max([np.linalg.norm(x[t[:, i]] - x[t[:, j]], axis=1) / np.linalg.norm(gm.rest[t[:, i]] - gm.rest[t[:, j]], axis=1)
                        for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)  # fmt: skip
        assert np.percentile(ratio, 99) < 1.12
    finally:
        sim.close()


@pytest.mark.slow
@pytest.mark.gpu  # minutes on a processor
def test_hood_sews_on_and_goes_over_the_head():
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.04, "pieces": [{"kind": "top", "hood": True, "sleeves": "short"}]}))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(30)
        name = "character_top"
        assert c.seam_gap(name) < 0.05
        head = next(b for b in s.animated_boxes if b.name == "character_head")
        top = head.keys[0].position[2] + head.half_extents[2]
        assert c.positions(name)[:, 2].max() > top  # the hood is up, over the crown
    finally:
        sim.close()
