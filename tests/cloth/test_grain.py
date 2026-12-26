# SPDX-License-Identifier: GPL-3.0-or-later
"""Directional bending (Marvelous Designer's bending weft / warp): cloth that folds more easily one way."""


from orrunfx.cloth import materials as mats
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene


def flap(along_u: bool) -> Garment:
    """A 8 x 4 cm flap clamped at one short end, sticking out level; its length runs along u or along v."""
    outline = [(0, 0), (0.08, 0), (0.08, 0.04), (0, 0.04)] if along_u else [(0, 0), (0.04, 0), (0.04, 0.08), (0, 0.08)]
    rot = (0, 0, 0) if along_u else (0, 0, -90)  # either way the flap points along +x
    p = Panel("p", outline, position=(0, 0.02 if not along_u else -0.02, 1.0), rotation=rot, material="grain_test")
    return Garment("flap", [p], [], resolution=0.01, sew_time=0.0)


def test_bending_scales_default_to_even():
    assert all(m.bend_weft_scale == m.bend_warp_scale == 1.0 for m in mats.SHEETS.values())


def test_a_flap_droops_less_along_its_stiff_grain(vulkan, monkeypatch):
    base = mats.sheet("canvas")
    from dataclasses import replace

    monkeypatch.setitem(mats.SHEETS, "grain_test", replace(base, name="grain_test", bend_weft_scale=8.0))
    tips = {}
    for along_u in (True, False):
        s = Scene()
        s.settings.cloth_backend = "unified"
        s.garments.append(flap(along_u))
        for where in ("3", "0:1", "2:-2") if along_u else ("0", "1:1", "3:-2"):  # clamped level at x = 0: two rows held
            s.attachments.append(Attachment("flap", f"p:{where}", "world"))
        sim = Simulation(s)
        try:
            sim.step(36)
            x = sim.solvers["cloth"].positions("flap")
            tips[along_u] = 1.0 - x[x[:, 0] > x[:, 0].max() - 0.01, 2].mean()  # how far the free end droops
        finally:
            sim.close()
    assert base.bend > 0
    # folding lines across a flap that runs along u run along v: the weft's extra stiffness holds it up
    assert tips[True] < 0.6 * tips[False]
