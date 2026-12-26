# SPDX-License-Identifier: GPL-3.0-or-later
"""Wood that catches from a flame, chars at its real rate and keeps the fire going (docs/FIELD_MODELING.md, F3c-3)."""

from __future__ import annotations

import pytest

from orrunfx.core.commands import Engine
from orrunfx.destruction.materials import STRUCTURAL
from orrunfx.scene.scene import Breakable, GasDomain, GasSource


def _scene(plank: str) -> Engine:
    e = Engine()
    e.scene.add(GasDomain(name="air", lo=(-0.6, -0.6, 0.0), hi=(0.6, 0.6, 1.4), voxel_size=0.05,
                          pad=1, max_tiles=64))  # open sides: without a budget most of the time goes to far smoke
    e.scene.add(GasSource(name="match", center=(0, 0, 0.08), size=(0.06, 0.06, 0.06), temperature=900.0, fuel=1.0,
                          density=0.2, end=8))
    e.scene.add(Breakable(name="plank", position=(0, 0, 0.25), half_extents=(0.2, 0.05, 0.02), material=plank,
                          pieces=4, anchored=False))
    e.scene.add(Breakable(name="stone", position=(0.4, 0, 0.1), half_extents=(0.08, 0.08, 0.08), material="stone",
                          pieces=2, anchored=False))
    e.add_joint("hold", "plank", "world", kind="fixed", point=[0, 0, 0.25])
    return e


def test_wood_has_its_real_charring_rate():
    mm_per_min = {k: STRUCTURAL[k].char_rate * 60e3 for k in ("timber", "pine", "oak")}
    assert abs(mm_per_min["pine"] - 0.65) < 1e-6 and abs(mm_per_min["timber"] - 0.65) < 1e-6
    assert abs(mm_per_min["oak"] - 0.5) < 1e-6  # hardwood chars slower (EN 1995-1-2)
    assert STRUCTURAL["stone"].char_rate == 0.0 and STRUCTURAL["steel"].char_rate == 0.0


@pytest.mark.usefixtures("vulkan")
def test_a_pine_plank_catches_from_a_match_and_keeps_burning():
    """The match goes out at frame 8; the plank caught from it burns on (flame keeps coming), the stone beside
    it never lights, and a concrete plank in the same place leaves no flame once the match is out."""
    e = _scene("pine")
    lit_at = None
    for f in range(18):
        e.step(1)
        st = e.sim.solvers["gas"].stats()
        if lit_at is None and st["burning"]["alight"]:
            lit_at = f
    assert lit_at is not None and lit_at < 8, st
    burner = e.sim.solvers["gas"].burner
    assert burner.alight("rigid")[:4].all() and not burner.alight("rigid")[4:].any()  # plank yes, stone no
    # charred at the real rate: about 10 microns in a second, nowhere near through
    t = (18 - lit_at) / e.scene.settings.fps
    assert 0.3 * STRUCTURAL["pine"].char_rate * t < st["burning"]["char_depth"] <= 1.05 * STRUCTURAL["pine"].char_rate * t
    flame_wood = st["flame"]

    e = _scene("concrete")
    for _ in range(18):
        e.step(1)
    flame_none = e.sim.solvers["gas"].stats()["flame"]
    assert flame_wood > 0.01 and flame_wood > 5.0 * flame_none, (flame_wood, flame_none)
