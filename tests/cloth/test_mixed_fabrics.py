# SPDX-License-Identifier: GPL-3.0-or-later
"""A garment that mixes fabrics: each panel behaves as its own fabric."""

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.cloth import materials as M
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene

STRIP = [(0, 0), (0.15, 0), (0.15, 0.05), (0, 0.05)]


def _fabrics(monkeypatch):
    lea = M.SHEETS["leather"]
    monkeypatch.setitem(M.SHEETS, "stiff", replace(lea, name="stiff", bend=lea.bend * 10))
    den = M.SHEETS["denim"]
    monkeypatch.setitem(M.SHEETS, "soft", replace(den, name="soft", bend=den.bend * 3, bend_weft_scale=1.5))


def tips(strips: list[tuple[str, str, float]]) -> dict[str, float]:
    """Mean tip height from 2 s to 3 s of level-clamped 15 cm strips, all panels of one garment."""
    s = Scene()
    s.settings.cloth_backend = "unified"
    panels = [Panel(n, STRIP, position=(0, y, 1.0), material=mat) for n, mat, y in strips]
    s.garments.append(Garment("g", panels, [], resolution=0.01))
    for n, _, _ in strips:
        for where in ("3", "0:1", "0:2", "2:-2", "2:-3"):  # clamped: two rows held
            s.attachments.append(Attachment("g", f"{n}:{where}", "world"))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        o = c.objects["g"]
        lo = {}
        for n, _, _ in strips:
            a, b = o["panel_ranges"][n]
            lo[n] = np.arange(a, b)[o["rest_uv"][a:b, 0] > 0.149]
        sim.step(48)
        acc = {n: [] for n in lo}
        for _ in range(12):
            sim.step(2)
            x = c.positions("g")
            for n, ids in lo.items():
                acc[n].append(float(x[ids, 2].mean()))
        return {n: float(np.mean(v)) for n, v in acc.items()}
    finally:
        sim.close()


def test_each_panel_of_a_mixed_garment_hangs_as_its_own_fabric(vulkan, monkeypatch):
    _fabrics(monkeypatch)
    alone_stiff = tips([("a", "stiff", 0.0)])["a"]
    alone_soft = tips([("b", "soft", 0.0)])["b"]
    mixed = tips([("a", "stiff", 0.0), ("b", "soft", 0.2)])
    assert alone_stiff > alone_soft + 0.005  # the two fabrics hang clearly differently
    assert mixed["a"] == pytest.approx(alone_stiff, abs=1e-3)
    assert mixed["b"] == pytest.approx(alone_soft, abs=1e-3)
