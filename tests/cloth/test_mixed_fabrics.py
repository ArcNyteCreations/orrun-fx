# SPDX-License-Identifier: GPL-3.0-or-later
"""A garment that mixes fabrics: each panel behaves as its own fabric, on ZOZO as on VBD."""

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.cloth import materials as M
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene
from orrunfx.solvers import cloth_zozo as Z

STRIP = [(0, 0), (0.15, 0), (0.15, 0.05), (0, 0.05)]


def _fabrics(monkeypatch):
    lea = M.SHEETS["leather"]
    monkeypatch.setitem(M.SHEETS, "stiff", replace(lea, name="stiff", bend=lea.bend * 10))
    den = M.SHEETS["denim"]
    monkeypatch.setitem(M.SHEETS, "soft", replace(den, name="soft", bend=den.bend * 3, bend_weft_scale=1.5))


def tips(strips: list[tuple[str, str, float]]) -> dict[str, float]:
    """Mean tip height from 2 s to 3 s of level-clamped 15 cm strips, all panels of one garment."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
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
            x = c._x[o["start"] : o["start"] + o["count"]]
            for n, ids in lo.items():
                acc[n].append(float(x[ids, 2].mean()))
        return {n: float(np.mean(v)) for n, v in acc.items()}
    finally:
        sim.close()


@pytest.mark.zozo
@pytest.mark.slow
def test_each_panel_of_a_mixed_garment_hangs_as_its_own_fabric(monkeypatch):
    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    _fabrics(monkeypatch)
    alone_stiff = tips([("a", "stiff", 0.0)])["a"]
    alone_soft = tips([("b", "soft", 0.0)])["b"]
    mixed = tips([("a", "stiff", 0.0), ("b", "soft", 0.2)])
    assert alone_stiff > alone_soft + 0.005  # the two fabrics hang clearly differently
    assert mixed["a"] == pytest.approx(alone_stiff, abs=1e-3)
    assert mixed["b"] == pytest.approx(alone_soft, abs=1e-3)


def test_mixed_fabrics_are_mapped_per_panel(monkeypatch):
    """The parameter map: each differing parameter spans its panels' values exactly."""
    _fabrics(monkeypatch)

    class Obj:
        def __init__(self):
            self.base, self.maps = {}, {}
            self.param = self

        def set(self, k, v):
            self.base[k] = v
            return self

        def set_param_spatial(self, k, w, target):
            self.maps[k] = (np.asarray(w), target)

    o = Obj()
    masks = [np.array([True, True, False, False, False]), np.array([False, False, True, True, True])]
    fab = [M.sheet("stiff"), M.sheet("soft")]
    Z.ZozoClothSolver._sheet_params(Z.ZozoClothSolver, o, fab[0], 0.01, list(zip(fab, masks, strict=True)))
    for key in ("density", "young-mod", "bend", "bend-weft", "friction"):
        want = [Z.ZozoClothSolver._sheet_values(f)[key] for f in fab]
        if want[0] == want[1]:
            assert key not in o.maps
            continue
        w, target = o.maps[key]
        got = o.base[key] + (target - o.base[key]) * w
        assert np.allclose(got[masks[0]], want[0]) and np.allclose(got[masks[1]], want[1]), key
    assert "bend-buckle-ratio" not in o.base  # no buckling anywhere: ZOZO's defaults stand
