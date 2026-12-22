# SPDX-License-Identifier: GPL-3.0-or-later
"""Welds (docs/plans/modeling-build.md acceptance 8, data docs/WELDING.md): fillet throat 0.707 x leg, convexity
within AWS D1.1, ripple pitch, spot weld nugget 5 t, heat tint order."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.fields import weld as WD

LEG = 0.006


def _tee(e: Engine, **bead):
    e.create_node("field_box", "floor", {"size": [0.2, 0.1, 0.01]})
    e.create_node("field_box", "wall", {"size": [0.01, 0.1, 0.1], "center": [0.0, 0.0, 0.055]})
    e.create_node("field_weld_bead", "w", {"leg": LEG, "near": [0.02, 0.0, 0.02], "spatter": 0, "join": False,
                                           **bead})  # fmt: skip
    e.connect("floor", "field", "w", "a")
    e.connect("wall", "field", "w", "b")
    return e.field("w")


def _throat(f, y: float) -> float:
    """Distance from the root (0.005, y, 0.005) along the bisector to the weld's face."""
    root = np.array([0.005, y, 0.005])
    n = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    t = np.linspace(0.0, 2 * LEG, 4001)
    d = f.distance(root + t[:, None] * n)
    k = int(np.flatnonzero(d > 0)[0])
    return float(t[k - 1] + (t[k] - t[k - 1]) * (-d[k - 1]) / (d[k] - d[k - 1]))


def test_seam_is_found_on_the_fields():
    e = Engine()
    _tee(e)
    seam = np.asarray(e.field("w").recipe().nodes["w:bead"]["seam"])
    assert np.abs(seam[:, 0] - 0.005).max() < 2e-4 and np.abs(seam[:, 2] - 0.005).max() < 2e-4
    assert seam[:, 1].min() < -0.045 and seam[:, 1].max() > 0.045


def test_flat_fillet_throat_is_0707_leg():
    e = Engine()
    f = _tee(e, convexity=0.0, pitch=0.001, ripple=0.0, crater=0.0)
    for y in (-0.01, 0.0, 0.02):
        assert _throat(f, y) == pytest.approx(0.707 * LEG, rel=0.05)


def test_preset_crown_is_within_aws_d11():
    e = Engine()
    f = _tee(e, pitch=0.001, ripple=0.0)
    crown = _throat(f, 0.0) - 0.707 * LEG
    assert 0 < crown <= WD.aws_convexity_limit(LEG * np.sqrt(2))
    assert crown == pytest.approx(WD.PRESETS["mig"]["convexity_share"] * LEG, rel=0.15)


@pytest.mark.parametrize("process", sorted(WD.PRESETS))
def test_ripple_pitch_matches_the_preset(process):
    e = Engine()
    f = _tee(e, process=process, convexity=0.0, crater=0.0)
    ys = np.linspace(-0.03, 0.03, 1200)
    h = np.array([_throat(f, y) for y in ys[::4]])
    ysub = ys[::4]
    spec = np.abs(np.fft.rfft(h - h.mean()))
    freq = np.fft.rfftfreq(len(h), ysub[1] - ysub[0])
    pitch = 1.0 / freq[1 + np.argmax(spec[1:])]
    assert pitch == pytest.approx(WD.PRESETS[process]["pitch"], rel=0.10)


def test_weld_keeps_a_distance_bound():
    from orrunfx.fields.filters import measure

    e = Engine()
    f = _tee(e)
    assert measure(f, cell=0.0015)["lipschitz_excess"] <= 0.05


def test_spatter_lands_on_the_parts():
    e = Engine()
    e.create_node("field_box", "floor", {"size": [0.2, 0.1, 0.01]})
    e.create_node("field_box", "wall", {"size": [0.01, 0.1, 0.1], "center": [0.0, 0.0, 0.055]})
    e.create_node("field_weld_bead", "w", {"leg": LEG, "near": [0.02, 0.0, 0.02], "process": "stick"})
    e.connect("floor", "field", "w", "a")
    e.connect("wall", "field", "w", "b")
    nodes = e.field("w").recipe().nodes
    inst = np.asarray(nodes["w:spatter"]["instances"])
    assert len(inst) == WD.PRESETS["stick"]["spatter"]
    r = inst[:, 3]
    wire = WD.PRESETS["stick"]["wire"]
    assert r.min() >= 0.75 * wire - 1e-9 and r.max() <= 1.5 * wire + 1e-9
    union = e.field("floor").recipe()
    on = np.minimum(union.distance(inst[:, :3]), e.field("wall").recipe().distance(inst[:, :3]))
    assert np.abs(on).max() < 1e-4


def test_spot_weld_dimple_is_5t_wide():
    e = Engine()
    e.create_node("field_box", "sheet", {"size": [0.1, 0.1, 0.002]})
    e.create_node("field_spot_weld", "s", {"points": json.dumps([[0.0, 0.0, 0.01]]), "thickness": 0.001})
    e.connect("sheet", "field", "s", "field")
    f = e.field("s")
    x = np.linspace(-0.006, 0.006, 2401)
    P = np.stack([x, np.zeros_like(x), np.full_like(x, 0.001 - 1e-7)], 1)  # just under the top face
    dimpled = f.distance(P) > 0
    width = x[dimpled].max() - x[dimpled].min()
    cell = 0.1 / 128
    assert width == pytest.approx(5 * 0.001, abs=cell)
    depth = 0.001 - np.linspace(0.0, 0.001, 1001)[np.argmax(f.distance(np.stack([np.zeros(1001), np.zeros(1001),
                                                                                 np.linspace(0, 0.001, 1001)], 1)) > 0)]  # fmt: skip
    assert depth == pytest.approx(0.1 * 0.001, abs=2e-6)


def test_heat_tint_steps_through_the_bssa_order():
    temps = [t for t, _, _ in WD.HEAT_TINT]
    assert temps == sorted(temps) and [n for _, n, _ in WD.HEAT_TINT] == ["light yellow", "brown", "magenta", "blue",
                                                                          "dark blue"]  # fmt: skip
    layers = WD.heat_tint_layers("floor.+z|wall.+x", 0.02)
    widths = [ly["masks"][0]["params"]["width"] for ly in layers]
    assert widths == sorted(widths, reverse=True)  # coolest widest, painted first; hottest nearest the seam on top
    e = Engine()
    e.create_node("field_box", "floor", {"size": [0.2, 0.1, 0.01]})
    out = e.weld_heat_tint("floor", "floor.+z", 0.02)
    assert out
    names = [ly["name"] for ly in e.paint_layers("floor")["layers"]]
    assert [n for n in names if n.startswith("heat tint")] == [ly["name"] for ly in layers]
