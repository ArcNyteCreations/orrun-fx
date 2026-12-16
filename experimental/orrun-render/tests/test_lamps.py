"""Lamps phase: Blender's point, spot, area and sun lamps, in Cycles' units and conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orrunrender.bench import scenes as S
from orrunrender.look import apply_look, lamp_from_look
from orrunrender.scene import Lamp, Scene

DEV = "cpu"
ALBEDO = 0.5


def test_lamp_round_trip_and_lightgroups(tmp_path):
    s = S.lamps(16, 12)
    s.lamps[0].lightgroup = "key"
    s.save(tmp_path / "l")
    t = Scene.load(tmp_path / "l")
    assert [(la.kind, la.name) for la in t.lamps] == [(la.kind, la.name) for la in s.lamps]
    assert t.lamps[1].size == s.lamps[1].size and t.lamps[4].angle == pytest.approx(s.lamps[4].angle)
    assert "key" in t.light_groups()
    with pytest.raises(ValueError):
        t.add_lamp("sun")  # one sun only
    with pytest.raises(ValueError):
        Lamp("torch")


def test_look_lights_become_lamps():
    li = {"name": "rim", "kind": "spot", "power": 250.0, "color": (1.0, 0.5, 0.25), "position": (1, 2, 3),
          "direction": (0.0, -1.0, -1.0), "size": 0.2, "spot_angle": 30.0, "spot_blend": 0.4}
    la = lamp_from_look(li)
    assert (la.kind, la.power, la.radius, la.name) == ("spot", 250.0, 0.2, "rim")
    assert la.spot_size == pytest.approx(math.radians(30.0))
    np.testing.assert_allclose(la.direction, np.array([0.0, -1.0, -1.0]) / math.sqrt(2), atol=1e-9)
    sun = lamp_from_look({"kind": "sun", "size": 2.0, "direction": (0.3, 0.2, -1.0)})
    assert sun.angle == pytest.approx(math.radians(2.0))
    s = Scene()
    _, notes = apply_look(s, {"lights": [li, {"kind": "area", "size": 0.5}]})
    assert [x.kind for x in s.lamps] == ["spot", "area"] and s.lamps[1].size == (0.5, 0.5)
    assert not any("lamp" in n for n in notes)


