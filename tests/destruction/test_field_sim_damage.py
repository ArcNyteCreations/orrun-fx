# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulations leave lasting damage on field parts: dents, bullet holes, scorch (docs/FIELD_MODELING.md, FS1b)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields.sim_damage import DENT_SHAPE, dent_size

pytest.importorskip("orrunfx.fields.core")


def _part(e: Engine, material: str, size, center) -> None:
    e.create_node("field_box", "slab", {"size": list(size), "center": list(center)})
    e.create_node("field_material", "part", {"material": material})
    e.connect("slab", "field", "part", "field")
    e.create_node("field_damage", "dmg", {})
    e.connect("part", "field", "dmg", "field")
    e.field_to_physical("dmg", resolution=48, pieces=1)


def _edits(e: Engine) -> list[dict]:
    return json.loads(e.get_node("dmg")["params"]["edits"])


def test_a_dent_holds_the_energy_it_took_at_the_metals_flow_stress():
    R, d = dent_size(50.0, 2.5e8, reach=1.0)
    assert abs(np.pi * R * R * d / 3.0 - 50.0 / 2.5e8) < 1e-12 and abs(d / R - DENT_SHAPE) < 1e-12
    R2, d2 = dent_size(50.0, 2.5e8, reach=0.5 * R)  # a narrow hammer: a deeper, narrower dent of the same volume
    assert R2 == 0.5 * R and d2 > d


@pytest.mark.usefixtures("vulkan")
def test_a_hammer_blow_dents_a_steel_block_where_it_landed():
    e = Engine()
    _part(e, "steel", (0.4, 0.4, 0.15), (0, 0, 0.075))
    e.create_object("rigid_box", "hammer", position=[0.05, 0, 0.3], half_extents=[0.03, 0.03, 0.03], density=7800.0,
                    velocity=[0, 0, -12.0])
    before = _edits(e)
    peek = e.field_damage_from_sim("dmg", seconds=0.5, write=False)
    assert peek["dents"] >= 1 and _edits(e) == before  # only a report
    out = e.field_damage_from_sim("dmg", seconds=0.5)
    assert out["parts"] == ["part"] and out["dents"] >= 1 and out["holes"] == 0
    dent = next(x for x in _edits(e) if x["kind"] == "dent")
    assert abs(dent["at"][0] - 0.05) < 0.04 and abs(dent["at"][2] - 0.15) < 0.005  # on the top, under the hammer
    assert dent["direction"][2] < -0.9 and 1e-4 < dent["depth"] <= 0.5 * dent["radius"]
    from orrunfx.core import nodegraph as G

    f = G.Graph(e.scene.graph).evaluate("dmg", frame=1e6)["field"]
    assert f.distance(np.array([[dent["at"][0], dent["at"][1], 0.15 - 0.5 * dent["depth"]]]))[0] > 0  # pushed in


@pytest.mark.usefixtures("vulkan")
def test_a_fast_slug_goes_through_a_pine_board():
    """A 44 g slug at 95 m/s carries 199 J; shearing a 10 mm plug out of 15 mm pine takes about 127 J."""
    e = Engine()
    _part(e, "pine", (0.3, 0.3, 0.015), (0, 0, 0.2))
    e.add_joint("hold", "dmg_part", "world", kind="fixed", point=[0, 0, 0.2])
    e.create_object("rigid_box", "slug", position=[0.02, 0.01, 0.5], half_extents=[0.005, 0.005, 0.02],
                    density=11000.0, velocity=[0, 0, -95.0])
    out = e.field_damage_from_sim("dmg", seconds=0.2)
    assert out["holes"] == 1, out
    hole = next(x for x in _edits(e) if x["kind"] == "cut")
    a, b = np.array(hole["points"])
    assert hole["tool"] == "bullet" and abs(hole["radius"] - 0.005) < 1e-6
    assert a[2] > 0.2075 and b[2] < 0.1925 and np.allclose(a[:2], [0.02, 0.01], atol=2e-3)  # straight through


@pytest.mark.usefixtures("vulkan")
def test_wood_that_burned_is_scorched_from_the_frame_it_lit():
    from orrunfx.scene.scene import GasDomain, GasSource

    e = Engine()
    _part(e, "pine", (0.4, 0.1, 0.04), (0, 0, 0.25))
    e.add_joint("hold", "dmg_part", "world", kind="fixed", point=[0, 0, 0.25])
    e.scene.add(GasDomain(name="air", lo=(-0.6, -0.6, 0.0), hi=(0.6, 0.6, 1.4), voxel_size=0.05))
    e.scene.add(GasSource(name="match", center=(0, 0, 0.08), size=(0.06, 0.06, 0.06), temperature=900.0, fuel=1.0,
                          density=0.2, end=8))
    out = e.field_damage_from_sim("dmg", seconds=0.5)
    assert out["scorch"] >= 1, out
    marks = [x for x in _edits(e) if x["kind"] == "scorch"]
    assert all(x["frame"] < 10 and 0 < x["strength"] <= 1 for x in marks)
    assert all(abs(x["at"][2] - 0.25) < 0.05 for x in marks)  # on the plank


def test_without_simulated_parts_it_says_what_to_do():
    e = Engine()
    e.create_node("field_box", "slab", {"size": [0.4, 0.4, 0.15]})
    e.create_node("field_material", "part", {"material": "steel"})
    e.connect("slab", "field", "part", "field")
    e.create_node("field_damage", "dmg", {})
    e.connect("part", "field", "dmg", "field")
    with pytest.raises(CommandError, match="field_to_physical"):
        e.field_damage_from_sim("dmg")


def test_a_piece_that_breaks_again_leaves_damage_of_its_parts_only(vulkan):
    """The bake follows a cut piece into its parts: nothing is left standing where it was for others to hit."""
    from orrunfx.fields.sim_damage import damage_from_sim
    from orrunfx.scene.scene import Breakable, RigidBox, Scene

    s = Scene()
    s.settings.gravity = (0.0, 0.0, 0.0)
    s.breakables.append(Breakable("slab", (0, 0, 1), (0.4, 0.05, 0.3), pieces=1, breaks=1, anchored=False, seed=3))
    s.rigid_boxes.append(RigidBox("ball", (0.02, -0.3, 1.02), (0.06,) * 3, density=7000.0, velocity=(0.0, 20.0, 0.0)))
    seen = {}
    import orrunfx.destruction.sound as sound

    real = sound.bake

    def bake(*a, **k):
        seen["objects"] = (out := real(*a, **k)).objects
        return out

    with pytest.MonkeyPatch.context() as m:
        m.setattr(sound, "bake", bake)
        damage_from_sim(s, {"slab": "part"}, 0.2)
    names = [o.name for o in seen["objects"] if o.name.startswith("slab/")]
    assert len(names) >= 2 and "slab/0" not in names
