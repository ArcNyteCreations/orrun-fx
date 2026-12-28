# SPDX-License-Identifier: GPL-3.0-or-later
"""FS4 (docs/FIELD_MODELING.md): field parts as colliders. Liquid, smoke and cloth read the part's distance
field (a brick store) with no mesh in between, damage changes the collider on the next frame,
and a mould with a temperature takes heat from liquid touching it."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields.model import FieldError, FieldModel
from orrunfx.scene.scene import (
    FieldCollider,
    LiquidBody,
    Garment,
    GasDomain,
    GasSource,
    Panel,
    Scene,
)
from orrunfx.solvers.field_collider import FieldColliderSolver

SKIN = 0.004  # collision thickness of the parts in these tests [m]


def exact(f: FieldModel, p: np.ndarray) -> np.ndarray:
    """The field's own distances, from the compiled core."""
    from orrunfx.unified.sdf_native import distance

    return distance(f)(np.asarray(p, np.float64).reshape(-1, 3))


# -- liquid -------------------------------------------------------------------------------------------------
def dimpled_slab(e: Engine) -> str:
    """A slab with 200 ball cutters pressed into its top (two Field Arrays: 20 x 10)."""
    e.set_tank([0, 0, 0], [0.6, 0.6, 0.6])
    e.create_node("field_box", "slab", {"size": [0.44, 0.44, 0.06], "center": [0.3, 0.3, 0.1]})
    e.create_node("field_sphere", "ball", {"radius": 0.009, "center": [0.1, 0.1, 0.13]})
    e.create_node("field_array", "row", {"count": 20, "step": [0.021, 0.0, 0.0]})
    e.create_node("field_array", "grid", {"count": 10, "step": [0.0, 0.042, 0.0]})
    e.create_node("field_boolean", "dimples", {"mode": "subtract"})
    e.create_node("field_damage", "part", {})
    e.connect("ball", "field", "row", "field")
    e.connect("row", "field", "grid", "field")
    e.connect("slab", "field", "dimples", "a")
    e.connect("grid", "field", "dimples", "b")
    e.connect("dimples", "field", "part", "field")
    return "part"


def pour(e: Engine, lo=(0.2, 0.2, 0.18), hi=(0.4, 0.4, 0.26), spacing=0.012, **kw):
    e.scene.liquid_bodies.append(LiquidBody("water", lo=lo, hi=hi, cell=spacing, **kw))
    e._invalidate()


@pytest.mark.usefixtures("vulkan")
def test_liquid_lands_on_a_200_cutter_part_without_going_in():
    """The gate: water poured on a part with 200 cutters (no mesh made) settles on it, and no particle is ever
    inside it by more than half the collision skin, by the field's own distance."""
    e = Engine()
    node = dimpled_slab(e)
    out = e.field_collider(node, thickness=SKIN, cell=0.003)
    assert out["name"] == "part_collider"
    pour(e)
    f = e.field(node)
    worst = np.inf
    for k in range(8):
        e.step(2)
        x = e.sim.solvers["liquid"].positions().astype(np.float64)
        worst = min(worst, exact(f, x).min())
        if k == 2:  # landed, and the first of it only now reaching the slab's edges: none can be under it yet
            on = x[(np.abs(x[:, 0] - 0.3) < 0.2) & (np.abs(x[:, 1] - 0.3) < 0.2)]
            assert len(on) > 0.5 * len(x) and on[:, 2].min() > 0.07  # on the slab, not fallen through
    assert worst > -0.5 * SKIN
    assert x.min() > 0 and x[:, :2].max() < 0.6  # what ran off it is in the tank, corners and all
    st = e.get_scene_stats()["field"]
    assert st["parts"] == 1 and st["made_again"] == 0


@pytest.mark.usefixtures("vulkan")
def test_a_hole_cut_mid_shot_lets_liquid_through_on_the_next_frame():
    """A 6 cm bullet hole appears at frame 6 under the water: before it nothing gets below the slab; after it
    the liquid drains through, and the part's store was made again once."""
    e = Engine()
    e.set_tank([0, 0, 0], [0.6, 0.6, 0.6])
    e.create_node("field_box", "slab", {"size": [0.4, 0.4, 0.04], "center": [0.3, 0.3, 0.2]})
    e.create_node("field_damage", "part", {})
    e.connect("slab", "field", "part", "field")
    e.field_shoot("part", [0.3, 0.3, 0.5], [0, 0, -1], calibre=0.06, frame=6)
    e.field_collider("part", thickness=SKIN, cell=0.004)
    pour(e, lo=(0.24, 0.24, 0.23), hi=(0.36, 0.36, 0.3))
    e.step(6)
    below = lambda: int((e.sim.solvers["liquid"].positions()[:, 2] < 0.17).sum())
    assert below() == 0
    e.step(14)
    assert below() > 20
    st = e.get_scene_stats()["field"]
    assert st["made_again"] == 1 and st["version"] == 1


@pytest.mark.usefixtures("vulkan")
def test_hot_liquid_cools_faster_in_a_cold_field_mould():
    """Molten aluminium poured into a field cup at room temperature gives it heat by contact, so it is colder
    after the same time than in a cup with no heat exchange."""
    def run(temperature):
        e = Engine()
        e.set_tank([0, 0, 0], [0.4, 0.4, 0.4])
        e.create_node("field_box", "outer", {"size": [0.16, 0.16, 0.08], "center": [0.2, 0.2, 0.06]})
        e.create_node("field_box", "inner", {"size": [0.12, 0.12, 0.08], "center": [0.2, 0.2, 0.09]})
        e.create_node("field_boolean", "cup", {"mode": "subtract"})
        e.connect("outer", "field", "cup", "a")
        e.connect("inner", "field", "cup", "b")
        e.field_collider("cup", thickness=0.002, cell=0.003, temperature=temperature)
        pour(e, lo=(0.15, 0.15, 0.08), hi=(0.25, 0.25, 0.12), spacing=0.01, material="aluminium",
             temperature=1000.0)
        e.step(12)
        return e.get_scene_stats()["liquid"]["mean_temperature"]

    still, cooled = run(0.0), run(293.15)
    assert cooled < still - 5.0


# -- smoke and cloth ----------------------------------------------------------------------------------------
@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_smoke_stays_out_of_a_field_part_and_is_held_under_it():
    """Rising smoke never fills a field slab's cells, and less of it gets above the slab than with none."""
    def run(with_slab):
        e = Engine()
        e.create_node("field_box", "lid", {"size": [0.6, 0.6, 0.1], "center": [0.0, 0.0, 0.6]})
        if with_slab:
            e.field_collider("lid", thickness=0.0, cell=0.01)
        e.scene.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.2), voxel_size=0.05))
        e.scene.add(GasSource("fire", center=(0.0, 0.0, 0.2), size=(0.12, 0.12, 0.12), temperature=400.0))
        e._invalidate()
        e.step(16)
        c, dens, _ = e.sim.solvers["gas"].preview(threshold=0.01)
        return c, dens, e.field("lid")

    c, dens, f = run(True)
    assert len(c) and exact(f, c).min() > -0.03  # no smoke in a cell whose centre is inside the slab
    above = dens[c[:, 2] > 0.65].sum()
    c0, dens0, _ = run(False)
    assert above < 0.5 * dens0[c0[:, 2] > 0.65].sum()


@pytest.mark.slow
@pytest.mark.usefixtures("vulkan")
def test_cloth_drapes_over_a_field_ball():
    """A sheet dropped on a field ball (cloth reads the field, no mesh) drapes over it: no vertex inside the
    ball by more than half the skin, the middle resting on top. The solver reads
    the ball's bricks inside its contact solve."""
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.12, "center": [0.0, 0.0, 0.3]})
    e.field_collider("ball", thickness=SKIN, cell=0.004)
    e.scene.garments.append(Garment("sheet", [Panel("p", [(-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)],
                                                    position=(0, 0, 0.5), material="cotton")],
                                    resolution=0.03, sew_time=0.0))
    e._invalidate()
    e.step(18)
    cloth = e.sim.solvers["cloth"]
    x = cloth.positions("sheet").astype(np.float64)
    assert exact(e.field("ball"), x).min() > -0.5 * SKIN
    mid = x[np.linalg.norm(x[:, :2], axis=1) < 0.05]
    assert len(mid) and mid[:, 2].min() > 0.42 - 0.01


# -- commands and scenes ------------------------------------------------------------------------------------
def test_command_checks_and_scene_round_trip(tmp_path):
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.1})
    with pytest.raises(CommandError, match="no node"):
        e.field_collider("nope")
    with pytest.raises(CommandError, match="thickness"):
        e.field_collider("ball", thickness=-1.0)
    with pytest.raises(CommandError, match="part"):
        e.field_collider("ball", part="blade")
    with pytest.raises(CommandError, match="too fine"):
        e.field_collider("ball", cell=1e-5)
    e.scene.add(FieldCollider("fine", "ball", cell=1e-5))  # by a file or a script, past the command's own check
    with pytest.raises(FieldError, match="too fine"):
        FieldColliderSolver().build(e.scene)
    e.scene.field_colliders.clear()
    e.field_collider("ball", name="rock", temperature=300.0, position=[0, 0, 1])
    with pytest.raises(CommandError, match="already"):
        e.field_collider("ball", name="rock")
    e.save_scene(str(tmp_path / "s.orrun"))
    back = Scene.load(tmp_path / "s.orrun")
    assert back.field_colliders == [FieldCollider("rock", "ball", temperature=300.0, position=(0.0, 0.0, 1.0))]
    e.undo()
    assert not e.scene.field_colliders
    from orrunfx.core.validate import validate_scene

    e.field_collider("ball", name="rock")
    e.scene.coupling.append({"source": "field", "target": "metal", "mode": "one_way"})
    with pytest.raises(ValueError, match="water, gas and cloth"):
        validate_scene(e.scene)
