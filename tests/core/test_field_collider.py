# SPDX-License-Identifier: GPL-3.0-or-later
"""FS4 (docs/FIELD_MODELING.md): field parts as colliders. Liquid, smoke and cloth read the part's distance
field (a sparse volume on the device) with no mesh in between, damage changes the collider on the next frame,
and a mould with a temperature takes heat from liquid touching it."""

import time

import numpy as np
import pytest
import warp as wp

pytest.importorskip("splatchar.model.gpu")

from orrunfx_testing import check_speed

from orrunfx.core.commands import CommandError, Engine
from orrunfx.coupling.interfaces import MeshColliders
from orrunfx.fields.collider import FieldVolume, changed_boxes
from orrunfx.fields.model import FieldModel
from orrunfx.scene.scene import (
    FieldCollider,
    FluidBlock,
    Garment,
    GasDomain,
    GasSource,
    Panel,
    Scene,
)

wp.config.quiet = True
SKIN = 0.004  # collision thickness of the parts in these tests [m]


def exact(f: FieldModel, p: np.ndarray) -> np.ndarray:
    """The field's own distances: the compiled recipe (no culling), or the CPU recipe a few points at a time for
    kinds the program lacks (damage)."""
    from splatchar.model.gpu import GpuField

    p = np.asarray(p, np.float64).reshape(-1, 3)
    try:
        return GpuField(f.recipe(), "cpu").distance(p)
    except NotImplementedError:
        return np.concatenate([f.distance(p[i : i + 16]) for i in range(0, len(p), 16)])


def holed_plate(n: int = 200) -> FieldModel:
    nodes = {"plate": {"kind": "box", "size": [0.6, 0.4, 0.03]}}
    rng = np.random.default_rng(1)
    for i in range(n):
        x, y = rng.uniform(-0.28, 0.28), rng.uniform(-0.18, 0.18)
        nodes[f"c{i}"] = {"kind": "cylinder", "radius": 0.008, "height": 0.1,
                          "transform": {"translate": [float(x), float(y), 0.0]}}
    nodes["cut"] = {"kind": "union", "children": [f"c{i}" for i in range(n)]}
    nodes["root"] = {"kind": "subtract", "children": ["plate", "cut"]}
    return FieldModel(nodes, "root")


# -- the volume ---------------------------------------------------------------------------------------------
def test_volume_holds_the_field_near_its_surface():
    """A 200-cutter part sampled at 4 mm: within the band the volume reads the field's own distance to a quarter
    of a cell at 98% of points and within one cell everywhere (trilinear between exact samples rounds the sharp
    hole rims), never on the wrong side; far away it reads clear."""
    f = holed_plate()
    v = FieldVolume(f, "cpu", cell=0.004)
    p = np.random.default_rng(2).uniform([-0.32, -0.22, -0.04], [0.32, 0.22, 0.04], (6000, 3))
    d, de = v.distance(p), exact(f, p)
    near = np.abs(de) < 0.8 * v.band
    assert near.sum() > 500
    err = np.abs(d - de)[near]
    assert np.percentile(err, 98) < 0.25 * v.cell and err.max() < v.cell
    sure = np.abs(de) > v.cell  # trilinear blur only flips signs within a cell of the surface
    assert np.all(np.sign(d[sure]) == np.sign(de[sure]))
    assert np.all(v.distance([[2.0, 0.0, 0.0], [0.0, 0.0, 0.5]]) == pytest.approx(v.band))
    assert v.bytes() < 64e6


def test_new_damage_refills_only_the_tiles_round_it():
    """A bullet hole added to the field refills the few tiles round it (not the whole part), and the volume is
    then the same as one sampled from scratch (to 5% of a cell: the untouched tiles were sampled by the GPU
    program, a fresh sample of a damaged part by the CPU recipe)."""
    f = holed_plate(20)
    v = FieldVolume(f, "cpu", cell=0.004)
    nodes = f.nodes
    nodes["hit"] = {"kind": "damage", "child": "root", "cuts": [[0.05, 0.05, 0.1, 0.05, 0.05, -0.1, 0.02]]}
    g = FieldModel(nodes, "hit")
    assert changed_boxes(f, g, 0.0) is not None
    assert v.update(g) == "local" and v.refilled_tiles < 0.1 * len(v.tiles)
    fresh = FieldVolume(g, "cpu", cell=0.004)
    p = np.random.default_rng(3).uniform([-0.05, -0.05, -0.03], [0.15, 0.15, 0.03], (3000, 3))
    assert np.abs(v.distance(p) - fresh.distance(p)).max() < 0.05 * v.cell
    assert v.distance([[0.05, 0.05, 0.0]])[0] > 0.01  # the hole is open
    assert v.update(f) == "local" and v.distance([[0.05, 0.05, 0.0]])[0] < 0  # and closes when undone
    nodes["plate"]["size"] = [0.6, 0.4, 0.04]
    assert v.update(FieldModel(nodes, "root")) == "full"  # any other change samples the part again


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
    e.scene.fluids.append(FluidBlock("water", lo, hi, spacing=spacing, **kw))
    e._invalidate()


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
    for _ in range(8):
        e.step(2)
        x = e.sim.solvers["fluid"].positions().astype(np.float64)
        worst = min(worst, exact(f, x).min())
    assert worst > -0.5 * SKIN
    on = x[(np.abs(x[:, 0] - 0.3) < 0.2) & (np.abs(x[:, 1] - 0.3) < 0.2)]
    assert len(on) > 0.5 * len(x) and on[:, 2].min() > 0.07  # resting on the slab, not fallen through
    st = e.get_scene_stats()["field"]
    assert st["parts"] == 1 and st["refills"]["full"] == 0


@pytest.mark.serial
def test_field_collider_is_as_fast_as_the_mesh_it_replaces():
    """Per fluid step, the field collider costs no more than the same part as a triangle-mesh collider."""
    from orrunfx.fields.mesh import mesh_field, split_quads

    e = Engine()
    node = dimpled_slab(e)
    e.field_collider(node, thickness=SKIN, cell=0.003)
    pour(e, spacing=0.01)
    e.step(12)  # resting on the part: every particle near its surface
    sph = e.sim.solvers["fluid"]
    fields = dict(sph._fields)
    f = e.field(node)
    lo, hi = f.bounds()
    V, Q, _ = mesh_field(f.distance, f.gradient, lo, hi, 160, lipschitz=f.lipschitz())
    T = split_quads(Q, V, f.distance)
    mesh = wp.Mesh(wp.array(np.asarray(V, np.float32), dtype=wp.vec3, device=sph.device),
                   wp.array(np.asarray(T, np.int32).ravel(), dtype=wp.int32, device=sph.device),
                   wp.zeros(len(V), dtype=wp.vec3, device=sph.device))

    def per_step(meshes, fields_):
        sph._meshes, sph._fields = meshes, fields_
        sph.step(1e-4)  # warm-up
        wp.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            sph.step(1e-4)
        wp.synchronize()
        return (time.perf_counter() - t) / 20

    base = per_step({}, {})
    with_mesh = per_step({"m": MeshColliders(mesh, SKIN)}, {}) - base
    with_field = per_step({}, fields) - base
    check_speed(with_field <= 1.1 * with_mesh + 2e-5,
                f"field collider {with_field * 1e3:.3f} ms per step vs mesh {with_mesh * 1e3:.3f} ms")


def test_a_hole_cut_mid_shot_lets_liquid_through_on_the_next_frame():
    """A 6 cm bullet hole appears at frame 6 under the water: before it nothing gets below the slab; after it
    the liquid drains through, and only the tiles round the hole were refilled."""
    e = Engine()
    e.set_tank([0, 0, 0], [0.6, 0.6, 0.6])
    e.create_node("field_box", "slab", {"size": [0.4, 0.4, 0.04], "center": [0.3, 0.3, 0.2]})
    e.create_node("field_damage", "part", {})
    e.connect("slab", "field", "part", "field")
    e.field_shoot("part", [0.3, 0.3, 0.5], [0, 0, -1], calibre=0.06, frame=6)
    e.field_collider("part", thickness=SKIN, cell=0.004)
    pour(e, lo=(0.24, 0.24, 0.23), hi=(0.36, 0.36, 0.3))
    e.step(6)
    below = lambda: int((e.sim.solvers["fluid"].positions()[:, 2] < 0.17).sum())
    assert below() == 0
    e.step(14)
    assert below() > 20
    st = e.get_scene_stats()["field"]
    assert st["refills"]["local"] == 1 and st["refills"]["full"] == 0 and st["version"] == 1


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
        return e.get_scene_stats()["fluid"]["mean_temperature"]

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
@pytest.mark.parametrize("backend", ["vbd", "unified"])
def test_cloth_drapes_over_a_field_ball(backend):
    """A sheet dropped on a field ball (cloth reads the field, no mesh) drapes over it: no vertex inside the
    ball by more than half the skin, the middle resting on top. VBD pushes points out after each substep; the
    unified solver reads the ball's bricks inside its contact solve."""
    from orrunfx.solvers import cloth_unified

    if backend == "unified" and not cloth_unified.available()[0]:
        pytest.skip(cloth_unified.available()[1])
    e = Engine()
    e.scene.settings.cloth_unified = backend == "unified"
    e.create_node("field_sphere", "ball", {"radius": 0.12, "center": [0.0, 0.0, 0.3]})
    e.field_collider("ball", thickness=SKIN, cell=0.004)
    e.scene.garments.append(Garment("sheet", [Panel("p", [(-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)],
                                                    position=(0, 0, 0.5), material="cotton")],
                                    resolution=0.03, sew_time=0.0))
    e._invalidate()
    e.step(18)
    cloth = e.sim.solvers["cloth"]
    assert cloth.backend == backend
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
    with pytest.raises(ValueError, match="fluid, gas and cloth"):
        validate_scene(e.scene)
