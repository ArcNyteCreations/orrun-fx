# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling F3 (docs/FIELD_MODELING.md): real materials on parts, and parts into simulation objects."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields.physical import part_field, to_physical


def _sword(e: Engine, guard_material: str = "oak") -> None:
    """Steel blade and tang; oak grip; a guard. The tang runs through the grip (steel keeps the overlap)."""
    e.create_node(
        "field_box",
        "blade",
        {"size": [0.05, 0.006, 0.7], "center": [0, 0, 0.37], "corner_radius": 0.001},
    )
    e.create_node(
        "field_box", "tang", {"size": [0.02, 0.006, 0.14], "center": [0, 0, -0.06]}
    )
    e.create_node("field_boolean", "steel_parts", {"mode": "union"})
    e.connect("blade", "field", "steel_parts", "a")
    e.connect("tang", "field", "steel_parts", "b")
    e.create_node("field_material", "steel", {"material": "steel"})
    e.connect("steel_parts", "field", "steel", "field")
    e.create_node(
        "field_capsule",
        "grip_shape",
        {"length": 0.14, "radius": 0.018, "center": [0, 0, -0.07]},
    )
    e.create_node("field_material", "grip", {"material": "oak"})
    e.connect("grip_shape", "field", "grip", "field")
    e.create_node(
        "field_box",
        "guard_shape",
        {"size": [0.16, 0.03, 0.02], "center": [0, 0, 0.01], "corner_radius": 0.004},
    )
    e.create_node(
        "field_material", "guard", {"material": guard_material, "grain": [1, 0, 0]}
    )
    e.connect("guard_shape", "field", "guard", "field")
    e.create_node("field_boolean", "sword", {"mode": "union"})
    for k in ("steel", "grip", "guard"):
        e.connect(k, "field", "sword", "a" if k == "steel" else "b")


def _field(e: Engine, node: str):
    return G.Graph(e.scene.graph).evaluate(node)["field"]


def test_material_tags_ride_on_every_face():
    e = Engine()
    _sword(e)
    e.create_node("field_to_mesh", "m", {"resolution": 200})
    e.connect("sword", "field", "m", "field")
    g = e.geometry("m")
    part = np.asarray(g.attribs["prim"]["part"])
    mat = np.asarray(g.attribs["prim"]["material"])
    shape = np.asarray(g.attribs["prim"]["shape"])
    assert set(part) == {"steel", "grip", "guard"}
    assert set(mat[part == "steel"]) == {"steel"} and set(mat[part == "grip"]) == {
        "oak"
    }
    assert set(shape[part == "steel"]) <= {"blade", "tang"}


def test_inner_material_wins_and_untagged_faces_stay_blank():
    e = Engine()
    e.create_node("field_sphere", "a", {"radius": 0.2})
    e.create_node("field_material", "inner", {"material": "glass"})
    e.connect("a", "field", "inner", "field")
    e.create_node("field_box", "b", {"size": [0.3, 0.3, 0.3], "center": [0.3, 0, 0]})
    e.create_node("field_boolean", "u", {"mode": "union"})
    e.connect("inner", "field", "u", "a")
    e.connect("b", "field", "u", "b")
    e.create_node("field_material", "outer", {"material": "steel"})
    e.connect("u", "field", "outer", "field")
    f = _field(e, "outer")
    assert dict(zip(f.shapes(), f.shape_parts(), strict=True)) == {
        "a": "inner",
        "b": "outer",
    }
    e2 = Engine()
    e2.create_node("field_sphere", "a", {})
    e2.create_node("field_box", "b", {"center": [0.5, 0, 0]})
    e2.create_node("field_material", "m", {"material": "oak"})
    e2.connect("a", "field", "m", "field")
    e2.create_node("field_boolean", "u", {"mode": "union"})
    e2.connect("m", "field", "u", "a")
    e2.connect("b", "field", "u", "b")
    assert _field(e2, "u").shape_parts() == ["a", ""] or set(
        _field(e2, "u").shape_parts()
    ) == {"m", ""}


def test_stiffer_part_keeps_the_overlap():
    e = Engine()
    _sword(e)
    f = _field(e, "sword")
    grip = part_field(f, "grip")
    tang_point = np.array([[0.0, 0.0, -0.08]])  # inside the tang and the grip shape
    assert grip.distance(tang_point)[0] > 0  # carved out of the oak
    assert part_field(f, "steel").distance(tang_point)[0] < 0


def test_sword_becomes_breakables_joined_where_they_touch():
    e = Engine()
    _sword(e)
    pm = to_physical(_field(e, "sword"), resolution=256, pieces=12)
    by = {b.name: b for b in pm.breakables}
    assert set(by) == {"grip", "guard"}
    assert by["grip"].pieces == 12
    assert abs(by["grip"].grain[2]) > 0.99  # auto grain: the grip's long axis
    assert np.allclose(np.abs(by["guard"].grain), [1, 0, 0], atol=1e-6)
    assert {frozenset((j.a, j.b)) for j in pm.joints} == {frozenset(("grip", "guard"))}
    # the thin steel blade and tang bend: a shell on their mid-surface, held where they meet the wood
    (sheet,) = pm.metal_sheets
    assert sheet.name == "steel" and sheet.shape == "mesh" and sheet.material == "steel"
    assert sheet.thickness == pytest.approx(0.006, rel=0.1)
    P = np.asarray(sheet.points) + np.asarray(sheet.position)
    assert np.abs(P[:, 1]).max() < 1e-3  # on the middle plane of the 6 mm blade
    assert P[:, 2].max() == pytest.approx(0.72, abs=0.025)  # grid rows about 17 mm apart
    assert P[:, 2].min() == pytest.approx(-0.13, abs=0.025)
    held = P[list(sheet.weld_points)]
    assert len(held) and held[:, 2].max() < 0.05  # only the tang and the guard's slot hold it
    # mass is right: oak grip volume minus the tang slot
    m = by["grip"]
    V, T = np.asarray(m.points), np.asarray(m.triangles)
    vol = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6
    full = np.pi * 0.018**2 * 0.14 + 4 / 3 * np.pi * 0.018**3
    assert vol < full - 0.9 * 0.02 * 0.006 * 0.12


def test_field_to_physical_command_adds_parts_and_joints():
    e = Engine()
    _sword(e)
    out = e.field_to_physical("sword", prefix="sw_", resolution=200, pieces=8)
    names = {p["name"] for p in out["parts"]} | {m["name"] for m in out["sheets"]}
    assert names == {"sw_steel", "sw_grip", "sw_guard"}
    assert names <= set(e.scene.object_names())
    assert {j.name for j in e.scene.joints} == set(out["joints"])
    with pytest.raises(CommandError, match="already in the scene"):
        e.field_to_physical("sword", prefix="sw_", resolution=200)
    e.undo()
    assert not names & set(e.scene.object_names())


def test_a_plain_shape_becomes_one_solid_and_is_hidden_itself():
    e = Engine()
    made = e.add_shape("field_sphere", "Ball", {"radius": 0.3, "center": [0.0, 0.0, 2.0]})
    out = e.field_to_physical(made["node"])
    assert [p["material"] for p in out["parts"]] == ["steel"]
    assert out["parts"][0]["name"] in e.scene.object_names()
    ball = next(o for o in e.list_objects()["objects"] if o["id"] == made["id"])
    assert (ball["view"], ball["render"]) == (False, False)
    e.undo()
    assert not e.scene.object_names() and next(o for o in e.list_objects()["objects"] if o["id"] == made["id"])["view"]


def test_shell_parts_become_sheets_and_non_metal_shells_are_skipped():
    e = Engine()
    e.create_node("field_box", "plate", {"size": [0.5, 0.5, 0.004]})
    e.create_node(
        "field_material", "skin", {"material": "aluminium", "form": "shell", "thickness": 0.003}
    )
    e.connect("plate", "field", "skin", "field")
    out = e.field_to_physical("skin")
    assert out["parts"] == [] and [m["name"] for m in out["sheets"]] == ["skin_skin"]
    assert out["sheets"][0]["thickness"] == 0.003  # a shell's own thickness wins
    e.create_node("field_box", "pane", {"size": [0.5, 0.5, 0.004], "center": [2, 0, 0]})
    e.create_node(
        "field_material", "glass_skin", {"material": "glass", "form": "shell", "thickness": 0.004}
    )
    e.connect("pane", "field", "glass_skin", "field")
    out = e.field_to_physical("glass_skin")
    assert out["skipped"] == ["glass_skin_glass_skin"]


def test_parts_under_a_transform_are_meshed_where_they_sit():
    e = Engine()
    _sword(e)
    e.create_node("field_transform", "lifted", {"translate": [0, 0, 1.0]})
    e.connect("sword", "field", "lifted", "field")
    pm = to_physical(_field(e, "lifted"), resolution=160, pieces=4)
    grip = next(b for b in pm.breakables if b.name == "grip")
    assert grip.position[2] == pytest.approx(1 - 0.07, abs=0.01)


def test_default_names_do_not_clash_with_the_material_nodes():
    e = Engine()
    e.create_node("field_box", "post_shape", {"size": [0.08, 0.08, 0.4]})
    e.create_node("field_material", "post", {"material": "oak"})
    e.connect("post_shape", "field", "post", "field")
    out = e.field_to_physical("post", resolution=48, pieces=4)
    assert [p["name"] for p in out["parts"]] == ["post_post"]
