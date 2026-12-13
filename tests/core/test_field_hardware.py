# SPDX-License-Identifier: GPL-3.0-or-later
"""Field to Hardware: a modeled piece as cloth hardware (docs/FIELD_MODELING.md, F3d)."""

from __future__ import annotations

import numpy as np
import pytest
from test_field_f3 import _sword

from orrunfx.core.commands import CommandError, Engine


def _plate(e: Engine) -> None:
    """A buckle plate: a rounded steel plate with a slot through it."""
    e.create_node("field_box", "plate", {"size": [0.05, 0.004, 0.04], "center": [0, 0, 1.0], "corner_radius": 0.002})
    e.create_node("field_box", "slot", {"size": [0.03, 0.02, 0.008], "center": [0, 0, 1.0]})
    e.create_node("field_boolean", "cut", {"mode": "subtract"})
    e.connect("plate", "field", "cut", "a")
    e.connect("slot", "field", "cut", "b")
    e.create_node("field_material", "brass_ish", {"material": "aluminium"})
    e.connect("cut", "field", "brass_ish", "field")


def _closed(T: np.ndarray) -> bool:
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool((n == 2).all())


def _volume(V: np.ndarray, T: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0)


def test_a_plate_becomes_closed_hardware_at_its_back():
    e = Engine()
    _plate(e)
    assert "brass_ish" in e.field_to_hardware()["nodes"]
    out = e.field_to_hardware("brass_ish", name="buckle", resolution=96, detail=True)
    V, T = np.array(out["points"]), np.array(out["triangles_list"])
    assert _closed(T) and _volume(V, T) > 0  # watertight, faces out
    vol = 0.05 * 0.004 * 0.04 - 0.03 * 0.004 * 0.008
    assert abs(_volume(V, T) - vol) < 0.15 * vol
    # origin on the back face's middle (+y side), the piece placed there in the world
    assert abs(V[:, 1].max()) < 1e-3 and abs(V[:, 0].mean()) < 2e-3 and abs(V[:, 2].mean()) < 2e-3
    assert np.allclose(out["attach"], [0, 0.002, 1.0], atol=2e-3)
    cT = np.array(out["collision_triangles_list"])
    assert out["collision_triangles"] <= 480 and _closed(cT)
    hw = e.scene.find("buckle")
    # the solver gets the light closed copy, renders the fine mesh with a look per face
    assert hw.shape == "mesh" and hw.material == "aluminium"
    assert len(hw.triangles) == out["collision_triangles"] and len(hw.render_triangles) == out["triangles"]
    assert len(hw.face_look) == len(hw.render_triangles) and set(hw.face_look) == {0}
    assert hw.looks == tuple(out["looks"]) and len(hw.looks) == 1


def test_each_triangle_keeps_its_parts_look():
    e = Engine()
    _sword(e)
    thin = e.field_to_hardware("sword", attach="centre", resolution=96, add=False)
    assert any("'steel' is thinner than two cells" in n for n in thin["notes"]), thin["notes"]  # 6 mm blade, 9 mm cells
    out = e.field_to_hardware("sword", attach="centre", resolution=320, add=False)
    looks = dict(zip(out["looks"], out["triangles_per_look"], strict=True))
    assert looks.get("brushed_steel", 0) > 0 and looks.get("oak", 0) > 0, looks
    assert out["material"] == "steel"  # most of the surface is blade
    assert out["name"] == "" and "sword" not in e.scene.object_names()


def test_bad_hardware_requests_say_why():
    e = Engine()
    _plate(e)
    with pytest.raises(CommandError, match="attach"):
        e.field_to_hardware("brass_ish", attach="under")
    with pytest.raises(CommandError, match="no node"):
        e.field_to_hardware("nope")
    e.field_to_hardware("brass_ish", name="b1")
    with pytest.raises(CommandError, match="taken"):
        e.field_to_hardware("brass_ish", name="b1")


def test_hardware_render_mesh_and_looks_are_checked():
    from dataclasses import replace

    from orrunfx.cloth.hardware import check

    e = Engine()
    _plate(e)
    e.field_to_hardware("brass_ish", name="buckle", resolution=48)
    hw = e.scene.find("buckle")
    check(hw)
    bad = [
        (replace(hw, render_triangles=()), "go together"),
        (replace(hw, face_look=hw.face_look[:-1]), "one entry per render triangle"),
        (replace(hw, face_look=(5,) * len(hw.face_look)), "past looks"),
        (replace(hw, looks=("a", "b"), face_look=()), "several looks"),
        (replace(hw, render_points=tuple((x + 1.0, y, z) for x, y, z in hw.render_points)), "not where"),
        (replace(hw, render_triangles=((0, 1, 10 ** 6),) + hw.render_triangles[1:]), "past render_points"),
        (replace(hw, source="clasp.obj"), "not a source file"),
    ]
    for h, msg in bad:
        with pytest.raises(ValueError, match=msg):
            check(h)
