# SPDX-License-Identifier: GPL-3.0-or-later
"""An object's look (docs/SCENE_OBJECTS.md): one colour and material, the same for the view and the final render."""

import numpy as np
import pytest

from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine

RED = [0.8, 0.1, 0.1]


@pytest.fixture
def ball():
    e = Engine()
    return e, e.add_shape("field_sphere", name="Ball")["id"]


def test_a_look_is_kept_followed_and_undone(ball):
    e, key = ball
    assert e.object_look(key) == {"id": key}
    e.object_look(key, colour=RED)
    e.place_object(key, location=[1.0, 0.0, 0.0])  # its chain gets a new end
    end = SO.end_of(e.scene.graph, key)
    assert end != key and SO.look(e.scene.graph, end) == {"colour": RED}
    e.object_look(key, material="gold")  # another material comes in its own colour
    assert SO.look(e.scene.graph, key) == {"material": "gold"}
    e.object_look(key, roughness=0.1)
    e.undo()
    e.undo()
    assert SO.look(e.scene.graph, key) == {"colour": RED}
    twin = e.duplicate_object(key)["id"]
    assert SO.look(e.scene.graph, twin) == {"colour": RED}
    e.object_look(key, clear=True)
    assert SO.look(e.scene.graph, key) == {} and SO.look(e.scene.graph, twin) == {"colour": RED}


@pytest.mark.parametrize("bad", [{"colour": [2, 0, 0]}, {"colour": "red"}, {"colour": [0, 0]}, {"material": "cheese"},
                                 {"roughness": 1.5}, {"metallic": True}])
def test_a_wrong_look_is_refused(ball, bad):
    e, key = ball
    with pytest.raises(CommandError):
        e.object_look(key, **bad)
    assert SO.look(e.scene.graph, key) == {}


@pytest.mark.usefixtures("vulkan")
def test_a_look_keeps_the_simulated_frames():
    e = Engine()
    e.create_object("rigid_box", "crate", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    e.step(2)
    sim = e.sim
    e.object_look("crate", colour=RED)
    assert e.sim is sim and sim is not None
    assert SO.look(e.scene.graph, "crate") == {"colour": RED}


def test_a_look_is_saved(ball, tmp_path):
    e, key = ball
    e.object_look(key, colour=RED, metallic=0.5)
    e.save_scene(str(tmp_path / "a.orrun"))
    b = Engine()
    b.load_scene(str(tmp_path / "a.orrun"))
    assert SO.look(b.scene.graph, key) == {"colour": RED, "metallic": 0.5}


def test_the_final_render_uses_it(ball):
    pytest.importorskip("orrunrender")
    from types import SimpleNamespace

    from orrunfx.look import studio_look
    from orrunfx.render import orrun as O

    e, key = ball
    e.create_object("rigid_box", "crate", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    e.object_look(key, colour=RED)
    e.object_look("crate", material="gold", roughness=0.33)
    b = O._Builder.__new__(O._Builder)
    b.shot, b.mats, b.sc = SimpleNamespace(scene=e.scene, look=studio_look()), {}, SimpleNamespace(materials=[])
    lin = lambda i: np.array(b.sc.materials[i].albedo)  # noqa: E731
    assert lin(b.object_material(key)) == pytest.approx(O._linear(RED), abs=1e-6)
    gold = b.sc.materials[b.object_material("crate")]
    assert gold.bsdf.metallic == 1.0 and gold.bsdf.roughness == pytest.approx(0.33)
    e.create_object("rigid_box", "plain", position=[1, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    assert b.object_material("plain") is None
