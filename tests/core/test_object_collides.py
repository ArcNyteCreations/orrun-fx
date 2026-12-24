# SPDX-License-Identifier: GPL-3.0-or-later
"""An object's Collides switch (docs/SCENE_OBJECTS.md): cloth, liquid and rigid boxes stop at a shape that has it on."""

import numpy as np
import pytest

pytest.importorskip("splatchar.model.gpu")

from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields.model import FieldModel
from orrunfx.rigid.field_parts import convex_parts


def shape(e, kind="field_sphere", **params):
    return e.add_shape(kind, params=params or None)["id"]


# -- a field as convex solids -------------------------------------------------------------------------------------
def outside(f, hulls):
    """(how far the hulls reach out of the shape, how far inside it a point none of them covers lies)"""
    lo, hi = f.bounds()
    p = np.random.default_rng(0).uniform(lo - 0.02, hi + 0.02, (60000, 3))
    d = f.distance(p)
    held = np.zeros(len(p), bool)
    for h in hulls:
        held |= np.all((p - h.com) @ h.planes[:, :3].T <= h.planes[:, 3] + 1e-9, axis=1)
    return max(0.0, d[held].max()), max(0.0, (-d[~held]).max())


def test_a_box_is_one_exact_solid():
    f = FieldModel({"b": {"kind": "box", "size": [0.6, 0.4, 0.2]}}, "b")
    hulls = convex_parts(f)
    assert len(hulls) == 1 and hulls[0].volume == pytest.approx(0.048, rel=2e-3)


def test_a_ball_is_one_round_solid():
    f = FieldModel({"b": {"kind": "sphere", "radius": 0.5}}, "b")
    hulls = convex_parts(f)
    out, in_ = outside(f, hulls)
    assert len(hulls) == 1 and out < 0.001 and in_ < 0.012


def test_a_ring_keeps_its_hole():
    f = FieldModel({"t": {"kind": "torus", "major": 0.4, "minor": 0.1}}, "t")
    hulls = convex_parts(f)
    out, in_ = outside(f, hulls)
    assert 4 <= len(hulls) <= 96 and out < 0.02 and in_ < 0.02


# -- the switch ---------------------------------------------------------------------------------------------------
def test_the_switch_follows_the_shape():
    e = Engine()
    key = shape(e)
    assert e.object_collides(key)["collides"] is True
    e.place_object(key, location=[0.5, 0.0, 0.0])
    (c,) = e.scene.field_colliders
    assert c.node == SO.end_of(e.scene.graph, key) and c.solid
    twin = e.duplicate_object(key)["id"]
    assert len(e.scene.field_colliders) == 2
    e.object_collides(key, on=False)
    assert [x.name for x in e.scene.field_colliders] == [twin + SO.COLLIDER]
    e.undo()
    assert len(e.scene.field_colliders) == 2
    e.remove_object(twin)
    e.object_collides(key, friction=1.2)
    assert [x.friction for x in e.scene.field_colliders] == [1.2]
    assert not any(o["id"].endswith(SO.COLLIDER) for o in e.list_objects()["objects"])


def test_what_cannot_collide_says_why():
    e = Engine()
    with pytest.raises(CommandError, match="no shape"):
        e.object_collides("nothing")
    key = shape(e)
    with pytest.raises(CommandError):
        e.object_collides(key, friction=9)


@pytest.mark.parametrize("engine", ["newton", "slang"])
def test_a_box_lands_on_a_shape(engine):
    if engine == "slang":
        from orrunfx.simkit.device import sim_device

        try:
            sim_device()
        except Exception as ex:  # noqa: BLE001
            pytest.skip(f"no Vulkan device: {ex}")
    e = Engine()
    e.set_settings(rigid_engine=engine)
    key = shape(e, "field_box", size=[1.0, 1.0, 0.4])
    e.place_object(key, location=[0.0, 0.0, 0.2])
    e.create_object("rigid_box", "crate", position=[0.1, 0.0, 0.8], half_extents=[0.1, 0.1, 0.1])
    e.object_collides(key)
    e.step(40)
    z = e.sim.solvers["rigid"].body_transforms()[0][2]
    assert z == pytest.approx(0.5, abs=0.01)
    e.object_collides(key, on=False)
    e.step(40)
    assert e.sim.solvers["rigid"].body_transforms()[0][2] == pytest.approx(0.1, abs=0.01)
