# SPDX-License-Identifier: GPL-3.0-or-later
"""Deleting a shape takes the fire and water made of it along: they have no shape without it."""

from orrunfx.core.commands import Engine


def _types(e):
    return sorted(n["type"] for n in e.scene.graph["nodes"].values())


def test_the_fire_goes_with_what_burns_and_undo_brings_both_back():
    e = Engine()
    ball = e.add_shape("field_sphere")["id"]
    e.smoke_from_model(ball, "fire")
    burning = _types(e)
    e.remove_object(ball)
    assert _types(e) in ([], ["output"]) and not e.scene.gas_sources and not e.scene.gas_domains
    e.undo()
    assert _types(e) == burning and len(e.scene.gas_sources) == 1


def test_another_fire_keeps_its_domain():
    e = Engine()
    ball, box = e.add_shape("field_sphere")["id"], e.add_shape("field_box")["id"]
    e.smoke_from_model(ball, "fire")
    e.smoke_from_model(box, "fire")
    e.remove_object(ball)
    assert len(e.scene.gas_sources) == 1 and e.scene.gas_sources[0].model == box and e.scene.gas_domains


def test_water_poured_from_a_shape_goes_too():
    e = Engine()
    ball = e.add_shape("field_sphere")["id"]
    e.water_from_model(ball)
    assert e.scene.liquid_bodies
    e.remove_object(ball)
    assert not e.scene.liquid_bodies
