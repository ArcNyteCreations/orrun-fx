# SPDX-License-Identifier: GPL-3.0-or-later
"""Every ready effect (docs/EFFECTS.md): one undo step, cooks as time runs, its settings work, and it reaches the renders."""

import numpy as np
import pytest

from orrunfx.core import effects as E
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.effect_presets import EFFECTS
from orrunfx.core.instances import is_copy

WHAT = {"black_hole": "holes", "force_field": "sheets", "portal": "portals", "beam": "curves", "lightning": "curves",
        "shockwave": "sheets", "spell": "curves", "flock": "copies"}


def parts(e, frame):
    return E.parts(e.geometry(e.effect_outputs()[0], frame=frame))


def _any(e, frame, what):
    if what == "copies":  # plain shapes, drawn as any other
        return is_copy(e.geometry(e.effect_outputs()[0], frame=frame)).any()
    p = parts(e, frame)
    v = getattr(p, what)
    return v is not None and (len(v) if isinstance(v, (list, tuple)) else len(v.counts)) > 0


@pytest.mark.parametrize("kind", EFFECTS)
def test_it_is_one_undo_step_and_shows_what_it_says(kind):
    e = Engine()
    e.new_scene()
    r = e.create_effect(kind, name="fx", position=[1, 2, 0.5], size=0.5)
    for target in r["params"].values():
        node, param = target.split(".")
        d = e.get_node(node) if hasattr(e, "get_node") else None
        assert node in r["nodes"].values() and (d is None or param in str(d))
    assert len(e.effect_outputs()) == 1
    for frame in (1, 10):
        assert _any(e, frame, WHAT[kind]), frame
    e.undo()
    assert not e.scene.graph["nodes"]


@pytest.mark.parametrize("kind", EFFECTS)
def test_two_of_a_kind_stand_side_by_side(kind):
    e = Engine()
    e.new_scene()
    a, b = e.create_effect(kind), e.create_effect(kind)
    assert a["net"] != b["net"] and not set(a["nodes"].values()) & set(b["nodes"].values())
    assert len(e.effect_outputs()) == 2


def test_size_and_position_move_the_whole_effect():
    e = Engine()
    e.new_scene()
    e.create_effect("lightning", name="a")
    e.create_effect("lightning", name="b", position=[5.0, 0.0, 0.0])
    a, b = (np.asarray(E.parts(e.geometry(o, frame=1)).curves.P) for o in e.effect_outputs())
    assert abs(b[:, 0].mean() - a[:, 0].mean() - 5.0) < 0.5


def test_bad_arguments_are_refused():
    e = Engine()
    e.new_scene()
    for bad in ({"kind": "unicorn"}, {"kind": "beam", "size": 0.0}, {"kind": "beam", "position": [0, 0]}):
        with pytest.raises(CommandError):
            e.create_effect(**bad)
    assert not e.scene.graph["nodes"]


@pytest.mark.parametrize("kind", EFFECTS)
def test_it_reaches_the_render_scene(kind):
    pytest.importorskip("orrunrender")  # not in the main CI environment
    from orrunfx.render import orrun as O

    e = Engine()
    e.new_scene()
    e.create_effect(kind)
    shot = O.shot_from_engine(e, camera=O.ShotCamera((0, -6, 2), (0, 0, 1)), frame=14)
    scene, notes = O.build_scene(shot, 64, 36)
    assert not notes
    got = {"holes": scene.hole is not None, "portals": bool(scene.portals), "sheets": bool(scene.energy), "curves": bool(scene.glows), "copies": bool(scene.meshes)}
    assert got[WHAT[kind]]
