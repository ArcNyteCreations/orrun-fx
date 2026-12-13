# SPDX-License-Identifier: GPL-3.0-or-later
"""Grading: one pattern in several sizes; the outline is always the active size, edits at the base move all sizes,
edits at another size change only that one, and added or removed points stay in step."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import garment_from_dict


def gate():
    e = Engine()
    e.new_scene("cloth_gate")
    return e


def outline(e, panel="front"):
    g = e.scene.garments[0]
    return np.asarray(next(p for p in g.panels if p.name == panel).outline, float)


def width(e, panel="front"):
    o = outline(e, panel)
    return float(o[:, 0].max() - o[:, 0].min())


def test_add_switch_and_remove_sizes():
    e = gate()
    w_m = width(e)
    out = e.add_size("tunic", "L", scale=[1.1, 1.0])
    assert out["grading"] == {"sizes": ["M", "L"], "size": "M", "base": "M"}
    assert width(e) == pytest.approx(w_m)  # adding a size does not change the cut
    e.set_size("tunic", "L")
    assert width(e) == pytest.approx(1.1 * w_m)
    e.add_size("tunic", "XL", scale=[1.1, 1.0])  # from the active size L
    e.set_size("tunic", "XL")
    assert width(e) == pytest.approx(1.21 * w_m)
    e.set_size("tunic", "M")
    assert width(e) == pytest.approx(w_m)
    e.undo()
    assert width(e) == pytest.approx(1.21 * w_m)  # a size switch is one undo step
    out = e.remove_size("tunic", "XL")
    assert "switched to the base size 'M'" in out["warnings"][0] and width(e) == pytest.approx(w_m)
    e.remove_size("tunic", "L")
    assert e.describe_pattern("tunic")["grading"]["sizes"] == []  # ungraded again
    with pytest.raises(CommandError):
        e.set_size("tunic", "L")


def test_edits_at_the_base_move_every_size_and_edits_at_a_size_only_that_one():
    e = gate()
    e.add_size("tunic", "L", scale=[1.1, 1.1])
    e.move_pattern_points("tunic", "front", [0], [0.0, -0.02])  # at the base M: L follows
    e.set_size("tunic", "L")
    l0 = outline(e)[0].copy()
    e.move_pattern_points("tunic", "front", [1], [0.03, 0.0])  # at L: only L changes
    l1 = outline(e)[1].copy()
    e.set_size("tunic", "M")
    m = outline(e)
    assert m[0][1] == pytest.approx(-0.02)
    assert m[1][0] == pytest.approx(0.6)  # M's point 1 did not move
    e.set_size("tunic", "L")
    assert outline(e)[0] == pytest.approx(l0) and outline(e)[1] == pytest.approx(l1)


def test_points_added_and_removed_stay_in_step_across_sizes():
    e = gate()
    e.add_size("tunic", "S", scale=[0.9, 0.9])
    n = len(outline(e))
    e.insert_pattern_point("tunic", "front", 0, 0.5)
    g = e.scene.garments[0]
    p = next(q for q in g.panels if q.name == "front")
    assert len(p.outline) == n + 1 and len(p.grade["S"]) == n + 1
    e.set_size("tunic", "S")
    e.delete_pattern_point("tunic", "front", 1)
    p = next(q for q in e.scene.garments[0].panels if q.name == "front")
    assert len(p.outline) == n and len(p.grade["S"]) == n
    back = garment_from_dict(__import__("dataclasses").asdict(e.scene.garments[0]))
    assert back.sizes == ["M", "S"] and back.size == "S" and back.panels[0].grade == p.grade


def test_bad_sizes_are_refused():
    e = gate()
    for args in ({"name": "M"}, {"name": ""}, {"name": "L", "scale": [3, 1]}):
        with pytest.raises(CommandError):
            e.add_size("tunic", **args)
    e.add_size("tunic", "L")
    with pytest.raises(CommandError):
        e.add_size("tunic", "L")
    with pytest.raises(CommandError):
        e.remove_size("tunic", "M")
