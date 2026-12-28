# SPDX-License-Identifier: GPL-3.0-or-later
"""Building by parts through the command API: gaps on a curve, holes that follow their bolts, the fit check, the hatch
(docs/plans/parts-tab.md, gates 1 to 4 and 8)."""

import json

import numpy as np
import pytest

from orrunfx.assembly.nodes import pieces_of
from orrunfx.core.commands import CommandError, Engine

R = 0.5


def on(x: float, deg: float) -> list[float]:
    """A point of the hull, a barrel along X, ``deg`` round from its top."""
    a = np.radians(deg)
    return [x, R * np.sin(a), R * np.cos(a)]


def graph(e) -> str:
    return json.dumps(e.scene.graph, sort_keys=True)


@pytest.fixture
def side():
    """Two bolted panels and a hatch, over their ribs."""
    e = Engine()
    e.new_scene()
    e.create_node("field_cylinder", "hull", {"radius": R, "height": 2.6, "rotation": [0, 90, 0]})
    n = e.parts_add("hull")["node"]
    a = e.parts_panel(n, on(-0.6, -40), on(0.0, 0))["part"]
    b = e.parts_panel(n, on(0.01, -39), on(0.6, 0.5))["part"]
    hatch = e.parts_panel(n, on(-0.59, 1), on(0.59, 40), settings={"name": "Hatch"})["part"]
    e.parts_ribs_behind(n)
    e.parts_bolt_ring(n, a)
    e.parts_bolt_ring(n, b)
    e.parts_hinge(n, hatch, at=on(0.0, 39))
    return e, n, a, b, hatch


def bolt_of(e, n, part) -> dict:
    return next(x for x in e.parts_list(n)["bolts"] if x["holds"][0] == part and len(x["holds"]) > 1)


def solid(e, n, key):
    return next(p for p in pieces_of(e.field(n)) if p.key == key)


def test_gaps_on_a_curved_hull_are_the_set_gap(side):
    e, n, *_ = side
    gaps = e.parts_check(n, swing=False)["gaps"]
    assert len(gaps) >= 3
    assert all(abs(g["gap"] - 0.004) < 1e-4 for g in gaps), gaps


def test_a_clean_side_has_no_findings_and_the_hatch_swings_free(side):
    e, n, *_, hatch = side
    r = e.parts_check(n)
    assert r["findings"] == []
    assert e.parts_open(n, hatch, 300)["open"] == 110.0  # no further than its limit
    assert e.parts_open(n, hatch, 70)["open"] == 70.0


def test_a_hole_follows_its_bolt_through_every_part_and_undo_restores(side):
    e, n, a, *_ = side
    bolt = bolt_of(e, n, a)
    rib = bolt["holds"][1]
    old = np.asarray(bolt["at"])
    before = graph(e)

    def depth(key, x, below):
        out = x / np.linalg.norm(x[1:])  # straight out of the barrel
        out[0] = 0.0
        return solid(e, n, key).field.distance((x - below * out)[None])[0]

    inside = {a: 0.002, rib: 0.008}  # m under the outside: within the panel, within the rib
    assert all(depth(k, old, d) > 0 for k, d in inside.items()), "there is a hole where the bolt is"
    new = old + [0.03, 0, 0]
    e.parts_move(n, bolt["id"], new.tolist())
    assert all(depth(k, old, d) < 0 for k, d in inside.items()), "the old hole has closed"
    held = [x for x in e.parts_list(n)["bolts"] if x["id"] == bolt["id"]][0]["holds"]
    assert all(depth(k, new, inside[k]) > 0 for k in held if k in inside)
    e.undo()
    assert graph(e) == before


def test_the_fit_check_finds_planted_mistakes_and_puts_them_right(side):
    e, n, a, b, hatch = side
    e.parts_bolt(n, on(-0.3, -20))  # in the middle of a panel: no rib behind it
    e.parts_set(n, [b], {"t": 0.002})  # too thin for a countersunk M6
    assert len(e.parts_check(n, swing=False)["findings"]) >= 2
    assert e.parts_fix(n)["left"] == []
    assert e.parts_check(n, swing=False)["findings"] == []


@pytest.mark.parametrize("bad", ["no thickness", "hinge on a curve", "no such part"])
def test_what_cannot_be_built_is_refused_and_changes_nothing(side, bad):
    e, n, a, b, hatch = side
    before = graph(e)
    with pytest.raises(CommandError):
        if bad == "no thickness":
            e.parts_set(n, [b], {"t": 0.0})
        elif bad == "hinge on a curve":
            e.parts_hinge(n, b, edge=1)
        else:
            e.parts_remove(n, ["nothing"])
    assert graph(e) == before


def test_a_moved_side_keeps_its_parts(side):
    e, n, *_ = side
    alone = len(pieces_of(e.field(n)))
    e.create_node("field_transform", "moved", {"translate": [0, 0, 1.0]})
    e.connect(n, "field", "moved", "field")
    assert len(pieces_of(e.field("moved"))) == alone


def test_bolts_share_one_solid(side):
    e, n, *_ = side
    bolts = [p for p in pieces_of(e.field(n)) if p.kind == "bolt"]
    assert sum(len(p.places) for p in bolts) == len(e.parts_list(n)["bolts"]) > 10
    assert len(bolts) <= 3  # one for each length there is


def test_pulled_apart_every_part_leaves_its_place_and_no_two_go_together(side):
    from orrunfx.assembly.nodes import assembly_of
    from orrunfx.assembly.view import spread

    e, n, *_, hatch = side
    b = assembly_of(e.field(n))
    out = spread(b, 1.0)
    assert spread(b, 0.0) == {}
    assert {k for k, _ in out} == {*b.panels, *b.ribs, *b.held}
    panels = [out[k, "panel"] for k in b.panels]
    assert min(np.linalg.norm(p - q) for i, p in enumerate(panels) for q in panels[:i]) > 0.02
    for k, h in b.held.items():  # a bolt stands over its own hole, further out than its panel
        by = out[k, "bolt"] - out[h["panel"], "panel"]
        assert by @ h["n"] > 0.05
    assert np.allclose(spread(b, 0.5)[hatch, "panel"], 0.5 * out[hatch, "panel"])
