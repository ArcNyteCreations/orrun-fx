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


@pytest.mark.parametrize(("shape", "settings", "warned"), [("field_sphere", {"radius": 0.5}, True), ("field_cylinder", {"radius": 0.5, "height": 2.6, "rotation": [0, 90, 0]}, False)])
def test_a_part_flat_metal_would_stretch_to_is_warned_of_until_it_is_kept(shape, settings, warned):
    e = Engine()
    e.new_scene()
    e.create_node(shape, "hull", settings)
    n = e.parts_add("hull")["node"]
    c = [np.array([x, y, np.sqrt(0.25 - y * y - (x * x if warned else 0.0))]).tolist() for x, y in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2))]
    e.parts_panel(n, corners=c)
    e.parts_ribs_behind(n)
    e.parts_fix(n)
    bent = [f for f in e.parts_check(n, swing=False)["findings"] if f["kind"] == "bent"]
    assert bool(bent) == warned and all(f["warning"] for f in bent)  # Fix All leaves it for a person to say
    for f in bent:
        e.parts_fix(n, f)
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


def deck(*panels, thick=0.08):
    """Panels on the underside of a flat slab, each by (x0, x1, y0, y1)."""
    e = Engine()
    e.new_scene()
    e.create_node("field_box", "slab", {"size": [2.0, 1.6, 0.16]})
    n = e.parts_add("slab")["node"]
    return e, n, [e.parts_panel(n, corners=[[a, c, -0.08], [b, c, -0.08], [b, d, -0.08], [a, d, -0.08]], settings={"t": thick, "edge": 0.003})["part"]
                  for a, b, c, d in panels]


def test_double_doors_open_together():
    e, n, (a, b) = deck((-0.7, 0.7, -0.45, 0), (-0.7, 0.7, 0, 0.45))
    e.parts_hinge(n, a, at=[0, -0.45, -0.08], limit=100)
    e.parts_hinge(n, b, at=[0, 0.45, -0.08], limit=90)
    found = e.parts_check(n)["findings"]
    assert [f["kind"] for f in found] == ["slope", "slope"], "the inner corner of a thick door swings wide of its outer one"
    assert e.parts_fix(n)["left"] == []
    slopes = [p["slope"] for p in e.parts_list(n)["panels"]]
    assert slopes[0] == slopes[1] and 3 < slopes[0] < 6, slopes
    e.parts_hinge(n, a, at=[0, -0.45, -0.08], limit=100, together=b)
    r = e.parts_check(n)
    assert r["findings"] == [] and r["swings"][a]["clear"] == 100 and r["swings"][b]["clear"] == 90, "together too"
    assert r["gaps"][0]["gap"] == pytest.approx(0.004, abs=1e-4), "the gap at the face stays"
    e.parts_set(n, [a, b], {"slope": slopes[0] - 2.0})
    assert e.parts_check(n)["findings"], "with less slope they do hit when opened together"
    e.parts_open(n, a, 95)
    assert [p["open"] for p in e.parts_list(n)["panels"]] == [95, 90], "the other goes along, as far as its own limit"
    e.parts_hinge(n, a, edge=e.parts_list(n)["panels"][0]["hinge"]["edge"], limit=100, together="")
    assert not any(p["hinge"]["with"] for p in e.parts_list(n)["panels"])


def test_a_hull_plate_lies_over_the_next_and_bolts_hold_both():
    e, n, (a, b) = deck((-0.6, 0.05, -0.3, 0.3), (0.0, 0.6, -0.3, 0.3), thick=0.006)
    assert [f["kind"] for f in e.parts_check(n)["findings"]].count("overlap") == 1
    assert e.parts_lay_over(n, b)["over"] == [a]
    assert next(p for p in e.parts_list(n)["panels"] if p["id"] == b)["lift"] == pytest.approx(0.006)
    bolt = e.parts_bolt(n, [0.025, 0.1, -0.08])
    assert bolt["holds"] == [b, a], "through the upper plate into the lower"
    r = e.parts_check(n)
    assert not [f for f in r["findings"] if f["kind"] in ("overlap", "gap", "no rib")] and r["gaps"][0]["over"]
    at = np.array([[0.025, 0.1, -0.08 + 0.003], [0.025, 0.1, -0.08 - 0.003], [0.025, -0.1, -0.08 + 0.003], [0.025, -0.1, -0.08 - 0.003]])
    assert (solid(e, n, a).field.distance(at) < 0).tolist() == [False, False, True, False], "the lower plate is drilled"
    assert (solid(e, n, b).field.distance(at) < 0).tolist() == [False, False, False, True], "the upper one lies on it, drilled too"
    with pytest.raises(CommandError, match="crosses no other"):
        e.parts_set(n, [b], {"lift": 0.0})
        e.parts_move(n, b, [0.2, 0, -0.08], edge=3, alone=True)
        e.parts_lay_over(n, b)


def test_four_panels_that_meet_in_a_corner_are_measured_along_their_edges_only():
    e, n, _ = deck((-0.5, 0, -0.4, 0), (0, 0.5, -0.4, 0), (-0.5, 0, 0, 0.4), (0, 0.5, 0, 0.4), thick=0.005)
    r = e.parts_check(n)
    assert len(r["gaps"]) == 4 and all(g["ok"] for g in r["gaps"]), "their rounded corners stand further apart, as they should"
    assert not [f for f in r["findings"] if f["kind"] == "gap"]


def test_a_hinge_stands_square_where_the_hull_leans_along_it():
    e = Engine()
    e.new_scene()
    e.create_node("field_cylinder", "hull", {"radius": 0.6, "height": 1.6})
    n = e.parts_add("hull")["node"]

    def at(deg, z):
        return [0.6 * np.cos(np.radians(deg)), 0.6 * np.sin(np.radians(deg)), z]

    k = e.parts_panel(n, corners=[at(0, -0.1), at(25, -0.1), at(25, 0.1), at(0, 0.1)])["part"]
    e.parts_hinge(n, k, at=at(0, 0.0), limit=90)
    b = e._parts_build(n)
    b.panels[k]["corners"][0][0] += 0.0008  # as on an imported hull, which is never quite even
    axis, d, out, _ = b.axis(k)
    assert abs(d @ out) < 1e-12 and abs(d[2]) > 0.99999
    from orrunfx.assembly.fit import _skin

    skin = _skin(b.hinge(k)[0]) - axis
    assert (skin @ np.cross(out, d)).min() > -0.0065, "nothing but its barrel reaches over the edge"


def block(*, thick, side="in", rib=0.02, size="M6"):
    """One panel on a rib, on top of a box, with one bolt through both."""
    e = Engine()
    e.new_scene()
    e.create_node("field_box", "box", {"size": [1.0, 1.0, 1.0]})
    n = e.parts_add("box")["node"]
    p = e.parts_panel(n, corners=[[-0.2, -0.2, 0.5], [0.2, -0.2, 0.5], [0.2, 0.2, 0.5], [-0.2, 0.2, 0.5]], settings={"t": thick, "side": side})["part"]
    r = e.parts_rib(n, start=[-0.15, 0, 0.5], end=[0.15, 0, 0.5], settings={"depth": rib})["part"]
    return e, n, p, r, e.parts_bolt(n, [0, 0, 0.5], size=size)


@pytest.mark.parametrize("side,thick,rib", [("out", 0.012, 0.02), ("in", 0.03, 0.03)])
def test_a_bolt_never_runs_through_solid_metal(side, thick, rib):
    e, n, p, r, bolt = block(thick=thick, side=side, rib=rib)
    assert bolt["holds"] == [p, r]
    b = e._parts_build(n)
    down = b.held[bolt["part"]]["at"][2] - np.linspace(0.0, b.bolt_length(b.a["bolts"][0]), 40)
    line = np.stack([0 * down, 0 * down, down], 1)
    for k in (p, r):
        assert b.solid(k).distance(line).min() > 0, k


def test_only_a_thickness_that_seats_the_panel_is_offered():
    e, n, _ = deck((-0.5, 0, -0.3, 0.3), thick=0.005)
    q = e.parts_panel(n, corners=[[0, -0.3, -0.08], [0.5, -0.3, -0.08], [0.5, 0.3, -0.08], [0, 0.3, -0.08]], settings={"t": 0.0015, "side": "out"})["part"]
    e.parts_ribs_behind(n)
    e.parts_bolt(n, [0.01, 0.0, -0.08], size="M3", head="hex")
    off = [f for f in e.parts_check(n)["findings"] if f["kind"] == "off rib"]
    assert [f["part"] for f in off] == [q] and off[0]["fix"] == "", "a panel that grows outwards never reaches the rib"
    e.parts_set(n, [q], {"side": "in"})
    off = next(f for f in e.parts_check(n)["findings"] if f["kind"] == "off rib")
    e.parts_fix(n, off)
    assert not [f for f in e.parts_check(n)["findings"] if f["kind"] == "off rib"]


def test_a_panel_is_cut_from_corner_to_corner():
    e, n, p, _, _ = block(thick=0.005)
    two = e.parts_split(n, p, [0, 0, 0.5], way=[1, 1, 0])["parts"]
    assert [len(x["corners"]) for x in e.parts_list(n)["panels"] if x["id"] in two] == [3, 3]
    assert e.parts_check(n)["gaps"][0]["ok"]


@pytest.mark.parametrize("way", [[0, 1, 0], [0, -1, 0]])
def test_double_doors_stay_a_pair_when_one_is_split(way):
    e, n, (a, b) = deck((-0.5, 0, -0.3, 0.3), (0, 0.5, -0.3, 0.3), thick=0.005)
    e.parts_hinge(n, a, at=[-0.5, 0, -0.08], limit=90)
    e.parts_hinge(n, b, at=[0.5, 0, -0.08], limit=90, together=a)
    e.parts_split(n, a, [-0.2, 0, -0.08], way=way)
    pairs = {p["id"]: p["hinge"]["with"] for p in e.parts_list(n)["panels"] if p["hinge"]}
    assert len(pairs) == 2 and all(pairs[v] == k for k, v in pairs.items()), pairs


def test_bolts_through_a_stack_hold_every_plate_of_it():
    e, n, (a, b, c) = deck((-0.5, 0.05, -0.3, 0.3), (-0.04, 0.3, -0.3, 0.3), (-0.05, 0.06, -0.3, 0.3), thick=0.008)
    e.parts_lay_over(n, b)
    e.parts_lay_over(n, c)
    bolt = e.parts_bolt(n, [0.0, 0.1, -0.08])
    assert set(bolt["holds"]) == {a, b, c}
    assert e._parts_build(n).bolt_length(e.parts_list(n)["bolts"][0]) >= 0.024, "through all three plates"
    assert not [f for f in e.parts_check(n)["findings"] if f["kind"] == "not held"]
    e.parts_set(n, [bolt["part"]], {"length": 0.012})
    assert [f for f in e.parts_check(n)["findings"] if f["kind"] == "short"]


def test_pulling_the_only_panel_off_leaves_nothing():
    e, n, _ = deck((-0.3, 0.3, -0.3, 0.3), thick=0.005)
    e.parts_set(n, ["p1"], {"off": True})
    assert float(e.field(n).distance(np.zeros((1, 3)))[0]) > 0, "the hull is a guide and no part"
    e.parts_set(n, ["p1"], {"off": False})
    assert float(e.field(n).distance(np.array([[0.0, 0.0, -0.078]]))[0]) < 0


def test_a_panel_too_thin_for_its_size_is_refused():
    e, n, _ = deck((-0.5, 0.5, -0.3, 0.3), thick=0.005)
    with pytest.raises(CommandError, match="too thin for its size"):
        e.parts_set(n, ["p1"], {"t": 0.0002})


def test_a_look_and_motion_blur_reach_every_part():
    from orrunfx.render.orrun import assembly_items

    e, n, p, _, _ = block(thick=0.005)
    a, b, c = np.eye(4), np.eye(4), np.eye(4)
    a[0, 3], b[0, 3], c[0, 3] = 1.0, 0.5, 1.5
    items = assembly_items(e.field(n), "hull.v2", a, near=(b, c))
    assert items and all(x.owner == "hull.v2" for x in items)
    for x in items:
        assert x.near[1][0, 3] - x.near[0][0, 3] == pytest.approx(1.0) and x.matrix[0, 3] - x.near[0][0, 3] == pytest.approx(0.5)


def test_an_outset_can_only_be_raised():
    e = Engine()
    e.new_scene()
    e.create_node("field_box", "b", {"size": [1.0, 1.0, 1.0]})
    with pytest.raises(CommandError, match="only be raised"):
        e.field_edit_op("b", "inset", "b.+z", value=-0.2, thickness=-0.1)
