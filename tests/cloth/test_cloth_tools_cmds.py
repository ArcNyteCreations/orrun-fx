# SPDX-License-Identifier: GPL-3.0-or-later
"""Pattern commands behind the 3D cloth tools: seam rip with fraying, pinch, folds whose angle varies,
and points inside a panel ("panel@u,v") kept in step by panel edits."""

import numpy as np
import pytest

from orrunfx.cloth import tools as CT
from orrunfx.cloth.pattern import build_garment
from orrunfx.cloth.stitching import garment_trims
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import garment_from_dict



def gate():
    e = Engine()
    e.new_scene("cloth_gate")
    return e, e.scene.garments[0]


def test_rip_seam_leaves_frayed_threads_on_both_edges_and_undo_sews_it_again():
    e, g = gate()
    n = len(g.seams)
    e.set_seam_stitch("tunic", 2, "heavy_thread")
    s = e.scene.garments[0].seams[2]
    out = e.rip_seam("tunic", 2, fray_length=0.01)
    g = e.scene.garments[0]
    assert len(g.seams) == n - 1
    assert [(f.panel, f.edge) for f in g.frays] == [(s.a, s.a_edge), (s.b, s.b_edge)]
    assert out["frays"][0]["stitch"]["style"] == "heavy_thread" and out["frays"][0]["length"] == 0.01
    tr = garment_trims(g)
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    assert len(tr.curves(gm.positions)) == len(tr.runs)  # stitches stay one curve per thread
    loose = [c for th in tr.loose(gm.positions) for c in th]
    assert len(loose) > 20 and all(c.shape == (4, 3) for c in loose)
    reach = [np.linalg.norm(c[3] - c[1]) for c in loose]
    assert 0.004 < max(reach) <= 0.011  # hanging past the edge by about fray_length (a little droop)
    assert e.describe_pattern("tunic")["frays"][1]["panel"] == s.b
    e.undo()
    assert len(e.scene.garments[0].seams) == n and not e.scene.garments[0].frays
    e.rip_seam("tunic", 0, fray=False)
    assert not e.scene.garments[0].frays
    e.rip_seam("tunic", 0)
    e.remove_fray("tunic", 0)
    assert len(e.scene.garments[0].frays) == 1
    e.remove_fray("tunic")
    assert not e.scene.garments[0].frays
    with pytest.raises(CommandError):
        e.rip_seam("tunic", 99)


def test_frays_survive_a_save_and_follow_renames():
    e, g = gate()
    e.rip_seam("tunic", 2)
    a = e.scene.garments[0].frays[0].panel
    e.set_panel("tunic", a, name="front2")
    g = e.scene.garments[0]
    assert g.frays[0].panel == "front2"
    from dataclasses import asdict

    back = garment_from_dict(asdict(g))
    assert back.frays == g.frays


def test_pinch_before_the_run_tacks_the_stroke_point_to_point_as_one_undo_step():
    e, g = gate()
    pts = ["front@0.2,0.3", "front@0.25,0.3", "front@0.3,0.3"]
    out = e.pinch("tunic", pts)
    assert out["kind"] == "tacks" and out["added"] == 2
    assert [(t.a, t.b) for t in e.scene.garments[0].tacks] == [(pts[0], pts[1]), (pts[1], pts[2])]
    e.undo()
    assert not e.scene.garments[0].tacks
    with pytest.raises(CommandError):
        e.pinch("tunic", ["front@0.2,0.3"])
    with pytest.raises(CommandError):
        e.pinch("tunic", ["front@0.2,0.3", "front@9,9"])  # off the panel


def test_fold_angle_can_run_from_one_value_to_another():
    e, g = gate()
    e.add_fold("tunic", "front", [0.2, 0.1], [0.2, 0.4], angle=120.0, end_angle=20.0)
    assert e.scene.garments[0].panels[0].folds[-1][4:] == (120.0, 20.0)
    e.add_fold("tunic", "front", [0.4, 0.1], [0.4, 0.4], angle=45.0, end_angle=45.0)
    assert len(e.scene.garments[0].panels[0].folds[-1]) == 5  # the same all along: a plain fold row
    with pytest.raises(CommandError):
        e.add_fold("tunic", "front", [0.3, 0.1], [0.3, 0.4], angle=200.0)


def test_inner_points_follow_panel_edits():
    e, g = gate()
    e.add_tack("tunic", "front@0.12,0.3", "front@0.18,0.3")
    e.transform_panel("tunic", "front", flip="u")
    t = e.scene.garments[0].tacks[0]
    assert t.a.startswith("front@") and t.a != "front@0.12,0.3"
    g = e.scene.garments[0]
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    assert len(gm.seam_pairs)  # still on the panel after the flip
    e.set_panel("tunic", "front", name="front2")
    assert e.scene.garments[0].tacks[0].a.startswith("front2@")
    e.attach("tunic", "front2@0.3,0.3")
    e.remove_panel("tunic", "front2")
    assert not e.scene.garments[0].tacks
    assert not [a for a in e.scene.attachments if a.where.startswith("front2")]


def test_tool_helpers():
    loc_edge = {"where": "front:1:3", "edge_distance": 0.004, "point": "front@0.1,0.2"}
    loc_in = {**loc_edge, "edge_distance": 0.05}
    assert CT.where(loc_edge) == "front:1:3" and CT.where(loc_in) == "front@0.1,0.2"
    locs = [{"panel": "front", "uv": [0.01 * k, 0.3], "point": f"front@{0.01 * k:g},0.3"} for k in range(11)]
    pts = CT.stroke_points(locs, 0.03)
    assert pts[0] == "front@0,0.3" and pts[-1] == "front@0.1,0.3" and 4 <= len(pts) <= 6
    path = CT.drag_points([[0, 0, 0], [0, 0, 1]], [0.0, 0.5], fps=24)
    assert len(path) == 13 and path[-1] == [0.0, 0.0, 1.0] and path[6][2] == pytest.approx(0.5)
    assert len(CT.drag_points([[0, 0, 0], [1, 0, 0]], [0.0, 0.0], fps=24)) == 2


def test_a_pinch_during_a_vbd_run_is_refused_plainly():
    e, g = gate()
    e.set_settings(cloth_backend="vbd")
    e.step(1)
    with pytest.raises(CommandError, match="ZOZO only"):
        e.pinch("tunic", ["front@0.2,0.3", "front@0.3,0.3"])
    assert not e.scene.snaps


def test_a_partial_rip_opens_only_its_stretch_and_frays_just_there():
    e, g = gate()
    n = len(g.seams)
    gm0 = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    out = e.rip_seam("tunic", 2, start=0.25, end=0.5)
    g = e.scene.garments[0]
    assert len(g.seams) == n and g.seams[2].open == [(0.25, 0.5)]
    assert out["seams"][2]["open"] == [[0.25, 0.5]]
    s = g.seams[2]
    fa, fb = g.frays
    assert (fa.start, fa.end) == (0.25, 0.5)
    assert (fb.start, fb.end) == ((0.5, 0.75) if s.reverse else (0.25, 0.5))  # the same stretch, from b's side
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    assert len(gm.seam_pairs) < len(gm0.seam_pairs)  # some points unsewn
    e.rip_seam("tunic", 2, start=0.4, end=0.7)  # overlapping stretches merge
    assert e.scene.garments[0].seams[2].open == [(0.25, 0.7)]
    e.rip_seam("tunic", 2, start=0.0, end=0.3)
    e.rip_seam("tunic", 2, start=0.6, end=1.0)
    assert len(e.scene.garments[0].seams) == n - 1  # open all along: the seam is gone
    with pytest.raises(CommandError):
        e.rip_seam("tunic", 0, start=0.6, end=0.2)


def test_rip_range_centres_on_the_click():
    e, g = gate()
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    s = g.seams[2]
    pi = [p.name for p in g.panels].index(s.a)
    ids = gm.panel_edges[pi][s.a_edge]
    loc = {"panel": s.a, "edge": s.a_edge, "k": len(ids) // 2, "seam": 2}
    lo, hi = CT.rip_range(g, gm, loc, 0.1)
    assert 0.3 < (lo + hi) / 2 < 0.7 and hi > lo
    assert CT.rip_range(g, gm, loc, 0.0) is None


def test_place_hardware_from_a_field_rides_on_the_cloth_in_one_undo_step():
    e, g = gate()
    e.create_node("field_box", "plate", {"size": [0.05, 0.004, 0.04], "center": [0, 0, 1.0], "corner_radius": 0.002})
    e.create_node("field_material", "badge", {"material": "aluminium"})
    e.connect("plate", "field", "badge", "field")
    n_att, n_obj = len(e.scene.attachments), len(e.scene.object_names())
    out = e.place_hardware("tunic", "front@0.3,0.3", "badge", resolution=48)
    assert out["name"] == "badge_1" and out["material"] == "aluminium"
    hw = e.scene.find("badge_1")
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    from orrunfx.cloth.pattern import resolve_point

    assert np.allclose(hw.position, gm.positions[resolve_point(gm, g.panels, "front@0.3,0.3")])
    att = e.scene.attachments[-1]
    assert (att.object, att.where, att.target) == ("tunic", "front@0.3,0.3", "badge_1")
    e.undo()
    assert len(e.scene.attachments) == n_att and len(e.scene.object_names()) == n_obj
    with pytest.raises(CommandError):
        e.place_hardware("tunic", "front@9,9", "badge")
    with pytest.raises(CommandError):
        e.place_hardware("tunic", "front@0.3,0.3", "nope")
