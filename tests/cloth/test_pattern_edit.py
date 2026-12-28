# SPDX-License-Identifier: GPL-3.0-or-later
"""Pattern commands: the edits behind the 2D pattern window, as an agent or the window sends them.

Every edit must keep the garment sewable (it is re-meshed before it is accepted), keep every edge
reference in step when corners are added or removed, and be one undo step.
"""

import pytest

from orrunfx.cloth import edit as E
from orrunfx.cloth.pattern import build_garment, edge_lengths
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.scene.scene import Attachment, Snap, Tack


def tunic() -> tuple[Engine, str]:
    e = Engine()
    e.new_scene("cloth_gate")
    return e, e.scene.garments[0].name


def seams(e, g):
    return [(s["a"], s["a_edge"], s["b"], s["b_edge"]) for s in e.describe_pattern(g)["seams"]]


def test_every_pattern_command_is_a_command():
    from orrunfx.agent import GROUPS
    from orrunfx.cloth.commands import PATTERN_COMMANDS

    assert set(PATTERN_COMMANDS) <= set(COMMANDS)
    assert set(GROUPS["pattern"]) == set(PATTERN_COMMANDS)


def test_describe_pattern_lists_panels_edges_and_seams():
    e, g = tunic()
    d = e.describe_pattern(g)
    assert [p["name"] for p in d["panels"]] == ["front", "back"]
    front = d["panels"][0]
    assert len(front["edges"]) == len(front["outline"]) == 7
    assert front["edges"][2]["sewn"] == ["seam 0: back:5"]
    assert all(s["status"] == "matched" for s in d["seams"])
    # panels without a layout sit in a row, apart
    assert front["layout"][0] + 0.6 < d["panels"][1]["layout"][0]


def test_inserting_a_point_renumbers_seams_and_keeps_lengths():
    e, g = tunic()
    before = seams(e, g)
    r = e.insert_pattern_point(g, "front", 0, 0.25)
    assert r["panel"]["outline"][1] == [0.15, 0.0]
    after = seams(e, g)
    # every seam on front past edge 0 moved up by one; back is untouched
    for (a, ae, b, be), (a2, ae2, b2, be2) in zip(before, after, strict=True):
        assert (a2, b2, be2) == (a, b, be) and ae2 == ae + 1
    assert all(s["status"] == "matched" for s in e.describe_pattern(g)["seams"])


def test_deleting_the_point_again_restores_the_pattern():
    e, g = tunic()
    outline = e.describe_pattern(g)["panels"][0]["outline"]
    e.insert_pattern_point(g, "front", 3, 0.5)
    e.delete_pattern_point(g, "front", 4)
    assert e.describe_pattern(g)["panels"][0]["outline"] == outline
    assert seams(e, g)[0] == ("front", 2, "back", 5)


def test_a_point_between_two_sewn_edges_cannot_be_deleted():
    e, g = tunic()
    with pytest.raises(CommandError, match="both edges"):
        e.delete_pattern_point(g, "front", 2)  # between the side seam (edge 1) and the shoulder seam (edge 2)
    e.delete_pattern_point(g, "front", 4)  # neckline point: edges 3 and 4 are not sewn


def test_splitting_a_curved_edge_keeps_its_shape():
    e, g = tunic()
    e.bend_edge(g, "front", 0, 0.04)
    gar = e.scene.garments[0]
    L = edge_lengths(gar.panels[0].outline, gar.panels[0].curves)[0]
    e.insert_pattern_point(g, "front", 0, 0.5)
    gar = e.scene.garments[0]
    parts = edge_lengths(gar.panels[0].outline, gar.panels[0].curves)
    assert parts[0] + parts[1] == pytest.approx(L, rel=1e-3)
    assert parts[0] == pytest.approx(parts[1], rel=1e-2)
    # the new corner sits on the old curve's middle, bowed out (below v = 0)
    assert gar.panels[0].outline[1][1] == pytest.approx(-0.04, abs=2e-3)


def test_darts_notches_and_pins_follow_renumbering():
    e, g = tunic()
    e.add_dart(g, "front", 0, 0.75, 0.03, 0.08)
    e.add_notch(g, "front", 1, 0.5)
    e.attach(g, "front:1", "world")
    e.insert_pattern_point(g, "front", 0, 0.25)
    p = e.describe_pattern(g)["panels"][0]
    assert p["darts"][0][0] == 1 and p["darts"][0][1] == pytest.approx(2 / 3, abs=1e-4)  # same place in metres
    assert p["notches"] == [[2, 0.5]]
    assert [a.where for a in e.scene.attachments if a.object == g] == ["front:2"]


def test_a_whole_edge_pin_stays_on_both_halves_of_a_split():
    e, g = tunic()
    e.attach(g, "front:0", "world")
    e.insert_pattern_point(g, "front", 0, 0.5)
    assert sorted(a.where for a in e.scene.attachments if a.object == g) == ["front:0", "front:1"]


def test_point_references_keep_their_count_and_warn():
    gar = Engine().scene  # just for types
    del gar
    e, g = tunic()
    garment = e.scene.garments[0]
    garment.tacks.append(Tack("front:0:2", "front:1:-1"))
    snaps = [Snap("s", g, "front:0:-1", g, "back:0:1")]
    att = [Attachment(g, "front:0:3")]
    warns = E.insert_point(garment, "front", 0, 0.5, att, snaps)
    assert garment.tacks[0].a == "front:0:2" and garment.tacks[0].b == "front:2:-1"
    assert snaps[0].a_where == "front:1:-1" and snaps[0].b_where == "back:0:1"
    assert att[0].where == "front:0:3"
    assert any("counts along" in w for w in warns)


def test_refused_edits_change_nothing():
    e, g = tunic()
    before = e.scene.to_dict()
    for bad in (
        lambda: e.add_dart(g, "front", 0, 0.5, 0.03, 2.0),  # reaches out of the panel
        lambda: e.add_hole(g, "front", [5.0, 5.0], 0.01),  # outside it
        lambda: e.add_seam(g, "front", 0, "front", 0),
        lambda: e.insert_pattern_point(g, "front", 99),
        lambda: e.move_pattern_points(g, "nope", [0], [0.1, 0.0]),
        lambda: e.set_panel(g, "front", material="unobtainium"),
        lambda: e.add_panel(g, "front"),  # name taken
    ):
        with pytest.raises(CommandError):
            bad()
        assert e.scene.to_dict() == before


def test_each_edit_is_one_undo_step():
    e, g = tunic()
    start = e.describe_pattern(g)
    e.move_pattern_points(g, "front", [0, 1], [0.0, -0.05])
    e.add_panel(g, "pocket", shape="ellipse", size=[0.14, 0.12])
    e.add_seam(g, "front", 0, "pocket", 0)
    assert len(e.describe_pattern(g)["panels"]) == 3
    for _ in range(3):
        e.undo()
    assert e.describe_pattern(g) == start


def test_moving_a_corner_moves_its_curve_handles():
    e, g = tunic()
    e.set_edge_curve(g, "front", 0, [0.2, -0.05], [0.4, -0.05])
    e.move_pattern_points(g, "front", [0], [0.0, 0.1])
    c = e.describe_pattern(g)["panels"][0]["curves"][0]
    assert c[1:3] == [0.2, 0.05] and c[3:5] == [0.4, -0.05]


def test_new_panels_from_shapes_mesh():
    e, g = tunic()
    for name, shape in (("r", "rectangle"), ("o", "ellipse"), ("h", "polygon")):
        e.add_panel(g, name, shape=shape, size=[0.2, 0.15])
    e.add_panel(g, "tri", outline=[[0, 0], [0.2, 0], [0.1, 0.15]], layout=[2.0, 0.0])
    gar = e.scene.garments[0]
    m = build_garment(gar.panels, gar.seams, gar.resolution)
    assert len(m.panel_offset) == 6
    d = e.describe_pattern(g)
    assert d["panels"][-1]["layout"] == [2.0, 0.0]
    assert len(d["panels"][4]["outline"]) == 6  # a hexagon by default
    assert d["panels"][4]["edges"][0]["curved"] is False and d["panels"][3]["edges"][0]["curved"] is True


def test_mirrored_copy_is_flipped_linked_and_sews_untwisted():
    e, g = tunic()
    r = e.duplicate_panel(g, "front", "front_l", mirror="u")
    p = r["panel"]
    assert p["mirror"] == "front" and p["outline"][1] == [-0.6, 0.0]
    assert p["position"][0] == pytest.approx(0.3)
    r = e.add_seam(g, "front", 1, "front_l", 1, reverse=False)  # opposite windings sew start to start
    assert r["seams"][-1]["status"] == "matched"


def test_twisted_seams_are_flagged_and_flip_fixes_them():
    e, g = tunic()
    e.add_panel(g, "patch", shape="rectangle", size=[0.2, 0.54])
    r = e.add_seam(g, "front", 1, "patch", 1, reverse=False)  # same winding, not reversed: crossed
    assert r["seams"][-1]["status"] == "twisted?"
    r = e.flip_seam(g, len(r["seams"]) - 1)
    assert r["seams"][-1]["status"] == "matched"


def test_rename_and_remove_panel_carry_seams_and_pins():
    e, g = tunic()
    e.attach(g, "front:0", "world")
    e.set_panel(g, "front", name="bodice")
    assert seams(e, g)[0][0] == "bodice"
    assert [a.where for a in e.scene.attachments if a.object == g] == ["bodice:0"]
    r = e.remove_panel(g, "back")
    assert seams(e, g) == [] and r["warnings"]
    with pytest.raises(CommandError, match="at least one panel"):
        e.remove_panel(g, "bodice")


def test_transform_panel_turns_holes_and_folds_too():
    e, g = tunic()
    e.add_hole(g, "front", [0.3, 0.2], 0.01)
    e.add_fold(g, "front", [0.1, 0.3], [0.5, 0.3], 0.0)
    r = e.transform_panel(g, "front", flip="v")
    p = r["panel"]
    cy = sum(q[1] for q in e.scene.garments[0].panels[0].outline) / 7
    assert p["holes"][0][1] == pytest.approx(2 * 0.2 * 0 + (2 * cy - 0.2), abs=1e-4)
    assert p["folds"][0][1] == pytest.approx(2 * cy - 0.3, abs=1e-4)


def test_remove_pattern_item():
    e, g = tunic()
    e.add_notch(g, "front", 0, 0.3)
    e.add_notch(g, "front", 0, 0.6)
    r = e.remove_pattern_item(g, "front", "notches", 0)
    assert r["panel"]["notches"] == [[0, 0.6]]
    with pytest.raises(CommandError):
        e.remove_pattern_item(g, "front", "notches", 4)
    with pytest.raises(CommandError):
        e.remove_pattern_item(g, "front", "buttons", 0)


def test_pattern_round_trips_through_save(tmp_path):
    e, g = tunic()
    e.add_notch(g, "front", 0, 0.3)
    e.set_panel(g, "back", layout=[1.0, 0.2])
    path = tmp_path / "s.orrun"
    e.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    assert e2.describe_pattern(g) == e.describe_pattern(g)


def test_random_edits_never_crash_or_break_the_garment():
    """A few hundred random pattern commands, good and bad: each is applied whole or refused with a reason,
    and the garment always still meshes."""
    import random

    from orrunfx.core.commands import InternalError

    r = random.Random(7)
    e, g = tunic()
    num = lambda lo, hi: round(r.uniform(lo, hi), 3)  # noqa: E731
    for _ in range(300):
        gar = e.scene.garments[0]
        panel = r.choice([p.name for p in gar.panels] + ["ghost"])
        n = len(next((p.outline for p in gar.panels if p.name == panel), [0, 0, 0]))
        edge = r.randrange(-1, n + 1)
        ops = [
            lambda: e.insert_pattern_point(g, panel, edge, num(-0.1, 1.1)),
            lambda: e.delete_pattern_point(g, panel, edge),
            lambda: e.move_pattern_points(g, panel, [edge], [num(-0.1, 0.1), num(-0.1, 0.1)]),
            lambda: e.bend_edge(g, panel, edge, num(-0.08, 0.08)),
            lambda: e.set_edge_curve(g, panel, edge),
            lambda: e.add_dart(g, panel, edge, num(0, 1), num(0.005, 0.06), num(0.01, 0.2)),
            lambda: e.add_hole(g, panel, [num(-0.2, 0.8), num(-0.2, 0.8)], num(0.004, 0.03)),
            lambda: e.add_notch(g, panel, edge, num(0, 1)),
            lambda: e.add_fold(g, panel, [num(0, 0.6), num(0, 0.6)], [num(0, 0.6), num(0, 0.6)], num(-90, 90)),
            lambda: e.add_seam(g, panel, edge, r.choice(["front", "back"]), r.randrange(7), r.random() < 0.5),
            lambda: e.remove_seam(g, r.randrange(-1, 6)),
            lambda: e.flip_seam(g, r.randrange(0, 6)),
            lambda: e.add_panel(g, f"p{r.randrange(5)}", shape=r.choice(["rectangle", "ellipse", "polygon", "x"]),
                                size=[num(-0.1, 0.5), num(0.01, 0.5)]),
            lambda: e.remove_panel(g, panel),
            lambda: e.duplicate_panel(g, panel, f"c{r.randrange(5)}", mirror=r.choice(["u", "v", "none", "w"])),
            lambda: e.transform_panel(g, panel, rotate=num(-180, 180), scale=[num(0.5, 1.5), num(-0.5, 1.5)]),
            lambda: e.remove_pattern_item(g, panel, r.choice(["darts", "holes", "folds", "notches"]), r.randrange(3)),
            lambda: e.undo(),
        ]
        try:
            r.choice(ops)()
        except InternalError:
            raise
        except CommandError:
            pass
        gar = e.scene.garments[0]
        build_garment(gar.panels, gar.seams, gar.resolution, gar.tacks)


def test_set_edge_length_scales_about_its_anchor_and_keeps_curves():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.new_scene("cloth_gate")
    e.set_edge_length("tunic", "front", 0, 0.5)
    p = e.scene.garments[0].panels[0]
    assert p.outline[0] == pytest.approx((0.0, 0.0)) and p.outline[1] == pytest.approx((0.5, 0.0))
    e.bend_edge("tunic", "front", 0, 0.04)
    e.set_edge_length("tunic", "front", 0, 0.7, anchor="middle")
    p = e.scene.garments[0].panels[0]
    assert E.edge_lengths(p)[0] == pytest.approx(0.7, rel=1e-3)
    assert (p.outline[0][0] + p.outline[1][0]) / 2 == pytest.approx(0.25)  # the middle stayed put
    with pytest.raises(CommandError):
        e.set_edge_length("tunic", "front", 0, -1.0)


def test_seam_stitch_styles_and_overrides_are_checked_and_undo():
    e, g = tunic()
    names = [s["name"] for s in e.list_stitch_styles()["styles"]]
    assert {"thread", "leather_cord", "chain"} <= set(names)
    e.set_seam_stitch(g, 0, style="leather_cord", color=[0.2, 0.1, 0.05], spacing=0.02)
    assert e.scene.garments[0].seams[0].stitch == {"style": "leather_cord", "color": [0.2, 0.1, 0.05], "spacing": 0.02}
    for bad in ({"style": "nope"}, {"style": "thread", "diameter": 1.0}, {"style": "thread", "pattern": "knot"},
                {"style": "none", "color": [1, 0, 0]}):
        with pytest.raises(CommandError):
            e.set_seam_stitch(g, 0, **bad)
    with pytest.raises(CommandError):
        e.set_seam_stitch(g, 99)
    e.set_seam_stitch(g, 0, style="none")
    assert e.scene.garments[0].seams[0].stitch is None
    e.undo()
    assert e.scene.garments[0].seams[0].stitch["style"] == "leather_cord"


def test_fasteners_add_move_restyle_and_remove():
    e, g = tunic()
    styles = e.list_fastener_styles()
    assert set(styles["kinds"]) == {"rivet", "grommet", "stud", "spike", "button"}
    r = e.add_fastener(g, "front", [0.3, 0.3], kind="grommet")
    assert r["fastener"]["name"] == "grommet_1" and r["fastener"]["style"] == "steel_grommet"
    r = e.add_fastener(g, "front", [0.1, 0.2], kind="rivet", style="copper_rivet", to=["back", 0.1, 0.2])
    assert r["fastener"]["to"] == ["back", 0.1, 0.2]
    assert e.add_fastener(g, "back", [5.0, 0.3], kind="stud")["warnings"]  # off the panel: says so
    with pytest.raises(CommandError):
        e.add_fastener(g, "front", [0.2, 0.2], kind="stud", to=["back", 0.1, 0.1])  # only a rivet joins layers
    with pytest.raises(CommandError):
        e.add_fastener(g, "front", [0.2, 0.2], kind="bolt")
    with pytest.raises(CommandError):
        e.add_fastener(g, "front", [0.2, 0.2], name="grommet_1")
    f = e.set_fastener(g, "grommet_1", at=[0.25, 0.35], kind="spike")["fastener"]
    assert f["at"] == [0.25, 0.35] and f["kind"] == "spike" and f["style"] == "black_spike"
    e.set_fastener(g, "rivet_1", to=[])
    assert e._fastener(g, "rivet_1").to is None
    assert [f["name"] for f in e.remove_fastener(g, "stud_1")["fasteners"]] == ["grommet_1", "rivet_1"]
    assert len(e.describe_pattern(g)["fasteners"]) == 2
    with pytest.raises(CommandError):
        e.remove_fastener(g, "stud_1")
    e.undo()
    assert len(e.scene.garments[0].fasteners) == 3


def test_a_grommet_punches_its_hole_in_the_cloth():
    import numpy as np

    e, g = tunic()
    e.add_fastener(g, "front", [0.3, 0.25], kind="grommet", diameter=0.04)
    gar = e.scene.garments[0]
    gm = build_garment(gar.panels, gar.seams, gar.resolution, gar.tacks, gar.fasteners)
    front = gm.rest[gm.vertex_panel == 0]
    centres = gm.rest[gm.triangles[gm.tri_panel == 0]].mean(1)
    half = 0.45 * 0.04 / 2  # the opening: a square 0.45 of the grommet's diameter across
    assert np.abs(centres - [0.3, 0.25]).max(1).min() > half  # no cloth over it
    assert np.abs(front - [0.3, 0.25]).max(1).min() > half * 0.99


def test_fasteners_follow_their_panel_through_transforms_renames_copies_and_removal():
    e, g = tunic()
    e.add_fastener(g, "front", [0.1, 0.2])
    e.add_fastener(g, "back", [0.2, 0.2], to=["front", 0.4, 0.2])
    e.transform_panel(g, "front", flip="u")  # about the outline's centre u = 0.3
    gar = e.scene.garments[0]
    assert (gar.fasteners[0].u, gar.fasteners[0].v) == pytest.approx((0.5, 0.2))
    assert gar.fasteners[1].to[1:] == pytest.approx((0.2, 0.2))
    e.set_panel(g, "front", name="chest")
    gar = e.scene.garments[0]
    assert gar.fasteners[0].panel == "chest" and gar.fasteners[1].to[0] == "chest"
    e.duplicate_panel(g, "chest", "chest2", mirror="u")
    gar = e.scene.garments[0]
    copy = [f for f in gar.fasteners if f.panel == "chest2"]
    assert len(copy) == 1 and copy[0].u == pytest.approx(-0.5)  # mirrored with its panel
    w = e.remove_panel(g, "chest")["warnings"]
    assert any("fastener" in x for x in w)
    assert [f.panel for f in e.scene.garments[0].fasteners] == ["chest2"]  # the rivet tied to chest went too


def test_set_fabric_changes_every_panel_and_how_stiffly_it_bends():
    from orrunfx.cloth import materials as M
    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.scene.scene import Scene

    e = Engine()
    e.new_scene()
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    e.create_object("garment", name="g", panels=[{"name": n, "outline": sq, "material": "cotton"} for n in ("a", "b")])
    assert M.of_panel(e.scene.garments[0].panels[0]) == M.sheet("cotton")
    e.set_fabric("g", material="denim", stiffness=10)
    panels = e.scene.garments[0].panels
    assert [(p.material, p.stiffness) for p in panels] == [("denim", 10.0)] * 2
    assert M.of_panel(panels[0]).bend == pytest.approx(10 * M.sheet("denim").bend)
    assert M.of_panel(panels[0]).stretch == M.sheet("denim").stretch
    back = Scene.from_dict(e.scene.to_dict())
    assert back.garments[0].panels[1].stiffness == 10.0
    e.undo()
    assert e.scene.garments[0].panels[0].material == "cotton"
    for bad in (0, -1, float("nan"), True, "stiff"):
        with pytest.raises(CommandError):
            e.set_fabric("g", stiffness=bad)
