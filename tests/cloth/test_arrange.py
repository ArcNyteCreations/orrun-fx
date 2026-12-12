# SPDX-License-Identifier: GPL-3.0-or-later
"""Arrangement points and arrange_panel: where panels start on the body before sewing."""

import numpy as np
import pytest

from orrunfx.cloth import arrange as A
from orrunfx.cloth import edit as E
from orrunfx.core.commands import CommandError, Engine


def _tube(c0, c1, rx, ry=None, n=40, m=30):
    c0, c1 = np.array(c0, float), np.array(c1, float)
    a = c1 - c0
    length = np.linalg.norm(a)
    a /= length
    t = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    t /= np.linalg.norm(t)
    b = np.cross(a, t)
    th, s = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 1, m), indexing="ij")
    ry = ry or rx
    return (c0 + np.outer(s.ravel() * length, a) + np.outer(rx * np.cos(th.ravel()), t)
            + np.outer(ry * np.sin(th.ravel()), b))  # fmt: skip


def human() -> np.ndarray:
    """A stick-figure body in A pose: elliptic torso, neck, head, legs, arms hanging out and down."""
    return np.concatenate([
        _tube((0, 0, 0.95), (0, 0, 1.45), 0.17, 0.11, m=40),
        _tube((0, 0, 1.45), (0, 0, 1.55), 0.06),
        _tube((0, 0, 1.55), (0, 0, 1.75), 0.10),
        _tube((0.09, 0, 0.93), (0.10, 0, 0.05), 0.065, m=50),
        _tube((-0.09, 0, 0.93), (-0.10, 0, 0.05), 0.065, m=50),
        _tube((0.21, 0, 1.40), (0.45, 0, 0.95), 0.045, m=40),
        _tube((-0.21, 0, 1.40), (-0.45, 0, 0.95), 0.045, m=40),
    ])  # fmt: skip


def test_regions_of_a_human_body():
    regs = {r.name: r for r in A.regions(human())}
    assert set(regs) == {"torso", "neck", "leg_l", "leg_r", "arm_l", "arm_r"}
    torso = regs["torso"]
    assert torso.half_x == pytest.approx(0.17, abs=0.02) and torso.half_y == pytest.approx(0.11, abs=0.02)
    assert torso.centre[2] == pytest.approx(1.45, abs=0.03)
    for side, sign in (("l", 1), ("r", -1)):
        leg, arm = regs[f"leg_{side}"], regs[f"arm_{side}"]
        assert leg.radius == pytest.approx(0.065, abs=0.01) and leg.axis[2] > 0.95  # up the leg
        assert arm.radius == pytest.approx(0.045, abs=0.01)
        assert arm.axis[2] > 0.5 and arm.axis[0] * sign < -0.3  # up the arm, in towards the shoulder
        assert arm.centre[0] * sign > 0.15  # the arm's top is beside the torso, on its own side


def test_points_face_out_and_sit_on_the_body_cylinders():
    pts = A.arrangement_points(A.regions(human()), gap=0.03)
    names = {p["name"]: p for p in pts}
    front = names["torso_front_chest"]
    assert np.allclose(front["normal"], (0, -1, 0)) and np.allclose(front["up"], (0, 0, 1))
    assert front["surface"][1] == pytest.approx(-(0.11 + 0.03), abs=0.02)  # flat start: gap off the chest
    assert names["torso_left_waist"]["normal"][0] > 0.99  # the body's left is +x
    for p in pts:
        assert abs(np.dot(p["normal"], p["up"])) < 1e-9  # facing square to the body part
        assert np.linalg.norm(p["position"] - p["centre"]) == pytest.approx(p["radius"])
    assert {"arm_l_outer_upper", "leg_r_inner_lower", "neck_front"} <= set(names)


def test_a_box_torso_gets_torso_and_neck_points():
    e = Engine()
    e.new_scene("cloth_gate")
    r = e.arrangement_points()
    assert r["body"] == ["torso", "neck"]
    regions = {p["region"] for p in r["points"]}
    assert regions == {"torso", "neck"}


def test_arrange_panel_puts_the_panel_centre_on_the_point_facing_out():
    from orrunfx.cloth.pattern import build_garment

    e = Engine()
    e.new_scene("cloth_gate")
    def drawn_left():  # where the panel's left side is drawn in the 2D window
        d = e.describe_pattern("tunic")["panels"][0]
        return d["layout"][0] + min(u for u, _ in d["outline"])

    before = drawn_left()
    pts = {p["name"]: p for p in e.arrangement_points()["points"]}
    r = e.arrange_panel("tunic", "front", "torso_front_chest")
    assert r["warnings"] == []
    assert drawn_left() == pytest.approx(before)  # the 2D window keeps the panel where it was
    g = e.scene.garments[0]
    mesh = build_garment(g.panels, g.seams, g.resolution, g.tacks)
    mine = mesh.positions[mesh.vertex_panel == 0]
    target = np.asarray(pts["torso_front_chest"]["position"])
    centre_v = (mine[:, 2].min() + mine[:, 2].max()) / 2
    assert centre_v == pytest.approx(target[2], abs=0.02)
    # its middle is nearest the viewer, on the point's cylinder (widened so it wraps at most 0.9 pi)
    assert mine[:, 1].min() == pytest.approx(-g.panels[0].wrap_radius, abs=0.01)
    assert g.panels[0].wrap_radius >= pts["torso_front_chest"]["radius"]
    assert mine[:, 1].max() > target[1] + 0.05  # its sides curl back round the body
    assert g.panels[0].wrap_radius > 0.15


def test_front_and_back_wrap_without_touching_and_sew():
    e = Engine()
    e.new_scene("cloth_gate")
    for panel, point in (("front", "torso_front_chest"), ("back", "torso_back_chest")):
        assert e.arrange_panel("tunic", panel, point)["warnings"] == []


def test_flat_and_offset_and_touching_warning():
    e = Engine()
    e.new_scene("cloth_gate")
    p0 = e.arrange_panel("tunic", "front", "torso_front_waist", wrap=False)["panel"]
    assert p0["wrap_radius"] == 0
    p1 = e.arrange_panel("tunic", "front", "torso_front_waist", wrap=False, offset=0.1)["panel"]
    assert p1["position"][2] == pytest.approx(p0["position"][2] + 0.1)
    r = e.arrange_panel("tunic", "back", "torso_front_waist", wrap=False)  # both on the same spot
    assert any("touching front" in w for w in r["warnings"])


def test_arrange_refuses_unknown_points_and_bodiless_scenes_and_undoes():
    e = Engine()
    e.new_scene("cloth_gate")
    with pytest.raises(CommandError, match="no arrangement point"):
        e.arrange_panel("tunic", "front", "elbow_patch")
    old = e.describe_pattern("tunic")["panels"][0]
    e.arrange_panel("tunic", "front", "torso_front_hip")
    e.undo()
    assert e.describe_pattern("tunic")["panels"][0] == old
    e.delete_object("torso")
    e.delete_object("neck")
    with pytest.raises(CommandError, match="no body"):
        e.arrangement_points()


def test_recentre_keeps_everything_on_the_panel_together():
    e = Engine()
    e.new_scene("cloth_gate")
    e.add_hole("tunic", "front", [0.3, 0.3], 0.02)
    e.set_panel("tunic", "front", layout=[1.0, 2.0])
    g = e.scene.garments[0]
    p = g.panels[0]
    hole_rel = np.subtract(p.holes[0][:2], p.outline[0])
    cv = E.recentre_panel(g, "front")
    xs = np.asarray(p.outline)[:, 0]
    assert xs.min() == pytest.approx(-xs.max())
    assert np.allclose(np.subtract(p.holes[0][:2], p.outline[0]), hole_rel)
    assert p.layout[0] == pytest.approx(1.0 + 0.3) and cv == pytest.approx(0.3, abs=0.06)


def test_seam_rungs_pair_the_points_sewing_joins():
    a = np.array([[0.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [1.0, 1.0]])
    straight = E.seam_rungs(a, b, reverse=False, count=4)
    assert np.allclose(straight[:, 0, 1], straight[:, 1, 1])  # level rungs: no twist
    crossed = E.seam_rungs(a, b, reverse=True, count=4)
    assert np.allclose(crossed[:, 1, 1], 1 - crossed[:, 0, 1])  # a's start meets b's end: the rungs cross
