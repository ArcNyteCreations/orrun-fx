# SPDX-License-Identifier: GPL-3.0-or-later
"""Buckle frames and straps threaded through them: shapes, laying and sliding."""

import json

import numpy as np
import pytest

from orrunfx.cloth import hardware as H
from orrunfx.cloth.pattern import lay_strap, strap_length, strip_mesh
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Attachment, Hardware, Keyframe, Scene, Strap



def frame(**kw):
    args = dict(shape="frame", bar=0.005, fixed=True)
    args.update(kw)
    return Hardware("buckle", (0, 0, 1.0), (0.022, 0.01, 0.003), **args)


def closed_volume(v, f):
    """Volume enclosed by a triangle surface, and whether every edge is shared by exactly two faces."""
    edges = {}
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    closed = all(edges.get((b, a), 0) == 1 and n == 1 for (a, b), n in edges.items())
    vol = sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in f) / 6.0
    return vol, closed


# -- shapes (run everywhere) ----------------------------------------------------------------------
@pytest.mark.parametrize("slots", [1, 2])
def test_frame_mesh_is_a_closed_solid_with_the_frames_volume(slots):
    h = frame(slots=slots)
    v, f = H.hardware_mesh(h)
    vol, closed = closed_volume(v, f)
    assert closed
    assert vol == pytest.approx(H.volume(h), rel=1e-9)


@pytest.mark.parametrize("slots", [1, 2])
def test_frame_leaves_its_slots_open(slots):
    h = frame(slots=slots)
    v, f = H.hardware_mesh(h)
    boxes = H.hardware_boxes(h)
    for (x0, x1), (y0, y1) in H.opening(h):
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        # the slot's centre is outside every bar, and no mesh vertex sits inside the slot
        assert all(np.any(np.abs(c - np.array(bc)) > np.array(he)) for bc, he in boxes)
        inside = (v[:, 0] > x0 + 1e-9) & (v[:, 0] < x1 - 1e-9) & (v[:, 1] > y0 + 1e-9) & (v[:, 1] < y1 - 1e-9)
        assert not inside.any()
    assert len(H.opening(h)) == slots


def test_a_bar_has_no_end_face_inside_the_bar_it_joins():
    """Pressed into the joint of prong and frame, cloth is pushed off the prong, not along it (a belt's hole slid off there)."""
    h = frame(slots=1, prong=0.003)
    hx, hy, hz = h.half_extents
    boxes = H.contact_boxes(h)
    assert len(boxes) == len(H.hardware_boxes(h))
    p = np.array([0.0, hy - h.bar - 1e-4, 0.8 * hz])  # in the prong, at its root
    inside = [np.asarray(half) - np.abs(p - np.asarray(c)) for c, half in boxes]
    assert [int(np.argmin(d)) for d in inside if d.min() > 0] == [2]  # out over its top
    lo, hi = np.min([np.subtract(c, e) for c, e in boxes], 0), np.max([np.add(c, e) for c, e in boxes], 0)
    assert np.allclose(hi, [hx, hy, hz]) and np.allclose(lo, [-hx, -hy, -hz])  # no larger outside


def test_box_hardware_is_one_box_with_its_own_volume():
    h = Hardware("weight", (0, 0, 0), (0.02, 0.03, 0.01))
    assert H.hardware_boxes(h) == [((0.0, 0.0, 0.0), (0.02, 0.03, 0.01))]
    assert H.volume(h) == pytest.approx(8 * 0.02 * 0.03 * 0.01)


@pytest.mark.parametrize(
    "kw, words",
    [
        (dict(shape="ring"), "unknown shape"),
        (dict(slots=3), "one or two slots"),
        (dict(bar=0.03), "no opening"),
        (dict(bar=0.0), "no opening"),
        (dict(slots=2, bar=0.007), "no opening"),
    ],
)
def test_bad_frames_are_refused(kw, words):
    with pytest.raises(ValueError, match=words):
        H.check(frame(**kw))


def test_engine_reports_a_bad_frame_as_a_command_error():
    e = Engine()
    with pytest.raises(CommandError, match="no opening"):
        e.create_object("hardware", "buckle", position=[0, 0, 1], half_extents=[0.02, 0.01, 0.003], shape="frame", bar=0.05)
    e.create_object("hardware", "buckle", position=[0, 0, 1], half_extents=[0.02, 0.01, 0.003], shape="frame", bar=0.004)
    assert e.scene.find("buckle").shape == "frame"


# -- laying a strap through a path ---------------------------------------------------------------
PATH = ((0, -0.05, 0.95), (0, -0.05, 0.80), (0, 0.05, 0.80), (0, 0.05, 0.95), (0, 0, 0.985), (0, 0, 1.03))


def test_a_straight_strap_lays_as_before():
    s = Strap("s", (0, 0, 0), (0.3, 0, 0), width=0.02, resolution=0.01)
    m = strip_mesh(s.width, strap_length(s), s.resolution)
    pos = lay_strap(s, m.uv)
    assert np.allclose(pos[:, 0], m.uv[:, 1]) and np.allclose(pos[:, 1], -m.uv[:, 0]) and np.allclose(pos[:, 2], 0)


def test_a_strap_laid_through_a_path_follows_it_unstretched():
    s = Strap("s", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0), resolution=0.01, path=PATH)
    pts = np.array([s.start, *PATH, s.end])
    assert strap_length(s) == pytest.approx(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    m = strip_mesh(s.width, strap_length(s), s.resolution)
    pos = lay_strap(s, m.uv)
    # the width faces x everywhere, and the centre line runs through every path point
    assert np.allclose(pos[:, 0], m.uv[:, 0])
    assert np.allclose(pos[m.edges[0]][:, 1:], [s.start[1:]] * len(m.edges[0]))
    assert np.allclose(pos[m.edges[2]][:, 1:], [s.end[1:]] * len(m.edges[2]))
    # no mesh edge is stretched or compressed by more than the corners' chord shortening
    for tri in m.triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2])):
            rest = np.linalg.norm(m.uv[a] - m.uv[b])
            assert np.linalg.norm(pos[a] - pos[b]) <= rest + 1e-9


def test_a_bad_path_is_refused():
    with pytest.raises(ValueError, match="coincide"):
        lay_strap(Strap("s", (0, 0, 0), (0, 0, 1), path=((0, 0, 0),)), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="along the strap"):
        lay_strap(Strap("s", (0, 0, 0), (0, 0, 1), across=(0, 0, 1)), np.zeros((1, 2)))


def test_frames_and_paths_survive_save_and_load():
    s = Scene()
    s.hardware.append(frame(slots=2))
    s.straps.append(Strap("s", (0, -0.02, 1.0), (0, 0, 1.15), across=(1, 0, 0), path=PATH))
    back = Scene.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.hardware == s.hardware and back.straps == s.straps


@pytest.mark.usefixtures("vulkan")
def test_a_frame_weighs_what_its_bars_do():
    s = Scene()
    s.hardware.append(frame(fixed=False))
    s.straps.append(Strap("s", (0, 0, 1.2), (0, 0, 0.8), width=0.025, across=(1, 0, 0)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        steel = 7850.0
        assert c.hardware_mass("buckle") == pytest.approx(steel * H.volume(frame()), rel=1e-3)
    finally:
        sim.close()


@pytest.mark.usefixtures("vulkan")
def test_fixed_hardware_holds_still():
    s = Scene()
    s.hardware.append(frame())
    s.hardware.append(Hardware("weight", (0.2, 0, 1.0), (0.01, 0.01, 0.01)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        for _ in range(6):
            sim.step(1)
        assert np.allclose(c.hardware_transform("buckle")[:3], (0, 0, 1.0), atol=1e-6)
        assert c.hardware_transform("weight")[2] < 0.99  # a free piece beside it falls
    finally:
        sim.close()


# -- sliding through a buckle --------------------------------------------------------------------
def pulled_strap(side: float = 0.0) -> Scene:
    """A strap through a fixed buckle frame: a hand pulls its top end up 10 cm, a weight hangs on the bottom."""
    s = Scene()
    s.hardware.append(frame())
    s.straps.append(Strap("strap", (0, 0, 1.24), (0, 0, 0.815), width=0.025, across=(1, 0, 0), resolution=0.01))
    s.hardware.append(Hardware("weight", (0, 0, 0.79), (0.02, 0.02, 0.01)))
    keys = [Keyframe(0.0, (0, 0, 1.27)), Keyframe(0.5, (0, 0, 1.27)), Keyframe(1.5, (0, side, 1.37))]
    s.animated_boxes.append(AnimatedBox("hand", (0.02, 0.02, 0.02), keys))
    s.attachments += [Attachment("strap", "start", "hand"), Attachment("strap", "end", "weight")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s


def run(scene: Scene, seconds: float):
    sim = Simulation(scene)
    try:
        c = sim.solvers["cloth"]
        for _ in range(int(seconds * 24)):
            sim.step(1)
        return {n: c.hardware_transform(n)[:3].copy() for n in c.hardware_names()}, c.positions("strap").copy()
    finally:
        sim.close()


def threaded(p: np.ndarray, h: Hardware, reach: float = 1.0) -> np.ndarray:
    """Strap vertices at the buckle's height (and within ``reach`` of it): they must all lie inside its slot."""
    near = (np.abs(p[:, 2] - h.position[2]) < h.half_extents[2] + 0.001) & (np.abs(p[:, 1] - h.position[1]) < reach)
    band = p[near]
    assert len(band), "no part of the strap is at the buckle"
    (x0, x1), (y0, y1) = H.opening(h)[0]
    assert (band[:, 0] > x0).all() and (band[:, 0] < x1).all()
    assert (band[:, 1] > y0).all() and (band[:, 1] < y1).all()
    return band


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("side", [0.0, 0.12])
def test_a_strap_slides_through_a_fixed_buckle_when_pulled(side):
    s = pulled_strap(side)
    hw, p = run(s, 2.0)
    assert np.allclose(hw["buckle"], (0, 0, 1.0), atol=1e-6)  # the buckle stays put
    assert hw["weight"][2] > 0.79 + 0.08  # the pull came through the buckle to the weight
    threaded(p, s.hardware[0])


def cinch(pull: float) -> Scene:
    """A strap loop around a post, threaded back up through a fixed buckle; a hand pulls the tail."""
    s = Scene()
    s.hardware.append(frame())
    s.straps.append(Strap("strap", (0, -0.02, 1.0), (0, 0, 1.15), width=0.025, across=(1, 0, 0), path=PATH))
    s.animated_boxes.append(AnimatedBox("post", (0.03, 0.03, 0.03), [Keyframe(0.0, (0, 0, 0.87))]))
    keys = [Keyframe(0.0, (0, 0, 1.165)), Keyframe(0.3, (0, 0, 1.165)), Keyframe(1.3, (0, 0, 1.165 + pull))]
    s.animated_boxes.append(AnimatedBox("hand", (0.01, 0.01, 0.01), keys))
    s.attachments += [Attachment("strap", "start", "world"), Attachment("strap", "end", "hand")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s


@pytest.mark.usefixtures("vulkan")
def test_pulling_the_tail_cinches_a_loop_around_a_post():
    s = cinch(0.16)
    _, p = run(s, 2.0)
    post_bottom = 0.87 - 0.03
    # the loop came up snug under the post (it starts 4 cm below it and sags further under gravity)
    assert post_bottom - 0.008 < p[:, 2].min() < post_bottom
    threaded(p, s.hardware[0], reach=0.015)  # the pinned start sits beside the buckle, 2 cm out


@pytest.mark.usefixtures("vulkan")
def test_an_attachment_can_hold_a_line_across_a_panel():
    from orrunfx.scene.scene import Garment, Panel
    from orrunfx.solvers.cloth_unified import UnifiedClothSolver

    s = Scene()
    s.add(Garment("g", [Panel("p", [(0.0, 0.0), (0.4, 0.0), (0.4, 0.1), (0.0, 0.1)], position=(0, 0, 1.0))], [], resolution=0.02))
    c = UnifiedClothSolver()
    c.build(s, "cpu")
    o = c.objects["g"]
    ids = c.select("g", "p:@0.5")
    u = o["rest_uv"][np.array(ids) - o["start"], 0]
    v = o["rest_uv"][np.array(ids) - o["start"], 1]
    assert np.allclose(u, 0.2, atol=0.006) and np.ptp(v) >= 0.06  # a line across the middle, edge to edge
    with pytest.raises(ValueError, match="share"):
        c.select("g", "p:@1.5")


@pytest.mark.usefixtures("vulkan")
def test_a_scene_with_only_a_buckle_reports_its_stats():
    """ui-stress seed 30015: cloth hardware with no cloth beside it has no particle array, and the scene stats
    (asked after every build) crashed reading it."""
    s = Scene()
    s.hardware.append(frame())
    sim = Simulation(s)
    try:
        stats = sim.stats()["cloth"]
        assert stats["objects"] == {} and "buckle" in stats["hardware"]
    finally:
        sim.close()


def test_box_mesh_is_closed_outward_and_fills_the_box():
    v, f = H.box_mesh((0.1, 0.2, 0.3))
    vol, closed = closed_volume(v, f)
    assert v.shape == (8, 3) and f.shape == (12, 3) and closed
    assert vol == pytest.approx(8 * 0.1 * 0.2 * 0.3)
