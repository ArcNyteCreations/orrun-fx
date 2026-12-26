# SPDX-License-Identifier: GPL-3.0-or-later
"""Snaps: two points that join at a set time or when they meet, hold, and can let go again."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Scene, Snap, Strap
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def strap(name: str, start, end) -> Strap:
    return Strap(name, start, end, width=0.02, material="nylon_webbing", resolution=0.01, across=(0, 1, 0))


def pair(snap: Snap, backend: str = "zozo") -> Scene:
    """Two straps hanging side by side, 6 cm apart, with a snap between their free ends."""
    s = Scene()
    s.settings.cloth_backend = backend
    for name, x in (("left", -0.03), ("right", 0.03)):
        s.straps.append(strap(name, (x, 0, 1.0), (x, 0, 0.7)))
        s.attachments.append(Attachment(name, "start", "world"))
    s.snaps.append(snap)
    return s


def test_a_snaps_arms_lie_square_in_the_cloth_clear_of_the_other_half():
    # cloth in the y-z plane, its neighbours not square to each other; the second half lies in that plane too
    start = np.array([(0.0, 0.0, 1.0), (0.0, 0.01, 1.0), (0.0, 0.007, 0.993), (0.0, -0.02, 1.0)])
    arms = Z._snap_arms(start, Z._snap_turn([start]), 0.004)
    assert np.allclose(arms.sum(axis=1), 1.0)
    p, q = arms @ start[:3] - start[0]
    assert np.linalg.norm(p) == pytest.approx(0.004) and np.linalg.norm(q) == pytest.approx(0.004)
    assert abs(p @ q) < 1e-12 and abs(p[0]) < 1e-12 and abs(q[0]) < 1e-12
    to_b = start[3] - start[0]
    for arm in (p, q):  # neither arm points at the second half: both triangles have width
        assert np.linalg.norm(np.cross(arm, to_b)) > 0.3 * 0.004 * 0.02


def test_a_snaps_rest_shape_is_drawn_from_where_it_engaged_to_shut():
    shape = np.array([(0.0, 0.0, 1.0), (0.0, 0.01, 1.0), (0.0, 0.0, 0.99), (0.03, 0.005, 0.96)])
    arms = Z._snap_arms(shape, 0.0, 0.004)
    open_, shut = Z._snap_rest(shape, arms)
    assert np.allclose(open_[[0, 3]], shape[[0, 3]])  # it engages without a jolt: at rest in the shape it has
    assert np.allclose(open_[1:3], [(0, 0.004, 1.0), (0, 0, 0.996)])
    assert np.allclose(shut[:3], open_[:3])  # the first half's cloth keeps its shape
    assert np.allclose(np.abs(shut[3] - shut[0]), (Z.SNAP_GAP, 0, 0))  # the second half sits just off it, square to the cloth


def test_a_snap_engaging_edge_on_never_has_a_flat_rest_shape():
    shape = np.array([(0.0, 0.0, 1.0), (0.0, 0.01, 1.0), (0.0, 0.0, 0.99), (0.0, -0.02, 1.0)])  # the halves lie in one plane
    open_, _ = Z._snap_rest(shape, Z._snap_arms(shape, Z._snap_turn([shape]), 0.004))
    for k in (1, 2):
        e = np.stack([open_[k] - open_[0], open_[3] - open_[0]], axis=1)
        sv = np.linalg.svd(e, compute_uv=False)
        assert sv[-1] > 0.02 * sv[0]  # ZOZO refuses under 0.01


def test_snaps_survive_save_and_load():
    s = pair(Snap("clasp", "left", "end", "right", "end", distance=0.02, release_time=1.5, stiffness=800.0))
    assert Scene.from_dict(s.to_dict()).snaps == s.snaps


def test_removing_a_strap_removes_its_snaps():
    s = pair(Snap("clasp", "left", "end", "right", "end"))
    s.remove("right")
    assert s.snaps == []


@pytest.mark.parametrize(
    "params, words",
    [
        ({"a": "nobody", "a_where": "end", "b": "right", "b_where": "end"}, "no object named 'nobody'"),
        ({"a": "left", "a_where": "end", "b": "right", "b_where": "end", "distance": 0.0}, "must be positive"),
        ({"a": "left", "a_where": "end", "b": "right", "b_where": "end", "engage_time": 1.0, "release_time": 0.5}, "after it engages"),
    ],
)
def test_bad_snaps_are_refused(params, words):
    c = Engine()
    for name, x in (("left", -0.03), ("right", 0.03)):
        c.create_object("strap", name, start=[x, 0, 1.0], end=[x, 0, 0.7], width=0.02)
    with pytest.raises(CommandError, match=words):
        c.create_object("snap", "clasp", **params)
    made = c.create_object("snap", "clasp", a="left", a_where="end", b="right", b_where="end")
    assert made["name"] == "clasp"


def test_the_vbd_backend_says_snaps_need_zozo():
    with pytest.raises(ValueError, match="snaps need the zozo cloth backend"):
        Simulation(pair(Snap("clasp", "left", "end", "right", "end"), backend="vbd"))


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
@pytest.mark.parametrize("stiffness", [2000.0, 60000.0])  # (a firm one, let go, must not reach the zero stiffness that ZOZO refuses)
def test_a_timed_snap_shuts_holds_and_lets_go(stiffness):
    sim = Simulation(pair(Snap("clasp", "left", "end", "right", "end", engage_time=0.5, release_time=1.25, stiffness=stiffness)))
    try:
        c = sim.solvers["cloth"]
        sim.step(8)  # 1/3 s: still open
        st = c.snap_state("clasp")
        assert not st["engaged"] and st["gap"] == pytest.approx(0.06, abs=0.002)
        sim.step(16)  # 1 s: shut
        st = c.snap_state("clasp")
        assert st["engaged"] and st["engaged_at"] == pytest.approx(0.5)
        assert st["gap"] == pytest.approx(Z.SNAP_GAP, abs=3e-4)
        sim.step(12)  # 1.5 s: let go, the straps swing apart again
        st = c.snap_state("clasp")
        assert st["released"] and not st["engaged"]
        assert st["gap"] > 0.02
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_buttoned_front_is_free_to_move_and_opens(monkeypatch):
    """The shot starts with the front shut, its halves a millimetre apart: there a snap's own edges must not jam on each other."""
    from orrunfx.cloth import worn

    e = Engine()
    e.scene.settings.cloth_backend = "zozo"
    e.dress(outfit={"name": "o", "resolution": 0.05, "pieces": [{"kind": "top", "name": "coat", "material": "wool", "opening": "front", "closure": "buttons",
                                                                 "length": "hip", "sleeves": "none"}]})  # fmt: skip
    g = e.scene.garments[0]
    e.step(int((g.sew_time + 0.2) * 24))
    sewn = np.array(e.sim.solvers["cloth"].positions(g.name))
    e.sim.close()
    e.reset()
    monkeypatch.setattr(worn, "starts", lambda scene: {g.name: {"points": sewn}})
    e.set_closure(g.name, opens=[0.2, 0.3])
    e.scene.garments[0].pressure = 1.0  # pushed from inside, so that it swings open
    try:
        e.step(4)
        c = e.sim.solvers["cloth"]
        assert np.abs(c.positions(g.name) - sewn).max() > 0.005
        assert max(c.snap_state(n.name)["gap"] for n in e.scene.snaps) < 0.004
        e.step(14)
        assert max(c.snap_state(n.name)["gap"] for n in e.scene.snaps) > 0.03
    finally:
        e.sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_snap_shuts_when_a_swinging_strap_meets_its_other_half():
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.straps.append(strap("hang", (0, 0, 1.0), (0, 0, 0.7)))
    s.straps.append(strap("swing", (0.05, 0, 1.0), (0.35, 0, 1.0)))  # held level, lets go and swings down past the other
    for name in ("hang", "swing"):
        s.attachments.append(Attachment(name, "start", "world"))
    s.snaps.append(Snap("clasp", "hang", "end", "swing", "end", distance=0.06))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        assert c.snap_gap("clasp") > 0.4
        sim.step(4)
        assert not c.snap_state("clasp")["engaged"]  # still far apart
        sim.step(20)
        st = c.snap_state("clasp")
        assert st["engaged"] and 0.1 < st["engaged_at"] < 0.6
        assert st["gap"] == pytest.approx(Z.SNAP_GAP, abs=3e-4)
        sim.step(12)  # and it stays shut while the pair swings on
        assert c.snap_gap("clasp") == pytest.approx(Z.SNAP_GAP, abs=3e-4)
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_snap_holds_with_its_stiffness():
    """A strap hanging from a soft snap pulls it further open than one hanging from a firm snap."""
    gaps = {}
    for k in (2000.0, 1.0):
        s = Scene()
        s.settings.cloth_backend = "zozo"
        s.straps.append(strap("top", (0, 0, 1.0), (0, 0, 0.7)))
        s.straps.append(strap("low", (0, 0, 0.69), (0, 0, 0.39)))
        s.attachments.append(Attachment("top", "start", "world"))
        s.snaps.append(Snap("clasp", "top", "end", "low", "start", engage_time=0.0, stiffness=k))
        sim = Simulation(s)
        try:
            sim.step(24)
            c = sim.solvers["cloth"]
            gaps[k] = c.snap_gap("clasp") - Z.SNAP_GAP
            o = c.objects["low"]
            assert c._x[o["start"] : o["start"] + o["count"], 2].min() > 0.39  # it hangs, it has not dropped
        finally:
            sim.close()
    assert gaps[2000.0] < 2.5e-4  # a firm snap gives next to nothing
    assert 3.5e-4 < gaps[1.0] < 2e-3  # a very soft one, some of a millimetre (it stiffens as it opens)


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_snap_catches_a_garments_corner_up_after_it_is_sewn():
    from orrunfx.scene.scene import Garment, Panel

    sheet = Panel("sheet", [(-0.2, 0), (0.2, 0), (0.2, 0.4), (-0.2, 0.4)], position=(0, 0, 0.8), rotation=(90, 0, 0))
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.garments.append(Garment("drape", [sheet], [], resolution=0.04, sew_time=0.3, shrink_weft=0.95))
    s.attachments.append(Attachment("drape", "sheet:2", "world"))
    s.snaps.append(Snap("stud", "drape", "sheet:0:0", "drape", "sheet:2:5", engage_time=0.6))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(12)
        assert c.snap_gap("stud") > 0.3  # the corner still hangs
        sim.step(30)
        st = c.snap_state("stud")
        assert st["engaged"] and st["gap"] == pytest.approx(Z.SNAP_GAP, abs=5e-4)
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_charm_snapped_to_a_strap_hangs_from_it():
    from orrunfx.scene.scene import Hardware

    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.straps.append(strap("cord", (0, 0, 1.0), (0, 0, 0.7)))
    s.attachments.append(Attachment("cord", "start", "world"))
    s.hardware.append(Hardware("charm", position=(0, 0, 0.68), half_extents=(0.01, 0.01, 0.01), material="steel"))
    s.snaps.append(Snap("clip", "cord", "end", "charm", engage_time=0.0, release_time=0.75))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        o = c.objects["charm"]
        sim.step(12)
        z = c._x[o["start"] : o["start"] + o["count"], 2].mean()
        assert z == pytest.approx(0.69, abs=0.015)  # half a second on, it has not fallen
        assert c.snap_gap("clip") < 2 * Z.SNAP_GAP
        sim.step(12)  # let go at 0.75 s: by 1 s it has dropped a few centimetres
        assert c._x[o["start"] : o["start"] + o["count"], 2].mean() < z - 0.02
    finally:
        sim.close()


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_snap_from_the_start_tacks_one_garment_to_another():
    """Marvelous Designer's tack between two garments: a snap engaged at 0 s, here a lining caught to its shell."""
    from orrunfx.scene.scene import Garment, Panel

    def sheet(name, y):
        p = Panel("sheet", [(-0.15, 0), (0.15, 0), (0.15, 0.3), (-0.15, 0.3)], position=(0, y, 0.7), rotation=(90, 0, 0))
        return Garment(name, [p], [], resolution=0.04, sew_time=0.3)

    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.garments += [sheet("shell", 0.0), sheet("lining", 0.03)]
    for name in ("shell", "lining"):
        s.attachments.append(Attachment(name, "sheet:2", "world"))
    s.snaps.append(Snap("hem", "shell", "sheet:0:3", "lining", "sheet:0:3", engage_time=0.0))
    sim = Simulation(s)
    try:
        sim.step(24)
        c = sim.solvers["cloth"]
        assert c.snap_state("hem")["engaged"]
        assert c.snap_gap("hem") < 3 * Z.SNAP_GAP  # the hems are caught together, the layers still apart elsewhere
    finally:
        sim.close()
