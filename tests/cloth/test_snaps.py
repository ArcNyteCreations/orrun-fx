# SPDX-License-Identifier: GPL-3.0-or-later
"""Snaps: two points that join at a set time or when they meet, hold, and can let go again."""

from dataclasses import replace

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Scene, Snap, Strap
from orrunfx.cloth.snaps import SNAP_GAP, SnapSet


def strap(name: str, start, end) -> Strap:
    return Strap(name, start, end, width=0.02, material="nylon_webbing", resolution=0.01, across=(0, 1, 0))


def pair(snap: Snap) -> Scene:
    """Two straps hanging side by side, 6 cm apart, with a snap between their free ends."""
    s = Scene()
    for name, x in (("left", -0.03), ("right", 0.03)):
        s.straps.append(strap(name, (x, 0, 1.0), (x, 0, 0.7)))
        s.attachments.append(Attachment(name, "start", "world"))
    s.snaps.append(snap)
    return s


def test_a_snap_closes_at_a_steady_pace_from_where_it_engaged():
    snaps = SnapSet([Snap("clasp", "a", "", "b", "", engage_time=0.5, release_time=1.0, stiffness=800.0)])
    apart = np.array([[0.051, 0.0, 0.0]])
    snaps.look(0.4, apart)
    assert snaps.springs(0.4)[1][0] == 0.0 and snaps.busy(0.45, 0.1) and not snaps.busy(0.1, 0.1)
    snaps.look(0.5, apart)
    rest, k = snaps.springs(0.5)
    assert rest[0] == pytest.approx(0.051) and k[0] == 800.0  # it engages without a jolt
    assert snaps.springs(0.55)[0][0] == pytest.approx(0.026)
    assert snaps.springs(0.7)[0][0] == pytest.approx(SNAP_GAP) and not snaps.busy(0.7, 0.1)
    assert snaps.springs(1.0)[1][0] == 0.0 and snaps.state("clasp", 1.0, 0.0)["released"]


def test_a_snap_catches_halves_that_pass_each_other_between_two_looks():
    snaps = SnapSet([Snap("clasp", "a", "", "b", "", distance=0.005)])
    snaps.look(0.0, [[0.05, 0.0, 0.004]])
    assert not snaps.shut
    snaps.look(0.1, [[-0.05, 0.0, 0.004]])
    assert snaps.shut["clasp"][0] == 0.1
    late = SnapSet([Snap("clasp", "a", "", "b", "", distance=0.005, release_time=0.05)])
    late.look(0.1, [[0.0, 0.0, 0.0]])
    assert late.missed == {"clasp"} and not late.shut  # its time to open came first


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


@pytest.mark.parametrize("stiffness", [2000.0, 60000.0])
def test_a_timed_snap_shuts_holds_and_lets_go(vulkan, stiffness):
    sim = Simulation(pair(Snap("clasp", "left", "end", "right", "end", engage_time=0.5, release_time=1.25, stiffness=stiffness)))
    try:
        c = sim.solvers["cloth"]
        sim.step(8)  # 1/3 s: still open
        st = c.snap_state("clasp")
        assert not st["engaged"] and st["gap"] == pytest.approx(0.06, abs=0.002)
        sim.step(16)  # 1 s: shut
        st = c.snap_state("clasp")
        assert st["engaged"] and st["engaged_at"] == pytest.approx(0.5)
        assert st["gap"] == pytest.approx(c.snaps.touch, abs=3e-4)
        sim.step(12)  # 1.5 s: let go, the straps swing apart again
        st = c.snap_state("clasp")
        assert st["released"] and not st["engaged"]
        assert st["gap"] > 0.02
    finally:
        sim.close()


@pytest.mark.slow
def test_a_buttoned_front_is_free_to_move_and_opens(vulkan):
    """The shot starts with the front shut, its halves a millimetre apart: there a snap's own edges must not jam on each other.
    The front alone, hung by its shoulders: a whole coat has to be sewn first, which took minutes."""
    from orrunfx.scene.scene import Fastener, Garment, Panel

    def half(name, left, right, y):
        outline = [(left, 0), (right, 0), (right, 0.4), (left, 0.4)]
        return Panel(name, outline, position=(0, y, 0.8), rotation=(90, 0, 0), material="wool")

    buttons = [Fastener(f"button{i}", panel="over", u=0.0, v=v, to=("under", 0.0, v)) for i, v in enumerate((0.35, 0.2, 0.05))]
    g = Garment("front", [half("under", -0.2, 0.02, 0.0), half("over", -0.02, 0.2, -0.001)], resolution=0.04, sew_time=0.0, fasteners=buttons)
    g.closures = [{"name": "front", "kind": "buttons", "fasteners": [f.name for f in buttons]}]
    e = Engine()
    e.scene.garments.append(g)
    e.scene.attachments += [Attachment("front", "under:3", "world"), Attachment("front", "over:1", "world")]
    e.set_closure("front", opens=[0.2, 0.3])
    e.scene.garments[0].pressure = 1.0  # pushed from inside, so that it swings open
    try:
        e.build()
        c = e.sim.solvers["cloth"]
        start = np.array(c.positions("front"))
        e.step(4)
        assert np.abs(c.positions("front") - start).max() > 0.005
        # the halves rest on each other, 3 mm of wool apart; a snap that has let go stands 13 mm open and more
        assert max(c.snap_state(n.name)["gap"] for n in e.scene.snaps) < 0.003 + 0.002
        e.step(8)
        assert min(c.snap_state(n.name)["gap"] for n in e.scene.snaps) > 0.03
    finally:
        e.sim.close()


def test_a_snap_shuts_when_a_swinging_strap_meets_its_other_half(vulkan):
    s = Scene()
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
        assert st["gap"] == pytest.approx(c.snaps.touch, abs=3e-4)
        sim.step(12)  # and it stays shut while the pair swings on
        assert c.snap_gap("clasp") == pytest.approx(c.snaps.touch, abs=3e-4)
    finally:
        sim.close()


def test_a_snap_holds_with_its_stiffness(vulkan):
    """A strap hanging from a soft snap pulls it further open than one hanging from a firm snap."""
    gaps = {}
    for k in (2000.0, 1.0):
        s = Scene()
        s.straps.append(replace(strap("top", (0, 0, 1.0), (0, 0, 0.7)), resolution=0.02))
        s.straps.append(replace(strap("low", (0, 0, 0.69), (0, 0, 0.39)), resolution=0.02))
        s.attachments.append(Attachment("top", "start", "world"))
        s.snaps.append(Snap("clasp", "top", "end", "low", "start", engage_time=0.0, stiffness=k))
        sim = Simulation(s)
        try:
            c = sim.solvers["cloth"]
            sim.step(18)
            seen = []
            for _ in range(18):  # it still bounces a little: the middle of two whole bounces (2 pi sqrt(m / k) = 9 frames)
                sim.step(1)
                seen.append(c.snap_gap("clasp") - c.snaps.touch)
            gaps[k] = sum(seen) / len(seen)
            o = c.objects["low"]
            weight = 9.81 * c.model.particle_mass.numpy()[o["start"] : o["start"] + o["count"]].sum()
        finally:
            sim.close()
    assert gaps[2000.0] < 2.5e-4  # a firm snap gives next to nothing
    assert gaps[1.0] == pytest.approx(weight / 1.0, rel=0.1)  # a very soft one as far as the strap's weight pulls it


def test_a_snap_catches_a_garments_corner_up_after_it_is_sewn(vulkan):
    from orrunfx.scene.scene import Garment, Panel

    sheet = Panel("sheet", [(-0.2, 0), (0.2, 0), (0.2, 0.4), (-0.2, 0.4)], position=(0, 0, 0.8), rotation=(90, 0, 0))
    s = Scene()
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
        # its corner folded against the hem, with a slack fold or two of the drape caught between the halves, askew. Which folds differs
        # with the start: nudged by micrometres it closes to 2 to 11 mm (12-28, the same before and after the solver got faster)
        assert st["engaged"] and st["gap"] < 6 * c.snaps.touch
    finally:
        sim.close()


def test_a_charm_snapped_to_a_strap_hangs_from_it(vulkan):
    from orrunfx.scene.scene import Hardware

    s = Scene()
    s.straps.append(strap("cord", (0, 0, 1.0), (0, 0, 0.7)))
    s.attachments.append(Attachment("cord", "start", "world"))
    s.hardware.append(Hardware("charm", position=(0, 0, 0.68), half_extents=(0.01, 0.01, 0.01), material="steel"))
    s.snaps.append(Snap("clip", "cord", "end", "charm", engage_time=0.0, release_time=0.75))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(12)
        z = c.hardware_transform("charm")[2]
        assert z == pytest.approx(0.69, abs=0.015)  # half a second on, it has not fallen
        assert c.snap_gap("clip") < 2 * c.snaps.touch
        sim.step(12)  # let go at 0.75 s: by 1 s it has dropped a few centimetres
        assert c.hardware_transform("charm")[2] < z - 0.02
    finally:
        sim.close()


def test_a_snap_from_the_start_tacks_one_garment_to_another(vulkan):
    """Marvelous Designer's tack between two garments: a snap engaged at 0 s, here a lining caught to its shell."""
    from orrunfx.scene.scene import Garment, Panel

    def sheet(name, y):
        p = Panel("sheet", [(-0.15, 0), (0.15, 0), (0.15, 0.3), (-0.15, 0.3)], position=(0, y, 0.7), rotation=(90, 0, 0))
        return Garment(name, [p], [], resolution=0.04, sew_time=0.3)

    s = Scene()
    s.garments += [sheet("shell", 0.0), sheet("lining", 0.03)]
    for name in ("shell", "lining"):
        s.attachments.append(Attachment(name, "sheet:2", "world"))
    s.snaps.append(Snap("hem", "shell", "sheet:0:3", "lining", "sheet:0:3", engage_time=0.0))
    sim = Simulation(s)
    try:
        sim.step(24)
        c = sim.solvers["cloth"]
        assert c.snap_state("hem")["engaged"]
        assert c.snap_gap("hem") < 3 * c.snaps.touch  # the hems are caught together, the layers still apart elsewhere
    finally:
        sim.close()


def test_a_point_a_free_piece_holds_takes_no_snap_to_another(vulkan):
    from orrunfx.scene.scene import Hardware

    s = Scene()
    s.straps.append(strap("band", (0.0, 0.0, 1.0), (0.0, 0.0, 0.7)))
    s.hardware.append(Hardware("ring", position=(0, 0, 0.7), half_extents=(0.01, 0.01, 0.01), material="steel"))
    s.hardware.append(Hardware("charm", position=(0, 0, 0.66), half_extents=(0.01, 0.01, 0.01), material="steel"))
    s.attachments.append(Attachment("band", "end", "ring"))
    s.snaps.append(Snap("clip", "band", "end", "charm"))
    with pytest.raises(ValueError, match="held by something already"):
        Simulation(s)
