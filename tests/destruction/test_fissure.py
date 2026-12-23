# SPDX-License-Identifier: GPL-3.0-or-later
"""A crack that runs through the ground along a path (destruction/fissure.py; docs/plans/destruction-film.md F1-F5)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from orrunfx.destruction import build, fissure
from orrunfx.scene.scene import Breakable, RigidBox, Scene

FPS = 24.0
F = fissure.Fissure(((-1.6, 0.0, 0.0), (0.0, 0.35, 0.0), (1.6, -0.2, 0.0)), start=2, speed=16.0, ease=0.05, width=0.3, branches=2)


def ground(f=F, **kw) -> Breakable:
    return Breakable("ground", (0.0, 0.0, -0.15), (2.2, 1.6, 0.15), pieces=1, seed=4, detail=0.0, fissure=fissure.text(f), **kw)


def test_the_text_reads_back_and_bad_ones_say_why():
    assert fissure.parse(fissure.text(F)) == F and fissure.parse("") is None
    for bad, why in (('{"path": [[0,0,0]]}', "two"), ("{", "JSON"), ('{"path": [[0,0,0],[1,0,0]], "speed": 0}', "speed"),
                     ('{"path": [[0,0,0],[1,0,0]], "wide": 1}', "only"), ('{"path": [[0,0,0],[0,0,1]]}', "same place"),
                     ('{"path": [[0,0,0],[1,0,0]], "lift": -1}', "lift")):
        with pytest.raises(ValueError, match=why):
            fissure.parse(bad)


def test_the_crack_starts_at_the_foot_and_ends_on_the_target():
    for seed in range(5):
        main = fissure.lines(F, seed)[0]
        assert main.at[0] == pytest.approx(F.path[0][:2], abs=1e-9)
        assert main.at[-1] == pytest.approx(F.path[-1][:2], abs=1e-9)
        c = fissure.curve(F.path, 0.02)[:, :2]
        off = [np.linalg.norm(c - p, axis=1).min() for p in main.at]
        assert max(off) <= F.jag * F.width + 0.01
        for p in F.path:  # the drawn curve goes through every point
            assert np.linalg.norm(c - p[:2], axis=1).min() < 0.02


def test_the_front_keeps_to_its_speed():
    s = np.linspace(0, 5, 501)
    t = fissure.travel(F, 5.0, s)
    assert (np.diff(t) > 0).all()
    v = np.diff(s) / np.diff(t)
    assert v[250] == pytest.approx(F.speed, rel=1e-6) and v[0] < 0.5 * F.speed and v[-1] < 0.5 * F.speed
    assert t[-1] == pytest.approx(5.0 / F.speed + F.ease, rel=1e-9)
    short = fissure.travel(F, 0.1, np.linspace(0, 0.1, 11))
    assert (np.diff(short) > 0).all() and np.isfinite(short).all()


@pytest.mark.usefixtures("vulkan")
def test_ground_opens_where_the_front_has_been_and_nowhere_else():
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    br = ground(shards=200.0)
    build.check(br)
    s.breakables.append(br)
    s.rigid_boxes.append(RigidBox("far", (4.0, 0.0, 0.1), (0.1, 0.1, 0.1)))  # on the floor beside the ground
    r = SlangRigidSolver()
    r.build(s, "cpu")
    fr = r.breakables[0].fracture
    c = np.array([p.centre for p in fr.pieces])
    cue = fissure.cues(F, br.seed, fr, FPS)
    h, per = 1 / 1152, 48
    core, first = r.core, r.breakables[0].first_body
    x0 = core.read("x").reshape(-1, 3)[first:first + len(c)]
    r.step_many(h, 2 * per - 2)
    held = lambda: core.read("held", np.int32)[first:first + len(c)] & 8  # noqa: E731
    assert held().all() and not r.glue.broken_mask().any()  # F4: nothing before its frame
    r.step_many(h, 2 + 4)
    foot = np.linalg.norm(c[:, :2] - F.path[0][:2], axis=1)
    assert not held()[np.argmin(foot)]  # and the ground there cracks on it
    for _ in range(4):
        r.step_many(h, 24)
        now = float(core.read("clock")[0])
        assert np.array_equal(held() == 0, cue.piece < now + 1e-5)  # F1: as far as the front is, to a piece
    r.step_many(h, 10 * per)
    x = core.read("x").reshape(-1, 3)[first:first + len(c)]
    never = ~np.isfinite(cue.piece)
    assert never.any() and np.array_equal(x[never], x0[never])  # F3
    main = fissure.lines(F, br.seed)[0]
    away = np.linalg.norm(c[:, None, :2] - main.at[None], axis=2).min(1)
    assert away[never].min() > 0.3 * F.width
    # it opened: the middle fell below the ground's underside, along all of the path up to the target
    fell = c[(x0[:, 2] - x[:, 2]) > 0.15]
    assert len(fell) > 8
    u = (fell[:, 0] - F.path[0][0]) / (F.path[-1][0] - F.path[0][0])
    assert u.min() < 0.15 and u.max() > 0.8
    assert x[:, 2].min() > -0.3 - F.pit - 0.2 and np.isfinite(x).all()
    far = core.read("x").reshape(-1, 3)[0]
    assert far == pytest.approx([4.0, 0.0, 0.1], abs=5e-3)  # the floor round it still holds
    assert r.shards.counts()["chunks"] > 100


@pytest.mark.usefixtures("vulkan")
def test_let_go_there_is_only_physics():
    """F5: once let go a piece flies as anything does."""
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    s.breakables.append(ground(replace(F, branches=0)))
    r = SlangRigidSolver()
    r.build(s, "cpu")
    cue = fissure.cues(replace(F, branches=0), 4, r.breakables[0].fracture, FPS)
    r.core.statics, late = r.core.statics, np.flatnonzero(np.isfinite(cue.piece))
    lone = late[np.argmax(cue.kick[late, 2])]
    core = r.core
    keep = core.read("held", np.int32)
    keep[:] = 4
    keep[lone] = 8  # that piece alone
    core.write("held", keep, np.int32)
    core.write("broken", np.ones(core.nbond), np.int32)
    core.held0 = keep
    n = int(np.ceil(cue.piece[lone] * 1152)) + 20
    r.step_many(1 / 1152, n)
    t = float(core.read("clock")[0]) - np.floor(cue.piece[lone] * 1152) / 1152
    v = core.read("v").reshape(-1, 6)[lone]
    assert v[:3] == pytest.approx(cue.kick[lone, :3] - [0, 0, 9.81 * t], abs=0.02)


def test_spots_weaken_and_add_pieces():
    b = Breakable("w", (0, 0, 0.5), (0.5, 0.1, 0.5), pieces=10, anchored=False, detail=0.0)
    w = replace(b, spots='[{"at": [0.3, 0, 0.5], "radius": 0.3, "strength": 0.1, "pieces": 20}]')
    fb, fw = build.break_up(b), build.break_up(w)
    assert len(fw.pieces) > len(fb.pieces) + 10
    for bond, fc in zip(build.bonds_for(w, fw, 0, 0.0), fw.facets, strict=True):
        d = np.linalg.norm(fc.centre - [0.3, 0, 0.5]) / 0.3
        got = bond.tension / (build.material_of(w).tensile * fc.area)
        assert got == pytest.approx(0.1) if d < 0.5 else 0.1 <= got <= 1.0
        if d > 1:
            assert got == pytest.approx(1.0)
    with pytest.raises(ValueError, match="radius"):
        build.check(replace(b, spots='[{"at": [0, 0, 0], "radius": 0}]'))


@pytest.mark.usefixtures("vulkan")
def test_active_from_holds_it_still_until_then():
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    s.breakables.append(Breakable("b", (0, 0, 1.0), (0.2, 0.2, 0.2), pieces=5, anchored=False, active_from=3))
    r = SlangRigidSolver()
    r.build(s, "cpu")
    x0 = r.core.read("x").copy()
    r.step_many(1 / 1152, 3 * 48 - 1)
    assert np.array_equal(r.core.read("x"), x0)
    r.step_many(1 / 1152, 48)
    assert (r.core.read("x").reshape(-1, 3)[:5, 2] < x0.reshape(-1, 3)[:5, 2] - 1e-3).all()


def test_what_waits_and_what_can_break_again_share_a_scene_that_sleeps(vulkan):
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    s.settings.sleep = True
    s.breakables.append(Breakable("b", (0, 0, 1.0), (0.2, 0.2, 0.2), pieces=5, anchored=False, active_from=3, breaks=1, max_pieces=40))
    r = SlangRigidSolver()
    r.build(s, "cpu")
    assert r.core.nb > 5 and len(r.core.cue_body) == r.core.nb  # room for the pieces it may break into
    x0 = r.core.read("x").copy()
    for _ in range(5):
        r.step_many(1 / 1152, 48)
        r.end_frame(1 / 24)
    assert (r.core.read("x").reshape(-1, 3)[:5, 2] < x0.reshape(-1, 3)[:5, 2] - 1e-3).all()  # it was let go, not put to sleep


def test_the_command_makes_a_ground_and_a_curve_that_steers_it():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    r = e.create_fissure(origin=[-2, 0, 0], target=[2, 0.5, 0], start=12, width=0.3)
    b = e.scene.breakables[0]
    f = fissure.parse(b.fissure)
    assert (r["ground"], f.start, f.width) == (b.name, 12, 0.3)
    assert f.path[0] == (-2.0, 0.0, 0.0) and f.path[-1] == pytest.approx((2.0, 0.5, 0.0))
    assert b.position[2] + b.half_extents[2] == pytest.approx(0.0)  # its top is where the curve lies
    e.curve_edit(r["curve"], "move", [3], co=[2, 1.5, 0])  # the target is dragged: the crack follows
    assert fissure.parse(e.scene.breakables[0].fissure).path[-1] == pytest.approx((2.0, 1.5, 0.0))
    e.set_node_param(r["node"], "start", 30.0)
    assert fissure.parse(e.scene.breakables[0].fissure).start == 30
    with pytest.raises(CommandError, match="does not start on"):
        e.curve_edit(r["curve"], "move", [0], co=[-20, 0, 0])
    for _ in range(3):
        e.undo()
    assert not e.scene.breakables


def test_the_command_uses_the_ground_and_curve_there_are():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.create_object("breakable", "street", position=[0, 0, -0.2], half_extents=[3, 2, 0.2])
    e.create_object("breakable", "wall", position=[0, 1.8, 0.5], half_extents=[0.5, 0.1, 0.5])
    c = e.curve_new("path", [[-2, 0, 0], [0, 0.4, 0], [2, 0, 0]])["node"]
    r = e.create_fissure(curve=c, start=5)
    assert r["ground"] == "street" and r["curve"] == c
    assert {b.name: bool(b.fissure) for b in e.scene.breakables} == {"street": True, "wall": False}
    for bad in ({}, {"origin": [0, 0, 0], "target": [0, 0, 1]}, {"curve": "street"}, {"curve": c, "ground": "nope"},
                {"curve": c, "wide": 2}):
        with pytest.raises(CommandError):
            e.create_fissure(name="x", **bad)


def test_the_floor_stays_between_and_beside_the_grounds_that_open(vulkan):
    """The pit is only under the slabs: crates between two of them, and by the side of a turned one, stay on the floor."""
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    for name, x, turn in (("a", -5.0, 45.0), ("b", 5.0, 0.0)):
        path = json.dumps({"path": [[x - 0.5, 0, 0], [x + 0.5, 0, 0]], "start": 100})
        s.breakables.append(Breakable(name, (x, 0, -0.2), (1.0, 1.0, 0.2), rotation=(0, 0, turn), pieces=1, fissure=path))
    s.rigid_boxes += [RigidBox("mid", (0, 0, 0.21), (0.2, 0.2, 0.2)), RigidBox("beside", (-6.15, 1.15, 0.21), (0.2, 0.2, 0.2))]
    r = SlangRigidSolver()
    r.build(s, "cpu")
    r.step_many(1 / 1152, 480)
    assert r.body_transforms()[:2, 2] == pytest.approx(0.2, abs=2e-3)


def test_the_drawn_floor_leaves_out_just_the_slabs():
    from orrunfx.destruction.build import pit_of

    s = Scene()
    for name, x in (("a", -5.0), ("b", 5.0)):
        path = json.dumps({"path": [[x - 0.5, 0, 0], [x + 0.5, 0, 0]]})
        s.breakables.append(Breakable(name, (x, 0, -0.2), (1.0, 1.5, 0.2), pieces=1, fissure=path))
    xy, tri = pit_of(s).rim((0, 0), 50.0)
    a, b = xy[tri[:, 1]] - xy[tri[:, 0]], xy[tri[:, 2]] - xy[tri[:, 0]]
    area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert (area > 0).all() and area.sum() == pytest.approx(100.0**2 - 2 * 6.0, rel=1e-9)


def test_a_ground_takes_one_crack_and_says_so():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    r = e.create_fissure(origin=[-2, 0, 0], target=[2, 0.5, 0], width=0.3)
    for kw in ({}, {"ground": r["ground"]}):
        with pytest.raises(CommandError, match="already has a crack"):
            e.create_fissure(origin=[-2, 0.4, 0], target=[2, 0, 0], **kw)


def test_the_crack_and_the_spots_go_with_a_block_that_is_moved_scaled_or_copied():
    from orrunfx.destruction.build import places_moved

    b = ground(spots='[{"at": [1, 0, 0], "radius": 0.5, "strength": 0.3}]')
    m = places_moved(b, (10.0, 0.0, 1.0), 2.0)
    f, s = fissure.parse(m.fissure), json.loads(m.spots)[0]
    assert f.path[0] == pytest.approx((6.8, 0.0, 1.0)) and f.width == pytest.approx(0.6) and f.speed == pytest.approx(32.0)
    assert f.start == F.start and s == {"at": [12.0, 0.0, 1.0], "radius": 1.0, "strength": 0.3}
    assert fissure.parse(places_moved(ground(), (0.0, 0.0, 0.0)).fissure) == F

    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_fissure(origin=[-2, 0, 0], target=[2, 0.5, 0], width=0.3)
    wire = next(w for w in e.scene.graph["links"] if w["from"] == "fissure")
    e.create_node("array", "row", {"count": 2, "offset": [0, 20, 0]})
    e.create_node("transform", "along", {"translate": [5, 0, 0]})
    e.connect("fissure", "objects", "row", "objects")
    e.connect("row", "objects", "along", "objects")
    e.disconnect("fissure", "objects", wire["to"], wire["in"])
    e.connect("along", "objects", wire["to"], wire["in"])
    a, c = (np.array(fissure.parse(b.fissure).path) for b in e.scene.breakables)
    assert a[0] == pytest.approx((3.0, 0.0, 0.0)) and c - a == pytest.approx(np.tile([0.0, 20.0, 0.0], (len(a), 1)))


def test_dust_falls_into_the_crack_and_lies_on_the_floor_beside_it(vulkan):
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    s.breakables.append(replace(ground(), dust=2.0))
    r = SlangRigidSolver()
    r.build(s, "cpu")
    d = r.debris
    x = np.zeros((d.dust_capacity, 3), np.float32)
    x[0], x[1] = (0, 0, -0.1), (4, 0, -0.05)
    age = np.full(d.dust_capacity, -1.0, np.float32)
    age[:2] = 0.0
    d._write("dx", x)
    d._write("age", age)
    r.step_many(1 / 1152, 48)
    z = d._read("dx").reshape(-1, 3)[:2, 2]
    assert z[0] < -0.1 and z[1] == 0.0


def test_waiting_ground_is_not_frozen_so_it_gets_its_push(vulkan):
    """Relevance leaves alone what waits for the crack: frozen, it would lose the push it is let go with."""
    from orrunfx.solvers.rigid_slang import SlangRigidSolver

    s = Scene()
    s.breakables.append(ground())
    r = SlangRigidSolver()
    r.build(s, "cpu")
    waits = (r.core.read("held", np.int32)[: r.core.nb] & 8) != 0
    assert waits.any()
    r.set_relevance(np.zeros(len(r.regions())))
    assert not r.frozen_mask()[waits].any()
    r.step_many(1 / 1152, 480)
    r.set_relevance(None)
    assert np.abs(r.core.read("v").reshape(-1, 6)[: r.core.nb][waits, 2]).max() > 0.1


def test_the_line_the_crack_follows_is_not_in_the_picture(vulkan):
    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O

    e = Engine()
    curve = e.curve_new("path", [[-2, 0, 0], [2, 0.5, 0]])["node"]
    camera = O.ShotCamera((0, -4, 2), (0, 0, 0))
    assert [f.name for f in O.shot_from_engine(e, camera=camera).fields] == [curve]  # by itself it is a thing to see
    e.create_fissure(curve=curve, start=12, width=0.3)
    e.build()
    assert O.shot_from_engine(e, camera=camera).fields == []
