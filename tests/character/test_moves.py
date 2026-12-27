# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready motions, poses and directions (docs/plans/motion-shelf.md): they fit a child, a man and a heavy old woman, feet stay
where they stand, no joint goes past its limit, and people arrive, sit and look where they are told to."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.character import moves as M
from orrunfx.character import person as P
from orrunfx.character import places
from orrunfx.character.acting_commands import ActingCommands
from orrunfx.core.commands import CommandError, Engine
from orrunfx.solvers.character import pose_at, pose_dofs, rig_limits, root_at

PEOPLE = {"girl": P.Spec(age=10), "man": P.Spec(age=35, sex="male"), "old": P.Spec(age=70, weight=0.95)}
SLIP = 0.010  # metres a standing foot may move


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    out, made = tmp_path_factory.mktemp("movers"), {}

    def get(who: str) -> str:
        if who not in made:
            made[who] = P.build(who, PEOPLE[who], out, look=False)[0]
        return made[who]

    return get


@pytest.fixture
def scene(package):
    e = Engine()
    e.create_object("character", "Ann", package=package("girl"), tier="far", position=[1.0, 0.5, 0.0])
    return e


def played(e, name="Ann"):
    """(poses in degrees of freedom, what they do frame by frame in world metres, the body) as the shot plays."""
    c = next(x for x in e.scene.characters if x.name == name)
    lim = rig_limits(c.package)
    b = M.body(lim)
    fps = e.scene.settings.fps
    n = round(max(k.time for k in c.keys) * fps) + 1
    Q = np.array([pose_dofs(lim, pose_at(c, f / fps, lim)) for f in range(n)])
    acts = [M.now(b, q, root_at(c, f / fps)).moved(0.0, c.position) for f, q in enumerate(Q)]
    return Q, M.cat(acts), b


def slips(a, b, z=0.0) -> float:
    """The furthest the ball of a foot goes while it is on the floor (runs of 3 frames or more)."""
    worst = 0.0
    for k in (0, 1):
        for lo, hi in M._runs(a.ball[:, k, 2] - z < b.ball_z + 0.003):
            p = a.ball[lo : hi + 1, k, :2]
            step = np.linalg.norm(np.diff(p, axis=0), axis=1)
            for s, e in M._runs(step < 0.004):  # (landing and leaving frames are on their way)
                q = p[s : e + 2]
                worst = max(worst, float(np.linalg.norm(q - np.median(q, axis=0), axis=1).max()))
    return worst


# -- the shelf ---------------------------------------------------------------------------------------------------------
def test_everything_asked_for_is_on_the_shelf_with_its_credit():
    e = Engine()
    got = {m["name"]: m for m in e.list_character_motions()["motions"]}
    assert {"walk", "run", "stand", "sit", "wave", "hug", "pick_up", "box", "sword"} <= set(got)
    assert len(got) >= 70 and sum("speed" in m for m in got.values()) >= 20
    poses = e.list_character_poses()["poses"]
    assert len(poses) >= 30
    assert all(x["credit"] and x["about"] for x in [*got.values(), *poses])


def test_the_data_is_small():
    assert 0 < sum(f.stat().st_size for f in (P.DATA.parent / "motions").glob("shelf.*")) < 3e6
    assert 0 < (P.DATA.parent / "motions" / "going.npz").stat().st_size < 3e6


@pytest.mark.parametrize("who", list(PEOPLE))
@pytest.mark.parametrize("name", ["wave", "pick_up", "kick", "walk", "jog", "run", "hug", "sit_down"])
def test_motions_fit_everyone(package, monkeypatch, who, name):
    monkeypatch.setattr(M, "ROOM_TRIES", 0)  # as captured; test_arms_stay_out_of_a_broad_body has the turning out
    lim = rig_limits(package(who))
    b = M.body(lim)
    a, fps = M.carry(b, name)
    a = M.plant(a, fps)
    Q, root, down = M.fit(b, a, fps)
    assert np.asarray(lim.allowed(Q)).all()
    got = M.cat([M.now(b, q, r) for q, r in zip(Q, root, strict=True)])
    for k in (0, 1):
        for lo, hi in M._runs(down[:, k]):
            p = got.ball[lo : hi + 1, k, :2]
            assert np.linalg.norm(p - np.median(p, axis=0), axis=1).max() < SLIP
    assert got.ball[..., 2].min() > b.ball_z - 0.02
    for n in ("upper", "fore"):  # the arms go where the captured person's did
        off = np.degrees(np.arccos(np.clip((getattr(got, n) * getattr(a, n)).sum(-1), -1, 1)))
        assert np.median(off) < (15.0 if name == "hug" else 8.0), n  # (shoulders turn in less than a hug asks)


@pytest.mark.nightly
@pytest.mark.parametrize("name", sorted(M.shelf()))
def test_every_motion_follows_its_recording(package, monkeypatch, name):
    """docs/plans/control-rig-motions.md has the numbers, with the arms turned out of a broader body too."""
    monkeypatch.setattr(M, "ROOM_TRIES", 0)
    b = M.body(rig_limits(package("man")))
    a, fps = M.carry(b, name)
    a = M.plant(a, fps)
    a = a[np.arange(min(len(a), 60))]
    Q, root, _down = M.fit(b, a, fps)
    got = M.cat([M.now(b, q, r) for q, r in zip(Q, root, strict=True)])
    apart = lambda x, y: np.median(np.degrees(np.arccos(np.clip((x * y).sum(-1), -1, 1))), axis=0)  # noqa: E731
    assert apart(got.upper, a.upper).max() < 5.0
    # a real elbow is never straight, its forearm stands about 8 degrees to the side, and a nearly straight arm doesn't roll
    # to where the recording's noise has its elbow (``M.steady_roll``)
    straight = apart(a.upper, a.fore) < 13.0
    assert (apart(got.fore, a.fore) < np.where(straight, 13.0, 5.0)).all()


@pytest.mark.parametrize("name", ["walk", "run"])
def test_arms_stay_out_of_a_broad_body(package, monkeypatch, name):
    """The captured person was slimmer: their arms would swing through this body's chest and hips."""
    lim = rig_limits(package("old"))
    b = M.body(lim)
    a, fps = M.carry(b, name)
    a = M.plant(a, fps)

    def fitted():
        Q = M.fit(b, a, fps)[0]
        assert np.asarray(lim.allowed(Q)).all()
        t = lim.world(Q)[1][:, [b.ix[f"{s}_{j}"] for s in "lr" for j in ("wrist", "lowarm")]]
        d = b.room.turns(Q, whole=True)[1].max(1)
        return d.max(), np.quantile(d, 0.95), np.linalg.norm(np.diff(t, 2, axis=0), axis=-1).max()

    deep, mostly, jump = fitted()
    monkeypatch.setattr(M, "ROOM_TRIES", 0)
    was, usual, before = fitted()
    assert was > 0.02 and deep < 0.5 * was and mostly < 0.4 * usual  # (a frame or two may be measured against the skin's far side)
    assert jump < max(1.5 * before, 0.015) + 1e-6


@pytest.mark.parametrize("name", ["stand", "guard", "sit"])
def test_loops_close(package, name):
    a, _fps = M.carry(M.body(rig_limits(package("girl"))), name)
    for n in ("up", "upper", "fore", "head_on"):
        gap = np.degrees(np.arccos(np.clip((getattr(a, n)[0] * getattr(a, n)[-1]).sum(-1), -1, 1))).max()
        assert gap < 6.0, n


# -- playing it --------------------------------------------------------------------------------------------------------
def test_motions_follow_each_other_without_a_jump(scene):
    first = scene.character_motion("Ann", "wave", seconds=1.5)
    then = scene.character_motion("Ann", "bow", seconds=1.5)
    assert first["start"] == 0 and then["start"] == first["end"]
    Q, a, b = played(scene)
    step = np.abs(np.diff(Q, axis=0)).max(1)
    at = round(first["end"])
    assert step[at - 2 : at + 3].max() < max(1.5 * np.r_[step[: at - 2], step[at + 3 :]].max(), 5.0)
    assert slips(a, b) < SLIP


def test_a_motion_can_be_cut_repeated_and_turned_round(scene):
    fps = scene.scene.settings.fps
    assert scene.character_motion("Ann", "stand", frame=0, seconds=12)["keys"] == 12 * fps + 1
    slow = scene.character_motion("Ann", "wave", frame=0, speed=0.5)["keys"]
    assert slow == pytest.approx(2 * scene.character_motion("Ann", "wave", frame=0)["keys"], abs=2)
    b = M.body(rig_limits(scene.scene.characters[0].package))
    a = M.carry(b, "wave")[0]
    assert np.allclose(a.mirrored().mirrored().upper, a.upper)
    c = scene.character_motion("Ann", "walk", frame=0, in_place=True)
    assert np.linalg.norm(np.array(c["at"]) - [1.0, 0.5]) < 0.15


def test_one_undo_step_each_and_what_came_later_goes(scene):
    scene.character_motion("Ann", "wave")
    keys = len(scene.scene.characters[0].keys)
    steps = len(scene._undo)
    got = scene.character_turn_to("Ann", 90, frame=20)
    assert got["replaced"] == keys - 20
    assert len(scene._undo) == steps + 1
    scene.undo()
    assert len(scene.scene.characters[0].keys) == keys


def test_poses(scene):
    scene.character_pose("Ann", "arms_up")
    assert len(scene.scene.characters[0].keys) == 1
    _Q, up, _b = played(scene)
    assert (up.upper[0, :, 2] > 0.5).all()
    scene.undo()
    scene.character_pose("Ann", "relaxed")
    scene.character_pose("Ann", "crouching", part="upper", seconds=0.5)
    _Q, a, _b = played(scene)
    assert abs(a.pel[-1, 2] - a.pel[0, 2]) < 0.01  # the legs still stand


def test_an_upper_body_pose_leaves_the_legs(scene):
    scene.character_pose("Ann", "relaxed")
    scene.character_pose("Ann", "reaching_down", part="upper", seconds=0.5)
    _Q, a, _b = played(scene)
    assert a.pel[0, 2] - a.pel[-1, 2] < 0.03


def test_spans_are_cut_where_a_direction_starts(scene):
    scene.character_motion("Ann", "stand", seconds=2)
    c = scene.scene.characters[0]
    c.contacts = [{"joint": "l_ball", "start": 0.0, "end": 40.0, "state": "hold"}]
    c.live = [{"start": 0.0, "end": 40.0}, {"start": 41.0, "end": 45.0}]
    scene.character_motion("Ann", "wave", frame=20)
    assert [x["end"] for x in c.contacts] == [20.0] and [(x["start"], x["end"]) for x in c.live] == [(0.0, 20.0)]


def test_a_body_that_is_not_a_person(scene, monkeypatch):
    def no(lim):
        raise M.CantMove("these motions are for people")

    monkeypatch.setattr(M, "body", no)
    assert scene.character_motion("Ann", "stand", seconds=1)["keys"] > 20  # limb by limb, as before
    with pytest.raises(CommandError, match="for people"):
        scene.character_motion("Ann", "wave")


# -- directions --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("who", list(PEOPLE))
def test_walk_to_arrives_and_faces(package, who):
    e = Engine()
    e.create_object("character", "Ann", package=package(who), tier="far", position=[1.0, 0.5, 0.0])
    got = e.character_walk_to("Ann", [-1.0, 1.5], facing=[-1.0, -4.0])
    Q, a, b = played(e)
    assert np.linalg.norm(a.pel[-1, :2] - [-1.0, 1.5]) < 0.03
    assert abs(math.degrees(M.wrap(a.yaw[-1]))) < 3.0
    assert got["feet_off_mm"] < 10 and slips(a, b) < SLIP and "mocap.cs.cmu.edu" in got["credit"]
    assert a.ball[..., 2].min() > b.ball_z - 0.01
    assert np.asarray(b.lim.allowed(Q)).all()


def test_they_go_round_what_they_are_sent_to_and_say_what_is_in_the_way(scene):
    scene.create_object("rigid_box", "Crate", half_extents=[0.3, 0.3, 0.3], position=[1.0, -1.5, 0.3])
    got = scene.character_walk_to("Ann", [1.0, -4.0])
    assert got["in_the_way"] == ["Crate"]
    got = scene.character_walk_to("Ann", "Crate", frame=0)
    assert got["in_the_way"] == [] and -0.9 < got["at"][1] < -0.6
    with pytest.raises(CommandError, match="no way of walking"):
        scene.character_walk_to("Ann", [0, 0], gait="wave")


@pytest.mark.parametrize("gait", ["walk_rushed", "walk_happy", "skip", "run", "walk_old"])
def test_every_way_of_walking_starts_and_stops_with_planted_feet(package, gait):
    b = M.body(rig_limits(package("girl")))
    was = M.stand_at(b, "stand", (0.0, 0.0), 0.0)
    for to in ([0.5, -3.0], [0.0, -1.2]):
        a = M.walk(b, was, np.array([to]), None, 24.0, gait)
        step = np.linalg.norm(np.diff(a.ball[..., :2], axis=0), axis=-1)
        assert (step * (a.down[1:] & a.down[:-1])).max() < 1e-6 and step.max() < 0.35
        assert np.linalg.norm(a.pel[-1, :2] - to) < 1e-3


def _heads(b, a, fps=30.0):
    """(hips, head) as they turn, degrees, of the character itself."""
    Q, root, down = M.fit(b, a, fps)
    got = M.cat([M.now(b, q, r) for q, r in zip(Q, root, strict=True)])
    deg = lambda x: np.degrees(np.unwrap(x))  # noqa: E731
    return deg(got.yaw), deg(M._heading(got.head_on)), got, down


def _swivel(b, got, down):
    """The most a foot turns, in degrees, in one stretch of standing flat on the floor."""
    way = np.degrees(np.unwrap(M._heading(got.foot), axis=0))
    flat = np.degrees(np.abs(np.arcsin(np.clip(got.foot[..., 2], -1, 1)) - b.pitch)) < 6.0
    return max(np.ptp(way[lo : hi + 1, k]) for k in (0, 1) for lo, hi in M._runs(down[:, k] & flat[:, k]))


@pytest.mark.parametrize("who", list(PEOPLE))
def test_turning_on_the_spot_is_how_people_turn(package, who):
    b = M.body(rig_limits(package(who)))
    was = M.stand_at(b, "stand", (0.0, 0.0), 0.0)
    for turn, least, most in ((90, 0.8, 2.2), (180, 1.5, 3.5), (-135, 1.2, 3.0)):
        a = M.step_over(b, was, (0.0, 0.0), math.radians(turn), 30.0)
        assert least < len(a) / 30.0 < most, turn
        assert abs(math.degrees(M.wrap(a.yaw[-1] - math.radians(turn)))) < 1.0
        hips, head, got, down = _heads(b, a)
        assert ((head - hips) * np.sign(hips[-1] - hips[0])).max() > 10.0, turn  # the head goes first
        assert np.linalg.norm(got.pel[:, :2], axis=1).max() > 0.02  # the weight goes from foot to foot
        for k in (0, 1):
            for lo, hi in M._runs(down[:, k]):
                p = got.ball[lo : hi + 1, k, :2]
                assert np.linalg.norm(p - np.median(p, axis=0), axis=1).max() < SLIP
        assert _swivel(b, got, down) < 30.0, turn
        side = np.array([math.cos(a.yaw[-1]), math.sin(a.yaw[-1])])
        assert (got.ball[-1, 0, :2] - got.ball[-1, 1, :2]) @ side > 0.17 * b.leg  # not one foot against the other


@pytest.mark.parametrize("gait", ["walk", "walk_angry", "zombie", "run"])
def test_going_back_goes_out_of_the_turn(package, gait):
    b = M.body(rig_limits(package("man")))
    was = M.stand_at(b, "stand", (0.0, 0.0), 0.0)
    far = 8.0 if gait == "run" else 3.0
    a = M.walk(b, was, np.array([[0.0, far]]), None, 30.0, gait)
    for w in (a, M.walk(b, was, np.array([[1.5, -far]]), math.pi / 2, 30.0, gait)):
        _hips, _head, got, down = _heads(b, w)
        assert _swivel(b, got, down) < 30.0
    v = np.linalg.norm(np.diff(a.pel[:, :2], axis=0), axis=1) * 30.0
    on = np.linalg.norm(a.pel[:, :2] - a.pel[-1, :2], axis=1)
    way = v[np.flatnonzero(v > 0.25)[0] : np.flatnonzero(on > 0.4)[-1]]
    assert max((hi - lo + 1 for lo, hi in M._runs(way < 0.08)), default=0) < 12  # nobody stops and stands on the way
    assert np.linalg.norm(a.pel[-1, :2] - [0.0, far]) < 1e-3
    assert len(a) / 30.0 < (8.0 if gait == "run" else 13.0 if gait == "zombie" else 8.0)


def test_short_ways_fast_ones_and_turns_in_mid_run_keep_their_feet(package):
    b = M.body(rig_limits(package("man")))
    was = M.stand_at(b, "stand", (0.0, 0.0), 0.0)
    back = M.walk(b, was, np.array([[0.0, 0.8]]), None, 30.0)
    assert abs(abs(math.degrees(M.wrap(back.yaw[-1]))) - 180.0) < 3.0  # they turn to where they go, however near
    via = M.walk(b, was, np.array([[0.3, 0.4], [0.6, 0.0]]), None, 30.0)
    assert via.pel[:, 1].max() > 0.15
    run = M.walk(b, was, np.array([[0.0, -9.0]]), None, 24.0, "run", 2.0)
    mid = M.walk(b, was, np.array([[0.0, -9.0]]), None, 30.0, "run")[np.arange(60, 63)]
    turn = M.step_over(b, mid, mid.pel[-1, :2] + [0.0, -2.0], math.pi / 2, 30.0)
    for a, fps in ((run, 24.0), (turn, 30.0), (M.walk(b, was, np.array([[0.9, 0.0]]), 0.0, 30.0), 30.0)):
        assert a.down.any(0).all()
        Q, root, down = M.fit(b, a, fps)
        got = M.cat([M.now(b, q, r) for q, r in zip(Q, root, strict=True)])
        for k in (0, 1):
            for lo, hi in M._runs(down[:, k]):
                p = got.ball[lo : hi + 1, k, :2]
                assert np.linalg.norm(p - np.median(p, axis=0), axis=1).max() < SLIP


def test_a_new_direction_in_mid_walk_goes_on_from_the_step(scene):
    scene.character_walk_to("Ann", [1.0, -4.0])
    scene.character_walk_to("Ann", [3.0, -2.5], frame=48)
    Q, a, b = played(scene)
    fps = scene.scene.settings.fps
    v = np.linalg.norm(np.diff(a.pel[:, :2], axis=0), axis=1) * fps
    assert v[40:60].min() > 0.25  # they don't stop for it
    assert np.linalg.norm(np.diff(a.ball, axis=0), axis=2).max() < 0.35
    assert slips(a, b) < SLIP and np.linalg.norm(a.pel[-1, :2] - [3.0, -2.5]) < 0.03


def test_facing_is_from_where_they_stop_and_the_short_way(scene):
    got = scene.character_walk_to("Ann", [1.0, -4.0], distance=2.0, facing=[1.0, -3.0])
    assert got["at"] == pytest.approx([1.0, -2.0], abs=0.03) and abs(got["facing"]) < 3
    scene.character_turn_to("Ann", 170)
    yaw = scene.scene.characters[0].keys[-1].root[3]
    scene.character_walk_to("Ann", [1.05, -2.0], facing=-170)
    assert abs(scene.scene.characters[0].keys[-1].root[3] - yaw) < 30


def test_who_and_what_they_would_walk_through(scene, package):
    scene.create_object("character", "Bob", package=package("girl"), tier="far", position=[1.0, -1.5, 0.0])
    scene.create_object("rigid_box", "Wall", half_extents=[1.0, 0.02, 1.0], position=[1.0, -3.0, 1.0])
    assert scene.character_walk_to("Ann", [1.0, -5.0], gait="run")["in_the_way"] == ["Bob", "Wall"]


def test_by_way_of_the_far_side_they_go_round_too(scene):
    scene.create_object("rigid_box", "Crate", half_extents=[0.4, 0.4, 0.4], position=[1.0, -1.5, 0.4])
    scene.character_walk_to("Ann", "Crate", via=[[1.0, -3.0]])
    _Q, a, _b = played(scene)
    assert not places.inside(
        places.hull(np.array([[0.6, -1.9], [1.4, -1.9], [1.4, -1.1], [0.6, -1.1]])), a.pel[:, :2]
    ).any()


def test_up_from_a_high_stool(package):
    e = Engine()
    e.create_object("character", "Ann", package=package("man"), tier="far")
    e.create_object("rigid_box", "Stool", half_extents=[0.2, 0.2, 0.39], position=[0.0, -1.5, 0.39])
    e.character_sit_on("Ann", "Stool", seconds=0.5)
    assert e.character_stand_up("Ann")["feet_off_mm"] < 10


def test_walk_up_to_a_person(scene, package):
    scene.create_object("character", "Bob", package=package("man"), tier="far", position=[1.0, -3.0, 0.0])
    got = scene.character_walk_to("Ann", "Bob", distance=0.8)
    assert abs(got["at"][1] + 2.2) < 0.03 and abs(got["facing"]) < 3


def chair(turn: float):
    """Points and triangles of a chair whose seat is 0.42 m high; unturned it faces -Y."""
    P_, T = [], []
    parts = [((-0.22, -0.22, 0.39), (0.22, 0.22, 0.42)), ((-0.22, 0.18, 0.42), (0.22, 0.22, 0.9))]
    parts += [((x, y, 0), (x + 0.04, y + 0.04, 0.39)) for x in (-0.22, 0.18) for y in (-0.22, 0.18)]
    for lo, hi in parts:
        n = len(P_)
        P_ += [[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)]
        for f in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            T += [[n + f[0], n + f[1], n + f[2]], [n + f[0], n + f[2], n + f[3]]]
    return (np.array(P_, float) @ M.rz(turn).T).tolist(), T


@pytest.mark.parametrize("turn", [0.0, 150.0])
def test_sit_on_a_chair_and_up_again(scene, turn):
    pts, tri = chair(math.radians(turn))
    scene.create_object("mesh_collider", "Chair", points=pts, triangles=tri, position=[-0.5, -1.0, 0.0])
    got = scene.character_sit_on("Ann", "Chair", seconds=0.5)
    assert abs(M.wrap(math.radians(got["facing"] - turn))) < math.radians(3)  # back to the backrest
    assert got["seat"][2] == pytest.approx(0.42, abs=0.005)
    _Q, a, b = played(scene)
    assert a.pel[-1, 2] == pytest.approx(M.hips_over(b, 0.42), abs=0.02)
    assert np.linalg.norm(a.pel[-1, :2] - [-0.5, -1.0]) < 0.15
    assert slips(a, b) < SLIP
    round_it = places.hull(np.array(pts)[:, :2]) + [-0.5, -1.0]
    assert not places.inside(round_it, a.pel[: round(got["seated_from"]) - 40, :2]).any()  # not through the chair
    up = scene.character_stand_up("Ann")
    assert up["feet_off_mm"] < 10
    _Q, a, b = played(scene)
    assert a.pel[-1, 2] > 0.9 * M.stand_at(b, "stand", (0, 0), 0.0).pel[0, 2]
    with pytest.raises(CommandError, match="isn't sitting"):
        scene.character_stand_up("Ann")


@pytest.mark.parametrize("who", ["man", "old"])
def test_adults_sit_down_all_the_way(package, who):
    e = Engine()
    e.create_object("character", "Ann", package=package(who), tier="far")
    e.create_object("rigid_box", "Box", half_extents=[0.3, 0.3, 0.225], position=[0.0, -1.5, 0.225])
    e.character_sit_on("Ann", "Box", seconds=0.5)
    _Q, a, b = played(e)
    assert a.pel[-1, 2] == pytest.approx(M.hips_over(b, 0.45), abs=0.02)
    assert np.abs(a.ball[-1, :, 2] - b.ball_z).max() < 0.005  # feet on the floor


def test_a_seat_must_be_one(scene):
    scene.create_object("rigid_box", "Tower", half_extents=[0.3, 0.3, 1.0], position=[0.0, -2.0, 1.0])
    with pytest.raises(CommandError, match="no level part"):
        scene.character_sit_on("Ann", "Tower")
    with pytest.raises(CommandError, match="too high"):
        scene.character_sit_on("Ann", [0.0, -2.0, 1.5])


def test_look_at_without_a_moving_face(scene, monkeypatch):
    from orrunfx.character import face as F

    monkeypatch.setattr(F, "find", lambda package: None)
    scene.character_motion("Ann", "stand", seconds=2)
    got = scene.character_look_at("Ann", [2.0, -2.0, 1.6], frame=5)
    layer = next(x for x in scene.scene.characters[0].layers if x["name"] == "look at")
    assert got["head_turn"][0] > 10 and not any(n.startswith("face:") for n in layer["channels"])


def test_the_gaze_is_let_go_when_they_walk_off(scene):
    from orrunfx.anim.curve import value_at

    scene.character_motion("Ann", "stand", seconds=2)
    scene.character_look_at("Ann", [3.0, -2.0, 1.6], frame=5)
    end = scene.character_walk_to("Ann", [1.0, -2.0])["end"]
    layer = next(x for x in scene.scene.characters[0].layers if x["name"] == "look at")
    assert all(abs(float(value_at(ch, end))) < 1e-6 for ch in layer["channels"].values())


def test_way_round():
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    way = places.around(np.array([0.0, -3.0]), np.array([0.2, 3.0]), square, 0.3)
    pts = np.array([[0.0, -3.0], *way, [0.2, 3.0]])
    line = np.concatenate([p + np.linspace(0, 1, 50)[:, None] * (q - p) for p, q in zip(pts, pts[1:], strict=False)])
    assert way and not places.inside(places.wider(square, 0.15), line).any()
    assert places.around(np.array([3.0, -3.0]), np.array([3.0, 3.0]), square, 0.3) == []


def test_a_walk_that_cuts_a_corner_is_laid_further_out():
    """The strides that fit best may leave the way by a hand or two; that doesn't take anyone through the furniture."""
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    assert places.goes_through(square, np.array([[-2.0, 0], [-0.5, 0], [0.5, 0], [2.0, 0]])) == pytest.approx(4.0)
    assert places.goes_through(square, np.array([[0.0, 0], [0.5, 0], [2.0, 0], [2.0, 3]])) == 0.0  # up from it
    here, to, tried = np.array([0.0, -3.0]), np.array([0.2, 3.0]), []

    def go(pts):
        line = np.array([here, *pts])
        x = np.concatenate([p + np.linspace(0, 1, 90)[:, None] * (q - p) for p, q in zip(line, line[1:], strict=False)])
        x[(np.abs(x[:, 1]) < 1.5), 0] -= 0.35 * np.sign(pts[0][0])  # towards the square
        tried.append(places.goes_through(square, x))
        return SimpleNamespace(pel=np.c_[x, np.ones(len(x))])

    got = ActingCommands._walk_round(go, [here, to], square, 0.3)
    assert tried[0] > 0.5 and tried[-1] == 0.0
    assert places.goes_through(square, got.pel[:, :2]) == 0.0


@pytest.mark.parametrize("type_", ["field_box", "box_mesh"])
def test_the_list_s_own_shapes_can_be_walked_to_sat_on_and_looked_at(scene, type_):
    """Shapes made in the window (Add > Shape) are nodes, not simulated objects; people know them by id or by name."""
    made = scene.add_shape(type_, "Bench")
    lo, hi = (np.array(x) for x in scene.shape_boxes()[made["id"]])
    size = hi - lo
    scene.transform_object(made["id"], scale=(np.array([0.8, 0.8, 0.45]) / size).tolist())
    lo, hi = (np.array(x) for x in scene.shape_boxes()[made["id"]])
    scene.transform_object(made["id"], move=(np.array([-1.0, -1.5, 0.225]) - (lo + hi) / 2).tolist())
    lo, hi = (np.array(x) for x in scene.shape_boxes()[made["id"]])
    assert np.allclose([lo, hi], [[-1.4, -1.9, 0.0], [-0.6, -1.1, 0.45]], atol=0.03)
    got = scene.character_sit_on("Ann", "Bench", seconds=0.2)
    assert got["seat"][2] == pytest.approx(0.45, abs=0.01)
    assert -1.4 < got["seat"][0] < -0.6 and -1.9 < got["seat"][1] < -1.1
    walked = scene.character_walk_to("Ann", made["id"], frame=0)
    at = np.array(walked["at"][:2]) if "at" in walked else played(scene)[1].pel[-1, :2] + [1.0, 0.5]
    out = np.maximum(np.maximum(lo[:2] - at, at - hi[:2]), 0.0)
    assert np.linalg.norm(out) == pytest.approx(0.45, abs=0.05)
    scene.character_look_at("Ann", "Bench", 0)
    through = scene.character_walk_to("Ann", [-3.0, -3.5], frame=0)
    assert through["in_the_way"] == ["Bench"]
    with pytest.raises(CommandError):
        scene.character_walk_to("Ann", "Nothing")


def rolling(e, name="Cart", start=(4.0, -1.5), end=(-2.0, -1.5), seconds=2.0):
    keys = [
        {"time": t, "position": [*p, 0.225], "rotation": [0, 0, r]}
        for t, p, r in ((0.0, start, 0.0), (seconds, end, 90.0))
    ]
    e.create_object("animated_box", name, half_extents=[0.4, 0.3, 0.225], keys=keys)


def test_a_moving_box_is_where_it_is_at_that_frame(scene):
    rolling(scene)
    for frame, x in ((0, 4.0), (24, 1.0), (48, -2.0), (90, -2.0)):
        got = scene.character_walk_to("Ann", "Cart", frame=frame)
        assert 0.3 < np.linalg.norm(np.array(got["at"][:2]) - [x, -1.5]) < 1.2, frame
        assert scene.character_look_at("Ann", "Cart", frame)["target"] == pytest.approx([x, -1.5, 0.225], abs=1e-3)
    got = scene.character_sit_on("Ann", "Cart", frame=60, seconds=0.2)
    assert np.abs(np.array(got["seat"]) - [-2.0, -1.5, 0.45]).max() < 0.4


def test_a_simulated_box_is_where_the_simulation_carried_it(scene):
    scene.create_object("rigid_box", "Crate", half_extents=[0.3, 0.3, 0.3], position=[1.0, -1.5, 0.3])
    where = [np.array([1.0 - 0.1 * f, -1.5, 0.3]) for f in range(60)]

    def ran():  # (an edit drops what was simulated)
        scene.motion.names = tuple(scene.scene.object_names())
        scene.motion.frames.update({f: {"Crate": p} for f, p in enumerate(where)})

    ran()
    got = scene.character_walk_to("Ann", "Crate", frame=40)
    assert np.linalg.norm(np.array(got["at"][:2]) - [-3.0, -1.5]) < 1.0
    ran()
    assert scene.character_walk_to("Ann", [1.0, -4.0], frame=40)["in_the_way"] == []  # it left long ago
    scene.motion.clear()
    assert scene.character_walk_to("Ann", [1.0, -4.0], frame=40)["in_the_way"] == ["Crate"]


def test_moving_things_are_in_the_way_only_when_they_meet(scene):
    walk = scene.character_walk_to("Ann", [1.0, -4.0], frame=0)
    _Q, a, _b = played(scene)
    meets = int(np.argmax(a.pel[:, 1] < -1.5)) / scene.scene.settings.fps  # when she is where it crosses
    assert walk["in_the_way"] == []
    rolling(
        scene, "Early", (1.0, -1.5), (9.0, -1.5), 0.8 * meets
    )  # stands in her way when she starts, gone when she comes
    rolling(scene, "Hits", (1.0 + 3 * meets, -1.5), (1.0 - 3 * meets, -1.5), 2 * meets)  # never there at either end
    assert scene.character_walk_to("Ann", [1.0, -4.0], frame=0)["in_the_way"] == ["Hits"]


@pytest.mark.parametrize("type_", ["field_box", "box_mesh"])
def test_moving_shapes_too(scene, type_):
    scene.character_walk_to("Ann", [1.0, -4.0], frame=0)
    _Q, a, _b = played(scene)
    f = int(np.argmax(a.pel[:, 1] < -1.5))
    made = scene.add_shape(type_, "Bench")
    lo, hi = (np.array(x) for x in scene.shape_boxes()[made["id"]])
    scene.transform_object(made["id"], scale=(np.array([0.8, 0.8, 0.45]) / (hi - lo)).tolist())
    lo, hi = (np.array(x) for x in scene.shape_boxes()[made["id"]])
    scene.transform_object(made["id"], move=(np.array([4.0, -1.5, 0.225]) - (lo + hi) / 2).tolist())
    scene.key_object(made["id"], 0)
    scene.transform_object(made["id"], move=[-6.0, 0.0, 0.0], frame=2 * f)
    scene.key_object(made["id"], 2 * f)
    lo, hi = scene.shape_boxes(f)[made["id"]]
    assert abs(0.5 * (lo + hi)[0] - 1.0) < 0.3
    assert scene.character_walk_to("Ann", [1.0, -4.0], frame=0)["in_the_way"] == ["Bench"]
    assert scene.character_walk_to("Ann", [1.0, -4.0], frame=3 * f)["in_the_way"] == []


@pytest.mark.parametrize("who", ["girl", "old"])
def test_a_nearly_straight_arm_does_not_spin(package, who):
    """Which way a straight arm's elbow faces is mostly noise in a recording: following it turned the upper arm by up to 56
    degrees from one frame to the next, and wrung the shoulder's muscles."""
    lim = rig_limits(package(who))
    b = M.body(lim)
    a, fps = M.carry(b, "walk")
    R = lim.world(M.fit(b, M.plant(a, fps), fps)[0])[0][:, [b.ix[f"{s}_{n}"] for s in "lr" for n in ("uparm", "lowarm")]]
    turn = np.einsum("fjki,fjkl->fjil", R[:-1], R[1:])
    assert np.degrees(np.arccos(np.clip((np.trace(turn, axis1=2, axis2=3) - 1) / 2, -1, 1))).max() < 16.0
