# SPDX-License-Identifier: GPL-3.0-or-later
"""Flock (Boids), Boids Fight and copies that face their motion (docs/plans/flocking.md, docs/EFFECTS.md "Flocks")."""

import numpy as np
import pytest
from scipy.spatial import KDTree

from orrunfx.core import commands  # noqa: F401  registers every node type
from orrunfx.core import flock_nodes as F
from orrunfx.core import nodegraph as G
from orrunfx.core.geometry import Geometry
from orrunfx.core.instances import axes

DT = 1 / 24
OFF = dict.fromkeys(("separate", "match", "together", "path", "goal", "avoid", "collision", "leader", "average", "fight"), 0.0)


def cook(name, g=None, frame=1, inputs=None, **p):
    t = G.NODE_TYPES[name]
    inp = {s.name: None for s in t.inputs} | (inputs or {}) | ({"geometry": g} if g is not None else {})
    return t.cook(G.Ctx("n", frame=frame), inp, {**t.defaults, **p})[t.outputs[0].name]


def boids(P, v=(1.0, 0.0, 0.0), **attribs):
    g = Geometry.from_points(np.asarray(P, float))
    g.set_attrib("point", "v", np.array(np.broadcast_to(np.asarray(v, float), g.P.shape)))
    for k, a in attribs.items():
        g.set_attrib("point", k, np.asarray(a))
    return g


def crowd(n=200, size=2.0, at=(0.0, 0.0, 20.0), speed=2.0, v=None, seed=0):
    r = np.random.default_rng(seed)
    d = r.normal(size=(n, 3))
    return boids(r.uniform(-size, size, (n, 3)) + at, speed * d / np.linalg.norm(d, axis=1)[:, None] if v is None else v)


def fly(g, frames, inputs=None, each=None, start=1, **p):
    for f in range(start, start + frames):
        g = cook("flock", g, f, inputs(f) if callable(inputs) else inputs, **p)
        g = cook("particle_step", g, f, gravity=(0.0, 0.0, 0.0))
        if each:
            each(g)
    return g


def V(g):
    return np.asarray(g.read("point", "v"), float)


def unit(a):
    return a / np.linalg.norm(a, axis=1)[:, None]


def spacing(g):
    return KDTree(g.P).query(g.P, k=2)[0][:, 1]


def line(*pts):
    return Geometry.from_polys(np.asarray(pts, float), [list(range(len(pts)))], closed=False)


def slab(z=0.0, size=60.0, bumps=0.0):
    g = cook("grid", size=(size, size, 0.0), rows=61, columns=61, center=(0.0, 0.0, z))
    P = np.array(g.P)
    P[:, 2] += bumps * np.sin(P[:, 0]) * np.cos(P[:, 1])
    g.attribs["point"]["P"] = P
    return g


# -- the flock -----------------------------------------------------------------------------------------------------
def test_a_crowd_becomes_a_flock():
    g = crowd()
    assert np.linalg.norm(unit(V(g)).mean(0)) < 0.2
    g = fly(g, 240)
    u = unit(V(g))
    near = KDTree(g.P).query(g.P, k=7)[1][:, 1:]
    assert np.median((u[near] * u[:, None]).sum(-1).mean(1)) > 0.9  # each flies as those round it do
    assert np.ptp(g.P, axis=0).max() < 12.0  # still together
    assert np.median(spacing(g)) > 0.25 and spacing(g).min() > 0.1


def test_each_rule_alone():
    pair = boids([[0, 0, 5], [0.2, 0, 5.0]], 0.0)
    apart = fly(pair, 24, **{**OFF, "separate": 1.0}, air_speed_min=0.0)
    assert spacing(apart).min() > 0.45
    near = boids([[0, 0, 5], [2.0, 0, 5.0]], 0.0)
    assert spacing(fly(near, 24, **{**OFF, "together": 1.0}, air_speed_min=0.0)).min() < 1.5
    two = boids([[0, 0, 5], [0, 1, 5.0]], [[2.0, 0, 0], [0, 2.0, 0]])
    u = unit(V(fly(two, 48, **{**OFF, "match": 1.0}, view=360.0)))
    assert u[0] @ u[1] > 0.99


def test_two_in_the_same_place_part():
    g = fly(boids([[0, 0, 5.0]] * 5, 0.0), 48, air_speed_min=0.0)
    assert spacing(g).min() > 0.1


def test_they_see_nothing_behind_and_far_away():
    one = boids([[0, 0, 5], [-1, 0, 5.0]], [[2.0, 0, 0], [0, 2.0, 0]])
    kw = {**OFF, "match": 1.0}
    v = V(cook("flock", one, view=90.0, **kw))
    assert np.allclose(v, V(one))  # the second is behind the first; the first is beside the second
    assert not np.allclose(V(cook("flock", one, view=360.0, **kw)), V(one))
    assert np.allclose(V(cook("flock", one, view=360.0, sight=0.5, **kw)), V(one))


def test_limits_on_speed_acceleration_and_turning():
    g, seen = crowd(100, 1.0), []
    kw = {"air_speed_max": 4.0, "air_speed_min": 0.25, "air_acc_max": 1.0, "air_ave_max": 0.5}
    g = fly(g, 24, **kw)
    for f in range(25, 60):
        old, g = V(g), fly(g, 1, start=f, **kw)
        s = np.linalg.norm(V(g), axis=1)
        turn = np.degrees(np.arccos(np.clip((unit(old) * unit(V(g))).sum(1), -1, 1)))
        seen.append((s.min(), s.max(), turn.max()))
    lo, hi, turn = np.array(seen).T
    assert lo.min() >= 1.0 - 1e-6 and hi.max() <= 4.0 + 1e-6 and turn.max() <= 90 * DT + 1e-3
    a = cook("flock", boids([[0, 0, 5.0]], (1e-6, 0, 0)), inputs={"goal": boids([[9, 0, 5.0]])}, **{**OFF, "goal": 1.0}, air_acc_max=1.0, air_speed_max=4.0, air_speed_min=0.0)
    assert np.linalg.norm(V(a)) == pytest.approx(4.0 * DT, rel=1e-3)


def test_wander_level_and_average_speed():
    kw = {**OFF, "average": 1.0, "air_speed_max": 4.0, "speed": 0.5, "air_speed_min": 0.0}
    g = fly(crowd(50, 20.0), 96, wander=0.0, level=0.0, **kw)
    assert np.allclose(np.linalg.norm(V(g), axis=1), 2.0, atol=0.02)
    flat = fly(crowd(50, 20.0), 96, wander=0.0, level=1.0, **kw)
    assert np.abs(V(flat)[:, 2]).max() < 0.05 < np.abs(V(g)[:, 2]).max()
    way = unit(V(fly(crowd(50, 20.0, v=(2.0, 0, 0)), 96, wander=0.5, level=0.0, **kw)))
    assert way[:, 0].min() < 0.9 and np.linalg.norm(np.diff(way, axis=0), axis=1).min() > 1e-3


def test_the_same_run_twice_and_no_boids():
    a, b = (fly(crowd(60), 30, seed=3) for _ in range(2))
    assert np.array_equal(a.P, b.P)
    assert not np.array_equal(a.P, fly(crowd(60), 30, seed=4).P)
    assert cook("flock", Geometry()).count("point") == 0
    g = crowd(10)
    g.set_group("point", "some", np.arange(10) < 4)
    v = V(cook("flock", g, group="some"))
    assert np.array_equal(v[4:], V(g)[4:]) and not np.allclose(v[:4], V(g)[:4])


def test_teams_flock_apart():
    r = np.random.default_rng(1)
    team = np.arange(60) % 2
    g = boids(r.uniform(-1, 1, (60, 3)) + [0, 0, 9], np.where(team[:, None], (2.0, 0, 0), (0, 2.0, 0)), team=team)
    u = unit(V(fly(g, 48, view=360.0, **{**OFF, "match": 1.0})))
    assert u[team == 1].mean(0)[0] > 0.95 and u[team == 0].mean(0)[1] > 0.95


# -- what they go round ------------------------------------------------------------------------------------------
def test_round_a_ball_never_through_it():
    ball = cook("sphere_mesh", radius=1.5, rows=24, columns=48, center=(0.0, 0.0, 5.0))
    near = []
    g = fly(crowd(120, 1.2, (-7, 0, 5.0), v=(4.0, 0, 0)), 110, {"collider": ball, "path": line([-12, 0, 5], [12, 0, 5])}, path_width=2.0,
            each=lambda g: near.append(np.linalg.norm(g.P - [0, 0, 5.0], axis=1).min()))  # fmt: skip
    assert min(near) > 1.49 and g.P[:, 0].min() > 2.0  # all of them came past


def test_no_way_through_a_sheet_or_the_ground():
    sheet = cook("transform_geometry", slab(0.0, 400.0), rotate=(0.0, 90.0, 0.0))  # a wall at x = 0, one face thick
    kw = {**OFF, "goal": 1.0, "separate": 1.0, "collision": 0.001, "look_ahead": 0.01, "air_speed_max": 30.0, "air_acc_max": 20.0}  # too fast to turn
    g = fly(crowd(80, 1.0, (-6, 0, 5.0), v=(20.0, 0, 0)), 60, {"collider": sheet, "goal": boids([[8, 0, 5.0]])}, **kw)
    assert g.P[:, 0].max() < 0.0
    seam = boids([[-6, 0, 5.3], [-6, 0, 5.0], [-6, 1.3, 5.3]], (20.0, 0, 0))  # the first two fly right at an edge between faces
    assert fly(seam, 60, {"collider": cook("transform_geometry", slab(0.0, 60.0), rotate=(0.0, 90.0, 0.0))}, **OFF).P[:, 0].max() < 0.0
    low = []
    fly(crowd(80, 1.0, (0, 0, 2.0), v=(0, 0, -20.0)), 60, {"goal": boids([[0, 0, -5.0]])}, each=lambda g: low.append(g.P[:, 2].min()), **kw)
    assert min(low) > 0.0
    below = fly(crowd(5, 0.1, (0, 0, 1.0), v=(0, 0, -3.0)), 30, {"goal": boids([[0, 0, -5.0]])}, ground=False, **kw)
    assert below.P[:, 2].max() < 0.0


def test_boids_on_a_course_to_hit_turn_away():
    g = boids([[-3, 0, 5], [3, 0, 5.0]], [[3.0, 0, 0], [-3.0, 0, 0]])
    kw = {**OFF, "average": 0.2, "wander": 0.0, "speed": 0.6}

    def closest(**more):
        d = []
        fly(g, 48, each=lambda g: d.append(spacing(g).min()), **{**kw, **more})
        return min(d)

    assert closest() < 0.13 and closest(collision=2.0, look_ahead=1.5) > 0.3
    assert closest(collision=2.0, look_ahead=1.5, avoid_boids=False) < 0.13


def test_fleeing_and_the_fear_factor():
    foe = boids([[0, 0, 5.0]])
    g = boids([[1.0, 0, 5], [2.5, 0, 5], [6.0, 0, 5]], (-0.1, 0, 0))
    kw = {**OFF, "avoid": 1.0, "fear_distance": 4.0, "air_speed_min": 0.0}
    assert (V(cook("flock", g, inputs={"avoid": foe}, **kw))[:, 0] > -0.05).tolist() == [True, True, False]
    assert (V(cook("flock", g, inputs={"avoid": foe}, fear=0.6, **kw))[:, 0] > -0.05).tolist() == [True, False, False]


def test_predicting_leads_the_target():
    def goal(f):
        return {"goal": boids([[0.2 * f, 8.0, 5.0]])}  # 4.8 m/s along x

    kw = {**OFF, "goal": 1.0, "air_speed_max": 8.0, "air_speed_min": 0.0}
    plain, ahead = (fly(boids([[0, 0, 5.0]], (0, 0.1, 0)), 12, goal, goal_predict=on, **kw) for on in (False, True))
    assert V(ahead)[0, 0] > V(plain)[0, 0] + 0.4


# -- paths and leaders -------------------------------------------------------------------------------------------
def test_along_a_path_and_round_a_closed_one():
    off = []
    path = line([0, 0, 5], [15, 0, 5], [15, 15, 5])
    g = fly(crowd(60, 0.8, (0, 0, 5.0), v=(3.0, 0, 0)), 300, {"path": path}, path_width=1.5, separate=1.0)
    assert g.P[:, 1].min() > 4.0 and np.median(g.P[:, 1]) > 11.0 and np.abs(g.P[:, 0] - 15).max() < 3.0  # past the bend; at the end they mill round
    ring = cook("curve_shape", radius=5.0, position=(0.0, 0.0, 5.0))
    g = fly(crowd(60, 0.8, (5, 0, 5.0), v=(0, 3.0, 0)), 400, {"path": ring}, path_width=1.0,
            each=lambda g: off.append(np.hypot(np.linalg.norm(g.P[:, :2], axis=1) - 5, g.P[:, 2] - 5).max()))  # fmt: skip
    assert max(off[200:]) < 1.3
    c = np.cross(g.P * [1, 1, 0], V(g))[:, 2]
    assert (c > 0).all()  # still going round the way it is drawn


def test_a_path_that_crosses_itself():
    t = np.linspace(0, 2 * np.pi, 200)
    eight = np.column_stack([8 * np.sin(t), 5 * np.sin(2 * t), np.full(200, 5.0)])
    g = boids(eight[[1]], (3.0, 3.0, 0))
    share = []
    fly(g, 420, {"path": line(*eight)}, path_width=0.6, each=lambda g: share.append(float(g.read("point", "flock_path")[0])), **{**OFF, "path": 1.0})
    d = np.diff(share)
    d = np.where(d < -0.5, d + 1, d)  # a new round
    assert sum(d) > 0.9 and d.min() > -0.01 and d.max() < 0.05  # never a jump to the other arm


def test_following_a_leader():
    lead = {**OFF, "leader": 1.0, "separate": 0.5, "average": 0.1, "wander": 0.0, "speed": 0.5}
    g = fly(crowd(6, 1.0, v=(2.0, 0, 0)), 120, leader_line=True, leader_distance=1.0, **lead)
    x = g.P[:, 0]
    assert (np.diff(x) < 0).all() and np.allclose(-np.diff(x), 1.0, atol=0.35)  # a line, in order
    start = np.array([[0, 6.0 * (i // 3) + 0.3 * (i % 3), 20.0] for i in range(9)])
    P = fly(boids(start, (2.0, 0, 0)), 96, leader_queue=2, leader_distance=1.0, **{**lead, "separate": 0.0}).P.reshape(3, 3, 3)
    assert np.allclose(P[:, 0, 0:1] - P[:, 1:, 0], 1.0, atol=0.2)  # numbers 0, 3 and 6 lead, two behind each
    assert np.allclose(P[:, :, 1], [[0], [6], [12]], atol=0.4)
    ship = [np.array([0.2 * f, 0, 20.0]) for f in range(200)]
    g = fly(crowd(6, 1.0, v=(2.0, 0, 0)), 150, lambda f: {"leader": boids([ship[f]])}, leader_distance=2.0, **{**lead, "average": 0.0}, air_speed_max=8.0)
    behind = ship[150][0] - g.P[:, 0]
    assert behind.min() > 0.5 and behind.max() < 4.0


# -- how the rules go together --------------------------------------------------------------------------------------
def test_order_fuzziness_and_random():
    goal, foe = boids([[5.0, 0, 5]]), boids([[0.5, 0, 5.0]])
    g = boids([[0, 0, 5.0]], (0, 0.5, 0))
    kw = {**OFF, "goal": 1.0, "avoid": 1.0, "evaluation": "fuzzy", "air_speed_min": 0.0}
    both = {"goal": goal, "avoid": foe}
    assert V(cook("flock", g, inputs=both, order="avoid goal", **kw))[0, 0] < 0
    assert V(cook("flock", g, inputs=both, order="goal, avoid", **kw))[0, 0] > 0
    calm = boids([[0, 0, 5.0]], (2.9, 0.3, 0))
    small = {**kw, "avoid": 0.0}
    assert np.allclose(V(cook("flock", calm, inputs=both, fuzziness=0.5, **small)), V(calm))
    assert not np.allclose(V(cook("flock", calm, inputs=both, fuzziness=0.0, **small)), V(calm))
    many = boids(np.tile([0, 0, 5.0], (400, 1)), (0, 0.5, 0), id=np.arange(400))
    x = V(cook("flock", many, inputs=both, **{**kw, "evaluation": "random"}))[:, 0]
    assert 140 < (x > 0).sum() < 260 and (x != 0).all()
    assert np.array_equal(x, V(cook("flock", many, 9, both, **{**kw, "evaluation": "random"}))[:, 0])  # each keeps its rule
    with pytest.raises(G.GraphError, match="no rule 'hover'"):
        cook("flock", g, order="hover")


def test_rules_only_in_the_air_or_on_land():
    walks = {**OFF, "goal": 1.0, "use_flight": False, "use_land": True}
    on = fly(boids([[0, 0, 0.05]], 0.0, pscale=[0.05]), 5, {"goal": boids([[5, 0, 0.0]])}, **walks)
    assert V(on)[0, 0] > 0.1
    off = fly(boids([[0, 0, 0.05]], 0.0, pscale=[0.05]), 5, {"goal": boids([[5, 0, 0.0]])}, only_air="goal", **walks)
    assert np.allclose(V(off)[0, :2], 0.0)
    assert V(cook("flock", boids([[0, 0, 5.0]], 0.0), inputs={"goal": boids([[5, 0, 5.0]])}, only_land="goal", air_speed_min=0.0, **{**OFF, "goal": 1.0}))[0, 0] == 0


# -- on land ------------------------------------------------------------------------------------------------------
WALK = {"use_flight": False, "use_land": True, "land_personal_space": 0.4, "ground": False}


def test_walking_keeps_to_uneven_ground():
    land = slab(0.0, 60.0, 0.4)
    r = np.random.default_rng(2)
    P = np.column_stack([r.uniform(-3, 3, (60, 2)), np.full(60, 1.0)])
    g = fly(boids(P, 0.0, pscale=np.full(60, 0.1)), 30, {"collider": land}, **WALK)
    gap = []

    def feet(g):
        from orrunfx.core.flock_nodes import Things

        z = g.P[:, 2] - np.array(Things(land).ray(g.P + [0, 0, 5.0], np.tile([0, 0, -1.0], (60, 1)), np.full(60, 50.0))[0]) * -1 - g.P[:, 2] - 5
        gap.append(np.abs(z - 0.1).max())

    g = fly(g, 90, {"collider": land}, each=feet, start=31, **WALK)
    assert max(gap) < 1e-3
    assert (np.asarray(g.read("point", "flock_state")) == F.LAND).all()
    assert np.median(np.linalg.norm(V(g), axis=1)) > 0.25
    up = np.asarray(g.read("point", "up"))
    assert (up[:, 2] > 0.8).all() and up[:, 2].min() < 0.999  # they tip with the ground


def test_falling_jumping_and_walls():
    g = boids([[0, 0, 5.0]], 0.0, pscale=[0.1])
    t = fly(g, 12, **{**WALK, "ground": True}, average=0.0)
    assert t.P[0, 2] == pytest.approx(5 - 0.5 * F.G * 0.5**2, abs=0.15)
    g = fly(g, 40, **{**WALK, "ground": True})
    assert g.P[0, 2] == pytest.approx(0.1, abs=1e-6)
    goal = {"goal": boids([[0.5, 0, 1.2]])}
    top = {}
    for jump in (0.0, 5.0):
        high = []
        fly(g, 48, goal, each=lambda g, h=high: h.append(g.P[0, 2]), start=60, **{**WALK, "ground": True}, land_jump_speed=jump)
        top[jump] = max(high)
    assert top[0.0] < 0.11 and top[5.0] == pytest.approx(0.1 + 25 / (2 * F.G), abs=0.2)
    box = cook("box_mesh", size=(1.0, 6.0, 2.0), center=(3.0, 0.0, 1.0))
    x = []
    fly(boids([[0, 0, 0.1]], (1.0, 0, 0), pscale=[0.1]), 96, {"collider": box, "goal": boids([[6, 0, 0.1]])}, each=lambda g: x.append(g.P[0].copy()),
        **{**WALK, "ground": True})  # fmt: skip
    x = np.array(x)
    assert not ((np.abs(x[:, 0] - 3) < 0.499) & (np.abs(x[:, 1]) < 2.999)).any() and x[:, 2].max() < 0.11


def test_landing_and_taking_off():
    both = {**OFF, "goal": 1.0, "separate": 1.0, "average": 0.3, "use_land": True, "wander": 0.1}
    down, vz = {"goal": boids([[12, 0, 0.0]])}, []
    g = crowd(12, 0.8, (0, 0, 5.0), v=(3.0, 0, 0))
    g.set_attrib("point", "pscale", np.full(12, 0.1))
    g = fly(g, 240, down, each=lambda g: vz.append(V(g)[:, 2].min()), **both)
    assert (np.asarray(g.read("point", "flock_state")) == F.LAND).all() and np.allclose(g.P[:, 2], 0.1)
    g = fly(g, 72, {"goal": boids([[12, 0, 8.0]])}, start=241, **both)
    assert (np.asarray(g.read("point", "flock_state")) == F.AIR).all() and g.P[:, 2].min() > 3.0


def test_the_land_stick_force():
    kw = {**WALK, "ground": True, **OFF}
    g = fly(boids([[0, 0, 0.1]], 0.0, pscale=[0.1]), 3, **kw)

    def pushed(a, stick):
        h = g.copy()
        h.set_attrib("point", "v", V(g) + [0, 0, a * DT])
        return fly(h, 3, start=4, land_stick_force=stick, **kw).P[0, 2]

    def slid(stick):
        h = g.copy()
        h.set_attrib("point", "v", V(g) + [0.5, 0, 0])
        return cook("flock", h, 4, land_stick_force=stick, **{**kw, "average": 1.0, "wander": 0.0}).read("point", "v")[0][0]

    assert slid(50.0) == pytest.approx(V(cook("flock", g, 4, land_stick_force=50.0, **{**kw, "average": 1.0, "wander": 0.0}))[0, 0])
    assert abs(slid(0.0) - slid(50.0)) > 0.1
    assert pushed(30.0, 50.0) == pytest.approx(0.1) and pushed(60.0, 50.0) > 0.15


def test_climbing_a_goal():
    ball = cook("sphere_mesh", radius=1.0, rows=24, columns=48, center=(4.0, 0.0, 1.0))
    r = []
    g = fly(boids([[0, 0, 0.1], [0, 0.6, 0.1]], (1.0, 0, 0), pscale=[0.1, 0.1]), 150, {"goal": ball}, use_climb=True, **{**WALK, "ground": True},
            each=lambda g: r.append(np.linalg.norm(g.P - [4, 0, 1.0], axis=1)))  # fmt: skip
    assert (np.asarray(g.read("point", "flock_state")) == F.CLIMB).all()
    assert np.allclose(np.array(r)[-30:], 1.1, atol=0.03)
    assert np.linalg.norm(V(g), axis=1).min() > 0.3  # crawling over it, not stuck


# -- fights -----------------------------------------------------------------------------------------------------------
def test_a_fight():
    team = np.array([0] * 12 + [1] * 3)
    r = np.random.default_rng(0)
    P = r.uniform(-1, 1, (15, 3)) + np.where(team[:, None], (6.0, 0, 8), (0, 0, 8.0))
    g = boids(P, 0.0, team=team, id=np.arange(15))
    f = cook("flock_fight", g, aggression=2.0)
    w = np.asarray(f.read("point", "fight"))
    assert (w[team == 0][:, 0] > 0.5).all() and (w[team == 1][:, 0] > 0.5).all()  # the many attack, the few flee
    assert np.allclose(cook("flock_fight", g, distance=1.0, flee_distance=1.0).read("point", "fight"), 0.0)
    for k in range(1, 160):
        g = cook("flock_fight", g, k, strength=2.0, range=1.5, aggression=100.0)
        g = fly(g, 1, start=k, air_speed_max=5.0)
    left = np.asarray(g.read("point", "team"))
    assert (left == 0).sum() >= 10 and (left == 1).sum() < 3
    hurt = cook("flock_fight", boids([[0, 0, 5], [0.5, 0, 5.0]], 0.0, team=[0, 1]), strength=24.0, remove=False)
    pair = boids([[0, 0, 5], [0.5, 0, 5.0]], 0.0, team=[0, 1])
    left = [np.asarray(cook("flock_fight", pair, strength=12.0, accuracy=a, remove=False).read("point", "health")).tolist() for a in (0.0, 1.0)]
    assert left[0] == [1.0, 1.0] and left[1] == pytest.approx([0.5, 0.5])
    assert hurt.group("point", "dead").all() and np.allclose(hurt.read("point", "fight"), 0.0)


def test_those_born_later_have_health_too():
    g = cook("flock_fight", boids([[0, 0, 5.0]], 0.0, team=[0]), health=3.0)
    g = cook("flock_fight", Geometry.merge([g, boids([[9, 0, 5.0]], 0.0, team=[1])]), 2, health=3.0)
    assert np.allclose(g.read("point", "health"), 3.0)


# -- how they are turned, and copies on them ---------------------------------------------------------------------
def test_banking_and_pitch():
    ring = {"path": cook("curve_shape", radius=4.0, position=(0.0, 0.0, 5.0))}
    kw = {**OFF, "path": 1.0, "path_width": 0.2, "speed": 0.8}
    g = fly(boids([[4, 0, 5.0]], (0, 4.0, 0)), 96, ring, **kw)
    lean = np.asarray(g.read("point", "up"))[0] @ -unit(g.P * [1, 1, 0])[0]
    assert lean == pytest.approx(np.sin(np.arctan(16 / 4 / F.G)), abs=0.08)  # a coordinated turn: tan = v^2 / (r g)
    flat = fly(boids([[4, 0, 5.0]], (0, 4.0, 0)), 96, ring, bank=0.0, **kw)
    assert flat.read("point", "up")[0][2] == pytest.approx(1.0)
    climb = boids([[0, 0, 5.0]], (1.0, 0, 1.0))
    assert cook("flock", climb, pitch=0.0, **OFF).read("point", "heading")[0].tolist() == pytest.approx([1, 0, 0])
    assert cook("flock", climb, **OFF).read("point", "heading")[0].tolist() == pytest.approx([0.5**0.5, 0, 0.5**0.5])


def test_pitch_changes_how_they_tip_and_not_how_they_fly():
    a, b = (fly(boids([[0, 0, 5.0]], (2.0, 0, 0)), 48, {"goal": boids([[3, 0, 20.0]])}, pitch=k) for k in (0.0, 1.0))
    assert np.allclose(a.P, b.P) and a.P[0, 2] > 7.0
    assert abs(a.read("point", "heading")[0][2]) < 1e-9 < b.read("point", "heading")[0][2]


def test_two_flocks_with_their_own_leaders():
    g = crowd(8, 1.0, v=(1.0, 0, 0))
    g.set_group("point", "a", np.arange(8) < 4)
    kw = {**OFF, "leader": 1.0}
    t = G.NODE_TYPES["flock"]
    for f in range(1, 6):
        for node, group, x in (("one", "a", 0.0), ("two", "!a", 5.0)):
            thing = Geometry.from_points([[x, 0, 20.0]])
            g = t.cook(G.Ctx(node, frame=f), {s.name: None for s in t.inputs} | {"geometry": g, "leader": thing}, {**t.defaults, **kw, "group": group})["geometry"]
    assert np.allclose(g.read("detail", "flock_one_leader_v"), 0.0) and np.allclose(g.read("detail", "flock_two_leader_v"), 0.0)


def test_climbers_take_off_from_danger_without_any_ground():
    ball = cook("sphere_mesh", radius=1.0, rows=24, columns=48, center=(0.0, 0.0, 5.0))
    kw = {"use_climb": True, "ground": False}
    g = fly(boids([[0, 0, 6.05]], (0.5, 0, 0), pscale=[0.1]), 5, {"goal": ball}, **kw)
    assert g.read("point", "flock_state")[0] == F.CLIMB
    g = fly(g, 5, {"goal": ball, "avoid": boids([g.P[0] + [0.5, 0, 0]])}, start=6, **kw)
    assert g.read("point", "flock_state")[0] == F.AIR


@pytest.mark.parametrize("front", ["x", "y", "z", "-x", "-y", "-z"])
def test_copies_face_their_motion(front):
    dart = cook("box_mesh", size=(1.0, 0.2, 0.1))
    v = np.array([[1.0, 0, 0], [0, -2.0, 0], [1.0, 1, 1], [0, 0, 3.0], [0, 0, 0]])
    c = cook("instance_on_points", inputs={"points": boids(np.zeros((5, 3)), v), "things": [dart]}, face=front)
    A = axes(c)
    own = np.eye(3)["xyz".index(front[-1])] * (-1 if front[0] == "-" else 1)
    assert np.allclose((A @ own)[:4], unit(v[:4]))
    assert np.allclose(np.linalg.det(A), 1.0) and np.allclose(A[4], np.eye(3))
    if front == "x":
        assert np.allclose(A[1] @ [0, 0, 1], [0, 0, 1])  # its top stays up
    old = cook("instance_on_points", inputs={"points": boids(np.zeros((5, 3)), v), "things": [dart]})
    assert np.allclose(axes(old), np.eye(3))


def test_how_fast_a_target_moves_is_known_at_any_steps_a_frame():
    t = G.NODE_TYPES["flock"]
    g = boids([[0, 0, 5.0]])
    for f in range(1, 5):
        thing = boids([[0.1 * min(f, 3), 0, 0]])
        del thing.attribs["point"]["v"]
        for k in range(4):  # what is outside the zone changes only from frame to frame
            ctx = G.Ctx("n", frame=f - 1 + (k + 1) / 4, dt=DT / 4)
            g = t.cook(ctx, {s.name: None for s in t.inputs} | {"geometry": g, "goal": thing}, dict(t.defaults))["geometry"]
            speed = np.asarray(g.read("detail", "flock_n_goal_v")).reshape(3)
            if f in (2, 3):
                assert speed.tolist() == pytest.approx([0.1 / DT, 0, 0])
    assert np.allclose(speed, 0.0)  # it has stopped
