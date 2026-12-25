"""A vehicle on its springs and tires against what the physics says (docs/plans/vehicles.md, the gates)."""

import math

import numpy as np
import pytest
from carts import FPS, cart, roll, shape, standing, told, vehicle
from orrunfx.anim.curve_path import Path
from orrunfx.fields.model import FieldModel
from orrunfx.rig.physical import qmat
from orrunfx.vehicle import drive as D
from orrunfx.vehicle import ground as GR
from orrunfx.vehicle import solve as S

G = 9.81
WAVE = np.linspace(0, 1, 200)
ROAD = Path.of(np.c_[60 * WAVE, 8 * np.sin(WAVE * 2 * np.pi), 0 * WAVE])
STILL = S.Order(motor=False, brake=1.0)


def slope(deg):
    a = math.tan(math.radians(deg))
    p = Path.of([[x, 0, -a * x] for x in (-200.0, 200.0)])
    return GR.Along(p, 0.1), a


def drive(vs, mode="simulate", path=ROAD, ground=None, steps=0, moving=True, end="stop", **keyed):
    return D.Run(vs, ground or GR.Flat(0.0), path, D.Settings(mode=mode, steps=steps, moving=moving, end=end), told(**keyed), FPS)


def test_it_stands_with_its_weight_on_the_wheels_and_stays_put_on_a_slope():
    v = vehicle()
    t = S.Train([standing(v)], GR.Flat(0.0), FPS)
    roll(t, 1.5, STILL)
    assert t.cars[0].s.load.sum() == pytest.approx(v.total * G, rel=0.01)
    hill, a = slope(15)
    c = D._on_ground(v, (0.0, 0.0), 0.0, hill, 50.0)
    t = S.Train([c], hill, FPS)
    roll(t, 1.5, STILL)
    was = c.s.x.copy()
    roll(t, 3.0, STILL)
    assert np.linalg.norm(c.s.x - was) < 0.005


def test_it_rolls_down_a_slope_as_fast_as_it_should():
    v = vehicle(rolling_resistance=0.0)
    hill, _ = slope(5)
    c = D._on_ground(v, (0.0, 0.0), 0.0, hill, 50.0)
    t = S.Train([c], hill, FPS)
    roll(t, 1.0, STILL)
    a, x = np.linalg.norm(c.s.v), c.s.x.copy()
    roll(t, 3.0, S.Order(motor=False))
    turning = 1.0 + float((v.spin_inertia / v.radius**2).sum()) / v.total
    want = 0.5 * G * math.sin(math.radians(5)) / turning * 9.0
    assert np.linalg.norm(c.s.x - x) == pytest.approx(want, rel=0.02)
    assert a < 0.01


def test_it_swings_at_its_springs_rate():
    v = vehicle(damping=0.05, softness=0.004)
    c = standing(v)
    c.s.x[2] += 0.02
    c.s.u -= 0.02
    z = []
    t = S.Train([c], GR.Flat(0.0), FPS)
    roll(t, 3.0, S.Order(motor=False), lambda _t: z.append(c.s.x[2]))
    z = np.array(z) - np.mean(z)
    up = np.flatnonzero((z[1:] > 0) & (z[:-1] <= 0))
    rate = (len(up) - 1) / ((up[-1] - up[0]) * 3.0 / len(z))
    both = 1.0 / (1.0 / v.spring + 1.0 / v.tire_spring)
    assert rate == pytest.approx(math.sqrt(both.sum() / v.mass) / (2 * math.pi), rel=0.05)


def test_it_brakes_within_its_grip():
    v = vehicle(grip=0.7, braking=100.0)
    c = standing(v)
    t = S.Train([c], GR.Flat(0.0), FPS)
    roll(t, 1.0, STILL)
    c.s.v[0], c.s.spin = 12.0, np.full(4, 12.0) / v.radius
    x = c.s.x[0]
    roll(t, 3.5, STILL)
    assert abs(c.s.v[0]) < 0.02
    assert c.s.x[0] - x == pytest.approx(12.0**2 / (2 * 0.7 * G), rel=0.05)


def test_it_turns_in_the_circle_its_wheels_point_round_and_leans_outward():
    v = vehicle()
    c = standing(v)
    at = []
    t = S.Train([c], GR.Flat(0.0), FPS)
    roll(t, 16.0, S.Order(speed=2.0, steer=math.radians(20)), lambda s: at.append(c.point(np.array([v.rear, 0, 0]))[:2].copy()) if s > 5 else None)
    p = np.array(at)
    A = np.c_[2 * p, np.ones(len(p))]
    mid = np.linalg.lstsq(A, (p**2).sum(1), rcond=None)[0]
    assert math.sqrt(mid[2] + mid[0] ** 2 + mid[1] ** 2) == pytest.approx((v.front - v.rear) / math.tan(math.radians(20)), rel=0.03)


@pytest.mark.parametrize("speed,holds", [(0.9, True), (1.15, False)])
def test_it_holds_a_corner_up_to_its_grip(speed, holds):
    r = 25.0
    a = np.linspace(0, 2 * np.pi, 200)[:-1]
    ring = Path.of(np.c_[r * np.cos(a), r * np.sin(a), 0 * a], closed=True)
    st = D.Settings(mode="simulate", limits=False)
    v = vehicle(shape(z=0.55), grip=0.8, drive="all")
    top = math.sqrt(0.8 * G * r)
    run = D.Run([v], GR.Flat(0.0), ring, st, told(speed=lambda f: top * min(0.6 + f / 240, speed)), FPS)
    run.at(24 * 8)
    off = [f.off for f in run.frames[-48:]]
    assert (max(off) < 0.12 * r) == holds, max(off)


def test_a_corner_presses_the_outer_wheels():
    v = vehicle(shape(z=0.55))
    c = standing(v)
    t = S.Train([c], GR.Flat(0.0), FPS)
    seen = []
    roll(t, 8.0, S.Order(speed=6.0, steer=math.radians(8)), lambda s: seen.append((c.s.load.copy(), c.s.v.copy(), c.s.w[2])) if s > 6 else None)
    load = np.mean([s[0] for s in seen], 0)
    side = np.mean([np.linalg.norm(s[1][:2]) * s[2] for s in seen])
    high = v.total * float(np.mean([c.s.x[2]]))  # (nearly all of its weight is the body)
    high = v.mass * c.s.x[2] + float((v.wheel_mass * v.radius).sum())
    assert load[1::2].sum() - load[0::2].sum() == pytest.approx(2 * high * side / 1.6, rel=0.05)


def test_it_follows_the_path_exactly_and_its_wheels_roll_the_way():
    v = vehicle()
    run = drive([v], "follow path", speed=6.0)
    turn = []
    for f in range(0, 97, 8):
        fr = run.at(f)
        c = fr.cars[0]
        mid = c.x + qmat(c.q) @ np.array([0.5 * (v.front + v.rear), 0, 0])
        assert np.linalg.norm(mid[:2] - ROAD.at(fr.metres).place[:2]) < 0.02  # (0.02: it leans about its springs)
        turn.append((fr.metres, float((c.turn[2:] * (v.radius[2:] - 0.4 * c.press[2:])).mean())))
    way = turn[-1][0] - turn[0][0]
    assert turn[-1][1] - turn[0][1] == pytest.approx(way, rel=0.01)


def test_it_steers_itself_along_the_path_and_stops_at_its_end():
    v = vehicle()
    run = drive([v], speed=8.0)
    run.at(24 * 11)
    assert max(f.off for f in run.frames[:200]) < 0.25 * v.base
    assert abs(run.frames[-1].cars[0].speed) < 0.2
    back = drive([v], speed=-3.0, path=Path.of(ROAD.points[::-1]))
    assert max(back.at(f).off for f in range(0, 80, 5)) < 0.25 * v.base or back.frames[-1].metres == 0.0


def test_wheels_neither_sink_nor_float_on_bumpy_ground():
    n = {"land": {"kind": "box", "size": [200, 200, 4], "transform": {"translate": [0, 0, -2]}},
         "ramp": {"kind": "box", "size": [30, 60, 4], "transform": {"translate": [25, 0, 0], "rotate": [0, -12, 0]}},
         "dome": {"kind": "sphere", "radius": 6.0, "transform": {"translate": [5, 0.5, -5.75]}}}  # fmt: skip
    n["root"] = {"kind": "union", "children": list(n)}
    land = FieldModel(n, "root")
    v = vehicle()
    line = Path.of([[0, 0, 0], [30, 0, 0]])
    for mode in D.MODES:
        run = drive([v], mode, line, GR.Field(land, 0.35 / 8), speed=4.0, end="go on")
        for f in range(140):
            c = run.at(f).cars[0]
            R = qmat(c.q)
            hub = c.x + (v.hub + c.u[:, None] * [0, 0, 1]) @ R.T
            gap = land.distance(hub) - c.high  # (the tire is drawn cut off this far below its middle)
            on = c.load > 0
            assert np.abs(gap[on]).max(initial=0) < 0.0055, (mode, f, gap)  # (5.2 mm once, where the dome's rim cuts in)


def test_a_cart_hangs_on_its_hitch_and_cuts_the_corner():
    c = cart()
    v = vehicle(hitch=(-2.3, 0.0, 0.5))
    r = 12.0
    a = np.linspace(0, 2 * np.pi, 200)[:-1]
    ring = Path.of(np.c_[r * np.cos(a), r * np.sin(a), 0 * a], closed=True)
    for mode in D.MODES:
        run = D.Run([v, c], GR.Flat(0.0), ring, D.Settings(mode=mode), told(speed=2.0), FPS)
        run.at(24 * 20)
        one, two = run.train.cars
        gap = [np.linalg.norm((f.cars[0].x + qmat(f.cars[0].q) @ v.hitch) - (f.cars[1].x + qmat(f.cars[1].q) @ c.coupling)) for f in run.frames]
        assert max(gap) < 0.002, (mode, max(gap))
        hook = np.linalg.norm(one.point(v.hitch)[:2])
        axle = np.linalg.norm(two.point(c.hub.mean(0))[:2])
        assert axle == pytest.approx(math.sqrt(hook**2 - np.linalg.norm((c.coupling - c.hub.mean(0))[:2]) ** 2), rel=0.03)


def test_twice_the_steps_give_the_same_drive():
    v = vehicle()
    for mode in D.MODES:
        a = drive([v], mode)
        b = drive([v], mode, steps=2 * a.n)
        far = max(np.linalg.norm(a.at(f).cars[0].x - b.at(f).cars[0].x) for f in range(0, 97, 12))
        assert far < 0.01 * a.at(96).metres


@pytest.mark.parametrize("s", [0.02, 20.0])
def test_toys_and_giants(s):
    v = vehicle(shape(s))
    for mode in D.MODES:
        run = drive([v], mode, Path.of(ROAD.points * s), speed=8 * math.sqrt(s))
        c = run.at(48).cars[0]
        assert abs(c.x[2] / s - 0.88) < 0.05 and max(f.off for f in run.frames) < 0.6 * v.base


@pytest.mark.parametrize("xs,ys", [((0,), (0,)), ((1, -1), (0,)), ((1.6, -0.7, -1.6), (0.8, -0.8)), ((1.8, 0.7, -0.7, -1.8), (0.8, -0.8))])
def test_any_number_of_wheels(xs, ys):
    v = vehicle(shape(xs=xs, ys=ys))
    assert v.balance == (len(ys) == 1)
    for mode in D.MODES:
        run = drive([v], mode, speed=6.0)
        c = run.at(72).cars[0]
        load = np.mean([run.at(f).cars[0].load.sum() for f in range(48, 73)])
        assert qmat(c.q)[2, 2] > (0.9 if v.balance else 0.97) and max(f.off for f in run.frames) < 0.7 and load == pytest.approx(v.total * G, rel=0.05)


def test_a_drawbar_steers_the_front_axle():
    v = vehicle(steering="drawbar", drive="none", coupling=(3.0, 0.0, 0.5))
    run = drive([v], speed=3.0)
    assert run.pulled
    c = max((run.at(f).cars[0] for f in range(24, 160, 6)), key=lambda c: abs(c.steer[0]))
    assert 0.05 < abs(c.steer[0]) < 1.4 and np.allclose(c.steer[2:], 0.0)
    assert np.linalg.norm(c.bar) == pytest.approx(np.linalg.norm(v.coupling - v.pivot), rel=0.002)


def test_frames_in_any_order_and_between():
    v = vehicle()
    a, b = drive([v]), drive([v])
    late = a.at(40).cars[0].x
    for f in (40, 7, 23):
        assert np.array_equal(a.at(f).cars[0].x, b.at(f).cars[0].x)
    assert np.array_equal(b.at(40).cars[0].x, late)
    mid = a.at(20.5).cars[0].x
    assert np.allclose(mid, 0.5 * (a.at(20).cars[0].x + a.at(21).cars[0].x))


def test_drift_turns_the_nose_in_and_offsets_move_it():
    a = np.linspace(0, 2 * np.pi, 200)[:-1]
    ring = Path.of(np.c_[20 * np.cos(a), 20 * np.sin(a), 0 * a], closed=True)
    v = vehicle()
    run = D.Run([v], GR.Flat(0.0), ring, D.Settings(), told(speed=12.0, drift=1.0, overshoot=1.0), FPS)
    c = run.at(100).cars[0]
    R = qmat(c.q)
    way = math.degrees(math.atan2(R[1, 0], R[0, 0]) - math.atan2(c.x[1], c.x[0])) % 360 - 90
    assert 15 < way < 38 and np.linalg.norm(c.x[:2]) > 20.3
    plain = D.Run([v], GR.Flat(0.0), ring, D.Settings(), told(), FPS).at(30).cars[0]
    moved = D.Run([v], GR.Flat(0.0), ring, D.Settings(), told(move=(0, 0, 1.0), turn=(0, 0, 90.0)), FPS).at(30).cars[0]
    assert moved.x[2] - plain.x[2] == pytest.approx(1.0, abs=0.02)
    assert (qmat(plain.q).T @ qmat(moved.q))[1, 0] == pytest.approx(1.0, abs=1e-3)


def test_offset_factor_moves_it_by_keys():
    v = vehicle()
    st = D.Settings(along="offset")
    run = D.Run([v], GR.Flat(0.0), ROAD, st, told(offset=lambda f: min(max(f, 0) / 96, 1.0)), FPS)
    assert run.at(48).metres == pytest.approx(0.5 * ROAD.length, rel=1e-6)
