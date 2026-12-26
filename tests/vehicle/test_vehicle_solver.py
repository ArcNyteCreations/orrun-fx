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
from orrunfx.vehicle import model as M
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


def tread(v, c, i):
    """Points on wheel ``i``'s tire as it is drawn: round, but for its flats."""
    R = qmat(c.q)
    hub = c.x + R @ (v.hub[i] + [0, 0, c.u[i]])
    ax = R @ np.array([-np.sin(c.steer[i]), np.cos(c.steer[i]), 0.0])
    up = np.array([0, 0, 1.0]) - ax[2] * ax
    up /= np.linalg.norm(up)
    a, y = np.linspace(-1.5, 1.5, 72), np.linspace(-0.5, 0.5, 7) * v.width[i]
    way = -np.cos(a)[:, None] * up + np.sin(a)[:, None] * np.cross(ax, up)
    r = np.full((72, 7), v.radius[i])
    for n, h in ((c.normal[i] / np.linalg.norm(c.normal[i]), c.high[i]), (c.edge[i, :3], c.edge[i, 3])):
        k = -(way @ n)[:, None]
        r = np.where((k > 1e-6) & (h > 0), np.minimum(r, (h + y * (ax @ n)) / np.maximum(k, 1e-6)), r)
    return (hub + r[..., None] * way[:, None, :] + y[None, :, None] * ax).reshape(-1, 3)


@pytest.mark.parametrize("mode", D.MODES)
def test_tires_lie_on_bumpy_ground(mode):
    n = {"land": {"kind": "box", "size": [200, 200, 4], "transform": {"translate": [0, 0, -2]}},
         "ramp": {"kind": "box", "size": [30, 60, 4], "transform": {"translate": [28, 0, 0], "rotate": [0, -12, 0]}}}  # fmt: skip
    for i, (x, y, r, h) in enumerate(((5, 0.5, 6.0, 0.25), (8, -1.2, 4.0, 0.2), (9.5, 0.9, 9.0, 0.3), (11, -0.4, 5.0, 0.12))):  # they overlap: creases
        n[f"dome{i}"] = {"kind": "sphere", "radius": r, "transform": {"translate": [x, y, h - r]}}
    n["root"] = {"kind": "union", "children": list(n)}
    land = FieldModel(n, "root")
    v = vehicle()
    run = drive([v], mode, Path.of([[0, 0, 0], [30, 0, 0]]), GR.Field(land, 0.35 / 8), speed=4.0, end="go on")
    deep = []
    for f in range(0, 140, 2):
        c = run.at(f).cars[0]
        for i in range(4):
            gap = land.distance(tread(v, c, i)).min()
            deep.append(-gap)
            assert gap < 0.005 or c.load[i] < 0.05 * v.load[i], (f, i, gap)
    # (two flats can't follow three slopes that meet under one tire: a frame there may be a little deeper)
    assert np.percentile(deep, 99) < 0.005 and max(deep) < 0.01, sorted(deep)[-5:]


def test_wheels_roll_the_way_up_a_hill_too():
    v = vehicle()
    path = Path.of([[0, 0, 0], [60, 0, 60 * np.tan(np.radians(25))]])
    run = drive([v], "follow path", path, GR.Along(path, 0.1), speed=6.0)
    a, b = run.at(24), run.at(72)
    c = b.cars[0]
    assert np.allclose((c.turn - a.cars[0].turn) * (v.radius - 0.4 * c.press), b.metres - a.metres, rtol=2e-3)


@pytest.mark.parametrize("points,speed", [
    ([(0, 0, 0), (15, 12, 0), (30, 0, 0), (45, -12, 0), (60, 0, 0)], 12.0),  # sharp corners
    ([(0, 0, 0), (10, 0, 0), (14, 0, 4), (30, 0, 4)], 8.0),  # 45 degrees up
])  # fmt: skip
def test_a_led_vehicle_is_not_turned_over_or_thrown(points, speed):
    path = Path.of(points)
    run = drive([vehicle()], "follow path", path, GR.Along(path, 0.09), speed=speed)
    run.at(120)
    up = min(qmat(f.cars[0].q)[2, 2] for f in run.frames)
    high = max(f.cars[0].x[2] - path.at(f.metres).place[2] for f in run.frames)
    assert up > (0.97 if points[2][2] == 0 else 0.35) and high < 2.5


@pytest.mark.parametrize("make", [
    lambda: vehicle(steering="rear"), lambda: vehicle(shape(xs=(1, -1), ys=(0,))), lambda: vehicle(shape(0.05, xs=(1, -1), ys=(0,)))])  # fmt: skip
def test_rear_steering_and_bicycles_keep_to_the_path(make):
    v = make()
    s = v.base / 2.5
    x = np.linspace(0, 1, 200)
    run = drive([v], "simulate", Path.of(np.c_[60 * x, 8 * np.sin(2 * np.pi * x), 0 * x] * s), speed=6.0 * np.sqrt(s))
    run.at(150)
    assert max(f.off for f in run.frames) < 0.25 * v.base and run.frames[-1].metres > 30 * s


def test_ends_backing_up_and_top_speed():
    line = Path.of([[0, 0, 0], [20, 0, 0]])
    v = vehicle()
    c = drive([v], "simulate", line, speed=8.0, end="go on").at(140).cars[0]
    assert c.x[0] > 35 and abs(c.x[1]) < 0.05  # straight on past the end
    back = drive([v], "simulate", line, speed=lambda f: 8.0 if f < 110 else -3.0)
    assert back.at(108).cars[0].speed < 0.05 and back.at(108).wanted == 0.0 and back.at(160).cars[0].x[0] < back.at(108).cars[0].x[0] - 2
    slow = drive([vehicle(top_speed=5.0)], "follow path", Path.of([[0, 0, 0], [90, 0, 0]]), speed=20.0)
    assert slow.at(48).metres == pytest.approx(10.0, rel=1e-3)
    assert drive([vehicle(braking=0.0)], "follow path", line, speed=4.0).at(24).metres > 3


def test_a_bridge_over_its_own_road():
    a = np.linspace(0, 2 * np.pi, 80)
    path = Path.of(np.c_[30 * np.sin(a), 20 * np.sin(2 * a), 2.5 - 2.5 * np.cos(a)])  # an eight, 5 m up where it crosses
    g = GR.Along(path, 0.09)
    m = path.length / 2
    s = path.at(m)
    left = np.array([-s.direction[1], s.direction[0], 0]) / np.hypot(*s.direction[:2])
    p = s.place + np.linspace(-1, 1, 9)[:, None] * left + [0, 0, 0.1]
    assert np.allclose(g.height(p), 5.0, atol=0.02)


def test_a_drive_that_breaks_says_so_every_time():
    run = drive([vehicle()], "simulate", speed=5.0)
    run.at(3)
    run.train.cars[0].s.x[0] = np.nan
    for _ in range(2):
        with pytest.raises(M.VehicleError, match="ran away"):
            run.at(9)
    assert run.at(2).cars[0].x[0] > 0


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


def dropped(high=0.1, **kw):
    """(how high it springs back as a share of the drop, the hardest knock in G, how far its body goes down past its rest)."""
    v = vehicle(**kw)
    t = S.Train([standing(v)], GR.Flat(0.0), FPS)
    c = t.cars[0]
    roll(t, 0.5, STILL)
    rest = c.s.x[2]
    c.s.x[2] += high
    z, knock, last, n = [], [], [0.0], t.steps()

    def note(_t):
        z.append(c.s.x[2] - rest)
        knock.append((c.s.v[2] - last[0]) * n * FPS / G + 1.0)
        last[0] = c.s.v[2]

    roll(t, 1.5, STILL, note)
    z = np.array(z)
    assert abs(z[-1]) < 0.002  # it comes to rest where it stood
    return max(z[int(np.argmin(z)) :].max(), 0.0) / high, max(knock), -z.min()


def test_without_springs_and_with_hard_wheels_it_knocks_harder():
    _, soft, deep = dropped()
    _, tires, _ = dropped(suspension=False)
    back, hard, sunk = dropped(suspension=False, wheel_type="hard")
    assert soft < 2.5 and tires > 1.5 * soft and hard > 1.8 * tires, (soft, tires, hard)
    assert sunk < 0.02 < deep and 0.1 < back < 0.6  # nothing gives, and it hops


def test_bumps_shake_a_wagon_more_than_a_car():
    x = np.linspace(-20, 80, 4001)
    bumps = GR.Along(Path.of(np.c_[x, 0 * x, 0.02 * np.sin(2 * np.pi * x / 1.7)]), 0.02)
    shake = []
    for kw in ({}, {"suspension": False}, {"suspension": False, "wheel_type": "hard"}):
        v = vehicle(**kw)
        run = drive([v], "follow path", Path.of([[-15.0, 0, 0], [70.0, 0, 0]]), bumps, speed=8.0)
        run.at(72)
        over = np.array([v.front, 0.0, 0.0])  # its body over the front axle
        c = np.array([(f.cars[0].x + qmat(f.cars[0].q) @ over)[2] for f in run.frames[24:73]])
        shake.append(float(np.ptp(c)) / 0.04)
    assert shake[0] < 0.6 and shake[1] > 1.2 and shake[2] > 1.2 * shake[1], shake  # springs take the bump, a wagon hops over it


def test_a_hard_wheel_stays_round_and_stands_on_the_ground():
    x = np.linspace(-20, 80, 2001)
    path = Path.of(np.c_[x, 0 * x, 0.05 * np.sin(2 * np.pi * x / 6.0)])
    v = vehicle(suspension=False, wheel_type="hard")
    ground = GR.Along(path, 0.02)
    run = drive([v], "follow path", Path.of([[-15.0, 0, 0], [70.0, 0, 0]]), ground, speed=4.0)
    run.at(60)
    a = np.linspace(-1.2, 1.2, 97)
    for f in run.frames[20:61]:
        s = f.cars[0]
        assert not s.press.any() and not s.edge.any()
        R = qmat(s.q)
        for i in range(4):
            hub = s.x + R @ (v.hub[i] + [0, 0, s.u[i]])
            rim = hub + v.radius[i] * (np.sin(a)[:, None] * R[:, 0] - np.cos(a)[:, None] * R[:, 2])
            clear = rim[:, 2] - ground.height(rim)
            assert clear.min() > -0.002, clear.min()
            if s.load[i] > 0:
                assert clear.min() < 0.004


def test_wheels_can_be_hard_or_unsprung_one_by_one():
    f = shape()
    ws = M.wheels_of([{"part": "wheel0", "hard": True}, "wheel1", {"part": "wheel2", "sprung": False}, "wheel3"])
    from carts import settings
    from orrunfx.vehicle import parts as P

    sh, ws = P.measure(f, ws, "+X")
    v = M.build("v", sh, ws, settings())
    assert v.hard.tolist() == [True, False, False, False] and v.sprung.tolist() == [True, True, False, True]
    assert v.spring[2] > 50 * v.spring[3] and v.tire_spring[0] > 10 * v.tire_spring[1]
    assert M.wheels_of([w.to_dict() for w in ws])[0].hard is True
    with pytest.raises(M.VehicleError, match="true or false"):
        M.wheels_of([{"part": "a", "hard": 1}])
