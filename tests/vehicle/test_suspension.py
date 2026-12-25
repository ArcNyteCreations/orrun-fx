"""Axles, arms, springs and shocks that carry the wheels (docs/plans/vehicle-suspension.md, the gates)."""

import math

import numpy as np
import pytest
from carts import FPS, roll, standing, told, vehicle
from orrunfx.anim.curve_path import Path
from orrunfx.rig.physical import qmat
from orrunfx.vehicle import drive as D
from orrunfx.vehicle import ground as GR
from orrunfx.vehicle import linkage as L
from orrunfx.vehicle import model as M
from orrunfx.vehicle import nodes as N
from orrunfx.vehicle import parts as P
from orrunfx.vehicle import samples as SA
from orrunfx.vehicle import solve as S
from rigs import field, rigged

G = 9.81
STILL = S.Order(motor=False, brake=1.0)
WANT = {"solid axle": "solid axle", "leaf springs": "solid axle", "trailing arm": "arm", "double wishbone": "double wishbone", "strut": "strut"}


@pytest.fixture(scope="module")
def made():
    return {k: rigged(k) for k in SA.KINDS}


@pytest.mark.parametrize("kind", SA.KINDS)
def test_every_kind_is_recognised_and_stands_as_it_was_modelled(made, kind):
    v = made[kind]
    kinds = [g.kind for g in v.links.groups]
    assert kinds == {"motorcycle": ["fork", "arm"], "wagon": ["pivot axle", "fixed"]}.get(kind, [WANT.get(kind)] * len(kinds))
    c = standing(v)
    t = S.Train([c], GR.Flat(0.0), FPS)
    roll(t, 1.5, STILL)
    assert c.s.load.sum() == pytest.approx(v.total * G, rel=0.01)
    assert np.abs(c.s.u).max() < 0.002 and abs(c.s.x[2] - v.com[2] + c.s.press.mean()) < 0.002


def spots(g, u):
    """Where the joints of a wishbone or strut are for a wheel that has gone up by u."""
    w = g.way
    p = w.pose(u)
    return {k: L._at(p[a], q) for k, a, q in (("low", "arms", w.lo), ("low2", "upright", w.lo), ("high", "upper_arms", w.ho), ("high2", "upright", w.ho))}


def test_wishbones_and_their_upright_keep_their_length(made):
    v = made["double wishbone"]
    for g in v.links.groups:
        for u in np.linspace(-1, 1, 21) * v.travel[g.wheels[0]]:
            s = spots(g, float(u))
            assert np.linalg.norm(s["low"] - s["low2"]) < 1e-9 and np.linalg.norm(s["high"] - s["high2"]) < 1e-5
            assert np.linalg.norm(s["high"] - s["low"]) == pytest.approx(g.way.long, abs=1e-5)
            assert L._at(g.way.pose(float(u))["upright"], g.way.hub)[2] - g.way.hub[2] == pytest.approx(u, abs=1e-4)


def test_a_trailing_arm_carries_its_wheel_on_a_circle(made):
    v = made["trailing arm"]
    u = np.array([0.1, -0.08, 0.05, 0.0])
    hub = v.links.state(u)[0] + v.com
    for g in v.links.groups:
        i, w = g.wheels[0], g.way
        assert abs(w.axis[1]) > 0.999 and w.hinge[0] - w.hub[0] == pytest.approx(0.55, abs=0.03)
        assert np.linalg.norm(hub[i] - w.hinge) == pytest.approx(np.linalg.norm(w.hub - w.hinge), abs=1e-4)
        assert hub[i, 2] - w.hub[2] == pytest.approx(u[i], abs=1e-4)


def test_only_a_solid_axle_tips_the_other_wheel(made):
    u = np.array([0.1, 0.0, 0.0, 0.0])
    tip = {k: np.degrees(np.arctan2(made[k].links.state(u)[1][:, 2, 1], made[k].links.state(u)[1][:, 1, 1])) for k in ("solid axle", "double wishbone")}
    want = math.degrees(0.1 / 1.6)
    assert tip["solid axle"] == pytest.approx([want, want, 0.0, 0.0], abs=0.1)
    assert abs(tip["double wishbone"][0]) > 0.2 and np.abs(tip["double wishbone"][1:]).max() < 1e-6


@pytest.mark.parametrize("kind", [k for k in SA.KINDS if k != "wagon"])
def test_the_speeds_it_gives_are_those_of_its_places(made, kind):
    """What the forces go by, against moving the wheels a little."""
    ln = made[kind].links
    u = 0.35 * ln.travel * np.array([1.0, -0.6, 0.3, 0.8])[: len(ln.travel)]
    hub, K, J, W = ln.state(u)
    s, Gs = ln.squeezed(u)
    e = 0.02 * float(ln.travel.min())
    for j in range(len(u)):
        d = np.zeros(len(u))
        d[j] = e
        a, b = ln.state(u + d), ln.state(u - d)
        assert (a[0] - b[0]) / (2 * e) == pytest.approx(J[:, j], abs=0.01)
        turn = (a[1] - b[1]) / (2 * e) @ np.swapaxes(K, 1, 2)
        assert np.stack([turn[:, 2, 1], turn[:, 0, 2], turn[:, 1, 0]], 1) == pytest.approx(W[:, j], abs=0.03)
        assert (ln.squeezed(u + d)[0] - ln.squeezed(u - d)[0]) / (2 * e) == pytest.approx(Gs[:, j], abs=0.02)


def test_a_wheel_feels_its_spring_times_its_leverage_squared():
    v = rigged("double wishbone", L.Spec(stiffness=20000.0))
    ln = v.links
    k = next(i for i, p in enumerate(ln.pushers) if ln.groups[p.group].wheels == [0])
    p, w = ln.pushers[k], ln.groups[ln.pushers[k].group].way
    e = 1e-3
    far = [np.linalg.norm(p.top - L._at(w.pose(x)["arms"], p.low)) for x in (e, -e)]
    lever = (far[1] - far[0]) / (2 * e)
    assert 0.3 < lever < 0.9  # it stands inboard: it moves less than the wheel does
    assert ln.squeezed(np.zeros(4))[1][k, 0] == pytest.approx(lever, rel=0.01)
    heavier = 60.0  # N more on that corner, on the solver's own scales
    down = ln.push(np.array([heavier / (20000 * lever**2), 0, 0, 0]))[0] - ln.push(np.zeros(4))[0]
    assert down[0] == pytest.approx(heavier, rel=0.03)


def _drift(v) -> float:
    """How much an undamped vehicle gains or loses in a second of bouncing, as a share of what its springs take and give."""
    c = standing(v)
    c.s.x[2] += 0.012
    c.s.w = np.array([0.4, 0.3, 0.0])
    t = S.Train([c], GR.Flat(0.0), FPS)
    n = 8 * t.steps()
    ln, all_, sprung = v.links, [], []
    for _ in range(int(FPS) * n):
        t.step(1.0 / FPS / n, [S.Order(motor=False)])
        s = c.s
        hub = s.x + (ln.state(s.u)[0] if ln is not None else v.hub + s.u[:, None] * S.UP) @ c.R.T
        wv = s.v + np.cross(s.w, hub - s.x) + s.ud[:, None] * c.R[:, 2]
        wb = c.R.T @ s.w
        goes = 0.5 * v.mass * s.v @ s.v + 0.5 * wb @ v.inertia @ wb + 0.5 * v.wheel_mass @ wv[:, 2] ** 2
        high = G * (v.mass * s.x[2] + v.wheel_mass @ hub[:, 2])
        if ln is None:
            held = v.load @ s.u + 0.5 * v.spring @ s.u**2
        else:
            q = ln.squeezed(s.u)[0]
            held = ln.before @ q + 0.5 * ln.k @ q**2 + ln.rest @ s.u
        sprung.append(held)
        all_.append(goes + high + held + 0.5 * v.tire_spring @ s.press**2)
    return float(np.ptp(all_) / np.ptp(sprung))


@pytest.mark.parametrize("kind", ["plain", "solid axle", "trailing arm", "double wishbone", "strut"])
def test_undamped_its_linkage_neither_gains_nor_loses(kind):
    free = {"damping": 0.0, "grip": 0.0, "rolling_resistance": 0.0, "tire_bounce": 1.0}
    v = vehicle(**free) if kind == "plain" else rigged(kind, L.Spec(damping=0.0), **free)
    assert _drift(v) < 0.08  # (the solver without a linkage drifts as much)


class Twisted:
    """Ground that turns like a propeller along x."""

    def height(self, p, eye=None):
        return 0.045 * p[:, 0] * p[:, 1]

    def distance(self, p):
        return p[:, 2] - self.height(p)

    def normal(self, p):
        return np.tile(S.UP, (len(p), 1))


def test_a_rocking_axle_keeps_all_four_wheels_down():
    down = {}
    f = field("wagon")
    for front in ("pivot axle", "fixed"):
        v = rigged("wagon", L.Spec(type=front, axle="front"), L.Spec(type="fixed", axle="rear"), f=f)
        c = D._on_ground(v, (0.0, 0.0), 0.0, Twisted(), 50.0)
        t = S.Train([c], Twisted(), FPS)
        roll(t, 1.5, STILL)
        down[front] = c.s.load / v.total / G
    assert down["pivot axle"].min() > 0.15 and down["fixed"].min() < 0.03, down


@pytest.mark.parametrize("kind", [k for k in SA.KINDS if k not in ("wagon", "leaf springs")])
def test_drawn_parts_stay_on_their_mounts(made, kind):
    v = made[kind]
    f = field(kind)
    n = len(v.radius)
    u = v.travel * np.array([0.7, -0.5, -0.6, 0.4])[:n]
    s = S.Car(v, [3.0, 2.0, 1.0], S.quat_z(0.6)).s
    s.u, s.steer = u, np.radians([12.0, 10.0, 0.0, 0.0][:n])
    out = N.pose_unit(N.Unit(v, f), v, s, "now", 1.0)
    tr = P.Tree(out)
    R, ln = qmat(s.q), v.links
    where = lambda p: s.x + R @ (p - v.com)  # noqa: E731
    k = np.array([-math.sin(v.caster), 0.0, math.cos(v.caster)])
    poses = ln.poses(u, s.steer, lambda _i, a: N._about(k, a))
    seen = 0
    for p in ln.parts:
        if p.how not in ("body", "rod", "stretch"):
            continue
        top = where(L._at(poses[p.group].get("head", L.STILL), p.top))
        low = where(L._at(poses[p.group][p.on], p.low))
        way = (low - top) / np.linalg.norm(low - top)
        want = [top + p.seat[0] * way] if p.how == "body" else [low] if p.how == "rod" else []
        for q in want:  # the end of a rod lies on its mount
            assert abs(tr.distance(p.part, q[None])[0]) < 0.025, (p.part, tr.distance(p.part, q[None]))
        if p.how == "stretch":  # and a coil reaches from one seat to the other
            lo, hi = top + p.seat[0] * way, low - p.seat[1] * way
            near = [float(np.min(tr.distance(f"{p.part}:moved", x + 0.06 * d))) for x in (lo, hi) for d in [_ring(way)]]
            assert max(near) < 0.02, (p.part, near)
        seen += 1
    assert seen >= 3
    for g in ln.groups:  # each wheel sits where its linkage holds it
        for i in g.wheels:
            hub = where(ln.state(u)[0][i] + v.com)
            assert tr.distance(v.wheels[i].part, hub[None])[0] < -0.09


def _ring(way):
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    x = np.cross(way, [0.3, 0.9, 0.1])
    x /= np.linalg.norm(x)
    return np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(way, x)


def test_a_leaf_spring_bends_with_its_axle(made):
    v = made["leaf springs"]
    s = S.Car(v, v.com, S.quat_z(0.0)).s
    s.u = np.array([0.08, 0.08, 0.0, 0.0])
    tr = P.Tree(N.pose_unit(N.Unit(v, field("leaf springs")), v, s, "now", 1.0))
    mid, end = np.array([[1.3, 0.45, 0.43 + 0.08]]), np.array([[1.3 + 0.465, 0.45, 0.43]])
    assert tr.distance("leaf_front_l:moved", mid)[0] < 0.0 and tr.distance("leaf_front_l:moved", end)[0] < 0.004


def test_it_drives_over_bumps_with_every_kind(made):
    x = np.linspace(-10, 60, 1401)
    way = Path.of(np.c_[x, 0 * x, 0.03 * np.sin(2 * np.pi * x / 1.9)])
    for kind, v in made.items():
        for mode in ("follow path", "simulate"):
            st = D.Settings(mode=mode, moving=True)
            run = D.Run([v], GR.Along(way, 0.02), Path.of([[-8.0, 0, 0], [50.0, 0, 0]]), st, told(speed=5.0), FPS)
            run.at(30)
            for f in run.frames:
                c = f.cars[0]
                assert np.all(np.isfinite(c.x)) and qmat(c.q)[2, 2] > 0.9, (kind, mode)
                assert np.all(np.abs(c.u) < 1.25 * v.travel + 0.01), (kind, mode, c.u, v.travel)


def test_it_says_what_is_missing_or_wrong():
    f = field("trailing arm")
    with pytest.raises(M.VehicleError, match="two arms"):
        rigged("trailing arm", L.Spec(type="double wishbone"), f=f)
    with pytest.raises(M.VehicleError, match="no part 'nope'"):
        rigged("trailing arm", L.Spec(parts={"arms": ["nope"]}), f=f)
    with pytest.raises(M.VehicleError, match="no axle 5"):
        rigged("trailing arm", L.Spec(axle="5"), f=f)


@pytest.mark.parametrize("name,role", [("strut_arm_front", "arms"), ("axle_spring_l", "springs"), ("shock_rod_fl", "rods"), ("arm_upper_fl", "upper_arms"), ("upper_control_arm", "upper_arms"),
                                       ("LowerArm", "arms"), ("shock_mount", None), ("tie_rod_l", "links"), ("half_shaft", "links"), ("rear_axle", "axle"), ("frame", None), ("kingpin", "uprights"), ("blinker_l", None), ("farm_body", None), ("headlight_beam", None),
                                       ("recoil", None), ("armrest", None), ("swingarm2", "arms"), ("Coil_Springs", "springs"), ("shockmount", None), ("coilover_fl", "shocks")])  # fmt: skip
def test_parts_are_known_by_the_last_word_of_their_name(name, role):
    from orrunfx.vehicle import undercarriage as UC

    assert UC.role_of(name) == role


def with_parts(kind: str, **more):
    """A sample with other parts on it, and its vehicle."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_boolean", "model", {"mode": "union"})
    for i, (name, (t, p)) in enumerate([*SA.parts(kind)[0].items(), *more.items()]):
        e.create_node(t, name, p)
        e.connect(name, "field", "model", "b" if i else "a")
    return rigged(kind, f=e._cooks("model"))


def ways(v) -> dict:
    return {p.part: p for p in v.links.parts}


def steered(k=None):
    return lambda _i, a: L._turn([0.0, 0.0, 1.0], a)


X, Y, R = SA.X, SA.Y, SA.R


def test_a_knuckle_on_a_solid_axle_steers_with_its_wheel():
    v = with_parts("solid axle", knuckle_front_l=SA._box((0.1, 0.06, 0.2), (X, 0.6, R)))
    assert ways(v)["knuckle_front_l"].on == "knuckle0"
    turned = v.links.drawn(np.zeros(4), np.array([0.5, 0.5, 0.0, 0.0]), steered())
    assert turned["knuckle_front_l"]["move"][0][0, 0] == pytest.approx(math.cos(0.5)) and turned["axle_front"]["move"][0][0, 0] == pytest.approx(1.0)


def test_drive_shafts_called_axle_leave_the_wishbones_in_charge():
    v = with_parts("double wishbone", **{f"axle_shaft_{n}": SA._rod((X, s * 0.12, 0.4), (X, s * 0.66, R), 0.02) for n, s in (("l", 1), ("r", -1))})
    assert [g.kind for g in v.links.groups] == ["double wishbone"] * 4
    assert ways(v)["axle_shaft_l"].how == "rod" and ways(v)["axle_shaft_l"].on == "knuckle0"


def test_the_arms_of_a_solid_axle_follow_it():
    v = with_parts("solid axle", trailing_arm_l=SA._rod((X - 0.7, 0.35, 0.7), (X - 0.03, 0.35, R + 0.04), 0.025))
    p = ways(v)["trailing_arm_l"]
    assert (p.how, p.on) == ("rod", "axle") and p.low[0] > p.top[0]
    up = v.links.drawn(np.array([0.05, 0.05, 0.0, 0.0]), np.zeros(4), steered())["trailing_arm_l"]["move"]
    assert (L._at(up, p.low) - p.low)[2] == pytest.approx(0.05, abs=1e-6)
    off, along = L._at(up, p.top) - p.top, up[0] @ (p.low - p.top)
    along /= np.linalg.norm(along)
    assert np.linalg.norm(off - (off @ along) * along) < 1e-9 and abs(off @ along) < 0.025  # it looks at its mount; the axle goes straight up


def test_a_tie_rod_follows_both_its_wheels():
    v = with_parts("double wishbone", tie_rod=SA._rod((X - 0.15, 0.68, R), (X - 0.15, -0.68, R), 0.015))
    p, u, steer = ways(v)["tie_rod"], np.array([0.05, -0.03, 0.0, 0.0]), np.array([0.3, 0.3, 0.0, 0.0])
    poses = v.links.poses(u, steer, steered())
    at = v.links.drawn(u, steer, steered())["tie_rod"]["move"]
    for end, (g, on) in ((p.low, (p.group, p.on)), (p.top, p.far)):
        assert np.linalg.norm(L._at(at, end) - L._at(poses[g][on], end)) < 0.01
    assert p.far[0] != p.group


def test_a_steering_damper_holds_no_wheel_up():
    v = with_parts("solid axle", steering_damper=SA._rod((X - 0.12, 0.1, R), (X - 0.12, -0.35, R + 0.02), 0.02))
    assert "steering_damper" not in {p.part for p in v.links.pushers} and "steering_damper" in ways(v)


def test_naming_one_role_still_finds_the_others():
    a = rigged("solid axle", L.Spec(parts={"springs": ["spring_front_l", "spring_front_r", "spring_rear_l", "spring_rear_r"]}))
    assert [g.kind for g in a.links.groups] == ["solid axle"] * 2 and len(ways(a)) == len(ways(rigged("solid axle")))
    b = rigged("solid axle", L.Spec(parts={"shocks": ["none"], "rods": ["none"]}))
    assert not any(p.shock for p in b.links.pushers)
