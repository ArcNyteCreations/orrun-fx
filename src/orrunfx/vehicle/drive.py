# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a vehicle goes, frame by frame: led exactly along a path, steering itself along it, pulled along it by its hitch, or
left to its own weight and keyed controls. ``Run`` steps the shot from its start and keeps every frame, so any frame can be
asked for in any order and a half frame lies between its two."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..anim.curve_path import Path, frames
from ..rig.physical import qmat, qmul
from ..rig.solve import min_rot
from .model import G, Vehicle, VehicleError
from .solve import UP, Car, Lead, Order, Tow, Train, quat_z

MODES = ("follow path", "simulate")
SETTLE = 1.0  # s it stands before the shot, so that it starts at rest on its springs
MOST_DRIFT = math.radians(38.0)
PATH_CELL = 0.02  # of the wheelbase: how finely the path is read
KEYED = ("speed", "offset", "steer", "steer_blend", "brake", "hand_brake", "motor", "drift", "overshoot", "banking", "grip",
         "wheel_spin", "stick", "move", "turn")  # fmt: skip


@dataclass
class Settings:
    """A Drive node's settings that hold for the whole shot; the ones in KEYED are asked for frame by frame."""

    mode: str = "follow path"
    along: str = "speed"  # or "offset"
    start: float = 0.0  # the frame it starts at
    start_at: float = 0.0  # m along the path
    moving: bool = True  # already at its speed on the first frame
    limits: bool = True  # slow for corners it can't take
    response: float = 0.4  # s it looks ahead when it steers itself
    end: str = "stop"  # or "go on"
    reach: float = 0.0  # unused by a closed path
    steps: int = 0


@dataclass
class Snap:
    """One vehicle on one frame: all it takes to pose it."""

    x: np.ndarray
    q: np.ndarray
    u: np.ndarray
    turn: np.ndarray
    steer: np.ndarray
    press: np.ndarray
    normal: np.ndarray
    high: np.ndarray
    bar: np.ndarray  # the way its drawbar points, in its own frame
    speed: float = 0.0
    load: np.ndarray = field(default_factory=lambda: np.zeros(0))
    slip: np.ndarray = field(default_factory=lambda: np.zeros(0))
    touch: float = 0.0

    def mixed(self, o: Snap, t: float) -> Snap:
        q = o.q if float(self.q @ o.q) >= 0 else -o.q
        q = self.q * (1 - t) + q * t
        q = q / np.linalg.norm(q)

        def m(a, b):
            return a * (1 - t) + b * t

        return Snap(m(self.x, o.x), q, m(self.u, o.u), m(self.turn, o.turn), m(self.steer, o.steer), m(self.press, o.press),
                    m(self.normal, o.normal), m(self.high, o.high), m(self.bar, o.bar), m(self.speed, o.speed), m(self.load, o.load),
                    m(self.slip, o.slip), m(self.touch, o.touch))  # fmt: skip


@dataclass
class Frame:
    cars: list[Snap]
    metres: float = 0.0  # along the path
    wanted: float = 0.0
    corner: float = 0.0  # share of the grip its turn needs
    off: float = 0.0  # m from the path


class Limits:
    """The fastest it can go at each spot of a path: grip in corners, room to brake before them and at the end."""

    def __init__(self, path: Path, v: Vehicle, grip: float, corners: bool, stop: bool, share: float):
        n = int(np.clip(math.ceil(path.length / (0.1 * v.base)), 8, 20_000))
        self.path = path
        self.m = np.linspace(0.0, path.length, n + 1)
        ds = path.length / n
        bend = np.abs(path.curvature(self.m, v.base))
        self.corner = np.sqrt(share * grip * G / np.maximum(bend, 1e-9))
        fast = np.minimum(self.corner, 1e6) if corners else np.full(n + 1, 1e6)
        if stop and not path.closed:
            fast[-1] = 0.0
        self.slowing = min(0.55 * v.braking, 0.55 * grip * G)
        for _ in range(2 if path.closed else 1):
            for i in range(n - 1, -1, -1):
                fast[i] = min(fast[i], math.sqrt(fast[i + 1] ** 2 + 2.0 * self.slowing * ds))
            if path.closed:
                fast[-1] = fast[0]
        self.fast = fast
        self.stop = stop and not path.closed

    def at(self, m: float, back: bool = False) -> float:
        if self.path.closed:
            m = m % self.path.length
        if back:
            here = float(np.interp(m, self.m, self.corner))
            return min(here, math.sqrt(2.0 * self.slowing * max(m, 0.0))) if self.stop else here
        return float(np.interp(m, self.m, self.fast))


class Run:
    """One shot of a train of vehicles. ``value(name, frame)`` gives a keyed setting (KEYED) at any frame."""

    def __init__(self, vehicles: list[Vehicle], ground, path: Path | None, st: Settings, value: Callable, fps: float):
        if st.mode not in MODES:
            raise VehicleError(f"Mode must be one of {', '.join(MODES)}")
        if path is None and st.mode == "follow path":
            raise VehicleError("Follow Path needs a curve: wire one into Path (or choose Simulate)")
        self.vs, self.path, self.st, self.value, self.fps = vehicles, path, st, value, float(fps)
        v = vehicles[0]
        self.v = v
        self.pulled = path is not None and (v.drawbar or v.one_axle) and not v.balance and not v.powered
        alone = v.one_axle and v.balance  # a wheel that balances by itself has nothing to steer with
        self.led = path is not None and not self.pulled and (st.mode == "follow path" or alone)
        self.mid = 0.5 * (v.front + v.rear)
        self.m = float(st.start_at)
        self.beta = self.wide = self.accel = 0.0
        self.now: dict[str, float] = {}
        self.at_end = False
        f0 = st.start
        self.speed = float(value("speed", f0)) if st.moving else 0.0
        grip = v.grip * float(value("grip", f0))
        self.limits = None if path is None else Limits(path, v, max(grip, 1e-3), st.limits, st.end == "stop", 0.8 if self.led else 0.6)
        if path is not None and st.along == "offset" and (self.led or self.pulled):
            self.m = self._offset(f0)
            self.speed = 0.0
        elif self.limits is not None and st.moving:
            self.speed = math.copysign(min(abs(self.speed), self.limits.at(self.m, self.speed < 0)), self.speed)
        self.frames: list[Frame] = []
        self.train = self._placed(ground)
        self.n = self.train.steps(st.steps)
        self.h = 1.0 / self.fps / self.n
        self._settle()
        self.frames.append(self._snap(0.0))

    # -- the start --------------------------------------------------------------------------------------------
    def _placed(self, ground) -> Train:
        cars = []
        v = self.v
        if self.path is None:
            F = v.shape.frame
            yaw = math.atan2(F[1, 0], F[0, 0])
            xy = (F @ v.com)[:2]
        elif self.pulled:
            p = self.way.at(self.m).place
            back = self.way.at(self.m - v.base).place
            yaw = math.atan2(p[1] - back[1], p[0] - back[0])
            xy = p[:2] - _flat(yaw, v.coupling)
        else:
            place, yaw = self._stand(self.m)
            xy = place - _flat(yaw, np.array([self.mid, 0.0, 0.0]))
        cars.append(_on_ground(v, xy, yaw, ground, self._high()))
        behind = self.m + (self.mid if not self.pulled else 0.0)
        for i, t in enumerate(self.vs[1:]):
            lead = cars[i]
            p = lead.point(lead.v.hitch)
            behind -= abs(float(lead.v.hitch[0])) + (abs(float(lead.v.coupling[0])) if i else self.mid)
            y = lead.heading()
            if self.path is not None:
                back = self.way.at(behind - float(np.linalg.norm(t.coupling[:2]))).place
                if np.linalg.norm(back[:2] - p[:2]) > 0.3 * t.base:
                    y = math.atan2(p[1] - back[1], p[0] - back[0])
            cars.append(_on_ground(t, p[:2] - _flat(y, t.coupling), y, ground, float(p[2])))
        tow = None
        if self.pulled:
            tow = Tow(self._tow_point(ground, self.m), np.zeros(3))
        return Train(cars, ground, self.fps, tow)

    def _high(self) -> float:
        """A height the ground is looked for from: the path's own, or where the model stands."""
        big = 3.0 * float(self.v.radius.max())
        if self.path is None:
            return float(self.v.shape.hub[:, 2].max()) + big
        return float(self.way.at(self.m).place[2]) + big

    def _tow_point(self, ground, m: float) -> np.ndarray:
        s = self.way.at(m).place
        z = float(ground.height(np.array([[s[0], s[1], s[2] + 3.0 * float(self.v.radius.max())]]))[0])
        if z < -1e8:
            z = float(s[2])
        v = self.v
        tall = float(v.coupling[2] + v.com[2]) - float((v.shape.hub[:, 2] - v.radius).min())
        return np.array([s[0], s[1], z + tall])

    def _settle(self) -> None:
        cars = self.train.cars
        holds = [Order(motor=False, brake=1.0, lead=Lead(c.s.x[:2].copy(), c.heading(), np.zeros(2), 0.0, np.zeros(2))) for c in cars]
        free = [holds[0] if self.train.tow is None else Order(motor=False), *(Order(motor=False) for _ in cars[1:])]
        frames_ = max(int(round(SETTLE * self.fps)), 1)
        for _ in range(frames_ * self.n):
            self.train.step(self.h, free)
        for c in cars:
            c.s.turn[:] = 0.0
            c.s.tread[:] = 0.0
        lead = cars[0]
        if self.speed and not self.pulled:
            fwd = lead.R[:, 0]
            for c in cars:
                c.s.v = c.s.v + self.speed * (fwd if c is lead else c.R[:, 0])
                c.s.spin = np.full(len(c.v.radius), self.speed) / c.v.radius

    @property
    def way(self) -> Path:
        assert self.path is not None  # (only asked for by a drive that has one)
        return self.path

    @property
    def most(self) -> Limits:
        assert self.limits is not None
        return self.limits

    # -- the path ----------------------------------------------------------------------------------------------
    def _offset(self, frame: float) -> float:
        return float(self.st.start_at + self.value("offset", frame) * self.way.length)

    def _stand(self, m: float) -> tuple[np.ndarray, float]:
        """(place seen from above, heading) of the middle between the axles at ``m``: both axles near the path."""
        b = 0.5 * self.v.base
        s = self.way.at(np.array([m - b, m, m + b])).place
        return s[1, :2], math.atan2(s[2, 1] - s[0, 1], s[2, 0] - s[0, 0])

    def _go(self, h: float) -> None:
        """One small step along the path: ``m``, ``speed`` and ``accel``."""
        st, now = self.st, self.now
        was = self.speed
        if st.along == "offset":
            t = self.sub
            a, b, c, d = self.offs
            m = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3)
            self.speed = (m - self.m) / h
            self.m = m
        else:
            want = now["speed"]
            top = self.most.at(self.m, want < 0)
            want = math.copysign(min(abs(want), top), want)
            if st.limits:
                pull = (self.v.pull if self.v.pull > 0 else 3.0) * h
                slow = max(self.v.braking, 1.0) * h
                grow, less = (pull, slow) if self.speed >= 0 else (slow, pull)
                self.speed = float(np.clip(want, self.speed - less, self.speed + grow))
            else:
                self.speed = want
            self.m += self.speed * h
            if self.most.stop:
                if self.m >= self.way.length - 1e-4 * self.v.base:
                    self.at_end = want >= 0
                self.m = float(np.clip(self.m, 0.0, self.way.length))
        a = (self.speed - was) / h
        self.accel += (float(np.clip(a, -2.0 * G, 2.0 * G)) - self.accel) * min(h / 0.08, 1.0)

    def _lead(self, h: float) -> Order:
        """The order for a vehicle led exactly along the path."""
        self._go(h)
        now, v = self.now, self.v
        place, yaw = self._stand(self.m)
        bend = float(self.way.curvature(self.m, v.base))
        sp = self.speed
        self.corner = sp * sp * abs(bend) / max(v.grip * now["grip"] * G, 1e-9)
        # sliding: the nose turns further in, the tail and then the whole goes wide; both build up and die away
        slide = math.copysign(min(self.corner, 1.0) ** 1.5, bend)
        ease = min(h / 0.25, 1.0)
        rate = (now["drift"] * slide * MOST_DRIFT * (1 if sp >= 0 else -1) - self.beta) * ease
        self.beta += rate
        out = (now["overshoot"] * slide * 0.6 * v.base - self.wide) * ease * 0.6
        self.wide += out
        way = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-way[1], way[0]])
        tan = self.way.at(self.m).direction[:2]
        tan = tan / max(float(np.linalg.norm(tan)), 1e-9)
        nose = yaw + self.beta
        turning = sp * bend + rate / h
        vel = sp * tan - out / h * left
        r = -_flat(nose, np.array([self.mid, 0.0, 0.0]))
        place = place - self.wide * left + r
        ahead = _flat(nose, np.array([v.front - v.fixed_axle(), 0.0, 0.0]))
        c, s = math.cos(self.beta), math.sin(self.beta)
        t2 = np.array([c, -s])  # the way it moves, seen from itself
        reach = 0.5 * float(np.linalg.norm(ahead))
        steer = math.atan2(t2[1] + bend * reach, t2[0]) if abs(self.beta) > 1e-6 else math.atan(bend * float(np.linalg.norm(ahead)))
        steer = float(np.clip(steer, -v.max_steer, v.max_steer))
        k = float(np.clip(now["steer_blend"], 0.0, 1.0))
        steer = steer * (1 - k) + float(np.clip(now["steer"], -1, 1)) * v.max_steer * k
        push = self.accel * tan + now["banking"] * sp * sp * bend * np.array([-tan[1], tan[0]])
        vel = vel + turning * np.array([-r[1], r[0]])
        return Order(steer=steer, lead=Lead(place, nose, vel, turning, push), spin_scale=now["wheel_spin"], grip=now["grip"])

    def _drive(self, h: float) -> Order:
        """The order for a vehicle that goes by its own wheels."""
        now, v, car = self.now, self.v, self.train.cars[0]
        fwd = car.R[:, 0]
        sp = float(car.s.v @ fwd)
        want, steer = now["speed"], float(np.clip(now["steer"], -1, 1)) * v.max_steer
        brake = float(np.clip(now["brake"], 0, 1))
        if self.path is not None:
            back = want < 0
            at = car.point(np.array([self.mid, 0.0, 0.0]))
            self.m = self.way.nearest(at, self.m, max(2.0 * v.base, abs(sp) * h * 4))
            s = self.way.at(self.m)
            self.off = float(np.linalg.norm((s.place - at)[:2]))
            want = math.copysign(min(abs(want), self.most.at(self.m, back)), want)
            if self.most.stop and (self.m <= 0.2 * v.base if back else self.m >= self.way.length - 0.2 * v.base):
                self.at_end = True
            # aim at a spot ahead on the path: the circle through it from the axle that doesn't steer
            axle = v.fixed_axle()
            look = max(0.9 * v.base, abs(sp) * max(self.st.response, 0.02) * car.quick)
            goal = self.way.at(self.m + ((axle - self.mid) + (-look if back else look))).place
            d = car.R.T @ (goal - car.point(np.array([axle, 0.0, 0.0])))
            bend = 2.0 * float(d[1]) / max(float(d[0] ** 2 + d[1] ** 2), 1e-9)
            own = math.atan(bend * max(v.front - axle, 0.3 * v.base))
            k = float(np.clip(now["steer_blend"], 0.0, 1.0))
            steer = float(np.clip(own, -v.max_steer, v.max_steer)) * (1 - k) + steer * k
        over = (sp - want) if want >= 0 else (want - sp)
        motor = now["motor"] > 0.5
        if motor and v.powered and over > 0.02 * max(abs(want), 0.5):
            brake = max(brake, float(np.clip(over / (0.35 * car.quick) / max(v.braking, 1e-6), 0.0, 1.0)))
        if self.at_end:
            want, brake = 0.0, 1.0 if abs(sp) < 1.0 else max(brake, 0.5)
        self.want = want
        self.corner = abs(sp * float(car.s.w[2])) / max(v.grip * now["grip"] * G, 1e-9)
        return Order(want, motor, steer, brake, float(np.clip(now["hand_brake"], 0, 1)),
                     rear_grip=1.0 - 0.5 * float(np.clip(now["drift"], 0, 1)), grip=now["grip"])  # fmt: skip

    def _pull(self, h: float) -> Order:
        """The order for a vehicle whose hitch point is taken along the path."""
        self._go(h)
        tow = self.train.towed
        p = self._tow_point(self.train.ground, self.m)
        v = (p - tow.p) / h
        tow.v = np.array([v[0], v[1], float(np.clip(v[2], -3 * max(abs(self.speed), 0.5), 3 * max(abs(self.speed), 0.5)))])
        self.corner = 0.0
        return Order(motor=False, brake=float(np.clip(self.now["brake"], 0, 1)), grip=self.now["grip"])

    # -- frames -------------------------------------------------------------------------------------------------
    def _next(self) -> None:
        f = self.st.start + len(self.frames) - 1
        a = {k: self.value(k, f) for k in KEYED if k not in ("move", "turn", "offset")}
        b = {k: self.value(k, f + 1) for k in a}
        if self.path is not None and self.st.along == "offset":
            self.offs = [self._offset(max(f - 1, self.st.start)), *(self._offset(f + i) for i in range(3))]
        make = self._lead if self.led else self._pull if self.pulled else self._drive
        cars = self.train.cars
        self.off = 0.0
        self.want = 0.0
        for i in range(self.n):
            t = self.sub = (i + 1) / self.n
            self.now = {k: float(a[k]) * (1 - t) + float(b[k]) * t for k in a}
            self.now["motor"] = float(a["motor"])
            o = make(self.h)
            rest = [Order(motor=False, brake=o.brake, hand=0.0, grip=o.grip) for _ in cars[1:]]
            self.train.step(self.h, [o, *rest])
        self.frames.append(self._snap(self.corner))
        if not all(np.all(np.isfinite(c.x)) and np.all(np.abs(c.x) < 1e7) for c in self.frames[-1].cars):
            raise VehicleError(f"its motion ran away at frame {f + 1:g}: use softer springs, or more Substeps")

    def _snap(self, corner: float) -> Frame:
        out = []
        t = self.train
        for i, c in enumerate(t.cars):
            v, s = c.v, c.s
            bar = v.coupling - v.pivot
            if v.drawbar and (i or t.tow is not None):
                a = t.cars[i - 1].point(t.cars[i - 1].v.hitch) if i else t.towed.p
                bar = c.R.T @ (a - c.point(v.pivot))
            sp = float(s.v @ c.R[:, 0])
            out.append(Snap(s.x.copy(), s.q.copy(), s.u.copy(), s.turn.copy(), s.steer.copy(), s.press.copy(), s.normal.copy(),
                            s.high.copy(), bar, sp, s.load.copy(), s.slip.copy(), c.touch))  # fmt: skip
        return Frame(out, self.m, getattr(self, "want", 0.0) or self.speed, corner, getattr(self, "off", 0.0))

    def at(self, frame: float) -> Frame:
        """The shot at a frame (before the start: as it stands there)."""
        k = max(float(frame) - self.st.start, 0.0)
        i = int(math.floor(k + 1e-9))
        t = k - i if k - i > 1e-6 else 0.0
        while len(self.frames) <= i + (1 if t else 0):
            self._next()
        a = self.frames[i]
        out = a
        if t:
            b = self.frames[i + 1]

            def m(x, y):
                return x * (1 - t) + y * t

            out = Frame([x.mixed(y, t) for x, y in zip(a.cars, b.cars, strict=True)], m(a.metres, b.metres), m(a.wanted, b.wanted),
                        m(a.corner, b.corner), m(a.off, b.off))  # fmt: skip
        return self._offsets(out, frame)

    def _offsets(self, fr: Frame, frame: float) -> Frame:
        """The set-by-hand part on top: Stick to Ground, and the place and turn added in the vehicle's own frame."""
        stick = float(np.clip(self.value("stick", frame), 0.0, 1.0))
        move, turn = (np.asarray(self.value(k, frame), np.float64) for k in ("move", "turn"))
        if stick >= 1.0 and not np.any(move) and not np.any(turn):
            return fr
        cars = [s.mixed(s, 0.0) for s in fr.cars]
        first = cars[0]
        v = self.v
        if stick < 1.0 and self.led:
            s = self.way.at(fr.metres)
            R = frames(s)
            stands = np.array([self.mid, 0.0, float((v.hub[:, 2] - v.radius).min())])
            a = Snap(s.place - R @ stands, _quat(R), 0 * first.u, first.turn, first.steer, 0 * first.press, first.normal, 1.2 * v.radius, first.bar,
                     first.speed, first.load, first.slip, first.touch)  # fmt: skip
            cars[0] = first = a.mixed(first, stick)
        if np.any(move) or np.any(turn):
            from ..rig.solve import euler

            R0 = qmat(first.q)
            R1 = R0 @ euler(turn)
            foot = np.array([self.mid, 0.0, float((v.hub[:, 2] - v.radius).min())])  # it turns over the ground under its middle
            T, t = R1 @ R0.T, None
            t = first.x + R0 @ foot + R0 @ move - T @ (first.x + R0 @ foot)
            for s in cars:
                s.x, s.q, s.normal = T @ s.x + t, _quat(T @ qmat(s.q)), s.normal @ T.T
        return Frame(cars, fr.metres, fr.wanted, fr.corner, fr.off)


def _quat(R: np.ndarray) -> np.ndarray:
    from ..rig.physical import qfrom

    return qfrom(R)


def _flat(yaw: float, p) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])


def _on_ground(v: Vehicle, xy, yaw: float, ground, high: float) -> Car:
    """The vehicle standing on the ground there, leaned as its wheels need."""
    q = quat_z(yaw)
    at = np.array([[*(np.asarray(xy) + _flat(yaw, h)), high] for h in v.hub])
    z = ground.height(at)
    ok = z > -1e8
    if not ok.any():
        raise VehicleError("there is no ground under its wheels where it starts")
    z = np.where(ok, z, z[ok].mean())
    foot = v.hub[:, 2] - v.radius
    n = len(z)
    A = np.stack([np.ones(n), v.hub[:, 0], v.hub[:, 1]], 1)
    fit = np.linalg.lstsq(A, z - foot, rcond=None)[0]  # height, slope ahead, slope to the left
    up = np.array([-fit[1], -fit[2], 1.0])
    lean = min_rot(UP, up / np.linalg.norm(up))
    q = qmul(q, _quat(lean))
    lift = float(np.max(z - foot - A @ fit, initial=0.0))
    return Car(v, np.array([xy[0], xy[1], float(fit[0]) + lift]), q)
