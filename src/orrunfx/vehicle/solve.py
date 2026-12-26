# SPDX-License-Identifier: GPL-3.0-or-later
"""How a vehicle moves: a solid body on spring legs, with tires that carry, grip, slip and roll.

What driving simulators do, small and on the processor:

- **Body**: one solid with mass, balance point and inertia, turning freely; its corners stop at the ground.
- **Leg**: each wheel goes up and down along the body's own up, on a spring and a damper that stand the vehicle as it was
  modelled, with stops at its travel. An anti-roll bar ties the two of an axle.
- **Tire, up**: a spring from the ground's height under the wheel (read round its whole lower half, so kerbs and ruts are
  climbed, not stepped through).
- **Tire, along and across**: the relaxation-length model (Pacejka, "Tire and Vehicle Dynamics", ch. 7): the tread bends as
  it is dragged and is laid down fresh as the wheel rolls. That is one law for holding still on a slope, cornering at a slip
  angle, spinning wheels and locked brakes; the force ends at grip x load, both ways together.
- **Hitch**: the pulled vehicle's point is held on the puller's by impulses, both ways.

A vehicle can also be *led*: its place and heading on the ground are given (a path), and only height, lean, springs and
wheels are worked out, from the push its turning and braking need."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..rig.physical import qmat, qmul
from .model import G, Vehicle

UP = np.array([0.0, 0.0, 1.0])
ANGLES = np.radians([-75.0, -58.0, -42.0, -28.0, -16.0, -7.0, 0.0, 7.0, 16.0, 28.0, 42.0, 58.0, 75.0])  # round the wheel's lower half
MOST_LEAN = math.radians(20.0)  # that a led vehicle leans off the ground under it
SIN, COS = np.sin(ANGLES), np.cos(ANGLES)
MOST_STEP = 0.3  # of 1 / the stiffest part's frequency
MOST_STEPS = 600


def quat_z(a: float) -> np.ndarray:
    return np.array([math.cos(0.5 * a), 0.0, 0.0, math.sin(0.5 * a)])


def turned(axis: np.ndarray, a, v: np.ndarray) -> np.ndarray:
    """Vectors ``v`` (n, 3) turned about unit ``axis`` (3,) by angles ``a`` (n,)."""
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    return v * c + np.cross(axis, v) * s + (v @ axis)[:, None] * axis * (1 - c)


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.cross for (n, 3) or (3,) rows, without its setup cost."""
    x = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    y = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    z = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return np.stack([x, y, z], -1)


@dataclass
class Lead:
    """Where a led vehicle is and how it goes, seen from above."""

    place: np.ndarray  # (2,) of its lead point
    heading: float
    velocity: np.ndarray  # (2,)
    turning: float  # rad/s
    push: np.ndarray  # (2,) m/s2 its springs feel: turning and braking
    along: float = 0.0  # m/s along the path itself, up or down too


@dataclass
class Order:
    """What the vehicle is told to do now."""

    speed: float = 0.0  # m/s wanted
    motor: bool = True
    steer: float = 0.0  # radians, + left
    brake: float = 0.0  # 0 to 1
    hand: float = 0.0
    lead: Lead | None = None
    spin_scale: float = 1.0
    rear_grip: float = 1.0
    grip: float = 1.0


@dataclass
class State:
    """One vehicle at a moment (frames keep a copy)."""

    x: np.ndarray
    q: np.ndarray
    v: np.ndarray
    w: np.ndarray
    u: np.ndarray  # wheel up its leg from where it was modelled, m
    ud: np.ndarray
    spin: np.ndarray  # rad/s, + forward
    turn: np.ndarray  # radians rolled so far
    tread: np.ndarray  # (n, 2) m the tread is bent along and across
    steer: np.ndarray  # radians, each wheel
    press: np.ndarray  # m each tire is pressed in
    load: np.ndarray  # N on the ground
    slip: np.ndarray  # share of the grip used
    normal: np.ndarray  # (n, 3) the ground's way up at each wheel
    high: np.ndarray  # m from each wheel's middle square to the ground (its radius, when it hangs clear)
    edge: np.ndarray  # (n, 4) a second flat where the ground sticks up beside the first one: its way up, and as ``high`` (0: none)
    bar: float = 0.0  # a drawbar's angle, radians
    dip: float = 0.0  # m/s2 the motor adds after a while to hold its speed

    def copy(self) -> State:
        return State(*(v.copy() if isinstance(v, np.ndarray) else v for v in self.__dict__.values()))


class Car:
    """One vehicle of a train in motion."""

    def __init__(self, v: Vehicle, x, q):
        n = len(v.radius)
        self.v = v
        z = np.zeros(n)
        self.s = State(np.asarray(x, float), np.asarray(q, float), np.zeros(3), np.zeros(3), z.copy(), z.copy(), z.copy(), z.copy(),
                       np.zeros((n, 2)), z.copy(), z.copy(), v.load.copy(), z.copy(), np.tile(UP, (n, 1)), v.radius.copy(), np.zeros((n, 4)))  # fmt: skip
        self.Iinv = np.linalg.inv(v.inertia)
        self.relax = 0.8 * v.radius  # m a tire rolls before it answers a new slip angle
        self.stand = (v.load + v.wheel_mass * G)
        self.K = 9.0 * self.stand / self.relax  # N/m the tread resists: 9 times its load per radian of slip angle
        lm = v.load / G + v.wheel_mass
        self.C = 1.4 * np.sqrt(self.K * lm)
        self.quick = min(math.sqrt(v.base / 2.5), 1.0)  # small things are steered and driven quicker
        self.slow = 0.25 * np.sqrt(G * self.relax)
        tall = float(v.shape.hi[2] - v.shape.lo[2])
        self.hull_k = v.total * G / max(0.012 * max(tall, float(v.radius.max())), 1e-9)
        self.hull_c = 0.7 * math.sqrt(self.hull_k * v.total)
        self.hull_far = float(np.linalg.norm(v.hull, axis=1).max()) if len(v.hull) else 0.0
        self.free = np.zeros(len(v.hull))  # m each corner of the body can still move before it has to be tested
        self.under = np.full(n, -1e9)  # the ground's height under each wheel
        self.feet = np.zeros((n, 3))
        self.stood: float | None = None  # how high it would stand there, and how fast that rises (for a led one)
        self.climb = 0.0
        self.touch = 0.0  # N the body itself rests with
        self.R = qmat(self.s.q)
        self.sides = np.array([-0.4, 0.4])
        self.J = self.W = np.zeros((0, 0, 3))  # how the linkage moves and turns each wheel (linkage.py)

    def fastest(self) -> float:
        """1/s: the quickest any part of it swings."""
        v = self.v
        a = np.sqrt((v.spring * (1.0 + v.anti_roll) + v.tire_spring) / v.wheel_mass)
        b = (v.tire_damper / v.wheel_mass) * 0.6
        c = np.sqrt(self.K * len(v.radius) / v.total)
        d = math.sqrt(self.hull_k * 4 / v.total)
        return float(max(a.max(), b.max(), c.max(), d))

    # -- where things are -------------------------------------------------------------------------------------
    def point(self, p: np.ndarray) -> np.ndarray:
        return self.s.x + self.R @ p

    def speed_at(self, p: np.ndarray) -> np.ndarray:
        return self.s.v + cross(self.s.w, p - self.s.x)

    def axles(self) -> tuple[np.ndarray, np.ndarray]:
        """(wheel middles in the body's frame, the way each axle points, to the left)."""
        v, s = self.v, self.s
        if v.links is not None:
            hub, tip, self.J, self.W = v.links.state(s.u)
        else:
            hub, tip = v.hub + s.u[:, None] * UP, None
        lean = v.camber * np.sign(v.hub[:, 1])  # + tips the tops outward
        ax = np.stack([np.zeros(len(lean)), np.cos(lean), -np.sin(lean)], 1)
        k = np.array([-math.sin(v.caster), 0.0, math.cos(v.caster)])
        ax = turned(k, s.steer, ax)
        return hub, ax if tip is None else (tip @ ax[:, :, None])[:, :, 0]

    # -- one small step ---------------------------------------------------------------------------------------
    def forces(self, h: float, o: Order, ground) -> None:
        """Works out this step's forces and gives speeds after them (places are moved in ``move``)."""
        v, s = self.v, self.s
        R = self.R
        up = R[:, 2]
        n = len(v.radius)
        self._aim(h, o)
        hub_b, ax_b = self.axles()
        hub, ax = s.x + hub_b @ R.T, ax_b @ R.T
        # the wheel's own plane: forward f, down g
        f = cross(ax, np.broadcast_to(up, ax.shape))
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        down = cross(ax, f)
        down = np.where((down @ up)[:, None] > 0, -down, down)
        way = COS[None, :, None] * down[:, None, :] + SIN[None, :, None] * f[:, None, :]  # (n, a, 3) from the middle out
        P = hub[:, None, None, :] + v.radius[:, None, None, None] * way[:, :, None, :] + (
            self.sides[None, None, :, None] * v.width[:, None, None, None] * ax[:, None, None, :])  # fmt: skip
        H = ground.height(P.reshape(-1, 3), np.repeat(hub[:, 2], 2 * len(ANGLES))).reshape(n, len(ANGLES), 2)
        steep = np.maximum(-way[:, :, 2], 0.25)[:, :, None]
        deep = np.minimum((H - P[..., 2]) / steep, v.radius[:, None, None])
        press = deep.reshape(n, -1).max(1)
        w = np.maximum(deep, 0.0) ** 2
        tot = w.sum((1, 2))
        on = tot > 0
        w = w / np.where(on, tot, 1.0)[:, None, None]
        c = (P * w[..., None]).sum((1, 2))
        out = -(way[:, :, None, :] * w[..., None]).sum((1, 2))
        # the ground's own way up, from the heights under the wheel
        span = v.radius * 2.0 * SIN[8]
        fall = (H[:, 8].mean(1) - H[:, 4].mean(1)) / np.maximum(span, 1e-9)
        side = (H[:, 6, 1] - H[:, 6, 0]) / (0.8 * v.width)
        fall, side = np.where(np.abs(fall) < 3, fall, 0.0), np.where(np.abs(side) < 3, side, 0.0)
        nrm = UP - np.clip(fall, -1, 1)[:, None] * f - np.clip(side, -1, 1)[:, None] * ax
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        N_dir = np.where(on[:, None], out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9), UP)
        flat = np.abs((N_dir * nrm).sum(1)) > 0.97  # on plain ground it pushes square to it; on an edge towards the axle
        N_dir = np.where(flat[:, None], nrm, N_dir)
        c = np.where(on[:, None], c, hub + down * v.radius[:, None])

        sv = s.v + cross(np.broadcast_to(s.w, (n, 3)), hub - s.x)
        if v.links is None:
            goes = s.ud[:, None] * up
            sv = sv + goes
        else:  # with the wheel's middle, and with the tire's foot as the wheel tips
            foot = (c - hub) @ R
            rolls = np.einsum("ijk,ik->ij", self.W, ax_b)  # (a wheel rolls free of its arm: turning about its axle moves no tire)
            way = self.J + cross(self.W - rolls[:, :, None] * ax_b[:, None, :], np.broadcast_to(foot[:, None, :], self.W.shape))
            sv = sv + np.einsum("ijk,j->ik", self.J, s.ud) @ R.T
            goes = np.einsum("ijk,j->ik", way, s.ud) @ R.T
        press = np.maximum(press, 0.0)
        stiff = v.tire_spring * (1.0 + 8.0 * np.clip(press / (0.35 * v.radius) - 1.0, 0.0, 1.0))
        load = np.where(on, np.maximum(stiff * press - v.tire_damper * (sv * N_dir).sum(1), 0.0), 0.0)
        s.press, s.load, s.normal = press, load, nrm
        under = 0.5 * (P[:, 6, 0] + P[:, 6, 1])
        under[:, 2] = H[:, 6].mean(1)
        self.under, self.feet = under[:, 2], under
        s.high = np.clip(((hub - under) * nrm).sum(1), 0.0, v.radius * 1.2)

        tf = cross(ax, N_dir)
        tf /= np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-9)
        tl = cross(N_dir, tf)
        cv = s.v + cross(np.broadcast_to(s.w, (n, 3)), c - s.x) + goes
        along, across = (cv * tf).sum(1), (cv * tl).sum(1)
        ground_f = load[:, None] * N_dir
        d_spin, held = np.zeros(n), np.zeros(n)
        if o.lead is not None:
            need = np.array([*(v.total * o.lead.push), 0.0]) - np.array([1.0, 1.0, 0.0]) * ground_f.sum(0)
            if load.sum() > 0:
                ground_f = ground_f + (load / load.sum())[:, None] * need
            s.slip = np.full(n, float(np.linalg.norm(o.lead.push)) / max(v.grip * o.grip * G, 1e-9)) * on
            s.spin = np.where(on, along / np.maximum(v.radius - 0.4 * press, 1e-6) * o.spin_scale, s.spin)
        else:
            Fx, Fy, new_spin = self._tires(h, o, load, along, across, press, ground_f)
            ground_f = ground_f + Fx[:, None] * tf + Fy[:, None] * tl
            d_spin = v.spin_inertia * (new_spin - s.spin)
            s.spin = new_spin
            held = d_spin / h + (v.radius - 0.4 * press) * Fx  # N m motor and brake turn it with, and turn its arm back with

        # legs
        vert = ground_f @ up
        k = v.spring
        roll = np.zeros(n)
        if v.anti_roll > 0:
            for a in v.axles:
                if len(a) > 1:
                    roll[a] = v.anti_roll * k[a] * (s.u[a] - s.u[a].mean())
        stop = np.where(np.abs(s.u) > v.travel, 2.0 * v.tire_spring * (s.u - np.sign(s.u) * v.travel), 0.0)
        hold = np.where(stop != 0.0, 0.5 * np.sqrt(v.tire_spring * v.wheel_mass), 0.0)
        slow = None
        if v.links is None:
            S = v.load + k * s.u + roll + stop
            damp = v.damper + hold
            S_all = S + damp * s.ud
            gives = vert
        else:
            S, slow = v.links.push(s.u)
            S = S + roll + stop
            slow = slow + np.diag(hold)
            damp = hold
            gives = np.einsum("ijk,ik->j", way, ground_f @ R) - held @ rolls  # N along the way the wheel can go; the arms take the rest
            S_all = S + slow @ s.ud + vert - gives
        cross_f = ground_f - vert[:, None] * up
        F, T = cross_f.sum(0), cross(c - s.x, cross_f).sum(0)
        T = T + cross(c - hub, vert[:, None] * up).sum(0) + cross(hub - s.x, S_all[:, None] * up).sum(0)
        T = T - (d_spin / h) @ ax
        hull = self._hull(ground, o)
        lift = float(S_all.sum())
        if hull is not None:
            F, T = F + hull[0] - (hull[0] @ up) * up, T + hull[1]
            lift += float(hull[0] @ up)
        if v.balance:
            T = T + self._upright(o)
        acc = F / v.total + up * (lift / v.mass) - G * UP
        # wheels: against their legs, as seen from the body
        body_up = acc @ up + cross(self._spin_up(T), hub - s.x) @ up
        ud = s.ud + h * ((gives - S) / v.wheel_mass - G * up[2] - body_up)
        if slow is None or v.links is None:
            s.ud = ud / (1.0 + h * damp / v.wheel_mass)
        else:
            s.ud = v.links.tie(np.linalg.solve(np.eye(n) + h * slow / v.wheel_mass[:, None], ud))
        s.v = s.v + h * acc
        s.w = s.w + h * self._spin_up(T)

    def _spin_up(self, T: np.ndarray) -> np.ndarray:
        R, w = self.R, self.s.w
        wb = R.T @ w
        return R @ (self.Iinv @ (R.T @ T - cross1(wb, self.v.inertia @ wb)))

    def _aim(self, h: float, o: Order) -> None:
        v, s = self.v, self.s
        want = v.steer * s.bar if v.drawbar else v.steer_angles(float(np.clip(o.steer, -v.max_steer, v.max_steer)))
        if o.lead is not None and not v.drawbar:
            want = v.steer_angles(o.steer)  # (as the path needs it: drive.py keeps it within reach)
        s.steer = s.steer + (want - s.steer) * (1.0 if o.lead is not None else min(12.0 * h / self.quick, 1.0))

    def _tires(self, h: float, o: Order, load, along, across, press, ground_f) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(N along, N across, 1/s each wheel turns after this step)."""
        v, s = self.v, self.s
        r = v.radius - 0.4 * press
        I = v.spin_inertia
        share = load / np.maximum(self.stand, 1e-9)
        K, C = self.K * share, self.C * np.sqrt(share)
        most = v.grip * o.grip * load
        if o.rear_grip != 1.0:
            back = v.hub[:, 0] < 0.5 * (v.hub[:, 0].max() + v.hub[:, 0].min())
            most = np.where(back, most * o.rear_grip, most)
        roll = np.abs(s.spin) * r
        fade = 1.0 / (1.0 + roll / self.slow)
        fresh = 1.0 / (1.0 + h * roll / self.relax)
        C = C * fade
        motor = self._motor(h, o, along, load)
        stops = (np.clip(o.brake, 0, 1) * np.abs(v.brake) + np.clip(o.hand, 0, 1) * v.hand)
        halt = stops * v.braking * v.total * (load / max(load.sum(), 1e-9)) * r * 1.02 + stops * 0.02 * v.total * G * r / len(r)
        halt = halt + v.rolling * load * r + 1e-6 * v.total * G * r * v.rolling
        # along: the wheel's own turning is solved with the tread's pull, so light wheels stay calm
        soft = K * fresh * h + C
        base = K * fresh * s.tread[:, 0] + soft * along
        den = I / h + r * r * soft
        w1 = (I / h * s.spin + motor + r * base) / den
        hold = np.clip(w1 * den, -halt, halt)
        w1 = w1 - hold / den
        bend = np.stack([(s.tread[:, 0] + h * (along - w1 * r)) * fresh, (s.tread[:, 1] + h * across) * fresh], 1)
        raw = np.stack([K * bend[:, 0] + C * (along - w1 * r), K * bend[:, 1] + C * across], 1)
        size = np.hypot(raw[:, 0], raw[:, 1])
        a = size / np.maximum(most, 1e-9)
        keep = np.where(most > 0, 1.0 / (1.0 + a**6) ** (1.0 / 6.0), 0.0)
        Fx, Fy = -raw[:, 0] * keep, -raw[:, 1] * keep
        gone = keep < 0.995
        if gone.any():  # it slides there: the ground can't hold the wheel to its own speed any more
            free = s.spin + h / I * (motor - r * Fx)
            b = np.clip(free * I / h, -halt, halt)
            free = free - b * h / I
            lo, hi = np.minimum(s.spin, w1), np.maximum(s.spin, w1)
            # (between carrying on and what full grip would do, or past its old speed when motor or brake take it there)
            far = np.where(motor != 0, np.abs(motor) * h / I, 0.0) + halt * h / I
            w1 = np.where(gone, np.clip(free, lo - far, hi + far), w1)
        cap = np.maximum(2.0 * most / np.maximum(K, 1e-9), 1e-12)
        long = np.linalg.norm(bend, axis=1)
        bend = bend * np.minimum(1.0, cap / np.maximum(long, 1e-12))[:, None]
        s.tread = np.where((load > 0)[:, None], bend, 0.0)
        s.slip = np.minimum(a, 9.0) * (load > 0)
        w1 = self._couple(h, w1)
        return Fx, Fy, w1

    def _motor(self, h: float, o: Order, along, load) -> np.ndarray:
        """N m the motor gives each wheel to reach the wanted speed."""
        v, s = self.v, self.s
        n = len(v.radius)
        if not (o.motor and v.powered):
            return np.zeros(n)
        d = np.abs(v.drive)
        fwd = self.R[:, 0]
        now = float(s.v @ fwd)
        want = o.speed if v.top_speed <= 0 else float(np.clip(o.speed, -v.top_speed, v.top_speed))
        climb = G * float(fwd[2])
        a = float(np.clip((want - now) / max(0.15 * self.quick, 2 * h), -v.pull, v.pull)) + climb + v.rolling * G * np.sign(want)
        s.dip += float(np.clip(want - now, -1.0, 1.0)) * h * 0.4 if abs(want - now) < 0.2 * max(abs(want), 0.5) else 0.0
        s.dip = float(np.clip(s.dip, -0.3 * v.pull, 0.3 * v.pull))
        a = float(np.clip(a + s.dip, -1.5 * v.pull, 1.5 * v.pull))
        if o.brake > 0 or o.hand > 0.5:
            a = 0.0  # its brakes slow it, on every wheel: the motor alone would lock the ones it drives
        F = a * v.total / d.sum()
        T = F * d * v.radius
        # a wheel that spins away in the air or on ice is not wound up without end
        ahead = s.spin * v.radius - along
        far = 0.6 * max(abs(want), 2.0 * math.sqrt(G * float(v.radius.max())) * 0.5)
        return np.where((np.sign(T) == np.sign(ahead)) & (np.abs(ahead) > far), 0.0, T)

    def _couple(self, h: float, w: np.ndarray) -> np.ndarray:
        v = self.v
        if v.differential == "open" or not v.powered:
            return w
        for a in v.axles:
            d = [i for i in a if v.drive[i] != 0]
            if len(d) > 1:
                m = w[d].mean()
                w = w.copy()
                w[d] = m + (w[d] - m) * (0.0 if v.differential == "locked" else math.exp(-h / 0.05))
        return w

    def _upright(self, o: Order) -> np.ndarray:
        """N m that keep a two-wheeler up, leaning into its turn."""
        v, s = self.v, self.s
        fwd = self.R[:, 0]
        flat = np.array([fwd[0], fwd[1], 0.0])
        flat /= max(float(np.linalg.norm(flat)), 1e-9)
        left = np.cross(UP, flat)
        turn = o.lead.turning if o.lead is not None else s.w[2]
        want = math.atan2(float(s.v @ flat) * float(turn), G)
        now = math.asin(float(np.clip(-self.R[:, 2] @ left, -1, 1)))
        I = float(v.inertia[0, 0]) + v.mass * float(v.hub[:, 2].mean()) ** 2
        k = (2 * math.pi * 1.5 / self.quick) ** 2
        # the ground's push on the tires already turns it over: take that on as well
        T = I * (k * (-want - now) - 1.6 * math.sqrt(k) * float(s.w @ flat))
        out = T * flat
        if v.one_axle and float(np.ptp(v.hub[:, 0])) < 0.3 * float(v.radius.max()):
            pitch = math.asin(float(np.clip(fwd[2], -1, 1)))
            J = float(v.inertia[1, 1]) + v.mass * float(v.hub[:, 2].mean()) ** 2
            out = out + J * (k * pitch - 1.6 * math.sqrt(k) * float(s.w @ left)) * left
        return out

    def _hull(self, ground, o: Order):
        """(force, turning force) of the body itself on the ground, None while it is clear of it."""
        v, s = self.v, self.s
        self.touch = 0.0
        if not len(v.hull):
            return None
        if np.all(self.free > 0):
            return None
        P = s.x + v.hull @ self.R.T
        near = self.free <= 0.5 * float(v.radius.max())  # (the corners that may be down on it by now, and those soon to follow)
        d = np.ones(len(P))
        d[near] = ground.distance(P[near])
        self.free[near] = 0.95 * d[near]
        on = d < 0
        if not on.any():
            return None
        p, deep = P[on], np.minimum(-d[on], 0.2 * float(np.max(v.shape.hi - v.shape.lo)))
        nrm = ground.normal(p)
        vel = s.v + cross(np.broadcast_to(s.w, p.shape), p - s.x)
        vn = (vel * nrm).sum(1)
        N = np.maximum(self.hull_k * deep - self.hull_c * vn / max(on.sum(), 1), 0.0)
        side = vel - vn[:, None] * nrm
        sp = np.linalg.norm(side, axis=1)
        fr = 0.5 * N / np.maximum(sp, 0.05 * math.sqrt(G * float(v.radius.max())))
        F = N[:, None] * nrm - fr[:, None] * side
        self.touch = float(N.sum())
        if o.lead is not None:
            F = N[:, None] * UP * nrm[:, 2:3]
        return F.sum(0), cross(p - s.x, F).sum(0)

    def move(self, h: float, o: Order) -> None:
        s = self.s
        if o.lead is not None:
            self._led(h, o.lead)
        s.x = s.x + h * s.v
        q = s.q + 0.5 * h * qmul(np.array([0.0, *s.w]), s.q)
        s.q = q / np.linalg.norm(q)
        if o.lead is not None:
            self._place(o.lead)
        s.u = s.u + h * s.ud
        s.turn = s.turn + h * s.spin
        self.R = qmat(s.q)
        if len(self.free):
            self.free -= h * (float(np.linalg.norm(s.v)) + float(np.linalg.norm(s.w)) * self.hull_far)

    def flats(self, ground) -> None:
        """How each tire is pressed where it stands now: the one or two flats (``normal`` and ``high``, ``edge``) that lie closest
        to the ground under it. Two, since in a crease or at a kerb it meets the ground on both sides."""
        v, s = self.v, self.s
        hub_b, ax_b = self.axles()
        hub, ax = s.x + hub_b @ self.R.T, ax_b @ self.R.T
        s.edge = np.zeros_like(s.edge)
        for i in np.flatnonzero((s.press > 0.0) & ~v.hard):
            a, r = ax[i], float(v.radius[i])
            f = cross1(a, self.R[:, 2])
            f /= np.linalg.norm(f)
            down = cross1(a, f)
            down = -down if down[2] > 0 else down
            b = np.linspace(-1.4, 1.4, 57)
            across = np.array([-0.45, 0.0, 0.45]) * v.width[i]
            spots = (r * (np.sin(b)[:, None] * f + np.cos(b)[:, None] * down))[:, None, :] + across[None, :, None] * a
            H = ground.height((hub[i] + spots).reshape(-1, 3), np.full(spots.size // 3, hub[i, 2])).reshape(-1, 3)
            ok = H.min(1) > -1e8
            if ok.sum() < 3:
                continue
            spots[..., 2] = H - hub[i, 2]
            spots = spots[ok]
            x, y, z = spots @ f, spots @ down, spots @ a  # the ground as the axle sees it: ahead, down and to the side
            way, far = np.arctan2(x, y), np.hypot(x, y)
            # flats that might do: along the ground at a spot, and square to the line from the axle to it
            along = np.gradient(spots, axis=0)
            side = np.stack([spots[:, 1] - spots[:, 0], 0.5 * (spots[:, 2] - spots[:, 0]), spots[:, 2] - spots[:, 1]], 1)
            n1 = np.cross(along, side)
            n2 = np.cross(np.cross(spots - z[..., None] * a, a), side)  # (tipped to the side as the ground is)
            N = np.stack([n1, n2]).reshape(-1, 3)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            at = np.tile(spots.reshape(-1, 3), (2, 1))
            reach = -(N * at).sum(1)
            N, reach = np.where(reach[:, None] < 0, -N, N), np.abs(reach)
            pick = np.zeros((2, *x.shape), bool)
            pick[:, ::4] = True
            use = np.flatnonzero(pick.ravel() & (reach > 0.3 * r) & (reach < r) & (np.tile(far.ravel(), 2) < 1.05 * r))
            if not len(use):
                continue
            N, reach = N[use], reach[use]
            # how far out the tire goes under each flat, in the direction of every spot, against where the ground is
            w, zz, want = way.ravel(), z.ravel(), np.minimum(far.ravel(), r)
            cos = -((N @ f)[:, None] * np.sin(w) + (N @ down)[:, None] * np.cos(w))
            room = reach[:, None] + (N @ a)[:, None] * zz
            cut = np.minimum(np.where(cos > 1e-3, room / np.maximum(cos, 1e-3), r), r)

            def off(c):  # m it goes into the ground at worst, or stays off it
                return np.max(c - want, axis=-1) + 0.6 * np.max(want - c, axis=-1)

            one = off(cut)
            k = int(np.argmin(one))
            best = [k]
            if one[k] > 0.004 * r and len(use) > 1:
                two = off(np.minimum(cut[:, None, :], cut[None, :, :]))
                m = np.unravel_index(int(np.argmin(two)), two.shape)
                if two[m] < 0.8 * one[k]:
                    best = sorted((int(m[0]), int(m[1])), key=lambda q: float(reach[q]))
            s.normal[i], s.high[i] = N[best[0]], reach[best[0]]
            if len(best) > 1:
                s.edge[i] = [*N[best[1]], reach[best[1]]]

    def heading(self) -> float:
        return math.atan2(self.R[1, 0], self.R[0, 0])

    def _led(self, h: float, lead: Lead) -> None:
        s = self.s
        # taken up a wall or a kerb by force, its springs would throw it: it rises no faster than the ground does under it
        z = float((self.under - self.v.hub[:, 2] + self.v.radius).mean()) if np.all(self.under > -1e8) else self.stood
        rise = (z - self.stood) / h if self.stood is not None and z is not None else 0.0
        self.stood = z
        flat = float(np.hypot(*lead.velocity))
        self.climb = max(min(rise, max(lead.along, flat)), self.climb * math.exp(-h / 0.1), 0.0)
        hop = 0.5 * math.sqrt(G * float(self.v.radius.max()))
        s.v = np.array([lead.velocity[0], lead.velocity[1], min(s.v[2], self.climb + hop)])
        s.w = s.w * min(1.0, 2.0 * max(flat, hop) / self.v.base / max(float(np.linalg.norm(s.w)), 1e-9))
        s.w = np.array([s.w[0], s.w[1], lead.turning])

    def _place(self, lead: Lead) -> None:
        """Exactly where it is led, keeping its height and lean."""
        s = self.s
        a = lead.heading - math.atan2(*reversed(qmat(s.q)[:2, 0]))
        s.q = qmul(quat_z(a), s.q)
        s.x = np.array([lead.place[0], lead.place[1], s.x[2]])
        if not self.v.balance and np.all(self.under > -1e8):  # it may lean and leap, but it is not led on its roof
            p = self.feet - self.feet.mean(0)
            fall = np.linalg.pinv(p[:, :2], rcond=1e-3) @ p[:, 2]
            way = np.array([-fall[0], -fall[1], 1.0]) / math.sqrt(1.0 + float(fall @ fall))
            up = qmat(s.q)[:, 2]
            a = math.acos(float(np.clip(up @ way, -1.0, 1.0)))
            axis = cross1(up, way)
            size = float(np.linalg.norm(axis))
            if a > MOST_LEAN and size > 1e-9:
                axis = axis / size
                s.q = qmul(np.array([math.cos(0.5 * (a - MOST_LEAN)), *(math.sin(0.5 * (a - MOST_LEAN)) * axis)]), s.q)
                s.w = s.w - min(float(s.w @ axis), 0.0) * axis


@dataclass
class Tow:
    """A point that is led by hand: what pulls a cart whose puller is not a vehicle."""

    p: np.ndarray
    v: np.ndarray


@dataclass
class Train:
    """Vehicles hitched one behind the other. ``orders[i]`` tells vehicle i; ``tow`` leads the first one's hitch point."""

    cars: list[Car]
    ground: object
    fps: float
    tow: Tow | None = None

    @property
    def towed(self) -> Tow:
        assert self.tow is not None
        return self.tow

    def steps(self, wanted: int = 0) -> int:
        if wanted > 0:
            return wanted
        fast = max(c.fastest() for c in self.cars)
        return int(np.clip(math.ceil(fast / (MOST_STEP * self.fps)), 6, MOST_STEPS))

    def step(self, h: float, orders: list[Order]) -> None:
        for c, o in zip(self.cars, orders, strict=True):
            c.forces(h, o, self.ground)
        self._hitches(h, orders)
        for c, o in zip(self.cars, orders, strict=True):
            c.move(h, o)
        if self.tow is not None:
            self.tow.p = self.tow.p + h * self.tow.v
        self._bars()

    def _bars(self) -> None:
        for i, c in enumerate(self.cars):
            if c.v.drawbar and (i or self.tow is not None):
                a = self.cars[i - 1].point(self.cars[i - 1].v.hitch) if i else self.towed.p
                d = c.R.T @ (a - c.point(c.v.pivot))
                c.s.bar = float(np.clip(math.atan2(d[1], max(d[0], 1e-9) if d[0] > 0 else d[0]), -1.4, 1.4))

    def _hitches(self, h: float, orders: list[Order]) -> None:
        """Speeds that keep every hitch closed at the end of the step."""
        joints = [self._joint(h, i, orders) for i in range(len(self.cars)) if i or self.tow is not None]
        for _ in range(1 if len(joints) == 1 else 24):
            most = 0.0
            for j in joints:
                most = max(most, j.close())
            if most < 1e-7 * G:
                break

    def _joint(self, h: float, i: int, orders: list[Order]) -> _Joint:
        b = self.cars[i]
        a = self.cars[i - 1] if i else None
        pa = a.point(a.v.hitch) if a is not None else self.towed.p
        lead = orders[i - 1].lead if a is not None else None
        given = None
        if a is None:
            given = self.towed.v
        elif lead is not None:  # led: its speeds are set after this
            w = np.array([a.s.w[0], a.s.w[1], lead.turning])
            given = np.array([lead.velocity[0], lead.velocity[1], a.s.v[2]]) + cross1(w, pa - a.s.x)
        pb = b.point(b.v.pivot if b.v.drawbar else b.v.coupling)
        return _Joint(a, b, pa, pb, given, 0.3 / h)


class _Joint:
    """One hitch during one step: a ball joint, or a bar of fixed length when the pulled vehicle has a drawbar."""

    def __init__(self, a: Car | None, b: Car, pa: np.ndarray, pb: np.ndarray, given: np.ndarray | None, pull: float):
        self.a, self.b, self.given = a, b, given
        self.rb = pb - b.s.x
        self.gb = _turns(b, self.rb)
        M = np.eye(3) / b.v.total - _skew(self.rb) @ self.gb
        if given is None and a is not None:
            self.ra = pa - a.s.x
            self.ga = _turns(a, self.ra)
            M = M + np.eye(3) / a.v.total - _skew(self.ra) @ self.ga
        gap = pa - pb
        self.d = None
        if b.v.drawbar:
            far = float(np.linalg.norm(gap))
            self.d = gap / max(far, 1e-9)
            self.err = pull * (far - float(np.linalg.norm(b.v.coupling - b.v.pivot)))
            self.m = 1.0 / float(self.d @ M @ self.d)
        else:
            self.err = pull * gap
            self.m = np.linalg.inv(M)

    def close(self) -> float:
        """Pushes both so that the hitch closes; returns how much speed that took, m/s."""
        b, lead = self.b.s, self.a if self.given is None else None
        a = lead.s if lead is not None else None
        rel = (self.given if a is None else a.v + cross1(a.w, self.ra)) - b.v - cross1(b.w, self.rb)
        j = self.d * ((float(rel @ self.d) + self.err) * self.m) if self.d is not None else self.m @ (rel + self.err)
        b.v = b.v + j / self.b.v.total
        b.w = b.w + self.gb @ j
        if a is not None and lead is not None:
            a.v = a.v - j / lead.v.total
            a.w = a.w - self.ga @ j
        return float(np.abs(j).max()) / self.b.v.total


def cross1(a, b) -> np.ndarray:
    """np.cross for two single vectors."""
    ax, ay, az = a.tolist()
    bx, by, bz = b.tolist()
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def _skew(r) -> np.ndarray:
    x, y, z = r.tolist()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _turns(c: Car, r: np.ndarray) -> np.ndarray:
    """The turning speed that a push of 1 N s at ``r`` from the balance point gives, as a matrix."""
    return c.R @ c.Iinv @ c.R.T @ _skew(r)
