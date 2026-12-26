# SPDX-License-Identifier: GPL-3.0-or-later
"""Real suspension: axles, arms, uprights, springs and shocks that carry the wheels (docs/plans/vehicle-suspension.md).

Every wheel keeps one number, ``u``: how far it has gone up from where it was modelled. The linkage says what follows from it:
where the wheel's middle is, how the wheel is tipped, how long each spring is. The solver only needs how those change with ``u``:
a force on the tire then pushes the linkage by its part along the way the contact moves (virtual work), and the rest goes
straight into the body through the arms. Leverage, camber, track change and jacking all come out of that one rule.

All places are in the vehicle's own axes (forward, left, up) from the field's origin, as ``Shape`` has them."""

from __future__ import annotations

import math
import re
from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np

from ..rig.solve import min_rot, rot
from .model import VehicleError

TYPES = ("auto", "fixed", "straight", "solid axle", "pivot axle", "arm", "double wishbone", "strut", "fork")
ROLES = ("axle", "arms", "upper_arms", "uprights", "springs", "shocks", "rods", "links")
def _words(*some: str) -> re.Pattern:
    """Any of these as whole words, one or several (role_of gives names with _ between their words)."""
    return re.compile(r"(?<![a-z])(?:" + "|".join(some) + r")s?(?![a-z])")


WORDS = {  # what a part is called: the last word in its name that fits, and of two in one place the first here
    "rods": _words("piston", "slider", "(?:shock|damper|strut)_?rod", "fork_?(?:leg|lower)"),
    "shocks": _words("shock", "damper", "strut", "fork", "coil_?over"),
    "springs": _words("spring", "(?:coil|leaf)_?spring", "coil", "leaf", "leave"),
    "upper_arms": _words("(?:upper|top)_?(?:control_?|a_?)?(?:arm|wishbone)", "(?:arm|wishbone)_?(?:upper|top)"),
    "arms": _words("(?:swing|control|trailing|lower|a)?_?arm", "(?:lower_?)?wishbone"),
    "uprights": _words("knuckle", "upright", "king_?pin", "spindle", "caliper", "hub_?carrier", "brake_?(?:disc|drum|shoe)"),
    "links": _words("link", "(?:tie|track|drag|radius|panhard)_?rod", "panhard", "(?:drive|half|prop|cv)_?shaft"),
    "axle": _words("axle", "axel", "bolster", "(?:axle|twist|torsion|i)_?beam"),
}
NOT_MOVING = _words("(?:[a-z]+_?)?mount", "hanger", "tower", "bracket", "perch", "seat", "sub_?frame", "shackle_?plate", "guard", "cover", "arm_?rest")  # what they are fixed to
PIN = re.compile(r"pivot|bolster|king_?(pin|bolt)|rock", re.I)
GRID = 81
UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Spec:
    """A Suspension node's settings."""

    name: str = ""
    type: str = "auto"
    axle: str = "all"  # front, rear, all, or a number counted from the front
    parts: dict[str, list[str]] = field(default_factory=dict)  # role -> part names; a role left out is found by name, ["none"]: there are none
    points: dict[str, list] = field(default_factory=dict)  # part -> [its end on the body, its end at the wheel], in the model
    stiffness: float = 0.0
    damping: float = 0.35
    travel: float = 0.0


def _turn(axis, a: float) -> np.ndarray:
    return rot(axis, math.degrees(a))


def _about(R: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) that turns by ``R`` round the point ``p``."""
    return R, p - R @ p


def _at(m: tuple[np.ndarray, np.ndarray], p: np.ndarray) -> np.ndarray:
    return m[0] @ p + m[1]


STILL = (np.eye(3), np.zeros(3))


# -- what carries a wheel ------------------------------------------------------------------------------------------
class Straight:
    """Up and down along a line (a fork's own line, or straight up)."""

    def __init__(self, hub: np.ndarray, way: np.ndarray = UP):
        self.hub, self.way = hub, way / way[2]

    def pose(self, u: float) -> dict:
        return {"upright": (np.eye(3), u * self.way)}


class Arm:
    """One arm on a hinge, the wheel fast on it."""

    def __init__(self, hub: np.ndarray, hinge: np.ndarray, axis: np.ndarray, most: float):
        self.hub, self.hinge, self.axis = hub, hinge, axis / np.linalg.norm(axis)
        a = np.linspace(-1.35, 1.35, 1081)
        z = np.array([(_turn(self.axis, x) @ (hub - hinge))[2] for x in a]) + hinge[2] - hub[2]
        self.a, self.u = _rising(a, z, most)

    def pose(self, u: float) -> dict:
        m = _about(_turn(self.axis, float(np.interp(u, self.u, self.a))), self.hinge)
        return {"arms": m, "upright": m}


class Wishbones:
    """Two arms, each on its own hinge, and an upright of fixed length between their outer joints."""

    def __init__(self, hub, low, low_axis, low_out, high, high_axis, high_out, most: float):
        self.hub, self.low, self.high = hub, low, high
        self.la, self.ha = low_axis, high_axis
        self.lo, self.ho = low_out, high_out
        self.long = float(np.linalg.norm(high_out - low_out))
        if self.long < 1e-6:
            raise VehicleError("the two arms of a wheel meet in one point: the upper one must sit above the lower one")
        a = np.linspace(-1.1, 1.1, 441)
        b, z, ok = np.zeros_like(a), np.zeros_like(a), np.ones(len(a), bool)
        mid = len(a) // 2
        for way in (range(mid, len(a)), range(mid - 1, -1, -1)):  # from rest to both sides, each angle from the one before
            y = 0.0
            for i in way:
                got = self._other(float(a[i]), y)
                if got is None:  # (the arms are straight there: no further)
                    ok[i:] &= way.step < 0
                    ok[: i + 1] &= way.step > 0
                    break
                y = b[i] = got
                z[i] = _at(self._upright(float(a[i]), y), hub)[2] - hub[2]
        self.a, self.u = _rising(a[ok], z[ok], most)
        self.b = np.interp(self.a, a[ok], b[ok])

    def _other(self, a: float, b: float) -> float | None:
        """The upper arm's angle that keeps the upright's length."""
        p = _at(_about(_turn(self.la, a), self.low), self.lo)
        for _ in range(20):
            q = _at(_about(_turn(self.ha, b), self.high), self.ho)
            d = q - p
            err = float(d @ d) - self.long**2
            slope = 2.0 * float(d @ np.cross(self.ha, q - self.high))
            if abs(err) < 1e-13 * max(self.long**2, 1e-12):
                return b
            if abs(slope) < 1e-9 * self.long:
                return None
            b -= float(np.clip(err / slope, -0.2, 0.2))
        return b if abs(err) < 1e-9 * self.long**2 else None

    def _upright(self, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        p = _at(_about(_turn(self.la, a), self.low), self.lo)
        q = _at(_about(_turn(self.ha, b), self.high), self.ho)
        R = min_rot(self.ho - self.lo, q - p)
        return R, p - R @ self.lo

    def pose(self, u: float) -> dict:
        a, b = float(np.interp(u, self.u, self.a)), float(np.interp(u, self.u, self.b))
        got = self._other(a, b)
        b = b if got is None else got
        return {"arms": _about(_turn(self.la, a), self.low), "upper_arms": _about(_turn(self.ha, b), self.high),
                "upright": self._upright(a, b)}  # fmt: skip


class Strut:
    """A lower arm, and a strut fast on the upright that slides through its top mount."""

    def __init__(self, hub, low, axis, out, top, most: float):
        self.hub, self.low, self.axis, self.out, self.top = hub, low, axis, out, top
        if np.linalg.norm(top - out) < 1e-6:
            raise VehicleError("a strut's top mount must sit above the end of its arm")
        a = np.linspace(-1.1, 1.1, 441)
        z = np.array([_at(self._upright(float(x)), hub)[2] for x in a]) - hub[2]
        self.a, self.u = _rising(a, z, most)

    def _upright(self, a: float) -> tuple[np.ndarray, np.ndarray]:
        p = _at(_about(_turn(self.axis, a), self.low), self.out)
        R = min_rot(self.top - self.out, self.top - p)
        return R, p - R @ self.out

    def pose(self, u: float) -> dict:
        a = float(np.interp(u, self.u, self.a))
        return {"arms": _about(_turn(self.axis, a), self.low), "upright": self._upright(a)}


def _rising(a: np.ndarray, z: np.ndarray, most: float) -> tuple[np.ndarray, np.ndarray]:
    """The stretch round rest on which the wheel goes on rising with the angle: (angles, heights), heights going up."""
    if len(a) < 3:
        raise VehicleError("its arms can't move: check where they are joined")
    i = int(np.argmin(np.abs(a)))
    up = np.sign(z[min(i + 1, len(z) - 1)] - z[max(i - 1, 0)])
    if up == 0:
        raise VehicleError("the arm's hinge is right over or under its wheel, so it can't go up and down: set Points or another Type")
    d = np.sign(np.diff(z)) == up
    lo = i
    while lo > 0 and d[lo - 1]:
        lo -= 1
    hi = i
    while hi < len(d) and d[hi]:
        hi += 1
    a, z = a[lo : hi + 1], z[lo : hi + 1]
    if up < 0:
        a, z = a[::-1], z[::-1]
    if len(z) < 3 or z[0] > -0.02 * most or z[-1] < 0.02 * most:
        raise VehicleError("the arms hold the wheel fast where it stands: check where they are joined, or lower Travel")
    return a, z


class Beam:
    """One axle for two or more wheels. It goes up and tips; ``pin``: it only rocks round there."""

    def __init__(self, wheels: list[int], hub: np.ndarray, pin: np.ndarray | None = None):
        self.wheels, self.pin = wheels, pin
        self.mid = hub[wheels].mean(0) if pin is None else pin.copy()
        y = hub[wheels, 1] - self.mid[1]
        if np.ptp(y) < 1e-6:
            raise VehicleError("an axle needs a wheel on each side")
        self.A = np.stack([np.ones(len(wheels)), y], 1)  # rise of each wheel from (rise of the middle, tip)
        self.B = np.linalg.pinv(self.A)

    def pose(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z, tip = self.B @ u[self.wheels]
        c, s = math.cos(tip), math.sin(tip)
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        return R, self.mid + z * UP - R @ self.mid


# -- springs and shocks --------------------------------------------------------------------------------------------
@dataclass
class Pusher:
    """A spring, a shock or both: from ``top`` on the body to ``low`` on what carries the wheel. ``leaf``: it gives straight up."""

    part: str
    top: np.ndarray
    low: np.ndarray
    group: int  # which of Linkage.groups carries it
    on: str  # "arms", "upper_arms", "upright" or "axle"
    spring: bool = True
    shock: bool = False
    leaf: bool = False
    k: float = 0.0
    c: float = 0.0
    before: float = 0.0  # N it pushes with where it was modelled


@dataclass
class Moving:
    """A part drawn with the linkage. ``how``: ride (fast on ``on``), stretch, bend, body (upper half: sits on the body and looks at the
    other end), rod (lower half: sits at the wheel's end and looks back)."""

    part: str
    how: str
    group: int
    on: str = ""
    top: np.ndarray | None = None
    low: np.ndarray | None = None
    seat: tuple[float, float] = (0.0, 0.0)  # m its ends sit in from the two mounts (a coil round a shock)
    far: tuple[int, str] | None = None  # rod: the group and carrier its other end sits on, when that isn't the body


@dataclass
class Group:
    """One Suspension node's say over one axle or one wheel."""

    kind: str
    wheels: list[int]
    way: Straight | Arm | Wishbones | Strut | Beam | None  # Straight, Arm, Wishbones, Strut or Beam; None: fixed
    spec: Spec


class Linkage:
    """All that carries a vehicle's wheels. Wheels no Suspension node names go straight up, on the Vehicle's own springs."""

    def __init__(self, hub: np.ndarray, radius: np.ndarray, groups: list[Group], pushers: list[Pusher], parts: list[Moving]):
        n = len(hub)
        self.hub, self.radius, self.groups, self.pushers, self.parts = hub, radius, groups, pushers, parts
        self.com = np.zeros(3)
        self.k_own = self.c_own = self.rest = np.zeros(n)
        self.k = self.c = self.before = np.zeros(len(pushers))
        self.travel = np.array([0.4 * r for r in radius])
        self.of = np.full(n, -1)
        for i, g in enumerate(groups):
            self.of[g.wheels] = i
            t = np.full(len(g.wheels), g.spec.travel) if g.spec.travel > 0 else 0.4 * radius[g.wheels]
            if isinstance(g.way, (Arm, Wishbones, Strut)):
                t = np.minimum(t, 0.95 * min(-float(g.way.u[0]), float(g.way.u[-1])))
            self.travel[g.wheels] = 0.02 * radius[g.wheels] if g.kind == "fixed" else t
        self.beams = [g.way for g in groups if isinstance(g.way, Beam)]
        self.all_on_beams = sum(len(b.wheels) for b in self.beams) == len(hub)
        self.on_beam = []  # (axle, which springs and shocks, their tops, their lower ends, how long as modelled, which are leaves)
        for g, b in enumerate(gr.way for gr in groups):
            some = [k for k, p in enumerate(pushers) if p.group == g]
            if isinstance(b, Beam) and some:
                top, low = np.array([pushers[k].top for k in some]), np.array([pushers[k].low for k in some])
                self.on_beam.append((b, np.array(some), top, low, np.linalg.norm(top - low, axis=1), np.array([pushers[k].leaf for k in some])))
        self._table()

    def fit(self, travel: np.ndarray) -> None:
        """How far each wheel can go, once the whole vehicle is known."""
        self.travel = travel
        self._table()

    def _table(self) -> None:
        """What the solver reads every step, worked out beforehand over each wheel's travel."""
        n, m = len(self.hub), len(self.pushers)
        self.reach = 1.15 * self.travel
        t = np.linspace(-1.0, 1.0, GRID)
        hubs, K = np.zeros((n, GRID, 3)), np.tile(np.eye(3), (n, GRID, 1, 1))
        self.long = np.zeros((m, GRID))
        for i in range(n):
            way = self.groups[self.of[i]].way if self.of[i] >= 0 else None
            if way is None or isinstance(way, Beam):
                hubs[i] = self.hub[i] + (self.reach[i] * t)[:, None] * UP
                continue
            mine = [(k, p) for k, p in enumerate(self.pushers) if p.group == self.of[i]]
            for j, u in enumerate(self.reach[i] * t):
                pose = way.pose(float(u))
                K[i, j], hubs[i, j] = pose["upright"][0], _at(pose["upright"], self.hub[i])
                for k, p in mine:
                    b = _at(pose[p.on], p.low)
                    self.long[k, j] = (b - p.low)[2] if p.leaf else np.linalg.norm(p.top - p.low) - np.linalg.norm(p.top - b)
        step = (self.reach * (t[1] - t[0]))[:, None, None]
        self.hubs, self.K = hubs, K
        self.dhub = np.gradient(hubs, axis=1, edge_order=2) / step
        dK = np.gradient(K, axis=1, edge_order=2) / step[..., None]
        S = dK @ np.swapaxes(K, -1, -2)
        self.dturn = np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], -1)
        self.free = np.array([k for k, p in enumerate(self.pushers) if not isinstance(self.groups[p.group].way, Beam)], int)
        self.of_wheel = np.array([self.groups[self.pushers[k].group].wheels[0] for k in self.free], int)
        if len(self.free):
            h = self.reach[self.of_wheel] * (t[1] - t[0])
            self.dlong = np.gradient(self.long[self.free], axis=1, edge_order=2) / h[:, None]

    def _spot(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip((u / self.reach + 1.0) * 0.5 * (GRID - 1), 0.0, GRID - 1.001)
        i = x.astype(int)
        return i, x - i

    def state(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(wheel middles (n, 3) from the balance point, how each wheel is tipped (n, 3, 3), how wheel i's middle moves (n, n, 3) and
        turns (n, n, 3) with u of wheel j)."""
        n = len(u)
        i, f = self._spot(u)
        r = np.arange(n)

        def mix(T):
            w = f.reshape(-1, *([1] * (T.ndim - 2)))
            return T[r, i] * (1 - w) + T[r, i + 1] * w

        J, W = np.zeros((n, n, 3)), np.zeros((n, n, 3))
        if self.all_on_beams:
            hub, K = np.empty((n, 3)), np.empty((n, 3, 3))
        else:
            hub, K = mix(self.hubs), mix(self.K)
            J[r, r], W[r, r] = mix(self.dhub), mix(self.dturn)
        for b in self.beams:
            R, t = b.pose(u)
            a = b.wheels
            hub[a] = self.hub[a] @ R.T + t
            K[a] = R
            arm = hub[a] - (R @ b.mid + t)
            side = np.stack([0 * arm[:, 0], -arm[:, 2], arm[:, 1]], 1)  # x cross arm: where tipping takes it
            for y, j in enumerate(a):
                J[a, j] = b.B[0, y] * UP + b.B[1, y] * side
                W[a, j, 0] = b.B[1, y]
        return hub - self.com, K, J, W

    def squeezed(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(how much shorter each spring and shock is than it was modelled, m; how that changes with each wheel's u)."""
        s, G = np.zeros(len(self.pushers)), np.zeros((len(self.pushers), len(u)))
        if len(self.free):
            i, f = self._spot(u)
            w = self.of_wheel
            r = np.arange(len(w))
            T = self.long[self.free]
            s[self.free] = T[r, i[w]] * (1 - f[w]) + T[r, i[w] + 1] * f[w]
            G[self.free, w] = self.dlong[r, i[w]] * (1 - f[w]) + self.dlong[r, i[w] + 1] * f[w]
        for b, k, top, low, long, leaf in self.on_beam:
            R, t = b.pose(u)
            q = low @ R.T + t
            arm = q - (R @ b.mid + t)
            d = top - q
            far = np.sqrt((d * d).sum(1))
            s[k] = np.where(leaf, q[:, 2] - low[:, 2], long - far)
            way = np.where(leaf[:, None], UP, d / np.maximum(far, 1e-9)[:, None])
            G[np.ix_(k, b.wheels)] = way[:, 2:] * b.B[0] + (way[:, 2] * arm[:, 1] - way[:, 1] * arm[:, 2])[:, None] * b.B[1]
        return s, G

    def tie(self, u: np.ndarray) -> np.ndarray:
        """``u`` or its speed with the wheels of an axle kept on their axle."""
        for b in self.beams:
            if len(b.wheels) > 2:
                u = u.copy()
                u[b.wheels] = b.A @ (b.B @ u[b.wheels])
        return u

    def load(self, load: np.ndarray, spring: np.ndarray, damping: np.ndarray, mass: np.ndarray) -> None:
        """Gives every spring and shock its strength, so that the vehicle stands as it was modelled: with ``load`` N on each wheel, as
        stiff at the wheel as ``spring`` unless the node says how stiff the spring itself is. ``k_own`` and ``c_own``: what
        each wheel's own straight spring and damper still have to do."""
        _, G = self.squeezed(np.zeros(len(load)))
        k_own, c_own = spring.copy(), damping.copy()
        for gi, g in enumerate(self.groups):
            mine = [k for k, p in enumerate(self.pushers) if p.group == gi]
            soft = [k for k in mine if self.pushers[k].spring]
            slow = [k for k in mine if self.pushers[k].shock] or soft
            a = g.wheels
            if not mine:
                if g.spec.stiffness > 0 and g.kind != "fixed":
                    k_own[a] = g.spec.stiffness
                c_own[a] = 2.0 * g.spec.damping * np.sqrt(k_own[a] * mass[a])
                continue
            for some, what in ((soft, "k"), (slow, "c")):
                lever = np.array([abs(G[k, a].sum()) for k in some])
                if some and lever.min() < 0.05:
                    bad = self.pushers[some[int(np.argmin(lever))]].part
                    raise VehicleError(f"{bad} hardly gets shorter as its wheel goes up: its ends are in the wrong place (set Points)")
                want = float((spring if what == "k" else 2.0 * g.spec.damping * np.sqrt(spring * mass))[a].sum())
                for k, l in zip(some, lever, strict=True):
                    setattr(self.pushers[k], what, want / (len(some) * l * l))
            if soft:
                if g.spec.stiffness > 0 and g.kind != "pivot axle":
                    for k in soft:
                        self.pushers[k].k = g.spec.stiffness
                k_own[a] = 0.0
            c_own[a] = 0.0
        soft = [k for k, p in enumerate(self.pushers) if p.spring]
        if soft:
            first = np.linalg.lstsq(G[soft].T, np.where(k_own == 0.0, load, 0.0), rcond=None)[0]
            for k, f in zip(soft, first, strict=True):
                self.pushers[k].before = max(float(f), 0.0)
        self.k, self.c, self.before = (np.array([getattr(p, x) for p in self.pushers]) for x in ("k", "c", "before"))
        self.rest = load - G.T @ self.before  # N the arms' own mounts take up
        self.k_own, self.c_own = k_own, c_own

    def stiffest(self) -> np.ndarray:
        """N/m at each wheel, at most, from its springs."""
        G = np.abs(self.squeezed(np.zeros(len(self.hub)))[1])
        return self.k_own + (self.k[:, None] * G * G.sum(1, keepdims=True)).sum(0)

    def push(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N each wheel is pushed down by its springs, how strongly speeds are slowed (n, n) N s/m)."""
        s, G = self.squeezed(u)
        return self.rest + self.k_own * u + (self.before + self.k * s) @ G, np.diag(self.c_own) + (G.T * self.c) @ G

    def renamed(self, name: dict[str, str]) -> Linkage:
        out = copy(self)
        out.parts = [replace(p, part=name[p.part]) for p in self.parts]
        return out

    # -- drawing --------------------------------------------------------------------------------------------------
    def poses(self, u: np.ndarray, steer: np.ndarray, steered) -> list[dict]:
        """For each group: carrier name -> (R, t). ``steered(i, a)``: wheel i's own turn for the steering angle ``a``, about its middle."""
        out = []
        for g in self.groups:
            i = g.wheels[0]
            if g.way is None:
                got = {}
            elif isinstance(g.way, Beam):
                got = {"axle": g.way.pose(u)}
            else:
                got = dict(g.way.pose(float(u[i])))
            if g.kind == "fork":  # it steers as a whole
                S = _about(steered(i, float(steer[i])), self.hub[i])
                got = {k: (R @ S[0], R @ S[1] + t) for k, (R, t) in got.items()}
                got["head"] = S
            for w in g.wheels:  # what turns with a wheel as it steers
                R, t = got.get("axle" if isinstance(g.way, Beam) else "upright", STILL)
                S = _about(steered(w, float(steer[w])), self.hub[w]) if g.kind != "fork" else STILL
                got[f"knuckle{w}"] = (R @ S[0], R @ S[1] + t)
            out.append(got)
        return out

    def drawn(self, u: np.ndarray, steer: np.ndarray, steered) -> dict[str, dict]:
        """part -> how it stands: {"move": (R, t)} and, for one that gives, {"stretch": (its upper end, the way down it, factor)} or {"bend":
        (middle, along, half its length, how far its middle has gone up)}, both as it was modelled, before the move."""
        poses = self.poses(u, steer, steered)
        out: dict[str, dict] = {}
        for p in self.parts:
            pose = poses[p.group]
            if p.how == "ride":
                out[p.part] = {"move": pose.get(p.on, STILL)}
                continue
            assert p.top is not None and p.low is not None
            up = pose.get("head", STILL)
            a, b = _at(up, p.top), _at(pose.get(p.on, STILL), p.low)
            if p.far is not None:  # from wheel to wheel: held in its middle, as its ends come nearer or part by a hair
                a = _at(poses[p.far[0]].get(p.far[1], STILL), p.top)
                R = min_rot(p.low - p.top, b - a)
                out[p.part] = {"move": (R, 0.5 * (a + b) - R @ (0.5 * (p.top + p.low)))}
                continue
            if p.how == "bend":
                way = p.low - p.top
                half = 0.5 * float(np.linalg.norm(way))
                out[p.part] = {"move": STILL, "bend": (0.5 * (p.top + p.low), 0.5 * way / half, half, float((_at(pose.get(p.on, STILL), 0.5 * (p.top + p.low)) - 0.5 * (p.top + p.low))[2]))}
                continue
            R = min_rot(up[0] @ (p.low - p.top), b - a) @ up[0]
            if p.how == "rod":
                out[p.part] = {"move": (R, b - R @ p.low)}
                continue
            out[p.part] = {"move": (R, a - R @ p.top)}
            if p.how == "stretch":
                far, now = float(np.linalg.norm(p.low - p.top)), float(np.linalg.norm(b - a))
                way = (p.low - p.top) / max(far, 1e-9)
                long = far - sum(p.seat)
                out[p.part]["stretch"] = (p.top + p.seat[0] * way, way, max(long + now - far, 0.05 * long) / max(long, 1e-9))
        return out
