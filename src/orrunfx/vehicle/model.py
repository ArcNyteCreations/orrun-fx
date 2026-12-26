# SPDX-License-Identifier: GPL-3.0-or-later
"""What a vehicle is, as numbers: wheels, body, springs, tires, motor and hitch, with every "0: worked out" filled in."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .linkage import Linkage

G = 9.81
AUTO_DENSITY = 200.0  # kg per m3 of the filled shape: a car's or a cart's mass over its outline
WHEEL_SHARE = 0.04  # a wheel's mass next to the body's, unless its size says less
SAG = 0.25  # springs left to the app give way by this share of the wheel's radius under the vehicle's weight
STIFF_SAG = 0.002  # the same with the suspension off: the wheels sit fast
HARD_SAG = 0.002  # a hard wheel gives way by this share of its radius: what wood, iron and the ground under them give
FORWARD = ("auto", "+X", "-X", "+Y", "-Y")
WHICH = ("front", "rear", "all", "none", "by wheel")
STEER = ("front", "rear", "all", "none", "drawbar", "by wheel")
DIFFERENTIAL = ("open", "limited slip", "locked")


class VehicleError(ValueError):
    """A vehicle that can't work as it is set; the message says which part and why."""


@dataclass
class Wheel:
    """One wheel. ``part`` is the field part that turns (its whole subtree), ``tire`` the part of it that squashes ("": the
    outermost one). ``steer`` is its share of the steering angle (-1: against it), ``drive`` and ``brake`` its shares. ``hard``: it
    never presses flat; ``sprung``: it has a spring (None: as the vehicle's Wheel Type and Suspension say)."""

    part: str
    tire: str = ""
    steer: float | None = None
    drive: float | None = None
    brake: float | None = None
    hard: bool | None = None
    sprung: bool | None = None
    more: list[str] = field(default_factory=list)  # other parts that turn with it (a hub cap)

    @staticmethod
    def of(d) -> Wheel:
        if isinstance(d, str):
            d = {"part": d}
        if not isinstance(d, dict) or not isinstance(d.get("part"), str) or not d["part"]:
            raise VehicleError('a wheel is {"part": name} (and tire, steer, drive, brake, hard, sprung, more)')
        odd = set(d) - {"part", "tire", "steer", "drive", "brake", "hard", "sprung", "more"}
        if odd:
            raise VehicleError(f"wheel {d['part']}: unknown setting {sorted(odd)[0]!r}")
        for k in ("steer", "drive", "brake"):
            v = d.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not -1 <= v <= 1):
                raise VehicleError(f"wheel {d['part']}: {k} must be a number from -1 to 1")
        for k in ("hard", "sprung"):
            if d.get(k) is not None and not isinstance(d[k], bool):
                raise VehicleError(f"wheel {d['part']}: {k} must be true or false")
        more = d.get("more") or []
        if not isinstance(more, list) or not all(isinstance(x, str) for x in more):
            raise VehicleError(f"wheel {d['part']}: more must list part names")
        return Wheel(d["part"], str(d.get("tire") or ""), d.get("steer"), d.get("drive"), d.get("brake"),
                     d.get("hard"), d.get("sprung"), list(more))

    def to_dict(self) -> dict:
        d = {"part": self.part, "tire": self.tire, "steer": self.steer, "drive": self.drive, "brake": self.brake,
             "hard": self.hard, "sprung": self.sprung, "more": self.more}
        return {k: v for k, v in d.items() if v not in ("", None, [])}


def wheels_of(text) -> list[Wheel]:
    """The wheels in a Vehicle node's text ([]: find them)."""
    try:
        got = json.loads(text) if isinstance(text, str) and text.strip() else (text or [])
    except ValueError as e:
        raise VehicleError(f"the wheels are not valid JSON: {e}") from None
    if not isinstance(got, list):
        raise VehicleError("wheels must be a list")
    out = [Wheel.of(d) for d in got]
    seen: set[str] = set()
    for w in out:
        for p in (w.part, *w.more):
            if p in seen:
                raise VehicleError(f"{p} is named as a wheel twice")
            seen.add(p)
    return out


@dataclass
class Shape:
    """What the field says about a vehicle at rest (parts.measure): all in the vehicle's own frame, from the field's origin."""

    frame: np.ndarray  # (3, 3): columns are forward, left and up in the field
    hub: np.ndarray  # (n, 3) wheel middles
    radius: np.ndarray  # (n,)
    width: np.ndarray  # (n,)
    rim: np.ndarray  # (n,) radius below which a tire can't be squashed
    volume: float  # m3 of the body, filled
    com: np.ndarray
    inertia: np.ndarray  # (3, 3) of 1 kg spread as the body is, about ``com``
    hull: np.ndarray  # (p, 3) points of the body that can touch the ground
    lo: np.ndarray  # the body's box
    hi: np.ndarray


@dataclass
class Vehicle:
    """A vehicle ready to move. Arrays have one entry per wheel; places are from the middle of mass, in its own frame."""

    name: str
    shape: Shape
    wheels: list[Wheel]
    mass: float  # body, without the wheels
    com: np.ndarray  # in the field's origin, vehicle frame
    inertia: np.ndarray
    hub: np.ndarray
    radius: np.ndarray
    width: np.ndarray
    wheel_mass: np.ndarray
    spin_inertia: np.ndarray
    load: np.ndarray  # N on each wheel standing still
    spring: np.ndarray  # N/m
    damper: np.ndarray  # N s/m
    travel: np.ndarray  # m, up and down
    anti_roll: float
    tire_spring: np.ndarray
    tire_damper: np.ndarray
    hard: np.ndarray  # it never presses flat
    sprung: np.ndarray  # it has a spring
    grip: float
    rolling: float
    steer: np.ndarray
    drive: np.ndarray
    brake: np.ndarray
    hand: np.ndarray  # share of the hand brake
    max_steer: float
    ackermann: float
    camber: float
    caster: float
    wobble: float
    differential: str
    pull: float  # m/s2
    braking: float
    top_speed: float  # 0: no limit
    axles: list[list[int]]  # wheels that share an axle
    balance: bool
    drawbar: bool  # its steered wheels turn with a bar to the hitch
    coupling: np.ndarray  # where it is pulled
    pivot: np.ndarray  # where a drawbar turns
    hitch: np.ndarray  # where it pulls what comes behind
    bar: tuple[str, ...] = ()
    hull: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    links: Linkage | None = None  # axles, arms and springs that carry the wheels (None: each straight up on its own spring)

    @property
    def total(self) -> float:
        return float(self.mass + self.wheel_mass.sum())

    @property
    def front(self) -> float:
        return float(self.hub[:, 0].max())

    @property
    def rear(self) -> float:
        return float(self.hub[:, 0].min())

    @property
    def base(self) -> float:
        """Wheelbase; for one axle, the way from it to the hitch."""
        b = self.front - self.rear
        if b > 0.25 * float(self.radius.max()):
            return b
        return max(float(abs(self.coupling[0] - self.hub[:, 0].mean())), float(self.radius.max()))

    @property
    def one_axle(self) -> bool:
        """Its wheels alone don't hold it up along its length."""
        return self.front - self.rear <= 0.25 * float(self.radius.max())

    @property
    def powered(self) -> bool:
        return bool(np.any(self.drive != 0.0)) and self.pull > 0.0

    def fixed_axle(self) -> float:
        """Where along the vehicle the axle sits that it turns about: the middle of the wheels that don't steer."""
        still = np.abs(self.steer) < 1e-9
        return float(self.hub[still, 0].mean()) if still.any() else float(self.hub[:, 0].mean())

    def reach(self) -> float:
        """m from the axle that doesn't steer ahead to the furthest one that does (below 0: it steers behind). 0: nothing steers."""
        turned = np.abs(self.steer) > 1e-9
        if not turned.any():
            return 0.0
        d = self.hub[turned, 0] - self.fixed_axle()
        return float(d[np.argmax(np.abs(d) + 1e-9 * d)])

    def held(self, speed: float) -> float:
        """A wanted speed within its Top Speed."""
        return speed if self.top_speed <= 0 else min(max(speed, -self.top_speed), self.top_speed)

    @cached_property
    def tips(self) -> tuple[float, float]:
        """How many times G it takes, ahead and to its side, to tip it over its wheels."""
        if self.balance:
            return math.inf, math.inf
        high = max(-float((self.hub[:, 2] - self.radius).mean()), 1e-9)
        out = []
        for a, b in ((0, 1), (1, 0)):  # how far its stand reaches from under its balance point
            at = []
            for i in self.hub:
                for j in self.hub:
                    if i[b] >= 0 >= j[b]:
                        t = i[b] / max(i[b] - j[b], 1e-9)
                        at.append(i[a] * (1 - t) + j[a] * t)
            out.append(max(min(max(at, default=0.0), -min(at, default=0.0)), 0.02 * high) / high)
        return out[0], out[1]

    def upright(self, ahead: float, side: float) -> np.ndarray:
        """What it feels of a push (m/s2) when it is led: never so much that it falls over."""
        need = abs(ahead) / (0.8 * self.tips[0] * G) + abs(side) / (0.8 * self.tips[1] * G)
        return np.array([ahead, side]) / max(need, 1.0)

    def steer_angles(self, a: float) -> np.ndarray:
        """Each wheel's angle for a steering angle ``a`` (+ left) of the vehicle as a whole, after Ackermann: the wheels point
        round one middle, by the share the vehicle has of it."""
        out = a * self.steer
        if abs(a) < 1e-6 or self.ackermann <= 0.0:
            return out
        back = self.fixed_axle()
        turned = np.abs(self.steer) > 1e-9
        reach = np.abs(self.hub[turned, 0] - back).max() if turned.any() else 0.0
        if reach < 1e-6:
            return out
        turn = reach / math.tan(a)  # how far to the left the middle of the turn is
        d = self.hub[:, 0] - back
        side = turn - self.hub[:, 1]
        exact = np.arctan2(d * np.sign(side), np.maximum(np.abs(side), 1e-6)) * np.abs(self.steer)
        same = np.sign(exact) == np.sign(out)
        return np.where(turned & same, out + self.ackermann * (exact - out), out)


def _which(kind: str, hub: np.ndarray, own: list) -> np.ndarray:
    """1 for the wheels a choice of front, rear, all or none means; a wheel's own number wins."""
    x = hub[:, 0]
    mid = 0.5 * (x.max() + x.min())
    first, last = x >= mid - 1e-6, x <= mid + 1e-6  # (one axle is both)
    got = {"front": first, "rear": last, "all": np.ones(len(x), bool)}.get(kind, np.zeros(len(x), bool)).astype(float)
    return np.array([got[i] if v is None else float(v) for i, v in enumerate(own)], np.float64)


def axles_of(hub: np.ndarray, radius: np.ndarray) -> list[list[int]]:
    order = np.argsort(-hub[:, 0], kind="stable")
    out: list[list[int]] = []
    for i in order:
        if out and abs(hub[out[-1][0], 0] - hub[i, 0]) < 0.35 * float(radius[i]):
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return out


def standing_loads(hub: np.ndarray, weight: float, extra: list[tuple[np.ndarray, float]], held: np.ndarray | None) -> tuple[np.ndarray, float]:
    """(N on each wheel, N on the coupling it hangs on): the evenest loads that carry ``weight`` at the origin and the
    ``extra`` ones [(place, N), ...]. No wheel pulls down; what can't stand on its wheels alone shares it as it can."""
    at = hub if held is None else np.vstack([hub, held])
    n = len(at)
    A = np.stack([np.ones(n), at[:, 0], at[:, 1]])
    b = np.array([weight, 0.0, 0.0])
    for p, f in extra:
        b += np.array([f, f * p[0], f * p[1]])
    on = np.ones(n, bool)
    f = np.zeros(n)
    for _ in range(n):
        f = np.zeros(n)
        f[on] = np.linalg.lstsq(A[:, on], b, rcond=None)[0]
        low = on & (f < 0)
        if held is not None:
            low[-1] = False  # a hitch can hold the nose down
        if not low.any():
            break
        on &= ~low
    wheels = np.maximum(f[: len(hub)], 0.02 * weight / len(hub))
    return wheels, float(f[-1]) if held is not None else 0.0


def build(name: str, shape: Shape, wheels: list[Wheel], p: dict, pulls: float = 0.0, links: Linkage | None = None) -> Vehicle:
    """The vehicle of ``shape`` with a Vehicle node's settings ``p``. ``pulls``: N the vehicle behind rests on its hitch."""
    n = len(wheels)
    if not n:
        raise VehicleError("it has no wheels: name the parts that are wheels (parts called wheel or tire are found by themselves)")
    R = float(shape.radius.max())
    mass = float(p["mass"]) or AUTO_DENSITY * shape.volume
    if not mass > 0:
        raise VehicleError("its body has no volume to weigh: set Mass")
    com = shape.com + np.asarray(p["center_of_mass"], np.float64)
    hub = shape.hub - com
    vol = math.pi * shape.radius**2 * shape.width
    own = float(p["wheel_mass"])
    wm = np.full(n, own) if own > 0 else np.clip(600.0 * vol, 0.004 * mass, WHEEL_SHARE * mass)
    drawbar = p["steering"] == "drawbar"
    stands = shape.hub[:, 0].max() - shape.hub[:, 0].min() > 0.25 * R
    if not stands:  # a cart's one axle neither steers nor drives by itself (say "all", or by wheel, for one that does)
        p = {**p, **{k: "none" for k in ("steering", "drive") if p[k] in ("front", "rear")}}
    steer = _which("front" if drawbar else p["steering"], shape.hub, [w.steer for w in wheels])
    if p["steering"] == "all":  # the rear ones turn against the front ones
        x = shape.hub[:, 0]
        steer = np.where((x < 0.5 * (x.max() + x.min())) & np.array([w.steer is None for w in wheels]), -steer, steer)
    if p["steering"] == "rear":
        steer = np.where([w.steer is None for w in wheels], -steer, steer)
    drive = _which(p["drive"], shape.hub, [w.drive for w in wheels])
    brake = _which("all", shape.hub, [w.brake for w in wheels])
    hand = _which("rear", shape.hub, [None] * n)

    lo, hi = shape.lo - com, shape.hi - com
    low = float(hub[:, 2].mean())
    front = np.array([float(hi[0]), 0.0, low]) if not np.any(p["coupling"]) else np.asarray(p["coupling"], np.float64) - com
    back = np.array([float(lo[0]), 0.0, low]) if not np.any(p["hitch"]) else np.asarray(p["hitch"], np.float64) - com
    first = hub[:, 0] > hub[:, 0].max() - 0.35 * R
    pivot = np.array([float(hub[first, 0].mean()), 0.0, float(hub[first, 2].mean())])
    if drawbar and front[0] - pivot[0] < 0.2 * R:
        raise VehicleError("its hitch point must be ahead of the front axle for a drawbar: set Pulled at")

    track = float(np.ptp(hub[:, 1]))
    single = track < 0.3 * R
    balance = {"auto": single, "on": True, "off": False}[p["balance"]]
    load, _rest = standing_loads(hub, mass * G, [(back, pulls)] if pulls else [], None if stands else front)
    sprung = np.array([bool(p["suspension"]) if w.sprung is None else w.sprung for w in wheels])
    if links is not None:
        for g in links.groups:
            sprung[g.wheels] = g.kind not in ("fixed", "pivot axle")
    hard = np.array([p["wheel_type"] == "hard" if w.hard is None else w.hard for w in wheels])
    k = load / (np.where(sprung, SAG, STIFF_SAG) * shape.radius)
    k = np.where(sprung, float(p["stiffness"]), k) if p["stiffness"] > 0 else k
    soft = np.where(hard, HARD_SAG, max(float(p["softness"]), 0.004))
    kt = (load + wm * G) / (soft * shape.radius)
    lm = load / G
    damping = np.where(sprung, float(p["damping"]), 0.3)
    travel = np.full(n, float(p["travel"])) if p["travel"] > 0 else 0.4 * shape.radius
    travel = np.where(sprung, travel, 0.02 * shape.radius)
    I = shape.inertia * mass
    d = shape.com - com
    I = I + mass * (d @ d * np.eye(3) - np.outer(d, d))
    spin = 0.7 * wm * shape.radius**2
    I[2, 2] += float((wm * (hub[:, 0] ** 2 + hub[:, 1] ** 2)).sum())
    c = 2.0 * damping * np.sqrt(k * lm)
    caster = math.radians(float(p["caster"]))
    if links is not None:
        links.com = com
        links.load(load, k, c, lm)
        k = np.maximum(links.stiffest(), 1e-9)
        travel = np.where(links.of >= 0, links.travel, travel)
        links.fit(travel)
        from .linkage import Straight

        fork = next((g.way.way for g in links.groups if g.kind == "fork" and isinstance(g.way, Straight) and steer[g.wheels[0]] != 0), None)
        if fork is not None and caster == 0.0:  # it turns about its own line
            caster = math.atan(-float(fork[0]))
    return Vehicle(
        name, shape, wheels, mass, com, I, hub, shape.radius.copy(), shape.width.copy(), wm, spin, load, k,
        c, travel, float(p["anti_roll"]), kt,
        2.0 * 0.5 * (1.0 - float(p["tire_bounce"])) * np.sqrt(kt * wm) + 0.05 * (1.0 - float(p["tire_bounce"])) * np.sqrt(kt * lm), hard, sprung,
        float(p["grip"]), float(p["rolling_resistance"]), steer, drive, brake, hand, math.radians(float(p["max_steering"])),
        float(p["ackermann"]), math.radians(float(p["camber"])), caster, float(p["wobble"]),
        p["differential"], float(p["pull"]), float(p["braking"]), float(p["top_speed"]), axles_of(hub, shape.radius), balance,
        drawbar, front, pivot, back, tuple(x.strip() for x in str(p["drawbar_parts"]).split(",") if x.strip()),
        shape.hull - com, links)  # fmt: skip


def coupling_load(v: Vehicle) -> float:
    """N a vehicle without wheels enough to stand rests on what pulls it (below 0: it lifts there)."""
    if not v.one_axle:
        return 0.0
    return standing_loads(v.hub, v.mass * G, [], v.coupling)[1]
