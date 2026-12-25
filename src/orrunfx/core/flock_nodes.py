# SPDX-License-Identifier: GPL-3.0-or-later
"""Particles that move as a flock (docs/EFFECTS.md "Flocks", docs/plans/flocking.md): Flock (Boids) and Boids Fight.

Every rule says which velocity it wants for each boid and how urgent that is (0: nothing to say). The rules are averaged by their
strengths, or the first that matters is taken, or a random one. Speed, acceleration and turning limits come after that, and last
a check that nothing passes through a surface. The node changes ``v`` only; Step Particles moves the boids.

Attributes: ``heading`` and ``up`` (how each one is turned; Copies on Points reads them), ``flock_state`` (AIR, LAND, CLIMB,
FALL), ``flock_path`` and ``flock_curve`` (how far along which path), ``flock_v`` (the velocity it left with, to feel what pushed
it since). Read when there: ``id``, ``pscale``, ``team``, ``fight``."""

from __future__ import annotations

import math
import re

import numpy as np

from . import particle_nodes as PN
from . import path_nodes as C
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec

AIR, LAND, CLIMB, FALL = 0, 1, 2, 3
G = 9.81
RULES = ("avoid", "collision", "separate", "fight", "leader", "path", "goal", "match", "together", "speed")
URGENT = 9.0  # how much more than its strength a rule counts when it is a matter of now or never
FEELERS = 32  # directions tried round something in the way
SAMPLES = 2048  # places along each path
UP = np.array([0.0, 0.0, 1.0])


def _len(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a * a).sum(-1))


def _unit(a: np.ndarray, other=None) -> np.ndarray:
    """``a`` at length 1; rows of no length become ``other`` (or stay 0)."""
    n = _len(a)[..., None]
    return np.where(n > 1e-9, a / np.maximum(n, 1e-9), 0.0 if other is None else other)


def _limit(a: np.ndarray, most) -> np.ndarray:
    n = _len(a)[:, None]
    return a * np.minimum(1.0, np.reshape(most, (-1, 1)) / np.maximum(n, 1e-12))


def _side(d: np.ndarray, spin: np.ndarray) -> np.ndarray:
    """A direction across ``d``, turned about it by ``spin`` (radians)."""
    a = _unit(np.cross(d, np.where(np.abs(d[:, 2:]) < 0.9, UP, np.array([1.0, 0.0, 0.0]))))
    return a * np.cos(spin)[:, None] + np.cross(d, a) * np.sin(spin)[:, None]


def _own(ids: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """A random number 0 to 1 that belongs to each id, whatever else is there."""
    x = ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64((seed * 1_000_003 + salt * 7919 + 1) % (1 << 63))
    for shift, by in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        x = (x ^ (x >> np.uint64(shift))) * np.uint64(by)
    return ((x ^ (x >> np.uint64(31))) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _read(g: Geometry, name: str, m: np.ndarray, size: int, default):
    """A point attribute of the boids, or ``default`` where the points have none."""
    n = int(m.sum())
    if not g.has_attrib("point", name):
        return np.array(np.broadcast_to(np.asarray(default, float), (n, size) if size > 1 else (n,)))
    a = np.asarray(g.read("point", name))
    if a.dtype == object or a.shape != ((len(m), size) if size > 1 else (len(m),)):
        raise GeometryError(f"{name} must be {'a 3-vector' if size == 3 else 'one number'} on each point; it is {a.shape}")
    return np.array(a[m], float)


def _write(g: Geometry, name: str, m: np.ndarray, a: np.ndarray, whole: bool = False) -> None:
    kind = np.int64 if whole else np.float64
    old = np.array(g.read("point", name), dtype=kind) if g.has_attrib("point", name) else np.zeros((len(m), *a.shape[1:]), kind)
    old[m] = a
    g.set_attrib("point", name, old, **({"type": "int"} if whole else {}))


class Things:
    """What the boids go round, stand on or head for: the shapes wired in, and the flat ground."""

    def __init__(self, shape: Geometry | None, ground: float | None = None):
        from .lookup import Surface

        s = Surface(shape) if shape is not None and shape.count("prim") else None
        self.s = s if s is not None and s.q is not None else None
        self.ground = ground
        self.P = np.asarray(shape.P, float) if shape is not None and shape.count("point") else None
        self.solid = self.s is not None or ground is not None

    def ray(self, p: np.ndarray, d: np.ndarray, reach: np.ndarray, sure: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(how far to the first hit, inf for none; the surface's normal there, toward where the ray came from). A ray can slip through
        right on the edge between two faces: ``sure`` sends those that hit nothing again, a hair to the side."""
        t, nrm = np.full(len(p), np.inf), np.zeros((len(p), 3))
        if self.s is not None and len(p):
            far, tri = (np.array(a) for a in self.s.ray(p, d, reach)[:2])
            miss = np.flatnonzero(tri < 0) if sure else np.zeros(0, int)
            if len(miss):
                a = _side(d[miss], np.full(len(miss), 0.7548))
                far[miss], tri[miss] = self.s.ray(p[miss] + 2e-4 * a, d[miss], reach[miss])[:2]
            hit = tri >= 0
            if hit.any():
                t[hit], nrm[hit] = far[hit], self.s.normal(tri[hit])
                nrm[hit] *= np.where((nrm[hit] * d[hit]).sum(1) > 0, -1.0, 1.0)[:, None]
        if self.ground is not None:
            down = d[:, 2] < -1e-9
            tg = np.where(down, (p[:, 2] - self.ground) / np.where(down, -d[:, 2], 1.0), np.inf)
            take = (tg >= 0) & (tg <= reach) & (tg < t)
            t, nrm = np.where(take, tg, t), np.where(take[:, None], UP, nrm)
        return t, nrm

    def near(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the nearest place on them, how far it is)."""
        at, d = np.zeros((len(p), 3)), np.full(len(p), np.inf)
        if self.s is not None and len(p):
            at = np.asarray(self.s.nearest(p)[0], float)
            d = _len(at - p)
        elif self.P is not None and self.ground is None:
            from scipy.spatial import KDTree

            d, i = KDTree(self.P).query(p, workers=-1)
            at = self.P[i]
        if self.ground is not None:
            dg = np.abs(p[:, 2] - self.ground)
            low = np.column_stack([p[:, :2], np.full(len(p), self.ground)])
            at, d = np.where((dg < d)[:, None], low, at), np.minimum(d, dg)
        return at, d


def _moving(g: Geometry, ctx, name: str, thing: Geometry | None) -> np.ndarray:
    """How fast something wired in moves as a whole: its own ``v``, else worked out from where it was. (Inside a zone what comes from
    outside changes once a frame, whatever the steps.)"""
    if thing is None or not thing.count("point"):
        return np.zeros(3)
    if thing.has_attrib("point", "v"):
        return np.asarray(thing.read("point", "v"), float).reshape(-1, 3).mean(0)
    key, now, t = re.sub(r"\W", "_", f"flock_{ctx.node_id}_{name}"), np.asarray(thing.P, float).mean(0), float(ctx.time)
    v, since = np.zeros(3), t
    if f"{key}_at" in g.attribs["detail"]:
        at, was, last = (np.asarray(g.read("detail", f"{key}_{k}"), float).reshape(-1) for k in ("at", "v", "time"))
        if np.abs(now - at).max() > 1e-9:
            v = (now - at) * ctx.fps
        elif t - last[0] < 1.5 / ctx.fps:
            v, since = was, float(last[0])
    for k, a in (("at", [now]), ("v", [v]), ("time", [since])):
        g.set_attrib("detail", f"{key}_{k}", np.asarray(a, float))
    return v


def _num(label, lo, hi, soft, step=0.05, unit="", decimals=2, help=""):  # noqa: A002
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, decimals, help=help)


def _strength(label: str, help: str) -> ParamSpec:  # noqa: A002
    return _num(label, 0.0, 1e4, (0.0, 5.0), help=help + " (0: off)")


def _yes(label: str, help: str) -> ParamSpec:  # noqa: A002
    return ParamSpec(label, toggle=True, help=help)


def _names(label: str, help: str) -> ParamSpec:  # noqa: A002
    return ParamSpec(label, text=True, max_len=256, help=help)


_SETTINGS: dict[str, tuple[ParamSpec, object]] = {
    # the rules
    "separate": (_strength("Separate", "Keep out of each other's personal space"), 1.5),
    "match": (_strength("Match direction", "Fly the way the neighbours fly"), 1.0),
    "together": (_strength("Stay together", "Head for the middle of the flock round it"), 0.5),
    "path": (_strength("Follow path", "Go along the curve wired into path, the way it is drawn"), 1.5),
    "path_width": (_num("Path width", 0.0, 1e5, (0.0, 20.0), 0.1, "m", help="How far from the path they may stray before they turn back to it"), 1.0),
    "goal": (_strength("Goal", "Head for what is wired into goal"), 1.0),
    "goal_predict": (_yes("Predict goal", "Head for where the goal will be, not where it is"), False),
    "avoid": (_strength("Avoid", "Flee from what is wired into avoid"), 2.0),
    "avoid_predict": (_yes("Predict danger", "Flee from where the danger will be, not where it is"), False),
    "fear_distance": (_num("Fear distance", 0.001, 1e5, (0.1, 20.0), 0.1, "m", help="The danger is 1 at the thing itself and 0 this far from it"), 3.0),
    "fear": (_num("Fear Factor", 0.0, 1.0, (0.0, 1.0), help="They flee when the danger is above this: 0 at once, 0.9 only just before it"), 0.0),
    "collision": (_strength("Avoid Collision", "Steer round what is in the way"), 2.0),
    "avoid_boids": (_yes("Boids", "Avoid Collision looks out for other boids"), True),
    "avoid_things": (_yes("Deflectors", "The shapes wired into collider and the ground stop them, and Avoid Collision steers round them; off, they fly through"), True),
    "look_ahead": (_num("Look Ahead", 0.0, 100.0, (0.0, 5.0), 0.1, "s", help="How long before a hit they start to turn"), 1.0),
    "leader": (_strength("Follow Leader", "Follow what is wired into leader, or else the first of the boids"), 0.0),
    "leader_distance": (_num("Leader distance", 0.0, 1e5, (0.0, 10.0), 0.1, "m", help="How far behind the leader they follow"), 1.0),
    "leader_line": (_yes("Line", "Each follows the one before it"), False),
    "leader_queue": (ParamSpec("Queue Size", "", 0, 1_000_000, 0, 100, 1, 0, integer=True,
                               help="How many boids follow one leader; then the next is a leader (0: one leader for all). With a leader wired in it counts with Line only: a line for each queue"), 0),
    "average": (_strength("Average Speed", "Keep to a speed of their own and wander"), 0.5),
    "speed": (_num("Speed", 0.0, 1.0, (0.0, 1.0), help="The speed they like, as a share of the maximum speed"), 0.6),
    "wander": (_num("Wander", 0.0, 1.0, (0.0, 1.0), help="How much each strays from its direction"), 0.2),
    "level": (_num("Level", 0.0, 1.0, (0.0, 1.0), help="How much they prefer to fly level"), 0.2),
    "fight": (_strength("Fight", "Attack or flee, where a Boids Fight node comes before this one"), 3.0),
    # what each one sees
    "neighbours": (ParamSpec("Neighbours", "", 1, 64, 1, 20, 1, 0, integer=True, help="How many of the nearest it matches direction with and keeps apart from; starlings watch six or seven"), 7),
    "sight": (_num("Sight", 0.001, 1e5, (0.1, 20.0), 0.1, "m", help="How far it sees others: groups nearer than this join up"), 5.0),
    "view": (_num("View angle", 0.0, 360.0, (0.0, 360.0), 5.0, "°", 0, help="How far round it sees those it matches direction with; Stay together goes by all within Sight"), 300.0),
    # in the air
    "use_flight": (_yes("Allow Flight", "They can move in the air"), True),
    "use_land": (_yes("Allow Land", "They can move on the ground and on the shapes wired into collider"), False),
    "use_climb": (_yes("Allow Climbing", "They can climb the goal, or crawl all over it"), False),
    "air_speed_max": (_num("Max Air Speed", 0.001, 1e5, (0.1, 20.0), 0.1, "m/s", help="Maximum speed in the air"), 5.0),
    "air_speed_min": (_num("Min Air Speed", 0.0, 1.0, (0.0, 1.0), help="As a share of the maximum speed; 0 lets them hover"), 0.3),
    "air_acc_max": (_num("Max Air Acceleration", 0.0, 1000.0, (0.0, 5.0), help="1 reaches the maximum speed from rest in a second"), 2.0),
    "air_ave_max": (_num("Max Air Angular Velocity", 0.0, 1000.0, (0.0, 5.0), help="How fast they can turn: 1 is half a turn a second"), 1.0),
    "air_personal_space": (_num("Air Personal Space", 0.0, 1e5, (0.0, 5.0), 0.01, "m", 3, help="How far apart they want to be in the air"), 0.5),
    "land_smooth": (_num("Landing Smoothness", 0.0, 10.0, (0.0, 10.0), 0.1, help="How softly they come down"), 3.0),
    # on land
    "land_speed_max": (_num("Max Land Speed", 0.001, 1e5, (0.1, 20.0), 0.1, "m/s", help="Maximum speed on land"), 2.0),
    "land_jump_speed": (_num("Jump Speed", 0.0, 1000.0, (0.0, 10.0), 0.1, "m/s", help="How fast they leave the ground to reach a goal above them (0: they don't jump)"), 0.0),
    "land_acc_max": (_num("Max Land Acceleration", 0.0, 1000.0, (0.0, 5.0), help="1 reaches the maximum speed from rest in a second"), 2.0),
    "land_ave_max": (_num("Max Land Angular Velocity", 0.0, 1000.0, (0.0, 5.0), help="How fast they can turn: 1 is half a turn a second"), 1.0),
    "land_personal_space": (_num("Land Personal Space", 0.0, 1e5, (0.0, 5.0), 0.01, "m", 3, help="How far apart they want to be on land"), 0.5),
    "land_stick_force": (_num("Land Stick Force", 0.0, 1e5, (0.0, 50.0), 0.1, "m/s²", help="A push has to be this strong to move one that stands on land"), 0.0),
    "ground": (_yes("Ground", "The flat ground counts as something to stand on and not to fly through"), True),
    "ground_height": (_num("Ground height", -1e5, 1e5, (-5.0, 5.0), 0.01, "m", 3, help="Where the flat ground is (z)"), 0.0),
    # how they are turned
    "bank": (_num("Banking", 0.0, 2.0, (0.0, 2.0), help="How much they lean into turns; 1 is what a real bird needs"), 1.0),
    "pitch": (_num("Pitch", 0.0, 2.0, (0.0, 2.0), help="How much they tip up and down with their flight"), 1.0),
    "height": (_num("Height", 0.0, 100.0, (0.0, 2.0), help="How high their middle is over the land, in times their size"), 1.0),
    # how the rules go together
    "evaluation": (ParamSpec("Rule Evaluation", choices=("average", "fuzzy", "random"),
                             help="average: all rules by their strength; fuzzy: the first in Rule order that wants a change; random: each boid has a rule of its own"), "average"),
    "fuzziness": (_num("Rule Fuzziness", 0.0, 1.0, (0.0, 1.0), help="For fuzzy: how large a change has to be, as a share of the speed"), 0.5),
    "order": (_names("Rule order", "For fuzzy, the most important first: " + ", ".join(RULES) + ". What is left out comes last"), " ".join(RULES)),
    "only_air": (_names("Only in the air", "Rules that hold only while flying, by the names in Rule order"), ""),
    "only_land": (_names("Only on land", "Rules that hold only on land, by the names in Rule order"), ""),
    "seed": (ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another way to wander"), 0),
    "group": (PN._GROUP, ""),
}  # fmt: skip


def _rule_names(ctx, text: str) -> list[str]:
    names = text.replace(",", " ").split()
    for k in names:
        if k not in RULES:
            raise GraphError(f"node {ctx.node_id!r}: there is no rule {k!r}; the rules are {', '.join(RULES)}")
    return list(dict.fromkeys(names))


class Flock:
    """One step of one flock."""

    def __init__(self, g: Geometry, m: np.ndarray, inputs, ctx, p):
        self.p, self.ctx, self.dt = p, ctx, float(ctx.step)
        self.inputs = {k: v if v is not None and v.count("point") else None for k, v in inputs.items() if k != "geometry"}
        self.P = np.asarray(g.P, float)[m]
        self.n = n = len(self.P)
        self.v = PN._velocity(g)[m]
        ids = np.flatnonzero(m) if not g.has_attrib("point", "id") else np.asarray(g.read("point", "id"))[m]
        self.ids = np.asarray(ids, np.int64)
        self.team = _read(g, "team", m, 1, 0.0)
        self.tall = np.abs(_read(g, "pscale", m, 1, 0.05)) * float(p["height"])  # its middle over the land
        self.fight = _read(g, "fight", m, 3, 0.0) if g.has_attrib("point", "fight") else None
        self.things = Things(self.inputs["collider"], float(p["ground_height"]) if p["ground"] else None)
        self.goal = Things(self.inputs["goal"])
        new = not g.has_attrib("point", "heading")
        spin = 2 * np.pi * _own(self.ids, p["seed"], 1)
        any_way = np.column_stack([np.cos(spin), np.sin(spin), np.zeros(n)])
        self.nose = _unit(_read(g, "heading", m, 3, 0.0), _unit(self.v, any_way))  # as it is turned; Pitch is in this
        self.up = _unit(_read(g, "up", m, 3, UP), UP) if not new else np.broadcast_to(UP, (n, 3)).copy()
        # new ones start in the air when they can fly, else they fall until there is land under them (0 is both)
        self.nrm = self.up.copy()  # the land under each
        self.state = _read(g, "flock_state", m, 1, AIR).astype(int)
        if not p["use_flight"]:
            self.state[self.state == AIR] = FALL
        elif not (p["use_land"] or p["use_climb"]):
            self.state[:] = AIR
        self.felt = self.v - _read(g, "flock_v", m, 3, 0.0) if g.has_attrib("point", "flock_v") else np.zeros((n, 3))
        # a push too weak to move what stands on land leaves no trace
        weak = (self.state == LAND) & (_len(self.felt) < float(p["land_stick_force"]) * self.dt)
        self.v = np.where(weak[:, None], self.v - self.felt, self.v)
        self.felt[weak] = 0.0
        self.on_land()
        self.heading = np.where((_len(self.v) > 1e-6 * self.most)[:, None], _unit(self.v), self.nose)  # the way it goes

    def on_land(self) -> None:
        """The limits for where each boid is now."""
        p, land = self.p, self.state > 0
        self.land = land
        self.most = np.where(land, float(p["land_speed_max"]), float(p["air_speed_max"]))
        self.acc = self.most * np.where(land, float(p["land_acc_max"]), float(p["air_acc_max"]))
        self.turn = math.pi * np.where(land, float(p["land_ave_max"]), float(p["air_ave_max"]))
        self.space = np.where(land, float(p["land_personal_space"]), float(p["air_personal_space"]))
        self.easy = self.most * float(p["speed"])  # the speed they like

    # -- the rules: each gives (the velocity wanted, how urgent) ---------------------------------------------
    def look_round(self) -> None:
        """Who is near: ``near`` (n, k) numbers, ``far`` their distances, ``seen`` those of the same team it watches."""
        from scipy.spatial import KDTree

        p, n = self.p, self.n
        teams = len(np.unique(self.team)) > 1
        k = min(n, (int(p["neighbours"]) + 1) * (2 if teams else 1))
        reach = max(float(p["sight"]), float(self.space.max(initial=0.0)))
        d, i = KDTree(self.P).query(self.P, k=k, distance_upper_bound=reach * (1 + 1e-9) + 1e-12, workers=-1)
        d, i = d.reshape(n, k), i.reshape(n, k)
        here = np.isfinite(d) & (i != np.arange(n)[:, None])
        self.near, self.far = np.where(here, i, 0), np.where(here, d, np.inf)
        self.to = self.P[self.near] - self.P[:, None]
        # two in the same place part along a line that both work out the same way
        a, b = np.minimum(self.ids[:, None], self.ids[self.near]), np.maximum(self.ids[:, None], self.ids[self.near])
        spin = 2 * np.pi * _own((a * 1_000_003 + b).ravel(), 0, 2).reshape(a.shape)
        line = np.stack([np.cos(spin), np.sin(spin), np.zeros_like(spin)], -1) * np.where(self.ids[:, None] <= self.ids[self.near], 1.0, -1.0)[..., None]
        self.toward = np.where((self.far > 1e-9)[..., None], self.to / np.maximum(np.where(here, d, 1.0), 1e-9)[..., None], line)
        cos = math.cos(math.radians(float(p["view"]) / 2))
        ahead = (self.toward * self.heading[:, None]).sum(-1) >= cos - 1e-9
        self.seen = here & ahead & (self.far <= float(p["sight"])) & (self.team[self.near] == self.team[:, None])
        self.seen &= np.cumsum(self.seen, axis=1) <= int(p["neighbours"])
        self.count = self.seen.sum(1)

    def _mean(self, a: np.ndarray) -> np.ndarray:
        return (a * self.seen[..., None]).sum(1) / np.maximum(self.count, 1)[:, None]

    def rule_separate(self):
        close = np.clip(1.0 - self.far / np.maximum(self.space, 1e-9)[:, None], 0.0, 1.0)
        push = -(self.toward * close[..., None]).sum(1)
        amount = close.max(1, initial=0.0)
        return self.v + _unit(push) * (self.most * amount)[:, None], amount * (1 + 3 * amount) * (_len(push) > 1e-9)

    def rule_match(self):
        return self._mean(self.v[self.near]), (self.count > 0) * 1.0

    def rule_together(self):
        """Toward the middle of all it can see, not only of the nearest: with those alone a flock breaks up into small ones. Boids are
        added up on a grid as wide as they see and read back smoothly, so it costs the same in a dense flock."""
        h = float(self.p["sight"])
        cell = np.floor(self.P / h)
        f = self.P / h - cell
        teams = np.unique(self.team, return_inverse=True)[1].reshape(-1)
        corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        w = np.prod(np.where(corner[None] == 1, f[:, None], 1.0 - f[:, None]), axis=-1)  # (n, 8)
        at = np.concatenate([(cell[:, None] + corner[None]), np.broadcast_to(teams[:, None, None], (self.n, 8, 1))], -1).reshape(-1, 4)
        key = np.unique(at.astype(np.int64), axis=0, return_inverse=True)[1].reshape(self.n, 8)
        o = self.P.mean(0)
        mass = np.bincount(key.ravel(), w.ravel())
        sums = np.stack([np.bincount(key.ravel(), (w * (self.P - o)[:, k : k + 1]).ravel()) for k in range(3)], -1)
        own = (w * w).sum(1)  # without itself
        m = (w * mass[key]).sum(1) - own
        middle = ((w[..., None] * sums[key]).sum(1) - own[:, None] * (self.P - o)) / np.maximum(m, 1e-12)[:, None] + o - self.P
        some = m > 1e-9
        return self.v + _limit(np.where(some[:, None], middle, 0.0), self.most), some * 1.0

    def rule_speed(self):
        p, t = self.p, float(self.ctx.time)
        d = self.heading.copy()
        # each has slow swings of its own, so it strays without shaking
        swing = np.zeros((self.n, 3))
        for k in range(3):
            for j in range(3):
                u = _own(self.ids, p["seed"], 10 + 7 * k + j)
                swing[:, k] += np.sin(2 * np.pi * ((0.13 + 0.45 * _own(self.ids, p["seed"], 40 + 7 * k + j)) * t + u)) / 1.5
        d = d + float(p["wander"]) * 1.5 * swing
        d[:, 2] *= 1.0 - float(p["level"])
        return _unit(d, self.heading) * self.easy[:, None], np.ones(self.n)

    def rule_path(self, g: Geometry, m: np.ndarray):
        curve = self.inputs["path"]
        if curve is None:
            return None
        if not curve.count("prim"):
            raise GraphError(f"node {self.ctx.node_id!r}: path needs a curve (Curve Shape, Line, or a shape's edges)")
        from scipy.spatial import KDTree

        c, idx, at = C._curves(self.ctx, {"path": curve}, "path")
        length = C._along(np.asarray(c.P)[idx], at)[1]
        N, K = len(length), max(16, min(SAMPLES, 400_000 // len(length)))
        pts = C._sample(c, idx, at, np.repeat(np.arange(N), K), np.repeat(length, K) * np.tile(np.linspace(0, 1, K), N))
        Q, tan = pts["P"].reshape(N, K, 3), pts["tangent"].reshape(N, K, 3)
        closed = _len(Q[:, 0] - Q[:, -1]) < 1e-6 * np.maximum(length, 1e-9)
        ds = np.maximum(length / (K - 1), 1e-9)
        which = _read(g, "flock_curve", m, 1, -1.0).astype(int) - 1  # kept as number + 1: 0 is none yet
        at_ = _read(g, "flock_path", m, 1, 0.0) * (K - 1)
        new = (which < 0) | (which >= N)
        if new.any():
            i = KDTree(Q.reshape(-1, 3)).query(self.P[new], workers=-1)[1]
            which[new], at_[new] = i // K, i % K
        # look only near where it was, so that where a path crosses itself nobody changes over
        step = np.maximum(3.0 * self.most * self.dt, 0.25 * float(self.p["path_width"]) + 1e-6) / ds[which]
        near = np.rint(at_[:, None] + step[:, None] * np.linspace(-1, 1, 41)).astype(int)
        loop = closed[which][:, None]
        near = np.where(loop, near % (K - 1), np.clip(near, 0, K - 1))
        best = np.argmin(((Q[which[:, None], near] - self.P[:, None]) ** 2).sum(-1), axis=1)
        k = near[np.arange(self.n), best]
        self.keep = {"flock_curve": which + 1, "flock_path": k / (K - 1)}
        # head for a place a little further on
        on = k + np.rint(np.minimum(0.5 * self.easy, 0.1 * length[which]) / ds[which]).astype(int)
        on = np.where(closed[which], on % (K - 1), np.minimum(on, K - 1))
        back = Q[which, k] - self.P
        far = _len(back)
        width = float(self.p["path_width"])
        off = np.clip((far - 0.7 * width) / max(0.6 * width, 1e-3), 0.0, 1.0)[:, None]
        d = tan[which, on] * (1.0 - 0.7 * off) + _unit(back) * off
        return _unit(d) * self.easy[:, None], 1.0 + 2.0 * off[:, 0]

    def _target(self, thing: Things, v: np.ndarray, predict: bool) -> tuple[np.ndarray, np.ndarray]:
        at, far = thing.near(self.P)
        if predict and v.any():
            t = np.minimum(far / np.maximum(self.easy, 1e-6), 5.0)
            at = at + v * t[:, None]
        return at, _len(at - self.P)

    def rule_goal(self, g: Geometry):
        if self.inputs["goal"] is None:
            return None
        self.aim, far = self._target(self.goal, _moving(g, self.ctx, "goal", self.inputs["goal"]), self.p["goal_predict"])
        near = np.clip(far / np.maximum(self.space, 1e-6), 0.0, 1.0)  # once there, they mill round it
        return _unit(self.aim - self.P) * self.easy[:, None], near

    def rule_avoid(self, g: Geometry):
        if self.inputs["avoid"] is None:
            return None
        at, far = self._target(Things(self.inputs["avoid"]), _moving(g, self.ctx, "avoid", self.inputs["avoid"]), self.p["avoid_predict"])
        danger = np.clip(1.0 - far / float(self.p["fear_distance"]), 0.0, 1.0)
        self.afraid = danger > float(self.p["fear"])
        away = _unit(self.P - at, self.heading)
        # straight away, but not back through the flock: what is left of its own way counts too
        return _unit(away + 0.3 * self.heading, away) * self.most[:, None], np.where(self.afraid, 1.0 + URGENT * danger, 0.0)

    def rule_leader(self, g: Geometry):
        p, n = self.p, self.n
        apart = float(p["leader_distance"])
        order = np.argsort(self.ids, kind="stable")
        place = np.empty(n, int)
        place[order] = np.arange(n)
        thing = self.inputs["leader"]
        size = int(p["leader_queue"]) or n
        if thing is not None:
            lv = _moving(g, self.ctx, "leader", thing)
            lead = np.broadcast_to(np.asarray(thing.P, float).mean(0), (n, 3)).copy()
            fwd, lv = np.broadcast_to(_unit(lv[None])[0], (n, 3)).copy(), np.broadcast_to(lv, (n, 3)).copy()
            nth = place % size
            follows = np.ones(n, bool)
        else:
            size += 1 if int(p["leader_queue"]) else 0  # the leader itself, then its queue
            nth = place % size - 1
            follows = nth >= 0
            first = order[place - np.maximum(nth, -1) - 1]
            lead, fwd, lv = self.P[first], self.heading[first], self.v[first]
        if p["leader_line"]:
            before = order[np.maximum(place - 1, 0)]
            inner = follows & (nth > 0)
            lead, fwd, lv = (np.where(inner[:, None], a[before], b) for a, b in ((self.P, lead), (self.heading, fwd), (self.v, lv)))
        gap = self.P - lead
        # behind it; where it stands still, on the side they are on
        spot = lead - np.where(_len(fwd)[:, None] > 0.5, fwd, _unit(-gap)) * apart
        want = lv + _limit(2.0 * (spot - self.P), self.most)
        # in its way: step aside
        ahead = (gap * fwd).sum(1)
        across = gap - ahead[:, None] * fwd
        block = follows & (ahead > 0) & (ahead < 3 * apart) & (_len(across) < apart)
        aside = _unit(across, _side(_unit(fwd, UP), 2 * np.pi * _own(self.ids, p["seed"], 3)))
        want = np.where(block[:, None], lv + aside * self.most[:, None], want)
        return want, follows * 1.0

    def rule_fight(self):
        if self.fight is None:
            return None
        n = _len(self.fight)
        return self.fight * self.most[:, None], (n > 1e-6) * 1.0

    def rule_collision(self):
        p, ahead = self.p, float(self.p["look_ahead"])
        want, amount = self.v.copy(), np.zeros(self.n)
        if ahead <= 0:
            return None
        if p["avoid_boids"] and self.near.shape[1]:
            rel = self.v[self.near] - self.v[:, None]
            vv = (rel * rel).sum(-1)
            t = np.where(vv > 1e-9, -(self.to * rel).sum(-1) / np.maximum(vv, 1e-9), np.inf)  # when they are nearest
            t = np.where(np.isfinite(self.far), t, np.inf)
            miss = np.where(np.isfinite(t)[..., None], self.to + rel * np.where(np.isfinite(t), t, 0.0)[..., None], 0.0)
            hit = (t > 0) & (t < ahead) & (_len(miss) < 0.5 * self.space[:, None])
            k = np.argmin(np.where(hit, t, np.inf), axis=1)
            r = np.arange(self.n)
            on = hit[r, k]
            soon = np.where(on, 1.0 - np.where(on, t[r, k], 0.0) / ahead, 0.0)
            # both see the same miss, turned round, so they part; a hit head on is passed on the same side by both
            aside = _unit(-miss[r, k], _side(self.heading, np.zeros(self.n)))
            want = np.where(on[:, None], self.v + aside * (self.most * soon)[:, None], want)
            amount = np.where(on, soon, 0.0)
        if p["avoid_things"] and self.things.solid:
            speed = _len(self.v)
            d = _unit(self.v, self.heading)
            walks = self.state == LAND
            reach = np.maximum(speed * ahead, self.space) + self.tall
            who = np.flatnonzero(self.state != CLIMB)
            t, nrm = self.things.ray(self.P[who], d[who], reach[who])
            # the land they walk on is not in the way
            hit = np.isfinite(t) & ~(walks[who] & (nrm[:, 2] > 0.5)) & ~((self.state[who] == LAND) & (t > reach[who]))
            who, t = who[hit], t[hit]
            if len(who):
                clear = self._way_round(self.P[who], d[who], reach[who], walks[who])
                soon = np.clip(1.0 - t / reach[who], 0.0, 1.0)
                want[who] = clear * np.maximum(self.easy, 0.5 * speed)[who][:, None]
                amount[who] = 1.0 + URGENT * soon
            fly = np.flatnonzero(self.state == AIR)
            at, far = self.things.near(self.P[fly])
            room = np.maximum(0.5 * self.space[fly], self.tall[fly])
            tight = (far < room) & ~self.landing[fly]
            fly, at, far, room = fly[tight], at[tight], far[tight], room[tight]
            if len(fly):
                out = _unit(self.P[fly] - at, UP)
                want[fly] = _unit(d[fly] - np.minimum((d[fly] * out).sum(1), 0.0)[:, None] * out + out) * self.easy[fly][:, None]
                amount[fly] = 1.0 + URGENT * (1.0 - far / np.maximum(room, 1e-9))
        return want, amount

    def _way_round(self, P, d, reach, flat) -> np.ndarray:
        """The direction nearest to ``d`` that nothing is in the way of, or else the one with most room."""
        i = np.arange(1, FEELERS + 1)
        tilt = np.arccos(1 - 1.8 * i / FEELERS)  # turning ever further from straight on, going round it
        spin = i * math.pi * (3 - math.sqrt(5))
        a = _side(d, np.zeros(len(d)))
        b = np.cross(d, a)
        tries = (np.cos(tilt)[None, :, None] * d[:, None] + (np.sin(tilt) * np.cos(spin))[None, :, None] * a[:, None]
                 + (np.sin(tilt) * np.sin(spin))[None, :, None] * b[:, None])  # fmt: skip
        if flat.any():  # on land: left and right only
            turn = np.repeat(np.linspace(0.1, 1.0, FEELERS // 2), 2) * np.tile([1.0, -1.0], FEELERS // 2) * math.pi
            c, s = np.cos(turn)[None, :], np.sin(turn)[None, :]
            x, y = d[:, :1], d[:, 1:2]
            tries = np.where(flat[:, None, None], np.stack([x * c - y * s, x * s + y * c, np.zeros((len(d), FEELERS))], -1), tries)
        n, k = tries.shape[:2]
        t = self.things.ray(np.repeat(P, k, 0), tries.reshape(-1, 3), np.repeat(reach, k))[0].reshape(n, k)
        free = ~np.isfinite(t)
        pick = np.where(free.any(1), np.argmax(free, 1), np.argmax(np.where(free, np.inf, t), 1))
        return tries[np.arange(n), pick]

    # -- together ------------------------------------------------------------------------------------------------
    def wanted(self, g: Geometry, m: np.ndarray) -> np.ndarray:
        p = self.p
        only = {k: _rule_names(self.ctx, p[k]) for k in ("only_air", "only_land")}
        order = _rule_names(self.ctx, p["order"])
        order += [r for r in RULES if r not in order]
        self.keep, self.aim, self.afraid = {}, None, np.zeros(self.n, bool)
        self.landing = np.zeros(self.n, bool)
        self.look_round()
        need = {"path": (g, m), "goal": (g,), "avoid": (g,), "leader": (g,)}
        got = {}
        # goal and avoid first: they say who lands and who takes off
        for r in sorted(order, key=lambda r: r not in ("goal", "avoid")):
            strength = float(p["average" if r == "speed" else r])
            if strength <= 0:
                continue
            if r == "collision":
                self.land_or_fly()
            res = getattr(self, f"rule_{r}")(*need.get(r, ()))
            if res is None:
                continue
            want, amount = res
            if r in only["only_air"]:
                amount = np.where(self.land, 0.0, amount)
            if r in only["only_land"]:
                amount = np.where(self.land, amount, 0.0)
            got[r] = (want, amount, strength)
        if float(p["collision"]) <= 0:
            self.land_or_fly()
        rules = [got[r] for r in order if r in got]
        out = self.v.copy()
        if not rules:
            return out
        if p["evaluation"] == "average":
            total, weight = np.zeros((self.n, 3)), np.zeros(self.n)
            for want, amount, strength in rules:
                w = amount * strength
                total += want * w[:, None]
                weight += w
            return np.where((weight > 0)[:, None], total / np.maximum(weight, 1e-12)[:, None], out)
        if p["evaluation"] == "random":
            mine = np.minimum((_own(self.ids, p["seed"], 4) * len(rules)).astype(int), len(rules) - 1)
            for k, (want, amount, _s) in enumerate(rules):
                out = np.where(((mine == k) & (amount > 0))[:, None], want, out)
            return out
        least = float(p["fuzziness"]) * np.maximum(_len(self.v), 1e-3 * self.most)
        todo = np.ones(self.n, bool)
        for want, amount, _s in rules:
            take = todo & (amount > 0) & (_len(want - self.v) > least)
            out = np.where(take[:, None], want, out)
            todo &= ~take
        return out

    # -- air and land ------------------------------------------------------------------------------------------------
    def under(self, P: np.ndarray, above: np.ndarray, below: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(how high the land under each place is, -inf for none; its normal)."""
        t, nrm = self.things.ray(P + UP * above[:, None], np.broadcast_to(-UP, P.shape), above + below, sure=True)
        return np.where(np.isfinite(t), P[:, 2] + above - np.where(np.isfinite(t), t, 0.0), -np.inf), nrm

    def land_or_fly(self) -> None:
        """Who takes off, who comes down."""
        p, st = self.p, self.state
        if not (p["use_land"] or p["use_climb"]) or not p["use_flight"]:
            return
        room = np.maximum(self.space, 2 * self.tall)
        high = np.zeros(self.n)
        if self.aim is not None and self.things.solid:
            z = self.under(self.aim, np.full(self.n, 0.01), np.full(self.n, 1e6))[0]
            high = np.where(np.isfinite(z), self.aim[:, 2] - z, np.inf)
            flat = _len((self.aim - self.P)[:, :2])
            if p["use_land"]:
                self.landing = (st == AIR) & (high < room) & (flat < 2.0 * self.most) & ~self.afraid
        up = (st > 0) & (self.afraid | (high > 2 * room) & (st == LAND))
        st[up] = AIR
        self.v[up, 2] = np.maximum(self.v[up, 2], 0.3 * float(p["air_speed_max"]))

    def steer(self, want: np.ndarray) -> np.ndarray:
        """The velocity after this step: toward ``want`` as far as the limits allow."""
        dt, p = self.dt, self.p
        flat = self.land
        want = _limit(want, self.most)
        old = self.v
        new = old + _limit(want - old, self.acc * dt)
        # turning
        d0, speed = self.heading, _len(new)
        d1 = _unit(new, d0)
        cos = np.clip((d0 * d1).sum(1), -1.0, 1.0)
        a = np.arccos(cos)
        over = a > self.turn * dt + 1e-9
        if over.any():
            across = _unit(d1 - cos[:, None] * d0, _side(d0, np.full(self.n, 0.5 * math.pi)))
            lim = self.turn * dt
            d1 = np.where(over[:, None], d0 * np.cos(lim)[:, None] + across * np.sin(lim)[:, None], d1)
            speed = np.where(over, np.maximum((new * d1).sum(1), 0.0), speed)  # what it can't turn it loses
        least = np.where(flat, 0.0, float(p["air_speed_min"]) * self.most)
        return d1 * np.clip(speed, least, self.most)[:, None]

    def walk(self, new: np.ndarray) -> np.ndarray:
        """The same for those on land, falling, climbing or coming down."""
        p, dt, st = self.p, self.dt, self.state
        if not (p["use_land"] or p["use_climb"]) and p["use_flight"]:
            return new
        flies = bool(p["use_flight"])
        # a push from outside: too weak and it stands fast, else it is thrown
        push = _len(self.felt) / max(dt, 1e-9)
        stands = st == LAND
        thrown = stands & (push > 1e-3) & (self.felt[:, 2] > 1e-3 * G)
        st[thrown] = AIR if flies else FALL
        new = np.where(thrown[:, None], self.v, new)

        climbs = p["use_climb"] and self.goal.s is not None
        if climbs:
            at, far = self.goal.near(self.P)
            grab = (st != CLIMB) & (far < np.maximum(self.space * 0.5, self.tall * 1.5) + self.most * dt) & ~self.afraid
            st[grab] = CLIMB
        else:
            st[st == CLIMB] = AIR if flies else FALL
        if not p["use_land"]:
            st[st == LAND] = AIR if flies else FALL
        falls = np.flatnonzero(st == FALL)  # (those that jump or step off now start to fall in the next step)
        if p["use_land"]:
            w = np.flatnonzero(st == LAND)
            if len(w):
                new[w] = self._on_ground(w, new[w])
        w = np.flatnonzero(st == CLIMB)
        if len(w):
            new[w] = self._on_goal(w, new[w])
        w = falls
        if len(w):
            v = self.v[w] - UP * (G * dt)
            v[:, :2] += _limit(np.column_stack([new[w][:, :2] - v[:, :2], np.zeros(len(w))]), 0.1 * self.acc[w] * dt)[:, :2]
            if p["use_land"]:
                v = self._touch_down(w, v)
            new[w] = v
        w = np.flatnonzero((st == AIR) & self.landing)
        if len(w):
            v = new[w]
            z = self.under(self.P[w], np.zeros(len(w)) + 0.01, np.full(len(w), 1e6))[0]
            gap = np.where(np.isfinite(z), self.P[w][:, 2] - z - self.tall[w], np.inf)
            soft = 0.05 + 0.2 * float(p["land_smooth"])  # the lower, the slower: it comes down in about three of these
            down = np.isfinite(gap)
            v[:, 2] = np.where(down, np.maximum(-np.maximum(gap, 0.0) / soft - 0.05, -self.most[w]), v[:, 2])
            slow = np.clip(np.where(down, gap, 1.0) / np.maximum(self.most[w] * soft, 1e-6), 0.0, 1.0)
            level = np.maximum(float(p["land_speed_max"]), _len(v[:, :2]) * (1 - np.minimum(dt / soft, 1.0) * (1 - slow)))
            v[:, :2] = _limit(np.column_stack([v[:, :2], np.zeros(len(w))]), level)[:, :2]
            new[w] = self._touch_down(w, v)
        return new

    def _touch_down(self, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        dt, P, tall = self.dt, self.P[w], self.tall[w]
        to = P + v * dt
        z, _n = self.under(np.column_stack([to[:, :2], P[:, 2]]), np.full(len(w), 1e-3), np.full(len(w), 1e6))
        down = (to[:, 2] - tall <= z + 1e-6) & (v[:, 2] <= 0)
        self.state[w[down]] = LAND
        v = v.copy()
        v[down, 2] = (z[down] + tall[down] - P[down, 2]) / dt
        return v

    def _on_ground(self, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        p, dt, P, tall = self.p, self.dt, self.P[w], self.tall[w]
        step = np.maximum(0.5 * self.space[w], tall)  # how high a step they walk up or down
        speed = _len(v)
        v = np.column_stack([v[:, :2], np.zeros(len(w))])
        v = _limit(v, np.minimum(speed, self.most[w]))
        jump = float(p["land_jump_speed"])
        if jump > 0 and self.aim is not None:
            to = self.aim[w] - P
            flat = _len(to[:, :2])
            leap = (to[:, 2] > step) & (flat < np.maximum(self.most[w] * jump / G, self.space[w]))
            self.state[w[leap]] = FALL
        else:
            leap = np.zeros(len(w), bool)
        to = P + v * dt
        # what is too high to step on stops them where it is
        t, nrm = self.things.ray(P + UP * (step - tall)[:, None], _unit(v), _len(v) * dt + tall, sure=True)
        wall = np.isfinite(t) & (nrm[:, 2] < 0.5)
        if wall.any():
            side = _unit(nrm * [1.0, 1.0, 0.0])
            slid = v - np.minimum((v * side).sum(1), 0.0)[:, None] * side
            t2 = self.things.ray(P + UP * (step - tall)[:, None], _unit(slid), _len(slid) * dt + tall, sure=True)[0]
            v = np.where(wall[:, None], np.where(np.isfinite(t2)[:, None], 0.0, slid), v)
            to = P + v * dt
        feet = np.column_stack([to[:, :2], P[:, 2] - tall])
        z, _n = self.under(feet, step + 1e-3, step + 1e-3)
        ok = np.isfinite(z)
        self.nrm[w] = np.where(ok[:, None], _n, self.nrm[w])
        v[:, 2] = np.where(ok, (np.where(ok, z, 0.0) + tall - P[:, 2]) / dt, 0.0)
        off = ~ok & ~leap  # nothing under them any more
        self.state[w[off]] = AIR if p["use_flight"] else FALL
        v[leap, 2] = jump
        return v

    def _on_goal(self, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        dt, tall = self.dt, self.tall[w]
        at, _far = self.goal.near(self.P[w])
        nrm = _unit(self.P[w] - at, self.up[w])
        speed = np.minimum(_len(v), self.most[w])
        v = v - (v * nrm).sum(1)[:, None] * nrm
        v = _unit(v, _side(nrm, np.zeros(len(w)))) * speed[:, None]
        to, _d = self.goal.near(self.P[w] + v * dt)
        n2 = _unit(self.P[w] + v * dt - to, nrm)
        self.nrm[w] = n2
        return _limit((to + n2 * tall[:, None] - self.P[w]) / dt, np.maximum(self.most[w], float(self.p["air_speed_max"])))

    def stop_at_walls(self, v: np.ndarray) -> np.ndarray:
        """Nobody passes a surface, whatever the rules want: slide along it, and stop where there is no way on."""
        w = np.flatnonzero((self.state == AIR) | (self.state == FALL))
        if not self.things.solid or not len(w) or not self.p["avoid_things"]:
            return v
        v = v.copy()
        for last in (False, False, True):
            u, P = v[w], self.P[w]
            far = _len(u) * self.dt
            skin = 1e-3 + 0.05 * self.tall[w]
            t, nrm = self.things.ray(P, _unit(u), far + skin, sure=True)
            hit = np.isfinite(t)
            if not hit.any():
                break
            w, u, t, nrm, skin = w[hit], u[hit], t[hit], nrm[hit], skin[hit]
            if last:
                v[w] = 0.0
                break
            into = (u * nrm).sum(1)
            go = np.maximum(t * -(_unit(u) * nrm).sum(1) - skin, 0.0) / self.dt  # as far as it can still go toward it
            v[w] = u - np.minimum(into + go, 0.0)[:, None] * nrm
        return v

    def turned(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(heading, up) of each: nose along its way, leaning into turns."""
        p, dt = self.p, self.dt
        speed = _len(v)
        way = _unit(v)
        if float(p["pitch"]) != 1.0:  # (on land the ground tips them)
            way = np.where((self.state == AIR)[:, None], _unit(way * [1.0, 1.0, float(p["pitch"])], self.nose), way)
        head = np.where((speed > 0.02 * self.most)[:, None], way, self.nose)
        pulls = (v - self.v) / max(dt, 1e-9)
        pulls = _limit(pulls - (pulls * head).sum(1)[:, None] * head, 5 * G)
        pulls[:, 2] = 0.0
        up = np.where((self.state == AIR)[:, None], UP + float(p["bank"]) * pulls / G, np.where((self.state == FALL)[:, None], UP, self.nrm))
        soft = 1.0 - math.exp(-6.0 * dt)
        return head, _unit(self.up + (_unit(up) - self.up) * soft, UP)


@node("flock", "Flock (Boids)", "particles", "geometry",
      inputs=[PN.GEO_IN, Socket("path", "geometry"), Socket("goal", "geometry"), Socket("avoid", "geometry"), Socket("collider", "geometry"),
              Socket("leader", "geometry")],
      outputs=[PN.GEO_OUT], params={k: s for k, (s, _d) in _SETTINGS.items()}, defaults={k: d for k, (_s, d) in _SETTINGS.items()},
      time_dependent=True, summary="A flock at up to {air_speed_max}, {air_personal_space} apart, each watching {neighbours} others")  # fmt: skip
def _flock(ctx, inputs, p):
    """Particles that steer round each other and move as one: birds, fish, insects, a magic swarm. They keep apart, match direction,
    stay together, go round what is in the way, and follow a path, a goal or a leader. It goes in a simulation zone before Step
    Particles, with gravity there at 0. Copies on Points with Faces its motion puts any shape on them, nose first."""
    g = PN._in(inputs, ctx).copy()
    m = PN.targets(g, p["group"])
    for k in ("order", "only_air", "only_land"):
        _rule_names(ctx, p[k])
    if not m.any() or float(ctx.step) <= 0:
        return {"geometry": g}
    f = Flock(g, m, inputs, ctx, p)
    want = f.wanted(g, m)
    f.on_land()
    v = f.stop_at_walls(f.walk(f.steer(want)))
    head, up = f.turned(v)
    v_all = PN._velocity(g)
    v_all[m] = v
    g.set_attrib("point", "v", v_all)
    _write(g, "heading", m, head)
    _write(g, "up", m, up)
    if p["use_land"] or p["use_climb"] or not p["use_flight"]:
        _write(g, "flock_state", m, f.state, whole=True)
        _write(g, "flock_v", m, v)
    for k, a in f.keep.items():
        _write(g, k, m, a, whole=k == "flock_curve")
    return {"geometry": g}


_BATTLE: dict[str, tuple[ParamSpec, object]] = {
    "health": (_num("Health", 0.0, 1e6, (0.0, 10.0), 0.1, help="Health of a boid when it is born"), 1.0),
    "strength": (_num("Strength", 0.0, 1e6, (0.0, 10.0), 0.1, "/s", help="Health an attack takes, at most, a second"), 0.5),
    "aggression": (_num("Aggression", 0.0, 1e4, (0.0, 10.0), 0.1, help="They attack enemies up to this many times stronger, and flee from others"), 2.0),
    "accuracy": (_num("Accuracy", 0.0, 1.0, (0.0, 1.0), help="How often an attack hits, and how hard: 1 always at full strength, 0 never"), 1.0),
    "range": (_num("Range", 0.0, 1e5, (0.0, 10.0), 0.1, "m", help="How near an enemy has to be to be hit"), 1.0),
    "distance": (_num("Fight Distance", 0.0, 1e5, (0.0, 100.0), 0.1, "m", help="They attack enemies at most this far away"), 20.0),
    "flee_distance": (_num("Flee Distance", 0.0, 1e5, (0.0, 100.0), 0.1, "m", help="They flee until they are this far away"), 20.0),
    "remove": (_yes("Remove the dead", "Take away those with no health left; off: they are in the group dead, and stop fighting"), True),
    "seed": (ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another course of the fight"), 0),
    "group": (PN._GROUP, ""),
}  # fmt: skip


@node("flock_fight", "Boids Fight", "particles", "geometry", inputs=[PN.GEO_IN], outputs=[PN.GEO_OUT],
      params={k: s for k, (s, _d) in _BATTLE.items()}, defaults={k: d for k, (_s, d) in _BATTLE.items()},
      time_dependent=True, summary="Teams fight within {distance}, taking {strength} health")  # fmt: skip
def _flock_fight(ctx, inputs, p):
    """Makes boids of different teams attack or flee, and lose health when they are hit. The point attribute team says who belongs
    together (Attribute Create sets it). It goes before Flock (Boids), whose Fight strength says how much this counts."""
    from scipy.spatial import KDTree

    g = PN._in(inputs, ctx).copy()
    m = PN.targets(g, p["group"])
    n, dt = int(m.sum()), float(ctx.step)
    if not n:
        return {"geometry": g}
    # those born since the last step have no health yet
    health, seen = _read(g, "health", m, 1, 0.0), _read(g, "flock_born", m, 1, 0.0) > 0
    health = np.where(~seen & (health <= 0), float(p["health"]), health)
    _write(g, "flock_born", m, np.ones(n, np.int64), whole=True)
    team = _read(g, "team", m, 1, 0.0)
    P = np.asarray(g.P, float)[m]
    alive = health > 0
    wish, hurt = np.zeros((n, 3)), np.zeros(n)
    sides = [np.flatnonzero(alive & (team == t)) for t in np.unique(team[alive])]
    reach = max(float(p["distance"]), float(p["flee_distance"]))
    ids = np.asarray(g.read("point", "id"))[m].astype(np.int64) if g.has_attrib("point", "id") else np.flatnonzero(m)
    if len(sides) > 1:
        for mine in sides:
            theirs = np.setdiff1d(np.flatnonzero(alive), mine)
            tree = KDTree(P[theirs])
            d, i = tree.query(P[mine], workers=-1)
            foe = theirs[i]
            # strength in numbers: the health of each side round the enemy it looks at
            near = max(float(p["range"]) * 3, 1e-6)
            own = KDTree(P[mine])
            friends = np.array([health[mine[k]].sum() for k in own.query_ball_point(P[mine], near)])
            enemies = np.array([health[theirs[k]].sum() for k in tree.query_ball_point(P[foe], near)])
            brave = enemies <= float(p["aggression"]) * friends
            to = _unit(P[foe] - P[mine])
            attack = brave & (d <= float(p["distance"]))
            flee = ~brave & (d <= float(p["flee_distance"]))
            wish[mine] = to * (attack * 1.0 - flee * 1.0)[:, None]
            hits = attack & (d <= float(p["range"]))
            luck = _own(ids[mine], int(p["seed"]), 1 + int(round(float(ctx.time) * 1e4)) % 1_000_000)
            acc = float(p["accuracy"])
            hits &= luck < acc
            np.add.at(hurt, foe[hits], float(p["strength"]) * dt * (acc + (1 - acc) * luck[hits]))
    health = np.maximum(health - hurt, 0.0)
    wish[(health <= 0) | (_len(wish) * reach <= 0)] = 0.0
    _write(g, "health", m, health)
    _write(g, "fight", m, wish)
    dead = np.zeros(len(m), bool)
    dead[m] = health <= 0
    if p["remove"]:
        return {"geometry": g.delete("point", dead) if dead.any() else g}
    g.set_group("point", "dead", dead)
    return {"geometry": g}


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in ("flock", "flock_fight"):
        parallel_safe(k)


_register_parallel()
