# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready motions on any human body, and walking, turning and sitting made from them (docs/plans/motion-shelf.md).

A motion here is an ``Acting``: per frame, what each part of the person does and not how a skeleton is turned: where the
hips are, which way they face, the lean of the trunk, the directions of upper arms, forearms and hands, where the ball of
each foot is and whether it stands. ``carry`` makes one from a captured clip in the measures of the character's own body,
``now`` reads one off the pose a character is in, ``join``, ``walk``, ``turn`` and ``sit`` make new ones, and ``fit`` turns
it into poses inside the body's joint limits (``orrunfx.character.core.rig.control.solve_frames``). Metres, Z up, facing -Y, in the
character's own space (its ``position`` not counted). Left is index 0."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d

from .arm_room import _joined, _turned, aimed, limited, steady

DATA = Path(__file__).parent / "data" / "motions"
SIDES = ("l", "r")
STAND = {"walk_old": "stand_old", "walk_sad": "stand_sad", "walk_angry": "stand_angry", "walk_proud": "stand_proud",
         "walk_drunk": "stand_drunk"}  # fmt: skip
FISTS = {"punch": 1.0, "box": 1.0, "guard": 0.9, "punch_kick": 1.0, "kick": 0.8, "sword": 1.0, "sword_duel": 1.0, "dig": 0.9,
         "sweep": 0.9, "chop_wood": 0.9, "hammer": 0.9, "pick_up": 0.5, "walk_with_stick": 0.8, "drink": 0.6}  # fmt: skip
FIST = (52.0, 62.0, 40.0)  # degrees the three joints of a finger bend in a closed hand
STILL = 0.30  # metres a second (on a grown person): a ball of the foot slower than this near the floor stands
NEAR = 0.035  # metres over the floor
SHORT = 0.45  # leg lengths: a way shorter than this is a step or two
TURN = 20.0  # degrees: less is turned with small steps
SPIN = 1.6  # radians a second: a foot that turns faster than this doesn't stand
STEP = 0.03  # metres: a foot this far from where a motion starts takes a step there, nearer ones stay
MOST_LEAN = 48.0  # degrees
Z = np.array([0.0, 0.0, 1.0])


class CantMove(ValueError):
    """What the character can't do, in words for the user."""


# -- the shelf --------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def shelf() -> dict[str, dict]:
    """The ready motions by name: group, seconds, loop, speed of the ways of walking, what it is, source, credit."""
    d = json.loads((DATA / "shelf.json").read_text(encoding="utf-8"))
    return {m["name"]: {**m, "credit": _credit(m["source"])} for m in d["motions"]}


@lru_cache(maxsize=1)
def poses() -> dict[str, dict]:
    d = json.loads((DATA / "shelf.json").read_text(encoding="utf-8"))
    return {m["name"]: {**m, "credit": _credit(m["source"])} for m in d["poses"]}


def _credit(source: str) -> str:
    if " over " in source and source[0].isdigit():  # the arms of one on the legs of another
        return " ".join(_credit(x) for x in source.split(" over "))
    if source[0].isdigit():
        return ("The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding "
                "from NSF EIA-0196217.")  # fmt: skip
    return "100STYLE by Ian Mason, Sebastian Starke and Taku Komura (CC BY 4.0), doi.org/10.5281/zenodo.8127870"


@lru_cache(maxsize=1)
def _store() -> tuple[dict, np.ndarray, np.ndarray, list[str], float]:
    with np.load(DATA / "shelf.npz") as z:
        spans = {str(n): (int(a), int(b)) for n, (a, b) in zip(z["names"], z["spans"], strict=True)}
        rel = np.cumsum(z["rel"].astype(np.int32), 0).astype(np.int16)  # stored as differences, in 16 bits
        return spans, rel, z["path"], [str(n) for n in z["points"]], float(z["fps"])


def points(name: str) -> tuple[np.ndarray, float]:
    """((F, P, 3) metres, frames a second) of a clip ("pose:..." for a pose)."""
    spans, rel, path, _names, fps = _store()
    a, b = spans[name]
    p = rel[a:b].astype(float) * 1e-4
    p[..., :2] += path[a:b, None]
    return p, fps


# -- small maths ------------------------------------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _across(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The part of ``v`` square to ``axis``, as a direction."""
    a = _unit(axis)
    return _unit(v - (v * a).sum(-1, keepdims=True) * a)


def smooth(x):
    """Minimum jerk from 0 to 1."""
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 - 15 * x + 6 * x**2)


def rz(a) -> np.ndarray:
    a = np.asarray(a, float)
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)


def _least_turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(F, 3, 3) the least turns taking directions ``a`` to ``b``."""
    from .core.rig.retarget import _turn_many

    return _turn_many(a, b)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of each stretch of True."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2], strict=True)]


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# -- what someone does ------------------------------------------------------------------------------------------------
@dataclass
class Acting:
    pel: np.ndarray  # (F, 3) between the hip joints
    yaw: np.ndarray  # (F,) radians the hips are turned from facing -Y
    tilt: np.ndarray  # (F, 2) radians the pelvis leans forward and to its left
    up: np.ndarray  # (F, 3) from the hips to the base of the neck
    wide: np.ndarray  # (F, 3) from the right shoulder to the left
    head_up: np.ndarray  # (F, 3)
    head_on: np.ndarray  # (F, 3) where the face points
    lift: np.ndarray  # (F, 2) metres the shoulders are raised
    upper: np.ndarray  # (F, 2, 3) shoulder to elbow
    fore: np.ndarray  # (F, 2, 3) elbow to wrist
    hand: np.ndarray  # (F, 2, 3) wrist to knuckles
    thumb: np.ndarray  # (F, 2, 3) towards the thumb's side, square to hand
    ball: np.ndarray  # (F, 2, 3) the joint at the ball of the foot
    foot: np.ndarray  # (F, 2, 3) ankle to ball
    knee: np.ndarray  # (F, 2, 3) where the knee points, square to the leg
    fist: np.ndarray  # (F, 2) 0 open to 1 closed
    down: np.ndarray  # (F, 2) the foot stands
    low: np.ndarray  # (F, 2) metres over the floor the wrists are meant to be: what someone picks up is there
    seat: np.ndarray  # (F,) 0 to 1: how much a seat carries the hips, which then stay at its height

    def __len__(self) -> int:
        return len(self.yaw)

    def __getitem__(self, ix) -> Acting:
        ix = slice(ix, ix + 1 or None) if isinstance(ix, int) else ix
        return Acting(**{f.name: getattr(self, f.name)[ix].copy() for f in dataclasses.fields(self)})

    def moved(self, turn: float, by) -> Acting:
        """Turned about the vertical through the origin, then shifted."""
        R = rz(turn)
        out = self[:]
        for n in VECTORS:
            setattr(out, n, getattr(self, n) @ R.T)
        out.pel, out.ball = out.pel + np.asarray(by, float), out.ball + np.asarray(by, float)
        out.yaw = self.yaw + turn
        return out

    def at(self, f: np.ndarray) -> Acting:
        """Sampled at fractional frames."""
        f = np.clip(np.asarray(f, float), 0, len(self) - 1)
        i = np.minimum(np.floor(f).astype(int), max(len(self) - 2, 0))
        j = np.minimum(i + 1, len(self) - 1)
        return mix(self[i], self[j], f - i)

    def mirrored(self) -> Acting:
        out = self[:]
        m = np.array([-1.0, 1.0, 1.0])
        for n in VECTORS:
            v = getattr(self, n) * m
            setattr(out, n, v[:, ::-1] if v.ndim == 3 else v)
        out.wide = -out.wide
        for n in ("lift", "fist", "down", "low"):
            setattr(out, n, getattr(self, n)[:, ::-1])
        out.yaw = -self.yaw
        out.tilt = self.tilt * [1.0, -1.0]
        return out

    def reversed(self) -> Acting:
        return self[::-1]


VECTORS = ("pel", "up", "wide", "head_up", "head_on", "upper", "fore", "hand", "thumb", "ball", "foot", "knee")
PLACES = ("pel", "ball", "yaw", "tilt", "lift", "fist", "low", "seat")


def cat(parts: list[Acting]) -> Acting:
    return Acting(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(Acting)})


def mix(a: Acting, b: Acting, w, skip: tuple = ()) -> Acting:
    """``a`` where ``w`` is 0, ``b`` where it is 1 (fields in ``skip`` are b's)."""
    w = np.broadcast_to(np.asarray(w, float), (max(len(a), len(b)),))
    out = {}
    for f in dataclasses.fields(Acting):
        x, y = getattr(a, f.name), getattr(b, f.name)
        k = w.reshape(-1, *([1] * (y.ndim - 1)))
        if f.name in skip:
            out[f.name] = np.broadcast_to(y, (len(w), *y.shape[1:])).copy()
        elif f.name == "down":
            out[f.name] = np.where(k < 0.5, x, y)
        else:
            v = (1 - k) * x + k * y
            out[f.name] = v if f.name in PLACES else _unit(v)
    return Acting(**out)


# -- a body -----------------------------------------------------------------------------------------------------------
def pelvis_turn(tilt: np.ndarray) -> np.ndarray:
    """(F, 3, 3) the pelvis's own turn for ``Acting.tilt``, before the body is turned by its yaw."""
    from .core.rig.limits import _rodrigues

    return _rodrigues(np.array([0.0, 1.0, 0.0]), tilt[:, 1]) @ _rodrigues(np.array([1.0, 0.0, 0.0]), tilt[:, 0])


def pelvis_lean(lean: np.ndarray) -> np.ndarray:
    """How much of a trunk leaning forward by ``lean`` radians the pelvis does. The back does most of a small bow, and
    past some 45 degrees nearly all the rest comes from the hips (lumbar and pelvic rhythm, Esola and others 1996)."""
    most = np.radians(45.0)
    a = np.abs(lean)
    return np.sign(lean) * (a - most * (1.0 - np.exp(-a / (1.5 * most))))


class Body:
    """The measures of a character's rig that the fitting needs. Raises ``CantMove`` for a rig that isn't a person's."""

    def __init__(self, lim):
        self.lim = lim
        names = list(lim.sk.joints)
        need = [
            f"{s}_{j}"
            for s in SIDES
            for j in (
                "upleg",
                "lowleg",
                "talocrural",
                "ball",
                "clavicle",
                "uparm",
                "lowarm",
                "wrist",
                "middle1",
                "index1",
            )
        ]
        missing = [n for n in [*need, "c_neck", "c_head", "c_spine3"] if n not in names]
        if missing:
            raise CantMove("these motions are for people: this body has no " + ", ".join(missing[:3]))
        self.ix = {n: i for i, n in enumerate(names)}
        R, t = lim.world(np.zeros((1, lim.D)))
        self.R0, self.t0 = R[0], t[0]
        self.hips = self.pair("upleg")
        self.root = self.t0[self.ix["root"]]
        self.pelvis = self.hips.mean(0)
        self.half = float(self.hips[0, 0] - self.hips[1, 0]) / 2
        self.thigh = float(np.linalg.norm(self.hips - self.pair("lowleg"), axis=1).mean())
        self.shin = float(np.linalg.norm(self.pair("lowleg") - self.pair("talocrural"), axis=1).mean())
        self.leg = self.thigh + self.shin
        reach = np.linalg.norm(self.hips - self.pair("talocrural"), axis=1).mean()
        self.bent = 180.0 - float(
            np.degrees(
                np.arccos(np.clip((self.thigh**2 + self.shin**2 - reach**2) / (2 * self.thigh * self.shin), -1, 1))
            )
        )
        line = _unit(self.pair("talocrural") - self.hips)  # a real knee turns behind the line from hip to ankle: that leg is bent less than straight
        off = self.pair("lowleg") - self.hips
        ahead = -(off - (off * line).sum(1, keepdims=True) * line)[:, 1].mean()
        self.bent = float(np.copysign(self.bent, ahead))
        most = np.radians(180.0 - 0.82 * lim.range_hi[lim.dofs.index(("l_lowleg", "flexion"))] - self.bent)
        self.least = float(
            np.sqrt(self.thigh**2 + self.shin**2 - 2 * self.thigh * self.shin * np.cos(most))
        )  # hip to ankle, knee bent
        down = _unit(self.pair("lowleg") - self.hips).mean(0)
        self.front = float(np.degrees(np.arctan2(-down[1], -down[2])))  # how far the knee is ahead of the hip at rest
        foot = self.pair("ball") - self.pair("talocrural")
        self.sole = float(np.linalg.norm(foot, axis=1).mean())
        self.pitch = float(np.arcsin(_unit(foot)[:, 2]).mean())  # of ankle to ball with the foot flat
        up = _unit(self.pair("lowleg") - self.pair("talocrural"))
        self.sharp = float(
            np.arccos(np.clip((up * _unit(foot)).sum(1), -1, 1)).mean()
        ) - np.radians(  # shin to foot at least
            0.85 * lim.range_hi[lim.dofs.index(("l_talocrural", "dorsiflexion"))]
        )
        self.ball_z = float(self.pair("ball")[:, 2].mean())
        self.ankle_z = float(self.pair("talocrural")[:, 2].mean())
        self.neck = self.t0[self.ix["c_neck"]]
        self.back = float(np.linalg.norm(self.neck - self.pelvis))
        self.shoulders = self.pair("uparm")
        self.arm = float(np.linalg.norm(self.shoulders - self.pair("lowarm"), axis=1).mean())
        self.forearm = float(np.linalg.norm(self.pair("lowarm") - self.pair("wrist"), axis=1).mean())
        self.palm = float(np.linalg.norm(self.pair("wrist") - self.pair("middle1"), axis=1).mean())
        self.height = float(np.ptp(self.t0[:, 2]))
        self.dof = {(j, d): k for k, (j, d) in enumerate(lim.dofs)}
        self.toes = 1.0  # which way of the toes' joint is up
        if (k := self.dof.get(("l_ball", "flexion"))) is not None:
            q = np.zeros((1, lim.D))
            q[0, k] = 10.0
            j = self.ix["l_ball"]
            self.toes = float(np.sign((lim.world(q)[0][0, j] @ self.R0[j].T @ [0.0, -1.0, 0.0])[2])) or 1.0

    @cached_property
    def room(self):
        """What keeps the arms out of the trunk (``arm_room.ArmRoom``); None for a character without a skin."""
        from .arm_room import ArmRoom

        try:
            return ArmRoom(self.lim)
        except ValueError:
            return None

    def set_ball(self, Q: np.ndarray, joint: str, R: np.ndarray) -> None:
        """Turn a ball joint by ``R`` (F, 3, 3) from its rest, as it sees itself; the angles go on from frame to frame."""
        from .core.rig.control import ball_angles, three_angles

        ks = np.flatnonzero(self.lim._dof_joint == self.ix[joint])
        q = ball_angles(self.lim, ks, R)
        both = np.stack(three_angles([self.lim._dof_axis[k] for k in ks], R), 1)
        for f in range(1, len(q)):
            c = q[f - 1] + (both[f] - q[f - 1] + 180.0) % 360.0 - 180.0
            q[f] = c[int(np.argmin(((c - q[f - 1]) ** 2).sum(1)))]
        Q[:, ks] = q

    def set_arm(self, Q: np.ndarray, k: int, upper, fore, hand, thumb, fps: float = 30.0) -> None:
        """Turn the arm ``k`` so that its bones point along (F, 3) each: the shoulder and the elbow take the upper arm and
        the forearm, the forearm's roll and the wrist take the hand. A recorded arm did all that, so the shoulder has no
        limits here. An elbow and a wrist keep theirs, with the hand pointing where it should as far as they go."""
        from .core.rig.control import inner, reach_angles, three_angles

        lim, s = self.lim, SIDES[k]
        n = lambda i, j: _unit(self.t0[self.ix[f"{s}_{j}"]] - self.t0[self.ix[f"{s}_{i}"]])  # noqa: E731
        axis = lambda j, d: _unit(self.R0[self.ix[f"{s}_{j}"]] @ lim._dof_axis[self.dof[f"{s}_{j}", d]])  # noqa: E731
        u0, f0, h0 = n("uparm", "lowarm"), n("lowarm", "wrist"), n("wrist", "middle1")
        t0 = _across(n("middle1", "index1"), h0)
        bend, roll, flex, side = (axis(*x) for x in (("lowarm", "flexion"), ("lowarm", "pronation"), ("wrist", "flexion"), ("wrist", "radial_deviation")))
        at = [self.dof[f"{s}_{j}", d] for j, d in (("lowarm", "flexion"), ("lowarm", "pronation"), ("wrist", "flexion"), ("wrist", "radial_deviation"))]
        lo, hi = lim.range_lo[at], lim.range_hi[at]
        # the elbow: how far it bends
        along = bend * (bend @ f0)
        c1, c2 = u0 @ (f0 - along), u0 @ np.cross(bend, f0)
        want = np.clip(((upper * fore).sum(1) - u0 @ along) / np.hypot(c1, c2), -1, 1)
        q0 = np.clip(np.degrees(np.arctan2(c2, c1) + np.arccos(want)), lo[0], hi[0])
        E = self._about(bend, q0)
        # the shoulder: a bent elbow says how the upper arm is rolled, a straight one leaves that to the hand and to the
        # frames around it (``steady_roll``). Both say where the side the elbow bends to (``e0``) should face
        e0 = _across(np.cross(bend, u0), u0)
        frame = lambda x, y: np.stack([x, y, np.cross(x, y)], -1)  # noqa: E731
        f1 = E @ f0
        u = np.broadcast_to(u0, upper.shape)
        by_elbow = frame(upper, _across(fore, upper)) @ frame(u, _across(f1, u0)).transpose(0, 2, 1) @ e0
        by_hand = frame(upper, _across(thumb, upper)) @ frame(u, _across(E @ t0, u0)).transpose(0, 2, 1) @ e0
        size = np.linalg.norm(np.cross(f1, u0), axis=1) * np.linalg.norm(np.cross(fore, upper), axis=1)
        j = self.ix[f"{s}_uparm"]
        p = int(lim.parents[j])
        above = lim._world(Q, [p])[0][:, p]
        chest = above @ self.R0[p].T  # at rest on it: the least turn from there to where the upper arm points
        at_rest = np.einsum("fab,fb->fa", aimed(chest @ u0, upper) @ chest, np.broadcast_to(e0, upper.shape))
        near = 0.5 + 0.5 * ((chest @ u0) * upper).sum(1)
        S = frame(upper, steady_roll(upper, [(by_elbow, size), (by_hand, ROLL_HAND * np.ones(len(u))), (at_rest, ROLL_REST * near)], fps)) @ frame(u0, e0).T
        # and the elbow once more, to bring the forearm as near as it gets from there
        way = np.einsum("fba,fb->fa", S, fore)
        q0 = np.clip(np.degrees(np.arctan2(way @ np.cross(bend, f0), way @ (f0 - along))), lo[0], hi[0])
        E = self._about(bend, q0)
        above = above @ lim.rest_local[j, :3, :3]
        self.set_ball(Q, f"{s}_uparm", above.transpose(0, 2, 1) @ S @ self.R0[j])
        # the forearm's roll and the wrist
        H = np.stack([hand, thumb, np.cross(hand, thumb)], -1) @ np.stack([h0, t0, np.cross(h0, t0)], -1).T
        H = (S @ E).transpose(0, 2, 1) @ H
        q = inner(three_angles((roll, flex, side), H), lo[1:], hi[1:])
        # a roll past the end of its range counts little, so that it doesn't jump to the other end
        turn = [(np.radians(q[:, 0]), np.where((q[:, 0] >= lo[1]) & (q[:, 0] <= hi[1]), 1.0, ROLL_REST))]
        q[:, 0] = np.degrees(_even_angles(turn, fps, *np.radians([lo[1], hi[1]])))
        way = np.einsum("fba,fb->fa", self._about(roll, q[:, 0]), H @ h0)
        q[:, 1:] = np.clip(inner([np.degrees(np.stack(x, 1)) for x in reach_angles(flex, side, h0, way)], lo[2:], hi[2:]), lo[2:], hi[2:])
        Q[:, at] = np.c_[q0, q]

    @staticmethod
    def _about(axis: np.ndarray, deg: np.ndarray) -> np.ndarray:
        from .core.rig.limits import _rodrigues

        return _rodrigues(axis, np.radians(deg))

    def pair(self, joint: str) -> np.ndarray:
        return self.t0[[self.ix[f"l_{joint}"], self.ix[f"r_{joint}"]]]


_BODIES: dict = {}


def body(lim) -> Body:
    got = _BODIES.get(id(lim))
    if got is None or got.lim is not lim:
        if len(_BODIES) > 32:
            _BODIES.clear()
        got = _BODIES[id(lim)] = Body(lim)
    return got


def steady_roll(upper: np.ndarray, says: list, fps: float) -> np.ndarray:
    """(F, 3) the way one side of each upper arm faces, across ``upper``. ``says``: what has a say in that, (F, 3)
    directions and how much each counts. A bent elbow says it by where the forearm goes. In a nearly straight arm that is
    mostly the recording's noise, and an arm that follows it spins about itself and wrings the shoulder's muscles. So the
    elbow counts by how much the roll moves the hand (the bend's sine, squared), what the hand would like and the roll the
    arm has at rest count a little, and the roll goes evenly in between."""
    ex = np.empty_like(upper)  # a direction across the arm that is carried along without turning about it
    ex[0] = _across(says[-1][0][:1], upper[:1])[0]
    for f in range(1, len(upper)):
        ex[f] = _across(ex[f - 1 : f], upper[f : f + 1])[0]
    ey = np.cross(upper, ex)
    roll = _even_angles([(np.arctan2((v * ey).sum(1), (v * ex).sum(1)), w) for v, w in says], fps)
    return np.cos(roll)[:, None] * ex + np.sin(roll)[:, None] * ey


def _even_angles(says: list, fps: float, lo: float = -np.inf, hi: float = np.inf) -> np.ndarray:
    """(F,) angles in radians, from ``lo`` to ``hi``, that go evenly from frame to frame and stay near what each of
    ``says`` (the angles (F,), how much each counts (F,)) wants. Half a turn takes its time too."""
    F = len(says[0][0])
    link = np.full(max(F - 1, 0), ROLL_EVEN * (fps / 30.0) ** 2)

    def solved(b, w):
        diag = w.copy()
        diag[:-1] += link
        diag[1:] += link
        return solveh_banded(np.stack([np.r_[0.0, -link], diag]), b) if F > 1 else b / w[:, None]

    z = solved(sum(w[:, None] * np.stack([np.cos(a), np.sin(a)], 1) for a, w in says), sum(w for _a, w in says))
    x = np.unwrap(np.arctan2(z[:, 1], z[:, 0]))
    if np.isfinite(lo):
        x -= 2 * np.pi * np.round((x.mean() - 0.5 * (lo + hi)) / (2 * np.pi))
    x = np.clip(x, lo, hi)
    for _ in range(ROLL_ROUNDS if F > 1 else 0):
        b, all_ = np.zeros(F), np.zeros(F)
        for a, w in says:
            off = (a - x + np.pi) % (2 * np.pi) - np.pi
            w = w * np.sinc(off / np.pi) + 1e-6  # (its pull is the sine of how far off it is)
            b, all_ = b + w * (x + off), all_ + w
        was, x = x, np.clip(solved(b[:, None], all_)[:, 0], lo, hi)
        if np.abs(x - was).max() < 1e-3:
            break
    return x


def _points(knee, hip, ankle, front) -> np.ndarray:
    """Where the knees point; of a leg nearly straight, mostly ahead."""
    line = _unit(ankle - hip)
    bow = knee - hip - ((knee - hip) * line).sum(-1, keepdims=True) * line
    size = np.linalg.norm(ankle - hip, axis=-1, keepdims=True)
    ahead = _across(np.broadcast_to(front, line.shape), line)
    sure = np.clip((np.linalg.norm(bow, axis=-1, keepdims=True) / size - 0.03) / 0.09, 0, 1) * (
        (bow * ahead).sum(-1, keepdims=True) > 0
    )
    return _across(sure * _unit(bow) + (1 - sure) * ahead, line)


def now(b: Body, q: np.ndarray, root) -> Acting:
    """What a character in the pose ``q`` (degrees of freedom) at ``root`` (x, y, z, yaw in degrees) is doing."""
    x, y, z, deg = (0.0, 0.0, 0.0, 0.0) if root is None else root
    yaw = np.radians(float(deg))
    Rw, t = b.lim.world(np.asarray(q, float).reshape(1, -1))
    M = rz(yaw)
    Rw, t = np.einsum("ab,jbc->jac", M, Rw[0]), t[0] @ M.T + [x, y, z]
    P = lambda j: t[[b.ix[f"l_{j}"], b.ix[f"r_{j}"]]]  # noqa: E731
    pel = P("upleg").mean(0)
    h = b.ix["c_head"]
    H = Rw[h] @ b.R0[h].T
    s3 = b.ix["c_spine3"]
    C = Rw[s3] @ b.R0[s3].T
    bare = t[s3] + (b.shoulders - b.t0[s3]) @ C.T  # the shoulders with the collar bones at rest
    sh, el, wr, mid, idx = (P(j) for j in ("uparm", "lowarm", "wrist", "middle1", "index1"))
    ball, ankle, knee, hip = (P(j) for j in ("ball", "talocrural", "lowleg", "upleg"))
    hand = _unit(mid - wr)
    fingers = [[b.dof.get((f"{s}_{f}2", "flexion")) for f in ("index", "middle", "ring")] for s in SIDES]
    fist = [
        float(np.mean([np.asarray(q).reshape(-1)[k] for k in ks if k is not None] or [0.0])) / FIST[1] for ks in fingers
    ]
    T = rz(-yaw) @ Rw[b.ix["root"]] @ b.R0[b.ix["root"]].T
    turned = float(np.arctan2(T[1, 0], T[0, 0]))  # hips turned on their own count as facing that way
    T = rz(-turned) @ T
    yaw += turned
    tilt = [np.arctan2(T[2, 1], T[2, 2]), -np.arcsin(np.clip(T[2, 0], -1, 1))]
    one = {"pel": pel, "yaw": yaw, "tilt": tilt, "up": _unit(t[b.ix["c_neck"]] - pel), "wide": _unit(bare[0] - bare[1]), "head_up": H @ Z,
           "head_on": H @ [0.0, -1.0, 0.0], "lift": (sh - bare) @ (C @ Z), "upper": _unit(el - sh), "fore": _unit(wr - el),
           "hand": hand, "thumb": _across(idx - mid, hand), "ball": ball, "foot": _unit(ball - ankle),
           "knee": _points(knee, hip, ankle, -M[:, 1]), "fist": np.clip(fist, 0.0, 1.0),
           "down": ball[:, 2] - b.ball_z < 0.02, "low": wr[:, 2], "seat": 0.0}  # fmt: skip
    return Acting(**{k: np.asarray(v)[None] for k, v in one.items()})


def carry(b: Body, name: str) -> tuple[Acting, float]:
    """(a clip of the shelf in this body's measures, its frames a second)."""
    p, fps = points(name)
    about = poses()[name[5:]] if name.startswith("pose:") else shelf()[name]
    return in_measures(b, p, fps, about, name in ("jog", "run", "walk_rushed"), FISTS.get(name, 0.0)), fps


def in_measures(
    b: Body, p: np.ndarray, fps: float, about: dict, fast: bool = False, fist: float = 0.0, turning: bool = False
) -> Acting:
    """What the captured person (points ``p``) does, in this body's measures. ``fast``: they run. ``turning``: a foot that turns
    quickly takes a step, however low."""
    names = _store()[3]
    P = lambda n: p[:, names.index(n)]  # noqa: E731
    pair = lambda n: np.stack([P(f"l_{n}"), P(f"r_{n}")], 1)  # noqa: E731
    hip, knee, ankle, ball = (pair(n) for n in ("hip", "knee", "ankle", "ball"))
    sh, el, wr, kn, th = (pair(n) for n in ("shoulder", "elbow", "wrist", "knuckle", "thumb"))
    leg = float(np.median(np.linalg.norm(knee - hip, axis=2) + np.linalg.norm(ankle - knee, axis=2)))
    s = b.leg / leg
    pel = P("pelvis")
    side = hip[:, 0] - hip[:, 1]
    yaw = np.unwrap(np.arctan2(side[:, 1], side[:, 0]))
    R = rz(yaw)
    # the feet: the ball's place and height, and the foot's pitch and heading measured from flat on both bodies
    d = _unit(ball - ankle)
    size = float(np.median(np.linalg.norm(ball - ankle, axis=2)))
    flat = -np.arcsin(np.clip(about["ankle"] / size, -1, 1))
    pitch = np.arcsin(np.clip(d[..., 2], -1, 1)) - flat + b.pitch
    ahead = -R[:, :, 1]
    level = d[..., :2].copy()
    weak = np.clip(
        (np.linalg.norm(level, axis=-1, keepdims=True) - 0.35) / 0.35, 0, 1
    )  # a foot on its toes has no heading
    level = _unit(weak * _unit(level) + (1 - weak) * ahead[:, None, :2])
    rise = s * np.maximum(ball[..., 2], 0.0)
    v = np.linalg.norm(np.gradient(ball[..., :2], axis=0), axis=-1) * fps if len(p) > 1 else np.zeros(ball.shape[:2])
    # running, a foot stands for a few frames only and is never quite still
    down = (ball[..., 2] < (0.08 if fast else NEAR)) & (v < (0.6 if fast else STILL))
    if turning and len(p) > 1:
        spin = np.abs(np.gradient(np.unwrap(np.arctan2(level[..., 1], level[..., 0]), axis=0), axis=0)) * fps
        down &= spin < SPIN
    for k in (0, 1):  # a flicker isn't a step
        for a, e in _runs(~down[:, k]):
            if e - a < 2 and 0 < a and e < len(p) - 1:
                down[a : e + 1, k] = True
        for a, e in _runs(down[:, k]):
            if e - a < 2 and 0 < a and e < len(p) - 1:
                down[a : e + 1, k] = False
    rise = np.where(down, 0.0, rise)
    pitch = np.minimum(pitch, np.arcsin(np.clip((rise + b.ball_z - b.ankle_z) / b.sole, -1, 1)))  # heel over the floor
    foot = np.concatenate([np.cos(pitch)[..., None] * level, np.sin(pitch)[..., None]], -1)
    apart = b.half - s * float(np.median(np.linalg.norm(side[:, :2], axis=1))) / 2  # hips wider or narrower than theirs
    out = s * ball + np.einsum("fab,kb->fka", R, np.array([[apart, 0, 0], [-apart, 0, 0]]))
    out[..., 2] = b.ball_z + rise
    hips = s * pel
    hips[:, 2] = b.ankle_z + s * (pel[:, 2] - about["ankle"])
    up = _unit(P("chest") - pel)
    lean = np.arctan2((up * ahead).sum(1), up[:, 2])
    tilt = np.stack([pelvis_lean(lean), np.arcsin(np.clip(-_unit(side)[:, 2], -1, 1))], 1)
    hand = _unit(kn - wr)
    # a leg that is nearly straight says little about where its knee points: ahead, between hips and foot
    front = _unit(ahead[:, None] + np.concatenate([level, np.zeros((*level.shape[:2], 1))], -1))
    bend = _points(knee, hip, ankle, front)
    return Acting(
        pel=hips, yaw=yaw, tilt=tilt, up=up, wide=_unit(sh[:, 0] - sh[:, 1]), head_up=_unit(P("crown") - P("head")),
        head_on=_unit(P("nose") - P("head")),
        lift=s * (((sh - P("chest")[:, None]) * up[:, None]).sum(-1) - about["shoulder"]),
        upper=_unit(el - sh), fore=_unit(wr - el), hand=hand, thumb=_across(th - wr, hand), ball=out, foot=foot,
        knee=bend, fist=np.full((len(p), 2), fist), down=down,
        low=s * wr[..., 2], seat=np.zeros(len(p)))  # fmt: skip


def repeat(a: Acting, times: float) -> Acting:
    """A loop, ``times`` over (its travel goes on)."""
    n = len(a) - 1
    go = a.pel[-1] - a.pel[0]
    turn = a.yaw[-1] - a.yaw[0]
    parts, whole = [], int(np.ceil(times))
    for i in range(whole):
        p = a[: n if i < whole - 1 else n + 1]
        p.pel, p.ball = p.pel + i * go, p.ball + i * go
        p.yaw = p.yaw + i * turn
        parts.append(p)
    return cat(parts)[: round(times * n) + 1]


# -- feet that stay where they stand ----------------------------------------------------------------------------------
def plant(a: Acting, fps: float, start: Acting | None = None) -> Acting:
    """Each foot held at one place for as long as it stands; between two places the correction goes over smoothly, and a
    foot that changes place leaves the floor. ``start``: where the feet are when it begins; a foot that is elsewhere in
    the motion takes a step there first, one foot after the other."""
    a = a[:]
    F = len(a)
    quick = max(3, round(0.30 * fps))
    order = [0, 1]
    if start is not None:
        off = np.linalg.norm(a.ball[0, :, :2] - start.ball[-1, :, :2], axis=1)
        order = [int(k) for k in np.argsort(-off)]
    wait = 1
    for k in order:
        want = a.ball[:, k, :2]
        spots: list[tuple[int, int, np.ndarray]] = []
        for lo, hi in _runs(a.down[:, k]):
            # someone who shuffles without lifting the foot: a place for each stretch it keeps within 5 cm
            f, short = lo, hi - lo < 0.6 * fps  # (a running step is one place, however soft its landing)
            while f <= hi:
                far = np.flatnonzero((np.linalg.norm(want[f : hi + 1] - want[f], axis=1) > 0.05) & (not short))
                e = hi if not len(far) else max(f, f + int(far[0]) - quick)
                spots.append((f, e, np.median(want[f : e + 1], axis=0)))
                f = e + 1 if not len(far) else f + int(far[0]) + 1
        if start is not None:
            here = start.ball[-1, k, :2]
            if spots and spots[0][0] == 0:
                lo, hi, place = spots[0]
                if np.linalg.norm(place - here) < STEP or hi < wait + quick:
                    spots[0] = (lo, hi, here)
                else:
                    spots[0] = (min(hi, wait + quick), hi, place)
                    spots.insert(0, (0, wait, here))
                    wait += quick + 1
            else:
                spots.insert(0, (0, 0, here))
        if not spots:
            continue
        fix = np.zeros((F, 2))
        held = np.zeros(F, bool)
        for lo, hi, place in spots:
            fix[lo : hi + 1] = place - want[lo : hi + 1]
            held[lo : hi + 1] = True
        fix[: spots[0][0]] = fix[spots[0][0]]
        fix[spots[-1][1] :] = fix[spots[-1][1]]
        for (_a, e, was), (n, _b, will) in zip(spots, spots[1:], strict=False):
            if n - e > 1:
                w = smooth(np.arange(1, n - e) / (n - e))[:, None]
                fix[e + 1 : n] = (1 - w) * fix[e] + w * fix[n]
                far = float(np.linalg.norm(will - was))
                rise = min(0.12, 0.02 + 0.2 * far) * np.sin(np.pi * np.arange(1, n - e) / (n - e))
                if far > 0.02:
                    a.ball[e + 1 : n, k, 2] = np.maximum(a.ball[e + 1 : n, k, 2], a.ball[e, k, 2] + rise)
        a.ball[:, k, :2] = want + fix
        a.down[:, k] = held & (a.down[:, k] | False)
    return a


# -- one thing after another ------------------------------------------------------------------------------------------
def _middle(a: Acting, f: int = 0) -> np.ndarray:
    return a.ball[f, :, :2].mean(0)


def follow(was: Acting, a: Acting, fps: float, blend: float) -> Acting:
    """``a`` from where someone (``was``, one frame) stands and faces; its first frame is ``was``. ``blend``: seconds to go
    over into it (longer when the hips have far to go)."""
    a = a.moved(float(was.yaw[0] - a.yaw[0]), (0.0, 0.0, 0.0))
    a = a.moved(0.0, (*(_middle(was) - _middle(a)), 0.0))
    n = max(1.0, fps * max(blend, 0.8 * float(np.linalg.norm(a.pel[0] - was.pel[0]))))
    if len(a) == 1:
        a = a[np.zeros(int(np.ceil(n)) + 1, int)]
    w = smooth(np.arange(len(a)) / n)
    out = mix(was, a, w, skip=("ball", "down"))
    out.ball[..., 2] = (1 - w)[:, None] * was.ball[0, :, 2] + w[:, None] * a.ball[..., 2]
    return plant(out, fps, was)


def stand_at(b: Body, name: str, xy, yaw: float) -> Acting:
    """One frame of standing at ``xy`` facing ``yaw``."""
    a = carry(b, name)[0][0]
    a = a.moved(yaw - float(a.yaw[0]), (0, 0, 0))
    return a.moved(0.0, (*(np.asarray(xy, float)[:2] - a.pel[0, :2]), 0.0))


def _heading(v: np.ndarray) -> np.ndarray:
    """The turn from -Y of level directions."""
    return np.arctan2(v[..., 0], -v[..., 1])


def step_over(b: Body, was: Acting, xy, yaw: float, fps: float, stand: str = "stand") -> Acting:
    """Turning on the spot, or a step or two: to ``xy`` and ``yaw``, ending at ease. A turn is a recorded one; a shift without one,
    small steps, one foot after the other."""
    if abs(yaw - float(was.yaw[-1])) > np.radians(TURN) or len(was) > 1:
        from . import going

        here = was.pel[-1, :2]
        near = np.linalg.norm(np.asarray(xy, float)[:2] - here) < 0.1 * b.leg
        a = going.go(b, going.takes(b, "walk"), was, here if near else xy, yaw, fps, spot=xy)
        return at_ease(b, a, fps, stand)
    yaw0 = float(was.yaw[0])
    turn = yaw - yaw0
    p0, p1 = was.pel[0, :2], np.asarray(xy, float)[:2]
    far = float(np.linalg.norm(p1 - p0))
    rounds = max(1, int(np.ceil(abs(np.degrees(turn)) / 55.0)), int(np.ceil(far / (0.45 * b.leg))))
    size = np.sqrt(b.leg / 0.85)
    swing, gap = 0.36 * size, 0.07 * size
    end = stand_at(b, stand, p1, yaw)
    way = rz(-yaw0) @ np.r_[p1 - p0, 0.0]
    lead = 0 if (turn > 0.15 or (abs(turn) <= 0.15 and way[0] >= 0)) else 1
    total = gap + 2 * rounds * (swing + gap) + 0.1
    t = np.arange(int(np.ceil(total * fps)) + 1) / fps
    go = smooth(t / (total - 0.1))
    a = end[np.zeros(len(t), int)]
    back = yaw0 + turn * go - yaw
    R = rz(back)
    for n in VECTORS:
        if n not in ("pel", "ball"):
            setattr(a, n, np.einsum("fab,f...b->f...a", R, getattr(a, n)))
    a.yaw = yaw + back
    a.pel[:, :2] = p0 + go[:, None] * (p1 - p0)
    a = mix(was, a, smooth(t / 0.45))
    a.yaw = yaw + back
    a.down[:] = True
    rel = end.ball[0, :, :2] - p1
    for i, k in enumerate((lead, 1 - lead)):
        heading0 = float(_heading(was.foot[0, k]))
        out = wrap(float(_heading(end.foot[0, k])) - yaw)  # how far the toes point out
        place, turned = was.ball[0, k, :2], heading0
        a.ball[:, k, :2], a.ball[:, k, 2] = place, b.ball_z
        angle = np.full(len(t), turned)
        for r in range(rounds):
            at = gap + (2 * r + i) * (swing + gap)
            part = (r + 1) / rounds
            there = p0 + part * (p1 - p0) + (rz(turn * (part - 1)) @ np.r_[rel[k], 0.0])[:2]
            to = turned + wrap(yaw0 + turn * part + out - turned)
            u = (t - at) / swing
            w = smooth(u)
            on = u > 0
            a.ball[on, k, :2] = place + w[on, None] * (there - place)
            angle[on] = turned + w[on] * (to - turned)
            mid = (u > 0) & (u < 1)
            high = (0.035 + 0.12 * float(np.linalg.norm(there - place))) * b.leg / 0.85
            a.ball[mid, k, 2] = b.ball_z + high * np.sin(np.pi * u[mid]) ** 1.5
            a.down[mid, k] = False
            place, turned = there, to
        tip = b.pitch - 0.35 * np.clip((a.ball[:, k, 2] - b.ball_z) / 0.06, 0, 1)
        a.foot[:, k] = np.stack([np.cos(tip) * np.sin(angle), -np.cos(tip) * np.cos(angle), np.sin(tip)], -1)
    a.foot[0], a.ball[0, :, 2] = was.foot[0], was.ball[0, :, 2]
    return a


class Path2:
    """A way on the ground by its length: rounded corners, the direction at every point."""

    def __init__(self, points: np.ndarray, soft: float):
        p = np.asarray(points, float)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]
        p = p[keep]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(int(s[-1] / 0.02), 8) + 1
        x = np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, i]) for i in (0, 1)], 1)
        if len(p) > 2:
            k = min(soft / (s[-1] / (n - 1)), n / 4)
            pad = min(n - 1, int(4 * k) + 1)
            y = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2 : -pad - 2 : -1]])
            x = gaussian_filter1d(y, k, axis=0)[pad : pad + n]
        self.x = x
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        self.long = float(self.s[-1])
        d = np.gradient(x, axis=0)
        self.angle = np.unwrap(np.arctan2(d[:, 0], -d[:, 1]))

    def at(self, u) -> tuple[np.ndarray, np.ndarray]:
        """(places, headings); straight on before the start and past the end."""
        u = np.asarray(u, float)
        q = np.stack([np.interp(u, self.s, self.x[:, i]) for i in (0, 1)], -1)
        h = np.interp(u, self.s, self.angle)
        over = np.where(u < 0, u, np.maximum(u - self.long, 0.0))
        return q + over[..., None] * np.stack([np.sin(h), -np.cos(h)], -1), h


def walk(
    b: Body,
    was: Acting,
    points: np.ndarray,
    yaw: float | None,
    fps: float,
    gait: str = "walk",
    speed: float = 1.0,
    spot=None,
) -> Acting:
    """From how someone stands or goes (``was``) along ``points`` (K, 2) to the last of them, ending at ease with the hips over it
    (over ``spot``, if that is a little beside it) and facing ``yaw`` (None: the way they came)."""
    from . import going

    points = np.asarray(points, float).reshape(-1, 2)
    here = was.pel[-1, :2]
    stand = STAND.get(gait, "stand")
    if len(was) == 1 and len(points) == 1 and np.linalg.norm(points[0] - here) < SHORT * b.leg:
        turn = 0.0 if yaw is None else wrap(yaw - float(was.yaw[-1]))
        return step_over(b, was, points[-1] if spot is None else spot, float(was.yaw[-1]) + turn, fps, stand)
    a = going.go(b, going.takes(b, gait), was, points, yaw, fps, speed, spot)
    return at_ease(b, a, fps, stand)


def at_ease(b: Body, a: Acting, fps: float, stand: str) -> Acting:
    """The trunk, head and arms come to rest as in ``stand`` while the feet stop."""
    end = stand_at(b, stand, a.pel[-1, :2], 0.0)
    w = smooth((np.arange(len(a)) - (len(a) - 1)) / (0.7 * fps) + 1.0)
    R = rz(a.yaw)
    for n in ("up", "wide", "head_up", "head_on", "upper", "fore", "hand", "thumb"):
        v, to = getattr(a, n), np.einsum("fab,...b->f...a", R, getattr(end, n)[0])
        k = w.reshape(-1, *([1] * (v.ndim - 1)))
        setattr(a, n, _unit((1 - k) * v + k * to))
    for n in ("lift", "fist", "low"):
        setattr(a, n, (1 - w)[:, None] * getattr(a, n) + w[:, None] * getattr(end, n)[0])
    return a


def chain(parts: list[Acting]) -> Acting:
    """Pieces that each start with the frame the one before ended on."""
    return cat([parts[0], *[p[1:] for p in parts[1:]]])


def seat_spot(b: Body, seat: np.ndarray, yaw: float) -> np.ndarray:
    """Where to stand (hips, on the ground) to sit down with the hips over ``seat`` facing ``yaw``."""
    end = stand_at(b, "stand", (0.0, 0.0), 0.0)
    ahead = -float(end.ball[0, :, 1].mean())
    far = 0.9 * b.thigh + 0.9 * b.sole - ahead
    return np.asarray(seat, float)[:2] + far * np.array([np.sin(yaw), -np.cos(yaw)])


def hips_over(b: Body, height: float) -> float:
    """The hip joints' height of someone sitting on something ``height`` high."""
    return height + 0.05 * b.height


def sit(b: Body, was: Acting, seat: np.ndarray, fps: float) -> Acting:
    """Down onto ``seat`` (x, y, height) from standing before it, facing away from it. The feet hang when it is high."""
    z = hips_over(b, float(seat[2]))
    if z > 1.08 * float(was.pel[0, 2]):
        raise CantMove(f"that seat is {max(float(seat[2]), 0.0):.2f} m high, too high to sit down on")
    if z < b.ankle_z + 0.3 * b.leg:
        raise CantMove(f"that seat is {max(float(seat[2]), 0.0):.2f} m high, too low for the way they sit down")
    c, cfps = carry(b, "sit_down")
    c = c.at(np.arange(0, (len(c) - 1) * fps / cfps * 1.15 + 1e-6) * cfps / fps / 1.15)
    a = follow(was, c, fps, 0.4)
    fall = np.maximum.accumulate(
        np.clip((a.pel[0, 2] - a.pel[:, 2]) / max(float(a.pel[0, 2] - a.pel[-1, 2]), 1e-6), 0, 1)
    )
    a.pel = a.pel + fall[:, None] * (np.array([seat[0], seat[1], z]) - a.pel[-1])
    a.seat = smooth((fall - 0.5) / 0.5)
    hang = max(0.0, z - b.shin - b.ankle_z - 0.35 * b.thigh)  # (thighs may slope down to the knees)
    if hang > 0:
        rise = smooth((fall - 0.6) / 0.4)
        a.ball[..., 2] += (hang * rise)[:, None]
        a.down &= (rise <= 0)[:, None]
    return a


def stay_seated(b: Body, was: Acting, seconds: float, fps: float) -> Acting:
    """Sitting on for ``seconds``, hands to the knees, breathing."""
    c, cfps = carry(b, "sit")
    c = repeat(c, max(seconds * cfps / (len(c) - 1), 1.0))
    c = c.at(np.arange(round(seconds * fps) + 1) * cfps / fps)
    a = follow(was, c, fps, 0.7)
    a.pel = was.pel[0] + 0.0 * a.pel
    a.ball, a.down = np.repeat(was.ball, len(a), 0), np.repeat(was.down, len(a), 0)
    a.foot = np.repeat(was.foot, len(a), 0)
    a.yaw = np.full(len(a), was.yaw[0])
    a.seat = np.ones(len(a))
    return a


def rise(b: Body, was: Acting, fps: float) -> Acting:
    """Up from a seat, to standing at ease."""
    c, cfps = carry(b, "stand_up")
    c = c.at(np.arange(0, (len(c) - 1) * fps / cfps * 1.2 + 1e-6) * cfps / fps / 1.2)
    c = c.moved(float(was.yaw[0] - c.yaw[0]), (0, 0, 0))
    c = c.moved(0.0, (*(_middle(was) - _middle(c)), 0.0))
    up = np.maximum.accumulate(
        np.clip((c.pel[:, 2] - c.pel[0, 2]) / max(float(c.pel[-1, 2] - c.pel[0, 2]), 1e-6), 0, 1)
    )
    a = mix(was, c, smooth(np.arange(len(c)) / (0.4 * fps)), skip=("ball", "down", "pel"))
    a.pel = c.pel + (1 - up)[:, None] * (was.pel[0] - c.pel[0])
    a.ball, a.down = np.repeat(was.ball, len(a), 0), np.ones((len(a), 2), bool)
    a.seat = 1.0 - smooth(up / 0.5)
    floor = smooth(np.arange(len(a)) / (0.3 * len(a)))[:, None]
    a.ball[..., 2] = (1 - floor) * was.ball[..., 2] + floor * b.ball_z
    a.down &= a.ball[..., 2] < b.ball_z + 0.01
    a.foot = mix(was, c, floor[:, 0]).foot
    xy = _middle(a) - (_middle(stand_at(b, "stand", (0, 0), float(a.yaw[-1]))))
    return chain([a, step_over(b, a[-1], xy, float(a.yaw[-1]), fps)])


# -- into poses -------------------------------------------------------------------------------------------------------
def _heels_up(
    b: Body, hips: np.ndarray, ball: np.ndarray, foot: np.ndarray, knee: np.ndarray, down: np.ndarray
) -> np.ndarray:
    """The feet's directions with the heel of a standing foot lifted as far as it takes for the leg to reach it and the
    ankle to bend no further than it can."""
    out = foot.copy()
    turns = np.radians(np.arange(0.0, 56.0, 2.0))
    pitch = np.arcsin(np.clip(foot[..., 2], -1, 1))
    level = _unit(foot * [1.0, 1.0, 0.0])
    for k in (0, 1):
        p = np.maximum(pitch[:, k, None] - turns, np.radians(-88.0))
        d = np.cos(p)[..., None] * level[:, k, None] + np.sin(p)[..., None] * Z
        line = ball[:, k, None] - b.sole * d - hips[:, k, None]
        far = np.linalg.norm(line, axis=2)
        along = (b.thigh**2 - b.shin**2 + far**2) / (2 * far)
        bend = np.sqrt(np.maximum(b.thigh**2 - along**2, 0.0))
        at_knee = along[..., None] * _unit(line) + bend[..., None] * _across(
            np.broadcast_to(knee[:, k, None], line.shape), line
        )
        ankle = np.arccos(np.clip((_unit(at_knee - line) * d).sum(-1), -1, 1))
        ok = (far <= 0.995 * b.leg) & (ankle >= b.sharp)
        n = np.where(ok.any(1), ok.argmax(1), (far / b.leg + np.maximum(b.sharp - ankle, 0.0)).argmin(1))
        lift = np.where(down[:, k], turns[n], 0.0)
        if len(lift) > 1 and lift.any():
            lift = np.maximum(gaussian_filter1d(lift, 1.5, mode="nearest"), np.where(down[:, k], lift, 0.0))
        p = np.maximum(pitch[:, k] - lift, np.radians(-88.0))
        out[:, k] = np.cos(p)[:, None] * level[:, k] + np.sin(p)[:, None] * Z
    return out


def fit(
    b: Body, a: Acting, fps: float, first: tuple[np.ndarray, int] | None = None, going: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(poses (F, D) degrees, roots (F, 4) x, y, z, yaw in degrees, which feet stand (F, 2)) of the character doing ``a``. ``first``: (the pose it is in
    before, frames over which what is left of it goes). ``going``: no leg moves with a jerk, as nobody kicks or leaps."""
    from .core.rig.control import Goal, solve_frames
    from .core.rig.retarget import pelvis_drop

    lim, F, ix = b.lim, len(a), b.ix
    G = lambda j, chain, weight=1.0, offset=(0.0, 0.0, 0.0): Goal(
        j, (0.0, 0.0, 0.0), (float(offset[0]), float(offset[1]), float(offset[2])), None, weight, chain
    )  # noqa: E731
    R = rz(a.yaw)
    pel = a.pel.copy()
    T = pelvis_turn(a.tilt)
    side = np.einsum("fab,kb->fka", R @ T, b.hips - b.pelvis)
    hips = pel[:, None] + side
    soles = _heels_up(b, hips, a.ball, a.foot, a.knee, a.down)
    ankle = a.ball - b.sole * soles
    held = a.down | (a.ball[..., 2] < b.ball_z + 0.04)
    far = np.where(
        held[..., None], ankle, hips - [0.0, 0.0, 0.5 * b.leg]
    )  # a foot in the air doesn't pull the body down
    pel[:, 2] -= pelvis_drop(hips, far, np.full(2, 0.997 * b.leg))
    pel[:, 2] += (1.0 - a.seat) * _room(b, pel[:, None] + side, ankle, a.down)
    mid = b.root + T @ (b.pelvis - b.root)  # between the hip joints, in the body's space
    root = pel - np.einsum("fab,fb->fa", R, mid)
    loc = lambda x: np.einsum("fba,f...b->f...a", R, x - root.reshape(F, *([1] * (x.ndim - 2)), 3))  # noqa: E731  world to body
    turn = lambda v: np.einsum("fba,f...b->f...a", R, v)  # noqa: E731
    Q = np.zeros((F, lim.D))
    at_root = b.R0[ix["root"]]
    b.set_ball(Q, "root", at_root.T @ T @ at_root)

    def go(goals, targets, iters=16, at=None, cost=None):
        """Solve all frames, or the frames ``at`` (``cost``: what the last call returned for the others)."""
        nonlocal Q
        T = np.stack(targets, 1)
        at = np.arange(F) if at is None else at
        cost = np.zeros(F) if cost is None else cost
        w = np.array([g.weight for g in goals])
        if len(at):
            Q[at], err = solve_frames(lim, goals, T[at], Q[at], iters=iters, tol=5e-4, slide="joints")
            cost[at] = (err**2 * w).sum(1)
        moving = set()
        for g in goals:
            j = ix[g.joint]
            for _ in range(g.chain + 1):
                moving.add(j)
                j = int(lim.parents[j])
        mine = [i for i, (j, _d) in enumerate(lim.dofs) if ix[j] in moving]
        for _ in range(8):  # a frame that stuck at a limit on its way tries again from its neighbours
            near = np.minimum(np.r_[np.inf, cost[:-1]], np.r_[cost[1:], np.inf])
            bad = np.flatnonzero(cost > 4 * near + 1e-5)
            if not len(bad):
                break
            src = np.array(
                [min((f for f in (f - 1, f + 1) if 0 <= f < F), key=lambda g: float(cost[int(g)])) for f in bad]
            )
            q0 = Q[bad]
            q0[:, mine] = Q[src][:, mine]  # (the rest of the body stays this frame's)
            q2, e2 = solve_frames(lim, goals, T[bad], q0, iters=iters, tol=5e-4, slide="joints")
            c2 = (e2**2 * w).sum(1)
            won = c2 < 0.9 * cost[bad]
            Q[bad[won]], cost[bad[won]] = q2[won], c2[won]
            if not won.any():
                break
        return cost

    def even(joints, sigma):
        """The solved angles of these joints without the solver's own jitter (kept inside the limits)."""
        nonlocal Q
        if F < 5:
            return
        cols = [k for k, (j, _d) in enumerate(lim.dofs) if j in joints]
        new = Q.copy()
        new[:, cols] = gaussian_filter1d(Q[:, cols], sigma, axis=0, mode="nearest")
        ok = np.asarray(lim.allowed(new)).reshape(-1)
        Q = np.where(ok[:, None], new, Q)

    # the trunk, from the pelvis up
    up, wide = turn(a.up), turn(a.wide)
    over = T[:, :, 2]
    lean = np.arccos(np.clip((up * over).sum(1), -1, 1))
    most = np.radians(MOST_LEAN)
    back = np.where((lean > most)[:, None], np.sin(most) * _across(up, over) + np.cos(most) * over, up)
    short = _least_turn(up, back)  # head and shoulder line go along with the lean the back can't do
    up, wide = back, np.einsum("fab,fb->fa", short, wide)
    x = _across(wide, up)
    frame = np.stack([x, np.cross(up, x), up], -1)
    long = np.full(F, b.back)
    outs = []
    goals = [G("c_neck", 4)]
    for k, s in enumerate(SIDES):
        j = ix[f"{s}_clavicle"]
        goals.append(G(f"{s}_clavicle", 4, 0.4, b.R0[j].T @ (b.shoulders[k] - b.t0[j])))
        outs.append(b.shoulders[k] - b.neck)
    for _ in range(2):
        neck = mid + long[:, None] * up
        go(goals, [neck, *[neck + frame @ o for o in outs]], 12)
        got = lim.world(Q, joints=[ix["c_neck"]])[1][:, ix["c_neck"]]
        long = np.linalg.norm(got - mid, axis=1)  # a bent back is shorter from end to end
    even({f"c_spine{i}" for i in range(4)}, 0.8)
    # the head
    h = ix["c_head"]
    crown = np.einsum("fab,fb->fa", short, turn(a.head_up))
    on = _across(np.einsum("fab,fb->fa", short, turn(a.head_on)), crown)
    top, face = b.R0[h].T @ Z * 0.15, b.R0[h].T @ [0.0, -0.15, 0.0]
    kids = [n for n, j in ix.items() if int(lim.parents[j]) == h]
    c = kids[0]  # a joint the head carries: its place is turned by neck and head
    j = ix[c]
    lead = b.R0[j].T @ b.R0[h]
    base = b.R0[j].T @ (b.t0[h] - b.t0[j])
    for _ in range(2):
        t = lim.world(Q, joints=[h])[1][:, h]
        go([G(c, 2, 1.0, base + lead @ face), G(c, 2, 0.7, base + lead @ top)], [t + 0.15 * on, t + 0.15 * crown], 12)
    even({"c_neck", "c_head"}, 0.8)
    # shoulders, arms and hands
    out_by = np.zeros((F, 2, 3, 3))  # how far each upper arm, forearm and whole arm is turned out of the trunk

    def arm(k):
        """Turn an arm's bones the way the recording has them."""
        upper, fore, hand, thumb = (turn(v[:, k]) for v in (a.upper, a.fore, a.hand, a.thumb))
        if out_by[:, k].any():  # the elbow goes out, the hand stays where it was as far as the trunk lets it
            elbow, wrist = b.arm * upper, b.arm * upper + b.forearm * fore
            elbow = b.arm * np.einsum("fab,fb->fa", _turned(out_by[:, k, 0]), upper)
            to = _turned(out_by[:, k, 1]) @ aimed(fore, wrist - elbow)
            whole = _turned(out_by[:, k, 2])
            fore, hand, thumb = (np.einsum("fab,fb->fa", whole @ to, x) for x in (fore, hand, thumb))
            upper = np.einsum("fab,fb->fa", whole, _unit(elbow))
        b.set_arm(Q, k, upper, fore, hand, _across(thumb, hand), fps)

    for k, s in enumerate(SIDES):
        s3, sh = ix["c_spine3"], ix[f"{s}_uparm"]
        rw, t = lim.world(Q, joints=[sh])
        axis = rw[:, s3] @ (b.R0[s3].T @ Z)
        go([G(f"{s}_uparm", 1)], [t[:, sh] + np.clip(a.lift[:, k], -0.02, 0.07)[:, None] * axis], 6)
        arm(k)
        if a.fist[:, k].any():
            bend = {}
            for f in ("index", "middle", "ring", "pinky"):
                for i, deg in enumerate(FIST):
                    if (n := b.dof.get((f"{s}_{f}{i + 1}", "flexion"))) is not None:
                        bend[n] = deg * a.fist[:, k]
            Q = _set(lim, Q, bend)
    even({f"{s}_{n}" for s in SIDES for n in ARMS}, 0.8)

    # hands meant for something near the floor: knees bend until they get there
    t = lim.world(Q, joints=[ix["l_wrist"], ix["r_wrist"]])[1][:, [ix["l_wrist"], ix["r_wrist"]], 2] + root[:, 2:3]
    sink = (np.clip((0.55 * b.leg - a.low) / (0.2 * b.leg), 0.0, 1.0) * np.maximum(t - a.low, 0.0)).max(1)
    sink = np.minimum(sink, np.maximum(pel[:, 2] - b.ankle_z - 0.58 * b.leg, 0.0))
    if sink.max() > 0.01:
        n = max(1, round(0.12 * fps))
        sink = (
            gaussian_filter1d(maximum_filter1d(sink, 2 * n + 1, mode="nearest"), n, mode="nearest") if F > 1 else sink
        )
        pel[:, 2] -= sink
        root[:, 2] -= sink
    # the legs, and where they can't get to a place a foot stands on (hips bent deep need the feet wider apart), that
    # place moves to where they can
    balls_at = a.ball.copy()
    bare, down = Q, a.down.copy()
    costs: dict[str, np.ndarray] = {}
    was_at = np.full((F, 2, 7), np.nan)
    for turn_ in range(TRIES):
        ankle = balls_at - b.sole * soles
        ankles, balls = loc(ankle), loc(balls_at)
        foot, knees = turn(soles), turn(a.knee)
        now_at = np.concatenate([ankles, balls, down[..., None]], -1)
        new = np.flatnonzero(~(np.abs(now_at - was_at).max((1, 2)) < 1e-5))  # the others are solved already
        was_at = now_at
        Q = Q.copy()
        Q[new] = bare[new]
        for k, s in enumerate(SIDES):
            hip = mid + T @ (b.hips[k] - b.pelvis)
            d = ankles[:, k] - hip
            n = np.linalg.norm(d, axis=1)
            along = (b.thigh**2 - b.shin**2 + n**2) / (2 * np.maximum(n, 1e-6))
            bend = np.sqrt(np.maximum(b.thigh**2 - along**2, 0.0))
            knee = hip + along[:, None] * _unit(d) + bend[:, None] * _across(knees[:, k], d)
            # start from the knee and hip angles the leg's length asks for: from straight legs a deep bend gets stuck on the way
            bent = 180.0 - np.degrees(
                np.arccos(np.clip((b.thigh**2 + b.shin**2 - n**2) / (2 * b.thigh * b.shin), -1, 1))
            )
            th = _unit(knee - hip)
            th = np.einsum("fba,fb->fa", T, th)  # as the pelvis sees it
            lifted = np.degrees(np.arctan2(-th[:, 1], -th[:, 2])) - b.front
            Q[new] = _set(lim, Q[new], {b.dof[f"{s}_lowleg", "flexion"]: (bent - b.bent)[new],
                                        b.dof[f"{s}_upleg", "flexion"]: lifted[new]})  # fmt: skip
            flat = _unit(np.cross(Z, foot[:, k]))
            jb = ix[f"{s}_ball"]
            rest = b.t0[jb] - b.t0[ix[f"{s}_talocrural"]]
            out = _unit(np.cross(Z, rest))
            costs[s] = go([G(f"{s}_talocrural", 2, 0.25), G(f"{s}_ball", 4), G(f"{s}_lowleg", 1, 0.02), G(f"{s}_ball", 4, 0.1, b.R0[jb].T @ (0.06 * out))],
                          [ankles[:, k], balls[:, k], knee, balls[:, k] + 0.06 * flat], 20, new, costs.get(s))  # fmt: skip
            # the ball of a standing foot counts most: where the ankle can't bend that far, the heel comes up
            sole_first = [G(f"{s}_ball", 4), G(f"{s}_talocrural", 2, 0.004), G(f"{s}_lowleg", 1, 0.004)]
            want = np.stack([balls[:, k], ankles[:, k], knee], 1)

            def missed(q, at, jb=jb, want=want):
                return np.linalg.norm(lim.world(q, joints=[jb])[1][:, jb] - want[at, 0], axis=1)

            miss = np.where(down[:, k], missed(Q, np.arange(F)), 0.0)
            off = np.flatnonzero(miss > 0.001)
            if len(off):
                Q[off], _ = solve_frames(lim, sole_first, want[off], Q[off], iters=16, tol=3e-4, slide="joints")
                miss[off] = missed(Q[off], off)
            legs_of = [i for i, (j, _d) in enumerate(lim.dofs) if j[:2] == f"{s}_" and j[2:] in LEGS]
            for _ in range(12):  # a leg stuck at a limit on its way: from the leg of the frame beside it
                stuck = np.flatnonzero(miss > 0.004)
                near = np.stack([np.where(stuck > 0, miss[stuck - 1], np.inf),
                                 np.where(stuck < F - 1, miss[np.minimum(stuck + 1, F - 1)], np.inf)])  # fmt: skip
                go_on = near.min(0) < 0.5 * miss[stuck]
                stuck, src = stuck[go_on], (stuck + np.where(near[0] <= near[1], -1, 1))[go_on]
                if not len(stuck):
                    break
                q2 = Q[stuck]
                q2[:, legs_of] = Q[src][:, legs_of]
                q2, _ = solve_frames(lim, sole_first, want[stuck], q2, iters=16, tol=3e-4, slide="joints")
                m2 = missed(q2, stuck)
                won = m2 < 0.7 * miss[stuck]
                Q[stuck[won]], miss[stuck[won]] = q2[won], m2[won]
                if not won.any():
                    break
            dof = b.dof.get((f"{s}_ball", "flexion"))
            if dof is not None:  # the toes stay on the floor while the heel is up
                pitch = np.degrees(b.pitch - np.arcsin(np.clip(soles[:, k, 2], -1, 1)))
                low = np.clip(1.0 - (a.ball[:, k, 2] - b.ball_z) / 0.05, 0.0, 1.0)
                Q[new] = _set(lim, Q[new], {dof: (b.toes * pitch * low)[new]})
        if turn_ == TRIES - 1:
            break
        again, higher = _give_way(b, down, a.yaw, balls_at, a.ball, soles, Q, root, fps, first is not None)
        if not again:
            break
        if higher.any():
            rises, drops = (maximum_filter1d(np.maximum(x, 0.0), 7, mode="nearest") for x in (higher, -higher))
            higher = gaussian_filter1d(rises - drops, 2, mode="nearest")
            higher *= 1.0 - a.seat
            pel[:, 2] += higher
            root[:, 2] += higher
    # a leg in the air that got stuck at a limit for a frame or two jumps there: the frames around it lead over instead
    if going and F > 5:
        n = fps / 30.0
        for k, s in enumerate(SIDES):
            cols = [i for i, (j, _d) in enumerate(lim.dofs) if j[:2] == f"{s}_" and j[2:] in LEGS]
            jerk = np.zeros(F)
            jerk[1:-1] = np.abs(np.diff(Q[:, cols], 2, axis=0)).max(1) * n
            w = maximum_filter1d((jerk > JERK).astype(float), 2 * round(3 * n) + 1, mode="nearest")
            at = root[:, None, :3] + np.einsum(
                "fab,fkb->fka", R, lim.world(Q, joints=[ix[f"{s}_ball"]])[1][:, [ix[f"{s}_ball"]]]
            )
            off = np.linalg.norm(at[:, 0] - balls_at[:, k], axis=1) > 0.02
            w *= maximum_filter1d(off.astype(float), 2 * round(3 * n) + 1, mode="nearest")
            w[down[:, k]] = 0.0
            if w.any():  # (standing feet stay exactly where they are)
                w = np.minimum(w, distance_transform_edt(~down[:, k]) / (2.0 * n)) if down[:, k].any() else w
                jb = ix[f"{s}_ball"]
                low = lambda q, jb=jb: root[:, 2] + lim.world(q, joints=[jb])[1][:, jb, 2]  # noqa: E731
                floor = np.minimum(low(Q), b.ball_z) - 0.004
                for _ in range(6):  # (more than once: the limits don't let it go all the way at once)
                    q = Q.copy()
                    q[:, cols] += w[:, None] * (
                        gaussian_filter1d(Q[:, cols], 1.2 * n, axis=0, mode="nearest") - Q[:, cols]
                    )
                    q = _inside(lim, q, Q)
                    # and not where that would take the foot through the floor
                    Q = np.where((low(q) < floor)[:, None], Q, q)
    # arms go out of the trunk last: what is in their way are the hips and thighs too, where the legs have put them
    best: list = [None, None]  # per arm (how far it is in, its angles)
    hit = [0, 1]
    for turn_ in range(ROOM_TRIES + 1 if b.room is not None and ROOM_TRIES else 0):
        more, inside = b.room.turns(Q, turn_ > 0, tuple(hit))  # what an elbow can't do, the whole arm does
        for k in tuple(hit):
            mine = [i for i, (j, _d) in enumerate(lim.dofs) if j[:2] == f"{SIDES[k]}_" and j[2:] in ARMS]
            bad = float((inside[:, k] ** 2).sum())
            if best[k] is None or bad < best[k][0]:
                best[k] = bad, mine, Q[:, mine].copy()
            if inside[:, k].max() < 0.002:
                hit.remove(k)
        if not hit or turn_ == ROOM_TRIES:
            break
        for k in hit:
            for i in range(3):
                out_by[:, k, i] = limited(_joined(steady(more[:, k, i], fps), out_by[:, k, i]))
            arm(k)
        even({f"{SIDES[k]}_{n}" for k in hit for n in ARMS}, 0.8)
    for _bad, mine, q in filter(None, best):
        Q[:, mine] = q
    if first is not None:
        q0, n = first
        rest = np.asarray(q0, float).reshape(-1) - Q[0]
        w = 1.0 - smooth(np.arange(F) / max(n, 1))
        legs = np.array([j == "root" or j[2:] in LEGS for j, _d in lim.dofs])
        was = Q.copy()
        Q = _inside(lim, Q + w[:, None] * np.where(legs, 0.0, rest), was)
        Q[0] = (
            np.where(legs, Q[0], np.asarray(q0, float).reshape(-1)) if lim.allowed(np.where(legs, Q[0], q0)) else Q[0]
        )
    return Q, np.concatenate([root, np.degrees(a.yaw)[:, None]], 1), down


def _room(b: Body, hips: np.ndarray, ankle: np.ndarray, down: np.ndarray) -> np.ndarray:
    """(F,) how much higher the hips must be for the knees to bend no further than they can over a standing foot."""
    flat = np.linalg.norm((hips - ankle)[..., :2], axis=-1)
    need = np.sqrt(np.maximum(b.least**2 - flat**2, 0.0)) - (hips - ankle)[..., 2]
    need = np.where(down, np.clip(need, 0.0, 0.25 * b.leg), 0.0).max(1)
    if need.max() <= 0 or len(need) < 2:
        return need
    return np.maximum(gaussian_filter1d(maximum_filter1d(need, 5, mode="nearest"), 2, mode="nearest"), need)


def _give_way(b: Body, down: np.ndarray, yaw: np.ndarray, ball: np.ndarray, first: np.ndarray, soles: np.ndarray,
              Q: np.ndarray, root: np.ndarray, fps: float, pinned: bool) -> tuple[bool, np.ndarray]:  # fmt: skip
    """What to change where the solved legs miss a place in ``ball`` (F, 2, 3) a foot stands on by more than ``MISS``: at the
    end of a step the foot leaves earlier, also where it can't face as ``soles`` (F, 2, 3) say (``down``), else the place moves to where the foot did get (``ball``; at most 20 cm from ``first``), and a body
    down too low comes up. Returns (anything changed, metres (F,) for the body to come up, or down). ``pinned``: the feet stood there before, so a
    foot steps over instead."""
    names = [b.ix[f"{s}_{j}"] for j in ("ball", "upleg", "talocrural") for s in SIDES]
    t = b.lim.world(Q, joints=names)[1][:, names]
    straight = np.linalg.norm(t[:, 2:4] - t[:, 4:6], axis=2) > 0.995 * b.leg
    faces = np.einsum("fab,fkb->fka", rz(yaw), t[:, :2] - t[:, 4:6])
    askew = np.cos(_heading(faces) - _heading(soles)) < np.cos(np.radians(ASKEW))
    t = t[:, :2]
    got = np.einsum("fab,fkb->fka", rz(yaw), t) + root[:, None]
    quick, moved = max(3, round(0.30 * fps)), False
    F = len(ball)
    up, sink = np.zeros(F), np.zeros(F)
    low = root[:, 2] + b.pelvis[2] < b.ankle_z + 0.97 * b.leg
    for k in (0, 1):
        off = (got - ball)[:, k]
        miss = np.linalg.norm(off, axis=1)
        under = np.maximum(b.ball_z - 0.004 - got[:, k, 2], 0.0)
        missed = np.where(down[:, k], 1.5 * (miss - MISS), 0.0)
        up = np.maximum(up, np.where(low, np.maximum(missed, 1.5 * under), 0.0))
        over = np.where(down[:, k], np.where(straight[:, k], miss, got[:, k, 2] - ball[:, k, 2]), 0.0)  # legs too short to stand there from this high
        sink = np.maximum(sink, np.where(over > MISS, 1.2 * over, 0.0))
        for lo, hi in _runs(down[:, k]):
            edge = min(quick, (hi - lo) // 2)
            for f, way, inside in ((hi, -1, hi < F - 1), (lo, 1, lo > 0)):
                n = 0
                while inside and n < edge and (miss[f] > MISS or askew[f, k]):
                    down[f, k] = False
                    moved = True
                    n, f = n + 1, f + way
        fix, held = np.zeros((F, 2)), []
        for lo, hi in _runs(down[:, k]):
            aside = np.linalg.norm(off[lo : hi + 1, :2], axis=1)
            bad = lo + np.flatnonzero(aside > max(MISS, 0.7 * aside.max()))
            by = np.median(off[bad, :2], axis=0) if len(bad) else np.zeros(2)
            so_far = ball[lo, k, :2] - first[lo, k, :2]
            whole = so_far + by
            by = whole * min(1.0, 0.20 / max(float(np.linalg.norm(whole)), 1e-9)) - so_far
            by = by if np.linalg.norm(by) > 0.002 else np.zeros(2)
            if pinned and lo == 0 and by.any():
                f = int(np.argmax(miss[: hi + 1] > MISS))
                f = min(max(f, quick + 1), hi)
                n = np.arange(quick + 1)[-f - 1 :] / quick
                fix[f + 1 - len(n) : f + 1] = smooth(n)[:, None] * by
                ball[f + 1 - len(n) : f + 1, k, 2] += min(0.05, 0.02 + 0.2 * np.linalg.norm(by)) * np.sin(np.pi * n)
                down[f + 2 - len(n) : f, k] = False
                held += [(0, max(f - quick, 0), np.zeros(2)), (f, hi, by)]
            else:
                held.append((lo, hi, by))
            moved |= bool(by.any())
        if not held:
            continue
        knots = np.array([x for lo, hi, _by in held for x in (lo, hi + 1e-3)])
        val = np.repeat(np.array([by for _lo, _hi, by in held]), 2, 0)
        path = np.stack([np.interp(np.arange(F), knots, val[:, i]) for i in (0, 1)], 1)
        ball[:, k, :2] += np.where(fix.any(1)[:, None], fix, path)
    up = np.where(up > 0, up, -sink)
    return moved or bool(up.any()), up


MISS = 0.006  # metres
ASKEW = 8.0  # degrees
TRIES = 7  # rounds of finding places the feet can stand
JERK = 14.0  # degrees a frame that an angle of a leg changes its speed by at most; more is the solver jumping
ARMS = ("clavicle", "uparm", "lowarm", "wrist")
ROLL_HAND = 0.002  # how much a hand says about its upper arm's roll, beside the square of the elbow's bend (its sine)
ROLL_REST = 0.02  # and the roll it has at rest
ROLL_EVEN = 0.4  # how much an even roll counts from frame to frame
ROLL_ROUNDS = 60  # solving that
ROOM_TRIES = 4  # rounds of turning the arms out of the trunk
LEGS = ("upleg", "lowleg", "talocrural", "subtalar", "ball")


def _inside(lim, Q: np.ndarray, safe: np.ndarray) -> np.ndarray:
    """``Q`` where the limits allow it, else as far from the allowed ``safe`` towards it as they do."""
    out, left = safe.copy(), np.arange(len(Q))
    for part in (1.0, 0.75, 0.5, 0.25):
        if not len(left):
            break
        c = safe[left] + part * (Q[left] - safe[left])
        ok = np.asarray(lim.allowed(c)).reshape(-1)
        out[left[ok]] = c[ok]
        left = left[~ok]
    return out


def _set(lim, Q: np.ndarray, values: dict[int, np.ndarray]) -> np.ndarray:
    new = Q.copy()
    for k, v in values.items():
        new[:, k] = np.clip(v, lim.range_lo[k], lim.range_hi[k])
    return _inside(lim, new, Q)
