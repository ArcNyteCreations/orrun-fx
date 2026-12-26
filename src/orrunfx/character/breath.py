# SPDX-License-Identifier: GPL-3.0-or-later
"""Breathing (docs/POSING.md, "Breathing"): what a person's lungs do on top of any pose or motion, and what that does to the body.

One number leads: ``effort``, 0 asleep, 0.25 calm, 0.5 working, 0.75 winded, 1 gasping. It says how often and how deep they breathe,
how much of it goes to the chest, and how much the collarbones, the back, the mouth and the nostrils take part. It can be keyed
(the channel ``breath:effort``), and so can the other dials. The settings are ``Character.rig["breath"]``; {} is no breathing.

What is measured, and from where:
* breaths a minute, 14 to 15 at rest: Kaneko 2012 (Respir Care 57:1442), Ragnarsdottir 2006 (Respiration 73:48); 47 after hard
  exercise and the time in and out: Physiol Rep 2017 (PMC5309576, table 5); 27 to 60 with litres a breath from 45 % to 100 % of the
  hardest exercise: PMC4405754, table 3
* how far chest and belly travel in a quiet breath, sitting: Takashima 2017 (J Phys Ther Sci 29:29, table 3). Upper chest 1.9 mm
  forward and 1.9 up, lower breastbone 2.8 and 2.6, side of the ribs 1.0 out, belly 4.8 forward
* the volume the skin gains is the air breathed: the fields below are scaled so that it is, on any body."""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any

import numpy as np

CHANNEL = "breath:"
DIALS = {"effort": (0.25, 0.0, 1.0), "speed": (1.0, 0.25, 4.0), "depth": (1.0, 0.0, 3.0), "chest": (0.0, -1.0, 1.0)}  # usual, least, most; each may be keyed
PLAIN = {"uneven": (0.35, 0.0, 1.0), "body": (1.0, 0.0, 3.0), "face": (1.0, 0.0, 3.0), "tiring": (1.0, 0.1, 50.0)}  # these are not keyed
SWITCHES = ("on", "running", "hands")  # breathing at all; effort from how hard they have been running; hands that rest on something
MARKS = ("holds", "sighs")
WORDS = {0.0: "Asleep", 0.25: "Calm", 0.5: "Working", 0.75: "Winded", 1.0: "Gasping"}

EFFORT = (0.0, 0.25, 0.5, 0.75, 1.0)
RATE = (13.0, 14.5, 25.0, 38.0, 54.0)  # breaths a minute
LITRES = (0.40, 0.50, 1.40, 2.30, 2.50)  # a breath, for someone 1.73 m tall
IN = (0.40, 0.43, 0.45, 0.47, 0.49)  # the share of a breath that goes in
REST = (0.20, 0.10, 0.02, 0.0, 0.0)  # the share they wait after breathing out
CHEST = (0.45, 0.52, 0.57, 0.62, 0.65)  # the share the ribs make room for; the belly the rest
OUT = (0.0, 0.0, 0.15, 0.30, 0.38)  # [litres] pushed out past the usual rest by the belly's muscles
JAW = (0.0, 0.0, 0.03, 0.17, 0.30)  # jawOpen on average, and what one breath adds
JAW_BREATH = (0.0, 0.0, 0.01, 0.05, 0.09)
FLARE = (0.0, 0.0, 0.25, 0.8, 1.0)  # of the nostrils' widest, while breathing in
WIDEST = 0.0018  # [m] each side
SHOULDERS = (0.0, 0.0, 0.8, 3.0, 5.0)  # degrees the neck's muscles lift the collarbones, on top of what the ribs do
COLLAR = 1.5  # degrees a collarbone rises for a litre in the chest
BACK = 1.6  # degrees the upper back straightens for a litre in the chest
HEAD = 0.75  # the share of the back's turn the head doesn't follow
TALL = 1.73  # [m]
LAG = 0.07  # [s] the ribs follow the belly
SPEAK = (0.9, 0.42)  # [litres] before a phrase, and [s] at most to take it
GAP = 0.28  # [s] of quiet in a line in which they breathe
SIGH = 2.4  # times a calm breath
STEP = 0.25  # [s] between the looks at how fast they go
TIRE, RECOVER = 45.0, 60.0  # [s] breathing takes to catch up with the running, and to calm down again
BEST = 45.0  # [ml of oxygen a minute and kilogram] a fit adult's most
KEPT = 24


def checked(v: Any) -> dict:
    """A checked copy of the settings; only what differs from the usual, {} when there is nothing to keep."""
    if not v:
        return {}
    if not isinstance(v, dict):
        raise ValueError(f"rig breath is a dict, got {type(v).__name__}")
    known = (*SWITCHES, *DIALS, *PLAIN, *MARKS)
    if set(v) - set(known):
        raise ValueError(f"rig breath has no {sorted(set(v) - set(known))[0]!r}; it has {', '.join(known)}")
    out: dict[str, Any] = {}
    for k in SWITCHES:
        if not isinstance(v.get(k, False), bool):
            raise ValueError(f"rig breath {k} is true or false, got {v[k]!r}")
        if v.get(k):
            out[k] = True
    for k, (usual, lo, hi) in {**DIALS, **PLAIN}.items():
        x = v.get(k, usual)
        if isinstance(x, bool) or not isinstance(x, int | float) or not lo <= x <= hi:
            raise ValueError(f"rig breath {k} is {lo:g} to {hi:g}, got {x!r}")
        if x != usual:
            out[k] = float(x)
    holds = []
    for h in v.get("holds") or ():
        if not isinstance(h, list | tuple) or len(h) != 3 or not float(h[0]) < float(h[1]) or h[2] not in ("full", "empty"):
            raise ValueError(f"rig breath holds are [start frame, end frame, 'full' or 'empty'], got {h!r}")
        holds.append([float(h[0]), float(h[1]), h[2]])
    holds.sort()
    if any(a[1] > b[0] for a, b in zip(holds, holds[1:], strict=False)):
        raise ValueError("rig breath holds may not overlap")
    if holds:
        out["holds"] = holds
    if v.get("sighs"):
        out["sighs"] = sorted({float(x) for x in v["sighs"]})
    return out


def rescaled(b: dict, f: float) -> dict:
    """The same with its frames ``f`` times as far along."""
    out = dict(b)
    if "holds" in b:
        out["holds"] = [[x * f, y * f, k] for x, y, k in b["holds"]]
    if "sighs" in b:
        out["sighs"] = [x * f for x in b["sighs"]]
    return out


def word(effort: float) -> str:
    """Calm, Winded...: the nearest in plain words."""
    return WORDS[min(WORDS, key=lambda e: abs(e - effort))]


def rate(effort: float) -> float:
    """Breaths a minute."""
    return float(np.interp(effort, EFFORT, RATE))


def settings(c) -> dict:
    """The character's breathing, or {} when it is off."""
    b = (getattr(c, "rig", None) or {}).get("breath") or {}
    return b if b.get("on") else {}


def dial(c, name: str, t: float) -> float:
    """A dial's value at ``t`` seconds: its channel when it is keyed, else its setting."""
    from ..anim.curve import value_at
    from .drivers import value

    usual, lo, hi = DIALS[name]
    ch = c.channels.get(CHANNEL + name)
    v = value(c, CHANNEL + name, t * float(c.fps))
    if v is None:
        v = float(value_at(ch, t * float(c.fps))) if ch else float(((c.rig or {}).get("breath") or {}).get(name, usual))
    return min(max(v, lo), hi)


# -- how hard they have been going --------------------------------------------------------------------------------------
def needs(speed) -> np.ndarray:
    """The effort that going at ``speed`` [m/s] asks for in the end (ACSM's oxygen cost of walking and running on the flat)."""
    v = np.asarray(speed, float) * 60
    run = np.clip((np.asarray(speed, float) - 1.8) / 0.5, 0, 1)
    share = np.clip((3.5 + (0.1 + 0.1 * run) * v) / BEST, 0, 1.15)
    return np.interp(share, [3.5 / BEST, 0.3, 0.5, 0.8, 1.05], [0.25, 0.36, 0.5, 0.75, 1.0])


def _ran(c, until: float, tiring: float) -> np.ndarray:
    """Effort every ``STEP`` seconds from the body's speed over the ground."""
    from ..solvers.character import root_at

    t = np.arange(0.0, until + 2 * STEP, STEP)
    at = np.array([(root_at(c, x) or (0.0,) * 4)[:2] for x in t])
    want = needs(np.linalg.norm(np.gradient(at, STEP, axis=0), axis=1))
    out, now = np.empty(len(t)), 0.25
    for i, w in enumerate(want):
        now += (w - now) * (1 - np.exp(-STEP * tiring / (TIRE if w > now else RECOVER)))
        out[i] = now
    return out


# -- when they breathe -----------------------------------------------------------------------------------------------------
def phrases(x, rate: float) -> list[tuple[float, float]]:
    """[s] from where to where someone speaks in one go: a recording cut where it is quiet long enough to breathe."""
    from .talk import RATE as READINGS
    from .talk import loudness

    x = np.asarray(x, float)
    e = loudness(x.mean(1) if x.ndim == 2 else x, rate)
    if not len(e) or e.max() <= 0:
        return []
    on = np.flatnonzero(e > 0.06 * e.max()) / READINGS
    if not len(on):
        return []
    cut = np.flatnonzero(np.diff(on) > GAP)
    return [(float(a), float(b)) for a, b in zip(on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]], strict=True)]


_LINES: dict[tuple, list] = {}


def _spoken(c) -> list[tuple[float, float]]:
    import os

    from ..audio import wav

    out = []
    for x in c.speech:
        try:
            key = (x["sound"], os.path.getmtime(x["sound"]))
            if key not in _LINES:
                _LINES[key] = phrases(*wav.read(x["sound"]))
        except (OSError, ValueError):  # the recording is gone: what plays it says so
            continue
        out += [(a + x["start"] / c.fps, b + x["start"] / c.fps) for a, b in _LINES[key]]
    out.sort()
    joined: list[tuple[float, float]] = []
    for a, b in out:
        if joined and a - joined[-1][1] < GAP:
            joined[-1] = (joined[-1][0], max(b, joined[-1][1]))
        else:
            joined.append((a, b))
    return joined


def _in(s):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(s, 0, 1))


def _out(s, effort: float):
    """0 .. 1 of the way out: calm, the lungs empty by themselves, fast and then slowly; hard at work they are pushed."""
    s = np.clip(s, 0, 1)
    k = 3.4
    by_itself = (1 - np.exp(-k * s**1.35)) / (1 - np.exp(-k))
    w = np.clip((effort - 0.3) / 0.3, 0, 1)
    return (1 - w) * by_itself + w * _in(s)


class Track:
    """Every breath of a shot. ``at(t)`` [litres over the usual rest, effort, how much they are speaking 0..1]."""

    def __init__(self, c, tall: float = TALL):
        self.c, self.b = c, settings(c)
        self.size = (tall / TALL) ** 3
        self.speech = _spoken(c) if c.speech else []
        fps = float(c.fps)
        self.marks = [(a, b, "speak") for a, b in self.speech]
        self.marks += [(a / fps, b / fps, k) for a, b, k in self.b.get("holds", ()) if not any(a / fps < q and p < b / fps for p, q in self.speech)]
        self.marks += [(x / fps, x / fps, "sigh") for x in self.b.get("sighs", ()) if not any(a <= x / fps <= b for a, b, _k in self.marks)]
        self.marks.sort()
        self.said = list(self.marks)
        self.ran = np.zeros(0)
        self.parts: list[tuple] = []  # (from, to, litres at the start, at the end, shape, effort)
        self.now, self.level, self.count = 0.0, self._empty(self.effort(0.0), 0.0), 0
        self.starts: list[float] = []

    def effort(self, t: float) -> float:
        e = dial(self.c, "effort", t)
        if not self.b.get("running"):
            return e
        if t > (len(self.ran) - 2) * STEP:
            self.ran = _ran(self.c, 2 * t + 30, float(self.b.get("tiring", 1.0)))
        return max(e, float(np.interp(t, np.arange(len(self.ran)) * STEP, self.ran)))

    def _empty(self, e: float, t: float) -> float:
        """[litres] where a breath out ends at effort ``e``."""
        return -self.size * float(np.interp(e, EFFORT, OUT)) * min(dial(self.c, "depth", t), 1.5)

    def _breath(self, t: float) -> tuple[float, float, float, float, float]:
        """(effort, seconds in, out and waiting, litres) of the breath that starts at ``t``."""
        e = self.effort(t)
        u = float(self.b.get("uneven", PLAIN["uneven"][0]))
        a, b = np.random.default_rng((7, self.count)).normal(size=2).clip(-2, 2)
        whole = 60 / float(np.interp(e, EFFORT, RATE)) / dial(self.c, "speed", t) * float(np.exp(0.28 * u * a))
        litres = float(np.interp(e, EFFORT, LITRES)) * self.size * dial(self.c, "depth", t) * float(np.exp(0.4 * u * b + 0.14 * u * a))
        i, r = float(np.interp(e, EFFORT, IN)), float(np.interp(e, EFFORT, REST))
        return e, i * whole, (1 - i - r) * whole, r * whole, litres

    def _add(self, seconds: float, to: float, shape: str, e: float) -> None:
        if seconds <= 1e-6:
            return
        self.parts.append((self.now, self.now + seconds, self.level, to, shape, e))
        self.starts.append(self.now)
        self.now, self.level = self.now + seconds, to

    def _next(self) -> None:
        """One more breath, or what the next mark asks for."""
        self.count += 1
        e, inn, out, wait, litres = self._breath(self.now)
        low = self._empty(e, self.now)
        mark = next((m for m in self.marks if m[1] >= self.now - 1e-6 and (m[2] != "sigh" or m[0] >= self.now - 1e-6)), None)
        if mark is not None:
            a, b, kind = mark
            lead = {"speak": min(inn, SPEAK[1]), "full": inn, "empty": 0.6 * out, "sigh": 0.0}[kind]
            left = a - lead - self.now
            if left < 0.6 * (inn + out + wait):  # no room for a whole breath
                self._add(max(left, 0.0), self.level if left < 0.5 else low, "wait", e)
                self._mark(mark, max(a - self.now, 0.12 if kind != "sigh" else 0.0), litres, low, e)
                return
            whole = inn + out + wait
            if left < 2.5 * whole:  # the breaths before it are drawn out or hurried a little, so that one ends in time
                k = left / max(1, round(left / whole)) / whole
                inn, out, wait = k * inn, k * out, k * wait
        self._add(inn, low + litres, "in", e)
        self._add(out, low, "out", e)
        self._add(wait, low, "wait", e)

    def _mark(self, mark, lead: float, litres: float, low: float, e: float) -> None:
        a, b, kind = mark
        calm = LITRES[1] * self.size * dial(self.c, "depth", a)
        if kind == "sigh":
            slow = 1.7 * float(np.interp(0.25, EFFORT, IN)) * 60 / RATE[1] / dial(self.c, "speed", a)
            self._add(slow, low + max(SIGH * calm, 1.3 * litres), "in", e)
            self._add(1.3 * slow, low, "out", 0.0)
            self._add(0.6 * slow, low, "wait", e)
            self.marks.remove(mark)
        elif kind == "speak":
            top = low + max(SPEAK[0] * self.size * min(1.0, 0.45 + 0.25 * (b - a)), 0.8 * litres)
            self._add(lead, top, "in", e)
            self._add(b - self.now, min(low, 0.0) - 0.1 * self.size, "speak", e)
        elif kind == "full":
            self._add(lead, low + max(litres, 1.6 * calm), "in", e)
            self._add(b - self.now, self.level, "wait", e)
            self._add(1.1 * RATE[0] / 60 * 3.0, low, "out", 0.4)
        else:
            self._add(lead, low - 0.2 * self.size, "out", e)
            self._add(b - self.now, self.level, "wait", e)

    def litres(self, t: float) -> tuple[float, float]:
        """(litres in the lungs over the usual rest, the breath's effort)."""
        while self.now <= t:
            self._next()
        i = max(int(np.searchsorted(self.starts, t, "right")) - 1, 0)
        a, b, v0, v1, shape, e = self.parts[i]
        s = (max(t, a) - a) / (b - a)
        w = _in(s) if shape in ("in", "wait") else _out(s, e) if shape == "out" else s
        return float(v0 + (v1 - v0) * w), e

    def rising(self, t: float) -> float:
        """0 .. 1: how fast the air goes in."""
        self.litres(t)
        i = max(int(np.searchsorted(self.starts, t, "right")) - 1, 0)
        a, b, _v0, _v1, shape, _e = self.parts[i]
        return float(np.sin(np.pi * np.clip((t - a) / (b - a), 0, 1))) if shape == "in" else 0.0

    def speaking(self, t: float) -> float:
        """1 while a phrase is spoken, fading over a moment on either side."""
        return max((float(np.clip(1 - max(a - t, t - b) / 0.2, 0, 1)) for a, b in self.speech), default=0.0)


_TRACKS: OrderedDict = OrderedDict()


def _said(c, tall: float) -> str:
    """Everything the breaths of a character depend on."""
    from .drivers import moves, signed

    b = settings(c)
    drives = signed(c) if moves(c, CHANNEL) else ""
    own = {k: v for k, v in c.channels.items() if k.startswith(CHANNEL) or (b.get("running") and k.startswith("root."))}
    over = [ly for ly in c.layers if any(p.startswith("root.") for p in ly.get("channels", ()))] if b.get("running") else []
    return json.dumps([drives, b, own, over, c.live if b.get("running") else [], [(x["sound"], x["start"]) for x in c.speech], c.fps, round(tall, 4)], sort_keys=True, default=str)


def track(c, tall: float = TALL) -> Track | None:
    """The breaths of ``c``; None when it doesn't breathe."""
    if not settings(c):
        return None
    key = _said(c, tall)
    got = _TRACKS.pop(key, None)
    if got is None:
        import copy

        still = copy.copy(c)  # the scene's own character may change later; this answers for how it is now
        object.__setattr__(still, "channels", dict(c.channels))
        object.__setattr__(still, "rig", dict(c.rig))
        object.__setattr__(still, "speech", list(c.speech))
        object.__setattr__(still, "pose_now", None)
        got = Track(still, tall)
    _TRACKS[key] = got
    while len(_TRACKS) > KEPT:
        _TRACKS.popitem(last=False)
    return got


def height(ch) -> float:
    return float(np.ptp(np.asarray(ch.body.points)[:, 2]))


def amounts(c, ch, t: float) -> tuple[float, float] | None:
    """(litres the chest makes room for, litres the belly does) at ``t`` seconds, over the usual rest; None without breathing."""
    tr = track(c, height(ch))
    if tr is None:
        return None
    k = float(tr.b.get("body", 1.0))
    now, e = tr.litres(t)
    late, e_late = tr.litres(max(t - LAG, 0.0))
    share = _share(c, t, e_late)
    pushed = lambda v: min(v, 0.0)  # noqa: E731 - past the usual rest only the belly gives
    return k * share * max(late, 0.0), k * ((1 - _share(c, t, e)) * max(now, 0.0) + pushed(now))


def _share(c, t: float, e: float) -> float:
    s, more = float(np.interp(e, EFFORT, CHEST)), dial(c, "chest", t)
    return s + more * ((0.95 - s) if more > 0 else (s - 0.08))


# -- what it does to the skeleton ------------------------------------------------------------------------------------------
def _turn(axis: int, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    R = np.eye(3)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R[i, i] = R[j, j] = np.cos(a)
    R[j, i], R[i, j] = np.sin(a), -np.sin(a)
    return R


def posed(c, ch, euler: dict, t: float) -> dict:
    """The pose ``euler`` with the breath of time ``t`` on it: the back straightens, the collarbones rise, the head and the arms stay as
    they were turned. A few degrees at the hardest."""
    from scipy.spatial.transform import Rotation

    from .core.skinning import euler_xyz

    got = amounts(c, ch, t)
    if got is None:
        return euler
    tr = track(c, height(ch))
    assert tr is not None
    e = tr.litres(t)[1]
    chest = got[0] / tr.size
    full = np.clip(chest / max(float(np.interp(e, EFFORT, LITRES)) * float(np.interp(e, EFFORT, CHEST)), 1e-6), 0, 1.3)
    lift = COLLAR * chest + float(np.interp(e, EFFORT, SHOULDERS)) * full * float(tr.b.get("body", 1.0))
    sk, bind = ch.skeleton, np.asarray(ch.skeleton.bind, float)
    have = {j: i for i, j in enumerate(sk.joints)}
    out = dict(euler)
    own = lambda j: euler_xyz(np.asarray(out.get(j, (0.0, 0.0, 0.0)), float))  # noqa: E731
    was: dict[str, np.ndarray] = {}

    def put(j: str, R: np.ndarray) -> None:
        out[j] = Rotation.from_matrix(R).as_euler("xyz", degrees=True)

    def turn(j: str, axis: int, degrees: float) -> None:
        """``j`` turned about an axis of the body as it stands at rest, carried along with the joint."""
        if j in have:
            B = bind[have[j]][:3, :3]
            was[j] = own(j)
            put(j, was[j] @ B.T @ _turn(axis, degrees) @ B)

    spine = [j for j in ("c_spine1", "c_spine2", "c_spine3") if j in have]
    for j in spine:
        turn(j, 0, -BACK * chest / len(spine))
    for j, side in (("l_clavicle", -1), ("r_clavicle", 1)):
        turn(j, 1, side * lift)
    # what hangs from them keeps the way it faces
    for j, keep in (("c_neck", HEAD), ("l_uparm", 1.0), ("r_uparm", 1.0)):
        if j not in have:
            continue
        changed = np.eye(3)  # the parent's turn now against before, in the joint's own frame
        a, now, before = have[j], np.eye(3), np.eye(3)
        while (p := sk.parents[a]) >= 0:
            k = sk.joints[p]
            L = np.linalg.inv(bind[p][:3, :3]) @ bind[a][:3, :3]
            now, before = own(k) @ L @ now, was.get(k, own(k)) @ L @ before
            a = p
        changed = now.T @ before
        part = Rotation.from_rotvec(keep * Rotation.from_matrix(changed).as_rotvec()).as_matrix()
        put(j, part @ own(j))
    resting = [s for s in "lr" if tr.b.get("hands") or _resting(c, s, t)]
    if resting:
        for _ in range(3):  # a raised arm lifts its collarbone too (rig/collar.py), so it takes a few rounds
            _hold_hands(ch, euler, out, resting, put)
    return out


def _resting(c, side: str, t: float) -> bool:
    """Whether the animator said that this hand stays where it is: it leads its arm there (IK), or is marked as touching."""
    from .travel import led_at

    f = t * float(c.fps)
    return led_at(c, f"{side}_arm", f) >= 0.5 or any(
        x["state"] == "hold" and x["start"] <= f <= x["end"] and x["joint"].startswith(f"{side}_") and arm_joints([x["joint"]])[0] for x in c.contacts)  # fmt: skip


def _hold_hands(ch, before: dict, out: dict, sides, put) -> None:
    """Hands on knees stay on the knees while the shoulders rise: each arm bends as much as it must."""
    from .core.flesh.pose import world_from_spec
    from .core.skinning import euler_xyz

    sk, have = ch.skeleton, {j: i for i, j in enumerate(ch.skeleton.joints)}
    was = world_from_spec(ch, before)
    now = world_from_spec(ch, out)
    for s in sides:
        try:
            up, low, wrist = (have[f"{s}_{k}"] for k in ("uparm", "lowarm", "wrist"))
        except KeyError:
            continue
        S, E, W, to = now[up, :3, 3], now[low, :3, 3], now[wrist, :3, 3], was[wrist, :3, 3]
        a, b, far = np.linalg.norm(E - S), np.linalg.norm(W - E), np.linalg.norm(to - S)
        axis = np.cross(S - E, W - E)
        if np.linalg.norm(axis) < 1e-5 * a * b:  # a straight arm: about the elbow's own hinge
            continue
        axis /= np.linalg.norm(axis)
        angle = lambda d: np.arccos(np.clip((a * a + b * b - d * d) / (2 * a * b), -1, 1))  # noqa: E731
        bend = _about(axis, angle(min(far, a + b - 1e-6)) - angle(np.linalg.norm(W - S)))
        end = E + bend @ (W - E)
        swing = _between(end - S, to - S)
        turns = {up: swing @ now[up, :3, :3], low: swing @ bend @ now[low, :3, :3], wrist: was[wrist, :3, :3]}
        rest = sk.rest_local()
        for i in (up, low, wrist):  # what a joint's own angles are for the way it should face
            p = sk.parents[i]
            above = [i]
            while p not in turns and p >= 0 and i != up:
                above.append(p)
                p = sk.parents[p]
            R = turns[p] if p in turns else now[p, :3, :3]
            for k in reversed(above):
                R = R @ rest[k][:3, :3]
                if k != i:
                    R = R @ euler_xyz(np.asarray(out.get(sk.joints[k], (0.0, 0.0, 0.0)), float))
            put(sk.joints[i], R.T @ turns[i])


def _about(axis, angle: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()


def _between(a, b) -> np.ndarray:
    """The shortest turn that takes direction ``a`` to ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    n = np.linalg.norm(v)
    return np.eye(3) if n < 1e-12 else _about(v / n, np.arctan2(n, a @ b))


# -- what it does to the flesh ---------------------------------------------------------------------------------------------
def _ramp(a: float, b: float, x):
    s = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


class Swell:
    """Where the trunk goes for a litre in the chest and a litre in the belly, at rest and in metres: ``at(points, arms)`` (n, 3, 2)."""

    def __init__(self, ch):
        sk = ch.skeleton
        at = {j: np.asarray(sk.bind[i], float)[:3, 3] for i, j in enumerate(sk.joints)}
        self.ok = {"c_neck", "l_upleg", "c_spine1", "c_spine3"} <= set(at)
        if not self.ok:
            return
        self.low, self.long = at["l_upleg"][2], at["c_neck"][2] - at["l_upleg"][2]
        line = np.array(sorted((at[j] for j in at if j.startswith("c_spine") or j == "c_neck"), key=lambda p: p[2]))
        self.line = line
        skin = np.asarray(ch.body.points, float)
        self.arms = arm_share(ch)
        u = (skin[:, 2] - self.low) / self.long
        mid = (np.abs(skin[:, 0]) < 0.06 * self.long) & (self.arms < 0.1)
        front = lambda lo, hi: np.quantile((np.interp(skin[:, 2], line[:, 2], line[:, 1]) - skin[:, 1])[mid & (u > lo) & (u < hi)], 0.9)  # noqa: E731
        self.deep = front(0.72, 0.92), front(0.2, 0.5)  # from the spine to the breastbone's and the belly's skin
        trunk = (self.arms < 0.1) & (u > 0.35) & (u < 0.65)
        self.wide = float(np.quantile(np.abs(skin[trunk, 0]), 0.98))
        self.scale = np.ones(2)
        from ..flesh.setup import triangles

        f, d = triangles(ch), self.at(skin, self.arms)
        n = 0.5 * np.cross(skin[f[:, 1]] - skin[f[:, 0]], skin[f[:, 2]] - skin[f[:, 0]])
        usual = np.array([1.5e-3, 2.05e-3]) / (2 * self.long * self.wide)
        gain = np.einsum("tcx,tc->x", d[f].mean(1), n)
        self.scale = 1e-3 / np.where(np.abs(gain * usual * 1e3 - 1) < 0.4, gain, 1e-3 / usual)  # the skin gains exactly the litre; a skin with holes (clothes made on) gets the usual share
        self.skin = self.at(skin, self.arms)

    def at(self, p, arms) -> np.ndarray:
        p = np.asarray(p, float)
        u = (p[:, 2] - self.low) / self.long
        back = np.interp(p[:, 2], self.line[:, 2], self.line[:, 1]) - p[:, 1]
        t, b = (np.clip(back / d, 0, 1) for d in self.deep)
        side = np.clip(p[:, 0] / self.wide, -1, 1)
        ribs = _ramp(0.36, 0.60, u) * (1 - 0.35 * _ramp(0.62, 0.94, u)) * (1 - _ramp(0.94, 1.08, u))  # they turn about the spine
        low = ribs * (1 - _ramp(0.65, 0.9, u))
        front = t * (2 - t)
        out = np.zeros((len(p), 3, 2))
        out[:, 0, 0], out[:, 1, 0], out[:, 2, 0] = 0.34 * low * side, -ribs * front, 0.95 * ribs * front
        belly = _ramp(0.0, 0.30, u) * (1 - _ramp(0.48, 0.74, u))
        ahead = b**1.6
        out[:, 0, 1], out[:, 1, 1], out[:, 2, 1] = 0.15 * belly * side, -belly * ahead, 0.15 * belly * ahead
        return out * (1 - np.clip(arms, 0, 1))[:, None, None] * self.scale


ARM = ("uparm", "lowarm", "wrist", "thumb", "index", "middle", "ring", "pinky")


def arm_joints(joints) -> np.ndarray:
    return np.array([j[:2] in ("l_", "r_") and any(k in j for k in ARM) for j in joints])


def arm_share(ch) -> np.ndarray:
    """How much of every skin point the arms carry."""
    w = np.asarray(ch.body.joint_weights, float)
    return (w * arm_joints(ch.skeleton.joints)[np.asarray(ch.body.joint_indices)]).sum(1) / np.maximum(w.sum(1), 1e-9)


def swell_of(ch) -> Swell:
    got = getattr(ch, "_swell", None)
    if got is None:
        got = Swell(ch)
        object.__setattr__(ch, "_swell", got)
    return got


def skin_moves(c, ch, world, t: float) -> np.ndarray | None:
    """(n, 3) how far the breath of time ``t`` moves each skin point of the body posed at ``world``; None when it doesn't."""
    got = amounts(c, ch, t)
    if got is None or not (s := swell_of(ch)).ok:
        return None
    ji, w = np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights, float)
    R = np.asarray(world, float)[:, :3, :3] @ np.linalg.inv(np.asarray(ch.skeleton.bind, float))[:, :3, :3]
    d = s.skin @ np.asarray(got)
    on = np.flatnonzero(np.abs(d).max(1) > 1e-7)
    out = np.zeros_like(d)
    out[on] = np.einsum("nk,nkab,nb->na", w[on], R[ji[on]], d[on])
    return out


# -- and to the face -------------------------------------------------------------------------------------------------------
def face_weights(c, ch, t: float) -> dict[str, float]:
    """What breathing hard does to the face's shapes; nothing while they speak."""
    tr = track(c, height(ch))
    if tr is None or not tr.b.get("face", 1.0):
        return {}
    v, e = tr.litres(t)
    k = float(tr.b.get("face", 1.0)) * (1 - tr.speaking(t))
    full = np.clip(v / max(float(np.interp(e, EFFORT, LITRES)) * tr.size, 1e-6), 0, 1)
    jaw = k * (float(np.interp(e, EFFORT, JAW)) + float(np.interp(e, EFFORT, JAW_BREATH)) * full)
    return {"jawOpen": jaw, "mouthFunnel": 0.25 * jaw} if jaw > 1e-4 else {}


def nostrils(c, ch, face, t: float) -> np.ndarray | None:
    """(ids, 3) rest-pose moves of the sides of the nose, which open while the air goes in."""
    tr = track(c, height(ch))
    if tr is None:
        return None
    e = tr.litres(t)[1]
    k = float(np.interp(e, EFFORT, FLARE)) * float(tr.b.get("face", 1.0)) * (0.35 + 0.65 * tr.rising(t))
    return k * WIDEST * wings(face) if k > 1e-3 else None


def wings(face) -> np.ndarray:
    """(ids, 3) which way the sides of the nose go, 1 at their middle."""
    got = getattr(face, "_wings", None)
    if got is None:
        p, s = face.rest, face.tall / 1.7
        eyes = face.sockets()
        mid = eyes.mean(0)
        near = (np.abs(p[:, 0] - mid[0]) < 0.012 * s) & (p[:, 2] < mid[2] - 0.015 * s) & (p[:, 2] > mid[2] - 0.075 * s)
        got = np.zeros_like(p)
        if near.any():
            tip = p[near][np.argmin(p[near][:, 1])]
            for side in (1.0, -1.0):
                at = np.array([mid[0] + side * 0.015 * s, tip[1] + 0.015 * s, tip[2] - 0.003 * s])
                w = np.exp(-0.5 * (((p - at) / (np.array([0.006, 0.008, 0.007]) * s)) ** 2).sum(1))
                got += (w * s)[:, None] * np.array([side, 0.0, 0.15])
        face._wings = got
    return got


__all__ = ["CHANNEL", "DIALS", "PLAIN", "Swell", "Track", "amounts", "checked", "dial", "posed", "skin_moves", "track"]
