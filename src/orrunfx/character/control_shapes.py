# SPDX-License-Identifier: GPL-3.0-or-later
"""How each control of a body is drawn: a ring that goes round this person's own arm, an outline round the foot on the floor, a halo
over the head (docs/POSING.md, "Controls on the body").

``outlines(lim)`` measures the skin once and gives every control as lines in its joint's own space, so drawing one is a turn and a
shift. ``outline(...)`` makes the same place in another shape, for a control the animator dressed differently."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .controls import HIDDEN, bare, controls

KEPT = 16
AIR = 0.008  # metres between a ring and the skin, on a person 1.75 m tall
ROUND = 48
DOWN = {"uparm": 0.3, "upperarm": 0.3, "upleg": 0.24, "thigh": 0.24}  # how far down the bone the ring sits, to clear the trunk
_MADE: OrderedDict = OrderedDict()


@dataclass(frozen=True)
class Outline:
    kind: str
    lines: np.ndarray  # (n, 2, 3) segments in the joint's space, metres
    centre: np.ndarray  # (3,) what it grows from
    size: float  # metres from the centre to its edge


@dataclass(frozen=True)
class Place:
    """Where a control sits on the body at rest: its middle, three directions (across, ahead, along the bone) and half sizes."""

    centre: np.ndarray
    across: np.ndarray
    ahead: np.ndarray
    along: np.ndarray
    half: tuple[float, float]


def _unit(v) -> np.ndarray:
    return np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-12)


def _chain(points) -> np.ndarray:
    p = np.asarray(points, float)
    return np.stack([p[:-1], p[1:]], 1)


def _oval(p: Place, a: float = 0.0, b: float = 2 * np.pi, grow: float = 1.0, n: int = ROUND) -> np.ndarray:
    t = np.linspace(a, b, n + 1)[:, None]
    return _chain(p.centre + grow * (np.cos(t) * p.half[0] * p.across + np.sin(t) * p.half[1] * p.ahead))


def _arrow(at, way, side, long: float) -> np.ndarray:
    """An open arrowhead on a short stem, from ``at`` out along ``way``."""
    tip = at + way * long
    return np.concatenate([_chain([at, tip]), _chain([tip - long * 0.45 * (way - 0.7 * side), tip, tip - long * 0.45 * (way + 0.7 * side)])])


def _drawn(kind: str, p: Place) -> np.ndarray:
    big = float(max(p.half))
    ways = ((p.across, p.half[0], p.ahead), (-p.across, p.half[0], p.ahead), (p.ahead, p.half[1], p.across), (-p.ahead, p.half[1], p.across))
    if kind == "hips":  # carried any way
        return np.concatenate([_oval(p), *(_arrow(p.centre + w * r, w, s, 0.28 * big) for w, r, s in ways)])
    if kind == "hand":
        return np.concatenate([_oval(p), *(_arrow(p.centre + w * r, w, s, 0.5 * big) for w, r, s in ways[:2])])
    if kind == "head":  # a halo, with an arrow that says it nods and turns
        return np.concatenate([_oval(p), _arrow(p.centre, p.along, p.across, 0.7 * big)])
    if kind == "shoulder":  # a ring round the arm, and an arc over it
        t = np.linspace(-0.9, 0.9, 13)[:, None]
        r = 1.35 * big
        arc = p.centre + r * (np.cos(t) * p.across - np.sin(t) * p.along)
        end = [_arrow(arc[k], _unit(arc[k] - arc[k - s]), p.across, 0.3 * big) for k, s in ((0, -1), (-1, 1))]
        return np.concatenate([_oval(p), _chain(arc), *end])
    if kind == "foot":  # the sole's outline, a little fuller than an oval, with an arrow at the toes
        t = np.linspace(0, 2 * np.pi, ROUND + 1)[:, None]
        c, s = np.cos(t), np.sin(t)
        edge = np.sign(c) * np.abs(c) ** 0.7 * p.half[0] * p.across + np.sign(s) * np.abs(s) ** 0.7 * p.half[1] * p.ahead
        return np.concatenate([_chain(p.centre + edge), _arrow(p.centre + p.ahead * p.half[1], p.ahead, p.across, 0.22 * big)])
    if kind == "lift":  # up and down
        return np.concatenate([_arrow(p.centre, p.along, p.across, big), _arrow(p.centre, -p.along, p.across, big)])
    if kind == "jaw":  # under the chin
        return _oval(p, 0.15 * np.pi, 0.85 * np.pi, n=16)
    if kind == "box":
        k = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        q = p.centre + (k[:, :1] * p.half[0]) * p.across + (k[:, 1:2] * p.half[1]) * p.ahead + (k[:, 2:] * min(p.half)) * p.along
        return np.array([[q[a], q[b]] for a in range(8) for b in range(a + 1, 8) if np.abs(k[a] - k[b]).sum() == 2])
    flat = {"diamond": ((0, -1.2), (1.2, 0), (0, 1.2), (-1.2, 0), (0, -1.2)), "arrow": ((0, -1.2), (0, 1.2), (-0.7, 0.4), (0, 1.2), (0.7, 0.4))}
    if kind in flat:
        return _chain([p.centre + big * (a * p.across + b * p.ahead) for a, b in flat[kind]])
    if kind == "cross":
        return np.concatenate([_chain([p.centre - big * w, p.centre + big * w]) for w in (p.across, p.ahead)])
    if kind == "dot":
        return _oval(Place(p.centre, p.across, p.ahead, p.along, (0.35 * big, 0.35 * big)), n=12)
    if kind == "body":  # wide, with room round it
        return _oval(p, grow=1.35)
    return _oval(p, n=ROUND if big > 0.03 else 16)


def _own_kind(c) -> str:
    _side, name = bare(c.joint)
    if name in ("root", "hips", "pelvis") or (c.shape == "body" and c.group == "Body" and name not in ("c_spine3", "chest")):
        return "hips"
    if name in ("c_head", "head"):
        return "head"
    if name in ("c_jaw", "jaw"):
        return "jaw"
    if name == "clavicle":
        return "lift"
    if name in ("uparm", "upperarm"):
        return "shoulder"
    if name in ("wrist", "hand"):
        return "hand"
    if name in ("talocrural", "foot", "forepaw", "hindpaw"):
        return "foot"
    return "ring"


class _Skin:
    """The points of the skin at rest, and which joint each goes with most."""

    def __init__(self, lim):
        b = lim.ch.body
        self.R, t = lim.world(np.zeros((1, lim.D)))
        self.R, self.t = self.R[0], t[0]
        self.tall = max(float(np.ptp(self.t[:, 2])), 1e-3) / 1.75
        w = getattr(b, "joint_weights", None)
        self.points = np.asarray(b.points, float) if w is not None else np.zeros((0, 3))
        self.owner = np.zeros(len(self.points), int)
        if w is not None:
            self.owner = np.asarray(b.joint_indices)[np.arange(len(self.points)), np.argmax(w, axis=1)]

    def slice(self, joints, at, along, across, ahead, thick: float):
        """(middle, half sizes) of what those joints carry, where a plane cuts it; None when it cuts next to nothing."""
        p = self.points[np.isin(self.owner, list(joints))]
        d = p - at
        p = d[np.abs(d @ along) < thick]
        if len(p) < 6:
            return None
        x, y = p @ across, p @ ahead
        a, b = np.percentile(x, (1, 99)), np.percentile(y, (1, 99))
        return at + across * a.mean() + ahead * b.mean(), (0.5 * np.ptp(a), 0.5 * np.ptp(b))


def _places(lim) -> dict[str, tuple[str, Place]]:
    skin, sk = _Skin(lim), lim.sk
    parents = np.asarray(lim.parents, int)
    every = controls(lim)
    shown = {c.joint for c in every}
    t, k = skin.t, skin.tall
    kids: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        kids.setdefault(int(p), []).append(j)

    def carried(j: int) -> set[int]:
        """A joint and the helpers under it that have no control of their own (twist bones, the sideways joint of a foot)."""
        out = {j}
        for c in kids.get(j, ()):
            if sk.joints[c] not in shown or HIDDEN.search(sk.joints[c]):
                out |= carried(c)
        return out

    def next_shown(j: int) -> list[int]:
        out = []
        for c in kids.get(j, ()):
            out += [c] if sk.joints[c] in shown else next_shown(c)
        return out

    groups: dict[str, set[int]] = {}
    for c in every:
        groups.setdefault(c.group, set()).update(carried(sk.index(c.joint)))
    ahead_of = [t[sk.index(f"{s}_ball")] - t[sk.index(f"{s}_talocrural")] for s in "lr" if {f"{s}_ball", f"{s}_talocrural"} <= set(sk.joints)]
    front = _unit(np.sum(ahead_of, 0) * [1, 1, 0]) if ahead_of else np.array([0.0, -1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    out = {}
    for c in every:
        j, kind = sk.index(c.joint), _own_kind(c)
        below = next_shown(j)
        p = int(parents[j])
        while p >= 0 and sk.joints[p] not in shown:
            p = int(parents[p])
        along = _unit(t[below[0]] - t[j]) if len(below) == 1 or c.group.endswith(("arm", "leg", "hand")) and below else _unit(t[j] - t[p]) if p >= 0 else up
        if c.group in ("Body", "Head") or kind == "foot":
            along = up
        ahead = front if abs(front @ along) < 0.8 else up
        ahead = _unit(ahead - along * (ahead @ along))
        across = np.cross(ahead, along)
        if c.joint.startswith(("l_", "r_")) and across @ (t[j] - t[0]) < 0:
            across = -across  # outward
        long = float(np.linalg.norm(t[below[0]] - t[j])) if below else 0.08 * k
        at = t[j] + along * long * DOWN.get(bare(c.joint)[1], 0.0)
        if c.group.endswith("hand"):
            at = t[j] + along * long * 0.35
        near = carried(j) | ({p} | carried(p) if p >= 0 else set())
        if bare(c.joint)[1] in DOWN:  # past the joint: only the limb itself, not the trunk beside it
            near = carried(j)
        if c.group == "Body":
            near = groups["Body"] | groups.get("Left leg", set()) | groups.get("Right leg", set())
        air, thick = AIR * k, (0.004 if c.group.endswith("hand") else 0.015) * k
        if kind == "foot":  # on the floor under it
            leg = carried(j) | {y for x in below for y in carried(x)}
            pts = skin.points[np.isin(skin.owner, list(leg))]
            pts = pts[pts[:, 2] < t[j][2]] if len(pts) else pts
            if len(pts) > 6 and below:
                ahead = _unit((t[below[0]] - t[j]) * [1, 1, 0])
                across = np.cross(ahead, up)
                x, y = (pts - at) @ across, (pts - at) @ ahead
                at = at + across * (x.min() + x.max()) / 2 + ahead * (y.min() + y.max()) / 2
                at[2] = float(np.min(pts[:, 2])) + 0.002 * k
                half = (0.5 * np.ptp(x) + 2 * air, 0.5 * np.ptp(y) + 2 * air)
            else:
                half = (0.05 * k, 0.05 * k)
            out[c.joint] = (kind, Place(at, across, ahead, up, half))
            continue
        if kind in ("head", "jaw"):
            pts = skin.points[np.isin(skin.owner, list(groups["Head"]))]
            pts = pts[pts[:, 2] > t[j][2]] if kind == "head" and len(pts) else pts
            if len(pts) > 6:
                x, y = pts @ across, pts @ ahead
                mid = across * (x.min() + x.max()) / 2 + ahead * (y.min() + y.max()) / 2
                if kind == "head":
                    out[c.joint] = (kind, Place(mid + up * (float(np.max(pts[:, 2])) + 0.035 * k), across, ahead, up, (0.5 * np.ptp(x), 0.5 * np.ptp(x))))
                    continue
                chin = pts[pts @ ahead > y.max() - 0.05 * k]
                low = float(np.min(chin[:, 2]))
                out[c.joint] = (kind, Place(mid + up * low, across, ahead, up, (0.42 * np.ptp(x), 0.5 * np.ptp(y) + 1.5 * air)))
                continue
        if kind == "lift":  # on the front of the shoulder, off the skin
            at = 0.5 * (t[j] + t[below[0]]) if below else t[j]
            pts = skin.points[np.linalg.norm((skin.points - at) @ np.stack([across, along], 1), axis=1) < 0.02 * k]
            out_to = float(((pts - at) @ front).max()) if len(pts) else 0.05 * k
            out[c.joint] = (kind, Place(at + front * (out_to + 3 * air), _unit(np.cross(front, up)), front, up, (0.035 * k, 0.035 * k)))
            continue
        got = skin.slice(near, at, along, across, ahead, thick)
        if got is None:
            half = (max(c.size, 0.012 * k), max(c.size, 0.012 * k))
        else:
            at, (a, b) = got[0], (max(h, 0.005 * k) + (air if not c.group.endswith("hand") else 0.4 * air) for h in got[1])
            half = (max(a, 0.6 * b), max(b, 0.6 * a))
        out[c.joint] = (kind, Place(at, across, ahead, along, half))
    return out


def outlines(lim, looks: dict | None = None) -> dict[str, Outline]:
    """{joint: its Outline}. ``looks`` ({joint: {"shape", "size"}}) are the animator's own."""
    key = id(lim.ch.body)
    got = _MADE.get(key)
    if got is None or got[0] is not lim.ch.body:
        R, t = lim.world(np.zeros((1, lim.D)))
        got = (lim.ch.body, _places(lim), R[0], t[0])
        _MADE[key] = got
        while len(_MADE) > KEPT:
            _MADE.popitem(last=False)
    _MADE.move_to_end(key)
    _body, places, R, t = got
    out = {}
    for joint, (kind, p) in places.items():
        look = (looks or {}).get(joint, {})
        kind = look.get("shape") or kind
        j, big = lim.sk.index(joint), float(look.get("size", 1.0))
        lines = p.centre + (_drawn(kind, p) - p.centre) * big
        out[joint] = Outline(kind, (lines - t[j]) @ R[j], (p.centre - t[j]) @ R[j], float(max(p.half)) * big)
    return out


def _cube(at, axes, half) -> np.ndarray:
    k = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    q = at + (k * half) @ axes
    return np.array([[q[a], q[b]] for a in range(8) for b in range(a + 1, 8) if np.abs(k[a] - k[b]).sum() == 2])


def grips(lim) -> dict[str, Outline]:
    """{limb: the box round its hand or foot}, in the space of the joint that faces it: what leads the limb (travel.py)."""
    from .rig_settings import limbs
    from .travel import _limb_of

    key = ("grips", id(lim.ch.body))
    got = _MADE.get(key)
    if got is None or got[0] is not lim.ch.body:
        skin, out = _Skin(lim), {}
        for limb, js in limbs(lim).items():
            _i, elbow, end = (lim.sk.index(j) for j in js)
            face = _limb_of(lim, js).face
            t = skin.t
            if limb.endswith("arm"):  # the palm: fingers bend out of it
                mine = {j for j in range(lim.J) if j in (end, face) or (int(lim.parents[j]) == end and not lim.sk.joints[j].endswith("1"))}
                mid = [t[j] for j in range(lim.J) if lim.sk.joints[j] in {f"{limb[0]}_{f}1" for f in ("index", "middle", "ring", "pinky")}]
                along = _unit(np.mean(mid, 0) - t[end]) if mid else _unit(t[end] - t[elbow])
                ahead = _unit(np.cross(along, mid[0] - mid[-1])) if len(mid) > 1 else np.array([0.0, -1.0, 0.0])
            else:
                mine = {j for j in range(lim.J) if j == end or end in lim._anc[j]}
                toe = next((t[lim.sk.index(j)] for j in (f"{limb[0]}_ball",) if j in lim.sk.joints), t[end] + [0, -0.1, 0])
                along, ahead = _unit((toe - t[end]) * [1, 1, 0]), np.array([0.0, 0.0, 1.0])
            ahead = _unit(ahead - along * (along @ ahead))
            axes = np.array([np.cross(ahead, along), ahead, along])
            pts = skin.points[np.isin(skin.owner, list(mine))]
            if limb.endswith("leg") and len(pts):
                pts = pts[pts[:, 2] < t[end][2] + 0.02 * skin.tall]
            if len(pts) > 6:
                x = (pts - t[end]) @ axes.T
                lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
            else:
                lo, hi = np.full(3, -0.045 * skin.tall), np.full(3, 0.045 * skin.tall)
            half = 0.5 * (hi - lo) + 1.5 * AIR * skin.tall
            at = t[end] + (0.5 * (lo + hi)) @ axes
            out[limb] = Outline("grip", (_cube(at, axes, half) - t[face]) @ skin.R[face], (at - t[face]) @ skin.R[face], float(half.max()))
        got = (lim.ch.body, out)
        _MADE[key] = got
    return got[1]


__all__ = ["Outline", "grips", "outlines"]
