# SPDX-License-Identifier: GPL-3.0-or-later
"""From a model's parts to a working suspension: which part is an axle, an arm, a spring, where its ends are, and which wheel
it belongs to (linkage.py says how it then moves)."""

from __future__ import annotations

import json
import math
import os
import re

import numpy as np

from ..fields.model import FieldModel
from . import linkage as L
from .model import Shape, VehicleError, Wheel, axles_of
from .parts import WHEEL, Tree

CELLS = 26
STEERS = re.compile(r"tie|track|steer", re.I)  # a rod between two wheels that turns them


def points_of(text) -> dict[str, list]:
    """A Suspension node's Points: {part: [[x, y, z] on the body, [x, y, z] at the wheel]}, in the model's own places."""
    try:
        got = json.loads(text) if isinstance(text, str) and text.strip() else (text or {})
    except ValueError as e:
        raise VehicleError(f"the points are not valid JSON: {e}") from None
    if not isinstance(got, dict):
        raise VehicleError("points must be {part: [its end on the body, its end at the wheel]}")
    for k, v in got.items():
        try:
            ok = np.asarray(v, np.float64).shape == (2, 3) and np.all(np.isfinite(np.asarray(v, np.float64)))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise VehicleError(f"points of {k}: give two places, [[x, y, z], [x, y, z]]")
    return got


def names(text) -> list[str]:
    got = text.split(",") if isinstance(text, str) else (text or [])
    return [str(x).strip() for x in got if str(x).strip()]


def role_of(name: str) -> str | None:
    """What a part called ``name`` is to a suspension."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])|[^A-Za-z]+", "_", name).lower()
    if L.NOT_MOVING.search(name):
        return None
    best, at = None, -1
    for role, word in L.WORDS.items():
        for m in word.finditer(name):
            if m.end() > at:
                best, at = role, m.end()
    return best


def find_parts(tr: Tree, wheels: list[Wheel]) -> dict[str, list[str]]:
    """role -> the topmost parts called so, outside the wheels."""
    inside = {k for w in wheels for p in (w.part, *w.more) for k in tr.under(p)}
    holds = {k for k in tr.order if set(tr.under(k)) & inside}
    own = os.path.commonprefix([w.part[: m.start()] for w in wheels if (m := WHEEL.search(w.part))])  # the model's name before each part
    out: dict[str, list[str]] = {r: [] for r in L.ROLES}
    taken: set[str] = set()
    for k in tr.order:
        if k in taken or k in inside or k in holds or k in tr.blocked or k == tr.f.root:
            continue
        role = role_of(k[len(own) :] if k.startswith(own) else k)
        if role is None or len([c for c in tr.under(k) if c != k and role_of(c[len(own) :] if c.startswith(own) else c)]) > 1:
            continue  # (a part that holds several: they are inside)
        out[role].append(k)
        taken |= set(tr.under(k))
    return out


class _Solid:
    """Where a part is: spots inside it, in the vehicle's axes, and its long axis."""

    def __init__(self, tr: Tree, part: str, fr: np.ndarray):
        lo, hi = tr.box(part)
        size = np.maximum(hi - lo, 1e-6)
        h = float(size.max()) / CELLS
        n = np.clip(np.ceil(size / h).astype(int), 3, CELLS)
        ax = [lo[i] + (np.arange(n[i]) + 0.5) * size[i] / n[i] for i in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d = tr.distance(part, g)
        g = g[d < 0.5 * h] if (d < 0.5 * h).any() else g[[int(np.argmin(d))]]
        self.p = g @ fr
        self.mid = 0.5 * (self.p.min(0) + self.p.max(0))
        self.skin = 0.5 * h
        q = self.p - self.p.mean(0)
        w, V = np.linalg.eigh(q.T @ q / len(q))
        self.long = V[:, 2] if w[2] - w[1] >= w[1] - w[0] else V[:, 0]  # the odd one out: a rod's length, or a coil's axis
        t = (self.p - self.mid) @ self.long
        self.ends = np.array([self.mid + t.min() * self.long, self.mid + t.max() * self.long])

    def end(self, way: np.ndarray) -> np.ndarray:
        """Middle of its end furthest that way."""
        t = self.p @ way
        far = self.p[t > t.max() - 0.12 * max(float(np.ptp(t)), 1e-9) - 1e-9]
        c = 0.5 * (far.min(0) + far.max(0))
        return c + (t.max() - c @ way) * way

    def away(self, p: np.ndarray) -> float:
        return float(np.linalg.norm(self.p - p, axis=1).min())


def _said(sp: L.Spec, found: dict[str, list[str]]) -> dict[str, list[tuple[str, bool]]]:
    """role -> [(part, whether the node names it)]: what a node names, and what was found for the roles it leaves out."""
    named = {k for v in sp.parts.values() for k in v}
    out = {}
    for r in L.ROLES:
        v = sp.parts.get(r) or []
        out[r] = [] if v == ["none"] else [(k, True) for k in v] or [(k, False) for k in found[r] if k not in named]
    return out


def carried(f: FieldModel, wheels: list[Wheel], specs: list[L.Spec], bar=()) -> tuple[str, ...]:
    """The parts that move with the wheels: none of them are the body's weight or its outside."""
    if not specs:
        return ()
    tr = Tree(f)
    found = find_parts(tr, wheels)
    got = [k for sp in specs for v in _said(sp, found).values() for k, _ in v]
    for k in got:
        tr.check(k)
    return tuple(k for k in dict.fromkeys(got) if k not in bar)


def rig(f: FieldModel, shape: Shape, wheels: list[Wheel], specs: list[L.Spec]) -> L.Linkage:
    """The linkage the Suspension nodes ``specs`` make of the parts of ``f``."""
    tr = Tree(f)
    hub, radius = shape.hub, shape.radius
    axles = axles_of(hub, radius)
    found = find_parts(tr, wheels)
    solids: dict[str, _Solid] = {}

    def solid(k: str) -> _Solid:
        if k not in solids:
            solids[k] = _Solid(tr, k, shape.frame)
        return solids[k]

    groups: list[L.Group] = []
    pushers: list[L.Pusher] = []
    parts: list[L.Moving] = []
    done: set[int] = set()
    for sp in reversed(specs):  # the last one wins where two speak of one axle
        own = _said(sp, found)
        for k in (k for v in own.values() for k, named in v if named):
            tr.check(k)
        for k in sp.points:
            tr.check(k)
        mine = [a for a in _chosen(sp.axle, axles) if not set(axles[a]) & done]
        share: dict[int, dict[str, list[str]]] = {a: {r: [] for r in L.ROLES} for a in range(len(axles))}
        for role in L.ROLES:
            for k, named in own[role]:
                near = [min(solid(k).away(hub[i]) / radius[i] for i in axles[a]) for a in range(len(axles))]
                pick = mine if named else range(len(axles))
                if pick:
                    lies = role == "shocks" and not named and k not in sp.points and abs(solid(k).long[2]) < 0.15
                    share[min(pick, key=lambda a: near[a])]["links" if lies else role].append(k)  # (a steering damper holds no wheel up)
        for a in mine:
            _axle(sp, axles[a], share[a], hub, radius, solid, shape.frame, groups, pushers, parts)
            done |= set(axles[a])
    return L.Linkage(hub, radius, groups, pushers, parts)


def _chosen(which: str, axles: list[list[int]]) -> list[int]:
    n = len(axles)
    if which == "front":
        return [0]
    if which == "rear":
        return [n - 1] if n > 1 else [0]
    if which == "all":
        return list(range(n))
    k = int(which) - 1
    if not 0 <= k < n:
        raise VehicleError(f"there is no axle {which}: it has {n}, counted from the front")
    return [k]


def _axle(sp, idx, own, hub, radius, solid, frame, groups, pushers, parts) -> None:
    """One axle's groups, springs and moving parts, added to the lists."""
    kind = sp.type
    pairs = len(idx) > 1 and float(np.ptp(hub[idx, 1])) > 0.5 * float(radius[idx].max())
    gives = bool(own["springs"] or own["shocks"])
    beam = own["axle"]
    arms = [*own["arms"], *own["upper_arms"]]
    per: dict[int, list[str]] = {i: [] for i in idx}
    for k in arms:
        per[_nearest(solid(k).mid, idx, hub)].append(k)
    whole = [k for k in beam if np.ptp(solid(k).p[:, 1]) > 0.5 * float(np.ptp(hub[idx, 1]))] if pairs else []
    if not whole and (kind not in ("auto", "fixed", "solid axle", "pivot axle") or kind == "auto" and all(per.values())):
        own["links"] = [*own["links"], *beam]  # half an axle to each wheel, and arms that carry them: drive shafts
        beam = []
    if kind == "auto":
        most = max(len(v) for v in per.values())
        tall = max((float(np.ptp([solid(k).mid[2] for k in v])) for v in per.values() if v), default=0.0)
        if beam and pairs:
            kind = "solid axle" if gives else "pivot axle" if any(L.PIN.search(k) for k in beam) else "fixed"
        elif most >= 2 and (own["upper_arms"] or tall > 0.2 * float(radius[idx].max())):
            kind = "double wishbone"
        elif most:
            struts = [k for k in own["shocks"] if "strut" in k.lower()]
            kind = "strut" if struts else "arm"
        elif any("fork" in k.lower() for k in own["shocks"] + own["rods"]):
            kind = "fork"
        else:
            kind = "straight"
    ends = {}
    for k, v in sp.points.items():
        ends[k] = np.asarray(v, np.float64) @ frame
    if kind in ("fixed", "solid axle", "pivot axle"):
        if kind != "fixed" and not pairs:
            raise VehicleError(f"a {kind} needs a wheel on each side")
        way = None
        if kind == "solid axle":
            way = L.Beam(list(idx), hub)
        elif kind == "pivot axle":
            m = hub[idx].mean(0)
            pin = solid(beam[0]).mid if beam else m
            way = L.Beam(list(idx), hub, np.array([m[0], m[1], pin[2]]))
        g = len(groups)
        groups.append(L.Group(kind, list(idx), way, sp))
        if kind != "fixed":
            parts.extend(L.Moving(k, "ride", g, "axle") for k in beam)
            _pushers(sp, g, kind, {"axle": beam}, own, ends, solid, hub[idx].mean(0), pushers, parts)
            if kind == "pivot axle" and way is not None:  # the pin: as stiff as if it sat fast
                pushers.append(L.Pusher("its pin", way.mid + L.UP, way.mid.copy(), g, "axle", leaf=True))
        parts.extend(L.Moving(k, "ride", g, f"knuckle{_nearest(solid(k).mid, idx, hub)}") for k in own["uprights"])
        _links({i: g for i in idx}, "axle" if way is not None else None, idx, [*own["links"], *arms], ends, solid, hub, radius, parts, beam)
        return
    at: dict[int, int] = {}
    for i in idx:
        only = {r: [k for k in v if _nearest(solid(k).mid, idx, hub) == i] for r, v in own.items() if r != "links"}
        mine = sorted(per[i], key=lambda k: (k in own["upper_arms"], solid(k).mid[2]))
        side = np.array([0.0, math.copysign(1.0, hub[i, 1]) if pairs else 1.0, 0.0])
        g = at[i] = len(groups)
        on: dict[str, list[str]] = {"upright": only["uprights"]}
        most = float(radius[i])
        if kind == "straight":
            way = L.Straight(hub[i])
        elif kind == "fork":
            line = [k for k in only["shocks"] + only["rods"] + only["springs"]]
            d = solid(line[0]).long if line else L.UP
            d = d if d[2] > 0 else -d
            if d[2] < 0.3:
                raise VehicleError(f"{line[0]} lies too flat to be a fork")
            way = L.Straight(hub[i], d)
        elif kind == "arm":
            if not mine:
                raise VehicleError(_lacks("an arm", "arm", i, hub))
            hinge, _, axis = _joints(mine[0], ends, solid, hub[i], side, False)
            way = L.Arm(hub[i], hinge, axis, most)
            on["arms"] = mine
        elif kind == "double wishbone":
            if len(mine) < 2:
                raise VehicleError(_lacks("two arms, one above the other,", "arm", i, hub))
            a, b = (_joints(k, ends, solid, hub[i], side, True) for k in (mine[0], mine[-1]))
            way = L.Wishbones(hub[i], a[0], a[2], a[1], b[0], b[2], b[1], most)
            on["arms"], on["upper_arms"] = [mine[0]], mine[1:]
        else:
            if not mine:
                raise VehicleError(_lacks("a lower arm", "arm", i, hub))
            if not only["shocks"] + only["springs"]:
                raise VehicleError(_lacks("a strut", "strut", i, hub))
            hinge, out, axis = _joints(mine[0], ends, solid, hub[i], side, True)
            k = (only["shocks"] or only["springs"])[0]
            top = ends[k][0] if k in ends else solid(k).ends[int(np.argmax(solid(k).ends[:, 2]))]
            way = L.Strut(hub[i], hinge, axis, out, top, most)
            on["arms"] = mine
        groups.append(L.Group(kind, [i], way, sp))
        for carrier in ("arms", "upper_arms"):
            parts.extend(L.Moving(k, "ride", g, carrier) for k in on.get(carrier, []))
        parts.extend(L.Moving(k, "ride", g, f"knuckle{i}") for k in only["uprights"])
        _pushers(sp, g, kind, on, only, ends, solid, hub[i], pushers, parts)
    _links(at, None, idx, own["links"], ends, solid, hub, radius, parts, [])


def _lacks(what: str, word: str, i: int, hub) -> str:
    where = f"{'left' if hub[i, 1] > 0 else 'right'} wheel at {hub[i, 0]:.2f} m"
    return f"the {where} has no part for {what} to carry it: call it {word}, or name it in the Suspension node"


def _nearest(p: np.ndarray, idx, hub) -> int:
    return min(idx, key=lambda i: float(np.linalg.norm((p - hub[i])[:2])))


def _joints(k: str, ends, solid, hub, side, across: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(its hinge on the body, its end at the wheel, the way the hinge lies)."""
    s = solid(k)
    if k in ends:
        a, b = ends[k]
    elif across:  # a wishbone, wide where it is hinged: from the inner side to the outer
        a, b = s.end(-side), s.end(side)
    else:
        e = s.ends
        far = int(np.argmax(np.linalg.norm((e - hub)[:, [0, 2]], axis=1) + 0.2 * np.linalg.norm(e - hub, axis=1)))
        a, b = e[far], e[1 - far]
    d = hub - a if not across else b - a
    flat = np.array([d[0], d[1], 0.0])
    n = float(np.linalg.norm(flat))
    if n < 1e-6:
        raise VehicleError(f"{k} stands upright: an arm has to lie, from its hinge to its wheel (set Points)")
    flat /= n
    if across:
        flat = np.array([0.0, math.copysign(1.0, d[1]), 0.0])  # hinged fore and aft
    elif abs(flat[0]) > math.cos(math.radians(30.0)) or k not in ends and abs((e[far] - e[1 - far])[0]) > 2.0 * abs((e[far] - e[1 - far])[1]):
        flat = np.array([math.copysign(1.0, d[0]), 0.0, 0.0])  # a trailing arm, whatever its wheel stands out to the side
    elif abs(flat[1]) > math.cos(math.radians(20.0)):
        flat = np.array([0.0, math.copysign(1.0, d[1]), 0.0])
    return a, b, np.cross(L.UP, flat)


def _pushers(sp, g: int, kind: str, on, own, ends, solid, middle, pushers, parts) -> None:
    """The springs and shocks of one group."""
    rods = list(own["rods"])
    slides = []
    for k in own["shocks"]:
        s = solid(k)
        top, low = ends[k] if k in ends else _up_down(s)
        rod = min(rods, key=lambda r: solid(r).away(low), default=None)
        if rod is not None:
            rods.remove(rod)
            low = ends[rod][1] if rod in ends else solid(rod).ends[int(np.argmax(np.linalg.norm(solid(rod).ends - top, axis=1)))]
        c = _carrier(kind, on, solid, low)
        slides.append((k, top, low, c))
        parts.append(L.Moving(k, "body" if rod else "stretch", g, c, top, low))
        if rod is not None:
            parts.append(L.Moving(rod, "rod", g, c, top, low))
    parts.extend(L.Moving(k, "ride", g, _carrier(kind, on, solid, solid(k).ends[int(np.argmin(solid(k).ends[:, 2]))])) for k in rods)
    alone = set(range(len(slides)))
    for k in own["springs"]:
        s = solid(k)
        if k not in ends and abs(s.long[2]) < 0.5:  # it lies: a leaf spring, held at its ends, pushed in its middle
            low = s.mid.copy()
            low[:2] = s.p.mean(0)[:2]
            c = _carrier(kind, on, solid, low)
            pushers.append(L.Pusher(k, low, low, g, c, leaf=True))
            parts.append(L.Moving(k, "bend", g, c, s.ends[0], s.ends[1]))
            continue
        top, low = ends[k] if k in ends else _up_down(s)
        c = _carrier(kind, on, solid, low)
        with_ = next((j for j, (_, a, b, _c) in enumerate(slides) if j in alone and _beside(top, low, a, b)), None)
        if with_ is not None:  # round a shock: they share their mounts
            alone.discard(with_)
            _, a, b, c = slides[with_]
            pushers.append(L.Pusher(k, a, b, g, c, shock=True))
            d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
            parts.append(L.Moving(k, "stretch", g, c, a, b, (float((top - a) @ d), float((b - low) @ d))))
            continue
        pushers.append(L.Pusher(k, top, low, g, c))
        parts.append(L.Moving(k, "stretch", g, c, top, low))
    springs = bool(own["springs"])
    for j in sorted(alone):
        k, a, b, c = slides[j]
        pushers.append(L.Pusher(k, a, b, g, c, spring=not springs, shock=True))


def _up_down(s) -> tuple[np.ndarray, np.ndarray]:
    return tuple(s.ends[np.argsort(-s.ends[:, 2])])


def _beside(top, low, a, b) -> bool:
    d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    off = [float(np.linalg.norm((p - a) - ((p - a) @ d) * d)) for p in (top, low)]
    return max(off) < 0.15 * float(np.linalg.norm(b - a))


def _carrier(kind: str, on, solid, low: np.ndarray) -> str:
    """What the lower end sits on: the part that carries the wheel nearest to it."""
    if kind in ("solid axle", "pivot axle"):
        return "axle"
    if kind in ("straight", "fork", "strut"):
        return "upright"
    near = {c: min(solid(k).away(low) for k in ks) for c, ks in on.items() if ks}
    return min(near, key=lambda c: near[c]) if near else "upright"


def _links(at: dict[int, int], axle: str | None, idx, links, ends, solid, hub, radius, parts, beam) -> None:
    """Rods and shafts that keep their length: each end at a wheel or axle follows it, any other stays on the body. ``at``: wheel -> its
    group; ``axle``: what the wheels sit on, when that is one beam."""
    r = float(radius[idx].max())
    for k in links:
        e = np.asarray(ends.get(k, solid(k).ends))
        who = [min(idx, key=lambda i, p=p: float(np.linalg.norm(p - hub[i]))) for p in e]
        near = [float(np.linalg.norm(p - hub[i])) for p, i in zip(e, who, strict=True)]
        if max(near) < r and who[0] != who[1]:  # from wheel to wheel
            if axle and not STEERS.search(k):
                parts.append(L.Moving(k, "ride", at[idx[0]], axle))
            else:
                parts.append(L.Moving(k, "rod", at[who[1]], f"knuckle{who[1]}", e[0], e[1], far=(at[who[0]], f"knuckle{who[0]}")))
            continue
        if axle and beam:
            near = [min(solid(b).away(p) for b in beam) for p in e]
        w = 1 if k in ends else int(np.argmin(near))
        parts.append(L.Moving(k, "rod", at[who[w]], axle or f"knuckle{who[w]}", e[1 - w], e[w]))
