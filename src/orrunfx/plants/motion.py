# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants that move: wind, and leaning away from (or towards) someone (docs/PLANTS.md "Wind").

Wind bends a plant from its foot up, sways its branches and flutters its leaves. All three are one smooth field of
displacement, so wood and leaves stay together. How fast a tree sways follows its height and trunk (Moore and Maguire 2004: the
natural frequency of a conifer is 0.0766 + 3.1219 D / H^2, D in cm, H in m). Gusts travel over the land with the wind. Copies
share a few poses, each plant with a time of its own; plants near the camera can have a pose to themselves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import instances as I
from ..core.geometry import Geometry
from ..core.np_compat import trapezoid
from ..terrain.fmath import hash2, unit


@dataclass(frozen=True)
class Wind:
    speed: float = 5.0  # m/s
    way: float = 0.0  # degrees from +x that it blows to
    gusts: float = 0.5  # how much its speed changes, 0..1
    gust_size: float = 30.0  # m between gusts
    bend: float = 1.0  # how much plants give, all together
    branches: float = 1.0
    leaves: float = 1.0
    calm_under: float = 0.0  # no wind lower than this over the ground, m (deep in a wood)
    gone: float | None = None  # m the gusts have travelled since the shot began; None: speed x time

    def ahead(self) -> np.ndarray:
        a = np.radians(self.way)
        return np.array([np.cos(a), np.sin(a), 0.0])


def beat(height: float, trunk_cm: float | None = None) -> float:
    """Sways a second. Low plants without a known trunk: grass-like, about 1/sqrt(height)."""
    if trunk_cm is None:
        return float(np.clip(1.3 / np.sqrt(max(height, 0.02)), 0.12, 6.0))
    return float(np.clip(0.0766 + 3.1219 * trunk_cm / max(height, 0.5) ** 2, 0.08, 6.0))


def gust(w: Wind, xy: np.ndarray, t: float) -> np.ndarray:
    """Wind speed over the mean, at places and a time: waves that travel with the wind."""
    d = w.ahead()[:2]
    s = (xy @ d - (w.speed * t if w.gone is None else w.gone)) / max(w.gust_size, 1e-3)
    c = xy @ np.array([-d[1], d[0]]) / max(w.gust_size, 1e-3)
    n = np.sin(2 * np.pi * s + 1.7 * np.sin(1.9 * c)) * 0.5 + np.sin(2 * np.pi * (0.43 * s + 0.31 * c) + 2.1) * 0.35 + np.sin(2 * np.pi * (2.3 * s - 0.6 * c) + 4.4) * 0.15
    return np.maximum(1.0 + w.gusts * n, 0.0)


def bent(P: np.ndarray, leaf: np.ndarray | bool, H: float, wind: float, w: Wind, t: float, f: float, ahead: np.ndarray, seed: int = 0) -> np.ndarray:
    """Points of a plant of height ``H`` standing on the origin, in a wind of ``wind`` m/s towards ``ahead`` (in the plant's own
    space) at a time. Lengths along the plant are kept."""
    P = np.asarray(P, float)
    if not len(P) or wind <= 0 or H <= 0:
        return P.copy()
    ph = 2 * np.pi * unit(hash2(np.arange(8), seed, 3, 91))
    u = np.clip(P[:, 2] / H, 0.0, 1.2)
    # push grows with the square of the speed until the crown streamlines (about linear above 10 m/s)
    push = 0.10 * min(wind / 10.0, 1.0) ** 2 * max(1.0, wind / 10.0)
    sway = push * w.bend * (1.0 + 0.45 * np.sin(2 * np.pi * f * t + ph[0]) + 0.15 * np.sin(2 * np.pi * 1.73 * f * t + ph[1]))
    across = push * w.bend * 0.25 * np.sin(2 * np.pi * 0.91 * f * t + ph[2])
    side = np.cross([0.0, 0.0, 1.0], ahead)
    lean = ahead * sway + side * across  # radians at the top
    a = float(np.linalg.norm(lean))
    out = P.copy()
    if a > 1e-9:  # an arc: the angle grows from the foot, the length stays
        way = lean / a
        z = P[:, 2]
        k = np.clip(a * 2.0, 0, 2.4) / H
        th = k * np.clip(z, 0.0, None)
        run = np.where(th > 1e-6, (1.0 - np.cos(th)) / k, 0.0)
        up = np.where(z > 0, np.sin(th) / k, z)
        off = P @ way  # what stands out from the axis turns with it
        flat = P * [1.0, 1.0, 0.0]
        out = flat - off[:, None] * way + way * (run + off * np.cos(th))[:, None]
        out[:, 2] = up - off * np.sin(th)
    r = np.hypot(P[:, 0], P[:, 1])
    if w.branches > 0:
        # neighbours on a branch move alike: phases change slowly through the crown
        g = np.arctan2(P[:, 1], P[:, 0])
        q = 2 * np.pi * (2.1 * f * t) + 2.0 * np.sin(g * 2 + ph[3]) + P[:, 2] * (9.0 / H)
        am = w.branches * push * 0.55 * r * np.minimum(u * 2.0, 1.0)
        out[:, 2] += am * np.sin(q + ph[4])
        out += (side * (am * 0.6 * np.sin(1.31 * q + ph[5]))[:, None]) + (ahead * (am * 0.4 * np.sin(0.83 * q + ph[6]))[:, None])
    if w.leaves > 0 and np.any(leaf):
        c = H / 45.0 if H > 1.5 else H / 14.0  # about a leaf's length
        s = P / max(c, 1e-4)
        fast = 2 * np.pi * min(2.0 + 0.45 * wind, 8.0) * t
        k = w.leaves * min(wind / 8.0, 1.5) * c * 0.16 * np.minimum(u * 6.0, 1.0) * leaf
        out[:, 0] += k * np.sin(fast + s[:, 1] * 1.9 + s[:, 2] * 1.3 + ph[7])
        out[:, 1] += k * np.sin(fast * 1.17 + s[:, 2] * 2.1 + s[:, 0] * 1.1)
        out[:, 2] += k * np.sin(fast * 0.89 + s[:, 0] * 1.7 + s[:, 1] * 1.5)
    return out


def _leafy(g: Geometry) -> np.ndarray:
    """1 for points of leaves and petals, 0 for wood."""
    if not g.count("prim") or not g.has_attrib("prim", "part_of"):
        return np.ones(g.count("point"))
    part = g.read("prim", "part_of").astype(str)
    names, which = np.unique(part, return_inverse=True)
    wood = np.array([any(k in n for k in ("wood", "bark", "stem", "twig", "trunk")) for n in names])
    out = np.zeros(g.count("point"))
    out[np.asarray(g.vertex_point)] = 1.0 - wood[which][g.vertex_prim()]
    return out


def moved(g: Geometry, change, later=None, dt: float = 1.0) -> Geometry:
    """``g`` with ``change(points, leafy)`` made to its points, in its copies too (copies that stand somewhere are carried).
    ``later``: the same change ``dt`` seconds on, for how fast each point moves (motion blur)."""
    if not g.count("point"):
        return g
    m = I.is_copy(g)
    out = g.copy()
    P = np.array(g.P, float)
    if (~m).any() or g.count("prim"):
        P[~m] = change(P[~m], _leafy(g)[~m])
    if m.any():
        A = I.axes(g)
        still = m & (np.abs(P).max(1) < 1e-9) & (np.abs(A - np.eye(3)).max((1, 2)) < 1e-9)
        first = int(np.argmax(m))
        if not still.any() and m.sum() > 1 and (np.ptp(P[m], axis=0).max() < 1e-9 and np.abs(A[m] - A[first]).max() < 1e-9):
            still = m  # (moved or turned as a whole since)
        if still.any():  # parts of one plant, held apart only to save memory
            ref = np.asarray(g.read("point", I.REF))
            refs = list(g.refs)
            B, at = A[first], np.array(P[first])
            back = np.linalg.inv(B)
            here = lambda f: None if f is None else lambda Q, leaf: (f(Q @ B.T + at, leaf) - at) @ back.T  # noqa: E731
            for k in np.unique(ref[still]):
                refs[k] = moved(refs[k], here(change), here(later), dt)
            out.refs = tuple(refs)
        rest = m & ~still
        if rest.any():
            P[rest] = change(P[rest], np.ones(int(rest.sum())))
    out.set_attrib("point", "P", P)
    if later is not None:
        out.set_attrib("point", I.VELOCITY, (moved(without_velocity(g), later).P - P) / dt, type="vector")
    return out


ONE = "one_plant"  # a number that the parts of one plant share (Generate Plant writes it): they move together, however they are kept


def _by_plant(g: Geometry, change) -> Geometry:
    """``change(part, whether it is one plant)`` made to every plant that Generate Plant marked, and to all the rest at once."""
    num = np.asarray(g.read("point", ONE), np.int64)
    kinds = np.unique(num)
    if len(kinds) == 1:
        return change(g, bool(kinds[0]))
    return Geometry.merge([change(g.delete("point", num != k), bool(k)) for k in kinds])


def without_velocity(g: Geometry) -> Geometry:
    if not g.has_attrib("point", I.VELOCITY):
        return g
    out = g.copy()
    out.remove_attrib("point", I.VELOCITY)
    return out


def blow(g: Geometry, w: Wind, t: float, poses: int = 4, eye=None, own_within: float = 0.0, most_own: int = 200, force=None, blur: float = 0.0) -> Geometry:
    """Plants (copies) in the wind at a time in seconds. ``poses``: how many each shape has at once. ``own_within``: copies nearer
    than this to ``eye`` get a pose of their own (at most ``most_own``). ``force(P, t) -> (n, 3)`` m/s: more air movement.
    ``blur`` s: write down how fast every point moves, from where it is that much later (finals smear it over the shutter)."""
    if g.has_attrib("point", ONE):
        return _by_plant(g, lambda part, one: _blow(part, w, t, poses, eye, own_within, most_own, force, blur, one))
    return _blow(g, w, t, poses, eye, own_within, most_own, force, blur, False)


def _blow(g: Geometry, w: Wind, t: float, poses, eye, own_within, most_own, force, blur, one: bool) -> Geometry:
    m = I.is_copy(g)
    if one or not m.any():
        lo, hi = I.box_of(g)
        at = np.array([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]])
        v, way = _air(w, np.c_[at, lo[2:3]], t, force)
        foot = np.array([at[0, 0], at[0, 1], lo[2]])
        H = float(hi[2] - lo[2])
        at = lambda Q, leaf, t: bent(Q - foot, leaf, H, v[0], w, t, beat(H), way[0], 1) + foot  # noqa: E731
        return moved(g, lambda Q, leaf: at(Q, leaf, t), (lambda Q, leaf: at(Q, leaf, t + blur)) if blur > 0 else None, blur or 1.0)
    rows = np.flatnonzero(m)
    P, A = np.asarray(g.P, float)[rows], I.axes(g)[rows]
    which = np.asarray(g.read("point", I.REF))[rows]
    ident = np.asarray(g.read("point", "id"), np.int64)[rows] if g.has_attrib("point", "id") else rows
    v, way = _air(w, P, t, force)
    h = hash2(ident & 0xFFFFFFFF, ident >> 32, 5, 77)
    pose = (h % max(poses, 1)).astype(np.int64)
    own = np.zeros(len(rows), bool)
    if eye is not None and own_within > 0:
        d = np.linalg.norm(P - np.asarray(eye, float), axis=1)
        near = np.argsort(d, kind="stable")[:most_own]
        own[near[d[near] < own_within]] = True
    # wind strengths in steps, so that plants in a gust and in a lull don't share a pose
    top = max(float(v.max()), 1e-6)
    steps = 3 if poses > 1 else 1
    lv = np.minimum((v / top * steps).astype(np.int64), steps - 1)
    # each plant is turned its own way, and the wind must push them all the same way: directions in the plant's space, in steps
    x = np.einsum("nji,nj->ni", A, way)
    ang = np.arctan2(x[:, 1], x[:, 0])
    turns = 12 if poses > 1 else 6
    tn = np.round(ang / (2 * np.pi) * turns).astype(np.int64) % turns
    size = np.cbrt(np.abs(np.linalg.det(A)))
    key = np.stack([which, tn, lv, np.where(own, 0, pose), np.where(own, 1 + np.arange(len(rows)), 0)], 1)
    kinds, of = np.unique(key, axis=0, return_inverse=True)
    of = of.reshape(-1)
    refs, tall = [], {}
    count = np.bincount(of)
    mean = np.bincount(of, v) / count
    big = np.bincount(of, size) / count
    first = np.full(len(kinds), 0)
    first[of[::-1]] = np.arange(len(rows))[::-1]
    for i, (k, tnk, _lv, ps, mine) in enumerate(kinds):
        ref = g.refs[k]
        if k not in tall:
            lo, hi = I.box_of(ref)
            tall[k] = max(float(hi[2]), 1e-3)
        H = tall[k]
        a = ang[first[i]] if mine else 2 * np.pi * tnk / turns
        ahead = np.array([np.cos(a), np.sin(a), 0.0])
        f = beat(H * big[i])
        sd = int(ps) if not mine else 1000 + int(h[first[i]] % 100_000)
        at = lambda Q, leaf, t, H=H, s=mean[i], f=f, ah=ahead, sd=sd: bent(Q, leaf, H, s, w, t, f, ah, sd)  # noqa: E731
        refs.append(moved(ref, lambda Q, leaf, at=at: at(Q, leaf, t), (lambda Q, leaf, at=at: at(Q, leaf, t + blur)) if blur > 0 else None, blur or 1.0))
    # what is left of the direction after the steps: a small turn would twist the plant, so it stays
    out = g.copy()
    new = np.asarray(g.read("point", I.REF)).copy()
    new[rows] = of
    out.refs = tuple(refs)
    out.set_attrib("point", I.REF, new, type="int")
    return out


def travelled(keys, frame: float, fps: float) -> float:
    """How far a wind whose speed is keyframed has carried its gusts by a frame: the sum of its speeds, not the last one times
    the time, which would rush gusts past while the speed changes."""
    from ..core.animation import evaluate_keys

    n = max(int(np.ceil(abs(frame))), 1) * 2
    at = np.linspace(0.0, frame, n + 1)
    return float(trapezoid([evaluate_keys(keys, f) for f in at], at) / max(fps, 1e-6))


PLANTS = "plants"  # the name a force's Weights use for every plant


def air_of(forces, fps: float, t: float, name: str = ""):
    """The moving air of the scene's force objects at a time, as ``blow`` takes it; None when none of them moves air. A force's
    Weights name the plants by their wind node (``name``), or all of them as "plants". One that rides on a box counts where its
    own position says."""
    from ..coupling.forces import AIR, FEELS, KIND, ForceField, air_at, read_weights

    on = [f for f in forces if KIND.get(f.type) in AIR]
    if not on:
        return None
    field = ForceField(on, fps)
    field.advance(t)
    table = [read_weights(f.weights) for f in on]
    weights = np.array([own.get(name, own.get(PLANTS, rest)) for own, rest in table], float)
    recs, who = field.recs, sum(FEELS.values())
    if not len(recs) or not weights.any():
        return None
    return lambda P, _t: air_at(recs, P, who, weights)[0]


def _air(w: Wind, P: np.ndarray, t: float, force) -> tuple[np.ndarray, np.ndarray]:
    v = w.ahead() * (w.speed * gust(w, P[:, :2], t))[:, None]
    if force is not None:
        v = v + np.asarray(force(P, t), float)
    s = np.linalg.norm(v[:, :2], axis=1)
    return s, np.where(s[:, None] > 1e-9, np.column_stack([v[:, :2], np.zeros(len(v))]) / np.maximum(s, 1e-9)[:, None], w.ahead())


def react(g: Geometry, by: np.ndarray, reach: float, most: float = 40.0, how: str = "away", soft: float = 0.6) -> tuple[Geometry, np.ndarray]:
    """Copies that lean ``away`` from the nearest of the points ``by``, or ``towards`` it, up to ``most`` degrees; and how near each
    is, 0..1, which looks can read as ``near``."""
    from scipy.spatial import KDTree

    from ..scatter.trails import press
    from ..usermaps import _ease

    P = np.asarray(g.P, float)
    if not len(by) or reach <= 0:
        return g.copy(), np.zeros(len(P))
    if g.has_attrib("point", ONE) and np.asarray(g.read("point", ONE)).any():
        out = _by_plant(g, lambda part, one: _lean(part, by, reach, most, how, soft) if one else react(part.copy(), by, reach, most, how, soft)[0])
        return out, np.asarray(out.read("point", "near"), float)
    d, i = KDTree(by).query(P)
    near = np.asarray(_ease(d, reach, soft), float)
    way = (P - by[i])[:, :2] * (1.0 if how == "away" else -1.0)
    n = np.linalg.norm(way, axis=1, keepdims=True)
    way = np.where(n > 1e-9, way / np.maximum(n, 1e-9), [1.0, 0.0])
    M = I.matrices(g)
    M[:, :3, :3] = press(M[:, :3, :3], near, way, most)
    out = I.place(g, M)
    out.set_attrib("point", "near", near, type="float")
    return out, near


def _lean(g: Geometry, by, reach: float, most: float, how: str, soft: float) -> Geometry:
    """``react`` for one plant kept in parts: it leans about its foot as a whole."""
    lo, hi = I.box_of(g)
    foot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    turned, near = react(I.make(Geometry.from_points(foot[None]), [g], np.zeros(1, np.int64), np.eye(3)), by, reach, most, how, soft)
    T = np.eye(4)
    T[:3, :3] = I.axes(turned)[0]
    T[:3, 3] = foot - T[:3, :3] @ foot
    m = I.is_copy(g)
    out = I.place(g, T @ I.matrices(g)) if m.any() else g.copy()
    P = np.array(out.P, float)
    P[~m] = np.asarray(g.P, float)[~m] @ T[:3, :3].T + T[:3, 3]
    out.set_attrib("point", "P", P)
    out.set_attrib("point", "near", np.full(len(P), near[0]), type="float")
    return out
