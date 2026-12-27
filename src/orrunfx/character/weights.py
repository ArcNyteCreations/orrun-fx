# SPDX-License-Identifier: GPL-3.0-or-later
"""Which bones carry which skin, painted over what a character came with (docs/POSING.md, "Skin weights").

``Character.rig["weights"]`` holds only the skin points that were changed: ``points`` (how many the body has: another body's
paint is left out), and ``data``, their numbers, bones and shares. ``rig["weight_locks"]`` names the bones no tool changes.

A limb's skin hangs on several small bones that share its twist; a tool given the limb's joint works on all of them as one.

A point's shares always add up to one: what a bone gains, the others that are not locked lose in proportion, and what the last
bone loses its parent takes. A brush reaches over the connected skin only, so a finger's stroke never lands on its neighbour."""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import zlib
from functools import lru_cache

import numpy as np

from .bone_settings import still, without

KEY, LOCKS = "weights", "weight_locks"
MOST = 8  # bones a point follows
SMALL = 1e-4  # a share below this is none
HOWS = ("add", "subtract", "set", "smooth")
TOOLS = ("smooth", "mirror", "clean", "limit", "levels", "invert", "envelope", "gradient", "release", "restore")
FALLOFFS = ("smooth", "linear", "sharp", "flat")
ROUNDS = 6  # times a full smooth stroke averages with the neighbours


# -- what is kept ------------------------------------------------------------------------------------------------------
def packed(W: np.ndarray, base: np.ndarray) -> dict:
    """What tells the shares ``W`` (P, J) from ``base``; {} when nothing does."""
    at = np.flatnonzero((np.abs(W - base) > SMALL).any(1))
    if not len(at):
        return {}
    ji, w = slim(W[at])
    raw = at.astype("<u4").tobytes() + ji.astype("<u2").tobytes() + np.round(w * 65535).astype("<u2").tobytes()
    return {"points": len(W), "data": base64.b64encode(zlib.compress(raw, 6)).decode()}


def unpacked(kept: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, their bones (n, 8), their shares (n, 8))."""
    raw = zlib.decompress(base64.b64decode(kept["data"], validate=True))
    n, left = divmod(len(raw), 4 + 4 * MOST)
    if left:
        raise ValueError("rig weights: the painted shares are cut short")
    at = np.frombuffer(raw, "<u4", n).astype(np.int64)
    ji = np.frombuffer(raw, "<u2", n * MOST, 4 * n).reshape(n, MOST).astype(np.int64)
    w = np.frombuffer(raw, "<u2", n * MOST, (4 + 2 * MOST) * n).reshape(n, MOST) / 65535.0
    return at, ji, w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def checked(v) -> dict:
    if not isinstance(v, dict) or set(v) != {"points", "data"}:
        raise ValueError("rig weights: {points, data}, as the weight commands write them")
    out = {"points": int(v["points"]), "data": str(v["data"])}
    try:
        at, _ji, _w = unpacked(out)
    except (binascii.Error, zlib.error) as e:
        raise ValueError(f"rig weights: the painted shares can't be read ({e})") from None
    if len(at) and at.max() >= out["points"]:
        raise ValueError("rig weights: a painted point the body doesn't have")
    return out


def slim(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 8 strongest bones of each row and their shares, adding up to one."""
    k = min(MOST, W.shape[1])
    ji = np.argpartition(-W, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(W, ji, 1)
    order = np.argsort(-w, axis=1, kind="stable")
    ji, w = np.take_along_axis(ji, order, 1), np.take_along_axis(w, order, 1)
    w = np.where(w > SMALL, w, 0.0)
    ji = np.where(w > 0, ji, ji[:, :1])
    if k < MOST:
        ji, w = (np.concatenate([x, np.zeros((len(x), MOST - k), x.dtype)], 1) for x in (ji, w))
    return ji, w / np.maximum(w.sum(1, keepdims=True), 1e-12)


def fitting(W: np.ndarray, locked) -> np.ndarray:
    """The same with at most 8 bones a point: the weakest go and the others that are not locked take what they had."""
    over = np.flatnonzero((W > SMALL).sum(1) > MOST)
    if not len(over):
        return W
    out, w = W.copy(), W[over]
    held = np.zeros(W.shape[1], bool)
    held[list(locked)] = True
    order = np.argsort(-(w + held * (w > SMALL)), axis=1, kind="stable")[:, :MOST]
    new = np.zeros_like(w)
    np.put_along_axis(new, order, np.take_along_axis(w, order, 1), 1)
    free = new[:, ~held].sum(1)
    room = 1 - new[:, held].sum(1)
    new[:, ~held] *= (room / np.maximum(free, 1e-12))[:, None]
    out[over] = new
    return out


def dense(body, joints: int) -> np.ndarray:
    """(P, J) shares of a body's points."""
    ji, w = np.asarray(body.joint_indices), np.asarray(body.joint_weights, float)
    W = np.zeros((len(ji), joints))
    for c in range(ji.shape[1]):
        np.add.at(W, (np.arange(len(ji)), ji[:, c]), w[:, c])
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def fits(ch, rig: dict) -> bool:
    """Was the paint made on this body?"""
    return bool(rig.get(KEY)) and ch.body.joint_indices is not None and rig[KEY]["points"] == len(ch.body.points)


def painted(ch, rig: dict):
    """The character with its painted shares, and none for bones that move no skin; ``as_made`` on it is the one it came as. ``ch`` itself
    when nothing is changed."""
    off = [j for j in still(rig) if j in ch.skeleton.joints] if ch.body.joint_indices is not None else []
    if off:
        made = painted(ch, {KEY: rig[KEY]} if rig.get(KEY) else {})
        ji, w = slim(without(ch, dense(made.body, len(ch.skeleton.joints)), off))
        out = dataclasses.replace(ch, body=dataclasses.replace(ch.body, joint_indices=ji, joint_weights=w))
        out.as_made = ch
        return out
    if not fits(ch, rig):
        return ch
    at, ji, w = unpacked(rig[KEY])
    ji = np.minimum(ji, len(ch.skeleton.joints) - 1)
    have, share = np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights, float)
    if have.shape[1] < MOST:
        more = ((0, 0), (0, MOST - have.shape[1]))
        have, share = np.pad(have, more), np.pad(share, more)
    J, S = have.copy(), share.copy()
    J[at], S[at] = 0, 0.0
    J[at, :MOST], S[at, :MOST] = ji, w
    out = dataclasses.replace(ch, body=dataclasses.replace(ch.body, joint_indices=J, joint_weights=S))
    out.as_made = ch
    return out


def stamp(rig: dict) -> str:
    paint = hashlib.sha1(rig[KEY]["data"].encode()).hexdigest() if rig.get(KEY) else ""
    return " ".join((paint, *still(rig)))


# -- the skin as a net -------------------------------------------------------------------------------------------------
class Net:
    """A body's skin for the brush: its points at rest and which lie next to each other. Points in one place (a seam between two
    materials) count as one."""

    def __init__(self, ch):
        import scipy.sparse as sp
        from scipy.spatial import KDTree

        from ..flesh.setup import triangles

        self.x, self.faces = np.asarray(ch.body.points, float), triangles(ch)
        self.joints, self.parents = list(ch.skeleton.joints), [int(p) for p in ch.skeleton.parents]
        self.at = np.asarray(ch.skeleton.bind, float)[:, :3, 3]
        _u, self.one = np.unique(np.round(self.x / 1e-6).astype(np.int64), axis=0, return_inverse=True)
        self.one = self.one.ravel()
        n = int(np.max(self.one)) + 1
        first = np.zeros(n, int)
        first[self.one[::-1]] = np.arange(len(self.x))[::-1]
        self.first = first  # a point of the body for each place
        f = self.one[self.faces]
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        e = e[e[:, 0] != e[:, 1]]
        long = np.linalg.norm(self.x[first[e[:, 0]]] - self.x[first[e[:, 1]]], axis=1)
        self.far = sp.coo_matrix((np.maximum(long, 1e-9), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        self.far = self.far + self.far.T
        A = self.far.copy()
        A.data[:] = 1.0
        self.mean = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        self.edge = float(np.median(long)) if len(long) else 0.01
        self.tree = KDTree(self.x[first])

    def bone(self, joint: str) -> int:
        return self.joints.index(joint)

    def section(self, joint: str) -> list[int]:
        """The bone and the twist bones that carry the skin along it."""
        k = self.bone(joint)
        out = [k]
        for i, n in enumerate(self.joints):
            p = self.parents[i]
            while p >= 0 and "twist" in self.joints[p]:
                p = self.parents[p]
            if i != k and "twist" in n and p == k:
                out.append(i)
        return out

    def tip(self, j: int) -> np.ndarray:
        """Where the bone ends: at the joint after it, or a little on from the one before."""
        kids = [k for k, p in enumerate(self.parents) if p == j and "twist" not in self.joints[k] and np.linalg.norm(self.at[k] - self.at[j]) > 1e-4]
        if kids:
            count = [sum(self._under(k, m) for m in range(len(self.parents))) for k in kids]
            return self.at[kids[int(np.argmax(count))]]
        p = self.parents[j]
        return self.at[j] + (0.5 * (self.at[j] - self.at[p]) if p >= 0 else np.array([0, 0, 0.05]))

    def _under(self, top: int, j: int) -> bool:
        while j >= 0:
            if j == top:
                return True
            j = self.parents[j]
        return False

    def fall(self, path, radius: float, falloff: str = "smooth", through: bool = False) -> np.ndarray:
        """(places,) 0 to 1: how strongly a stroke along ``path`` (rest positions) touches each place of the skin."""
        from scipy.sparse.csgraph import dijkstra

        path = np.asarray(path, float).reshape(-1, 3)
        long = np.linalg.norm(np.diff(path, axis=0), axis=1)
        dots = np.array([path[0]] + [p for a, b, s in zip(path[:-1], path[1:], long, strict=True)
                                     for p in np.linspace(a, b, max(2, int(np.ceil(s / (0.5 * radius))) + 1))[1:]])  # fmt: skip
        out = np.zeros(len(self.first))
        ball = np.unique(np.concatenate(self.tree.query_ball_point(dots, radius * 1.6 + 2 * self.edge)).astype(int))
        if not len(ball):
            return out
        d = _to_path(self.x[self.first[ball]], path)
        t = np.clip(1 - d / radius, 0.0, 1.0)
        if not through:
            off, near = self.tree.query(dots)
            near = np.intersect1d(near, ball)
            if not len(near):  # beside the skin
                return out
            way = dijkstra(self.far[ball][:, ball], indices=np.searchsorted(ball, near), limit=radius * 1.6 + float(off.max()) + self.edge, min_only=True)
            t[~np.isfinite(way)] = 0.0
        out[ball] = t
        t = out
        return t * t * (3 - 2 * t) if falloff == "smooth" else t if falloff == "linear" else t * t if falloff == "sharp" else (t > 0).astype(float)

    def mirrored(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(the place on the other side of each place, how far off it lies, the bone on the other side of each bone)."""
        if not hasattr(self, "_mirror"):
            x = self.x[self.first] * [-1, 1, 1]
            off, at = self.tree.query(x)
            swap = np.array([self.joints.index(m) if (m := other(j)) in self.joints else k for k, j in enumerate(self.joints)])
            self._mirror = at, off, swap
        return self._mirror


def other(joint: str) -> str:
    """The same joint of the other side."""
    from .controls import bare

    side, name = bare(joint)
    if not side:
        return joint
    if joint[1] == "_" and joint[2:] == name:
        return ("r_" if side == "l" else "l_") + name
    return name + (".R" if side == "l" else ".L")


def _to_path(x: np.ndarray, path: np.ndarray) -> np.ndarray:
    if len(path) == 1:
        return np.linalg.norm(x - path[0], axis=1)
    out = np.full(len(x), np.inf)
    for a, b in zip(path[:-1], path[1:], strict=True):
        ab = b - a
        s = np.clip((x - a) @ ab / max(float(ab @ ab), 1e-18), 0, 1)
        out = np.minimum(out, np.linalg.norm(x - a - s[:, None] * ab, axis=1))
    return out


@lru_cache(maxsize=4)
def _net(key) -> Net:
    return Net(key.ch)


class _ById:
    """A character as a cache's key: the same one, not an equal one."""

    def __init__(self, ch):
        self.ch = ch

    def __hash__(self) -> int:
        return id(self.ch)

    def __eq__(self, o) -> bool:
        return self.ch is o.ch


def net_of(ch) -> Net:
    return _net(_ById(getattr(ch, "as_made", ch)))


# -- changing shares ---------------------------------------------------------------------------------------------------
def shared(net: Net, W: np.ndarray, x: np.ndarray, bones: list[int], want: np.ndarray, locked) -> np.ndarray:
    """Rows ``W`` (of the points ``x``) with ``want`` as the share of ``bones`` together: the others that are not locked make room in
    proportion, or the parent takes what is left when there is no other. Among ``bones`` it goes as it did, or to the nearest ones."""
    mine = np.zeros(W.shape[1], bool)
    mine[bones] = True
    free = ~mine
    free[list(locked)] = False
    own = W[:, bones].sum(1)
    room = np.clip(1 - W[:, ~free].sum(1) + own, 0.0, 1.0)  # what is not held by locked bones
    want = np.clip(want, 0.0, room)
    rest, now = room - want, W[:, free].sum(1)
    out = W.copy()
    out[:, free] *= (rest / np.maximum(now, 1e-12))[:, None]
    none = (now <= 1e-9) & (rest > 1e-9)
    if none.any():
        up = net.parents[bones[0]]
        while up >= 0 and not free[up]:
            up = net.parents[up]
        if up >= 0:
            to = [i for i in net.section(net.joints[up]) if free[i]]
            out[np.ix_(none, to)] = _split(net, x[none], to) * rest[none, None]
        else:  # nobody can take it: it stays
            want = np.where(none, room, want)
    split = np.where(own[:, None] > SMALL, W[:, bones] / np.maximum(own, SMALL)[:, None], _split(net, x, bones))
    out[:, bones] = split * want[:, None]
    return out


def _split(net: Net, x: np.ndarray, bones: list[int]) -> np.ndarray:
    """(n, bones) how a share of a section goes to its bones at the points ``x``: to the nearest."""
    near = 1 / np.maximum(np.linalg.norm(x[:, None] - net.at[bones][None], axis=2), 1e-3) ** 4
    return near / near.sum(1, keepdims=True)


def _ones(net: Net, W: np.ndarray) -> np.ndarray:
    return W[net.first]


def _evened(net: Net, w: np.ndarray, by: np.ndarray, locked, rounds: int = ROUNDS) -> tuple[np.ndarray, np.ndarray]:
    """(the places ``by`` touches, their shares averaged with their neighbours', as strongly as it says); locked bones' stay."""
    free = np.ones(w.shape[1], bool)
    free[list(locked)] = False
    at = np.flatnonzero(by > 0)
    if not len(at):
        return at, w[at]
    mean = net.mean[at]
    around = np.unique(np.concatenate([at, mean.indices]))
    mean, on = mean[:, around], np.searchsorted(around, at)
    use = np.flatnonzero((w[around] > 0).any(0) & free)  # the bones there
    v, b, keep = w[np.ix_(around, use)], by[at, None], 1 - w[np.ix_(at, np.flatnonzero(~free))].sum(1)
    for _ in range(rounds):
        new = v[on] + b * (mean @ v - v[on])
        s = new.sum(1)
        good = s > 1e-9
        v[on[good]] = new[good] * (keep[good] / s[good])[:, None]
    out = w[at].copy()
    out[:, use] = v[on]
    return at, out


def touched(net: Net, w: np.ndarray, joint: str, path, radius: float, value: float = 1.0, strength: float = 1.0, how: str = "add",
            falloff: str = "smooth", mirror: bool = False, through: bool = False, locks=()) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(the places a stroke changes, their new shares), from every place's shares ``w``. ``stroke`` says what the settings do."""
    locked = {net.bone(j) for j in locks if j in net.joints}
    sides = [(np.asarray(path, float).reshape(-1, 3), joint)]
    if mirror:
        sides.append((sides[0][0] * [-1, 1, 1], other(joint) if other(joint) in net.joints else joint))
    falls = [net.fall(p, radius, falloff, through) * strength for p, _j in sides]
    if mirror and (sides[1][1] == joint or how == "smooth"):  # a bone in the middle: one wide stroke
        sides, falls = sides[:1], [np.maximum(*falls)]
    at = np.flatnonzero(np.max(falls, axis=0) > 0)
    x, now = net.x[net.first[at]], w[at]
    for (_p, j), by in zip(sides, falls, strict=True):
        if how == "smooth":
            return at, _evened(net, w, by, locked)[1]
        k, on = net.section(j), by[at] > 0
        b, own = by[at][on], now[on][:, k].sum(1)
        want = own + b * (value - own) if how == "set" else own + b * value * (1 if how == "add" else -1)
        now[on] = shared(net, now[on], x[on], k, want, locked - set(k))
    return at, now


def stroke(net: Net, W: np.ndarray, *args, **how) -> np.ndarray:
    """The shares after one stroke. ``add`` and ``subtract`` change ``joint``'s share by ``value``, ``set`` brings it to ``value``,
    ``smooth`` evens out every bone's; all of it by ``strength`` in the middle of the brush."""
    w = _ones(net, W)
    at, rows = touched(net, w, *args, **how)
    w[at] = rows
    return w[net.one]


def tool(net: Net, W: np.ndarray, base: np.ndarray, what: str, joint: str = "", amount: float = 1.0, side: str = "l", low: float = 0.0,
         high: float = 1.0, radius: float = 0.0, start=None, end=None, locks=()) -> np.ndarray:  # fmt: skip
    """One of ``TOOLS`` over the whole skin (``weight_tool`` says what each does)."""
    locked = {net.bone(j) for j in locks if j in net.joints}
    w, x, k = _ones(net, W), net.x[net.first], net.section(joint) if joint else []
    now, others = w[:, k].sum(1), locked - set(k)
    if what == "restore":
        if not joint:
            return base.copy()
        w = shared(net, w, x, k, _ones(net, base)[:, k].sum(1), others)
    elif what == "smooth":
        by = np.full(len(w), float(np.clip(amount, 0, 1))) if not k else np.clip(net.mean @ (now > SMALL) + (now > SMALL), 0, 1) * amount
        at, rows = _evened(net, w, by, locked)
        w[at] = rows
    elif what == "mirror":
        from .controls import bare

        at, _off, swap = net.mirrored()
        left = np.sign(sum(net.at[i, 0] * {"l": 1, "r": -1, "": 0}[bare(j)[0]] for i, j in enumerate(net.joints)) or 1.0)
        to = x[:, 0] * left * (1 if side == "l" else -1) < -1e-6
        new = w[at][:, swap]
        for i in locked:
            new[:, i] = w[:, i]
        s = new.sum(1)
        ok = to & (s > 1e-9)
        w[ok] = new[ok] / s[ok, None]
    elif what in ("clean", "limit"):
        new = w.copy()
        if what == "clean":
            new[new < amount] = 0
        else:
            n = int(np.clip(round(amount), 1, MOST))
            np.put_along_axis(new, np.argsort(-new, axis=1, kind="stable")[:, n:], 0.0, axis=1)
        for i in locked:
            new[:, i] = w[:, i]
        s = new.sum(1)
        w = np.where(s[:, None] > 1e-9, new / np.maximum(s, 1e-9)[:, None], w)
    elif what == "levels":
        on = now > SMALL
        w[on] = shared(net, w[on], x[on], k, np.clip((now[on] - low) / max(high - low, 1e-6), 0, 1) ** (1 / max(amount, 1e-3)), others)
    elif what == "invert":
        w = shared(net, w, x, k, 1 - now, others)
    elif what == "envelope":
        d = _to_path(x, np.array([net.at[k[0]], net.tip(k[0])]))
        by = np.clip((2 * radius - d) / radius, 0, 1)  # all of it within the radius, none at twice that
        on = by > 0
        w[on] = shared(net, w[on], x[on], k, np.maximum(now[on], by[on] * amount), others)
    elif what == "gradient":
        a, b = np.asarray(start, float), np.asarray(end, float)
        ab = b - a
        t = np.clip((x - a) @ ab / max(float(ab @ ab), 1e-18), 0, 1)
        on = now > SMALL
        w[on] = shared(net, w[on], x[on], k, high + (low - high) * t[on], others)
    elif what == "release":
        up = net.parents[k[0]]
        while up in locked:
            up = net.parents[up]
        if up < 0:
            raise ValueError("the first bone has none to hand its skin to")
        to = [i for i in net.section(net.joints[up]) if i not in locked]
        w[:, to] += _split(net, x, to) * now[:, None]
        w[:, k] = 0
    return w[net.one]


def colours(share: np.ndarray) -> np.ndarray:
    """(n, 3) sRGB bytes: blue for none of it, green for half, red for all of it, as rig tools show it."""
    s = np.asarray(share, float)
    stops = np.array([[0.12, 0.22, 0.80], [0.10, 0.62, 0.88], [0.10, 0.70, 0.25], [0.95, 0.80, 0.10], [0.85, 0.08, 0.05]])
    at = np.linspace(0, 1, len(stops))
    return np.round(255 * np.stack([np.interp(s, at, stops[:, c]) for c in range(3)], 1)).astype(np.uint8)
