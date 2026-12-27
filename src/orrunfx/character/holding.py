# SPDX-License-Identifier: GPL-3.0-or-later
"""A hand closed round a handle (docs/plans/sword-and-shield.md): where the handle lies in it and how far each finger bends.

The handle is a bar of some thickness that lies across the palm, against it. Each finger closes as a hand does: the first joint
bends until that part of the finger touches the bar, then the next one. Where the bar lies along the palm is chosen so that the fingers
fit it best; the thumb comes round the other way, over the first fingers. All of it follows from the joints and the skin of this body, so
it fits a child's hand and an ogre's."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")
OPEN = 4.0  # degrees: a finger that reaches nothing still bends this much
FULL = (95.0, 105.0, 75.0)  # degrees the joints of a finger can bend at most, inside the body's own limits


@dataclass(frozen=True)
class Grip:
    """Where to take hold of a thing, in its own coordinates [m]."""

    at: tuple = (0.0, 0.0, 0.0)
    along: tuple = (0.0, 0.0, 1.0)  # out of the hand on the thumb's side
    front: tuple = (1.0, 0.0, 0.0)  # what faces the way ``faces`` says
    faces: str = "knuckles"  # "knuckles" (a blade's edge) or "back" (a shield's face, on the back of the hand's side)
    radius: float = 0.013
    lean: float = 12.0  # degrees it leans over the knuckles, as a sword does in a fist


# the Library's weapons lie on their side with the handle towards -y
LIBRARY = {"antique_estoc": Grip((0.0, -0.475, 0.075), (0, 1, 0), (1, 0, 0), radius=0.021),
           "ornate_medieval_mace": Grip((0.0, -0.19, 0.0475), (0, 1, 0), (1, 0, 0), radius=0.0125),
           "ornate_war_hammer": Grip((-0.005, -0.25, 0.0175), (0, 1, 0), (1, 0, 0), radius=0.016),
           "antique_katana_01": Grip((0.002, -0.262, 0.047), (0, 1, 0), (1, 0, 0), radius=0.0135),
           "kite_shield": Grip((-0.11, 0.2, -0.03), (0, 1, 0), (0, 0, 1), "back", 0.008, 0.0),
           "wooden_handle_saber": Grip((0.002, -0.36, 0.013), (0, 1, 0), (1, 0, 0), radius=0.015)}  # fmt: skip


@dataclass(frozen=True)
class Grasp:
    place: np.ndarray  # (4, 4) the handle's frame in the wrist's: x its front, z along it
    bends: dict  # {(joint, movement): degrees} of the fingers
    slack: float  # [m] how far the fingers are from it, on average
    deep: float  # [m] the most any of them is inside it


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _reach(a: np.ndarray, b: np.ndarray, at: np.ndarray, d: np.ndarray, n: int = 7) -> np.ndarray:
    """The nearest that the pieces a-b (..., 3) come to the line through ``at`` along ``d``."""
    s = np.linspace(0.0, 1.0, n)[:, None]
    x = a[..., None, :] * (1 - s) + b[..., None, :] * s - at
    x = x - (x @ d)[..., None] * d
    return np.linalg.norm(x, axis=-1).min(-1)


class Hand:
    """One hand of a body: its joints at rest and how thick its fingers are."""

    def __init__(self, lim, skin: np.ndarray | None, side: str):
        self.lim, self.s = lim, side
        self.ix = {str(n): i for i, n in enumerate(lim.sk.joints)}
        gone = [n for f in FINGERS for n in (f"{side}_{f}1", f"{side}_{f}3") if n not in self.ix] + [n for n in (f"{side}_wrist", f"{side}_thumb2", f"{side}_thumb3") if n not in self.ix]
        if gone:
            raise ValueError("this body's hand has no finger joints to close")
        self.dof = {d: k for k, d in enumerate(lim.dofs)}
        self.Q = np.zeros(lim.D)
        self.wrist = self.ix[f"{side}_wrist"]
        t = lim.world(self.Q[None])[1][0]
        p = lambda n: t[self.ix[f"{side}_{n}"]]  # noqa: E731
        w = p("wrist")
        self.long = float(np.linalg.norm(p("middle1") - w))
        ahead = _unit(p("middle1") - w)
        thumb = p("index1") - p("pinky1")
        thumb = _unit(thumb - (thumb @ ahead) * ahead)
        back = np.cross(thumb, ahead) if side == "l" else np.cross(ahead, thumb)
        self.ahead, self.thumb, self.back, self.at = ahead, thumb, back, w
        self.finger, self.pad, self.palm = 0.10 * self.long, 0.12 * self.long, 0.17 * self.long
        if skin is not None:
            self.finger = self._thick(skin, p("middle2"), p("middle3"), self.finger)
            self.pad = max(self._thick(skin, p("thumb2"), p("thumb3"), self.pad, 90), self._thick(skin, p("thumb3"), p("thumb_null"), self.pad, 90) if f"{side}_thumb_null" in self.ix else 0.0)
            near = skin[np.linalg.norm(skin - (w + 0.75 * (p("middle1") - w)), axis=1) < 0.35 * self.long]
            if len(near):
                self.palm = float(np.clip(np.percentile(-(near - w) @ back, 95), 0.10 * self.long, 0.30 * self.long))

    def _thick(self, skin, a, b, usual: float, share: float = 50) -> float:
        d = _unit(b - a)
        s = (skin - a) @ d
        on = skin[(s > 0.2 * np.linalg.norm(b - a)) & (s < 0.8 * np.linalg.norm(b - a)) & (np.linalg.norm(skin - 0.5 * (a + b), axis=1) < 0.35 * self.long)]
        if len(on) < 6:
            return usual
        x = on - a
        r = np.linalg.norm(x - (x @ d)[:, None] * d, axis=1)
        mine = r[r < 2.0 * usual]
        return float(np.clip(np.percentile(mine, share), 0.6 * usual, 1.6 * usual)) if len(mine) > 5 else usual

    def _joints(self, Q) -> np.ndarray:
        return self.lim.world(np.atleast_2d(Q))[1]

    def _chain(self, f: str) -> list[int]:
        s = self.s
        end = self.ix.get(f"{s}_{f}_null")
        got = [self.ix[f"{s}_{f}{k}"] for k in (1, 2, 3)]
        return [*got, end] if end is not None else got

    def _close(self, Q: np.ndarray, f: str, at: np.ndarray, d: np.ndarray, touch: float) -> tuple[np.ndarray, float]:
        """Bend one finger round the bar: (the pose, how far its parts stay from touching, on average)."""
        chain, miss = self._chain(f), []
        for k in range(len(chain) - 1):
            dof = self.dof.get((f"{self.s}_{f}{k + 1}", "flexion"))
            if dof is None:
                continue
            top = min(FULL[k], float(self.lim.range_hi[dof]) if np.isfinite(self.lim.range_hi[dof]) else FULL[k])
            deg = np.linspace(OPEN, top, 46)
            many = np.repeat(Q[None], len(deg), 0)
            many[:, dof] = deg
            t = self._joints(many)
            gap = _reach(t[:, chain[k]], t[:, chain[k + 1]], at, d) - touch
            inside = np.flatnonzero(gap <= 0)
            i = max(int(inside[0]) - 1, 0) if len(inside) else int(np.argmin(gap))  # the last one before it goes in, or the nearest
            Q = many[i]
            miss.append(abs(float(gap[i])))
        return Q, float(np.mean(miss)) if miss else 0.0

    def _thumb(self, Q: np.ndarray, at: np.ndarray, d: np.ndarray, r: float) -> np.ndarray:
        s, ks = self.s, [k for (j, _m), k in self.dof.items() if j.startswith(f"{self.s}_thumb")]
        if not ks:
            return Q
        thick = self.pad
        t0 = self._joints(Q)[0]
        others = [(t0[a], t0[b]) for f in ("index", "middle") for a, b in zip(self._chain(f)[:-1], self._chain(f)[1:], strict=True)]
        mid = 0.5 * (t0[self.ix[f"{s}_index2"]] + t0[self.ix[f"{s}_index3"]])
        away = mid - at
        aim = mid + _unit(away - (away @ d) * d) * (self.finger + thick)  # it lies on the first finger, outside
        th = [self.ix[f"{s}_thumb{k}"] for k in (1, 2, 3)] + ([self.ix[f"{s}_thumb_null"]] if f"{s}_thumb_null" in self.ix else [])
        lo, hi = np.maximum(self.lim.range_lo[ks], -70.0), np.minimum(self.lim.range_hi[ks], 90.0)
        part = np.linspace(0.0, 1.0, 5)[:, None]
        far = np.stack([u * (1 - part) + v * part for u, v in others]).reshape(-1, 3)

        def cost(many: np.ndarray) -> np.ndarray:
            full = np.repeat(Q[None], len(many), 0)
            full[:, ks] = many
            t = self.lim.world(full, joints=th)[1]
            c = ((t[:, th[-1]] - aim) ** 2).sum(-1)
            for a, b in zip(th[:-1], th[1:], strict=True):
                c += 60.0 * np.maximum(r + thick - _reach(t[:, a], t[:, b], at, d), 0.0) ** 2
                x = t[:, a, None] * (1 - part) + t[:, b, None] * part
                gap = np.linalg.norm(x[:, :, None] - far, axis=-1).min((1, 2))
                c += 20.0 * np.maximum(0.92 * (self.finger + thick) - gap, 0.0) ** 2
            return c

        if not self.lim.allowed(Q):  # the fingers first, so that only the thumb is judged below
            Q = np.asarray(self.lim.project(Q), float).reshape(-1)
        # a look all over, then closer and closer round the best
        steps = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, 6 if len(ks) < 5 else 4)] * len(ks), indexing="ij"), -1).reshape(-1, len(ks))
        best, wide = 0.5 * (lo + hi), 0.5 * (hi - lo)
        for _ in range(7):
            many = np.clip(best + steps * wide, lo, hi)
            many = np.concatenate([many, best[None]])
            order = np.argsort(cost(many))[:160]
            full = np.repeat(Q[None], len(order), 0)
            full[:, ks] = many[order]
            can = np.flatnonzero(self.lim.allowed(full))  # what ligaments and muscles let it do
            best, wide = many[order[can[0] if len(can) else 0]], 0.5 * wide
        out = Q.copy()
        out[ks] = best
        return out

    def round(self, radius: float, lean: float, faces: str, cover: float = 0.0) -> Grasp:
        """The hand closed on a bar. ``cover``: how thick the glove is."""
        a = np.radians(lean)
        d = np.cos(a) * self.thumb + np.sin(a) * self.ahead
        touch = radius + cover + self.finger
        best = None
        for share in np.linspace(0.62, 0.98, 10):  # how far up the palm it lies
            at = self.at + share * self.long * self.ahead - (radius + cover + self.palm) * self.back
            Q, miss = self._close(self.Q, "middle", at, d, touch)
            if best is None or miss < best[0] - 1e-5:
                best = (miss, at)
        assert best is not None
        at, Q, miss = best[1], self.Q, []
        for f in FINGERS:
            Q, m = self._close(Q, f, at, d, touch)
            miss.append(m)
        Q = self._thumb(Q, at, d, radius + cover)
        if not self.lim.allowed(Q):
            Q = np.asarray(self.lim.project(Q), float).reshape(-1)
        t = self._joints(Q)[0]
        deep = max(touch - float(_reach(t[a], t[b], at, d)) for f in FINGERS for a, b in zip(self._chain(f)[:-1], self._chain(f)[1:], strict=True))
        # the handle's frame: z along it, x its front
        front = self.back if faces == "back" else self.ahead
        x = _unit(front - (front @ d) * d)
        R0, t0 = self.lim.world(Q[None])
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = R0[0, self.wrist], t0[0, self.wrist]
        H = np.eye(4)
        H[:3, :3], H[:3, 3] = np.stack([x, np.cross(d, x), d], 1), at
        # an arm behind a board keeps its wrist straight, or the board would turn into it
        still = {(f"{self.s}_wrist", m): 0.0 for (j, m) in self.dof if j == f"{self.s}_wrist"} if faces == "back" else {}
        bends = still | {dof: float(Q[k]) for dof, k in self.dof.items() if any(dof[0].startswith(f"{self.s}_{f}") for f in (*FINGERS, "thumb"))}
        return Grasp(np.linalg.inv(W) @ H, bends, float(np.mean(miss)), max(deep, 0.0))


def arm_points(c, side: str) -> np.ndarray:
    """The forearm and the hand of a character at rest with what armor is on them, as the wrist sees them [m]."""
    from ..solvers.character import rig_limits
    from . import armory
    from .wardrobe import _body

    lim = rig_limits(c.package)
    if lim is None:
        raise ValueError(f"its package cannot be read ({c.package})")
    R, t = lim.world(np.zeros((1, lim.D)))
    ix = {str(n): i for i, n in enumerate(lim.sk.joints)}
    elbow, wrist, knuckle = (t[0, ix[f"{side}_{n}"]] for n in ("lowarm", "wrist", "middle1"))
    all_ = [np.asarray(_body(c.package, Path(c.package).stat().st_mtime_ns).skin, float)]
    made = armory.make(c.package, c.armor, c.outfit) if c.armor else None
    if made is not None:
        all_.append(made.outer(made.frames(made.bind))[0])
    p = np.concatenate(all_)
    near = np.zeros(len(p), bool)
    for a, b, wide in ((elbow, wrist, 0.45), (wrist, knuckle, 0.9)):
        d, long = _unit(b - a), float(np.linalg.norm(b - a))
        s = (p - a) @ d
        near |= (s > 0) & (s < 1.1 * long) & (np.linalg.norm(p - a - s[:, None] * d, axis=1) < wide * long)
    return (p[near] - wrist) @ R[0, ix[f"{side}_wrist"]]


def frame(g: Grip) -> np.ndarray:
    """The grip's frame in the thing's coordinates: x its front, z along it."""
    z = _unit(np.asarray(g.along, float))
    x = np.asarray(g.front, float)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("a grip's front can't point along it")
    x = _unit(x)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.stack([x, np.cross(z, x), z], 1), g.at
    return out


@lru_cache(maxsize=32)
def _grasp(package: str, stamp: int, side: str, radius: float, lean: float, faces: str, cover: float) -> Grasp:
    from ..solvers.character import rig_limits
    from .wardrobe import _body

    lim = rig_limits(package)
    if lim is None:
        raise ValueError(f"its package cannot be read ({package})")
    try:
        skin = np.asarray(_body(package, stamp).skin, float)
    except (OSError, ValueError, KeyError, AttributeError):
        skin = None
    return Hand(lim, skin, side).round(radius, lean, faces, cover)


def grasp(package: str, side: str, radius: float, lean: float = 12.0, faces: str = "knuckles", cover: float = 0.0) -> Grasp:
    return _grasp(str(package), Path(package).stat().st_mtime_ns, side, round(float(radius), 5), round(float(lean), 3), faces, round(float(cover), 5))


__all__ = ["LIBRARY", "Grasp", "Grip", "Hand", "frame", "grasp"]
