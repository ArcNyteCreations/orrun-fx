# SPDX-License-Identifier: GPL-3.0-or-later
"""A tail, a tentacle or a back bent by a few points: ``Character.rig["curves"]`` (docs/POSING.md, "Tails, tentacles and backs").

{id: {"first", "last": the joints it goes from and to, "points": how many, "stretch": true when its bones get longer to follow}}

A smooth curve goes through the chain; each point pulls the curve near it to the side and the bones lie along it, keeping their lengths. The
pulls are channels ``curve:<id>.<point>.<x, y or z>`` in metres, in the axes of the body where the chain starts, on top of whatever the
joints do: with none the pose is as keyed. Points count from 1, the last at the chain's end."""

from __future__ import annotations

import re

import numpy as np

from ..rig.bendy import swing
from ..rig.bone_constraints import unit

KEY, CHANNEL = "curves", "curve:"
MOST = 16  # points
FINE = 24  # pieces the curve has between two joints


def checked(v) -> dict[str, dict]:
    out = {}
    for id, x in v.items():
        if not re.fullmatch(r"[a-z0-9_]{1,40}", str(id)):
            raise ValueError(f"rig curves: a name of small letters, digits and _, got {id!r}")
        if not isinstance(x, dict) or set(x) - {"first", "last", "points", "stretch"} or not x.get("first") or not x.get("last"):
            raise ValueError(f"rig curves {id}: first, last, points and stretch")
        n = x.get("points", 3)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MOST:
            raise ValueError(f"rig curves {id}: points is 1 to {MOST}, got {n!r}")
        out[str(id)] = {"first": str(x["first"]), "last": str(x["last"]), "points": n} | ({"stretch": True} if x.get("stretch") else {})
    return out


def channel(id: str, point: int, axis: str) -> str:
    return f"{CHANNEL}{id}.{point}.{axis}"


def chain(lim, first: str, last: str) -> list[int] | None:
    """The joints from ``first`` down to ``last``; None when the one doesn't hang on the other."""
    names = list(lim.sk.joints)
    if first not in names or last not in names:
        return None
    a, i, out = names.index(first), names.index(last), []
    while i >= 0:
        out.append(i)
        if i == a:
            return out[::-1]
        i = int(lim.parents[i])
    return None


def line_through(lim, joint: str) -> list[int]:
    """The run of bones ``joint`` is in: up to where limbs branch off, and down to its end or the next branching."""
    names, up = list(lim.sk.joints), [int(p) for p in lim.parents]
    turns = {int(j) for j in lim._dof_joint}
    many = np.array([int(i in turns) for i in range(len(names))])  # turning joints that hang on each, itself too
    for i in reversed(range(len(names))):
        if up[i] >= 0:
            many[up[i]] += many[i]

    def goes_on(i: int) -> int | None:
        ks = [k for k in range(len(names)) if up[k] == i and many[k]]
        return ks[0] if len(ks) == 1 else None

    i = names.index(joint)
    out = [i]
    while (k := goes_on(out[-1])) is not None:
        out.append(k)
    leaf = [k for k in range(len(names)) if up[k] == out[-1]]
    if len(leaf) == 1 and not many[leaf[0]]:  # a tip that doesn't turn: the last bone ends there
        out.append(leaf[0])
    while up[out[0]] >= 0 and goes_on(up[out[0]]) == out[0] and up[out[0]] in turns:
        out.insert(0, up[out[0]])
    return out


def pulls(c, id: str, f: float) -> np.ndarray:
    """(points, 3) how far each point is pulled at character frame ``f``."""
    from ..anim.curve import value_at
    from .drivers import value

    out = np.zeros((c.rig[KEY][id]["points"], 3))
    for i in range(len(out)):
        for a in range(3):
            p = channel(id, i + 1, "xyz"[a])
            v = value(c, p, f)
            if v is None and p in c.channels:
                v = value_at(c.channels[p], f)
            out[i, a] = v or 0.0
    return out


class Line:
    """One curve on a pose: the chain, how far along it each joint is, and the frame the pulls are in."""

    def __init__(self, lim, one: dict, world: np.ndarray, bones):
        ids = chain(lim, one["first"], one["last"])
        self.ids = ids or []
        self.points, self.stretch = int(one["points"]), bool(one.get("stretch"))
        if ids is None:
            return
        bind = np.asarray(lim.bind, float)
        M = world[ids[-1]] @ np.linalg.inv(bind[ids[-1]]) @ bones.rest[ids[-1]]
        leaf = not any(int(p) == ids[-1] for p in lim.parents) and len(ids) > 1  # it ends the chain: nothing goes on from it
        tail = M[:3, 3] + M[:3, 1] * (0.0 if leaf and ids[-1] not in {int(j) for j in lim._dof_joint} else bones.lengths[ids[-1]])
        self.at = np.array([*(world[i][:3, 3] for i in ids), tail])
        self.long = np.linalg.norm(np.diff(self.at, axis=0), axis=1)
        self.whole = max(float(self.long.sum()), 1e-9)
        self.u = np.concatenate([[0.0], np.cumsum(self.long)]) / self.whole
        p = int(lim.parents[ids[0]])
        self.turn = np.eye(3) if p < 0 else world[p][:3, :3] @ np.linalg.inv(bind[p][:3, :3])

    def curve(self, pull: np.ndarray, u: np.ndarray) -> np.ndarray:
        from scipy.interpolate import CubicSpline

        far = CubicSpline(np.linspace(0, 1, self.points + 1), np.concatenate([[[0.0] * 3], pull]), bc_type="natural")(u)
        return np.stack([np.interp(u, self.u, self.at[:, a]) for a in range(3)], 1) + far @ self.turn.T

    def handles(self, pull: np.ndarray) -> np.ndarray:
        """Where its points are, in the skeleton's space."""
        return self.curve(pull, np.arange(1, self.points + 1) / self.points)

    def laid(self, pull: np.ndarray) -> tuple[np.ndarray, float]:
        """(where the joints and the chain's end go, how many times its length each bone is)."""
        u = np.unique(np.concatenate([np.linspace(0, 1, FINE * len(self.long) + 1), self.u]))
        C = self.curve(pull, u)
        if not self.stretch:
            return walk(C, self.long)[0], 1.0
        lo, hi = 0.2, 5.0
        for _ in range(40):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if walk(C, self.long * k)[1] <= 1.0 else (lo, k)
        return walk(C, self.long * lo)[0], lo


def walk(C: np.ndarray, long: np.ndarray) -> tuple[np.ndarray, float]:
    """Points that lie on the line ``C``, each ``long`` from the one before; past its end they go straight on. Also how much of the line that
    took (over 1: more than there is)."""
    out, k, s = [C[0]], 0, 0.0  # on piece k, the part s of it
    on, over = unit(C[-1] - C[-2]) if np.linalg.norm(C[-1] - C[-2]) > 1e-12 else np.array([0.0, 0.0, 1.0]), 0.0
    for d in long:
        p = out[-1]
        if d <= 1e-9:
            out.append(p)
            continue
        while k < len(C) - 1:
            a, b = C[k] - p, C[k + 1] - C[k]
            if np.linalg.norm(C[k + 1] - p) >= d:
                A, H, Q = b @ b, a @ b, a @ a - d * d
                got = (-H + np.sqrt(max(H * H - A * Q, 0.0))) / max(A, 1e-18)
                if got >= s - 1e-9:
                    s = min(float(got), 1.0)
                    out.append(C[k] + s * b)
                    break
            k, s = k + 1, 0.0
        else:
            a = C[-1] - p
            h = a @ on
            far = -h + np.sqrt(max(h * h - a @ a + d * d, 0.0))
            over += float(max(far, 0.0)) if over == 0.0 else float(d)
            out.append(C[-1] + far * on)
    return np.array(out), (k + s) / (len(C) - 1) + over


def bent(c, lim, world: np.ndarray, f: float, bones, lines: dict | None = None) -> np.ndarray:
    """``world`` with the chains of the curves lying along them. ``lines`` is given {id: its Line} of each."""
    for id, one in ((c.rig or {}).get(KEY) or {}).items():
        pull = pulls(c, id, f)
        if lines is None and np.abs(pull).max() < 1e-7:
            continue
        ln = Line(lim, one, world, bones)
        if not ln.ids:
            continue
        if lines is not None:
            lines[id] = ln
        if np.abs(pull).max() < 1e-7:
            continue
        to, k = ln.laid(pull)
        world = _follow(lim, world, ln, to, k)
    return world


def _follow(lim, world: np.ndarray, ln: Line, to: np.ndarray, k: float) -> np.ndarray:
    out, D, turned = world.copy(), np.eye(3), {}
    for n, i in enumerate(ln.ids):
        a, b = ln.at[n + 1] - ln.at[n], to[n + 1] - to[n]
        if np.linalg.norm(a) > 1e-9 and np.linalg.norm(b) > 1e-9:
            was = unit(D @ a)
            S = swing(was)
            D = S @ swing(S.T @ unit(b)) @ S.T @ D
        turned[i] = (D, ln.at[n], to[n])
        long = np.eye(3) + (k - 1.0) * np.outer(unit(b), unit(b)) if k != 1.0 and np.linalg.norm(b) > 1e-9 else np.eye(3)
        out[i, :3, :3], out[i, :3, 3] = long @ D @ world[i, :3, :3], to[n]
    for i in range(len(world)):  # what hangs on the chain goes along
        if i in turned:
            continue
        p = int(lim.parents[i])
        if p in turned:
            R, a, b = turned[p]
            if k != 1.0:  # from the longer bone it sits on
                n = ln.ids.index(p)
                way = unit(ln.at[n + 1] - a) if np.linalg.norm(ln.at[n + 1] - a) > 1e-9 else np.zeros(3)
                b = b + R @ way * (k - 1.0) * min(max(float((world[i, :3, 3] - a) @ way), 0.0), float(ln.long[n]))
            turned[i] = (R, a, b)
            out[i, :3, :3], out[i, :3, 3] = R @ world[i, :3, :3], b + R @ (world[i, :3, 3] - a)
    return out


__all__ = ["CHANNEL", "KEY", "MOST", "Line", "bent", "chain", "channel", "checked", "line_through", "pulls", "walk"]
