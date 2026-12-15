# SPDX-License-Identifier: GPL-3.0-or-later
"""Follow-through for tails and wings (anatomical rig A8 part 3, orrun-fx docs/characters/anatomical-rig.md).

A retargeted clip drives legs and arms; a tail, or a wing the clip has nothing for, would otherwise ride along as
rigidly as a stick. Here such a chain swings after the body: overlapping action, as an animator would key it.

1. **Chains.** Tails are found from the skeleton (centre chains of three or more joints pointing back from the body,
   any naming); a limb mapped to ``FOLLOW`` (a dragon's wings under a human clip) is one too.
2. **Points on springs.** Each chain joint below the base is a point pulled toward where the body carries it (the
   pose as keyed) by a damped spring, stiff at the base and looser toward the tip, damped against the carried
   velocity (so a steady walk leaves the tail where it is; a start, a stop or a turn makes it lag and swing back).
   Each segment keeps its rest length. A few substeps per frame.
3. **Back into the rig in limits.** The swung points are goals for the chain's own joints (``control.solve_frames``,
   warm-started from the keyed pose), so every pose stays inside the chain's joint limits.

``amount`` 0 leaves the chain as keyed, 1 is a loose, heavy tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import control

FOLLOW = "follow"  # a mapping's source for a limb that swings after the body instead of following the clip
F_BASE = 6.0  # Hz: the spring's natural frequency at the chain's base
F_LOOSE = 1.0  # Hz: at the tip, with amount 1
DAMPING = 0.35  # damping ratio: a tail swings back once or twice and settles
SUBSTEPS = 4


@dataclass
class Chain:
    key: str  # "tail.0", or the limb's key ("arm.L.0")
    joints: list[int]  # base to tip
    carried: bool = False  # the base joint only carries the chain (a tail's pelvis): its rotation is the body's


def tails_of(names: list[str], parents, rest: np.ndarray, limbs=()) -> list[Chain]:
    """Centre chains of three or more joints whose rest line points back (+Y; the body faces -Y): tails."""
    from .retarget import _side

    parents = np.asarray(parents)
    J = len(names)
    side = [_side(names[j], rest[j, 0]) for j in range(J)]
    used = {j for lb in limbs for j in lb.joints}
    kids: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        kids.setdefault(int(p), []).append(j)

    def reach(j: int) -> float:
        return max((np.linalg.norm(rest[c] - rest[j]) + reach(c) for c in kids.get(j, [])), default=0.0)

    out: list[Chain] = []
    taken: set[int] = set()
    for j in range(J):
        p = int(parents[j])
        if p < 0 or side[j] is not None or side[p] is not None or j in used or j in taken:
            continue
        chain = [j]
        while True:
            centre = [c for c in kids.get(chain[-1], []) if side[c] is None and c not in used]
            if not centre:
                break
            chain.append(max(centre, key=lambda c: np.linalg.norm(rest[c] - rest[chain[-1]]) + reach(c)))
        d = rest[chain[-1]] - rest[p]
        if len(chain) >= 3 and d[1] > 0.6 * np.linalg.norm(d):
            out.append(Chain(f"tail.{len(out)}", [p, *chain], carried=True))
            taken.update(chain)
    return out


def _rz_many(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def swing(K: np.ndarray, seg: np.ndarray, fps: float, amount: float) -> np.ndarray:
    """(F, n, 3) the chain's points swung after the carried points ``K`` (F, n, 3), point 0 (the base) carried
    exactly. ``seg`` (n-1,) rest segment lengths."""
    F, n = K.shape[:2]
    share = np.concatenate([[0.0], np.cumsum(seg)]) / max(float(seg.sum()), 1e-9)
    w = 2.0 * np.pi * F_BASE * (F_LOOSE / F_BASE) ** (float(amount) * share)  # (n,) rad/s
    w2, c = (w * w)[:, None], (2.0 * DAMPING * w)[:, None]
    dt = 1.0 / (fps * SUBSTEPS)
    out = K.copy()
    x = K[0].copy()
    v = (K[1] - K[0]) * fps if F > 1 else np.zeros_like(x)
    for f in range(1, F):
        vt = (K[f] - K[f - 1]) * fps
        for s in range(SUBSTEPS):
            a = s / SUBSTEPS  # the carried place at the substep's start (where x is now), and at its end
            t0 = (1.0 - a) * K[f - 1] + a * K[f]
            t1 = t0 + (K[f] - K[f - 1]) / SUBSTEPS
            v1 = v + (w2 * (t0 - x) + c * (vt - v)) * dt
            x1 = x + v1 * dt
            x1[0] = t1[0]
            for i in range(1, n):  # each segment its rest length, base to tip
                d = x1[i] - x1[i - 1]
                x1[i] = x1[i - 1] + d * (seg[i - 1] / max(float(np.linalg.norm(d)), 1e-12))
            v = (x1 - x) / dt
            x = x1
        out[f] = x
    return out


def follow_through(lim, Q: np.ndarray, root: np.ndarray, yaw_deg: np.ndarray, fps: float, chains: list[Chain],
                   amount: float = 0.5, iters: int = 12) -> tuple[np.ndarray, dict]:  # fmt: skip
    """The poses ``Q`` (F, D) with each chain swung after the body (root (F, 3), yaw (F,) degrees: the body's
    track). Answers (Q, {chain key: the tip's largest swing from its keyed place, metres})."""
    Q = np.array(Q, np.float64)
    if amount <= 0.0 or not chains or len(Q) < 2:
        return Q, {}
    has = {int(j) for j in lim._dof_joint}
    rest = lim.world(np.zeros((1, lim.D)))[1][0]
    Rz = _rz_many(np.radians(np.asarray(yaw_deg, np.float64)))
    Rinv = np.transpose(Rz, (0, 2, 1))
    _, t = lim.world(Q)
    world = np.einsum("fab,fjb->fja", Rz, t) + root[:, None, :]
    stats = {}
    for ch in chains:
        js = list(ch.joints)
        goals, cols = [], []
        first = 1 if ch.carried else 0  # a carried base (the pelvis) never turns for its tail
        for i in range(1, len(js)):
            n_up = sum(1 for j in js[first:i] if j in has)
            if n_up:
                goals.append(control.Goal(lim.sk.joints[js[i]], (0.0, 0.0, 0.0), chain=n_up))
                cols.append(i)
        if not goals:
            continue
        seg = np.linalg.norm(np.diff(rest[js], axis=0), axis=1)
        K = world[:, js]
        X = swing(K, seg, fps, amount)
        local = np.einsum("fab,fnb->fna", Rinv, X - root[:, None, :])
        Q, _err = control.solve_frames(lim, goals, local[:, cols], Q0=Q, iters=iters)
        stats[ch.key] = round(float(np.linalg.norm(X[:, -1] - K[:, -1], axis=1).max()), 4)
    return Q, stats


__all__ = ["FOLLOW", "Chain", "follow_through", "swing", "tails_of"]
