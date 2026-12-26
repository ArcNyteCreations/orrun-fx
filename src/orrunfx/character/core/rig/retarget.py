# SPDX-License-Identifier: GPL-3.0-or-later
"""Retarget motion to any skeleton on the control rig (anatomical rig A8, orrun-fx docs/characters/anatomical-rig.md).

A source ``Motion`` (world joint positions per frame: a BVH file through ``rig.bvh``, or another of our rigs) drives
a target character through its control rig, not by copying joint angles:

1. **Limbs, found from the skeleton.** A limb is a chain of side joints (``.L``/``l_``/``Left``..., else x sign)
   hanging off a centre joint; its *effector* is the first joint within a quarter of the chain's length of its tip
   (ankle, hand, paw) and its *tip* the chain's end (toe tip, finger tip). Limbs whose tips rest near the ground are
   legs, the rest arms; legs are ordered rear to front. Names only decide the side, so any naming works.
2. **Mapping by limb, filled in automatically and editable** (``Retarget.mapping``): legs to legs and arms to arms
   by side; a target with more legs than the source (biped to quadruped, hexapod) drives the extra pairs from the
   source legs with a gait phase offset (a quarter cycle for the fore pair of a four-legged walk: left hind, left
   fore, right hind, right fore; half a cycle for alternating pairs).
3. **Scaled targets.** The pelvis follows the source pelvis scaled by the leg-length ratio; each effector follows
   its source limb's effector relative to the pelvis in the source's heading, by the same ratio (so a planted foot
   stays planted: the body and the foot scale alike), moved under the target's own hip or shoulder.
4. **Contacts kept.** A source effector that is low and slow is in contact; on the target it is locked at one
   place for the whole contact (no foot slide), with the correction eased in and out over a few frames.
5. **IK in limits.** Each frame is one ``control.solve`` warm-started from the last, so every pose is inside the
   target's joint limits (ligaments, muscles, bone stops).

The result is a DOF pose per frame plus a root track (translation and heading turn about Z), which the scene keys
take as the character's root.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import control
from .bvh import Motion

LOCK_EASE = 4  # frames to ease a contact lock in and out
FIX_TOL = 0.002  # metres: a planted foot farther than this from its spot after the batch is solved again alone
EFFECTOR_SHARE = 0.25  # an arm's effector is its first joint within this share of the arm's length of its tip


@dataclass
class Limb:
    key: str  # "leg.L.0" (rear pair 0), "leg.R.1" (next pair forward), "arm.L.0"
    kind: str  # "leg" or "arm"
    side: str  # "L" or "R"
    joints: list[int]  # limb root to tip
    effector: int
    tip: int
    length: float  # limb root to effector along the chain at rest, metres
    height: float  # limb root above the effector at rest, metres (a leg's height: the scale of a stride)


def _effector(rest: np.ndarray, chain: list[int], seg: np.ndarray, kind: str) -> int:
    """Index in ``chain`` of the limb's effector. A leg's is its first joint near the ground (within 12 % of the
    leg's height of the tip: ankle, paw, an insect's tibia end), an arm's the first within a quarter of the chain's
    length of its tip (hand). Never the tip itself."""
    if kind == "leg":
        z = rest[chain, 2]
        span = max(z[0] - z[-1], 1e-6)
        eff = next(i for i in range(1, len(chain)) if z[i] - z[-1] <= 0.12 * span)
    else:
        total = float(seg.sum())
        left = total - np.concatenate([[0.0], np.cumsum(seg)])
        eff = next(i for i in range(1, len(chain)) if left[i] <= EFFECTOR_SHARE * total + 1e-9)
    return min(eff, len(chain) - 2)


def _side(name: str, x: float) -> str | None:
    if control.other_side(name) is not None:
        return "L" if control.is_left(name) else "R"
    if abs(x) > 0.02:
        return "L" if x > 0 else "R"
    return None


def limbs_of(names: list[str], parents, rest: np.ndarray) -> list[Limb]:
    """The limbs of a skeleton from its tree and rest positions (Z up, facing -Y)."""
    parents = np.asarray(parents)
    J = len(names)
    side = [_side(names[j], rest[j, 0]) for j in range(J)]
    kids: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        kids.setdefault(int(p), []).append(j)

    def reach(j: int) -> float:  # longest path below j
        return max((np.linalg.norm(rest[c] - rest[j]) + reach(c) for c in kids.get(j, [])), default=0.0)

    raw = []
    for j in range(J):
        p = int(parents[j])
        if side[j] is None or p < 0 or side[p] is not None or not kids.get(j):
            continue
        chain = [j]
        while kids.get(chain[-1]):
            same = [c for c in kids[chain[-1]] if side[c] == side[j]]
            if not same:
                break
            chain.append(max(same, key=lambda c: np.linalg.norm(rest[c] - rest[chain[-1]]) + reach(c)))
        if len(chain) < 3:
            continue
        seg = np.linalg.norm(np.diff(rest[chain], axis=0), axis=1)
        raw.append((chain, seg))
    if not raw:
        return []
    tips_z = np.array([rest[c[-1], 2] for c, _ in raw])
    height = float(rest[:, 2].max() - rest[:, 2].min()) or 1.0
    legs = tips_z < tips_z.min() + 0.1 * height
    out: list[Limb] = []
    for kind, flag in (("leg", True), ("arm", False)):
        group = [(r, rest[r[0][0], 1]) for r, is_leg in zip(raw, legs, strict=True) if bool(is_leg) == flag]
        for s in ("L", "R"):
            mine = sorted([g for g in group if side[g[0][0][0]] == s], key=lambda g: -g[1])  # rear (+Y) first
            for k, ((chain, seg), _y) in enumerate(mine):
                eff = _effector(rest, chain, seg, kind)
                out.append(Limb(f"{kind}.{s}.{k}", kind, s, chain, chain[eff], chain[-1], float(seg[:eff].sum()),
                                float(rest[chain[0], 2] - rest[chain[eff], 2])))  # fmt: skip
    return out


def pelvis_of(parents, limbs: list[Limb]) -> int:
    """The centre joint carrying the rear legs (the root when there are none)."""
    rear = [lb for lb in limbs if lb.kind == "leg" and lb.key.endswith(".0")]
    if rear:
        return int(np.asarray(parents)[rear[0].joints[0]])
    return int(np.flatnonzero(np.asarray(parents) < 0)[0])


def auto_mapping(source: list[Limb], target: list[Limb]) -> dict[str, tuple[str, float]]:
    """Target limb key -> (source limb key, gait phase offset as a share of the cycle)."""
    src = {lb.key: lb for lb in source}
    out: dict[str, tuple[str, float]] = {}
    tl = [lb for lb in target if lb.kind == "leg"]
    pairs = max((int(lb.key.split(".")[2]) for lb in tl), default=-1) + 1
    src_pairs = max((int(lb.key.split(".")[2]) for lb in source if lb.kind == "leg"), default=-1) + 1
    arms = _arm_pairs(source, target)
    for lb in target:
        k = int(lb.key.split(".")[2])
        if lb.kind == "arm" and arms is not None:
            pair = arms.get(k)
            if pair is None:
                from .follow import FOLLOW

                out[lb.key] = (FOLLOW, 0.0)  # an extra pair (a dragon's wings): swings after the body
            elif f"arm.{lb.side}.{pair}" in src:
                out[lb.key] = (f"arm.{lb.side}.{pair}", 0.0)
        elif lb.key in src:
            out[lb.key] = (lb.key, 0.0)
        elif lb.kind == "leg" and src_pairs:
            base = f"leg.{lb.side}.{k % src_pairs}"
            if base in src:
                phase = 0.25 * k if pairs == 2 else 0.5 * (k % 2)
                out[lb.key] = (base, phase)
    return out


def _arm_pairs(source: list[Limb], target: list[Limb]) -> dict[int, int] | None:
    """When the target has more arm pairs than the source (a winged body under a human clip): target pair ->
    source pair, each source pair driving the target pair most like it (arm length over leg height); the other
    target pairs are left out (they follow through). None when the counts match (arms map by key)."""

    def pairs(limbs):
        legs = [lb.height for lb in limbs if lb.kind == "leg"]
        h = float(np.mean(legs)) if legs else 1.0
        out: dict[int, float] = {}
        for lb in limbs:
            if lb.kind == "arm":
                out.setdefault(int(lb.key.split(".")[2]), lb.length / max(h, 1e-9))
        return out

    sp, tp = pairs(source), pairs(target)
    if not sp or len(tp) <= len(sp):
        return None
    free = dict(tp)
    out = {}
    for k, ratio in sorted(sp.items()):
        best = min(free, key=lambda t: abs(np.log(free[t] / ratio)))
        out[best] = k
        free.pop(best)
    return out


def _heading(lr: np.ndarray) -> np.ndarray:
    """Yaw (radians) of a left-minus-right vector per frame, 0 when it points +X."""
    return np.arctan2(lr[..., 1], lr[..., 0])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking direction a to direction b."""
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:  # opposite: half a turn about any axis across a
        x = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        return 2.0 * np.outer(x, x) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _rz_many(a: np.ndarray) -> np.ndarray:
    """(F, 3, 3) turns about Z by F angles (radians)."""
    a = np.asarray(a, np.float64)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def _turn_many(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(F, 3, 3): ``_turn`` of F pairs of directions."""
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    a = np.broadcast_to(a, b.shape)
    v, c = np.cross(a, b), np.einsum("fa,fa->f", a, b)
    K = np.zeros((len(b), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    opp = c < -0.999999
    out = np.eye(3)[None] + K + (K @ K) / np.where(opp, 1.0, 1.0 + c)[:, None, None]
    for f in np.flatnonzero(opp):  # opposite: half a turn about any axis across a (rare)
        out[f] = _turn(a[f], b[f])
    return out


def _sample_many(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """``_sample`` at many fractional frames (F,): (F, ...)."""
    f = np.clip(np.asarray(f, np.float64), 0.0, len(x) - 1)
    i = np.floor(f).astype(np.int64)
    j = np.minimum(i + 1, len(x) - 1)
    w = (f - i).reshape(-1, *([1] * (np.ndim(x) - 1)))
    return (1.0 - w) * x[i] + w * x[j]


def _sample(x: np.ndarray, f: float) -> np.ndarray:
    """Linear interpolation of x (F, ...) at fractional frame f, held at the ends."""
    f = float(np.clip(f, 0.0, len(x) - 1))
    i = int(np.floor(f))
    j = min(i + 1, len(x) - 1)
    w = f - i
    return (1.0 - w) * x[i] + w * x[j]


def contacts(motion: Motion, joint: int, leg_length: float, height: float = 0.06, speed: float = 0.45) -> np.ndarray:
    """(F,) True where ``joint`` touches the ground: within ``height`` x leg length of its lowest point in the clip
    and moving slower than ``speed`` leg lengths a second."""
    p = motion.positions[:, joint]
    z = p[:, 2] - p[:, 2].min()
    v = np.zeros(len(p))
    if len(p) > 1:
        d = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * motion.fps
        v[1:] = d
        v[0] = d[0]
        v[:-1] = np.minimum(v[:-1], d)  # slow on either side counts
    return (z < height * leg_length) & (v < speed * leg_length)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def cycle_frames(contact: np.ndarray) -> float:
    """Gait cycle length in frames: the mean gap between contact starts (the clip length when fewer than two)."""
    starts = [a for a, _ in _runs(contact)]
    return float(np.mean(np.diff(starts))) if len(starts) >= 2 else float(len(contact))


@dataclass
class Retarget:
    q: np.ndarray  # (F, D) target DOF poses, degrees
    root: np.ndarray  # (F, 3) root translation, metres
    yaw: np.ndarray  # (F,) root turn about Z, degrees
    contact: dict[str, np.ndarray]  # target limb key -> (F,) locked frames
    mapping: dict[str, tuple[str, float]]
    scale: float
    effector_targets: dict[str, np.ndarray] = field(default_factory=dict)  # limb key -> (F, 3) world
    seconds: float = 0.0
    stats: dict = field(default_factory=dict)  # solve_s, fixed_frames, worst goal error (m) per limb

    def world(self, lim) -> np.ndarray:
        """(F, J, 3) target joint positions in the world (root track applied)."""
        _, t = lim.world(self.q)
        R = np.stack([_rz(np.radians(a)) for a in self.yaw])
        return np.einsum("fab,fjb->fja", R, t) + self.root[:, None, :]


def retarget(motion: Motion, lim, mapping: dict | None = None, iters: int = 6, contact_kw: dict | None = None,
             progress=None, follow: float = 0.0) -> Retarget:  # fmt: skip
    """Retarget ``motion`` onto the character of ``lim`` (``JointLimits``). ``mapping`` overrides
    ``auto_mapping`` (target limb key -> (source limb key, phase)); a limb mapped to ``follow.FOLLOW`` swings
    after the body. ``follow``: how loosely tails and such limbs swing after the body (0: they ride along as
    keyed, 1: loose and heavy; ``follow.follow_through``)."""
    t_start = time.perf_counter()
    src_limbs = limbs_of(motion.names, motion.parents, motion.rest)
    t_rest = lim.world(np.zeros((1, lim.D)))[1][0]
    tgt_limbs = limbs_of(list(lim.sk.joints), lim.parents, t_rest)
    if not any(lb.kind == "leg" for lb in src_limbs) or not any(lb.kind == "leg" for lb in tgt_limbs):
        raise ValueError("retarget needs legs on both skeletons (limbs that rest near the ground)")
    mapping = dict(auto_mapping(src_limbs, tgt_limbs) if mapping is None else mapping)
    S = {lb.key: lb for lb in src_limbs}
    T = {lb.key: lb for lb in tgt_limbs}
    sp, tp = pelvis_of(motion.parents, src_limbs), pelvis_of(lim.parents, tgt_limbs)
    P = motion.positions
    F = len(P)
    s_leg = float(np.mean([lb.height for lb in tgt_limbs if lb.kind == "leg"])) / float(
        np.mean([lb.height for lb in src_limbs if lb.kind == "leg"])
    )
    # source heading from the rear hips; the target's rest faces -Y like ours
    sl, sr = S.get("leg.L.0"), S.get("leg.R.0")
    yaw_s = _heading(P[:, sl.joints[0]] - P[:, sr.joints[0]]) if sl and sr else np.zeros(F)
    yaw_s = np.unwrap(yaw_s) - (_heading(motion.rest[sl.joints[0]] - motion.rest[sr.joints[0]]) if sl and sr else 0.0)
    # the pelvis path, scaled about the source's ground point under its rest pelvis
    ground_s = float(min(P[:, lb.tip, 2].min() for lb in src_limbs if lb.kind == "leg"))
    ground_t = float(min(t_rest[lb.tip, 2] for lb in tgt_limbs if lb.kind == "leg"))
    pel_s = P[:, sp] - np.array([0.0, 0.0, ground_s])
    pel_t = s_leg * pel_s + np.array([0.0, 0.0, ground_t])
    # the target's own hip height; the source's is above its own rest feet: a BVH's rest often hangs from hips at zero
    feet_s = float(min(motion.rest[lb.tip, 2] for lb in src_limbs if lb.kind == "leg"))
    pel_t[:, 2] += t_rest[tp, 2] - ground_t - s_leg * (motion.rest[sp, 2] - feet_s)
    yaw = yaw_s.copy()
    root = pel_t - _rz_many(yaw) @ t_rest[tp]

    # effector targets (world), contacts per target limb
    ckw = dict(contact_kw or {})
    src_contact = {k: contacts(motion, S[k].effector, S[k].length, **ckw) for k in S if S[k].kind == "leg"}
    cyc = float(np.mean([cycle_frames(c) for c in src_contact.values()])) if src_contact else float(F)
    targets: dict[str, np.ndarray] = {}
    tips: dict[str, np.ndarray] = {}
    locked: dict[str, np.ndarray] = {}
    for tk, (sk_, phase) in mapping.items():
        if tk not in T or sk_ not in S:
            continue
        a, b = S[sk_], T[tk]
        s = s_leg if b.kind == "leg" else b.length / a.length
        lag = phase * cyc
        g = np.arange(F) - lag
        Rs, Rt = _rz_many(-_sample_many(yaw_s, g)), _rz_many(yaw)
        eff_s = _sample_many(P[:, a.effector], g)
        if b.kind == "leg":  # relative to the pelvis: a planted foot stays planted
            base_s = _sample_many(P[:, sp], g)
            rest_off = (t_rest[b.effector] - t_rest[tp]) - s * (motion.rest[a.effector] - motion.rest[sp])
        else:  # an arm hangs from its shoulder: the target's own shoulder, as it was posed last frame
            base_s = _sample_many(P[:, a.joints[0]], g)
            rest_off = np.zeros(3)
        d = np.einsum("fab,fb->fa", Rt, s * np.einsum("fab,fb->fa", Rs, eff_s - base_s) + rest_off)
        eff = pel_t + d if b.kind == "leg" else d
        # the tip: the target's own foot (or hand) turned as the source's turned from its rest
        v_now = np.einsum("fab,fb->fa", Rs, _sample_many(P[:, a.tip], g) - eff_s)
        turn = _turn_many(motion.rest[a.tip] - motion.rest[a.effector], v_now)
        tip = eff + np.einsum("fab,fb->fa", Rt, turn @ (t_rest[b.tip] - t_rest[b.effector]))
        if b.kind == "leg":
            # heights from the ground, not the pelvis: a foot lifts as the source's does, at the target's own
            # ankle height, whatever the legs' lengths
            zs = _sample_many(P[:, a.effector, 2], g)
            lift = t_rest[b.effector, 2] + s * (zs - P[:, a.effector, 2].min()) - eff[:, 2]
            eff[:, 2] += lift
            tip[:, 2] += lift
            c = _sample_many(src_contact[sk_].astype(float), g) >= 0.5
            eff, tip = _lock(eff, tip, c)
            locked[tk] = c
        targets[tk], tips[tk] = eff, tip

    # lower the body where a leg could not reach its foot (a stretched stride on shorter or bent legs)
    legs = [k for k in targets if T[k].kind == "leg"]
    if legs:
        Rz = _rz_many(yaw)
        hips = np.stack([pel_t + Rz @ (t_rest[T[k].joints[0]] - t_rest[tp]) for k in legs], 1)
        reach_ = np.array([np.linalg.norm(t_rest[T[k].joints[0]] - t_rest[T[k].effector]) for k in legs])
        drop = pelvis_drop(hips, np.stack([targets[k] for k in legs], 1), reach_)
        pel_t[:, 2] -= drop
        root[:, 2] -= drop

    # IK: every frame at once (control.solve_frames), then frames left short of a planted foot one by one
    chains = {k: _dof_chain(lim, T[k]) for k in targets}
    goals: list[control.Goal] = []
    slots: list[tuple[str, str]] = []  # (limb key, "eff" | "tip") per goal
    for k in targets:
        b = T[k]
        ce, ct = chains[k]
        goals.append(control.Goal(lim.sk.joints[b.effector], (0.0, 0.0, 0.0), chain=ce))
        slots.append((k, "eff"))
        if ct > ce:
            goals.append(control.Goal(lim.sk.joints[b.tip], (0.0, 0.0, 0.0), chain=ct, weight=0.3))
            slots.append((k, "tip"))
    Rinv = _rz_many(-yaw)  # (F, 3, 3)
    wgt = np.array([g.weight for g in goals])

    def local_targets(shoulders: np.ndarray) -> np.ndarray:
        """(F, G, 3) goal targets in the body's frame; arms hang from ``shoulders`` (F, J, 3), body frame."""
        out = np.empty((F, len(goals), 3))
        for g, (k, which) in enumerate(slots):
            w_ = targets[k] if which == "eff" else tips[k]
            if T[k].kind == "leg":
                out[:, g] = np.einsum("fab,fb->fa", Rinv, w_ - root)
            else:
                out[:, g] = shoulders[:, T[k].joints[0]] + np.einsum("fab,fb->fa", Rinv, w_)
        return out

    t_solve = time.perf_counter()
    # legs first, then arms from where the posed shoulders are: separate solves, so an arm pressed against a
    # limit never holds back a step of the legs
    Q = np.zeros((F, lim.D))
    err = np.zeros((F, len(goals)))
    for kind in ("leg", "arm"):
        gi = [g for g, (k, _) in enumerate(slots) if T[k].kind == kind]
        if not gi:
            continue
        sub = [goals[g] for g in gi]
        tg = local_targets(lim.world(Q)[1])[:, gi]
        Qg, eg = control.solve_frames(lim, sub, tg, Q0=Q, iters=4 * iters)
        # a frame that stopped at a limit on the way from rest: again from a good neighbour's pose
        for _ in range(3):
            bad = eg.max(1) > FIX_TOL
            if not bad.any() or bad.all():
                break
            good = np.flatnonzero(~bad)
            b_idx = np.flatnonzero(bad)
            near = good[np.abs(good[None, :] - b_idx[:, None]).argmin(1)]
            Q0 = Qg[b_idx].copy()
            free = control._moving(lim, sub)
            Q0[:, free] = Qg[near][:, free]
            Qb, eb = control.solve_frames(lim, sub, tg[b_idx], Q0=Q0, iters=2 * iters)
            w_ = wgt[gi]
            better = (eb**2 * w_).sum(1) < (eg[b_idx] ** 2 * w_).sum(1)
            Qg[b_idx[better]], eg[b_idx[better]] = Qb[better], eb[better]
        Q, err[:, gi] = Qg, eg
    tg = local_targets(lim.world(Q)[1])
    # a planted foot short of its spot: slide along the limits, one pose at a time (rare)
    legs_g = [g for g, (k, which) in enumerate(slots) if T[k].kind == "leg" and which == "eff"]
    planted = np.stack([locked[slots[g][0]] for g in legs_g], 1) if legs_g else np.zeros((F, 0), bool)
    bad = np.flatnonzero(((err[:, legs_g] > FIX_TOL) & planted).any(1)) if legs_g else []
    lg = [g for g, (k, _) in enumerate(slots) if T[k].kind == "leg"]
    w_ = wgt[lg]
    for f in bad:  # legs only (arms never move a foot)
        fg = [control.Goal(goals[g].joint, tuple(tg[f, g]), chain=goals[g].chain, weight=goals[g].weight) for g in lg]
        r = control.solve(lim, fg, Q[f], iters=iters, starts=0)
        if (np.square(r.error) * w_).sum() < (np.square(err[f, lg]) * w_).sum():
            Q[f] = r.q
    stats = {"fixed_frames": len(bad), "solve_s": round(time.perf_counter() - t_solve, 3)}
    if follow > 0.0:
        from .follow import FOLLOW, Chain, follow_through, tails_of

        chains = tails_of(list(lim.sk.joints), lim.parents, t_rest, tgt_limbs)
        chains += [Chain(k, list(T[k].joints)) for k, (src_, _p) in mapping.items() if src_ == FOLLOW and k in T]
        t_follow = time.perf_counter()
        Q, stats["follow_m"] = follow_through(lim, Q, root, np.degrees(yaw), motion.fps, chains, follow)
        stats["follow_s"] = round(time.perf_counter() - t_follow, 3)
    if progress is not None:
        progress(F, F)
    return Retarget(Q, root, np.degrees(yaw), locked, mapping, s_leg, targets, time.perf_counter() - t_start, stats)


def pelvis_drop(hips: np.ndarray, feet: np.ndarray, reach: np.ndarray, ease: int = 3) -> np.ndarray:
    """(F,) how far to lower the body so each leg (hip (F, L, 3), foot target (F, L, 3)) reaches its foot within
    ``reach`` (L,) (the rest hip-to-foot distance: legs never straighten past their standing pose), held over
    ``ease`` frames either side and smoothed so the body never pops."""
    d_h = np.linalg.norm(hips[..., :2] - feet[..., :2], axis=-1)
    d_v = hips[..., 2] - feet[..., 2]
    room = np.sqrt(np.maximum(reach[None, :] ** 2 - d_h**2, 0.0))
    need = np.clip(d_v - room, 0.0, 0.3 * float(reach.max())).max(axis=1)
    F = len(need)
    held = np.array([need[max(0, f - ease) : f + ease + 1].max() for f in range(F)])
    k = np.hanning(2 * ease + 3)[1:-1]
    k /= k.sum()
    pad = np.pad(held, ease, mode="edge")
    return np.maximum(np.convolve(pad, k, mode="valid"), need)


def _dof_chain(lim, limb: Limb) -> tuple[int, int]:
    """(chain for the effector goal, chain for the tip goal): the limb's joints with degrees of freedom above
    each (``Goal.chain`` counts joints with DOFs from the goal's joint upward, the goal's own excluded)."""
    has = {int(j) for j in lim._dof_joint}
    i_eff = limb.joints.index(limb.effector)
    above_eff = sum(1 for j in limb.joints[:i_eff] if j in has)
    above_tip = sum(1 for j in limb.joints[:-1] if j in has)
    return max(above_eff, 1), above_tip


def _lock(eff: np.ndarray, tip: np.ndarray, contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hold the effector (and tip) at one place through each contact, easing the correction in and out."""
    eff, tip = eff.copy(), tip.copy()
    F = len(eff)
    corr_e = np.zeros((F, 3))
    corr_t = np.zeros((F, 3))
    weight = np.zeros(F)
    for a, b in _runs(contact):
        pe, pt = eff[a : b + 1].mean(0), tip[a : b + 1].mean(0)
        for f in range(max(0, a - LOCK_EASE), min(F, b + LOCK_EASE + 1)):
            if a <= f <= b:
                w = 1.0
            else:
                d = a - f if f < a else f - b
                w = 0.5 * (1.0 + np.cos(np.pi * d / (LOCK_EASE + 1)))
            if w > weight[f]:
                # inside: the locked spot; outside: the edge frame's offset, faded
                ref = f if a <= f <= b else (a if f < a else b)
                corr_e[f] = w * (pe - eff[ref]) + (eff[ref] - eff[f]) * (1.0 if a <= f <= b else 0.0)
                corr_t[f] = w * (pt - tip[ref]) + (tip[ref] - tip[f]) * (1.0 if a <= f <= b else 0.0)
                weight[f] = w
    return eff + corr_e, tip + corr_t


def foot_slide(world: np.ndarray, joint: int, contact: np.ndarray) -> float:
    """Largest horizontal drift (metres) of ``joint`` from where each contact started, over contact frames."""
    worst = 0.0
    for a, b in _runs(contact):
        d = np.linalg.norm(world[a : b + 1, joint, :2] - world[a, joint, :2], axis=1)
        worst = max(worst, float(d.max()))
    return worst


__all__ = [
    "Limb",
    "Retarget",
    "auto_mapping",
    "contacts",
    "foot_slide",
    "limbs_of",
    "pelvis_drop",
    "pelvis_of",
    "retarget",
]
