# SPDX-License-Identifier: GPL-3.0-or-later
"""Muscle activation from motion (anatomical rig A3).

An animator keys poses; the muscles should then fire the way a body's would to make that motion:
the biceps works hard lifting a weight and barely at all swinging an empty hand, the triceps stays
quiet, and nothing flickers from frame to frame. This module works that out, so muscle shapes, the
muscle sim (A2) and the skin follow the effort without anyone painting activations.

For every frame:

1. **What the joints must hold.** The body's segments (masses from the anatomy's own volumes:
   muscles, bones and organs, scaled to the body mass) and any held weights pull with gravity and
   their accelerations (from the animation, finite differences). By virtual work, the torque each
   degree of freedom must supply is ``tau_k = -sum_s m_s (g - a_s) . dc_s/dq_k`` (rotational inertia
   of the segments left out: small next to the masses' own motion at animation speeds).
2. **What each muscle can give.** Its moment arm about every degree of freedom is measured on its
   own path, ``-dL/dq`` (no tables), and its strength is its physiological cross-section (volume over
   fibre length) times a specific tension.
3. **The split.** Least effort: the activations ``a`` in [0, 1] that make the muscles' torques match
   ``tau`` while keeping ``sum a^2`` small (the body spreads work over the muscles that can do it,
   and the ones that pull the wrong way stay off), plus a pull toward the last frame's activations
   and a limit on how fast an activation may change (a muscle takes tens of milliseconds to switch
   on or off). ``brace`` adds co-contraction (a braced arm stiffens both sides); ``keyed`` fixes
   chosen muscles (an animator's override, or an expression) and the rest make up the difference.

Solved by projected accelerated gradient on the whole body at once, warm-started from the last
frame. Reported per frame: activations, the requested and produced torques and their residual.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..muscles import MuscleField, bone_segments, path_points, resample_path

SPECIFIC_TENSION = 0.6e6  # Pa: maximum isometric stress of muscle fibre (in vivo estimates 0.3-1 MPa)
DENSITY = 1060.0  # kg/m^3: soft tissue
BMI = 22.0  # body mass when the character has none: BMI times height squared
GRAVITY = np.array([0.0, 0.0, -9.81])
EFFORT = 1e-5  # weight of sum a^2 against the torque mismatch (in N m squared per unit)
FOLLOW = 0.05  # weight of staying near the last frame's activations
MAX_STEP = 0.1  # largest change of one activation per frame (at 24 fps: ~40 ms to switch fully)
H = 0.5  # degrees: finite-difference step for moment arms and segment Jacobians
ITERS = 300
RESERVE = 5.0  # a joint holds this many times what hangs below it, held straight out (a shoulder
# flexes with about 55 N m, five times a straight arm's weight)
REACH = 0.9  # share of a joint's full strength the split may ask for
MAIN_SHARE = 0.5  # the strength floor raises a muscle for a DOF where its lever is this share of its best
FLOOR_MAX = 50.0  # the strength floor never makes a muscle more than this many times stronger


@dataclass
class Load:
    """A held weight or an outside force: ``mass`` kg (pulled by gravity) and/or a constant
    ``force`` (N, world) at a point fixed to a joint (``offset`` in its bind frame)."""

    joint: str
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass: float = 0.0
    force: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Frames:
    activation: np.ndarray  # (T, M)
    torque: np.ndarray  # (T, D) what the joints must supply
    produced: np.ndarray  # (T, D) what the muscles give
    names: list[str] = field(default_factory=list)

    def of(self, name: str) -> np.ndarray:
        return self.activation[:, self.names.index(name)]

    def residual(self, capable: np.ndarray | None = None) -> float:
        """Torque the muscles miss over the torque asked, over the frames and degrees of freedom
        in ``capable`` (default all)."""
        m = np.ones_like(self.torque, bool) if capable is None else capable
        ask = np.abs(self.torque[m]).sum()
        return float(np.abs(self.torque[m] - self.produced[m]).sum() / max(ask, 1e-9))


class Activation:
    """Activations of every muscle of ``ch`` from its motion."""

    def __init__(self, ch, mass: float | None = None, specific_tension: float = SPECIFIC_TENSION, wrap: bool = True):
        from .limits import JointLimits

        self.ch = ch
        sk = ch.skeleton
        self.lim = lim = JointLimits(ch, ligaments=[], bones=False, soft_tissue=False, muscles=False)
        self.sk = sk
        self.D = lim.D
        mus = list(ch.muscles)
        self.names = [m.name for m in mus]
        self.M = len(mus)
        items = [
            (m.name, [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)]) for m in mus
        ]
        if wrap and mus:
            # paths slide over the joints they cross instead of cutting through them (wrap.py)
            from .wrap import wrapped_paths

            self.paths, self.wraps = wrapped_paths(lim, items, ch)
        else:
            self.paths, self.wraps = lim._paths_from(items), None
        L0 = self._lengths(np.zeros((1, self.D)))[0] if mus else np.zeros(0)
        # no lever arm is longer than the farthest path point from the joint: a bound that keeps a
        # path that jumps somewhere (an atlas path folding over itself) from reading as a huge lever
        self._arm_max = self._arm_bounds() if mus else np.zeros((self.D, 0))
        field_ = MuscleField(ch, include_bones=False) if mus else None
        vol = np.array([field_.rest_volume[m.name] for m in mus]) if mus else np.zeros(0)
        # the drawn belly's length (``fibre_fraction`` is a range-of-motion share only: short pennate
        # fibres there would read as a huge cross-section)
        belly = np.array([1.0 - m.tendon_fraction for m in mus])
        fibre = np.maximum(belly * L0, 1e-3)
        self.fmax = specific_tension * vol / fibre  # N
        total = mass if mass is not None else _mass(ch)
        self.seg_j, self.seg_m, self.seg_local = segment_masses(ch, vol, total)
        self.mass = float(total)
        self.fmax = self._strength_floor(self.fmax)

    def _strength_floor(self, fmax: np.ndarray) -> np.ndarray:
        """Muscles drawn thin (a body plan's schematic rows, an atlas strip) can read too weak to
        hold the body up. Every joint must be able to hold what hangs below it at ``RESERVE``
        times its weight held straight out, each way it turns: where its muscles fall short,
        the ones that turn it that way are made stronger (never weaker)."""
        if not self.M:
            return fmax
        q = np.zeros(self.D)
        _dX, arms = self._jacobians(q, [])
        R, t = self.lim.world(q[None])
        C = np.einsum("sab,sb->sa", R[0, self.seg_j], self.seg_local) + t[0, self.seg_j]
        scale = np.ones(self.M)
        # only muscles over one joint are raised: a stronger two-joint muscle would be the cheap
        # way to turn one joint, leaving its other joint to be cancelled by its antagonist
        dof_j = {int(j) for j in self.lim._dof_joint}
        one = np.array([len(set(self.paths.span[i]) & dof_j) == 1 for i in range(self.M)])
        # and only for what they mainly do: a forearm flexor that barely pronates is not made
        # strong enough to pronate the hand alone
        main = np.abs(arms) >= MAIN_SHARE * np.abs(arms).max(0, keepdims=True)
        for k in range(self.D):
            j = int(self.lim._dof_joint[k])
            below = np.array([j in self.lim._anc[int(s)] for s in self.seg_j])
            if not below.any():
                continue
            hold = RESERVE * 9.81 * float((self.seg_m[below] * np.linalg.norm(C[below] - t[0, j], axis=1)).sum())
            tq = arms[k] * fmax
            for sign in (1.0, -1.0):
                helps = sign * tq > 0
                cap = float((sign * tq[helps]).sum())
                raise_ = helps & one & main[k]
                if raise_.any() and cap < hold:
                    own = float((sign * tq[raise_]).sum())
                    need = (hold - (cap - own)) / max(own, 1e-9)
                    # (a muscle with a tiny lever would otherwise be made absurdly strong)
                    scale[raise_] = np.maximum(scale[raise_], min(need, FLOOR_MAX))
        return fmax * scale

    # ------------------------------------------------------------------ kinematics
    def _lengths(self, Q: np.ndarray) -> np.ndarray:
        if self.wraps is None:
            return self.lim._lengths(self.paths, Q)
        from .wrap import wrapped_lengths

        return wrapped_lengths(self.lim, self.paths, self.wraps, Q)

    def _arm_bounds(self) -> np.ndarray:
        """(D, M) 1.2 x the farthest rest path point (or wrap radius) from each DOF's joint centre."""
        P, lim = self.paths, self.lim
        R0, t0 = lim.world(np.zeros((1, self.D)))
        pts = np.einsum("ckab,ckb->cka", R0[0][P.joints], P.offsets[:, :, :3]) + t0[0][P.joints]
        centre = t0[0][lim._dof_joint]  # (D, 3)
        far = np.linalg.norm(pts[None] - centre[:, None, None], axis=-1).max(2)  # (D, M)
        return 1.2 * far

    def _points(self, Q: np.ndarray, loads: list[Load]) -> np.ndarray:
        """(N, S + loads, 3) world positions of segment centres and load points."""
        R, t = self.lim.world(Q)
        X = np.einsum("nsab,sb->nsa", R[:, self.seg_j], self.seg_local) + t[:, self.seg_j]
        if loads:
            lj = np.array([self.sk.index(ld.joint) for ld in loads])
            lo = np.array([ld.offset for ld in loads], np.float64)
            X = np.concatenate([X, np.einsum("nsab,sb->nsa", R[:, lj], lo) + t[:, lj]], 1)
        return X

    def _jacobians(self, q: np.ndarray, loads: list[Load]):
        """Per degree of freedom (radians): d points / dq (D, P, 3) and muscle moment arms
        -dL/dq (D, M), by central differences."""
        h = H
        Q = np.repeat(q[None], 2 * self.D, 0)
        idx = np.arange(self.D)
        Q[2 * idx, idx] += h
        Q[2 * idx + 1, idx] -= h
        X = self._points(Q, loads)
        dX = (X[0::2] - X[1::2]) / np.radians(2 * h)
        if self.M:
            L = self._lengths(Q)
            arms = -(L[0::2] - L[1::2]) / np.radians(2 * h)
            arms = np.clip(arms, -self._arm_max, self._arm_max)
        else:
            arms = np.zeros((self.D, 0))
        return dX, arms

    # ------------------------------------------------------------------ solve
    def solve(
        self,
        poses,
        fps: float = 24.0,
        loads: list[Load] | None = None,
        brace: dict[str, float] | None = None,
        keyed: dict[str, np.ndarray | float] | None = None,
        smooth: bool = True,
    ) -> Frames:
        """Activations for a motion: ``poses`` (T, D) angle vectors (or a list of pose dicts).
        ``brace``: joint name -> co-contraction floor for every muscle crossing it. ``keyed``:
        muscle name -> activation (a number, or one per frame) the solve keeps."""
        lim = self.lim
        Q = np.array([lim.vector(p) if isinstance(p, dict) else np.asarray(p, np.float64) for p in poses])
        T = len(Q)
        loads = list(loads or [])
        dt = 1.0 / fps
        X = self._points(Q, loads)  # (T, P, 3)
        acc = np.zeros_like(X)
        if T >= 3:
            acc[1:-1] = (X[2:] - 2 * X[1:-1] + X[:-2]) / (dt * dt)
            acc[0], acc[-1] = acc[1], acc[-2]
        m = np.r_[self.seg_m, [ld.mass for ld in loads]]
        fext = np.zeros((len(m), 3))
        if loads:
            fext[len(self.seg_m) :] = np.array([ld.force for ld in loads], np.float64)
        lo = np.zeros(self.M)
        if brace:
            for jn, floor in brace.items():
                j = self.sk.index(jn)
                for i in range(self.M):
                    if j in self.paths.span[i]:
                        lo[i] = max(lo[i], float(floor))
        fixed = {self.names.index(k): v for k, v in (keyed or {}).items()}
        free = np.array([i for i in range(self.M) if i not in fixed], np.int64)
        A_out = np.zeros((T, self.M))
        tau = np.zeros((T, self.D))
        prod = np.zeros((T, self.D))
        a_prev = lo.copy()
        for f in range(T):
            dX, arms = self._jacobians(Q[f], loads)
            # generalized force the outside world (gravity, inertia, loads) puts on each dof
            F = m[:, None] * (GRAVITY[None] - acc[f]) + fext  # (P, 3)
            ext = np.einsum("dpa,pa->d", dX, F)
            tau[f] = -ext  # what the muscles must supply
            A = arms * self.fmax[None]  # (D, M): torque per unit activation
            a = np.zeros(self.M)
            for i, v in fixed.items():
                a[i] = float(np.asarray(v).reshape(-1)[min(f, np.size(v) - 1)])
            b = tau[f] - A[:, list(fixed)] @ a[list(fixed)] if fixed else tau[f]
            # ask no joint for more than its muscles can give that way (a body that cannot hold a
            # load drops it; it does not twist everything else trying)
            Af = A[:, free]
            up = np.where(Af > 0, Af, 0.0).sum(1)
            down = np.where(Af < 0, -Af, 0.0).sum(1)
            b = np.clip(b, -REACH * down, REACH * up)
            a[free] = _least_effort(
                A[:, free], b, lo[free], a_prev[free] if (smooth and f) else None, a_prev[free] if f else lo[free]
            )
            if smooth and f:
                a[free] = np.clip(a[free], a_prev[free] - MAX_STEP, a_prev[free] + MAX_STEP)
            A_out[f] = a
            prod[f] = A @ a
            a_prev = a
        return Frames(A_out, tau, prod, self.names)

    def capacity(self, q: np.ndarray, dof: tuple[str, str]) -> tuple[float, float]:
        """Largest torque (N m) the muscles can give about one degree of freedom at a pose, each
        way (every muscle that helps at full activation)."""
        _dX, arms = self._jacobians(np.asarray(q, np.float64), [])
        t = arms[self.lim._index[dof]] * self.fmax
        return float(t[t > 0].sum()), float(-t[t < 0].sum())


def _least_effort(A, b, lo, prev, start) -> np.ndarray:
    """argmin |A a - b|^2 + EFFORT |a|^2 + FOLLOW |a - prev|^2 over lo <= a <= 1, by projected
    accelerated gradient. Rows of A are scaled to unit size so every joint counts alike."""
    s = np.maximum(np.abs(A).max(1), 1.0)
    A = A / s[:, None]
    b = b / s
    use = np.abs(A).sum(0) > 0
    a = np.clip(start, lo, 1.0)
    if not use.any():
        return a
    lam = EFFORT + (FOLLOW if prev is not None else 0.0)
    # step from the largest eigenvalue of A^T A (power iteration)
    v = np.ones(A.shape[1])
    for _ in range(20):
        v = A.T @ (A @ v)
        v /= max(np.linalg.norm(v), 1e-12)
    Lc = float(v @ (A.T @ (A @ v))) + lam
    step = 1.0 / max(Lc, 1e-9)
    y, a_old, tk = a.copy(), a.copy(), 1.0
    for _ in range(ITERS):
        g = A.T @ (A @ y - b) + EFFORT * y
        if prev is not None:
            g += FOLLOW * (y - prev)
        a_new = np.clip(y - step * g, lo, 1.0)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        y = a_new + (tk - 1) / tn * (a_new - a_old)
        a_old, tk = a_new, tn
    return a_old


def segment_masses(ch, muscle_volume=None, mass: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The body's segments from its own anatomy: joint index (S,), mass (S,) kg and centre (S, 3) in the joint's bind
    frame. Volumes of the muscles (``muscle_volume``, worked out here when None), bones and organs, scaled so the
    whole weighs ``mass`` (default the character's own, else from its height)."""
    sk = ch.skeleton
    mus = list(ch.muscles)
    if muscle_volume is None:
        field_ = MuscleField(ch, include_bones=False) if mus else None
        muscle_volume = np.array([field_.rest_volume[m.name] for m in mus]) if mus else np.zeros(0)
    segs = bone_segments(ch)
    J = len(sk.joints)
    vol_j = np.zeros(J)
    mom_j = np.zeros((J, 3))

    def add(j, v, x):
        vol_j[j] += v
        mom_j[j] += v * x

    for _owner, j, a, b, ra, rb in segs:
        r = 0.5 * (ra + rb)
        add(j, np.pi * r * r * np.linalg.norm(b - a), 0.5 * (a + b))
    for o in getattr(ch, "organs", []):
        jj = sk.index(o.joint)
        pts = np.asarray(o.points, np.float64).reshape(-1, 3)
        rad = np.asarray(o.radii, np.float64).reshape(-1)
        for x, r in zip(pts, rad, strict=True):
            add(jj, 4.0 / 3.0 * np.pi * r**3, (sk.bind[jj] @ np.r_[x, 1.0])[:3])
    if segs:
        from .flesh_limits import _nearest_bone

        mids = np.array([resample_path(path_points(sk, m, sk.bind), np.array([0.5]))[0] for m in mus]).reshape(-1, 3)
        homes = _nearest_bone(mids, segs) if len(mids) else np.zeros(0, np.int64)
        for x, v, h in zip(mids, muscle_volume, homes, strict=True):
            add(int(h), v, x)
    total = mass if mass is not None else _mass(ch)
    keep = vol_j > 0
    seg_j = np.nonzero(keep)[0]
    seg_m = vol_j[keep] / vol_j[keep].sum() * total
    world_c = mom_j[keep] / vol_j[keep][:, None]
    inv = np.linalg.inv(sk.bind[seg_j])
    return seg_j, seg_m, np.einsum("sab,sb->sa", inv, np.c_[world_c, np.ones(len(world_c))])[:, :3]


def _mass(ch) -> float:
    m = getattr(ch, "measurements", {}) or {}
    if "mass_kg" in m:
        return float(m["mass_kg"])
    h = float(m.get("height_cm", 175.0)) / 100.0
    return BMI * h * h
