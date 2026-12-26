# SPDX-License-Identifier: GPL-3.0-or-later
"""Warp kernels for :class:`~orrunfx.character.core.rig.limits.JointLimits` (anatomical rig A2b).

The same sums as the numpy reference in ``limits.py``, one thread per pose for forward
kinematics, one per (pose, structure) for paths and bone samples, in float64 so the answers
match the reference to round-off. Runs on the CPU or a CUDA device.
"""

from __future__ import annotations

import threading

import numpy as np
import warp as wp

DEG = wp.constant(wp.float64(np.pi / 180.0))


@wp.func
def _rot(axis: wp.vec3d, ang: wp.float64) -> wp.mat33d:
    s = wp.sin(ang)
    c = wp.cos(ang)
    x = axis[0]
    y = axis[1]
    z = axis[2]
    one = wp.float64(1.0)
    t = one - c
    return wp.mat33d(
        c + t * x * x,
        t * x * y - s * z,
        t * x * z + s * y,
        t * x * y + s * z,
        c + t * y * y,
        t * y * z - s * x,
        t * x * z - s * y,
        t * y * z + s * x,
        c + t * z * z,
    )


@wp.kernel
def _fk(
    Q: wp.array2d(dtype=wp.float64),
    parents: wp.array(dtype=wp.int32),
    rest_R: wp.array(dtype=wp.mat33d),
    rest_t: wp.array(dtype=wp.vec3d),
    d0: wp.array(dtype=wp.int32),
    d1: wp.array(dtype=wp.int32),
    axis: wp.array(dtype=wp.vec3d),
    R: wp.array2d(dtype=wp.mat33d),
    T: wp.array2d(dtype=wp.vec3d),
):
    n = wp.tid()
    for j in range(parents.shape[0]):
        Rl = rest_R[j]
        for k in range(d0[j], d1[j]):
            Rl = Rl @ _rot(axis[k], Q[n, k] * DEG)
        p = parents[j]
        if p < 0:
            R[n, j] = Rl
            T[n, j] = rest_t[j]
        else:
            R[n, j] = R[n, p] @ Rl
            T[n, j] = T[n, p] + R[n, p] @ rest_t[j]


@wp.kernel
def _paths(
    R: wp.array2d(dtype=wp.mat33d),
    T: wp.array2d(dtype=wp.vec3d),
    joints: wp.array2d(dtype=wp.int32),
    offs: wp.array2d(dtype=wp.vec3d),
    npts: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    shift: wp.array(dtype=wp.float64),
    col0: int,
    out: wp.array2d(dtype=wp.float64),
):
    n, c = wp.tid()
    j = joints[c, 0]
    prev = R[n, j] @ offs[c, 0] + T[n, j]
    L = wp.float64(0.0)
    for k in range(1, npts[c]):
        j = joints[c, k]
        x = R[n, j] @ offs[c, k] + T[n, j]
        L += wp.length(x - prev)
        prev = x
    out[n, col0 + c] = (L - shift[c]) * scale[c]


@wp.func
def _round_cone(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, ra: wp.float64, rb: wp.float64) -> wp.float64:
    ba = b - a
    l2 = wp.dot(ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    tiny = wp.float64(1e-16)
    if l2 < tiny or a2 <= tiny:
        if ra >= rb:
            return wp.length(p - a) - ra
        return wp.length(p - b) - rb
    il2 = wp.float64(1.0) / l2
    pa = p - a
    y = wp.dot(pa, ba)
    z = y - l2
    q = pa * l2 - ba * y
    x2 = wp.dot(q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = wp.sign(rr) * rr * rr * x2
    if wp.sign(z) * a2 * z2 > k:
        return wp.sqrt(x2 + z2) * il2 - rb
    if wp.sign(y) * a2 * y2 < k:
        return wp.sqrt(x2 + y2) * il2 - ra
    return (wp.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra


@wp.kernel
def _bones(
    R: wp.array2d(dtype=wp.mat33d),
    T: wp.array2d(dtype=wp.vec3d),
    sj: wp.array(dtype=wp.int32),
    sp: wp.array(dtype=wp.int32),
    smp: wp.array(dtype=wp.vec3d),
    rad: wp.array(dtype=wp.float64),
    r0: wp.array(dtype=wp.int32),
    r1: wp.array(dtype=wp.int32),
    ra_: wp.array(dtype=wp.vec3d),
    rb_: wp.array(dtype=wp.vec3d),
    rra: wp.array(dtype=wp.float64),
    rrb: wp.array(dtype=wp.float64),
    tol: wp.float64,
    col0: int,
    out: wp.array2d(dtype=wp.float64),
):
    n, s = wp.tid()
    j = sj[s]
    p = sp[s]
    x = R[n, j] @ smp[s] + T[n, j]
    xp = wp.transpose(R[n, p]) @ (x - T[n, p])
    d = wp.float64(1e30)
    for r in range(r0[s], r1[s]):
        d = wp.min(d, _round_cone(xp, ra_[r], rb_[r], rra[r], rrb[r]))
    out[n, col0 + s] = wp.float64(1.0) + (rad[s] - d - tol) / wp.float64(0.01)


@wp.kernel
def _box(
    Q: wp.array2d(dtype=wp.float64),
    mid: wp.array(dtype=wp.float64),
    half: wp.array(dtype=wp.float64),
    col0: int,
    out: wp.array2d(dtype=wp.float64),
):
    n, k = wp.tid()
    out[n, col0 + k] = wp.abs(Q[n, k] - mid[k]) / half[k]


@wp.kernel
def _some(
    Q: wp.array2d(dtype=wp.float64),
    R: wp.array2d(dtype=wp.mat33d),
    T: wp.array2d(dtype=wp.vec3d),
    cols: wp.array(dtype=wp.int32),
    n_paths: int,
    n_bones: int,
    joints: wp.array2d(dtype=wp.int32),
    offs: wp.array2d(dtype=wp.vec3d),
    npts: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    shift: wp.array(dtype=wp.float64),
    sj: wp.array(dtype=wp.int32),
    sp: wp.array(dtype=wp.int32),
    smp: wp.array(dtype=wp.vec3d),
    rad: wp.array(dtype=wp.float64),
    r0: wp.array(dtype=wp.int32),
    r1: wp.array(dtype=wp.int32),
    ra_: wp.array(dtype=wp.vec3d),
    rb_: wp.array(dtype=wp.vec3d),
    rra: wp.array(dtype=wp.float64),
    rrb: wp.array(dtype=wp.float64),
    tol: wp.float64,
    mid: wp.array(dtype=wp.float64),
    half: wp.array(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
):
    """Only the columns ``cols`` (global column numbers), for the projection's small batches."""
    n, i = wp.tid()
    c = cols[i]
    if c < n_paths:
        j = joints[c, 0]
        prev = R[n, j] @ offs[c, 0] + T[n, j]
        L = wp.float64(0.0)
        for k in range(1, npts[c]):
            j = joints[c, k]
            x = R[n, j] @ offs[c, k] + T[n, j]
            L += wp.length(x - prev)
            prev = x
        out[n, i] = (L - shift[c]) * scale[c]
    elif c < n_paths + n_bones:
        s = c - n_paths
        j = sj[s]
        p = sp[s]
        x = R[n, j] @ smp[s] + T[n, j]
        xp = wp.transpose(R[n, p]) @ (x - T[n, p])
        d = wp.float64(1e30)
        for r in range(r0[s], r1[s]):
            d = wp.min(d, _round_cone(xp, ra_[r], rb_[r], rra[r], rrb[r]))
        out[n, i] = wp.float64(1.0) + (rad[s] - d - tol) / wp.float64(0.01)
    else:
        k = c - n_paths - n_bones
        out[n, i] = wp.abs(Q[n, k] - mid[k]) / half[k]


class LimitKernels:
    """Device copies of a ``JointLimits``' structures and a batched ``values``."""

    def __init__(self, lim, device: str | None = None):
        wp.init()
        self.device = wp.get_device(device or "cpu")
        dv = self.device
        J, D = lim.J, lim.D
        d0 = np.zeros(J, np.int32)
        d1 = np.zeros(J, np.int32)
        for j in range(J):
            ks = np.nonzero(lim._dof_joint == j)[0]
            if len(ks):
                if not np.array_equal(ks, np.arange(ks[0], ks[-1] + 1)):
                    raise ValueError("a joint's degrees of freedom must be listed together")
                d0[j], d1[j] = ks[0], ks[-1] + 1
        self.parents = wp.array(np.asarray(lim.parents, np.int32), dtype=wp.int32, device=dv)
        self.rest_R = wp.array(lim.rest_local[:, :3, :3].astype(np.float64), dtype=wp.mat33d, device=dv)
        self.rest_t = wp.array(lim.rest_local[:, :3, 3].astype(np.float64), dtype=wp.vec3d, device=dv)
        self.d0 = wp.array(d0, dtype=wp.int32, device=dv)
        self.d1 = wp.array(d1, dtype=wp.int32, device=dv)
        axes = np.array(lim._dof_axis, np.float64).reshape(-1, 3) if D else np.zeros((0, 3))
        self.axis = wp.array(axes, dtype=wp.vec3d, device=dv)
        self.J, self.D = J, D
        # paths: ligaments then muscles, as one set
        sets = []
        if len(lim.lig.names):
            sets.append((lim.lig, 1.0 / lim.lig.limit_len, np.zeros(len(lim.lig.names))))
        if len(lim.mus.names):
            sets.append((lim.mus, 1.0 / (np.maximum(lim.mus.belly0, 1e-9) * lim.fibre_max), lim.mus.tendon))
        self.C_paths = sum(len(P.names) for P, _, _ in sets)
        z_i, z_f, z_v = (wp.zeros(1, dtype=t, device=dv) for t in (wp.int32, wp.float64, wp.vec3d))
        self.p_joints = wp.zeros((1, 1), dtype=wp.int32, device=dv)
        self.p_offs = wp.zeros((1, 1), dtype=wp.vec3d, device=dv)
        self.p_npts, self.p_scale, self.p_shift = z_i, z_f, z_f
        self.b_sj = self.b_sp = self.b_r0 = self.b_r1 = z_i
        self.b_smp = self.b_a = self.b_b = z_v
        self.b_rad = self.b_ra = self.b_rb = z_f
        if self.C_paths:
            K = max(P.joints.shape[1] for P, _, _ in sets)

            def pad(a, k):
                return np.concatenate([a, np.repeat(a[:, -1:], k - a.shape[1], 1)], 1) if a.shape[1] < k else a

            joints = np.concatenate([pad(P.joints, K) for P, _, _ in sets]).astype(np.int32)
            offs = np.concatenate([pad(P.offsets[..., :3], K) for P, _, _ in sets]).astype(np.float64)
            self.p_joints = wp.array(joints, dtype=wp.int32, device=dv)
            self.p_offs = wp.array(offs, dtype=wp.vec3d, device=dv)
            self.p_npts = wp.array(
                np.concatenate([P.npts for P, _, _ in sets]).astype(np.int32), dtype=wp.int32, device=dv
            )
            self.p_scale = wp.array(
                np.concatenate([s for _, s, _ in sets]).astype(np.float64), dtype=wp.float64, device=dv
            )
            self.p_shift = wp.array(
                np.concatenate([b for _, _, b in sets]).astype(np.float64), dtype=wp.float64, device=dv
            )
        # bone samples, flattened
        sj, sp, smp, rad, r0, r1, ra_, rb_, rra, rrb = [], [], [], [], [], [], [], [], [], []
        for j, p, samples, radii, rows in lim._bones:
            start = len(rra)
            for a, b, ra, rb in rows:
                ra_.append(a[:3])
                rb_.append(b[:3])
                rra.append(ra)
                rrb.append(rb)
            for s, r in zip(samples, radii, strict=True):
                sj.append(j)
                sp.append(p)
                smp.append(s[:3])
                rad.append(r)
                r0.append(start)
                r1.append(len(rra))
        self.S = len(sj)
        if self.S:
            self.b_sj = wp.array(np.array(sj, np.int32), dtype=wp.int32, device=dv)
            self.b_sp = wp.array(np.array(sp, np.int32), dtype=wp.int32, device=dv)
            self.b_smp = wp.array(np.array(smp, np.float64), dtype=wp.vec3d, device=dv)
            self.b_rad = wp.array(np.array(rad, np.float64), dtype=wp.float64, device=dv)
            self.b_r0 = wp.array(np.array(r0, np.int32), dtype=wp.int32, device=dv)
            self.b_r1 = wp.array(np.array(r1, np.int32), dtype=wp.int32, device=dv)
            self.b_a = wp.array(np.array(ra_, np.float64), dtype=wp.vec3d, device=dv)
            self.b_b = wp.array(np.array(rb_, np.float64), dtype=wp.vec3d, device=dv)
            self.b_ra = wp.array(np.array(rra, np.float64), dtype=wp.float64, device=dv)
            self.b_rb = wp.array(np.array(rrb, np.float64), dtype=wp.float64, device=dv)
        mid = (lim.box_hi + lim.box_lo) / 2
        half = np.maximum((lim.box_hi - lim.box_lo) / 2, 1e-9)
        self.mid = wp.array(mid.astype(np.float64), dtype=wp.float64, device=dv)
        self.half = wp.array(half.astype(np.float64), dtype=wp.float64, device=dv)
        self.tol = float(lim_tol(lim))
        self.C = self.C_paths + self.S + D
        self._cap = 0
        self._lock = threading.Lock()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def _ensure(self, N: int):
        if N <= self._cap:
            return
        dv = self.device
        self._cap = N
        self.Q = wp.zeros((N, max(self.D, 1)), dtype=wp.float64, device=dv)
        self.R = wp.zeros((N, self.J), dtype=wp.mat33d, device=dv)
        self.T = wp.zeros((N, self.J), dtype=wp.vec3d, device=dv)
        self.out = wp.zeros((N, self.C), dtype=wp.float64, device=dv)

    def values(self, Q: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
        """(N, C) values, or (N, len(cols)) for some columns only. One call at a time (the buffers are
        shared: a limits object is shared between the UI and the sim thread), and the result is the caller's."""
        with self._lock:
            return np.array(self._values(Q, cols))

    def _values(self, Q: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
        Q = np.ascontiguousarray(Q, np.float64)
        N = len(Q)
        if N == 0:
            return np.zeros((0, self.C if cols is None else len(cols)))
        self._ensure(N)
        dv = self.device
        q = self.Q[:N]
        if self.D:
            wp.copy(q, wp.array(Q, dtype=wp.float64, device=dv))
        R, T, out = self.R[:N], self.T[:N], self.out[:N]
        wp.launch(_fk, N, [q, self.parents, self.rest_R, self.rest_t, self.d0, self.d1, self.axis, R, T], device=dv)
        if cols is not None:
            cols = np.asarray(cols, np.int32)
            if not len(cols):
                return np.zeros((N, 0))
            out = wp.empty((N, len(cols)), dtype=wp.float64, device=dv)
            wp.launch(
                _some,
                (N, len(cols)),
                [
                    q, R, T, wp.array(cols, dtype=wp.int32, device=dv), self.C_paths, self.S,
                    self.p_joints, self.p_offs, self.p_npts, self.p_scale, self.p_shift,
                    self.b_sj, self.b_sp, self.b_smp, self.b_rad, self.b_r0, self.b_r1,
                    self.b_a, self.b_b, self.b_ra, self.b_rb, wp.float64(self.tol), self.mid, self.half, out,
                ],
                device=dv,
            )  # fmt: skip
            return out.numpy()
        if self.C_paths:
            wp.launch(
                _paths,
                (N, self.C_paths),
                [R, T, self.p_joints, self.p_offs, self.p_npts, self.p_scale, self.p_shift, 0, out],
                device=dv,
            )
        if self.S:
            wp.launch(
                _bones,
                (N, self.S),
                [
                    R,
                    T,
                    self.b_sj,
                    self.b_sp,
                    self.b_smp,
                    self.b_rad,
                    self.b_r0,
                    self.b_r1,
                    self.b_a,
                    self.b_b,
                    self.b_ra,
                    self.b_rb,
                    wp.float64(self.tol),
                    self.C_paths,
                    out,
                ],
                device=dv,
            )
        if self.D:
            wp.launch(_box, (N, self.D), [q, self.mid, self.half, self.C_paths + self.S, out], device=dv)
        return out.numpy()


def lim_tol(lim) -> float:
    from .limits import BONE_TOL

    return BONE_TOL
