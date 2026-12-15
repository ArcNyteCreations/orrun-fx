# SPDX-License-Identifier: GPL-3.0-or-later
"""Warp kernel for F6's position-field sweeps (``quadmesh._pos_sweep`` is the numpy reference it must match).

The position field's Gauss-Seidel sweeps are most of the remesher's time in numpy; one kernel per graph colour
does the same arithmetic per vertex (on the CPU by default: the graph is small and stays in host memory).
"""

from __future__ import annotations

import numpy as np
import warp as wp

_DEVICE = "cpu"


@wp.func
def _round_to(o: wp.vec3d, q: wp.vec3d, t: wp.vec3d, p: wp.vec3d, s: wp.float64) -> wp.vec3d:
    d = p - o  # ty: ignore[unsupported-operator]
    return o + q * (wp.round(wp.dot(q, d) / s) * s) + t * (wp.round(wp.dot(t, d) / s) * s)  # ty: ignore[no-matching-overload]


@wp.func
def _compat_dir(q0: wp.vec3d, q1: wp.vec3d, n1: wp.vec3d) -> wp.vec3d:
    t1 = wp.cross(n1, q1)  # ty: ignore[invalid-argument-type]
    d0 = wp.dot(q0, q1)  # ty: ignore[no-matching-overload]
    d1 = wp.dot(q0, t1)  # ty: ignore[no-matching-overload]
    if wp.abs(d1) > wp.abs(d0):
        if d1 < wp.float64(0.0):
            return -t1  # ty: ignore[unsupported-operator]
        return t1  # ty: ignore[invalid-explicit-return]
    if d0 < wp.float64(0.0):
        return -q1  # ty: ignore[unsupported-operator]
    return q1


@wp.func
def _middle(p0: wp.vec3d, n0: wp.vec3d, p1: wp.vec3d, n1: wp.vec3d) -> wp.vec3d:
    n0p0 = wp.dot(n0, p0)  # ty: ignore[no-matching-overload]
    n0p1 = wp.dot(n0, p1)  # ty: ignore[no-matching-overload]
    n1p1 = wp.dot(n1, p1)  # ty: ignore[no-matching-overload]
    n1p0 = wp.dot(n1, p0)  # ty: ignore[no-matching-overload]
    n0n1 = wp.dot(n0, n1)  # ty: ignore[no-matching-overload]
    den = wp.float64(1.0) / (wp.float64(1.0) - n0n1 * n0n1 + wp.float64(1e-4))
    l0 = wp.float64(2.0) * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * den
    l1 = wp.float64(2.0) * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * den
    return (p0 + p1) * wp.float64(0.5) - (n0 * l0 + n1 * l1) * wp.float64(0.25)  # ty: ignore[unsupported-operator]


@wp.kernel
def _sweep(
    verts: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int32),
    nbr: wp.array(dtype=wp.int32),
    w: wp.array(dtype=wp.float64),
    V: wp.array(dtype=wp.vec3d),
    N: wp.array(dtype=wp.vec3d),
    Q: wp.array(dtype=wp.vec3d),
    S: wp.array(dtype=wp.float64),
    crease: wp.array(dtype=wp.int32),
    corner: wp.array(dtype=wp.int32),
    O: wp.array(dtype=wp.vec3d),
):
    k = wp.tid()
    i = verts[k]
    v0 = V[i]
    n0 = N[i]
    q0 = Q[i]
    t0 = wp.cross(n0, q0)
    o0 = O[i]
    s0 = S[i]
    acc = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    tot = wp.float64(0.0)
    for e in range(start[i], start[i + 1]):
        j = nbr[e]
        n1 = N[j]
        q1 = _compat_dir(q0, Q[j], n1)
        t1 = wp.cross(n1, q1)  # ty: ignore[invalid-argument-type]
        mid = _middle(v0, n0, V[j], n1)
        b1 = _round_to(O[j], q1, t1, mid, S[j])  # ty: ignore[invalid-argument-type]
        b0 = _round_to(o0, q0, t0, b1, s0)  # ty: ignore[invalid-argument-type]
        acc = acc + (b1 - (b0 - o0)) * w[e]
        tot = tot + w[e]
    o = o0
    if tot > wp.float64(0.0):
        o = acc / tot
    o = o - n0 * wp.dot(n0, o - v0)
    o = _round_to(o, q0, t0, v0, s0)  # ty: ignore[invalid-argument-type]
    if corner[i] != 0:
        o = v0
    elif crease[i] != 0:
        o = v0 + q0 * wp.dot(q0, o - v0)
        o = o + q0 * (wp.round(wp.dot(q0, v0 - o) / s0) * s0)
    O[i] = o


class Sweeper:
    """One level's graph and arrays on the device; ``run(Q, O, S, iters)`` sweeps the colours in turn."""

    def __init__(self, lv, colours: list[np.ndarray]):
        n = len(lv.V)
        src = np.concatenate([lv.E[:, 0], lv.E[:, 1]])
        dst = np.concatenate([lv.E[:, 1], lv.E[:, 0]])
        ww = np.concatenate([lv.w, lv.w])
        order = np.argsort(src, kind="stable")
        start = np.zeros(n + 1, np.int32)
        np.cumsum(np.bincount(src, minlength=n), out=start[1:])
        d = _DEVICE
        self.n = n
        self.start = wp.array(start, dtype=wp.int32, device=d)
        self.nbr = wp.array(dst[order].astype(np.int32), dtype=wp.int32, device=d)
        self.w = wp.array(ww[order].astype(np.float64), dtype=wp.float64, device=d)
        self.V = wp.array(lv.V.astype(np.float64), dtype=wp.vec3d, device=d)
        self.N = wp.array(lv.N.astype(np.float64), dtype=wp.vec3d, device=d)
        self.crease = wp.array((lv.crease & ~lv.corner).astype(np.int32), dtype=wp.int32, device=d)
        self.corner = wp.array(lv.corner.astype(np.int32), dtype=wp.int32, device=d)
        self.colours = [wp.array(c.astype(np.int32), dtype=wp.int32, device=d) for c in colours]

    def run(self, Q: np.ndarray, O: np.ndarray, S: np.ndarray, iters: int) -> np.ndarray:
        d = _DEVICE
        q = wp.array(np.ascontiguousarray(Q, np.float64), dtype=wp.vec3d, device=d)
        o = wp.array(np.ascontiguousarray(O, np.float64), dtype=wp.vec3d, device=d)
        s = wp.array(np.ascontiguousarray(S, np.float64), dtype=wp.float64, device=d)
        for _ in range(iters):
            for c in self.colours:
                wp.launch(
                    _sweep,
                    dim=len(c),
                    inputs=[c, self.start, self.nbr, self.w, self.V, self.N, q, s, self.crease, self.corner, o],
                    device=d,
                )
        return o.numpy().astype(np.float64)
