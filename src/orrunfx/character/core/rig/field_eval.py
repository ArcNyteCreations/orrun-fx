# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate a smooth union of round-cone rows at many points with Warp (CPU or CUDA).

The numpy fold in ``body.py`` is exact but walks rows in Python; extracting a creature's skin
needs a few hundred thousand points against a thousand-odd rows, which this does in well under
a second. Rows are folded in row order with the polynomial smooth minimum, as everywhere else.
A row is skipped when its bounding sphere is further than the running distance plus its blend
radius: the smooth minimum's weight is then exactly zero, so the result does not change.
Positions are relative to the rows' centre so float32 keeps about 0.1 micrometre.
"""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.func
def unit_or(v: wp.vec3, fallback: wp.vec3):
    n = wp.length(v)
    if n > 1.0e-12:
        return v / n
    return fallback


@wp.func
def round_cone(p: wp.vec3, a: wp.vec3, b: wp.vec3, ra: float, rb: float):
    """Exact round-cone distance and its unit gradient (matches muscles.round_cone_sdf)."""
    ba = b - a
    l2 = wp.dot(ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    pa = p - a
    up = wp.vec3(0.0, 0.0, 1.0)
    if l2 < 1.0e-16 or a2 <= 1.0e-16:
        if ra >= rb:
            return wp.length(pa) - ra, unit_or(pa, up)
        return wp.length(p - b) - rb, unit_or(p - b, up)
    il2 = 1.0 / l2
    y = wp.dot(pa, ba)
    z = y - l2
    q = pa * l2 - ba * y
    x2 = wp.dot(q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = wp.sign(rr) * rr * rr * x2
    if wp.sign(z) * a2 * z2 > k:
        return wp.sqrt(x2 + z2) * il2 - rb, unit_or(p - b, up)
    if wp.sign(y) * a2 * y2 < k:
        return wp.sqrt(x2 + y2) * il2 - ra, unit_or(pa, up)
    ln = wp.sqrt(l2)
    d = (wp.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    g = unit_or(q, up) * (wp.sqrt(a2) / ln) + ba * (rr / l2)
    return d, g


@wp.kernel
def _fold_kernel(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    centre: wp.array(dtype=wp.vec3),
    reach: wp.array(dtype=float),
    d_out: wp.array(dtype=float),
    g_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = x[i]
    d = float(1.0e9)  # noqa: UP018 (Warp needs a dynamic variable)
    g = wp.vec3(0.0, 0.0, 1.0)
    first = int(1)  # noqa: UP018
    for m in range(a.shape[0]):
        lower = wp.length(p - centre[m]) - reach[m]
        if first == 0 and lower >= d + k[m]:
            continue
        di, gi = round_cone(p, a[m], b[m], ra[m], rb[m])
        if first == 1:
            d = di
            g = gi
            first = 0
        else:
            km = k[m]
            h = wp.clamp(0.5 + 0.5 * (d - di) / km, 0.0, 1.0)
            d = d * (1.0 - h) + di * h - km * h * (1.0 - h)
            g = g * (1.0 - h) + gi * h
    gl = wp.length(g)
    if gl > 1.0e-12:
        g = g / gl
    d_out[i] = d
    g_out[i] = g


class RowField:
    """``sdf(points)`` and ``project(points)`` over fixed rows, on the Warp device."""

    def __init__(self, a, b, ra, rb, k, device: str | None = None):
        wp.init()
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        self.origin = 0.5 * (np.vstack([a, b]).min(0) + np.vstack([a, b]).max(0))
        a, b = a - self.origin, b - self.origin
        ra, rb, k = (np.asarray(v, np.float64) for v in (ra, rb, k))
        dev = self.device
        v3 = lambda v: wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device=dev)  # noqa: E731
        f32 = lambda v: wp.array(np.asarray(v, np.float32), dtype=float, device=dev)  # noqa: E731
        self._rows = (
            v3(a),
            v3(b),
            f32(ra),
            f32(rb),
            f32(np.maximum(k, 1e-7)),
            v3(0.5 * (a + b)),
            f32(0.5 * np.linalg.norm(b - a, axis=1) + np.maximum(ra, rb)),
        )

    def eval(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(points, np.float64).reshape(-1, 3) - self.origin
        n = len(p)
        if not n:
            return np.zeros(0), np.zeros((0, 3))
        dev = self.device
        x = wp.array(p.astype(np.float32), dtype=wp.vec3, device=dev)
        d = wp.empty(n, dtype=float, device=dev)
        g = wp.empty(n, dtype=wp.vec3, device=dev)
        wp.launch(_fold_kernel, dim=n, inputs=[x, *self._rows], outputs=[d, g], device=dev)
        return d.numpy().astype(np.float64), g.numpy().astype(np.float64)

    def sdf(self, points: np.ndarray) -> np.ndarray:
        return self.eval(points)[0]

    def project(self, points: np.ndarray, steps: int = 2) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 3).copy()
        for _ in range(steps):
            d, g = self.eval(p)
            p -= d[:, None] * g
        return p

    @classmethod
    def outer(cls, posed_body, device: str | None = None) -> RowField:
        """The skin of a ``body.PosedBody``: rows grown by their fat, blended by the skin radius."""
        pr = posed_body.primitives()
        return cls(pr["a"], pr["b"], pr["ra"], pr["rb"], pr["k"], device)
