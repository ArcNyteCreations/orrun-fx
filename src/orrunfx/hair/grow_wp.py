# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibre growth on the GPU (hair H3b): the same groom field as field.py, one Warp thread per fibre.

The skin is a ``wp.Mesh`` (closest point by BVH, exact signed distance), the normal is the skin's vertex normal
at the closest point, and comb and part strokes are segment lists tested against a padded box first. It is used
for mesh skins when a CUDA device is present (``ORRUNFX_HAIR_WARP=1`` forces it on the CPU for tests;
``=0`` turns it off). On the CPU numpy growth (grow.py) is faster, because Warp's CPU launches run one thread.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.limits import index32

_MESHES: dict = {}  # id(MeshSurface) -> (surface, device, wp.Mesh, normals): one BVH per skin


def wanted(surface) -> str | None:
    """The Warp device to grow on, or None for numpy growth."""
    from .field import MeshSurface

    if not isinstance(surface, MeshSurface):
        return None
    flag = os.environ.get("ORRUNFX_HAIR_WARP", "")
    if flag == "0":
        return None
    try:
        import warp as wp
    except ImportError:
        return None
    if flag == "1":
        return "cuda" if wp.get_cuda_device_count() else "cpu"
    return "cuda" if wp.get_cuda_device_count() else None


_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp

    @wp.func
    def unit(v: wp.vec3):
        n = wp.length(v)
        if n > 1.0e-12:
            return v / n
        return v

    @wp.func
    def proj(v: wp.vec3, n: wp.vec3):
        return v - wp.dot(v, n) * n

    @wp.func
    def query(mesh: wp.uint64, vn: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), x: wp.vec3):
        # (signed distance, normal): exact closest point, smooth vertex normal there. The distance is measured
        # along that normal, as the numpy path (MeshSurface.query) does: past an open edge of the skin (a patch, a
        # cut-off sleeve) the Euclidean distance to the edge would count sideways offset as depth and the push
        # would lift the point far off the skin.
        q = wp.mesh_query_point_no_sign(mesh, x, 1.0e6)
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        a = tri[q.face * 3]
        b = tri[q.face * 3 + 1]
        cc = tri[q.face * 3 + 2]
        n = unit(q.u * vn[a] + q.v * vn[b] + (1.0 - q.u - q.v) * vn[cc])
        d = wp.dot(x - c, n)
        return wp.vec4(d, n[0], n[1], n[2])

    @wp.func
    def direction(x: wp.vec3, dq: wp.vec4, lift: float, vol: float, flow: wp.vec3, flow2: wp.vec3,
                  gravity: float, seg_a: wp.array(dtype=wp.vec3), seg_b: wp.array(dtype=wp.vec3),
                  s_start: wp.array(dtype=wp.int32), s_radius: wp.array(dtype=float),
                  s_strength: wp.array(dtype=float), s_part: wp.array(dtype=wp.int32),
                  s_lo: wp.array(dtype=wp.vec3), s_hi: wp.array(dtype=wp.vec3), nstrokes: int):
        d = dq[0]
        n = wp.vec3(dq[1], dq[2], dq[3])
        t0 = proj(flow, n)
        m = wp.length(t0)
        t2 = unit(proj(flow2, n))
        a = wp.clamp(m / 0.35, 0.0, 1.0)
        t = unit(a * unit(t0) + (1.0 - a) * t2)
        for s in range(nstrokes):
            lo = s_lo[s]
            hi = s_hi[s]
            if x[0] < lo[0] or x[1] < lo[1] or x[2] < lo[2] or x[0] > hi[0] or x[1] > hi[1] or x[2] > hi[2]:
                continue
            best = float(1.0e30)  # noqa: UP018 (Warp: a mutable loop variable)
            bi = int(-1)  # noqa: UP018, RUF046 (Warp: a mutable loop variable)
            bc = wp.vec3()
            for k in range(s_start[s], s_start[s + 1]):
                pa = seg_a[k]
                ab = seg_b[k] - pa
                ll = wp.max(wp.dot(ab, ab), 1.0e-12)
                u = wp.clamp(wp.dot(x - pa, ab) / ll, 0.0, 1.0)
                c = pa + u * ab
                dd = wp.length(x - c)
                if dd < best:
                    best = dd
                    bi = k
                    bc = c
            r = s_radius[s]
            if best >= 1.15 * r:
                continue
            if s_part[s] != 0:
                away = unit(proj(x - bc, n))
                w = wp.clamp(2.0 - 2.0 * best / r, 0.0, 1.0)
                w = s_strength[s] * w * w * (3.0 - 2.0 * w)
                t = unit((1.0 - w) * t + w * away)
            else:
                along = unit(proj(seg_b[bi] - seg_a[bi], n))
                q = wp.clamp(best / r, 0.0, 1.0)
                w = s_strength[s] * (1.0 - q) * (1.0 - q) * (1.0 - q) * (1.0 - q) * (4.0 * q + 1.0)
                t = unit((1.0 - w) * t + w * along)
        rise = float(0.0)  # noqa: UP018 (Warp: a mutable loop variable)
        safe = float(1.0)  # noqa: UP018 (Warp: a mutable loop variable)
        if vol > 0.0:
            safe = vol
            rise = wp.clamp(1.0 - wp.max(d, 0.0) / vol, 0.0, 1.0)
        elif d <= 0.0:
            rise = 1.0
        ang = wp.radians(lift) * rise
        out = wp.cos(ang) * t + wp.sin(ang) * n
        if gravity > 0.0 and vol > 0.0:
            g = unit(flow)
            over = wp.clamp(wp.dot(n, g) / 0.25, 0.0, 1.0)
            far = wp.clamp((d - 1.5 * safe) / (1.5 * safe), 0.0, 1.0)
            hang = gravity * wp.max(over, far)
            out = (1.0 - hang) * out + hang * g
        return unit(out)

    @wp.func
    def push_out(mesh: wp.uint64, vn: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), x: wp.vec3,
                 gap: float):
        dq = query(mesh, vn, tri, x)
        y = x
        for _it in range(4):
            deficit = gap - dq[0]
            if deficit <= 1.0e-7:
                break
            y = y + deficit * wp.vec3(dq[1], dq[2], dq[3])
            dq = query(mesh, vn, tri, y)
        return y, dq

    @wp.kernel
    def grow_kernel(mesh: wp.uint64, vn: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32),
                    root: wp.array(dtype=wp.vec3), step: wp.array(dtype=float), lift: wp.array(dtype=float),
                    vol: wp.array(dtype=float), gap: wp.array(dtype=float), npts: int, straight: int,
                    flow: wp.vec3, flow2: wp.vec3, gravity: float,
                    seg_a: wp.array(dtype=wp.vec3), seg_b: wp.array(dtype=wp.vec3),
                    s_start: wp.array(dtype=wp.int32), s_radius: wp.array(dtype=float),
                    s_strength: wp.array(dtype=float), s_part: wp.array(dtype=wp.int32),
                    s_lo: wp.array(dtype=wp.vec3), s_hi: wp.array(dtype=wp.vec3), nstrokes: int,
                    out: wp.array(dtype=wp.vec3)):
        f = wp.tid()
        x = root[f]
        out[f * npts] = x
        h = step[f]
        dq = query(mesh, vn, tri, x)
        rd = wp.vec3()
        have = int(0)  # noqa: UP018, RUF046 (Warp: a mutable loop variable)
        for i in range(1, npts):
            dirn = rd
            if straight == 0 or have == 0:
                k1 = direction(x, dq, lift[f], vol[f], flow, flow2, gravity, seg_a, seg_b, s_start, s_radius,
                               s_strength, s_part, s_lo, s_hi, nstrokes)
                mid, qm = push_out(mesh, vn, tri, x + 0.5 * h * k1, gap[i - 1])
                dirn = direction(mid, qm, lift[f], vol[f], flow, flow2, gravity, seg_a, seg_b, s_start, s_radius,
                                 s_strength, s_part, s_lo, s_hi, nstrokes)
                if have == 0:
                    rd = dirn
                    have = 1
            x, dq = push_out(mesh, vn, tri, x + h * dirn, gap[i])
            out[f * npts + i] = x

    @wp.kernel
    def push_kernel(mesh: wp.uint64, vn: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32),
                    x: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), out: wp.array(dtype=wp.vec3),
                    nrm: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        y, dq = push_out(mesh, vn, tri, x[i], gap[i])
        out[i] = y
        nrm[i] = wp.vec3(dq[1], dq[2], dq[3])

    _KERNEL = (grow_kernel, push_kernel)
    return _KERNEL


def _mesh(surface, device):
    import warp as wp

    hit = _MESHES.get(id(surface))
    if hit is not None and hit[0] is surface and hit[1] == device:
        return hit[2], hit[3], hit[4]
    pts = wp.array(surface.points.astype(np.float32), dtype=wp.vec3, device=device)
    tri = wp.array(index32(surface.tris, "hair surface triangles", ravel=True), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=pts, indices=tri)
    vn = wp.array(surface.vertex_normal.astype(np.float32), dtype=wp.vec3, device=device)
    while len(_MESHES) >= 4:
        _MESHES.pop(next(iter(_MESHES)))
    _MESHES[id(surface)] = (surface, device, mesh, vn, tri, pts)
    return mesh, vn, tri


def grow_paths_warp(device: str, positions: np.ndarray, step: np.ndarray, lift, volume, gap: np.ndarray,
                    field, straight: bool) -> np.ndarray:
    """Paths (n, len(gap), 3) for roots at ``positions`` grown on ``device`` (see grow.grow_paths)."""
    import warp as wp

    n, npts = len(positions), len(gap)
    if n == 0:
        return np.zeros((0, npts, 3))
    mesh, vn, tri = _mesh(field.surface, device)
    combs = [s for s in field.strokes if len(np.asarray(s.points)) >= 2]
    sa, sb, start, rad, stren, part, lo, hi = [], [], [0], [], [], [], [], []
    for s in combs:
        p = np.asarray(s.points, np.float64)
        sa.append(p[:-1])
        sb.append(p[1:])
        start.append(start[-1] + len(p) - 1)
        rad.append(s.radius)
        stren.append(s.strength)
        part.append(int(s.parting))
        lo.append(p.min(0) - 1.15 * s.radius)
        hi.append(p.max(0) + 1.15 * s.radius)
    ns = len(combs)

    def v3(a):
        a = np.asarray(a, np.float32).reshape(-1, 3)
        return wp.array(a if len(a) else np.zeros((1, 3), np.float32), dtype=wp.vec3, device=device)

    def f1(a, dt=float):
        a = np.asarray(a, np.float32 if dt is float else np.int32).ravel()
        return wp.array(a if len(a) else np.zeros(1, a.dtype), dtype=dt if dt is float else wp.int32, device=device)

    out = wp.zeros(n * npts, dtype=wp.vec3, device=device)
    wp.launch(_kernel()[0], n, inputs=[
        mesh.id, vn, tri, v3(positions), f1(step), f1(np.broadcast_to(lift, (n,))),
        f1(np.broadcast_to(volume, (n,))), f1(gap), npts, int(bool(straight)),
        wp.vec3(*np.asarray(field.flow, np.float32)), wp.vec3(*np.asarray(field.flow2, np.float32)),
        float(field.gravity),
        v3(np.concatenate(sa) if sa else []), v3(np.concatenate(sb) if sb else []), f1(start, int), f1(rad),
        f1(stren), f1(part, int), v3(lo), v3(hi), ns, out], device=device)
    return out.numpy().astype(np.float64).reshape(n, npts, 3)


def push_points(device: str, surface, x: np.ndarray, gap) -> tuple[np.ndarray, np.ndarray]:
    """Points moved out to ``gap`` off the skin (gap = -inf leaves them) and the skin normal under each."""
    import warp as wp

    x = np.asarray(x, np.float64).reshape(-1, 3)
    if not len(x):
        return x.copy(), x.copy()
    mesh, vn, tri = _mesh(surface, device)
    g = np.broadcast_to(np.asarray(gap, np.float32), (len(x),))
    xa = wp.array(x.astype(np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(len(x), dtype=wp.vec3, device=device)
    nrm = wp.zeros(len(x), dtype=wp.vec3, device=device)
    wp.launch(_kernel()[1], len(x), inputs=[mesh.id, vn, tri, xa, wp.array(np.ascontiguousarray(g), dtype=float,
                                                                             device=device), out, nrm],
              device=device)
    moved = out.numpy().astype(np.float64)
    keep = np.isneginf(g)
    moved[keep] = x[keep]  # float32 round trip would move them a little
    return moved, nrm.numpy().astype(np.float64)
