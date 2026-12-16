# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibre growth on the GPU (hair H3b): the same groom field as field.py, one thread per fibre, in Slang on the
sims' Vulkan device (shaders/grow.slang over simkit's mesh BVH; it replaced the Warp kernel).

Used for mesh skins on a hardware Vulkan adapter (``ORRUNFX_HAIR_GPU=1`` forces it, lavapipe included, for
tests; ``=0`` turns it off). Otherwise numpy growth (grow.py).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from ..unified.meshquery import GPU_MAX_TRIS, one_off

SHADERS = Path(__file__).resolve().parent / "shaders"
BATCH = 1 << 21  # items per dispatch (at most 65535 groups of 64 threads)
_MESHES: dict = {}  # id(MeshSurface) -> (surface, _Skin): one BVH per skin


def wanted(surface) -> str | None:
    """"gpu" to grow on the GPU, or None for numpy growth."""
    from .field import MeshSurface

    if not isinstance(surface, MeshSurface) or len(surface.tris) > GPU_MAX_TRIS:
        return None
    flag = os.environ.get("ORRUNFX_HAIR_GPU", "")
    if flag == "0":
        return None
    try:
        from ..core import vulkan_backend

        kind = vulkan_backend.pick().kind
    except Exception:  # noqa: BLE001  (no slangpy or Vulkan loader)
        return None
    if flag == "1":
        return "gpu" if kind != "none" else None
    return "gpu" if kind == "vulkan" else None


class _Skin:
    def __init__(self, surface):
        from ..simkit import device
        from ..simkit.prims import Mesh, buffer
        from ..simkit.vkreplay import Replay

        self.dev = dev = device.sim_device()
        self.buffer = buffer
        self.rp = Replay(dev)
        tris = np.asarray(surface.tris, np.int64)
        self.mesh = Mesh(self.rp, len(tris))
        self.pts = buffer(dev, 0, np.asarray(surface.points, np.float32))
        self.tri = buffer(dev, 0, tris.astype(np.int32))
        self.vn = buffer(dev, 0, np.asarray(surface.vertex_normal, np.float32))
        one_off(self.rp, lambda rec: self.mesh.record_build(rec, self.pts, self.tri, len(tris)))
        from ..simkit.device import include_paths  # noqa: F401  (bvh.slang's folder is on the device's path)

        mod = dev.load_module(str(SHADERS / "grow.slang"))
        self.k_grow = self.rp.kernel(mod, "grow_main")
        self.k_push = self.rp.kernel(mod, "push_main")

    def __del__(self):
        rp = self.__dict__.get("rp")
        if rp is not None:
            try:
                rp.close()
            except Exception:  # noqa: BLE001  (interpreter shutdown)
                pass

    def b(self, a, dt=np.float32, n: int = 1):
        a = np.ascontiguousarray(a, dt)
        if not a.size:
            a = np.zeros(n, dt)
        return self.buffer(self.dev, 0, a)

    def run(self, kernel, n: int, keep: list, fields: dict, npts: int = 1, straight: int = 0,
            flow=(0, 0, 0, 0), flow2=(0, 0, 0, 0), strokes=None):
        d = self.b(np.zeros(4, np.float32))
        keep.append(d)
        addr = [self.mesh.info, self.vn, self.tri] + [fields.get(k, d) for k in
                                                      ("root", "step", "lift", "vol", "gap", "x_in", "out", "nrm")]
        addr.append(strokes if strokes is not None else d)
        head = struct.pack("<12Q4f4f", *[x.device_address for x in addr], *flow, *flow2)

        def body(rec):
            for base in range(0, n, BATCH):
                rec.dispatch(kernel, min(BATCH, n - base), head + struct.pack("<4i", n, npts, straight, base))
        one_off(self.rp, body)


def _skin(surface) -> _Skin:
    hit = _MESHES.get(id(surface))
    if hit is not None and hit[0] is surface:
        return hit[1]
    sk = _Skin(surface)
    while len(_MESHES) >= 4:
        _MESHES.pop(next(iter(_MESHES)))
    _MESHES[id(surface)] = (surface, sk)
    return sk


def grow_paths_gpu(positions: np.ndarray, step: np.ndarray, lift, volume, gap: np.ndarray, field,
                   straight: bool) -> np.ndarray:
    """Paths (n, len(gap), 3) for roots at ``positions`` grown on the GPU (see grow.grow_paths)."""
    n, npts = len(positions), len(gap)
    if n == 0:
        return np.zeros((0, npts, 3))
    sk = _skin(field.surface)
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
    keep = [sk.b(np.concatenate(sa) if sa else []), sk.b(np.concatenate(sb) if sb else []),
            sk.b(start, np.int32), sk.b(rad), sk.b(stren), sk.b(part, np.int32), sk.b(lo), sk.b(hi)]
    strokes = sk.buffer(sk.dev, 0, np.frombuffer(
        struct.pack("<8Q2i", *[x.device_address for x in keep], len(combs), 0), np.uint8).copy())
    keep.append(strokes)
    out = sk.buffer(sk.dev, 12 * n * npts)
    fields = {"root": sk.b(positions), "step": sk.b(step), "lift": sk.b(np.broadcast_to(lift, (n,))),
              "vol": sk.b(np.broadcast_to(volume, (n,))), "gap": sk.b(gap), "out": out}
    keep += list(fields.values())
    fl = np.asarray(field.flow, np.float32)
    fl2 = np.asarray(field.flow2, np.float32)
    sk.run(sk.k_grow, n, keep, fields, npts, int(bool(straight)), (*fl, float(field.gravity)), (*fl2, 0.0), strokes)
    return out.to_numpy().view(np.float32)[:3 * n * npts].astype(np.float64).reshape(n, npts, 3)


def push_points(surface, x: np.ndarray, gap) -> tuple[np.ndarray, np.ndarray]:
    """Points moved out to ``gap`` off the skin (gap = -inf leaves them) and the skin normal under each."""
    x = np.asarray(x, np.float64).reshape(-1, 3)
    if not len(x):
        return x.copy(), x.copy()
    sk = _skin(surface)
    g = np.broadcast_to(np.asarray(gap, np.float32), (len(x),))
    out, nrm = sk.buffer(sk.dev, 12 * len(x)), sk.buffer(sk.dev, 12 * len(x))
    fields = {"x_in": sk.b(x), "gap": sk.b(g), "out": out, "nrm": nrm}
    sk.run(sk.k_push, len(x), list(fields.values()), fields)
    moved = out.to_numpy().view(np.float32)[:3 * len(x)].astype(np.float64).reshape(-1, 3)
    keep = np.isneginf(g)
    moved[keep] = x[keep]  # float32 round trip would move them a little
    return moved, nrm.to_numpy().view(np.float32)[:3 * len(x)].astype(np.float64).reshape(-1, 3)
