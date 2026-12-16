# SPDX-License-Identifier: GPL-3.0-or-later
"""The workload of the gate-1 benchmark (bench_replay.py): a cloth grid with VBD's spring graph and colouring,
the traced launch order of a real VBD frame, and Warp twins of shaders/vbd_shape.slang."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

TRACE = Path(__file__).resolve().parent / "data" / "tunic_vbd_trace.npz"
STORM_LAUNCHES = 112_000
_ARGS = struct.Struct("<8Q2i2f")  # Args in vbd_shape.slang: 8 device addresses, n, off, k, m_h2
H = 1.0 / (24 * 48)
MASS = 1e-3
K = 1e3


class Workload:
    """A square cloth of about ``1018 * scale`` vertices (the traced tunic has 1018 particles), with structural,
    shear and bending springs, coloured so no two vertices of a colour share a spring (VBD's rule)."""

    def __init__(self, scale: int = 1, seed: int = 0):
        side = max(4, int(round(np.sqrt(1018 * scale))))
        self.side, self.nv = side, side * side
        rng = np.random.default_rng(seed)
        ij = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2)
        spacing = 0.03
        self.pos0 = np.zeros((self.nv, 3), np.float32)
        self.pos0[:, :2] = ij * spacing
        self.pos0 += rng.normal(0, spacing * 0.05, self.pos0.shape).astype(np.float32)
        self.pred0 = (self.pos0 + np.array([0, 0, -9.81 * H * H], np.float32)).astype(np.float32)
        nbr = [[] for _ in range(self.nv)]
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)):
            for i in range(side):
                for j in range(side):
                    a, b = i + di, j + dj
                    if 0 <= a < side and 0 <= b < side:
                        u, v = i * side + j, a * side + b
                        nbr[u].append(v)
                        nbr[v].append(u)
        self.adj_ptr = np.zeros(self.nv + 1, np.int32)
        self.adj_ptr[1:] = np.cumsum([len(x) for x in nbr])
        self.adj = np.array([v for x in nbr for v in sorted(x)], np.int32)
        src = np.repeat(np.arange(self.nv), np.diff(self.adj_ptr))
        self.rest = (0.98 * np.linalg.norm(self.pos0[self.adj] - self.pos0[src], axis=1)).astype(np.float32)
        col = np.full(self.nv, -1, np.int32)
        for v in range(self.nv):  # greedy colouring in vertex order
            used = {col[u] for u in nbr[v]}
            c = 0
            while c in used:
                c += 1
            col[v] = c
        self.ncol = int(np.max(col)) + 1
        order = np.argsort(col, kind="stable").astype(np.int32)
        self.colour = order
        self.col_off = np.searchsorted(col[order], np.arange(self.ncol)).astype(np.int32)
        self.col_n = np.bincount(col, minlength=self.ncol).astype(np.int32)
        self.n_aux = 8192
        self.m_h2 = np.float32(MASS / (H * H))

    # --- Slang ---------------------------------------------------------------------------------------------
    def slang_buffers(self, dev) -> dict:
        import slangpy as spy

        use = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
        arrays = {"pos": self.pos0, "pred": self.pred0, "vel": np.zeros_like(self.pos0),
                  "aux": np.zeros(self.n_aux, np.float32), "adj_ptr": self.adj_ptr, "adj": self.adj,
                  "rest": self.rest, "colour": self.colour}
        return {k: dev.create_buffer(size=max(4, v.nbytes), usage=use, data=np.ascontiguousarray(v).ravel())
                for k, v in arrays.items()}

    _ORDER = ("pos", "pred", "vel", "aux", "adj_ptr", "adj", "rest", "colour")

    def push(self, b: dict, n: int, off: int) -> bytes:
        return _ARGS.pack(*(b[k].device_address for k in self._ORDER), int(n), int(off), K, float(self.m_h2))

    def push_dict(self, b: dict, n: int, off: int) -> dict:
        d = {k: b[k].device_address for k in self._ORDER}
        d.update(n=int(n), off=int(off), k=K, m_h2=float(self.m_h2))
        return d

    def reset_slang(self, b: dict) -> None:
        b["pos"].copy_from_numpy(self.pos0.ravel())
        b["vel"].copy_from_numpy(np.zeros(self.nv * 3, np.float32))
        b["aux"].copy_from_numpy(np.zeros(self.n_aux, np.float32))

    def read_slang(self, b: dict) -> np.ndarray:
        return b["pos"].to_numpy().view(np.float32).reshape(-1, 3)[: self.nv].copy()

    # --- Warp ----------------------------------------------------------------------------------------------
    def warp_arrays(self, device) -> dict:
        import warp as wp

        return {"pos": wp.array(self.pos0.ravel(), dtype=wp.float32, device=device),
                "pred": wp.array(self.pred0.ravel(), dtype=wp.float32, device=device),
                "vel": wp.zeros(self.nv * 3, dtype=wp.float32, device=device),
                "aux": wp.zeros(self.n_aux, dtype=wp.float32, device=device),
                "adj_ptr": wp.array(self.adj_ptr, dtype=wp.int32, device=device),
                "adj": wp.array(self.adj, dtype=wp.int32, device=device),
                "rest": wp.array(self.rest, dtype=wp.float32, device=device),
                "colour": wp.array(self.colour, dtype=wp.int32, device=device)}

    def warp_inputs(self, a: dict, n: int, off: int) -> list:
        return [a["pos"], a["pred"], a["vel"], a["aux"], a["adj_ptr"], a["adj"], a["rest"], a["colour"], int(n),
                int(off), float(K), float(self.m_h2)]

    def reset_warp(self, a: dict) -> None:
        a["pos"].assign(self.pos0.ravel())
        a["vel"].zero_()
        a["aux"].zero_()

    def read_warp(self, a: dict) -> np.ndarray:
        return a["pos"].numpy().reshape(-1, 3).copy()


def frame_schedule(wl: Workload, case: str = "tunic", quick: bool = False) -> list[tuple[str, int, int]]:
    """The traced frame as (kernel, threads, colour offset) rows: the colour solve walks the workload's colours
    in order, launches over all particles become per-vertex passes, the rest stay small launches of their own
    traced size."""
    t = np.load(TRACE)
    names = [str(x) for x in t["names"]]
    particles = int(t["particles"])
    rows = []
    c = 0
    for k, n in zip(t["kernel"].tolist(), t["dim"].tolist()):
        name = names[k]
        if name == "solve_elasticity":
            rows.append(("solve", int(wl.col_n[c]), int(wl.col_off[c])))
            c = (c + 1) % wl.ncol
        elif n == particles:
            rows.append(("pass", wl.nv, 0))
        else:
            rows.append(("tiny", min(int(n), wl.n_aux), 0))
    if case == "storm":
        reps = -(-STORM_LAUNCHES // len(rows))
        rows = (rows * reps)[:STORM_LAUNCHES]
    elif case != "tunic":
        raise ValueError(f"unknown case {case!r}")
    if quick:
        rows = rows[: max(1, len(rows) // 20)]
    return rows


_KERNELS = None


def warp_kernels() -> dict:
    """Warp twins of shaders/vbd_shape.slang (same arithmetic, same order)."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import warp as wp

    @wp.func
    def ld(p: wp.array(dtype=wp.float32), i: int):
        return wp.vec3(p[3 * i], p[3 * i + 1], p[3 * i + 2])

    @wp.kernel
    def solve(pos: wp.array(dtype=wp.float32), pred: wp.array(dtype=wp.float32), vel: wp.array(dtype=wp.float32),
              aux: wp.array(dtype=wp.float32), adj_ptr: wp.array(dtype=wp.int32), adj: wp.array(dtype=wp.int32),
              rest: wp.array(dtype=wp.float32), colour: wp.array(dtype=wp.int32), n: int, off: int, k: float,
              m_h2: float):
        i = wp.tid()
        if i >= n:  # ty: ignore[unsupported-operator]  (Warp types tid() as any arity)
            return
        v = colour[off + i]  # ty: ignore[unsupported-operator]
        x = ld(pos, v)
        f = m_h2 * (ld(pred, v) - x)
        Hm = wp.mat33(m_h2, 0.0, 0.0, 0.0, m_h2, 0.0, 0.0, 0.0, m_h2)
        for e in range(adj_ptr[v], adj_ptr[v + 1]):
            d = ld(pos, adj[e]) - x
            L = wp.max(wp.length(d), 1e-9)
            u = d / L
            f = f + k * (L - rest[e]) * u
            Hm = Hm + k * wp.outer(u, u)  # ty: ignore[unsupported-operator]
        det = wp.determinant(Hm)
        if wp.abs(det) > 1e-12:
            A = wp.mat33(Hm[1, 1] * Hm[2, 2] - Hm[1, 2] * Hm[2, 1], Hm[0, 2] * Hm[2, 1] - Hm[0, 1] * Hm[2, 2],
                         Hm[0, 1] * Hm[1, 2] - Hm[0, 2] * Hm[1, 1], Hm[1, 2] * Hm[2, 0] - Hm[1, 0] * Hm[2, 2],
                         Hm[0, 0] * Hm[2, 2] - Hm[0, 2] * Hm[2, 0], Hm[0, 2] * Hm[1, 0] - Hm[0, 0] * Hm[1, 2],
                         Hm[1, 0] * Hm[2, 1] - Hm[1, 1] * Hm[2, 0], Hm[0, 1] * Hm[2, 0] - Hm[0, 0] * Hm[2, 1],
                         Hm[0, 0] * Hm[1, 1] - Hm[0, 1] * Hm[1, 0])
            y = x + A * f / det
            pos[3 * v] = y[0]
            pos[3 * v + 1] = y[1]
            pos[3 * v + 2] = y[2]

    @wp.kernel
    def pass_(pos: wp.array(dtype=wp.float32), pred: wp.array(dtype=wp.float32), vel: wp.array(dtype=wp.float32),
              aux: wp.array(dtype=wp.float32), adj_ptr: wp.array(dtype=wp.int32), adj: wp.array(dtype=wp.int32),
              rest: wp.array(dtype=wp.float32), colour: wp.array(dtype=wp.int32), n: int, off: int, k: float,
              m_h2: float):
        i = wp.tid()
        if i >= n:  # ty: ignore[unsupported-operator]
            return
        w = ld(vel, i) * 0.999 + (ld(pos, i) - ld(pred, i)) * 1e-3  # ty: ignore[invalid-argument-type]
        vel[3 * i] = w[0]
        vel[3 * i + 1] = w[1]  # ty: ignore[unsupported-operator]
        vel[3 * i + 2] = w[2]  # ty: ignore[unsupported-operator]

    @wp.kernel
    def tiny(pos: wp.array(dtype=wp.float32), pred: wp.array(dtype=wp.float32), vel: wp.array(dtype=wp.float32),
             aux: wp.array(dtype=wp.float32), adj_ptr: wp.array(dtype=wp.int32), adj: wp.array(dtype=wp.int32),
             rest: wp.array(dtype=wp.float32), colour: wp.array(dtype=wp.int32), n: int, off: int, k: float,
             m_h2: float):
        i = wp.tid()
        if i >= n:  # ty: ignore[unsupported-operator]
            return
        aux[i] = aux[i] * 0.5 + 1.0

    _KERNELS = {"solve": solve, "pass": pass_, "tiny": tiny}
    return _KERNELS
