# SPDX-License-Identifier: GPL-3.0-or-later
"""Print the kernel table of docs/NATIVE_CORE.md: each kernel compiled (all threads and one thread) against its
numpy twin, with the machine and its load, so the numbers in the doc can be reproduced instead of hand-copied.

    python native/orrunfx-core/bench/kernels.py               # every kernel, the doc's sizes
    python native/orrunfx-core/bench/kernels.py -k morton     # kernels whose name contains "morton"
    python native/orrunfx-core/bench/kernels.py --gate 1.5    # exit 1 if a kernel is under 1.5x its twin

A new kernel adds its case to CASES and must pass ``--gate 1.5`` (the phase 1 rule) before it lands. The single
thread column runs in a child process with RAYON_NUM_THREADS=1 (rayon reads it once, at its first use).
Needs the compiled core: ``maturin develop --release -m native/orrunfx-core/Cargo.toml``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np


def _cases(scale: float):
    from orrunfx.core import lod, native

    native.CONCAT_MIN_BYTES = 0
    g = np.random.default_rng(0)
    n1, n4 = int(1_000_000 * scale), int(4_000_000 * scale)
    p = g.normal(size=(n1, 3))
    m = np.linalg.qr(g.normal(size=(3, 3)))[0]
    owner = np.repeat(np.arange(n1), 4)
    vals = g.normal(size=(4 * n1, 3))
    verts = g.integers(0, n1, 4 * n1)
    p4 = g.random((n4, 3)).astype(np.float32)
    lo, hi = np.zeros(3), np.ones(3)
    order = native.morton_order(p4, lo, hi)
    first = np.arange(0, n4, 8, dtype=np.int64)
    rad = np.full(n4, 1e-3, np.float32)
    sc = (g.random((n1, 3)) * 0.1 + 1e-3).astype(np.float32)
    rot = g.normal(size=(n1, 4)).astype(np.float32)
    alb = g.random((n1, 3)).astype(np.float32)
    opa = g.random(n1).astype(np.float32)
    rec = native.pack_splats(sc, rot, alb, opa)
    p1 = p.astype(np.float32)
    clo, chi = p1.min(0)[None], p1.max(0)[None]
    q = native.quantize_chunks(p1, clo, chi, n1)
    parts = [g.normal(size=(n1, 3)) for _ in range(4)]
    ip = [g.integers(0, 1000, n1) for _ in range(4)]
    a, b = g.integers(0, n1, 6 * n1), g.integers(0, n1, 6 * n1)
    pl = lod.PointLOD.build(p1, lod.splat_radius(sc), 65_536)
    k = max(int(152_588 * scale), 8)  # the doc's 10B-point table
    err = np.cumsum(g.random((22, k)) * 0.05, axis=0)
    err[0] = 0.0
    nodes = np.maximum(65536 >> np.minimum(np.arange(22), 16), 1)[:, None].repeat(k, 1).astype(np.int64)
    side = int(np.ceil(k ** (1 / 3)))
    blo = np.stack(np.unravel_index(np.arange(k), (side, side, side)), 1).astype(np.float64) * 10.0
    eye = (side * 5.0,) * 3
    mesh = _mesh_args(int(2_000_000 * scale))
    perm = g.permutation(owner)
    at = {"scale": sc, "rot": rot, "color": alb, "opacity": opa, "material": np.zeros(n1, np.int32),
          "shell": np.zeros(n1, np.uint8)}
    return {
        "transform_points": lambda u: native.transform_points(p, m, (1, 2, 3), (0, 0, 1), use_native=u),
        "unit_rows": lambda u: native.unit_rows(p.copy(), use_native=u),
        "any_out_of_range": lambda u: native.any_out_of_range(verts, n1, use_native=u),
        "segment_first": lambda u: native.segment_first(owner, n1, use_native=u),
        "segment_reduce sum": lambda u: native.segment_reduce(vals, owner, n1, "sum", use_native=u),
        "segment_reduce min (shuffled)": lambda u: native.segment_reduce(vals, perm, n1, "min", use_native=u),
        "segment_reduce_into sum": lambda u: native.segment_reduce_into(np.zeros((n1, 3)), vals, owner, "sum",
                                                                       use_native=u),
        "chunk_bounds (4M)": lambda u: native.chunk_bounds(p4, 64, use_native=u),
        "morton_order (4M)": lambda u: native.morton_order(p4, lo, hi, use_native=u),
        "morton_codes (4M)": lambda u: native.morton_codes(p4, lo, hi, use_native=u),
        "lod_cluster (4M)": lambda u: native.lod_cluster(p4[order], rad, first, use_native=u),
        "pack_splats": lambda u: native.pack_splats(sc, rot, alb, opa, use_native=u),
        "unpack_splats": lambda u: native.unpack_splats(rec, use_native=u),
        "quantize_chunks": lambda u: native.quantize_chunks(p1, clo, chi, n1, use_native=u),
        "dequantize_chunks": lambda u: native.dequantize_chunks(q, clo, chi, n1, use_native=u),
        "concat_bytes (4 x 1M x 3)": lambda u: native.concat(parts, use_native=u),
        "concat_offset_i64 (4 x 1M)": lambda u: native.concat_offset(ip, [0, 1, 2, 3], use_native=u),
        "unique_pairs (6M)": lambda u: native.unique_pairs(a, b, use_native=u),
        "splat_levels": lambda u: lod.splat_levels(pl, p1, at, use_native=u),
        "lod_select (152K chunks, budget 200K)": lambda u: native.lod_select(err, nodes, blo, blo + 10.0, eye, 1000.0,
                                                                             1.0, 200_000, use_native=u),
        "mesh_levels (2M triangles)": lambda u: native.mesh_levels(*mesh, use_native=u),
        **_brick_cases(scale),
    }


def _brick_cases(scale: float) -> dict:
    """The unified field's brick kernels (set up on first use: the hard reference object, 1M tile samples)."""
    from functools import cache

    from orrunfx.unified import bricks as B
    from orrunfx.unified import colour_quality as Q
    from orrunfx.unified import sdf_native as S
    from orrunfx.unified.baseline import reference_field

    res = max(int(256 * scale ** (1 / 3)), 16)

    @cache
    def hard():
        m = reference_field("hard")
        lo, hi = m.bounds()
        cell = float((hi - lo).max()) / res
        prog = S.compile_model(m)
        return m, cell, prog, B.BrickStore.from_field(m, cell, edges=None)

    def edges(u):
        m, _cell, prog, st = hard()
        return B.find_edges(st, S.distance(m, prog), B.EDGE_ANGLE, program=prog, use_native=u)

    @cache
    def samples():
        g = np.random.default_rng(1)
        n, r, t = max(int(1_000_000 * scale), 64), 8, max(int(20_000 * scale), 1)
        idx, w = Q._bilerp(g.uniform(0, r, n), g.uniform(0, r, n), r)
        idx = idx + (g.integers(0, t, n) * r * r).astype(np.int32)[:, None]
        return idx, w, g.uniform(0, 255, (n, 3)).astype(np.float32), np.full((t * r * r, 3), 128, np.float32), r * r

    def dabs(u):  # a 16-dab sculpt stroke across the object, each dab a new generation
        from orrunfx.unified import gen as GN

        st = hard()[3]
        g = GN.new_gen(st, use_native=u)
        lo, hi = st.bounds()
        for t in np.linspace(0.2, 0.8, 16):
            c = lo + (hi - lo) * np.array([t, 0.5, 1.0])
            g, _ = g.edit({"kind": "sphere", "centre": tuple(c), "radius": 8 * st.cell}, "offset", 0.0, st.cell)
        return g

    return {
        "brick_gen + 16 sculpt dabs (hard object, 256 cells)": dabs,
        "brick_build (hard object, 256 cells)": lambda u: B.BrickStore.from_field(hard()[0], hard()[1], edges=None, use_native=u),
        "brick_edges (hard object, 256 cells)": edges,
        "tile_lsq (1M samples, 30 steps)": lambda u: Q.lsq(*samples()[:4], 30, 0.02, samples()[4], use_native=u),
    }


def _mesh_args(tris: int):
    """One bucket's mesh_levels inputs for a wavy grid of about ``tris`` triangles (meshstream.bucket_levels)."""
    from orrunfx.core import meshstream, native

    c = max(int((tris / 2) ** 0.5), 4)
    u, v = np.meshgrid(np.linspace(0, 100, c), np.linspace(0, 100, c))
    P = np.stack([u.ravel(), v.ravel(), 3 * np.sin(u.ravel() * 0.3) * np.cos(v.ravel() * 0.2)], 1)
    i = (np.arange(c - 1)[:, None] * c + np.arange(c - 1)[None, :]).ravel()
    C = np.concatenate([np.stack([i, i + 1, i + c + 1], 1), np.stack([i, i + c + 1, i + c], 1)])
    C = C[native.morton_order(P[C].mean(1).astype(np.float32))]
    U, inv = np.unique(C.ravel(), return_inverse=True)
    PU = P[U]
    lo = PU.min(0).astype(np.float32)
    codes = native.morton_codes(PU.astype(np.float32), lo, lo + float(np.ptp(PU, 0).max()))
    so = np.argsort(codes, kind="stable")
    return codes[so], so, inv.reshape(-1, 3), PU, meshstream.CHUNK, meshstream.DEPTH


def _best(fn, repeat: int) -> float:
    fn()  # warm up (first touch, rayon pool)
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def _measure(names: list[str], scale: float, repeat: int, twin: bool) -> dict:
    cases = _cases(scale)
    out = {}
    for name in names:
        fn = cases[name]
        out[name] = {"rust": _best(lambda fn=fn: fn(True), repeat)}
        if twin:
            out[name]["twin"] = _best(lambda fn=fn: fn(False), repeat)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-k", default="", help="only kernels whose name contains this")
    ap.add_argument("--scale", type=float, default=1.0, help="size factor (1 = the doc's 1M / 4M elements)")
    ap.add_argument("--repeat", type=int, default=5, help="best of this many runs")
    ap.add_argument("--gate", type=float, default=0.0, help="exit 1 if a kernel is under this many x its twin")
    ap.add_argument("--rust-only-json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    from orrunfx.core import native

    if not native.available():
        print("orrunfx_core is not installed: maturin develop --release -m native/orrunfx-core/Cargo.toml")
        return 2
    names = [n for n in _cases(min(args.scale, 1e-3)) if args.k in n]
    if args.rust_only_json:  # the single-thread child
        print(json.dumps(_measure(names, args.scale, args.repeat, twin=False)))
        return 0
    res = _measure(names, args.scale, args.repeat, twin=True)
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    child = subprocess.run([sys.executable, __file__, "--rust-only-json", "-k", args.k, "--scale", str(args.scale),
                            "--repeat", str(args.repeat)], env=env, capture_output=True, text=True, check=True)
    one = json.loads(child.stdout.strip().splitlines()[-1])

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    print(f"orrunfx_core {native.version()} | {platform.platform()} | {platform.processor() or platform.machine()} | "
          f"{os.cpu_count()} CPUs | load {load:.2f} | Python {platform.python_version()} | numpy {np.__version__} | "
          f"scale {args.scale:g}, best of {args.repeat}\n")
    print("| Kernel | Rust | Rust, 1 thread | numpy twin | twin / Rust |\n| --- | ---: | ---: | ---: | ---: |")
    slow = []
    for name, r in res.items():
        x = r["twin"] / r["rust"]
        print(f"| `{name}` | {r['rust'] * 1e3:.1f} ms | {one[name]['rust'] * 1e3:.1f} ms | {r['twin'] * 1e3:.1f} ms "
              f"| {x:.1f}x |")
        if args.gate and x < args.gate:
            slow.append(f"{name} {x:.2f}x")
    if slow:
        print(f"\nunder the {args.gate}x gate: {', '.join(slow)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
