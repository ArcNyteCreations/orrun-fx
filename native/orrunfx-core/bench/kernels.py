# SPDX-License-Identifier: GPL-3.0-or-later
"""Time every kernel of the compiled core, on all threads and on one, with the machine and its load
(docs/NATIVE_CORE.md "Kernels").

    python native/orrunfx-core/bench/kernels.py               # every kernel, the doc's sizes
    python native/orrunfx-core/bench/kernels.py -k morton     # kernels whose name contains "morton"

A new kernel adds its case to CASES. The single thread column runs in a child process with RAYON_NUM_THREADS=1 (rayon
reads it once, at its first use). Needs the compiled core: ``maturin develop --release -m native/orrunfx-core/Cargo.toml``.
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


def _skin_cases(scale: float) -> dict:
    """Import Body's skin: 1M texels, 1M samples on touching skin and 200k wishes over 20k vertices at scale 1."""
    from orrunfx.core import native

    g = np.random.default_rng(1)
    n, m = max(int(1_000_000 * scale) // 1024, 1) * 1024, max(int(20_000 * scale), 20)
    axes = [np.geomspace(0.005, 0.35, 22), np.linspace(0, 1, 5), np.geomspace(0.002, 0.6, 30), np.array([0.6, 0.8, 1.0]),
            np.geomspace(0.01, 0.1, 5), np.array([0.7, 1.9])]  # fmt: skip
    at = np.meshgrid(*[np.log(a) if k in (0, 2, 4) else a for k, a in enumerate(axes)], indexing="ij")
    lab = np.stack([20 - 14 * at[0] - 3 * at[2], 14 + 5 * at[2] + at[0], 12 + 3 * at[0]], -1).astype(np.float32).ravel()
    p = np.stack([g.uniform(a[0], a[-1], n) for a in axes], 1)
    rgb = g.uniform([150, 90, 60], [240, 190, 170], (n, 3)).astype(np.float32)
    x = np.c_[g.uniform(0, 1, (n, 2)), g.choice([0.0, 0.002], n)]
    turn = np.c_[np.zeros((n, 2)), np.where(x[:, 2] > 0, -0.004, 0.004)]
    w = 10 * m
    wish = g.integers(0, m, (w, 6)), g.uniform(-1, 1, (w, 6)), g.normal(size=(w, 3)), g.uniform(0, 1, w), g.uniform(0.1, 1, w)
    return {
        "skin_follow": lambda: native.core("skin_follow").skin_follow(p, rgb, 32, 2, [a.tolist() for a in axes], lab, 4.0, [0.9505, 1.0, 1.089]),
        "facing_near": lambda: native.core("facing_near").facing_near(x, turn, 8, 0.005),
        "wish_equations": lambda: native.core("wish_equations").wish_equations(*wish, m),
    }


def _cases(scale: float):
    from orrunfx.core import native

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
    parts = [g.normal(size=(n1, 3)) for _ in range(4)]
    ip = [g.integers(0, 1000, n1) for _ in range(4)]
    a, b = g.integers(0, n1, 6 * n1), g.integers(0, n1, 6 * n1)
    k = max(int(152_588 * scale), 8)  # the doc's 10B-point table
    err = np.cumsum(g.random((22, k)) * 0.05, axis=0)
    err[0] = 0.0
    nodes = np.maximum(65536 >> np.minimum(np.arange(22), 16), 1)[:, None].repeat(k, 1).astype(np.int64)
    side = int(np.ceil(k ** (1 / 3)))
    blo = np.stack(np.unravel_index(np.arange(k), (side, side, side)), 1).astype(np.float64) * 10.0
    eye = (side * 5.0,) * 3
    mesh = _mesh_args(int(2_000_000 * scale))
    perm = g.permutation(owner)
    return {
        **_skin_cases(scale),
        "transform_points": lambda: native.transform_points(p, m, (1, 2, 3), (0, 0, 1)),
        "unit_rows": lambda: native.unit_rows(p.copy()),
        "any_out_of_range": lambda: native.any_out_of_range(verts, n1),
        "segment_first": lambda: native.segment_first(owner, n1),
        "segment_reduce sum": lambda: native.segment_reduce(vals, owner, n1, "sum"),
        "segment_reduce min (shuffled)": lambda: native.segment_reduce(vals, perm, n1, "min"),
        "segment_reduce_into sum": lambda: native.segment_reduce_into(np.zeros((n1, 3)), vals, owner, "sum"),
        "chunk_bounds (4M)": lambda: native.chunk_bounds(p4, 64),
        "morton_order (4M)": lambda: native.morton_order(p4, lo, hi),
        "morton_codes (4M)": lambda: native.morton_codes(p4, lo, hi),
        "lod_cluster (4M)": lambda: native.lod_cluster(p4[order], rad, first),
        "concat_bytes (4 x 1M x 3)": lambda: native.concat(parts),
        "concat_offset_i64 (4 x 1M)": lambda: native.concat_offset(ip, [0, 1, 2, 3]),
        "unique_pairs (6M)": lambda: native.unique_pairs(a, b),
        "lod_select (152K chunks, budget 200K)": lambda: native.lod_select(err, nodes, blo, blo + 10.0, eye, 1000.0,
                                                                             1.0, 200_000),
        "mesh_levels (2M triangles)": lambda: native.mesh_levels(*mesh),
        **_brick_cases(scale),
        **_solid_cases(scale),
    }


def _brick_cases(scale: float) -> dict:
    """The unified field's brick kernels (set up on first use: the hard reference object, 1M tile samples)."""
    from functools import cache

    from orrunfx.unified import blocks as BC
    from orrunfx.unified import bricks as B
    from orrunfx.unified import colour as C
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

    def edges():
        m, _cell, prog, st = hard()
        return B.find_edges(st, S.distance(m, prog), B.EDGE_ANGLE, program=prog)

    @cache
    def samples():
        g = np.random.default_rng(1)
        n, r, t = max(int(1_000_000 * scale), 64), 8, max(int(20_000 * scale), 1)
        idx, w = Q._bilerp(g.uniform(0, r, n), g.uniform(0, r, n), r)
        idx = idx + (g.integers(0, t, n) * r * r).astype(np.int32)[:, None]
        return idx, w, g.uniform(0, 255, (n, 3)).astype(np.float32), np.full((t * r * r, 3), 128, np.float32), r * r

    spacing = 1.0 / (1_000_000 * scale) ** 0.5  # grid points across the unit sheet

    @cache
    def grid_part():  # a wavy sheet whose even grid has about 1M points
        side = 200
        u, v = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side))
        pts = np.stack([u.ravel(), v.ravel(), 0.05 * np.sin(9 * u.ravel())], 1)
        i = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)[None, :]).ravel()
        tris = np.concatenate([np.stack([i, i + 1, i + side + 1], 1), np.stack([i, i + side + 1, i + side], 1)])
        tex = np.random.default_rng(2).integers(0, 256, (512, 512, 3), np.uint8)
        return C.Part(pts, tris, np.stack([u.ravel(), v.ravel()], 1).astype(np.float32), tex)


    @cache
    def fit_samples():
        p, d, c = Q.raster([grid_part()], spacing, np.full(3, -0.1))
        return p, d.astype(np.int64), c

    @cache
    def holes():
        g = np.random.default_rng(3)
        t = max(int(16_000 * scale), 4)
        return g.uniform(0, 255, (t, 8, 8, 3)).astype(np.float32), g.random((t, 8, 8)) < 0.15

    @cache
    def blocks():
        n = max(int(1_000_000 * scale) // 16, 16)
        return np.random.default_rng(4).uniform(0, 255, (n, 16, 3)).astype(np.float32)

    @cache
    def bc7_data():
        return BC.bc7_encode(blocks())

    @cache
    def bc4_data():
        return BC.bc4_encode(blocks()[..., 0])

    @cache
    def finds():
        L = hard()[3].levels[0]
        g = np.random.default_rng(5)
        return L.coord.astype(np.int64)[g.integers(0, len(L.coord), max(int(1_000_000 * scale), 64))] + \
            g.integers(-1, 2, (max(int(1_000_000 * scale), 64), 3))

    def dabs():  # a 16-dab sculpt stroke across the object, each dab a new generation
        from orrunfx.unified import gen as GN

        st = hard()[3]
        g = GN.new_gen(st)
        lo, hi = st.bounds()
        for t in np.linspace(0.2, 0.8, 16):
            c = lo + (hi - lo) * np.array([t, 0.5, 1.0])
            g, _ = g.edit({"kind": "sphere", "centre": tuple(c), "radius": 8 * st.cell}, "offset", 0.0, st.cell)
        return g

    return {
        "brick_gen + 16 sculpt dabs (hard object, 256 cells)": dabs,
        "brick_build (hard object, 256 cells)": lambda: B.BrickStore.from_field(hard()[0], hard()[1], edges=None),
        "brick_edges (hard object, 256 cells)": edges,
        "tile_lsq (1M samples, 30 steps)": lambda: Q.lsq(*samples()[:4], 30, 0.02, samples()[4]),
        "tile_raster (1M grid points)": lambda: Q.raster([grid_part()], spacing, np.zeros(3), where=True),
        "tile_fit_prep (1M samples, 8x8 tiles)": lambda: Q.Tiles(0.05, 8).fit(*fit_samples(), iters=0),
        "tile_dilate (16k 8x8 tiles, 85% empty)": lambda: C._dilate(*holes()),
        "bc7_encode (1M texels)": lambda: BC.bc7_encode(blocks()),
        "bc4_encode (1M texels)": lambda: BC.bc4_encode(blocks()[..., 0]),
        "bc7_decode (1M texels)": lambda: BC.bc7_decode(bc7_data()),
        "bc4_decode (1M texels)": lambda: BC.bc4_decode(bc4_data()),
        "brick_rows (1M finds, hard object, 256 cells)": lambda: hard()[3].levels[0].find(finds()),
    }


def _solid_cases(scale: float) -> dict:
    """Closed-mesh fills and retopology's sweeps, on a lumpy ball of 40k triangles (scaled)."""
    from orrunfx.audio.modal import tetmesh
    from orrunfx.destruction import fracture
    from orrunfx.unified import quadmesh as QM

    g = np.random.default_rng(0)
    n = max(int(100 * scale**0.5), 4)
    m = 2 * n
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1)[1:-1], np.arange(m) * np.pi / n, indexing="ij")
    r = 1.0 + 0.2 * np.sin(3 * ph) * np.sin(th)
    v = np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)], -1).reshape(-1, 3)
    a = (np.arange(n - 2)[:, None] * m + np.arange(m)).ravel()
    b = (np.arange(n - 2)[:, None] * m + (np.arange(m) + 1) % m).ravel()
    j, k, last = np.arange(m), (np.arange(m) + 1) % m, len(v)
    f = np.concatenate([np.stack([a, a + m, b], 1), np.stack([b, a + m, b + m], 1),
                        np.stack([np.full(m, last), j, k], 1), np.stack([np.full(m, last + 1), last - m + k, last - m + j], 1)])
    v = np.concatenate([v, [[0, 0, 1.0], [0, 0, -1.0]]])
    pts = g.uniform(-1.3, 1.3, (max(int(500 * scale), 4), 3))
    grid = np.full(3, max(int(40 * scale ** (1 / 3)), 2))
    lo = v.min(0)
    h = (v.max(0) - lo) / grid
    # a level for the sweeps: the ball's vertices and edges as they are, no creases
    E = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    N, off = v / np.linalg.norm(v, axis=1, keepdims=True), np.zeros(len(v), bool)
    lv = QM.Level(v, N, np.ones(len(v)), E, np.ones(len(E)), off, off, np.zeros_like(v), np.arange(len(v)), 0.03)
    graph = QM._Graph(lv)
    Q = QM._unit(QM._tangent(g.normal(size=v.shape), N))
    S = np.full(len(v), 0.05)

    def sweeps():
        O = v.copy()
        QM._pos_sweeps(lv, graph, Q, O, S, 10)
        return O

    from orrunfx.paint.fills import _triplanar
    from orrunfx.rocks import noise

    rock = np.random.default_rng(1).uniform(-20, 20, (1_000_000, 3)).astype(np.float32)
    waves = [(2.0**k, 3.0 * k, 0.6**k, k, 0.5**k, k + 9) for k in range(4)]

    from orrunfx.look import ground as laid
    from orrunfx.terrain import cliffs, phasor
    from orrunfx.terrain.core import Terrain

    ground = Terrain({"seed": 2, "size": 64, "cell": 4.0}, {"steps": 1, "years": 1.0, "uplift": 0.0, "base_relief": 0.0, "talus": 80.0}).with_feature(
        {"kind": "spline", "spline": "ridge", "points": "20 -200; 20 200", "width": 20.0, "soft": 30.0, "height": 60.0})  # a wall through the middle
    cl = cliffs.Cliffs(ground, {"kind": "cliffs", "rock": "sandstone", "block": 4.0, "slope": 32.0})
    skin = cl.skin((-20.0, -20.0, 20.0, 20.0))
    near = np.random.default_rng(2).uniform((-20, -20, -5), (20, 20, 5), (max(int(200_000 * scale), 50), 3))
    near[:, 2] += ground.height(near[:, 0], near[:, 1])
    far = skin.near(near)[0]

    def cliff():
        return cl.carve(near, far, np.ones(len(near)), skin, 0.25)

    rx, ry = np.random.default_rng(3).uniform(-3000, 3000, (2, max(int(1_000_000 * scale), 50)))
    tex = np.random.default_rng(0).random((2048, 2048, 4))
    levels = [tex[: 2048 >> k, : 2048 >> k, :1].astype(np.float32) for k in (0, 1)]
    at = np.linspace(0.0, 1.0, 1000)
    places = np.stack([np.repeat(at, 1000), np.tile(at, 1000), np.zeros(1_000_000)], 1)
    mix = np.tile([0.1, 0.2, 0.7], (1_000_000, 1))
    from orrunfx.core import native
    from orrunfx.terrain import fmath as land_maths
    from orrunfx.terrain import noise as land

    from orrunfx.app import soft_field
    from orrunfx.app.viewport import OrbitCamera

    dots = np.random.default_rng(5).normal(size=(max(int(60_000 * scale), 50), 3))
    dots /= 2.0 * np.linalg.norm(dots, axis=1)[:, None]
    eye = OrbitCamera()
    eye.frame(np.full(3, -0.5), np.full(3, 0.5))

    side = max(int(1024 * scale**0.5), 16)
    lx, ly = np.meshgrid(np.arange(side) * 10.0, np.arange(side) * 10.0)
    hills, one = 500.0 * land.fbm(lx, ly, 1, 3000.0), np.ones((side, side))
    block = bytes(np.repeat(np.random.default_rng(4).integers(0, 9, 1 << 20, np.uint8), 4))[: 128 * 128 * 4]
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "core"))
    from native_cases import lzw

    strip = lzw(block)

    def wear():
        e = native.core("Erosion").Erosion(hills, 10.0, one * 1e-3, one, one, np.zeros(hills.shape, bool), one * 0.0, 1)
        e.run(5, 1e4, 1e-5, 0.45, 0.6, 0.01, 32.0, 60.0, 0.2, -1e30)
        return e.result()

    k = max(int(316 * scale**0.5), 4)
    hx, hy = (a.ravel() for a in np.meshgrid(np.linspace(0, 100, k), np.linspace(0, 100, k), indexing="ij"))
    at = (np.arange(k - 1)[:, None] * k + np.arange(k - 1)).ravel()[:, None]
    hilly = (np.stack([hx, hy, 3 * np.sin(hx * 0.3) * np.cos(hy * 0.2)], 1), np.concatenate([at + [0, k, k + 1], at + [0, k + 1, 1]]), np.zeros(2 * len(at), np.int64))

    return {
        "land_noise (1M points, 6 octaves)": lambda: land.fbm(rx, ry, 1, 300.0),
        "land_layers (1M points, 4 smooth and 5 straight grids)": lambda: land_maths.layers([hills] * 9, [True] * 4 + [False] * 5, rx / 10, ry / 10),
        "tiff_lzw (a 128 px tile of heights)": lambda: native.core("tiff_lzw").tiff_lzw(strip, len(block)),
        "Erosion (1M cells, 5 steps)": wear,
        "winding_inside (500 points, 40k triangles)": lambda: fracture.winding_inside(pts, v, f),
        "simplify (200k triangles to 50k, 12k, 3k)": lambda: native.simplify(*hilly, [50_000, 12_500, 3_125]),
        "voxel_fill (40^3 cells, 40k triangles)": lambda: tetmesh.inside_cells(v, f, lo, h, grid),
        "quad_positions (20k vertices, 10 sweeps)": sweeps,
        "rock_waves (1M points, 4 octaves)": lambda: noise._waves(rock, waves),
        "ground_heights (1M points, 2048 and 1024 px levels)": lambda: laid._laid(*levels, 0.4, rx / 5, ry / 5, 3),
        "splat_cells (60k cells, 1280 x 720)": lambda: soft_field.splat(eye, dots, 2.0 * dots, np.abs(dots), 0.03, 1280, 720),
        "phasor_sums (1M points)": lambda: phasor._sums(rx, ry, 0.6, 0.8, 0.1, 120.0, 1, 7000),
        "cliff_cut (200k points near a wall)": cliff,
        "triplanar_read (1M texels, a 2048 px image)": lambda: _triplanar(tex, places, mix),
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


def _measure(names: list[str], scale: float, repeat: int) -> dict:
    cases = _cases(scale)
    return {name: _best(cases[name], repeat) for name in names}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-k", default="", help="only kernels whose name contains this")
    ap.add_argument("--scale", type=float, default=1.0, help="size factor (1 = the doc's 1M / 4M elements)")
    ap.add_argument("--repeat", type=int, default=5, help="best of this many runs")
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    from orrunfx.core import native

    if not native.available():
        print("orrunfx_core is not installed: maturin develop --release -m native/orrunfx-core/Cargo.toml")
        return 2
    names = [n for n in _cases(min(args.scale, 1e-3)) if args.k in n]
    if args.json:  # the single-thread child
        print(json.dumps(_measure(names, args.scale, args.repeat)))
        return 0
    res = _measure(names, args.scale, args.repeat)
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    child = subprocess.run([sys.executable, __file__, "--json", "-k", args.k, "--scale", str(args.scale),
                            "--repeat", str(args.repeat)], env=env, capture_output=True, text=True, check=True)
    one = json.loads(child.stdout.strip().splitlines()[-1])

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    print(f"orrunfx_core {native.version()} | {platform.platform()} | {platform.processor() or platform.machine()} | "
          f"{os.cpu_count()} CPUs | load {load:.2f} | Python {platform.python_version()} | numpy {np.__version__} | "
          f"scale {args.scale:g}, best of {args.repeat}\n")
    print("| Kernel | Rust | Rust, 1 thread |\n| --- | ---: | ---: |")
    for name, s in res.items():
        print(f"| `{name}` | {s * 1e3:.1f} ms | {one[name] * 1e3:.1f} ms |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
