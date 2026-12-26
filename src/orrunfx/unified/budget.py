# SPDX-License-Identifier: GPL-3.0-or-later
"""U1's budget check: real brick stores of U0's reference objects, measured against U0's targets
(docs/UNIFIED_FIELD.md "U1: the brick store").

Builds the ``hard`` or ``smooth`` reference object (``baseline.reference_field``) as a ``bricks.BrickStore`` at
U0's cell (longest side / resolution), bakes three surface tile channels onto it (colour BC7, ORM BC7, normal
BC5) from an even grid of surface points with smooth procedural values, saves it and records:

* bytes per level-0 brick in memory, by array, and on disk with every level (the targets: 1.5 KB and 3.5 KB);
* the same with material tiles twice as fine as the shape (``--fine``);
* seconds to build, and microseconds per point to read the distance and a tile channel (numpy, this machine);
* a forest: the object placed many times by instance (bytes per instance against copies).

The tile contents don't change the fixed-size codecs' bytes; quality per map is measured on real props by
``materials.py``. ``python -m orrunfx.unified.budget --object hard --resolution 512``. Nothing in the app uses it.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import bricks as B
from .baseline import OBJECTS, reference_field

TARGET_MEMORY = 1536
TARGET_DISK = 3584


def surface_samples(model, store: B.BrickStore, spacing: float):
    """An even grid of surface points (world), their facings and normals, from the field's mesh."""
    return samples_on(surface_mesh(model, store), store, spacing)


def surface_mesh(model, store: B.BrickStore) -> tuple:
    """The field's mesh at the store's cell (points, triangles): what ``samples_on`` lays its points on."""
    from ..fields.mesh import mesh_field, split_quads

    lo, hi = model.bounds()
    res = int(round(float((np.asarray(hi) - np.asarray(lo)).max()) / store.cell))
    V, Q, _cell, N = mesh_field(model.distance, model.gradient, lo, hi, res, lipschitz=model.lipschitz(),
                                normals=True)
    return V, split_quads(Q, V, normals=N)


def samples_on(mesh: tuple, store: B.BrickStore, spacing: float):
    from .colour import Part
    from .colour_quality import raster

    V, T = mesh
    part = Part(V, T, np.zeros((len(V), 2)), np.zeros((4, 4, 3), np.uint8))
    P, D, _c = raster([part], spacing, store.origin)
    p = P.astype(np.float64) + store.origin
    return p, D.astype(np.int64) % B.DIRS


def procedural(p: np.ndarray, kind: str) -> np.ndarray:
    """Smooth test values (0..255) for a map kind at world points."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if kind == "colour":
        return np.stack([128 + 90 * np.sin(9 * x), 128 + 90 * np.cos(7 * y), 128 + 70 * np.sin(11 * z)], 1)
    if kind == "orm":
        return np.stack([230 + 20 * np.sin(5 * x), 120 + 80 * np.sin(13 * y + 3 * z), 40 + 30 * np.cos(6 * z)], 1)
    a, b = 0.3 * np.sin(17 * x + 5 * z), 0.3 * np.cos(15 * y)
    return np.stack([(a + 1) * 127.5, (b + 1) * 127.5, (np.sqrt(1 - a * a - b * b) + 1) * 127.5], 1)


def edge_error(model, st: B.BrickStore, count: int = 2_000_000, seed: int = 0) -> dict:
    """Distance error against the source near the surface (within a cell), in the sharp-edge cells with their
    planes and with trilinear alone, and outside them."""
    rng = np.random.default_rng(seed)
    L = st.levels[0]
    bi = rng.integers(0, len(L), count)
    p = st.origin + (L.coord[bi].astype(np.float64) * B.BRICK + rng.random((count, 3)) * B.BRICK) * st.cell
    want = np.asarray(model.distance(p), np.float64)
    p, want = p[np.abs(want) < st.cell], want[np.abs(want) < st.cell]
    got = st.sample_sdf(p)
    cells, planes = L.edge_cell, L.edge_planes
    L.edge_cell, L.edge_planes = np.zeros(0, np.uint32), np.zeros((0, B.EDGE_BYTES), np.uint8)
    try:
        tri = st.sample_sdf(p)
    finally:
        L.edge_cell, L.edge_planes = cells, planes
    g = np.floor((p - st.origin) / st.cell).astype(np.int64)
    loc = g & 7
    cid = L.find(g >> 3) * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]
    j = np.minimum(np.searchsorted(cells, cid), max(len(cells) - 1, 0))
    inside = (np.asarray(cells)[j] == cid) if len(cells) else np.zeros(len(p), bool)

    def stats(err):
        err = np.abs(err) / st.cell
        return {"mean": float(err.mean()), "p99": float(np.percentile(err, 99)), "max": float(err.max())} \
            if len(err) else {"mean": 0.0, "p99": 0.0, "max": 0.0}

    return {"angle_deg": st.edge_angle, "cells": int(len(cells)), "bytes_per_brick": float(cells.nbytes + planes.nbytes) / len(L),
            "points_in_edge_cells": int(inside.sum()), "planes": stats(got[inside] - want[inside]),
            "trilinear": stats(tri[inside] - want[inside]), "elsewhere": stats(got[~inside] - want[~inside]),
            # on the surface itself (within 0.05 cell): where the renderer's hits land
            "surface_planes": stats((got - want)[inside & (np.abs(want) < 0.05 * st.cell)]),
            "surface_trilinear": stats((tri - want)[inside & (np.abs(want) < 0.05 * st.cell)])}


def _per_brick(nbytes: dict, n: int) -> dict:
    return {k: v / n for k, v in nbytes.items()}


def measure(obj: str = "hard", resolution: int = 512, fine: bool = False, instances: int = 10_000, seed: int = 0,
            folder: str | Path | None = None, log=print) -> dict:
    model = reference_field(obj)
    lo, hi = (np.asarray(b, np.float64) for b in model.bounds())
    cell = float((hi - lo).max()) / resolution
    out: dict = {"object": obj, "resolution": resolution, "cell_m": cell, "machine": platform.platform(),
                 "cpus": __import__("os").cpu_count()}
    t0 = time.perf_counter()
    st = B.BrickStore.from_field(model, cell, name=obj)
    out["build_shape_s"] = time.perf_counter() - t0
    n0 = len(st.levels[0])
    out["level_bricks"] = [len(L) for L in st.levels]
    out["shape_memory_b_per_brick"] = _per_brick(st.nbytes(0), n0)
    log(f"{obj} {resolution}: {n0:,} bricks at level 0, levels {out['level_bricks']}, "
        f"shape {sum(out['shape_memory_b_per_brick'].values()):.0f} B a brick ({out['build_shape_s']:.1f} s)")
    out["edges"] = edge_error(model, st, seed=seed)
    e = out["edges"]
    log(f"  sharp edges: {e['cells']:,} edge cells ({e['bytes_per_brick']:.1f} B a brick); distance error in them "
        f"{e['planes']['mean']:.3f} cell mean, {e['planes']['p99']:.3f} p99 (trilinear alone {e['trilinear']['mean']:.3f}, "
        f"{e['trilinear']['p99']:.3f})")
    r = 16 if fine else 8  # 8: a tile texel is one cell; 16: half a cell (materials twice as fine as the shape)
    t0 = time.perf_counter()
    p, f = surface_samples(model, st, cell * 8 / r / 2)
    out["surface_samples"] = int(len(p))
    out["sample_s"] = time.perf_counter() - t0
    for name, codec, enc in (("colour", "bc7", "srgb"), ("orm", "bc7", "linear"), ("normal", "bc5", "normal")):
        t0 = time.perf_counter()
        info = st.bake_tiles(B.TileChannel(name, codec, r, enc), p, f, procedural(p, name))
        out[f"bake_{name}_s"] = time.perf_counter() - t0
        out[f"bake_{name}"] = info
    mem = st.nbytes(0)
    out["tile_r"] = r
    out["tiles_level0"] = st.levels[0].ntiles
    out["tiles_per_brick"] = st.levels[0].ntiles / n0
    out["memory_b_per_brick"] = _per_brick(mem, n0)
    out["memory_total_b_per_brick"] = sum(mem.values()) / n0
    # Windows can't delete files that are still memory-mapped: drop the reader's maps before the folder goes
    with tempfile.TemporaryDirectory(prefix="orrunfx-u1-", ignore_cleanup_errors=True) as tmp:
        dst = B.save(st, Path(folder or tmp) / f"{obj}-{resolution}")
        disk = B.folder_bytes(dst)
        files: dict[str, int] = {}
        for fp in dst.iterdir():
            if fp.is_file():
                kind = fp.name.split(".", 1)[1] if fp.name.startswith("L") else fp.name
                files[kind] = files.get(kind, 0) + fp.stat().st_size
        out["disk_b_per_brick"] = disk / n0
        out["disk_files_b_per_brick"] = _per_brick(files, n0)
        # reads (numpy reference reader): surface points
        rng = np.random.default_rng(seed)
        q = p[rng.choice(len(p), size=min(len(p), 200_000), replace=False)]
        nq = st.normal(q)
        st2 = B.open_store(dst)
        t0 = time.perf_counter()
        d = st2.sample_sdf(q)
        out["read_sdf_us"] = (time.perf_counter() - t0) / len(q) * 1e6
        t0 = time.perf_counter()
        c = st2.sample("colour", q, nq)
        out["read_colour_us"] = (time.perf_counter() - t0) / len(q) * 1e6
        out["surface_error_cells"] = {"mean": float(np.abs(d).mean() / cell), "p99": float(np.percentile(np.abs(d), 99) / cell)}
        want = procedural(q, "colour")
        out["colour_psnr_db"] = float(10 * np.log10(255**2 / np.mean((c - want) ** 2)))
        del st2
        gc.collect()
    out["memory_total_b"] = int(sum(mem.values()))
    out["disk_total_b"] = int(disk)
    u0 = Path(__file__).resolve().parents[3] / "docs" / "unified" / "u0" / f"{obj}-{resolution}.json"
    if u0.exists():  # U0 counted bricks the surface passes through by a looser rule: compare per the same object
        base = json.loads(u0.read_text())
        nb = base["bricks"]["bricks"]
        out["u0_bricks"] = nb
        out["memory_b_per_u0_brick"] = out["memory_total_b"] / nb
        out["disk_b_per_u0_brick"] = out["disk_total_b"] / nb
        out["memory_b_per_cm2"] = out["memory_total_b"] / base["area_cm2"]
    out["meets_memory_target"] = bool(out["memory_total_b_per_brick"] <= TARGET_MEMORY)
    out["meets_disk_target"] = bool(out["disk_b_per_brick"] <= TARGET_DISK)
    log(f"  tiles r={r}: {out['tiles_per_brick']:.2f} a brick; memory {out['memory_total_b_per_brick']:.0f} B a brick "
        f"(target {TARGET_MEMORY}), disk {out['disk_b_per_brick']:.0f} B a brick with {len(st.levels)} levels "
        f"(target {TARGET_DISK}); reads {out['read_sdf_us']:.1f} us distance, {out['read_colour_us']:.1f} us colour")
    if instances:
        forest = B.BrickStore(np.zeros(3), 1.0, dense_top=False, name="forest")
        side = int(np.ceil(np.sqrt(instances)))
        g = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2)[:instances]
        xf = np.zeros((instances, 3, 4))
        ang = rng.uniform(0, 2 * np.pi, instances)
        s = rng.uniform(0.7, 1.3, instances)
        xf[:, 0, 0], xf[:, 0, 1], xf[:, 1, 0], xf[:, 1, 1] = s * np.cos(ang), -s * np.sin(ang), s * np.sin(ang), s * np.cos(ang)
        xf[:, 2, 2] = s
        xf[:, :2, 3] = g * 2.0
        forest.instance(st, xf)
        refb = sum(st.nbytes().values())
        instb = forest.nbytes()["instances"]
        out["forest"] = {"instances": instances, "object_b": refb, "instance_b": instb / instances,
                         "total_b": refb + instb, "copies_b": refb * instances}
        log(f"  forest of {instances:,}: {(refb + instb) / 1e6:.1f} MB by instance against {refb * instances / 1e9:.1f} GB "
            f"as copies ({instb / instances:.0f} B an instance)")
    return out


def write_golden(folder: str | Path, resolution: int = 48, count: int = 4000, seed: int = 0,
                 points: np.ndarray | None = None) -> Path:
    """A small golden brick store for other readers (Orrastra Render's FR3): the hard object at ``resolution`` with
    sharp edges, colour (BC7), roughmetal (BC5), occlusion (BC4) and normal (BC5) tiles, a smooth subtract layer,
    and an assembly placing it twice (once rotated). Writes ``assembly/`` (the object is its ``refs/00``) and
    ``expected.npz``: query points near the surface and what this reader returns there (``distance_object``
    without layers, ``distance_layered``, ``distance_assembly``, each tile channel at the object's points with
    the field normal). ``points`` asks at these instead: a mesh that differs in its last digits on another processor
    can have one surface sample more or less, and then every random pick is a different one."""
    folder = Path(folder)
    model = reference_field("hard")
    lo, hi = (np.asarray(b, np.float64) for b in model.bounds())
    cell = float((hi - lo).max()) / resolution
    st = B.BrickStore.from_field(model, cell, name="hard-golden")
    p, f = surface_samples(model, st, cell / 2)
    v = procedural(p, "orm")
    for name, codec, enc, vals in (("colour", "bc7", "srgb", procedural(p, "colour")),
                                   ("roughmetal", "bc5", "linear", v[:, 1:3]), ("occlusion", "bc4", "linear", v[:, :1]),
                                   ("normal", "bc5", "normal", procedural(p, "normal"))):
        st.bake_tiles(B.TileChannel(name, codec, 8, enc, (255.0,) * 3 if name == "occlusion" else
                                    (128.0, 128.0, 255.0) if name == "normal" else (128.0,) * 3), p, f, vals)
    rng = np.random.default_rng(seed)
    q = points if points is not None else (p[rng.choice(len(p), count, replace=False)]
                                           + rng.normal(scale=0.5 * cell, size=(count, 3)))
    out = {"points": q, "distance_object": st.sample_sdf(q)}
    n = st.normal(q)
    out["normal_field"] = n
    for name in st.tile_channels:
        out[f"tile_{name}"] = st.sample(name, q, n)
    ctr = 0.5 * (lo + hi)
    st.edit(lambda x: np.linalg.norm(np.asarray(x) - ctr - [0, 0, hi[2] - ctr[2]], axis=1) - 0.25 * (hi - lo).max(),
            (ctr - 0.3 * (hi - lo).max(), ctr + 0.3 * (hi - lo).max() + [0, 0, hi[2] - ctr[2]]), "subtract",
            blend="smooth", radius=2 * cell, name="dent")
    out["distance_layered"] = st.sample_sdf(q)
    asm = B.BrickStore(np.zeros(3), cell, dense_top=False, name="assembly")
    c, s_ = np.cos(0.6), np.sin(0.6)
    xf = np.array([np.eye(3, 4), [[c, -s_, 0, 2.0 * (hi - lo).max()], [s_, c, 0, 0], [0, 0, 1, 0]]])
    asm.instance(st, xf)
    out["distance_assembly"] = asm.sample_sdf(q)
    B.save(asm, folder / "assembly")
    with open(folder / "expected.npz", "wb") as fh:
        np.savez_compressed(fh, allow_pickle=False, **{k: np.asarray(x) for k, x in out.items()})
    return folder


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.budget", description=__doc__.split("\n\n")[0])
    ap.add_argument("--object", choices=OBJECTS, default="hard")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--fine", action="store_true", help="material tiles twice as fine as the shape (r = 16)")
    ap.add_argument("--instances", type=int, default=10_000)
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--golden", help="write the small golden store for other readers to this folder instead")
    a = ap.parse_args(argv)
    if a.golden:
        print(write_golden(a.golden))
        return 0
    res = measure(a.object, a.resolution, a.fine, a.instances, log=lambda s: print(s, file=sys.stderr))
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
