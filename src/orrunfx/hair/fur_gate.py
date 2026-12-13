# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase H8 gate: fur at film density made from guides each frame (docs/HAIR.md, "H8").

    python -m orrunfx.hair.fur_gate                    # 2M fibres on CUDA, 200k on a CPU
    python -m orrunfx.hair.fur_gate --fibres 500000 --json out.json

On the four-legged creature of the H1 gate:

* look: fur made from 2,000 guides at the roots of 20,000 fully grown fibres (H5's look: every fibre grown
  through the groom field) points the same way and covers the same area, and stays out of the body;
* rigid: moving the skin and the guides rigidly moves the fur exactly with them;
* level of detail: far away fewer fibres are made, the coat covers the same area, the fibres kept far away
  are kept close up too, and a fibre budget holds;
* scale: ``--fibres`` render fibres from 20,000 guides: time per frame (median of 5 moving frames) and
  memory (GPU: everything the maker keeps on the device; CPU: binding + peak while making).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc

import numpy as np

from .field import GroomField, SdfSurface, _unit
from .fur import Camera, FurMaker, FurParams, bind_fur
from .gate import creature_mesh, creature_sdf
from .grow import grow, scatter_roots
from .kinds import kind

LIMITS = {
    "look_deg": 6.0,  # mean angle between a made fibre and the fully grown one at the same root
    "look_p95_deg": 25.0,
    "coverage_err": 0.05,  # |made / grown - 1| of summed fibre area (length x width)
    "inside_mm": -0.5,
    "rigid_mm": 0.01,
    "lod_coverage_err": 0.12,  # covered area far away vs all fibres
    "budget_over": 0.05,  # made may pass the budget by this share (rank is a hash)
    "gpu_ms_2m": 50.0,  # per frame, 2M fibres (scaled)
    "gpu_mb_2m": 2048.0,
    "cpu_s_per_m": 6.0,  # numpy: seconds per million fibres
    "cpu_mb_per_m": 1024.0,
}


def _area(pts: np.ndarray, wid: np.ndarray) -> float:
    seg = np.linalg.norm(np.diff(pts.astype(np.float64), axis=1), axis=2)
    return float((seg * (wid[:, 1:] + wid[:, :-1])).sum())


def run(fibres: int | None = None, guides_n: int = 20_000, seed: int = 0, voxel: float = 0.015,
        device: str | None = None) -> dict:
    from .fur import _device

    dev = _device(device)
    on_gpu = dev is not None and dev.startswith("cuda")
    fibres = fibres or (2_000_000 if on_gpu else 200_000)
    res: dict = {"device": dev or "numpy", "fibres": fibres, "guides": guides_n}
    V, F = creature_mesh(voxel)
    fur = kind("fur")
    field = GroomField(SdfSurface(creature_sdf), flow=(0.0, -1.0, -0.3), flow2=(0.0, 0.0, -1.0))

    # look: made from 2,000 guides vs grown at every root
    ref_roots = scatter_roots(V, F, 20_000, seed=seed + 5)
    ref = grow(ref_roots, field, fur, length_jitter=0.0, seed=seed)
    few = grow(scatter_roots(V, F, 2000, seed=seed + 1), field, fur, length_jitter=0.0, seed=seed)
    b = bind_fur(V, F, few, roots=ref_roots, length_jitter=0.0)
    mk = FurMaker(b, F, FurParams(clump=0.0), device=dev)
    fr = mk.make(V, few.grid())
    R = ref.grid().astype(np.float64)
    a, r = _unit(fr.points[:, -1] - fr.points[:, 0]), _unit(R[:, -1] - R[:, 0])
    ang = np.degrees(np.arccos(np.clip(np.sum(a * r, 1), -1, 1)))
    res["look_deg"], res["look_p95_deg"] = float(ang.mean()), float(np.percentile(ang, 95))
    rw = ref.width.reshape(R.shape[:2])
    res["coverage_err"] = abs(_area(fr.points, fr.width) / _area(R, rw) - 1.0)
    res["inside_mm"] = float(creature_sdf(fr.points[:, 1:].reshape(-1, 3).astype(np.float64)).min() * 1000)

    # rigid motion
    th = 0.7
    Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    tr = np.array([0.3, -0.2, 0.1])
    fr2 = mk.make(V @ Rm.T + tr, few.grid().astype(np.float64) @ Rm.T + tr)
    res["rigid_mm"] = float(np.abs(fr2.points - (fr.points.astype(np.float64) @ Rm.T + tr)).max() * 1000)

    # level of detail
    lod = FurMaker(b, F, FurParams(clump=0.3), device=dev)
    full = lod.make(V, few.grid())
    total = _area(full.points, full.width)
    near = lod.make(V, few.grid(), Camera(eye=(0.0, 4.0, 1.0), focal_px=1500.0))
    far = lod.make(V, few.grid(), Camera(eye=(0.0, 40.0, 1.0), focal_px=1500.0))
    res["lod_near_kept"] = len(near) / len(full)
    res["lod_far_kept"] = len(far) / len(full)
    res["lod_coverage_err"] = abs(_area(far.points, far.width) / total - 1.0)
    res["lod_nested"] = bool(np.all(np.isin(far.fibre, near.fibre)))
    bud = lod.make(V, few.grid(), Camera(eye=(0.0, 4.0, 1.0), focal_px=1500.0, budget=2000))
    res["budget_over"] = max(0.0, len(bud) / 2000 - 1.0)
    vp = np.eye(4)
    vp[3] = [0.0, 0.0, 0.0, 1.0]
    vp[0, 0] = vp[1, 1] = 1.0 / 0.4  # an orthographic window 0.8 m wide around the origin, looking down z
    half = lod.make(V, few.grid(), Camera(eye=(0.0, 0.0, 10.0), focal_px=1e9, view_proj=vp, margin=0.0))
    res["frustum_kept"] = len(half) / len(full)

    # scale
    guides = grow(scatter_roots(V, F, guides_n, seed=seed + 2), field, fur, seed=seed)
    t0 = time.perf_counter()
    big = bind_fur(V, F, guides, count=fibres, seed=seed + 3)
    res["bind_s"] = time.perf_counter() - t0
    res["binding_bytes_per_fibre"] = big.nbytes / len(big)
    maker = FurMaker(big, F, FurParams(clump=0.3, frizz=0.0005), device=dev)
    g0 = guides.grid().astype(np.float64)
    times = []
    if not on_gpu:
        tracemalloc.start()
    for i in range(6):
        sway = 0.002 * np.sin(i) * np.linspace(0, 1, g0.shape[1])[None, :, None]
        gp = g0 + sway * np.array([1.0, 0.0, 0.0])
        if on_gpu:
            import warp as wp

            wp.synchronize()
            t0 = time.perf_counter()
            maker.make_device(V, gp)
            wp.synchronize()
        else:
            t0 = time.perf_counter()
            maker.make(V, gp)
        if i:  # the first frame compiles and uploads
            times.append(time.perf_counter() - t0)
    res["frame_s"] = float(np.median(times))
    if on_gpu:
        res["device_mb"] = maker.device_bytes / 1e6
    else:
        res["device_mb"] = (tracemalloc.get_traced_memory()[1] + big.nbytes) / 1e6
        tracemalloc.stop()
    res["made"] = maker.last_stats.get("made", fibres) if not on_gpu else fibres

    m = fibres / 1e6
    checks = {
        "look_deg": res["look_deg"] <= LIMITS["look_deg"],
        "look_p95_deg": res["look_p95_deg"] <= LIMITS["look_p95_deg"],
        "coverage_err": res["coverage_err"] <= LIMITS["coverage_err"],
        "inside_mm": res["inside_mm"] >= LIMITS["inside_mm"],
        "rigid_mm": res["rigid_mm"] <= LIMITS["rigid_mm"],
        "lod_kept": res["lod_far_kept"] < res["lod_near_kept"] <= 1.0 and res["lod_far_kept"] < 0.5,
        "lod_coverage_err": res["lod_coverage_err"] <= LIMITS["lod_coverage_err"],
        "lod_nested": res["lod_nested"],
        "budget_over": res["budget_over"] <= LIMITS["budget_over"],
        "frustum": 0.0 < res["frustum_kept"] < 0.9,
    }
    if on_gpu:
        checks["frame"] = res["frame_s"] * 1000 <= LIMITS["gpu_ms_2m"] * m / 2
        checks["memory"] = res["device_mb"] <= LIMITS["gpu_mb_2m"] * m / 2
    else:
        checks["frame"] = res["frame_s"] <= LIMITS["cpu_s_per_m"] * m
        checks["memory"] = res["device_mb"] <= max(LIMITS["cpu_mb_per_m"] * m, 128.0)  # chunk workspace is fixed
    res["checks"] = checks
    res["passed"] = bool(all(checks.values()))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fibres", type=int, default=None)
    ap.add_argument("--guides", type=int, default=20_000)
    ap.add_argument("--device", default=None, help="numpy, cpu or cuda (default: CUDA if present, else numpy)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = run(a.fibres, a.guides, device=a.device)
    for k, v in res.items():
        if k != "checks":
            print(f"{k:>24}: {v:.4g}" if isinstance(v, float) else f"{k:>24}: {v}")
    for k, ok in res["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
