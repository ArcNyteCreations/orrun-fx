"""S2 bench: what splitting splats into chunks (one BVH each under a top-level BVH) costs per frame, and what it
saves when the streamed set changes. A Z-ordered surfel terrain under a lamp, rendered 1 spp at 1080p:

- frame ms with one chunk (no top level), and with the set cut into 64 and 1024 chunks;
- a full rebuild of the one-tree BVH (what a camera move would cost without chunks) against ``swap_chunks``
  replacing 1% of 1024 chunks (rows rewritten, their BVHs rebuilt, top level rebuilt).
"""

from __future__ import annotations

import copy
import time

import numpy as np
import warp as wp

from ..render import Renderer
from ..scene import Camera, Gaussians, Scene


def terrain(n: int, width: int = 1920, height: int = 1080) -> Scene:
    side = int(np.sqrt(n))
    xs, ys = np.meshgrid(np.linspace(-10, 10, side), np.linspace(-10, 10, side))
    x, y = xs.ravel(), ys.ravel()
    pos = np.stack([x, y, 0.3 * np.sin(x) * np.cos(1.3 * y)], 1)
    m = len(pos)
    q = ((pos - pos.min(0)) / np.ptp(pos, 0).clip(1e-9) * 1023).astype(np.int64)
    code = np.zeros(m, np.int64)
    for b in range(10):
        for a in range(3):
            code |= ((q[:, a] >> b) & 1) << (3 * b + a)
    o = np.argsort(code)
    sc = np.full((m, 3), 20.0 / side * 0.7)
    sc[:, 2] = 0.0
    g = Gaussians(pos[o], sc, np.tile([1.0, 0, 0, 0], (m, 1)), np.full(m, 0.95), np.full((m, 3), 0.6))
    s = Scene(camera=Camera(position=(0, -14, 6), target=(0, 0, 0), fov_deg=50, width=width, height=height),
              environment=(0.3, 0.3, 0.35), max_bounces=2)
    s.add_mesh("lamp", np.array([[-3, -3, 9], [3, -3, 9], [3, 3, 9], [-3, 3, 9.0]]), np.array([[0, 1, 2], [0, 2, 3]]),
               s.add_material((0, 0, 0), emission=(4, 4, 4)))
    s.add_gaussians(g)
    return s


def _frame_ms(r: Renderer, frames: int) -> float:
    r.render(1, seed=0)
    wp.synchronize_device(r.device)
    t = time.perf_counter()
    for f in range(frames):
        r.render(1, seed=f + 1, chunk=1, _image=False)
    wp.synchronize_device(r.device)
    return (time.perf_counter() - t) / frames * 1000.0


def chunk_bench(n: int = 4_000_000, frames: int = 20, device: str | None = None, width: int = 1920,
                height: int = 1080) -> dict:
    base = terrain(n, width, height)
    m = len(base.gaussians)
    rows = []
    for k in (1, 64, 1024):
        s = copy.deepcopy(base)
        if k > 1:
            s.gaussians.chunks = np.diff(np.linspace(0, m, k + 1).astype(np.int64))
        t = time.perf_counter()
        r = Renderer(s, device=device, splat_capacity=m)
        wp.synchronize_device(r.device)
        build = time.perf_counter() - t
        rows.append({"chunks": k, "frame_ms": _frame_ms(r, frames), "upload_build_s": build})
        if k == 1:
            _r, _n, bvh = next(iter(r._chunks.values()))
            t = time.perf_counter()
            bvh.rebuild()
            wp.synchronize_device(r.device)
            full_rebuild_ms = (time.perf_counter() - t) * 1000.0
        if k == 1024:
            g = s.gaussians
            hs = sorted(r.chunks)[: k // 100]
            parts = []
            for h in hs:
                a, c = r.chunks[h]
                p = copy.copy(g)
                for f in ("positions", "scales", "rotations", "opacities", "albedos", "subsurface",
                          "subsurface_radius", "object_index", "material", "shell"):
                    setattr(p, f, getattr(g, f)[a:a + c])
                p.chunks, p.skin, p.hair = None, None, None
                parts.append(p)
            t = time.perf_counter()
            r.swap_chunks(remove=hs, add=parts)
            wp.synchronize_device(r.device)
            swap_ms = (time.perf_counter() - t) * 1000.0
        del r
    return {"splats": m, "width": width, "height": height, "rows": rows, "full_rebuild_ms": full_rebuild_ms,
            "swap_1pct_ms": swap_ms}


def report_md(b: dict) -> str:
    lines = [f"Chunks (S2): {b['splats']:,} surfels, {b['width']}x{b['height']} 1 spp, 2 bounces:", "",
             "| Chunks | Frame ms | Upload + build s |", "| --- | --- | --- |"]
    for r in b["rows"]:
        lines.append(f"| {r['chunks']} | {r['frame_ms']:.1f} | {r['upload_build_s']:.2f} |")
    lines += ["", (f"Full one-tree BVH rebuild {b['full_rebuild_ms']:.1f} ms; swap 1% of 1024 chunks "
                   f"{b['swap_1pct_ms']:.1f} ms.")]
    return "\n".join(lines)
