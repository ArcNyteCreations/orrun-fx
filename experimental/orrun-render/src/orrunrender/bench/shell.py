"""FR9 bench: what posing through a shell map costs, on the posed finger (``scenes.posed_finger``).

Traces the same camera rays at the finger three ways: the rest store as a plain instance, the rest store through
its shell at the rest pose, and the shell bent at the joint. Reports rays per second for each, the cost of one pose
(``FieldUpload.set_shell``: maps, blended vertex maps, BVH refit), the shell's size, and renders the bent finger
(beauty PNG) for the look judges. On the 4090 the renderer-bench workflow runs it:

    python -m orrunrender.bench.shell --device cuda:0 --out bench-out
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from .. import field_gpu as G
from ..field import camera_rays
from ..scene import FieldInstance
from . import scenes as S


def _rate(up, o, d, device, repeat: int) -> float:
    G.trace_rays(up, o[:1024], d[:1024], device=device)  # compile and warm up
    wp.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(repeat):
        G.trace_rays(up, o, d, device=device)
    wp.synchronize_device(device)
    return repeat * len(o) / (time.perf_counter() - t0)


def run(device: str = "cuda:0", res: int = 1024, cell: float = 2.5e-4, angle: float = 50.0, repeat: int = 5,
        spp: int = 256, out: str | None = None, log=print) -> dict:
    sc, sh, v = S.posed_finger(width=res, height=res, angle=angle, cell=cell)
    bs = sc.fields[0].bricks
    cam = sc.camera
    o, d = camera_rays(np.asarray(cam.position), np.asarray(cam.target), res, cam.fov_deg)
    plain = G.FieldUpload([FieldInstance("plain", bs, np.eye(4)[:3])], device)
    sh_rest = type(sh)(sh.rest, sh.tris, sh.h_in, sh.h_out, sh.rest_normals, "rest")
    at_rest = G.FieldUpload([FieldInstance("rest", bs, np.eye(4)[:3], shell=sh_rest)], device)
    posed = G.FieldUpload([FieldInstance("posed", bs, np.eye(4)[:3], shell=sh)], device)
    out_d = {"device": str(device), "res": res, "cell_mm": cell * 1e3, "angle_deg": angle,
             "bricks": int(len(bs.levels[0])), "shell_vertices": int(len(sh.rest_shell)), "tets": int(len(sh.tets)),
             "shell_mb": posed.shell_bytes / 1e6}
    for name, up in (("plain", plain), ("shell_rest", at_rest), ("shell_bent", posed)):
        out_d[f"{name}_mrays_s"] = _rate(up, o, d, device, repeat) / 1e6
    t0 = time.perf_counter()
    for k in range(repeat):
        sh.pose(S.bend(v, angle * (1 + 0.01 * k), 0.012))
        posed.set_shell(0)
    wp.synchronize_device(device)
    out_d["pose_ms"] = (time.perf_counter() - t0) / repeat * 1e3
    out_d["shell_cost"] = out_d["plain_mrays_s"] / max(out_d["shell_bent_mrays_s"], 1e-9)
    for k, val in out_d.items():
        log(f"{k}: {val:.4g}" if isinstance(val, float) else f"{k}: {val}")
    if out:
        from ..render import Renderer

        p = Path(out)
        p.mkdir(parents=True, exist_ok=True)
        sh.pose(S.bend(v, angle, 0.012))
        img = Renderer(sc, device=device).render(spp, seed=1)
        rgb = (np.clip(img, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
        try:
            from PIL import Image

            Image.fromarray(rgb).save(p / "fr9_posed_finger.png")
        except ImportError:
            np.save(p / "fr9_posed_finger.npy", img)
        (p / "fr9_shell.json").write_text(json.dumps(out_d, indent=1))
    return out_d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--cell", type=float, default=2.5e-4)
    ap.add_argument("--angle", type=float, default=50.0)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.device, a.res, a.cell, a.angle, spp=a.spp, out=a.out)


if __name__ == "__main__":
    main()
