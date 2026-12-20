"""Film v2 acceptance 2 (docs/plans/film-v2.md): no film dispatch over 0.5 s of GPU time on the grown body at 1024 px,
and two film views of it in one process (the render that lost the device in run 50573777962) complete.

Run by slang-render.yml (cmd=this file, target=obelisk gpu=4090, or target=moonhome for the 4080). Prints TDR <json>
lines: per view the longest submission (FilmRenderer.slice_max_s, wall time a submission had the GPU alone), the
number of submissions and samples per second.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("V2_RES", "1024")

import film_v2_gate as G  # noqa: E402

LIMIT_S = 0.5


def main() -> int:
    from orrunrender.scene import Camera  # noqa: PLC0415
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    G.install()
    spp = int(os.environ.get("V2_TDR_SPP", "64"))
    ok = True
    sc = G.make_scene("body")
    views = {"front": sc.camera}
    c = sc.camera
    dx, dy = c.position[0] - c.target[0], c.position[1] - c.target[1]  # the front view turned 90 degrees about z
    views["side"] = Camera(position=(c.target[0] - dy, c.target[1] + dx, c.position[2]),
                           target=c.target, fov_deg=c.fov_deg, width=c.width, height=c.height)
    for name, cam in views.items():
        sc.camera = cam
        with FilmRenderer(sc) as r:
            t0 = time.perf_counter()
            img = r.render(spp, seed=1)
            dt = time.perf_counter() - t0
            row = {"view": name, "res": G.RES, "spp": spp, "slice_max_s": round(r.slice_max_s, 4),
                   "submissions": len(r.slice_log), "slice_s": r.slice_s, "spp_per_s": round(spp / dt, 2),
                   "finite": bool((img == img).all()), "mean": float(img.mean())}
        row["pass"] = row["slice_max_s"] <= LIMIT_S and row["finite"]
        ok = ok and row["pass"]
        print("TDR " + json.dumps(row), flush=True)
    print("TDR " + json.dumps({"pass": ok}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
