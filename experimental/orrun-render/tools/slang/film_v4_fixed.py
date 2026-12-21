"""Film v4 (docs/plans/film-v4.md): where one render() call's fixed cost goes (~29 ms a call on the 4090, 2026-12-21).

For each gate scene, after a warm-up: render(HI) from a clean start (reset()), timed in parts: the sliced dispatches
(each submission's GPU seconds and size from slice_log) and image() (read-back). Rows per variant of FilmRenderer
class attributes (FIXED_VARIANTS "attr=val;..."), so a fix is measured against the default in the same process.
Run by slang-render.yml (cmd=this file, target=obelisk gpu=4090). Prints FIXED <json> lines.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("V2_RES", "512")
os.environ.setdefault("V2_CYCLES", "0")

import film_v2_gate as G  # noqa: E402

HI = int(os.environ.get("FIXED_SPP", "64"))
REPS = int(os.environ.get("FIXED_REPS", "5"))


def one(scene, attrs: dict) -> dict:
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    r = type("Fixed", (FilmRenderer,), attrs)(scene)
    r.render(1, seed=9)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.0:  # clocks up
        r.render(16, seed=9)
    walls, imgs, logs, reads, convs = [], [], [], [], []
    for i in range(REPS):
        r.reset()
        r.__dict__.setdefault("slice_log", []).clear()  # made by the sliced path only (Windows)
        t0 = time.perf_counter()
        r.render(HI, seed=i, _image=False)
        t1 = time.perf_counter()
        r.image()
        t2 = time.perf_counter()
        raw = r.accum.to_numpy()  # the read-back alone
        t3 = time.perf_counter()
        _ = raw.view(np.float32).reshape(-1, 4)[:, :3].astype(np.float64)  # one strided float64 copy alone
        t4 = time.perf_counter()
        walls.append(t1 - t0)
        imgs.append(t2 - t1)
        reads.append(t3 - t2)
        convs.append(t4 - t3)
        logs.append([(m, round(1e3 * dt, 2)) for _, _, m, dt in r.slice_log])
    import slangpy as spy  # noqa: PLC0415

    tiny = r.dev.create_buffer(size=16, usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_source)
    tiny.to_numpy()
    tinys = []
    for _ in range(REPS):  # a 16-byte read-back: a size-independent cost is a wait, not the copy
        t0 = time.perf_counter()
        tiny.to_numpy()
        tinys.append(time.perf_counter() - t0)
    t0 = time.perf_counter()  # steady state: the same samples with the learnt slice kept (no reset between)
    r.render(HI, seed=99, _image=False)
    steady = time.perf_counter() - t0
    med = lambda x: round(1e3 * sorted(x)[len(x) // 2], 1)  # noqa: E731
    return {"render_ms": med(walls), "image_ms": med(imgs), "read_ms": med(reads), "conv_ms": med(convs), "tiny_read_ms": med(tinys),
            "steady_ms": round(1e3 * steady, 1), "slices_first": logs[0], "slices_last": logs[-1],
            "slice_s": r.slice_s}


def main() -> int:
    if not G.LOCAL:
        G.install()
    variants = [""] + [v for v in os.environ.get("FIXED_VARIANTS", "lean_image=0").split(";") if v]
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    for name in os.environ.get("V2_SCENES", "head,body").split(","):
        scene = G.make_scene(name)
        for spec in variants:
            attrs = {k: G._attr(getattr(FilmRenderer, k), v) for k, v in (kv.split("=") for kv in spec.split(","))} \
                if spec else {}
            row = {"scene": name, "spp": HI, "variant": spec or "default", **one(scene, attrs)}
            print("FIXED " + json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
