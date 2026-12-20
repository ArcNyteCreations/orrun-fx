"""Film v2 profile (docs/plans/film-v2.md): where film mode's time goes on the gate's head scene, by ablation.

Each row times one change of the scene or the renderer at 512 px (samples per second after a warm-up, and the state
steps per pixel sample from the wave statistics): the full scene, no subsurface (skin without the walk), one
bounce, no lamps' shadow rays (env light only), guiding off, and wave step budgets. Run by slang-render.yml
(cmd=this file, target=obelisk gpu=4090). Prints PROFILE <json> lines.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("V2_RES", "512")

import film_v2_gate as G  # noqa: E402


def timed(scene, spp: int = 64, **attrs) -> dict:
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    r = type("Profiled", (FilmRenderer,), dict(attrs))(scene)  # class attributes: some are read while compiling
    r.render(4, seed=9)
    t0 = time.perf_counter()
    r.render(spp, seed=1)
    dt = time.perf_counter() - t0
    n = float(scene.camera.width * scene.camera.height * spp)
    st = getattr(r, "wave_stats", None) or {}
    return {"spp_per_s": round(spp / dt, 2), "steps": {k: round(v / n, 3) for k, v in st.items()},
            "dispatches": getattr(r, "wave_dispatches", None), "rounds": getattr(r, "_wave_rounds", None),
            "gpu_s": {k: round(v, 4) for k, v in (getattr(r, "kernel_time", None) or {}).items()}, "wall_s": round(dt, 4)}


def ray_probe(scene, rounds: int = 8, reps: int = 4) -> dict:
    """The bare trace: wave_probe.slang's camera + bounce + shadow rays through scene_query, nothing shaded."""
    import math  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import slangpy as spy  # noqa: PLC0415

    from orrunrender.slang.film import BUF, DISPATCH_W, FilmRenderer  # noqa: PLC0415

    r = FilmRenderer(scene)
    k = r.dev.create_compute_kernel(r.link([r.dev.load_module("wave_probe.slang")], ["probe_main"]))
    cam = scene.camera
    pos, right, up, fwd = (np.asarray(v, np.float64) for v in cam.basis())
    th = math.tan(math.radians(cam.fov_deg) / 2)
    w, h = cam.width, cam.height
    out = r.dev.create_buffer(usage=BUF, element_count=w * h, struct_size=4)
    lt = np.array([-0.4, -0.5, 0.75]) / np.linalg.norm([-0.4, -0.5, 0.75])
    frame = {"cam_pos": spy.float4(*pos, th), "cam_right": spy.float4(*right, 0.0),
             "cam_up": spy.float4(*(up * h / w), 0.0), "cam_fwd": spy.float4(*fwd, 0.0),
             "light": spy.float4(*lt, 0.0), "width": w, "height": h, "rounds": rounds, "seed": 1}

    def run():
        enc = r.dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(k.pipeline))
            cur["R"] = r.res
            cur["g_probe"] = frame
            cur["g_probe_out"] = out
            pe.dispatch([DISPATCH_W, (w * h + DISPATCH_W - 1) // DISPATCH_W, 1])
        r.dev.wait_for_submit(r.dev.submit_command_buffer(enc.finish()))

    run()
    t0 = time.perf_counter()
    for _ in range(reps):
        run()
    dt = time.perf_counter() - t0
    return {"mrays_per_s_max": round(w * h * rounds * 3 * reps / dt / 1e6, 1), "seconds": round(dt, 3)}


def main() -> int:
    if os.environ.get("V2_LOCAL") != "1":
        G.WITH_CYCLES = False
        G.install()
    rows = []
    for name in os.environ.get("V2_SCENES", "head,body").split(","):
        base = G.make_scene(name)
        row = {"scene": name, "case": "ray_probe", **ray_probe(base)}
        print("PROFILE " + json.dumps(row), flush=True)
        off = {"v1": False, "walk_kernel": False, "shadow_kernel": False, "trace_kernel": False}
        # A/B: is the wavefront's cost the path state kept between dispatches (nosave keeps none: every path
        # ends in the dispatch that starts it) or the persistent loop itself?
        nosave = dict(off, wave_nosave=True)
        timers = dict(off, kernel_timers=True)
        cases = {"v1": (base, {"v1": True}),
                 "v1_rt": (base, {"v1": True, "film_rt": 1}),
                 "v2_walk": (base, dict(off, walk_kernel=True)),
                 "v2_walk_rt": (base, dict(off, walk_kernel=True, film_rt=1)),
                 "v2_wave_only_rt": (base, dict(off, film_rt=1)),
                 "v2_walk_shadow_rt": (base, dict(off, walk_kernel=True, shadow_kernel=True, film_rt=1)),
                 "v1_again": (base, {"v1": True})}
        s = G.make_scene(name)
        for m in s.materials:
            m.subsurface = 0.0
        cases["v1_no_sss"] = (s, {"v1": True})
        cases["v1_rt_no_sss"] = (s, {"v1": True, "film_rt": 1})
        cases["v2_rt_no_sss"] = (s, dict(off, film_rt=1))
        for k, (sc, attrs) in cases.items():
            try:
                timed_row = timed(sc, **attrs)
            except Exception as e:  # noqa: BLE001 (a variant the GPU or driver refuses: report it, keep going)
                timed_row = {"error": repr(e)[:300]}
            row = {"scene": name, "case": k, **timed_row}
            print("PROFILE " + json.dumps(row), flush=True)
            rows.append(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
