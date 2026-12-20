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


def timed(scene, spp: int = 32, **attrs) -> dict:
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    r = FilmRenderer(scene)
    for k, v in attrs.items():
        setattr(r, k, v)
    r.render(4, seed=9)
    t0 = time.perf_counter()
    r.render(spp, seed=1)
    dt = time.perf_counter() - t0
    n = float(scene.camera.width * scene.camera.height * spp)
    st = getattr(r, "wave_stats", None) or {}
    return {"spp_per_s": round(spp / dt, 2), "steps": {k: round(v / n, 3) for k, v in st.items()},
            "dispatches": getattr(r, "wave_dispatches", None), "wave_steps": getattr(r, "_wave_steps", None)}


def main() -> int:
    if os.environ.get("V2_LOCAL") != "1":
        G.WITH_CYCLES = False
        G.install()
    rows = []
    for name in os.environ.get("V2_SCENES", "head,body").split(","):
        base = G.make_scene(name)
        cases = {"full": (base, {}), "no_guide": (base, {"guiding": False})}
        s = G.make_scene(name)
        for m in s.materials:
            m.subsurface = 0.0
        cases["no_sss"] = (s, {})
        s = G.make_scene(name)
        s.max_bounces = 1
        cases["bounces_1"] = (s, {})
        for ws in (8, 64, 256):
            cases[f"wave_steps_{ws}"] = (base, {"wave_steps0": ws, "wave_adapt": False})
        for k, (sc, attrs) in cases.items():
            row = {"scene": name, "case": k, **timed(sc, **attrs)}
            print("PROFILE " + json.dumps(row), flush=True)
            rows.append(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
