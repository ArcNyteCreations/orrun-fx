"""Meshes, lamps and skin in the real-time core on a 4090 RunPod pod (slang-render.yml target=runpod, cmd=this file).

1. tests/test_slang_rt_lights.py on the pod's hardware Vulkan adapter (the same tests pass on lavapipe): the
   real-time core against film mode (meshes, emissive triangles, lamps, ReSTIR DI, skin by diffusion).
2. The viewport's moving frame (RealtimeFrame: cache update + 1-spp cached path trace + ReSTIR + denoise + AgX) at
   1920x1080 on mesh + lamp scenes, ReSTIR on and off, and the program's compile time. Gate: median frame within the
   1080p30 budget (33.3 ms) for every scene with ReSTIR on.

Prints ``POD_RESULT {...}`` and exits non-zero if the tests fail or a scene is over budget.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RENDER = HERE.parents[1]  # experimental/orrun-render
BUDGET_MS = 1000.0 / 30.0
W, H = 1920, 1080


def run_tests() -> dict:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-timeout"], check=True)
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--timeout=900",
                        "tests/test_slang_rt_lights.py"], cwd=RENDER, capture_output=True, text=True)
    out = p.stdout + p.stderr
    print(out[-6000:])
    tail = [ln for ln in out.splitlines() if " passed" in ln or " failed" in ln or " error" in ln]
    return {"ok": p.returncode == 0, "summary": tail[-1] if tail else "", "seconds": round(time.perf_counter() - t0)}


def scenes() -> dict:
    from orrunrender.bench import scenes as S

    def town():  # 400 small lamps; its splat bushes left out (splats are import/export only)
        s = S.town(W, H, lamps=400)
        s.gaussians = None
        return s

    return {"live_lights": lambda: S.live_lights(W, height=H), "lamps": lambda: S.lamps(W, H, 4), "town400": town,
            "skin": lambda: S.skin(W, H, max_bounces=4)}


def frame_ms(make, restir: bool, frames: int = 40) -> dict:
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = make()
    t0 = time.perf_counter()
    with SlangRenderer(sc, "vulkan") as r:
        setup = time.perf_counter() - t0
        rf = RealtimeFrame(r, restir=restir)
        for _ in range(8):
            rf.frame()
        ms = np.array([rf.frame() for _ in range(frames)])
        out = {"median_ms": round(float(np.median(ms)), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2),
               "restir": rf.restir, "compile_s": round(r.timings.get("compile_s", 0.0), 1),
               "setup_s": round(setup, 1), "lights": int(getattr(r, "n_lights", 0))}
    return out


def main() -> int:
    res = {"tests": run_tests(), "frames": {}}
    ok = res["tests"]["ok"]
    for name, make in scenes().items():
        for restir in (True, False):
            try:
                m = frame_ms(make, restir)
            except Exception as e:  # noqa: BLE001  (report and fail the gate)
                m = {"error": repr(e)[:300]}
            res["frames"][f"{name}_{'restir' if restir else 'plain'}"] = m
            print(name, restir, m, flush=True)
            if restir and m.get("median_ms", 1e9) > BUDGET_MS:
                ok = False
    res["ok"] = ok
    print("POD_RESULT " + json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
