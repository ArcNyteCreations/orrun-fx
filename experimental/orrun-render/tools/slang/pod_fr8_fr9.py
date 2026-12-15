"""FR8 hair + FR9 posed bodies on a 4090 RunPod pod, Slang only (slang-render.yml target=runpod, cmd=this file).

A cold pod can't build the Warp CUDA references inside its hour (the render kernel's NVRTC compile alone took
76 min on the 4090 PC), so the Warp-reference FLIP and speed gates in bench.py stay on Obelisk. This runs what a
pod can check:

1. tests/test_slang.py on the pod's hardware Vulkan adapter: the Slang renderer against the Warp renderer on the
   CPU with the same seed (hair furnace, groom, vellus macro, strands-only, posed finger diffuse/glossy,
   pose_shell). The same tests pass on lavapipe in renderer-tests, so this shows the NVIDIA driver (procedural
   AABB ray queries, the nested shell walk) gives the same pictures.
2. Slang samples/s at 1080p for the two FR8/FR9 speed cases (Vulkan only; Warp's ratio needs Obelisk).

Prints ``POD_RESULT {...}`` and exits non-zero if the tests fail.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RENDER = HERE.parents[1]  # experimental/orrun-render


def run_tests() -> dict:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-timeout", "OpenEXR"],  # the dev extra
                   check=True)
    t0 = time.perf_counter()
    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--timeout=900", "tests/test_slang.py",
         # asserts that a machine without a GPU falls back to lavapipe; this one has a GPU
         "-k", "not picks_lavapipe"],
        cwd=RENDER, capture_output=True, text=True)
    out = p.stdout + p.stderr
    print(out[-6000:])
    tail = [ln for ln in out.splitlines() if " passed" in ln or " failed" in ln or " error" in ln]
    return {"ok": p.returncode == 0, "summary": tail[-1] if tail else "", "seconds": round(time.perf_counter() - t0)}


def run_speed() -> list:
    sys.path.insert(0, str(HERE))
    import bench  # noqa: E402  (tools/slang/bench.py: same scenes as the Obelisk speed gates)
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.backend import pick

    print("backend:", pick())
    rows = []
    for name, make in (("fr8_groom_20000_1080p", bench._groom_1080p),
                       ("fr9_posed_finger_1080p", lambda: bench.posed_scene(w=bench.W, h=bench.H))):
        row = {"case": name}
        try:
            sc = make()
            npix = sc.camera.width * sc.camera.height
            row["strands"] = int(sum(len(st) for st in getattr(sc, "strands", [])))
            s = SlangRenderer(sc, "vulkan")
            s.render(16, seed=1, _image=False)
            t = bench._best(lambda s=s: s.render(16, seed=1, _image=False))
            row["vulkan_mpaths_s"] = npix * 16 / t / 1e6
            row["vulkan_ms_per_spp"] = t / 16 * 1e3
            row["vulkan_setup"] = s.timings
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
        print("RESULT speed", json.dumps(row, default=str), flush=True)
        rows.append(row)
    return rows


def main() -> int:
    res = {"tests": run_tests(), "speed": run_speed()}
    print("POD_RESULT", json.dumps(res, default=str), flush=True)
    bad = not res["tests"]["ok"] or any("error" in r for r in res["speed"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
