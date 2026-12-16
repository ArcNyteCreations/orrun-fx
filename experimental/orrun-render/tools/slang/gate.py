"""The Slang renderer's gates on the 4090 report (bench.py's report.json): fails the job when one breaks. Vulkan only
(the shipped target); D3D12 numbers are printed, not gated.
- quality: tests/test_slang.py's FR1-FR3 and film cases pass on this GPU (same seed as the retired Warp renderer's
  frozen pictures: mean within 2e-3, tie pixels under 0.5%, 2% with the light tree)
- speed: the 10k-instance 1080p scene and the 1080p film skin ball stay within their budgets (the 4090 numbers when
  Warp retired, plus headroom for a busy pod: SPEED_BUDGET_MS); the FR8 groom and FR9 finger are reported
- compile: cold compile of the whole renderer to its first frame < 60 s"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ms per sample per pixel at 1920x1080 on an RTX 4090 (runs 49488278766 and 49663426236: 8.7 and 116 ms) x 1.5
SPEED_BUDGET_MS = {"instanced_10000_1080p": 13.0, "film_skin_ball_1080p": 175.0}


def main() -> int:
    rep = json.loads(Path(sys.argv[1]).read_text())
    bad = []
    frozen = (rep.get("flip") or {}).get("frozen") or {}
    if "flip" in rep and (frozen.get("returncode") != 0 or not frozen.get("passed")):
        bad.append(f"quality: frozen-picture checks {frozen.get('summary') or frozen.get('error') or rep.get('flip')}"
                   f" failed {frozen.get('failed')}")
    speeds = {r.get("case"): r for r in rep.get("speed") or [] if isinstance(r, dict)}
    film = rep.get("film") or {}
    if "film" in rep:
        speeds["film_skin_ball_1080p"] = film.get("speed") or {"error": film.get("error")}
    for case, budget in SPEED_BUDGET_MS.items():
        if ("film" if case.startswith("film") else "speed") not in rep:  # section not run (bench --only)
            continue
        ms = (speeds.get(case) or {}).get("vulkan_ms_per_spp")
        if ms is None or ms > budget:
            bad.append(f"speed: {case} {ms} ms/spp (budget {budget})")
    cold = (rep.get("compile", {}).get("vulkan_cold") or {}).get("to_first_frame_s")
    if "compile" in rep and (cold is None or cold >= 60.0):
        bad.append(f"compile: cold {cold} s (>= 60)")
    for b in bad:
        print("GATE FAIL", b)
    inst = (speeds.get("instanced_10000_1080p") or {}).get("vulkan_ms_per_spp")
    print("GATES", "FAIL" if bad else "PASS", f"(frozen {frozen.get('passed')} passed, 10k instances {inst and round(inst, 2)}"
          f" ms/spp, cold {cold and round(cold, 1)} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
