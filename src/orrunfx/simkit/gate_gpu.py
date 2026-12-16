# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 0 gate 2 on a hardware GPU (the driver canary; slang-render.yml target=runpod, cmd=this file): every
simkit test on the real driver (each primitive against its Warp twin, the scatter bit-equal run to run), then
the storm replay (112k dispatches) once per barrier variant, each in its own process so a lost device shows
which variant lost it. Prints GATE2_JSON."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    out: dict = {}
    py = sys.executable
    subprocess.run([py, "-m", "pip", "install", "-q", "pytest", "pytest-timeout"], check=False)
    t = time.perf_counter()
    r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--durations=10", "--timeout=900",
                        str(ROOT / "tests" / "simkit")], cwd=ROOT)
    out["tests"] = {"exit": r.returncode, "seconds": round(time.perf_counter() - t, 1)}
    bench = str(Path(__file__).with_name("bench_replay.py"))
    out["storm"] = {}
    for v in ("compute", "fused", "none", "compute+simul"):
        t = time.perf_counter()
        try:
            p = subprocess.run([py, bench, "--cases", "storm", "--frames", "3", "--no-slangpy", "--no-warp",
                                "--variants", v], cwd=ROOT, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired as e:  # a hung device: note it and go on to the next variant
            tail = ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace")[-1500:] if isinstance(
                e.stdout, bytes) else str(e.stdout or "")[-1500:]
            out["storm"][v] = {"exit": "timeout", "seconds": 1800, "tail": tail}
            print(v, json.dumps(out["storm"][v]), flush=True)
            continue
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("REPORT_JSON ")), "")
        row = json.loads(line[12:])["cases"][0] if line else None
        out["storm"][v] = {"exit": p.returncode, "seconds": round(time.perf_counter() - t, 1),
                           "gpu_ms": row and row.get("replay_gpu_ms"), "cpu_ms": row and row.get("replay_cpu_ms"),
                           "tail": None if p.returncode == 0 else (p.stdout + p.stderr)[-1500:]}
        print(v, json.dumps(out["storm"][v]), flush=True)
    out["pass"] = out["tests"]["exit"] == 0 and all(s["exit"] == 0 for s in out["storm"].values())
    print("GATE2_JSON " + json.dumps(out), flush=True)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
