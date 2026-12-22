# SPDX-License-Identifier: GPL-3.0-or-later
"""Why the same shoulder run takes 0.17 or 1.0 s a frame: time every frame beside the GPU's clocks and memory.
slang-render cmd=experimental/flesh-shoulder/timing.py"""
import os
import subprocess
import sys
from pathlib import Path

Q = "timestamp,pstate,clocks.sm,clocks.mem,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks_event_reasons.active"
log = Path("clocks.csv")
for cases in ("side,front", "front,side", "front"):
    print("TIMING " + cases, flush=True)
    with log.open("w") as f:
        smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader", "-lms", "1000"], stdout=f, stderr=subprocess.STDOUT)
        try:
            subprocess.run([sys.executable, str(Path(__file__).with_name("run_shoulder.py"))], timeout=600,
                           env={**os.environ, "FLESH_CASES": cases, "FLESH_TRACE": "1", "FLESH_CONTACT_K": "4000", "FLESH_REST_MIN": "0.012"})
        finally:
            smi.terminate()
    print(log.read_text(), flush=True)
