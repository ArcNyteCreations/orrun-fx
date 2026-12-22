# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole-body flesh check on a real card, with and without the keep-awake task, and the card's clocks beside it.
slang-render cmd=experimental/flesh-body/gpu_check.py app=true"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packages/splatchar/src")]
OUT = ROOT / "slang-out"
OUT.mkdir(exist_ok=True)
Q = "pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw"
BODY = [str(ROOT / "tests/data/bodies/makehuman.npz"), "woman_points", "faces", "--keep", str(OUT / "flesh-keep")]

if len(sys.argv) > 1:
    from orrunfx.flesh.check import main
    from orrunfx.simkit.awake import awake

    with awake(sys.argv[1] == "awake"):
        main([*BODY, *sys.argv[2:]])
else:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path[:2])}
    for how, args in (("plain", ["--moves", "side,elbow"]), ("awake", ["--moves", "side,elbow"]),
                      ("awake", ["--moves", "side,front,down,elbow,squat", "--frames", "30", "--out", str(OUT / "flesh-body-8.npz")])):
        print("TIMING", how, *args, flush=True)
        log = Path("clocks.csv")
        with log.open("w") as f:
            smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader", "-lms", "2000"], stdout=f, stderr=subprocess.STDOUT)
            try:
                subprocess.run([sys.executable, __file__, how, *args], timeout=1500, env=env)
            finally:
                smi.terminate()
        rows = log.read_text().splitlines()
        print("CLOCKS", *rows[:: max(1, len(rows) // 40)], sep="\n", flush=True)
