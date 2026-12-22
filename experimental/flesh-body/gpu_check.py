# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole-body flesh check on a real card with several settings. slang-render cmd=experimental/flesh-body/gpu_check.py app=true"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = [str(ROOT / "src"), str(ROOT / "packages/splatchar/src")]
OUT = ROOT / "slang-out"
OUT.mkdir(exist_ok=True)
BODY = [str(ROOT / "tests/data/bodies/makehuman.npz"), "woman_points", "faces", "--keep", str(OUT / "flesh-keep"), "--moves", "elbow,squat"]
for i, sets in enumerate((["volume=4e6"], ["substeps=16"], ["volume=4e6", "substeps=16"], ["volume=4e6", "newton=4", "cg=80"], ["fat=1000"])):
    print("TIMING", *sets, flush=True)
    subprocess.run([sys.executable, "-m", "orrunfx.flesh.check", *BODY, "--out", str(OUT / f"flesh-try-{i}.npz"), "--set", *sets],
                   timeout=1500, env={**os.environ, "PYTHONPATH": os.pathsep.join(SRC)})
