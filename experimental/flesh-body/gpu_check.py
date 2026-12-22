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
    import base64
    import zlib

    import numpy as np

    d = np.load(OUT / f"flesh-try-{i}.npz")
    for m in ("elbow", "squat"):  # the skin itself, for a picture made elsewhere: 0.1 mm steps
        raw = base64.b64encode(zlib.compress(np.round(d[m] * 1e4).astype(np.int16).tobytes(), 9)).decode()
        for k in range(0, len(raw), 8000):
            print(f"SKIN {i} {m} {raw[k:k + 8000]}", flush=True)
