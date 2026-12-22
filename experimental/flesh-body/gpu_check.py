# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole-body flesh check on a real card at final quality, and how far breasts travel there with several settings.
slang-render cmd=experimental/flesh-body/gpu_check.py app=true"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "packages/splatchar/src")])}
OUT = ROOT / "slang-out"
OUT.mkdir(exist_ok=True)


def call(*args) -> None:
    subprocess.run([sys.executable, *map(str, args)], timeout=1500, env=ENV)


bust = [ROOT / "experimental/flesh-body/bust_check.py", "full", "--cell", "0.008", "--substeps", "16", "--keep", OUT / "flesh-keep"]
for support in (0, 0.5, 1.0):
    call(*bust, "--set", f"support={support}")
for who in ("woman", "heavy"):
    for cell, more in ((8, ["--set", "substeps=16"]), (12, [])):
        print("BODY", who, cell, "mm", flush=True)
        call("-m", "orrunfx.flesh.check", ROOT / "tests/data/bodies/makehuman.npz", f"{who}_points", "faces", "--keep", OUT / "flesh-keep" / who, "--cell", cell, *more)
