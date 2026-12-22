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
SOFT = ["LOSS=12", "SKIN=2", "TISSUE=60", "TRAVEL=0.012,0.006"]
for more in (["LOSS=12", "SKIN=3", "TISSUE=100", "TRAVEL=0.012,0.006"], SOFT, ["LOSS=16", *SOFT[1:]], ["LOSS=16", "SKIN=3", "TISSUE=100", "TRAVEL=0.010,0.006"]):
    call(*bust, "--tune", *more)
for support in (0.5, 1.0):
    call(*bust, "--tune", *SOFT, "--set", f"support={support}")
for who in ("woman", "heavy"):
    for moves, more in (("down,elbow,squat", ["volume=3e6"]), ("side,back,lying", [])):
        print("BODY", who, more, flush=True)
        call("-m", "orrunfx.flesh.check", ROOT / "tests/data/bodies/makehuman.npz", f"{who}_points", "faces", "--keep", OUT / "flesh-keep" / who,
             "--moves", moves, "--set", "substeps=16", *more)
print("BODY woman, draft", flush=True)
call("-m", "orrunfx.flesh.check", ROOT / "tests/data/bodies/makehuman.npz", "woman_points", "faces", "--keep", OUT / "flesh-keep/woman", "--cell", "12")
