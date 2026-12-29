# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the cloth solver's time goes on a dressed, walking person, and what fewer rounds cost: for the ``cmd`` input of slang-render.yml.

Dresses each case, then plays the first frames of its walk with the solver as it is, with fewer rounds of each kind and with far more
(the truth the others are held against). A line each: the frame's time, the part spent on the card, the cloth's distance from the truth,
its stretch and cloth through cloth. The gap between "as it is" and "truth" says what a helper has to beat; the times with fewer rounds
say how much it could save at best. "as it is" comes round again between the others: a card that slows down (heat, somebody else's work)
shows there. CASES picks costumes (costume/person), FRAMES how long. The fitted scenes are kernel_times.py's."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import orrunfx  # noqa: E402, F401  (before numpy: it sets how many threads that uses)

import numpy as np  # noqa: E402  # isort: skip

from kernel_times import fitted  # noqa: E402  (beside this script)

from orrunfx.cloth.costume_gate import stretched  # noqa: E402
from orrunfx.cloth.pattern import build_garment  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.simkit import vkreplay  # noqa: E402
from orrunfx.solid.checks import crossings  # noqa: E402
from orrunfx.solid.core import SolidCore  # noqa: E402
from orrunfx.solvers import cloth_unified  # noqa: E402

FRAMES = int(os.environ.get("FRAMES", "16"))
CASES = [tuple(c.split("/")) for c in os.environ.get("CASES", "tunic/woman,layers/man").split(",")]
# solver steps a frame, Newton steps, rounds of the linear solve
WAYS = {"truth": (24, 6, 90), "as it is": (24, 2, 30), "20 rounds": (24, 2, 20), "15 rounds": (24, 2, 15), "8 rounds": (24, 2, 8),
        "as it is, at the end": (24, 2, 30)}  # fmt: skip

spent = {"card": 0.0, "core": 0.0, "submits": 0, "matrix": 0.0, "matrices": 0, "inverse": 0.0}


def card() -> str:
    """The card's clock, load and why it holds back, where it is an NVIDIA one."""
    if not shutil.which("nvidia-smi"):
        return ""
    ask = "clocks.sm,clocks.max.sm,utilization.gpu,pstate,temperature.gpu,memory.used,clocks_throttle_reasons.active"
    return subprocess.run(["nvidia-smi", f"--query-gpu={ask}", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()


def _count_the_time() -> None:
    submit, step, matrix = vkreplay.Recording.submit, SolidCore.step, SolidCore._coarse_matrix

    def submitted(self, *a, **k):
        got = submit(self, *a, **k)
        spent["card"] += self.gpu_ms()
        spent["submits"] += 1
        return got

    def timed(what, fn):
        def run(self, *a, **k):
            t = time.perf_counter()
            try:
                return fn(self, *a, **k)
            finally:
                spent[what] += 1e3 * (time.perf_counter() - t)
                spent["matrices"] += what == "matrix"

        return run

    vkreplay.Recording.submit = submitted
    SolidCore.step, SolidCore._coarse_matrix = timed("core", step), timed("matrix", matrix)
    SolidCore._coarse_invert = timed("inverse", SolidCore._coarse_invert)


def play(scene: str, steps: int, newton: int, rounds: int) -> tuple[dict, list]:
    cloth_unified.SUBSTEPS = steps
    e = Engine()
    e.load_scene(scene)
    e.step(1)
    cloth = e.sim.solvers["cloth"]
    cloth.core.newton_steps, cloth.core.cg_iterations = newton, rounds
    cut = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in e.scene.garments}
    names = [g.name for g in e.scene.garments]
    times, rows, was = [], [], dict(spent)
    for f in range(FRAMES):
        if f == 1:  # the first records its commands
            was = dict(spent)
        t = time.perf_counter()
        e.step(1)
        times.append(1e3 * (time.perf_counter() - t))
        rows.append([np.array(cloth.positions(n), float) for n in names])
    each = {k: (v - was[k]) / (FRAMES - 1) for k, v in spent.items()}
    first = np.cumsum([0, *(len(x) for x in rows[-1])])
    tris = np.concatenate([np.asarray(cloth.triangles(n)) + a for n, a in zip(names, first, strict=False)])
    core = cloth.core
    said = {"frame ms": round(float(np.median(times[1:])), 1), "quickest": round(min(times[1:]), 1), **{f"{k} a frame": round(v, 1) for k, v in each.items()}, "points": int(first[-1]),
            "triangles": len(tris), "loose pieces": core.n_ride, "crossings": int(crossings(np.concatenate(rows[-1]), tris, sewn=core.m.sewn)),
            "stretch %": {g.name.split("_")[-1]: round(100 * float(np.percentile(stretched(g, cut[g.name], x)[1], 99)), 1) for g, x in zip(e.scene.garments, rows[-1], strict=True)}, "card": card()}  # fmt: skip
    e.sim.close()
    return said, rows


if __name__ == "__main__":
    print("CARD before:", card(), flush=True)
    a = np.eye(432) + 1e-3 * np.random.default_rng(1).random((432, 432))
    for _ in range(3):
        t = time.perf_counter()
        np.linalg.inv(a)
        print(f"INVERSE alone: {1e3 * (time.perf_counter() - t):.1f} ms", flush=True)
    scenes = {c: fitted(*c) for c in CASES}
    _count_the_time()
    for (costume, who), scene in scenes.items():
        truth = None
        for name, way in WAYS.items():
            said, rows = play(scene, *way)
            truth = truth or rows
            off = [np.linalg.norm(np.concatenate(a) - np.concatenate(b), axis=1) for a, b in zip(rows, truth, strict=True)]
            said["off mm (frames 2, 8, last: middle, worst 1 %)"] = [[round(1e3 * float(np.percentile(o, p)), 2) for p in (50, 99)] for o in (off[1], off[min(7, FRAMES - 1)], off[-1])]
            print(f"TIME {costume} {who} | {name}: {json.dumps(said)}", flush=True)
    print("END", flush=True)
