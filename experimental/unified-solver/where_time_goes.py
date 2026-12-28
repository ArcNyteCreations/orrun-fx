# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the cloth solver's time goes on a dressed, walking person, and what fewer rounds cost: for the ``cmd`` input of slang-render.yml.

Dresses each case, then plays the first frames of its walk with the solver as it is, with fewer rounds of each kind and with far more
(the truth the others are held against). A line each: the frame's time, the part spent on the card, the cloth's distance from the truth,
its stretch and cloth through cloth. The gap between "as it is" and "truth" says what a helper has to beat; the times with fewer rounds
say how much it could save at best. CASES picks costumes (costume/person), FRAMES how long."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from orrunfx.cloth import costume_gate  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.simkit import vkreplay  # noqa: E402
from orrunfx.solid.checks import crossings  # noqa: E402
from orrunfx.solid.core import SolidCore  # noqa: E402
from orrunfx.solvers import cloth_unified  # noqa: E402

OUT = ROOT / "slang-out" / "where-time-goes"
FRAMES = int(os.environ.get("FRAMES", "16"))
CASES = [tuple(c.split("/")) for c in os.environ.get("CASES", "tunic/woman,layers/man").split(",")]
# solver steps a frame, Newton steps, rounds of the linear solve
WAYS = {"truth": (24, 6, 90), "as it is": (24, 2, 30), "15 rounds": (24, 2, 15), "8 rounds": (24, 2, 8), "2 rounds": (24, 2, 2),
        "one Newton step": (24, 1, 30), "one Newton step, 8 rounds": (24, 1, 8), "one Newton step, 2 rounds": (24, 1, 2),
        "12 steps, solved well": (12, 6, 90), "12 steps": (12, 2, 30), "6 steps, solved well": (6, 6, 90)}  # fmt: skip

spent = {"card": 0.0, "core": 0.0, "submits": 0, "matrix": 0.0}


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

        return run

    vkreplay.Recording.submit = submitted
    SolidCore.step, SolidCore._coarse_matrix = timed("core", step), timed("matrix", matrix)


def play(scene: str, steps: int, newton: int, rounds: int) -> tuple[dict, list]:
    cloth_unified.SUBSTEPS = steps
    e = Engine()
    e.load_scene(scene)
    e.step(1)
    cloth = e.sim.solvers["cloth"]
    cloth.core.newton_steps, cloth.core.cg_iterations = newton, rounds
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
    said = {"frame ms": round(float(np.median(times[1:])), 1), **{f"{k} a frame": round(v, 1) for k, v in each.items()}, "points": int(first[-1]),
            "triangles": len(tris), "loose pieces": core.n_ride, "crossings": int(crossings(np.concatenate(rows[-1]), tris, sewn=core.m.sewn))}  # fmt: skip
    e.sim.close()
    return said, rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for costume, who in CASES:
        t = time.time()
        r = costume_gate.one(costume, who, OUT, 0.03, "walk", 0.25)
        scene = str(OUT / f"{costume}-{who}-walk.orrun")
        print(f"FITTED {costume} {who} in {time.time() - t:.0f} s: {r['faults']}", flush=True)
        if costume == CASES[0][0] and who == CASES[0][1]:
            _count_the_time()
        truth = None
        for name, way in WAYS.items():
            said, rows = play(scene, *way)
            truth = truth or rows
            off = [np.linalg.norm(np.concatenate(a) - np.concatenate(b), axis=1) for a, b in zip(rows, truth, strict=True)]
            said["off mm (frames 2, 8, last: middle, worst 1 %)"] = [[round(1e3 * float(np.percentile(o, p)), 2) for p in (50, 99)] for o in (off[1], off[min(7, FRAMES - 1)], off[-1])]
            print(f"TIME {costume} {who} | {name}: {json.dumps(said)}", flush=True)
    print("END", flush=True)
