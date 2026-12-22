# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the time goes in the scenes of together_gate_gpu.py (slang-render's cmd input, app=true): per frame the wall
time, the submits and the GPU's own time in them, the substeps and the pressure iterations. Prints PROFILE lines."""

from __future__ import annotations

import json
import subprocess
import sys

from orrunfx.coupling import together_gate_gpu as gate

COUNT = r"""
import subprocess
from orrunfx.simkit import vkreplay
SUB = {"submits": 0, "gpu_ms": 0.0, "submit_ms": 0.0, "records": 0, "dispatches": 0}
_submit, _end = vkreplay.Recording.submit, vkreplay.Recording.end


def submit(self, wait=True):
    t = time.perf_counter()
    _submit(self, wait)
    SUB["submits"] += 1
    SUB["gpu_ms"] += self.gpu_ms()
    SUB["submit_ms"] += 1000 * (time.perf_counter() - t)
    SUB["dispatches"] += self.dispatches


def end(self):
    SUB["records"] += 1
    return _end(self)


vkreplay.Recording.submit, vkreplay.Recording.end = submit, end


def clock():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,pstate", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception as e:
        return repr(e)


def profile(step, warm, n, extra=dict):
    for _ in range(warm):
        step()
    t_end = time.perf_counter() + 2.0
    while time.perf_counter() < t_end:
        step()
    for k in SUB:
        SUB[k] = 0
    t = time.perf_counter()
    for _ in range(n):
        step()
    wall = 1000 * (time.perf_counter() - t) / n
    say(ms=round(wall, 2), clock=clock(), **{k: round(v / n, 3) for k, v in SUB.items()}, **extra())
"""


def run(name: str, code: str, *args) -> None:
    try:
        out = gate.run(COUNT + code, *args)
    except Exception as e:  # noqa: BLE001 - the next case still runs
        out = {"error": f"{type(e).__name__}: {e}"}
    print(f"PROFILE {name} {' '.join(map(str, args))} {json.dumps(out)}", flush=True)


def scene(code: str, tail: str) -> str:
    """The gate's scene with another way of timing it."""
    return code[: code.rindex("say(")].rstrip() + "\n" + tail


MIXED = gate.MIXED[: gate.MIXED.index("ts = []")] + r"""
c, m = sim.solvers["liquid"].c, sim.solvers["mpm"].c
for f in range(40):
    for k in SUB:
        SUB[k] = 0
    t = time.perf_counter()
    sim.step(1)
    c.read("flag")
    if f % 6 == 5:
        print("RESULT-FRAME", f, json.dumps(dict(ms=round(1000 * (time.perf_counter() - t), 1), **{k: round(v, 2) for k, v in SUB.items()},
              substeps=c.last_substeps, iters=c.last_iters, unconverged=c.unconverged, sand_steps=m.last_substeps, cells=c.liquid_cells,
              blocks=c.active_blocks(), clock=clock())), file=sys.stderr, flush=True)
say(ok=1)
"""


def main() -> int:
    for mode in ("on", "off"):
        p = subprocess.run([sys.executable, "-c", gate.COMMON + COUNT + MIXED, mode], capture_output=True, text=True, timeout=1200)
        for line in p.stderr.splitlines():
            if line.startswith("RESULT-FRAME") or p.returncode:
                print("PROFILE mixed", mode, line, flush=True)
    for n in (8, 6, 4):
        run("rigid slang", scene(gate.RIGID.replace("sys.argv[1]", '"slang"', 1), f"""
sim.solvers["rigid"].core.iterations = {n}
profile(step, 12, 24, lambda: dict(iterations={n}, colours=sim.solvers["rigid"].core.colours))"""))
    run("rigid", scene(gate.RIGID, "profile(step, 12, 24)"), "newton")
    for engine in ("slang", "warp"):
        run("hair", scene(gate.HAIR, "profile(step, 5, 24)"), engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
