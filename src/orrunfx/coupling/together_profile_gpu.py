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
from pathlib import Path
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


def names():
    import gc
    return {k.handle: e for r in gc.get_objects() if type(r) is vkreplay.Replay for ks in r.modules.values() for e, k in ks.items()}


def by_kernel(drop, step, n=2, top=22):
    # GPU ms a frame per kernel: every dispatch in a submit of its own (their sum is more than the frame's time)
    rec, ms = vkreplay.Recording, {}
    begin, dispatch, indirect = vkreplay.Replay.record, rec.dispatch, rec.dispatch_indirect

    class Split:
        def __init__(self, rp):
            self.rp, self.jobs, self.dispatches, self.in_flight = rp, [], 0, False

        def __getattr__(self, name):
            return lambda *a, **k: None

        def dispatch(self, k, *a, **kw):
            self.jobs.append((k, dispatch, a, kw))

        def dispatch_indirect(self, k, *a, **kw):
            self.jobs.append((k, indirect, a, kw))

        def end(self):
            return self

        def submit(self, wait=True):
            for k, how, a, kw in self.jobs:
                r = rec(self.rp)
                how(r, k, *a, **kw)
                _end(r)
                _submit(r)
                key = names().get(k.handle, "?")
                t = ms.setdefault(key, [0, 0.0])
                t[0], t[1] = t[0] + 1, t[1] + r.gpu_ms()
                r._free()

    drop()
    vkreplay.Replay.record = lambda self: Split(self)
    try:
        for _ in range(n):
            step()
    finally:
        drop()
        vkreplay.Replay.record = begin
    return {k: [c // n, round(v / n, 3)] for k, (c, v) in sorted(ms.items(), key=lambda q: -q[1][1])[:top]}


def host(step, n=6):
    import cProfile
    import pstats

    p = cProfile.Profile()
    p.enable()
    for _ in range(n):
        step()
    p.disable()
    st = pstats.Stats(p).stats
    top = sorted(st.items(), key=lambda q: -q[1][2])[:14]
    whole = round(1000 * sum(q[2] for q in st.values()) / n, 2)
    return {"total": [1, whole]} | {f"{Path(f).name}:{ln}:{fn}": [nc // n, round(1000 * tt / n, 2)] for (f, ln, fn), (_, nc, tt, _, _) in top}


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


def detail(name: str, code: str, drop: str, *args) -> None:
    run(name + " kernels", scene(code, f"""
for _ in range(16):
    step()
def drop():
    {drop}
say(**by_kernel(drop, step))"""), *args)
    run(name + " host", scene(code, """
for _ in range(16):
    step()
say(**host(step))"""), *args)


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


FOAM = r"""
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import LiquidBody, Scene, Settings, Tank
from orrunfx.solvers import liquid
sc = Scene(settings=Settings(fps=24.0), tank=Tank((0, 0, 0), (1.6, 0.6, 0.9)))
sc.liquid_bodies.append(LiquidBody("water", lo=(0, 0, 0), hi=(0.5, 0.6, 0.6), cell=0.0125, foam=1.0, foam_life=4.0))
sim = Simulation(sc)
s, TOOK = sim.solvers["liquid"], {}
old = liquid.LiquidSolver._surface


def surface(self, attr, pts, *a, **k):
    t = time.perf_counter()
    out = old(self, attr, pts, *a, **k)
    TOOK[attr] = [len(pts), round(1000 * (time.perf_counter() - t)), [len(v) for v in out.levels] if out is not None else 0]
    return out


liquid.LiquidSolver._surface = surface
for f in range(40):
    t = time.perf_counter()
    sim.step(1)
    s.c.read("flag")
    step_ms = 1000 * (time.perf_counter() - t)
    if f % 3 == 0 or f > 25:
        TOOK.clear()
        s.surface_stores()
        print("RESULT-FRAME", f, json.dumps(dict(step=round(step_ms), substeps=s.c.last_substeps, iters=s.c.last_iters,
              cells=s.c.liquid_cells, **TOOK)), file=sys.stderr, flush=True)
say(ok=1)
"""


def mixed(tail: str) -> str:
    return gate.MIXED[: gate.MIXED.index("ts = []")] + "step = lambda: sim.step(1)\n" + tail


def frames(name: str, code: str, *args) -> None:
    p = subprocess.run([sys.executable, "-c", gate.COMMON + COUNT + code, *args], capture_output=True, text=True, timeout=1800)
    for line in p.stderr.splitlines():
        if line.startswith("RESULT-FRAME") or p.returncode:
            print("PROFILE", name, *args, line, flush=True)


def main() -> int:
    frames("foam", FOAM)
    for mode in ("on", "off"):
        frames("mixed", MIXED, mode)
    detail("mixed", mixed("say("), """for s in sim.solvers.values():
        s.c._drop_recordings()""", "on")
    slang = gate.RIGID.replace("sys.argv[1]", '"slang"', 1)
    few = slang.replace("range(512)", "range(48)")
    for code, sweeps in ((slang, False), (few, False), (few, True)):
        run(f"rigid slang sweeps={sweeps} bodies={48 if code is few else 512}", scene(code, f"""
c = sim.solvers["rigid"].core
c.sweeps = {sweeps}
c.touch()
profile(step, 12, 24, lambda: dict(iterations=c.iterations, colours=c.colours))"""))
    detail("rigid", slang, 'sim.solvers["rigid"].core.touch()')
    run("rigid", scene(gate.RIGID, "profile(step, 12, 24)"), "newton")
    for engine in ("slang", "warp"):
        run("hair", scene(gate.HAIR, "profile(step, 5, 24)"), engine)
    detail("hair", gate.HAIR, "s.sim.recs.clear()", "slang")
    return 0


if __name__ == "__main__":
    sys.exit(main())
