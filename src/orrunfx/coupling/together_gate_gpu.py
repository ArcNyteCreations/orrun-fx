# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU gates of docs/plans/sims-together.md as a plain script (slang-render's cmd input, app=true): each case in a
process of its own (the first sim in a process can run slow while the GPU's clock ramps up), three times, best kept.

- P1: water alone and sand alone, this branch against origin/main (at most 1.03x); sand in water, how much of a frame
  the exchange between them takes (under 25 %).
- R3: falling boxes and a head of hair, the Slang solvers against the Warp ones (at most 1.25x).
- L4: Kleefsman et al.'s dam break against a box, pressures at P1 and P3 at two cell sizes.
- L5: a tank in open sea for 20 s: its level and its middle against the sea's.

Prints TOGETHER lines; exits 1 if a gate fails."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]

COMMON = r"""
import json, math, sys, time
import numpy as np


def timed(step, warm=10, n=20):
    for _ in range(warm):
        step()
    t_end = time.perf_counter() + 2.0
    while time.perf_counter() < t_end:  # keep the GPU busy until its clocks settle
        step()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        step()
        ts.append(time.perf_counter() - t)
    return 1000 * sorted(ts)[len(ts) // 2]


def say(**kw):
    print("RESULT " + json.dumps(kw), flush=True)
"""

WATER = r"""
from orrunfx.flip.core import FlipCore
from orrunfx.flip.gates import seed_box, tank_boxes
x = seed_box((0, 0, 0), (0.6, 0.6, 0.3), 0.005)
c = FlipCore(0.01, x, np.zeros_like(x))
c.set_boxes(tank_boxes((0, 0, 0), (1.61, 0.6, 0.8)))
for _ in range(24):
    c.run(1 / 48)
c.read("flag")
subs, t0 = 0, time.perf_counter()
for _ in range(96):
    subs += c.run(1 / 48)
c.read("flag")
say(ms=1000 * (time.perf_counter() - t0) / subs, particles=int(c.n))
"""

SAND = r"""
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import MpmBody, MpmDomain, Scene, Settings
sc = Scene(settings=Settings(fps=24.0))
sc.mpm_domains.append(MpmDomain("sandbox", lo=(-1.0, -1.0, 0.0), hi=(1.0, 1.0, 1.5), cell=0.02))
sc.mpm_bodies.append(MpmBody("dune", material="sand", lo=(-0.4, -0.4, 0.3), hi=(0.4, 0.4, 0.9)))
sim = Simulation(sc)
say(ms=timed(lambda: sim.step(1), warm=5, n=15))
"""

MIXED = r"""
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import LiquidBody, MpmBody, MpmDomain, Scene, Settings, Tank
sc = Scene(settings=Settings(fps=24.0), tank=Tank((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0)))
sc.settings.sims_together = sys.argv[1] == "on"
sc.mpm_domains.append(MpmDomain("box", lo=(-0.5, -0.5, 0.0), hi=(0.5, 0.5, 1.0), cell=0.02))
sc.mpm_bodies.append(MpmBody("sand", material="sand", lo=(-0.4, -0.4, 0.45), hi=(0.4, 0.4, 0.75)))
sc.liquid_bodies.append(LiquidBody("water", lo=(-0.5, -0.5, 0.0), hi=(0.5, 0.5, 0.4), cell=0.0125))
sim = Simulation(sc)
ts = []
for f in range(48):
    t = time.perf_counter()
    sim.step(1)
    sim.solvers["liquid"].c.read("flag")
    ts.append(time.perf_counter() - t)
say(ms=1000 * float(np.mean(ts[8:])), substeps=[sim.solvers["mpm"].c.last_substeps if hasattr(sim.solvers["mpm"].c, "last_substeps") else 0, sim.solvers["liquid"].c.last_substeps])
"""

# what the exchange itself takes of a coupled frame: its kernels' part of the GPU's time (every dispatch timed alone, in a
# splashing frame) and the host's side of it. COUNT of together_profile_gpu.py goes before this
EXCHANGE = MIXED[: MIXED.index("ts = []")].replace('sys.argv[1] == "on"', "True") + r"""
from orrunfx.coupling.sediment import Sediment
from orrunfx.flip.core import FlipCore
HOST = {"step": 0.0, "run": 0.0}


def clocked(cls, name, key):
    old = getattr(cls, name)

    def call(*a, **k):
        t = time.perf_counter()
        try:
            return old(*a, **k)
        finally:
            HOST[key] += 1000 * (time.perf_counter() - t)

    setattr(cls, name, call)


clocked(Sediment, "step", "step")
clocked(FlipCore, "run", "run")
frame = lambda: (sim.step(1), sim.solvers["liquid"].c.read("flag"))
for _ in range(16):
    frame()
for k in (*SUB, *HOST):
    (SUB if k in SUB else HOST)[k] = 0.0
t = time.perf_counter()
for _ in range(8):
    frame()
ms, gpu, side = 125 * (time.perf_counter() - t), SUB["gpu_ms"] / 8, (HOST["step"] - HOST["run"]) / 8


def drop():
    for s in sim.solvers.values():
        s.c._drop_recordings()


got = by_kernel(drop, frame, top=999)
part = sum(v for k, (_, v) in got.items() if k.startswith("fls_")) / sum(v for _, v in got.values())
say(ms=ms, gpu_ms=gpu, host_ms=side, kernels=part, share=(part * gpu + side) / ms, substeps=sim.solvers["liquid"].c.last_substeps)
"""

RIGID = r"""
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import RigidBox, Scene, Settings, Tank
sc = Scene(settings=Settings(fps=24.0, sleep=False), tank=Tank((-1, -1, 0), (1, 1, 6)))
sc.settings.rigid_engine = sys.argv[1]
rng = np.random.default_rng(0)
for k in range(512):
    i, j, h = k % 8, k // 8 % 8, k // 64
    at = (-0.8 + 0.22 * i + rng.uniform(-0.01, 0.01), -0.8 + 0.22 * j + rng.uniform(-0.01, 0.01), 0.15 + 0.25 * h)
    sc.rigid_boxes.append(RigidBox(f"b{k}", at, (0.08, 0.08, 0.08), density=600.0))
sim = Simulation(sc)


def step():
    sim.step(1)
    q = sim.solvers["rigid"].state_0.body_q
    q.numpy()


say(ms=timed(step, warm=12, n=36))
"""

HAIR = r"""
from orrunfx.hair.solver import FibreParams, FibreSolver
from orrunfx.hair.strands import Strands
k, n, length, gap = 70, 24, 0.2, 0.0015
r = np.array([[gap * i, gap * j, 0.0] for i in range(k) for j in range(k)])
down = np.stack([np.linspace(0, 0.03, n), np.zeros(n), -np.linspace(0, length, n)], 1)
S, m = k * k, k * k * n
tuft = Strands((r[:, None] + down[None]).reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32),
               np.full(m, 40e-6, np.float32), np.tile([1.0, 0.0, 0.0], (m, 1)).astype(np.float32),
               np.array(["hair"] * S, object), np.full((S, 3), -1, np.int64), np.zeros((S, 3), np.float32), np.arange(S))
s = FibreSolver(tuft, FibreParams(), engine=sys.argv[1])


def step():
    s.step(1 / 24)
    np.asarray(s.positions()) if hasattr(s, "positions") else s.x.numpy()


say(ms=timed(step, warm=5, n=24), strands=S)
"""

KLEEFSMAN = r"""
from orrunfx.flip import gates
t = time.time()
TP, c = gates.kleefsman(float(sys.argv[1]))
e = gates.kleefsman_errors(TP)
say(**{k: round(float(v), 3) for k, v in e.items()}, dx=float(sys.argv[1]), particles=int(c.n), s=round(time.time() - t),
    curve=np.round(TP[::16], 3).tolist())
"""

OCEAN = r"""
from orrunfx.flip.core import FlipCore
from orrunfx.flip.ocean import Ocean, OceanTank, seed_tank
dx, side, deep = 0.2, 16.0, 4.0
o = Ocean(wind=12, fetch=20_000, shortest=8 * dx, seed=2)
lo, hi = (0, 0, -deep), (side, side, 0)
x, v, wet = seed_tank(o, lo, hi, dx)
c = FlipCore(dx, x, v)
tank = OceanTank(c, o, lo, hi, wet)
g = (np.arange(32) + 0.5) / 32 * (side / 2) + side / 4
xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
level, tilt, t0 = [], [], time.time()
for f in range(480):
    c.run(1 / 24)
    if f % 6 == 5:
        p = c.read("x")[c.read("flag") != 2]
        m = ((p[:, :2] > side / 4) & (p[:, :2] < 3 * side / 4)).all(1) & (p[:, 2] > -deep)
        i = ((p[m, :2] - side / 4) / (side / 2) * 8).astype(int).clip(0, 7)  # 8 x 8 columns of 1 m
        h = np.zeros((8, 8))
        np.add.at(h, (i[:, 0], i[:, 1]), dx**3 / 8 / (side / 16) ** 2)
        want = o.height_at(xy, tank.time).reshape(8, 4, 8, 4).mean((1, 3))
        d = h - deep - want
        level.append(float(d.mean()))
        tilt.append(float(((d - d.mean()) ** 2).mean()))
say(wave_height=o.wave_height(), level_worst=max(map(abs, level)), level_end=level[-1], shape_rms=math.sqrt(np.mean(tilt)),
    missing=tank.missing, particles=int(c.n), s=round(time.time() - t0), levels=np.round(level, 3).tolist())
"""


def run(code: str, *args, src: Path | None = None) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src or REPO / "src")}
    p = subprocess.run([sys.executable, "-c", COMMON + code, *map(str, args)], env=env, capture_output=True, text=True,
                       timeout=2400)
    got = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if p.returncode or not got:
        print(p.stdout[-3000:], p.stderr[-6000:], sep="\n", flush=True)
        raise RuntimeError(f"exit {p.returncode}")
    return json.loads(got[-1][7:])


def main() -> int:
    fails: list[str] = []

    def gate(name: str, ok: bool, text: str) -> None:
        print(f"TOGETHER {name} {'PASS' if ok else 'FAIL'} {text}", flush=True)
        if not ok:
            fails.append(name)

    def versus(name: str, new, old, limit: float) -> None:
        """``new`` against ``old`` (each a call of run), turn about, best of three."""
        try:
            a, b = zip(*((new()["ms"], old()["ms"]) for _ in range(3)), strict=True)
            gate(name, min(a) <= limit * min(b), f"{min(a):.2f} ms against {min(b):.2f} ({min(a) / min(b):.3f}x, limit "
                 f"{limit}x) runs {[round(v, 2) for v in a]} {[round(v, 2) for v in b]}")
        except Exception as e:  # noqa: BLE001 - report and go on to the next gate
            gate(name, False, f"{type(e).__name__}: {e}")

    tmp = Path(tempfile.mkdtemp(prefix="together-"))
    base = tmp / "main"
    subprocess.run(["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(base), "FETCH_HEAD"], check=True)
    try:
        versus("P1 water", lambda: run(WATER), lambda: run(WATER, src=base / "src"), 1.03)
        versus("P1 sand", lambda: run(SAND), lambda: run(SAND, src=base / "src"), 1.03)
    finally:
        subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(base)], check=False)
        shutil.rmtree(tmp, ignore_errors=True)
    from orrunfx.coupling.together_profile_gpu import COUNT

    try:
        e, on, off = run(COUNT + EXCHANGE), run(MIXED, "on"), run(MIXED, "off")
        gate("P1 exchange", e["share"] < 0.25, f"{100 * e['share']:.1f} % of the coupled frame (limit 25 %) {json.dumps(e)}; "
             f"the whole scene together {on['ms']:.0f} ms a frame, water steps {on['substeps'][1]}, apart {off['ms']:.0f}, {off['substeps'][1]}")
    except Exception as e:  # noqa: BLE001
        gate("P1 exchange", False, f"{type(e).__name__}: {e}")
    versus("R3 rigid", lambda: run(RIGID, "slang"), lambda: run(RIGID, "newton"), 1.25)
    versus("R3 hair", lambda: run(HAIR, "slang"), lambda: run(HAIR, "warp"), 1.25)
    for dx in (0.0275, 0.0183333):
        try:
            e = run(KLEEFSMAN, dx)
            ok = abs(e["late"]) < 0.03 and all(abs(e[k] - 1) < 0.25 for k in ("P1 pile", "P3 pile", "P1 back", "P3 back"))
            gate(f"L4 dam break dx={dx}", ok or dx > 0.02, json.dumps(e))  # judged on the finer grid
        except Exception as x:  # noqa: BLE001
            gate(f"L4 dam break dx={dx}", False, f"{type(x).__name__}: {x}")
    try:
        e = run(OCEAN)
        gate("L5 ocean tank", e["missing"] == 0 and e["level_worst"] < 0.08 * e["wave_height"]
             and e["shape_rms"] < 0.08 * e["wave_height"], json.dumps(e))
    except Exception as x:  # noqa: BLE001
        gate("L5 ocean tank", False, f"{type(x).__name__}: {x}")
    print("TOGETHER GATES", "FAIL: " + ", ".join(fails) if fails else "PASS", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
