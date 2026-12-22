# SPDX-License-Identifier: GPL-3.0-or-later
"""The open-domain speed gate on a GPU runner (slang-render's cmd input runs a file without arguments; run it with
app=true): step times of smoke and sand on this commit and on origin/main, on the same GPU, in fresh processes,
alternated so drift on the machine hits both. Fails when open sims with the same awake margin cost more than
1.10x the boxed ones (docs/plans/sims-cache-boxless.md). The cost of the new default margin (pad 2) is printed."""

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
LIMIT = 1.10

BENCH = r"""
import json, sys, time
import orrunfx
from orrunfx.gas import vk
from orrunfx.gas.settings import Channel, GasSettings, Source
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import MpmBody, MpmDomain, Scene, Settings
assert orrunfx.__file__.startswith(sys.argv[1]), (orrunfx.__file__, sys.argv[1])
pads = json.loads(sys.argv[2])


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
    ts.sort()
    return 1000 * ts[len(ts) // 2]


out = {}
for pad in pads:
    st = GasSettings(lo=(-1.0, -1.0, 0), hi=(1.0, 1.0, 3.0), dx=0.02, pad=pad)
    s = vk.VkGasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)])
    s.sources = [Source(transform=(0, 0, 0.2, 0, 0, 0, 1), size=(0.2,) * 3,
                        values={"density": 1.0, "temperature": 330.0}, noise=0.5, seed=3)]
    out[f"smoke_pad{pad}"] = timed(lambda: s.step(1 / 48))
    s.close()
sc = Scene(settings=Settings(fps=24.0))
sc.mpm_domains.append(MpmDomain("sandbox", lo=(-1.0, -1.0, 0.0), hi=(1.0, 1.0, 1.5), cell=0.02))
sc.mpm_bodies.append(MpmBody("dune", material="sand", lo=(-0.4, -0.4, 0.3), hi=(0.4, 0.4, 0.9)))
sim = Simulation(sc)
out["sand"] = timed(lambda: sim.step(1), warm=5, n=15)
print("BENCH " + json.dumps(out))
"""


def _bench(src: Path, pads: list[int]) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src)}
    p = subprocess.run([sys.executable, "-c", BENCH, str(src), json.dumps(pads)], env=env,
                       capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-4000:], p.stderr[-8000:], sep="\n")
        raise SystemExit(f"bench failed in {src} (exit {p.returncode})")
    line = [x for x in p.stdout.splitlines() if x.startswith("BENCH ")][-1]
    return json.loads(line[6:])


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="open-speed-"))
    base = tmp / "main"
    subprocess.run(["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(base), "FETCH_HEAD"], check=True)
    try:
        runs = {"main": [], "branch": []}
        for _ in range(3):  # one margin per process: the first sim in a process can run slow (clock ramp-up)
            runs["main"].append(_bench(base / "src", [1]))
            runs["branch"].append({**_bench(REPO / "src", [1]), **_bench(REPO / "src", [2])})
        print("RUNS " + json.dumps(runs, indent=1))
        best = {k: {n: min(r[n] for r in v) for n in v[0]} for k, v in runs.items()}
        bad = []
        for name in ("smoke_pad1", "sand"):
            m, b = best["main"][name], best["branch"][name]
            ok = b / m <= LIMIT
            bad += [] if ok else [name]
            print(f"{name}: main {m:.2f} ms, branch {b:.2f} ms, ratio {b / m:.3f} {'OK' if ok else 'OVER ' + str(LIMIT)}")
        m, b = best["main"]["smoke_pad1"], best["branch"]["smoke_pad2"]
        print(f"smoke at the new default margin (pad 2): {b:.2f} ms, {b / m:.3f}x main's pad 1 (reported, not gated)")
        return 1 if bad else 0
    finally:
        subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(base)], check=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
