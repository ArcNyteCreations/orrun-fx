# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas index gate on a GPU runner (slang-render's cmd input runs a file without arguments; run it with app=true):
the simkit engine's field hashes and step time on this commit and on origin/main, on the same GPU, in fresh
processes. Fails when a hash differs. docs/plans/sims-gas-b2a.md acceptance 1 and 5."""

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

BENCH = r"""
import json, sys, time
import orrunfx
from orrunfx.gas import vk
from orrunfx.gas.settings import Channel, GasSettings, Source
assert orrunfx.__file__.startswith(sys.argv[1]), (orrunfx.__file__, sys.argv[1])
out = {}
for name, dx in (("column_dx04", 0.04), ("column_dx02", 0.02)):
    st = GasSettings(lo=(-1.0, -1.0, 0), hi=(1.0, 1.0, 3.0), dx=dx)
    s = vk.VkGasSolver(st, [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)])
    s.sources = [Source(transform=(0, 0, 0.2, 0, 0, 0, 1), size=(0.2,) * 3,
                        values={"density": 1.0, "temperature": 330.0}, noise=0.5, seed=3)]
    for _ in range(10):
        s.step(1 / 48)
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        s.step(1 / 48)
        ts.append(time.perf_counter() - t)
    ts.sort()
    out[name] = {"median_ms": 1000 * ts[len(ts) // 2], "min_ms": 1000 * ts[0], "tiles": s.grid.n_active}
    s.close()
print("BENCH " + json.dumps(out))
"""


def _run(src: Path, out: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src)}
    code = ("import sys, orrunfx; assert orrunfx.__file__.startswith(sys.argv[1]), orrunfx.__file__; "
            "from orrunfx.gas.index_gate import main; sys.exit(main([sys.argv[2], '--engine', 'vk']))")
    subprocess.run([sys.executable, "-c", code, str(src), str(out)], env=env, check=True)
    with open(out) as f:
        return json.load(f)


def _bench(src: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(src)}
    p = subprocess.run([sys.executable, "-c", BENCH, str(src)], env=env, check=True, capture_output=True, text=True)
    line = [x for x in p.stdout.splitlines() if x.startswith("BENCH ")][-1]
    return json.loads(line[6:])


def main() -> int:
    from orrunfx.gas.index_gate import compare

    tmp = Path(tempfile.mkdtemp(prefix="gas-index-gate-"))
    base = tmp / "main"
    subprocess.run(["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(base), "FETCH_HEAD"], check=True)
    try:
        shutil.copy(HERE.parent / "index_gate.py", base / "src/orrunfx/gas/index_gate.py")  # the gate itself
        here = _run(REPO / "src", tmp / "branch.json")
        ref = _run(base / "src", tmp / "main.json")
        bad = compare(ref, here)
        print("\n".join(bad) if bad else f"HASHES: all {len(here)} scenes agree with main")
        speed = {"main": [], "branch": []}
        for _ in range(2):  # alternate, so drift on the machine hits both
            speed["main"].append(_bench(base / "src"))
            speed["branch"].append(_bench(REPO / "src"))
        print("SPEED " + json.dumps(speed, indent=1))
        for name in speed["main"][0]:
            m = min(r[name]["median_ms"] for r in speed["main"])
            b = min(r[name]["median_ms"] for r in speed["branch"])
            print(f"{name}: main {m:.2f} ms, branch {b:.2f} ms, ratio {b / m:.3f}")
        return 1 if bad else 0
    finally:
        subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(base)], check=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
