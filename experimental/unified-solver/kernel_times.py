# SPDX-License-Identifier: GPL-3.0-or-later
"""How long each of the cloth solver's shaders takes on a dressed, walking person: for the ``cmd`` input of slang-render.yml.

Every dispatch is submitted and timed by itself, so the shares are right while the whole takes longer than in a real run. The fitted
scenes stay in the runner's tool cache for the next look (``FRESH=1`` fits them again)."""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import orrunfx  # noqa: E402, F401  (before numpy: it sets how many threads that uses)

from orrunfx.cloth import costume_gate  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.simkit import vkreplay  # noqa: E402
from orrunfx.solid.core import SolidCore  # noqa: E402

KEPT = Path(os.environ.get("RUNNER_TOOL_CACHE") or ROOT / "slang-out") / "orrunfx-cloth-speed"
FRAMES = int(os.environ.get("FRAMES", "3"))
CASES = [tuple(c.split("/")) for c in os.environ.get("CASES", "tunic/woman,layers/man").split(",")]
names: dict[int, str] = {}  # a shader by its pipeline
took: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])


class OneByOne:
    """Takes the place of a Recording: keeps one recording per dispatch and times each."""

    def __init__(self, rp):
        self.rp, self.parts, self.open = rp, [], True

    def _one(self, name, k, *a, **kw):
        rec = vkreplay.Replay.record(self.rp)
        getattr(rec, name)(k, *a, **kw)
        self.parts.append((names.get(k.handle, "a tree of triangles"), rec.end()))

    def dispatch(self, k, *a, **kw):
        self._one("dispatch", k, *a, **kw)

    def dispatch_indirect(self, k, *a, **kw):
        self._one("dispatch_indirect", k, *a, **kw)

    def barrier(self):
        pass

    def end(self):
        self.open = False
        return self

    def submit(self, wait=True):
        for name, rec in self.parts:
            rec.submit()
            took[name][0] += rec.gpu_ms()
            took[name][1] += 1

    def free(self):
        for _, rec in self.parts:
            rec.free()


def fitted(costume: str, who: str) -> str:
    out = KEPT / f"{costume}-{who}"
    scene = out / f"{costume}-{who}-walk.orrun"
    if os.environ.get("FRESH"):
        shutil.rmtree(out, ignore_errors=True)
    if not scene.exists():
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        r = costume_gate.one(costume, who, out, 0.03, "walk", 0.25)
        print(f"FITTED {costume} {who} in {time.time() - t:.0f} s: {r['faults']}", flush=True)
    return str(scene)


if __name__ == "__main__":
    for costume, who in CASES:
        e = Engine()
        e.load_scene(fitted(costume, who))
        e.step(3)
        core: SolidCore = e.sim.solvers["cloth"].core
        names.update({k.handle: n for n, k in core.k.items()})
        core._drop_recordings()
        core.rp.record = lambda rp=core.rp: OneByOne(rp)
        took.clear()
        e.step(FRAMES)
        whole = sum(ms for ms, _ in took.values())
        print(f"KERNELS {costume} {who}: {whole / FRAMES:.0f} ms a frame one by one, {core.m.n} points", flush=True)
        for name, (ms, n) in sorted(took.items(), key=lambda kv: -kv[1][0])[:24]:
            print(f"KERNEL {costume} {who} {name}: {100 * ms / whole:.1f} %, {ms / FRAMES:.1f} ms a frame, {n / FRAMES:.0f} times, {1e3 * ms / n:.0f} us each", flush=True)
        e.sim.close()
    print("END", flush=True)
