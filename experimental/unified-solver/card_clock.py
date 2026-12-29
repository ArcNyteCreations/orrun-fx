# SPDX-License-Identifier: GPL-3.0-or-later
"""Does the card run at full clock while cloth is simulated, and what keeps it there: for the ``cmd`` input of slang-render.yml.

The cloth solver gives the card thousands of tiny jobs with waits between them. An NVIDIA driver takes that for an idle card and leaves
it at a sixth of its clock (seen 12-28 on the RTX 4080: 450 of 3105 MHz, a tunic at 3.5 s a frame, 0.3 s at full clock). While a CUDA
context is open the driver keeps the clock up; Warp's used to be open all the time. The driver brings CUDA along, so opening one needs
nothing installed. A line per way: milliseconds a frame, and the clock while it ran."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from kernel_times import fitted  # noqa: E402  (beside this script)

from orrunfx.core.commands import Engine  # noqa: E402

FRAMES = int(os.environ.get("FRAMES", "24"))
CASES = [tuple(c.split("/")) for c in os.environ.get("CASES", "tunic/woman,layers/man").split(",")]


class Cuda:
    """A CUDA context of the driver's own, held open."""

    def __init__(self):
        self.api = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        dev, self.ctx = ctypes.c_int(), ctypes.c_void_p()
        for got in (self.api.cuInit(0), self.api.cuDeviceGet(ctypes.byref(dev), 0), self.api.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev)):
            if got:
                raise OSError(f"CUDA error {got}")

    def close(self):
        self.api.cuCtxDestroy_v2(self.ctx)


class Clock(threading.Thread):
    """Looks at the card five times a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.seen: list[tuple[str, float, float]] = []
        self.on = True

    def run(self):
        while self.on:
            said = subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, check=False).stdout.strip().split(", ")
            if len(said) == 3:
                self.seen.append((said[0], float(said[1]), float(said[2])))
            time.sleep(0.2)

    def close(self) -> str:
        self.on = False
        self.join()
        if not self.seen:
            return "no nvidia-smi"
        return f"{np.median([c for _, c, _ in self.seen]):.0f} MHz, {np.median([w for _, _, w in self.seen]):.0f} W, {'/'.join(sorted({p for p, _, _ in self.seen}))}"


def play(case, way: str) -> None:
    cuda = Cuda() if way == "CUDA open" else None
    e = Engine()
    e.load_scene(fitted(*case))
    e.step(2)
    clock, times = Clock(), []
    clock.start()
    for _ in range(FRAMES):
        t = time.perf_counter()
        e.step(1)
        times.append(1e3 * (time.perf_counter() - t))
    rounds = float(e.sim.solvers["cloth"].core.b["scal"].to_numpy().view(np.float32)[13]) / (48 * (FRAMES + 2))
    print(f"CLOCK {'/'.join(case)} | {way}: {np.median(times):.0f} ms a frame (quickest {min(times):.0f}, slowest {max(times):.0f}), {clock.close()}, "
          f"{rounds:.1f} rounds a Newton step", flush=True)  # fmt: skip
    e.sim.close()
    if cuda is not None:
        cuda.close()


if __name__ == "__main__":
    for case in CASES:
        for way in ("nothing", "CUDA open", "nothing, again"):
            play(case, way)
    print("END", flush=True)
