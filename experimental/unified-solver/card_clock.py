# SPDX-License-Identifier: GPL-3.0-or-later
"""Does the card run at full clock while cloth is simulated, and what keeps it there: for the ``cmd`` input of slang-render.yml.

The cloth solver gives the card thousands of tiny jobs with waits between them. An NVIDIA driver takes that for an idle card and leaves
it at a sixth of its clock (seen 12-28 on the RTX 4080: 450 of 3105 MHz, a tunic at 3.5 s a frame). An open CUDA context alone changes
nothing (measured). Here: a little steady work beside the simulation, through CUDA (the driver brings it along, nothing to install) or
through a second Vulkan queue owner, a few per cent of the card's time. A line per way: milliseconds a frame, and the clock while it ran."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import orrunfx  # noqa: E402, F401  (before numpy: it sets how many threads that uses)

import numpy as np  # noqa: E402  # isort: skip

from kernel_times import fitted  # noqa: E402  (beside this script)

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.simkit import awake  # noqa: E402

FRAMES = int(os.environ.get("FRAMES", "12"))
CASES = [tuple(c.split("/")) for c in os.environ.get("CASES", "tunic/woman").split(",")]

# what runs beside the simulation: through what, ms of work, ms of rest
WAYS = {"nothing": None, "as the app does it": None, "CUDA 1 in 10": ("CUDA", 1, 9), "CUDA 1 in 3": ("CUDA", 1, 2), "CUDA all the time": ("CUDA", 1, 0),
        "Vulkan 1 in 10": ("Vulkan", 1, 9), "Vulkan 1 in 3": ("Vulkan", 1, 2), "Vulkan all the time": ("Vulkan", 1, 0), "nothing, again": None}  # fmt: skip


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


class Beside(threading.Thread):
    """Steady work beside the simulation: ``busy`` ms of it, then ``rest`` ms of nothing, over and over."""

    def __init__(self, kind: str, busy: float, rest: float):
        super().__init__(daemon=True)
        self.kind, self.busy, self.rest, self.on = kind, busy, rest, True

    def run(self):
        work = self._cuda() if self.kind == "CUDA" else self._vulkan()
        while self.on:
            t = time.perf_counter()
            while 1e3 * (time.perf_counter() - t) < self.busy and self.on:
                work()
            if self.rest:
                time.sleep(1e-3 * self.rest)

    def _cuda(self):
        c = Cuda()
        at, size = ctypes.c_uint64(), 64 << 20
        assert c.api.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(size)) == 0

        def work():
            c.api.cuMemsetD8_v2(at, ctypes.c_ubyte(1), ctypes.c_size_t(size))
            c.api.cuCtxSynchronize()

        return work

    def _vulkan(self):
        import slangpy as spy

        dev = spy.create_device(type=spy.DeviceType.vulkan)
        n = 1 << 20
        buf = dev.create_buffer(size=4 * n, usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource)
        src = "[shader(\"compute\")][numthreads(64, 1, 1)] void main(uint3 t: SV_DispatchThreadID, RWStructuredBuffer<float> b) { float x = b[t.x]; for (int i = 0; i < 64; i++) x = sin(x + i); b[t.x] = x; }"
        kernel = dev.create_compute_kernel(dev.link_program([m := dev.load_module_from_source("beside", src)], [m.entry_point("main")]))

        def work():
            kernel.dispatch(thread_count=[n, 1, 1], b=buf)
            dev.wait_for_idle()

        return work

    def close(self):
        self.on = False
        self.join()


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
    awake._off = way != "as the app does it"  # (simkit/awake.py)
    beside = Beside(*WAYS[way]) if WAYS[way] else None
    e = Engine()
    e.load_scene(fitted(*case))
    e.step(2)
    if beside is not None:
        beside.start()
        time.sleep(2.0)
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
    if beside is not None:
        beside.close()


if __name__ == "__main__":
    for case in CASES:
        for way in WAYS:
            play(case, way)
    print("END", flush=True)
