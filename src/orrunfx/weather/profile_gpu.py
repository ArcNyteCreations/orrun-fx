# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a storm's time goes on a hardware GPU (slang-render.yml: target=moonhome, app=true,
cmd=src/orrunfx/weather/profile_gpu.py): a grown storm at 200 m and 100 m, Python's profile of its steps."""

from __future__ import annotations

import cProfile
import io
import pstats
import subprocess
import sys
import time
from pathlib import Path


def profile(cell: float, minutes: float, steps: int = 40) -> None:
    from orrunfx.weather import presets, scene
    from orrunfx.weather.vk import VkWeather

    w = presets.build("storm", "weather")
    w.cell = cell
    air = VkWeather(scene.settings_of(w))
    air.reset()
    t = time.perf_counter()
    while air.time < 60.0 * minutes:
        air.step(min(w.cfl * cell / max(air.speeds()[1], 1e-3), 0.1 * cell))
    grow = time.perf_counter() - t
    n = air.steps
    p = cProfile.Profile()
    t = time.perf_counter()
    p.enable()
    for _ in range(steps):
        air.step(0.5 * cell / max(air.speeds()[1], 1e-3))
    p.disable()
    took = time.perf_counter() - t
    print(f"STORM cell {cell:.0f} m: {n} steps in {grow:.1f} s to {minutes:.0f} min; then {1000 * took / steps:.0f} ms a step, "
          f"{air.grid.n_active} tiles, {air.last}", flush=True)
    for key in ("tottime", "cumtime"):
        out = io.StringIO()
        pstats.Stats(p, stream=out).sort_stats(key).print_stats(26)
        print("\n".join(line[:150] for line in out.getvalue().splitlines()[6:]), flush=True)
    air.close()


if __name__ == "__main__":
    if "--local" in sys.argv:
        profile(400.0, 4.0, 4)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(Path(__file__).resolve().parents[3])], check=True)
        profile(200.0, 12.0)
        profile(100.0, 8.0)
