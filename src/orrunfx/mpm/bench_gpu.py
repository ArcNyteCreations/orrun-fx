# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM Lite on a hardware GPU (slang-render.yml target=runpod, cmd=src/orrunfx/mpm/bench_gpu.py): the tests/mpm
suite on the real driver (the numpy twin, physics gates, checkpoints), then the time a substep takes for a sand
block dropped into a pile at 125k, 1M and 4M particles. Prints MPM_JSON."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def speed(n_target: int) -> dict:
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore

    side = 0.4
    sp = side / round(n_target ** (1 / 3))
    dx = 2 * sp
    g = np.stack(np.meshgrid(*[np.arange(round(side / sp))] * 3, indexing="ij"), -1).reshape(-1, 3)
    x = ((g + 0.5) * sp + [0.3, 0.3, 0.05]).astype(np.float32)
    m = M.resolve("sand")
    size = np.array([1.0, 1.0, 0.6])
    nb = np.ceil((size + 6 * dx) / (4 * dx)).astype(int)
    core = MpmCore(np.full(3, -3 * dx), dx, nb, M.record(m, sp ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x), np.uint32), np.zeros((len(x), 2), np.float32), [M.wave_speed(m)],
                   ground=0.0, ground_mu=0.6, wall_mu=0.3)
    core.run(1 / 24)  # records and warms up
    sub, t0 = 0, time.perf_counter()
    for _ in range(12):
        sub += core.run(1 / 24)
    wall = time.perf_counter() - t0
    out = {"particles": len(x), "dx": dx, "substeps": sub, "ms_per_substep": round(1000 * wall / sub, 3),
           "ms_per_frame": round(1000 * wall / 12, 1), "blocks": core.active_blocks(), "pool_grows": core.grows,
           "finite": bool(np.isfinite(core.read("x")).all())}
    core.close()
    return out


def main() -> int:
    from orrunfx.simkit import device

    dev = device.sim_device()
    out: dict = {"adapter": str(dev.info.adapter_name) if hasattr(dev, "info") else "?"}
    print("adapter", out["adapter"], flush=True)
    py = sys.executable
    subprocess.run([py, "-m", "pip", "install", "-q", "pytest", "pytest-timeout", "scipy"], check=False)
    t = time.perf_counter()
    r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--durations=10", "--timeout=900",
                        str(ROOT / "tests" / "mpm")], cwd=ROOT)
    out["tests"] = {"exit": r.returncode, "seconds": round(time.perf_counter() - t, 1)}
    out["speed"] = []
    for n in (125_000, 1_000_000, 4_000_000):
        try:
            row = speed(n)
        except Exception as e:  # noqa: BLE001 - report and go on
            row = {"particles": n, "error": f"{type(e).__name__}: {e}"}
        print("speed", json.dumps(row), flush=True)
        out["speed"].append(row)
    print("MPM_JSON " + json.dumps(out), flush=True)
    return 0 if out["tests"]["exit"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
