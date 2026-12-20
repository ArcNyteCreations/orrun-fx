# SPDX-License-Identifier: GPL-3.0-or-later
"""The water's 4090 gates and look shots in one run (slang-render.yml target=obelisk gpu=4090,
cmd=src/orrunfx/flip/gate_gpu.py; one run, as the owner asks: batch GPU work):

1. Lobovsky et al. 2014 dam break (H = 0.3 m, arXiv:1308.0115): peak far-wall pressure at the sensors 3, 15, 30
   and 80 mm up against their medians (gate: sensor 1 within 20 %, the others reported against the measured band)
   and the impact time t sqrt(g / H).
2. Speed: 1 M particles of the same dam break, ms per substep after warm-up (gate: under 40 ms).
3. Look: src/orrunfx/app/liquid_shot_gpu.py (the app offscreen: Lit and Rendered, far and near, 1 cm cells).

Prints FLIP_GATE lines; exits 1 if a gate fails (the shots still run)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def lobovsky_gate(dx: float) -> bool:
    from orrunfx.flip.gates import LOBOVSKY_H03, PEAKS_BAND, lobovsky

    t0 = time.time()
    peak, when, c = lobovsky(dx, t_end=0.9, dt=1.0 / 1000.0)
    s = math.sqrt(9.81 / 0.3)
    for h in sorted(peak):
        lo, hi = PEAKS_BAND[h]
        print(f"FLIP_GATE lobovsky dx={dx} sensor={h * 1000:.0f}mm peak={peak[h]:.0f}Pa median={LOBOVSKY_H03[h]:.0f} "
              f"band=({lo:.0f},{hi:.0f}) err={peak[h] / LOBOVSKY_H03[h] - 1:+.2f} t*={when[h] * s:.2f}", flush=True)
    h1 = min(peak)
    ok = abs(peak[h1] / LOBOVSKY_H03[h1] - 1) < 0.20
    print(f"FLIP_GATE lobovsky {'PASS' if ok else 'FAIL'} particles={c.n} unconverged={c.unconverged} "
          f"time={time.time() - t0:.0f}s", flush=True)
    return ok


def speed_gate(n_target: int = 1_000_000) -> bool:
    import numpy as np

    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box, tank_boxes

    L, W, H, Lw = 1.61, 0.6, 0.3, 0.6
    dx = (Lw * W * H * 8 / n_target) ** (1 / 3)  # 8 particles a cell
    x = seed_box((0, 0, 0), (Lw, W, H), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x))
    c.set_boxes(tank_boxes((0, 0, 0), (L, W, 0.8)))
    for _ in range(6):
        c.run(1 / 24)
    c.read("flag")  # waits for the GPU
    subs, t0 = 0, time.perf_counter()
    for _ in range(12):
        subs += c.run(1 / 24)
    c.read("flag")  # waits for the GPU
    ms = 1000 * (time.perf_counter() - t0) / max(subs, 1)
    ok = ms < 40.0
    print(f"FLIP_GATE speed {'PASS' if ok else 'FAIL'} particles={c.n} dx={dx:.4f} ms_per_substep={ms:.1f} "
          f"substeps={subs} cg_iters={c.last_iters} blocks={c.active_blocks()}", flush=True)
    return ok


def main() -> int:
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    ok = True
    for name, fn in (("lobovsky", lambda: lobovsky_gate(float(os.environ.get("FLIP_LOBOVSKY_DX", "0.005")))),
                     ("speed", speed_gate)):
        try:
            ok = fn() and ok
        except Exception as e:  # noqa: BLE001 - report and go on to the next gate and the shots
            print(f"FLIP_GATE {name} ERROR {type(e).__name__}: {e}", flush=True)
            ok = False
    shot = subprocess.run([sys.executable, str(ROOT / "src/orrunfx/app/liquid_shot_gpu.py")],
                          env={**os.environ, "ORRUNFX_SHOT_LOCAL": "1"}, check=False)
    return 0 if ok and shot.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
