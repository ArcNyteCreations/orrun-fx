# SPDX-License-Identifier: GPL-3.0-or-later
"""Fire checks on a GPU runner (slang-render's cmd input runs a file without arguments): heights, puffing and the candle
(fire_gate), GPU time per kernel, and pictures in the job log (FIRE_SHOT lines, base64 JPEG)."""

from __future__ import annotations

import base64
import io
import math
import subprocess
import sys
import time

import numpy as np

from orrunfx.gas import fire_gate as fg
from orrunfx.gas import vk


def shot(name: str, m: dict, dx: float) -> None:
    from PIL import Image

    def show(p):
        return np.pad(np.clip(p, 0, 1).T[::-1], 2, constant_values=0.5)

    def row(pans):
        h = max(p.shape[0] for p in pans)
        return np.concatenate([np.pad(p, ((h - p.shape[0], 0), (0, 0))) for p in pans], 1)

    fr = sorted(m["frames"])
    d = m["frames"][fr[-1]]
    c = d["flame"].shape[0] // 2
    rows = [row([show((m["frames"][f]["light"] / max(m["light"], 1e-9)) ** 0.45) for f in fr]),
            row([show(p) for p in (d["temperature"][c] / 2200, d["fuel"][c] / 4, d["burnt"][c], d["flame"][c] / 4,
                                   d["density"][c] / 2)])]
    w = max(r.shape[1] for r in rows)
    im = np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]))) for r in rows], 0)
    pic = Image.fromarray((im * 255).astype(np.uint8))
    if pic.width > 1500:
        pic = pic.resize((1500, round(pic.height * 1500 / pic.width)), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    pic.save(b, "JPEG", quality=80)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000):
        print(f"FIRE_SHOT {name} {i // 4000} {s[i:i + 4000]}", flush=True)


def profile(s, steps: int = 6) -> dict:
    """GPU ms per step by kernel: every dispatch submitted alone (so the sum is above a real step's time)."""
    s.r.timing = {}
    try:
        for _ in range(steps):
            s.step(1 / 192)
        return {k: [v[0] / steps, v[1]] for k, v in s.r.timing.items()}
    finally:
        s.r.timing = None


CAMP = dict(q_kw=65.0, size=(0.28, 0.28, 0.0125), box=(0.6, 2.0), noise=1.0, noise_size=0.1)  # as in presets.REAL_FIRES
CASES = {  # fast: the air on voxels twice as large (GasSettings.split); dx is the air's
    "camp_still": dict(**CAMP, dx=0.025, split=True),
    "camp_fast": dict(**CAMP, dx=0.025, split=True, turbulence=2.5),
    "torch_fast": dict(q_kw=5.0, size=(0.065, 0.065, 0.01), dx=0.01, box=(0.3, 1.2), noise=1.0, noise_size=0.03,
                       turbulence=2.5, split=True),
    "wreckage": dict(q_kw=2000.0, size=(1.5, 1.0, 0.05), dx=0.1, box=(3.0, 8.0), noise=1.0, noise_size=0.45, smoke=1.0,
                     turbulence=2.5, split=True),
    "candle": dict(q_kw=0.07, size=(0.004, 0.004, 0.004), dx=0.0025, split=True, box=(0.03, 0.12), shape=0, vorticity=0.0,
                   noise=0.0, smoke=0.0, temperature=900.0),
}
PATCHY = 0.55**0.5  # a patchy bed dies away towards its rim (gas.slang bed_taper): the disc that gives off as much is smaller
SECONDS = {"wreckage": 6.0, "candle": 0.6, "torch_fast": 2.0}


def old_campfire() -> None:
    """The campfire before this (Pyro Preset v4) for its time: burning anywhere hot, 2.5 cm voxels."""
    from orrunfx.gas.settings import Channel, GasSettings, Source

    s = vk.VkGasSolver(GasSettings(lo=(-1, -1, 0), hi=(1, 1, 3), dx=0.025, vorticity=0.4, pad=2, subgrid="deardorff",
                                   scalar_advection="conservative"),
                       [Channel("density"), Channel("temperature", decay=1.2, threshold=0.5), Channel("fuel"),
                        Channel("flame", decay=10.0)])
    s.reactions.append(vk.VkCombustion(max_temperature=1200.0, soot=0.25, expansion=1.0))
    s.forces.append(vk.VkTurbulence(strength=6.0, size=0.12))
    s.sources = [Source(shape=1, transform=(0, 0, 0.08, 0, 0, 0, 1), size=(0.25, 0.25, 0.08),
                        values={"fuel": 1.0, "temperature": 700.0}, noise=0.7, noise_size=0.08)]
    fg.run(s, 1.5)
    report("old_campfire", s, 0.0, "")
    s.close()


def clocks() -> str:
    """The card's clocks and load now: the same step takes several times as long when the card has gone idle."""
    ask = "pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={ask}", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return repr(e)


def report(name: str, s, wall: float, what: str) -> None:
    r = s.r
    for part in range(3):  # three samples with the clocks right after each: they tell a slow card from slow code
        r.submits, r.gpu_ms, r.wait_s = 0, 0.0, 0.0
        t = time.perf_counter()
        for _ in range(20):
            s.step(1 / 192)
        step = (time.perf_counter() - t) / 20 * 1000
        print(f"FIRE {name} sample {part}: {step:.1f} ms a step, GPU {r.gpu_ms / 20:.1f}; {clocks()}", flush=True)
    print(f"FIRE {name} step: {step:.1f} ms = GPU {r.gpu_ms / 20:.1f} + waiting on it {r.wait_s * 50 - r.gpu_ms / 20:.1f} + "
          f"processor {step - r.wait_s * 50:.1f}, {r.submits / 20:.1f} submits", flush=True)
    print(f"FIRE {name}: {what}{s.cg.n_active} tiles, air {s.grid.n_active}, {step:.1f} ms a step, pressure "
          f"{s.last['pressure_iterations']} it, flux {s.last_flux_substeps}, ran {wall:.0f} s", flush=True)
    p = profile(s)
    tot = sum(v[0] for v in p.values())
    print(f"  GPU {tot:.1f} ms a step: " + ", ".join(f"{k} {v[0]:.2f} ({v[1] / 6:.0f}x)" for k, v in
                                                     sorted(p.items(), key=lambda q: -q[1][0])[:14]), flush=True)


def main() -> int:
    old_campfire()
    for name, c in CASES.items():
        t = time.perf_counter()
        s = fg.fire(**c)
        secs = SECONDS.get(name, 4.0)
        m = fg.measure(s, secs, 0.5 * secs, keep=[int(48 * secs * f) - 1 for f in (0.3, 0.5, 0.65, 0.8, 0.9, 1.0)])
        d = 2.0 * math.sqrt(c["size"][0] * c["size"][1]) * (1.128 * PATCHY if c.get("shape", 1) else 1.0)
        report(name, s, time.perf_counter() - t,
               f"height {m['height']:.3f} m (Heskestad {fg.heskestad(c['q_kw'], d):.3f}), {m['hz']:.2f} Hz "
               f"({fg.puffing(d):.2f}), peak {m['peak_k']:.0f} K, light {m['light']:.4f}, {m['steps']} steps, ")
        shot(name, m, s.cg.dx)
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
