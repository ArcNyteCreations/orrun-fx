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
    from PIL import Image  # ty: ignore[import-not-found]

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


PATCHY = 0.55**0.5  # a patchy bed dies away towards its rim (gas.slang bed_taper): the disc that gives off as much is smaller
CASES = {"campfire": 4.0, "torch": 2.0, "wreckage_fire": 6.0, "candle": 0.6}  # preset -> seconds
OFF = 0.25  # how far height and puffing may be from the measured laws


def case(preset: str, turbulence: float | None = None) -> dict:
    """``fire_gate.fire``'s arguments for a preset as it ships (or in livelier or calmer air), fine fire over coarser air."""
    from orrunfx.gas.presets import build

    dom, (src,) = build(preset, "fire", real=True)
    assert dom.combustion == "oxygen" and dom.air == "fast" and (not dom.turbulence or np.isclose(dom.turbulence_size, 2.0 * src.noise_size))
    return dict(q_kw=src.fire_power, size=tuple(src.size), dx=2.0 * dom.voxel_size, box=(dom.hi[0], dom.hi[2]),
                shape=int(src.shape == "box"), temperature=src.temperature, vorticity=dom.vorticity, cooling=dom.cooling,
                smoke=dom.soot, turbulence=dom.turbulence if turbulence is None else turbulence, noise=src.noise, noise_size=src.noise_size, split=True)


def misses(preset: str, m: dict, want_height: float, want_hz: float) -> list[str]:
    """What is off (docs/plans/real-fire.md, Acceptance)."""
    if preset == "candle":
        ok = {"height": 0.02 <= m["height"] <= 0.04, "hottest gas": 1600.0 <= m["peak_k"] <= 2100.0}
    else:
        ok = {"height": abs(m["height"] / want_height - 1.0) <= OFF, "puffing": abs(m["hz"] / want_hz - 1.0) <= OFF}
    return [k for k, good in ok.items() if not good]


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
    # "campfire=1.2,1.6 torch": only these, the first in air stirred by each of these [m/s^2]
    asked = [(n, float(v)) if v else (n, None) for a in sys.argv[1:] for n, _, vs in [a.partition("=")] for v in vs.split(",")]
    if not asked:
        old_campfire()
    bad = 0
    for name, stir in asked or [(n, None) for n in CASES]:
        secs, c = CASES[name], case(name, stir)
        if stir is not None:
            print(f"FIRE_GATE {name} at turbulence {stir}:", flush=True)
        t = time.perf_counter()
        s = fg.fire(**c)
        m = fg.measure(s, secs, 0.5 * secs, keep=[int(48 * secs * f) - 1 for f in (0.3, 0.5, 0.65, 0.8, 0.9, 1.0)])
        d = 2.0 * math.sqrt(c["size"][0] * c["size"][1]) * (1.128 * (PATCHY if c["noise"] >= 1.0 else 1.0) if c["shape"] else 1.0)
        tall, hz = fg.heskestad(c["q_kw"], d), fg.puffing(d)
        report(name, s, time.perf_counter() - t, f"height {m['height']:.3f} m (Heskestad {tall:.3f}), {m['hz']:.2f} Hz "
               f"({hz:.2f}), peak {m['peak_k']:.0f} K, light {m['light']:.4f}, {m['steps']} steps, ")
        off = misses(name, m, tall, hz)
        print(f"FIRE_GATE {name}: {'FAIL ' + ', '.join(off) if off else 'PASS'}", flush=True)
        bad += bool(off)
        shot(name, m, s.cg.dx)
        s.close()
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
