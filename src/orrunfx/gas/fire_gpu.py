# SPDX-License-Identifier: GPL-3.0-or-later
"""Fire checks on a GPU runner (slang-render's cmd input runs a file without arguments): heights, puffing and the candle
(fire_gate), GPU time per kernel, and pictures in the job log (FIRE_SHOT lines, base64 JPEG)."""

from __future__ import annotations

import base64
import io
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
    plain = vk.Plan.run
    ms: dict = {}

    def one_by_one(self):
        items, self.items = self.items, []
        for it in items:
            self.items = [it]
            r = self.r
            plain_rec(self, r, ms)
        self.items, self.keep = [], []

    def plain_rec(self, r, ms):
        import struct

        kernel, threads, grid, rec = self.items[0]
        if r._arena is None:
            r._arena_n = 256
            r._arena = r.buffer(vk.ARGS * 256)
        r._arena.copy_from_numpy(np.frombuffer(rec, np.uint8).copy())
        c = r.rp.record()
        c.dispatch(r.k[kernel], threads, struct.pack("<QQ", grid, r.addr(r._arena)))
        c.end()
        c.submit()
        a = ms.setdefault(kernel, [0.0, 0])
        a[0] += c.gpu_ms() / steps
        a[1] += 1
        c.free()

    vk.Plan.run = one_by_one
    try:
        for _ in range(steps):
            s.step(1 / 192)
    finally:
        vk.Plan.run = plain
    return ms


CAMP = dict(q_kw=60.0, size=(0.15, 0.15, 0.04), box=(0.6, 2.0))
CASES = {  # fast: the air on voxels twice as large (GasSettings.split); dx is the air's
    "camp_fast": dict(**CAMP, dx=0.025, split=True),
    "camp_patchy": dict(**CAMP, dx=0.025, split=True, noise=1.0, noise_size=0.1),
    "torch_fast": dict(q_kw=5.0, size=(0.035, 0.035, 0.02), dx=0.008, box=(0.3, 1.2), noise_size=0.02, split=True),
    "candle": dict(q_kw=0.07, size=(0.004, 0.004, 0.004), dx=0.002, split=True, box=(0.03, 0.12), shape=0, vorticity=0.0,
                   noise=0.0, smoke=0.0, temperature=900.0),
}
SECONDS = {"candle": 0.6, "torch_fast": 1.2}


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


def report(name: str, s, wall: float, what: str) -> None:
    t = time.perf_counter()
    for _ in range(20):
        s.step(1 / 192)
    step = (time.perf_counter() - t) / 20 * 1000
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
        secs = SECONDS.get(name, 2.5)
        m = fg.measure(s, secs, 0.5 * secs, keep=[int(48 * secs * f) - 1 for f in (0.3, 0.5, 0.65, 0.8, 0.9, 1.0)])
        d = 2.0 * c["size"][0] * (1.128 if c.get("shape", 1) else 1.0)
        report(name, s, time.perf_counter() - t,
               f"height {m['height']:.3f} m (Heskestad {fg.heskestad(c['q_kw'], d):.3f}), {m['hz']:.2f} Hz "
               f"({fg.puffing(d):.2f}), peak {m['peak_k']:.0f} K, light {m['light']:.4f}, {m['steps']} steps, ")
        shot(name, m, s.cg.dx)
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
