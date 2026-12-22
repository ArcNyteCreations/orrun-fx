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

    rows = []
    for fr in sorted(m["frames"]):
        d = m["frames"][fr]
        c = d["flame"].shape[0] // 2
        pans = [np.clip(d["light"] * 1.5, 0, 1) ** 0.45, d["temperature"][c] / 2200, d["fuel"][c] / 4, d["burnt"][c],
                d["flame"][c] / 4, d["density"][c] / 2]
        im = np.concatenate([np.pad(np.clip(p, 0, 1).T[::-1], 2, constant_values=0.5) for p in pans], 1)
        rows.append(im)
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


CASES = {
    "camp_b1": dict(q_kw=60.0, size=(0.15, 0.15, 0.04), dx=0.0125, box=(0.6, 2.0)),
    "camp_b2": dict(q_kw=60.0, size=(0.15, 0.15, 0.04), dx=0.0125, box=(0.6, 2.0), buoyancy=2.0),
    "camp_coarse": dict(q_kw=60.0, size=(0.15, 0.15, 0.04), dx=0.025, box=(0.6, 2.0), buoyancy=1.0),
    "torch": dict(q_kw=5.0, size=(0.035, 0.035, 0.02), dx=0.004, box=(0.3, 1.2), noise_size=0.02),
    "candle": dict(q_kw=0.07, size=(0.003, 0.003, 0.004), dx=0.0005, box=(0.03, 0.12), shape=0, vorticity=0.0,
                   noise=0.0, smoke=0.0, temperature=900.0),
}


def main() -> int:
    for name, c in CASES.items():
        t = time.perf_counter()
        s = fg.fire(**c)
        secs = 1.5 if name == "candle" else 3.5
        m = fg.measure(s, secs, 0.5 * secs, keep=[int(48 * secs * f) - 1 for f in (0.4, 0.75, 1.0)])
        d = 2.0 * c["size"][0] * (1.128 if c.get("shape", 1) else 1.0)
        wall = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(20):
            s.step(1 / 192)
        step = (time.perf_counter() - t) / 20 * 1000
        print(f"FIRE {name}: height {m['height']:.3f} m (Heskestad {fg.heskestad(c['q_kw'], d):.3f}), {m['hz']:.2f} Hz "
              f"({fg.puffing(d):.2f}), peak {m['peak_k']:.0f} K, {s.grid.n_active} tiles, {step:.1f} ms a step, "
              f"{m['steps']} steps, pressure {s.last['pressure_iterations']} it, ran {wall:.0f} s", flush=True)
        p = profile(s)
        tot = sum(v[0] for v in p.values())
        print(f"  GPU {tot:.1f} ms a step: " + ", ".join(f"{k} {v[0]:.2f} ({v[1] / 6:.0f}x)" for k, v in
                                                         sorted(p.items(), key=lambda q: -q[1][0])[:14]), flush=True)
        shot(name, m, c["dx"])
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
