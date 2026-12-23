# SPDX-License-Identifier: GPL-3.0-or-later
"""Burning with oxygen against measured fires (docs/PYRO.md "Burning with oxygen").

- Flame height: Heskestad's L = 0.235 Q^(2/5) - 1.02 D (Q in kW, D the bed's equivalent diameter in metres), the height
  a turbulent flame's glow reaches half of the time.
- Puffing: f = 1.5 / sqrt(D) Hz (Cetegen and Ahmed 1993; Trefethen and Panton).
- Candle: luminous part 2 to 4 cm, hottest gas 1600 to 2100 K.
"""

from __future__ import annotations

import math

import numpy as np

from .settings import GasSettings, Source, burning_channels
from .vk import VkGasSolver, VkOxygenCombustion, VkTurbulence

LUM_K = 25690.0  # c2 / 560 nm: visible light of soot goes as exp(-LUM_K / T) (Wien)
SOOT_K = 8.75  # 1/m per ppm of soot at 560 nm (6 pi E(m) / wavelength, E(m) = 0.26)


def heskestad(q_kw: float, d: float) -> float:
    return 0.235 * q_kw**0.4 - 1.02 * d


def puffing(d: float) -> float:
    return 1.5 / math.sqrt(d)


def fire(q_kw: float, size, dx: float, box, *, shape: int = 1, temperature: float = 900.0, buoyancy: float = 1.0,
         vorticity: float = 0.2, smoke: float = 0.2, turbulence: float = 0.0, noise: float = 0.3,
         noise_size: float = 0.05, split: bool = False, detail: float = 1.0,
         cooling: float = 0.0, light_gas: bool = True, **burning) -> VkGasSolver:
    ch = burning_channels(cooling=cooling)
    s = VkGasSolver(GasSettings(lo=(-box[0], -box[0], 0.0), hi=(box[0], box[0], box[1]), dx=dx, buoyancy=buoyancy,
                                vorticity=vorticity, scalar_advection="conservative", subgrid="deardorff",
                                molecular=True, pad=1, split=split, detail=detail, light_gas=light_gas), ch)
    s.reactions.append(VkOxygenCombustion(soot=smoke, **burning))
    if turbulence:
        s.forces.append(VkTurbulence(strength=turbulence, size=2.0 * noise_size))
    s.sources = [Source(shape=shape, transform=(0.0, 0.0, size[2], 0.0, 0.0, 0.0, 1.0), size=size,
                        values={"temperature": temperature}, fire_power=q_kw, noise=noise, noise_size=noise_size)]
    return s


def dense(s, names) -> tuple[dict, np.ndarray]:
    g = s.cg
    t = g.active_tiles()
    lo = t.min(0)
    dim = (t.max(0) - lo + 1) * 8
    out = {}
    for name in names:
        a = np.zeros(dim, np.float32)
        for q, b in zip((t - lo) * 8, g.tile_values(name).reshape(-1, 8, 8, 8), strict=True):
            a[q[0]:q[0] + 8, q[1]:q[1] + 8, q[2]:q[2] + 8] = b
        out[name] = a
    return out, g.origin + lo * 8 * g.dx


def picture(soot: np.ndarray, kelvin: np.ndarray, dx: float) -> np.ndarray:
    """Luminance of the flame seen along x (1 = an opaque sheet of soot at 1800 K), indexed [y, z]."""
    k = SOOT_K * soot * dx
    lum = np.exp(-LUM_K * (1.0 / np.maximum(kelvin, 300.0) - 1.0 / 1800.0))
    out = np.zeros(soot.shape[1:], np.float32)
    for i in range(len(soot)):
        out = out * np.exp(-k[i]) + lum[i] * (1.0 - np.exp(-k[i]))
    return out


def run(s, seconds: float, fps: float = 48.0, max_steps: int = 16, each=None) -> None:
    for fr in range(int(round(seconds * fps))):
        n = min(max_steps, max(1, math.ceil(s.max_speed() / fps / s.grid.dx)))
        for _ in range(n):
            s.step(1.0 / fps / n)
        if each is not None:
            each(fr, n)


def measure(s, seconds: float, settle: float, fps: float = 48.0, bright: float = 0.1, keep=()) -> dict:
    """Flame height (reached half the time after ``settle`` s; a flame is what glows at least ``bright`` times the
    brightest spot of a usual frame), puffing frequency, peaks and kept frames."""
    glow, light, frames, peak, steps = [], [], {}, 0.0, 0

    def each(fr, n):
        nonlocal peak, steps
        steps += n
        d, o = dense(s, ("flame", "temperature"))
        im = picture(d["flame"], d["temperature"] + s.s.ambient, s.cg.dx)
        if fr >= settle * fps:
            glow.append((o[2], im.max(0)))
            light.append(float(im.sum()))
            peak = max(peak, float(d["temperature"].max()) + s.s.ambient)
        if fr in keep:
            d2, _ = dense(s, ("fuel", "burnt", "density"))
            frames[fr] = {"light": im, "origin": o, **d, **d2}

    run(s, seconds, fps, each=each)
    f = 0.0
    top = float(np.median([g.max() for _, g in glow])) if glow else 0.0
    tops = []
    for z, g in glow:
        rows = np.nonzero(g > max(bright * top, 1e-9))[0]
        tops.append(z + (rows[-1] + 1) * s.cg.dx if len(rows) else 0.0)
    if len(light) > 16:
        x = np.asarray(tops) - np.mean(tops)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 4 * len(x)))
        fr = np.fft.rfftfreq(4 * len(x), 1.0 / fps)
        ok = fr > 0.7
        f = float(fr[ok][np.argmax(spec[ok])])
    return {"height": float(np.median(tops)) if tops else 0.0, "hz": f, "peak_k": peak, "light": top, "steps": steps,
            "frames": frames}
