# SPDX-License-Identifier: GPL-3.0-or-later
"""The rising warm bubble of Bryan and Fritsch (2002, Mon. Wea. Rev. 130, 2917), in dry air and in air that is cloud
everywhere: 20 x 10 km, 1000 s. Published on a 100 m grid: dry w max 14.54 m/s and theta' max 2.07 K, moist w max
15.71 m/s. ``python -m orrunfx.weather.benchmark --levels 96``."""

from __future__ import annotations

import argparse

import numpy as np

from . import sounding as S
from .vk import P, PI, QC, QV, TH, Bubble, VkWeather, WeatherSettings

PAPER = {"dry": {"w": 14.54, "theta": 2.07}, "moist": {"w": 15.71}}
SIZE, HEIGHT, WARM = 10_000.0, 10_000.0, 2.0


def solver(moist: bool, levels: int) -> VkWeather:
    dx = HEIGHT / levels
    snd = S.neutral_moist() if moist else S.Sounding(np.array([0.0, 20_000.0]), np.array([300.0, 300.0]), np.zeros(2))
    bubbles = () if moist else (Bubble((0.0, 0.0, 2000.0), (2000.0, 1e9, 2000.0), WARM),)
    w = VkWeather(WeatherSettings(lo=(-SIZE, 0.0, 0.0), hi=(SIZE, 8 * dx, HEIGHT), dx=dx, closed=4 | 8 | 16 | 32,
                                  sounding=snd, sponge=0.0, autoconversion=0.0, evaporate=0.0, subgrid_cv=0.0,
                                  bubbles=bubbles))
    everything = np.argwhere(np.ones(w.grid.tiles_shape, bool)).astype(np.int32)
    w.wanted_tiles = lambda: everything
    w.reset()
    if moist:
        _moist_bubble(w)
    return w


def _moist_bubble(w: VkWeather) -> None:
    """The same buoyancy as the dry bubble's, in saturated air that keeps its total water."""
    w.update_tiles()
    x = w.centres()
    L = np.minimum(1.0, np.hypot(x[:, 0] / 2000.0, (x[:, 2] - 2000.0) / 2000.0))
    warm = WARM * np.cos(0.5 * np.pi * L) ** 2 / 300.0
    th0, qv0, qc0, p, pi = (w.level_values(q) for q in (TH, QV, QC, P, PI))
    total = qv0 + qc0
    still = th0 * (1.0 + qv0 / S.EPS)
    th = th0.copy()
    for _ in range(40):
        th += still * (1.0 + warm) - th * (1.0 + S.q_sat(th * pi, p) / S.EPS)
    qv = S.q_sat(th * pi, p)
    for name, v in (("theta", th - th0), ("qv", qv - qv0), ("qc", total - qv - qc0)):
        w.put(name, np.where(x[:, 3] > 0, v, 0.0))


def run(moist: bool, levels: int = 96, dt: float = 5.0) -> dict:
    w = solver(moist, levels)
    before = sum(w.water().values())
    for _ in range(round(1000.0 / dt)):
        info = w.step(dt)
    v, th = w.grid.values("w"), w.grid.values("theta")
    water = w.water()
    scale = max(abs(water["qv"]), 1.0)
    out = {"case": "moist" if moist else "dry", "levels": levels, "w": float(v.max()), "w_min": float(v.min()),
           "theta": float(th.max()), "theta_min": float(th.min()), "water_drift": abs(sum(water.values()) - before) / scale,
           "pressure_iterations": info["pressure_iterations"]}
    out["paper"] = PAPER[out["case"]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=96)
    ap.add_argument("--dt", type=float, default=5.0)
    a = ap.parse_args()
    for m in (False, True):
        print(run(m, a.levels, a.dt), flush=True)
