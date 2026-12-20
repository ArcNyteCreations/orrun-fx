# SPDX-License-Identifier: GPL-3.0-or-later
"""Measured gates for the liquid solver (docs/LIQUID.md, "Gates"): scene builders and measures shared by the CPU
tests (tests/flip, lavapipe) and the 4090 run (``flip/gate_gpu.py``), which runs the same gates finer.

References:
- Martin and Moyce 1952, "An experimental study of the collapse of liquid columns on a rigid horizontal plane",
  Phil. Trans. R. Soc. A 244: Table 2 (n^2 = 2: a column a wide and 2a high), surge front Z = z / a against
  T = n t sqrt(g / a), as tabulated by Koshizuka and Oka 1996 (Nucl. Sci. Eng. 123).
- Lobovsky et al. 2014, "Experimental investigation of dynamic pressure loads during dam break", J. Fluids
  Struct. 48 (arXiv:1308.0115): tank 1.61 x 0.15 m, column 0.6 m long, H = 0.3 m; peak pressure medians over 100
  runs on the far wall at 3, 15, 30 and 80 mm: 9144, 5749, 4376, 3015 Pa (2.5-97.5 % bands in PEAKS_BAND).
"""

from __future__ import annotations

import math

import numpy as np

MARTIN_MOYCE_N2 = np.array([  # (T, Z), n^2 = 2
    (0.41, 1.11), (0.84, 1.22), (1.19, 1.44), (1.43, 1.67), (1.63, 1.89), (1.83, 2.11), (1.98, 2.33), (2.20, 2.56),
    (2.32, 2.78), (2.51, 3.00), (2.65, 3.22), (2.83, 3.44), (2.98, 3.67), (3.11, 3.89), (3.33, 4.11)])
LOBOVSKY_H03 = {0.003: 9144.0, 0.015: 5749.0, 0.030: 4376.0, 0.080: 3015.0}  # Pa, peak medians, H = 0.3 m
PEAKS_BAND = {0.003: (7506.0, 13098.0), 0.015: (5326.0, 6331.0), 0.030: (3979.0, 4962.0), 0.080: (2418.0, 3632.0)}


def seed_box(lo, hi, spacing: float, seed: int = 0) -> np.ndarray:
    """One particle at a random place in each cell of a lattice ``spacing`` apart through the box."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    n = np.maximum(np.floor((hi - lo) / spacing + 1e-9).astype(np.int64), 1)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    x = lo + (hi - lo - n * spacing) / 2 + (g.astype(np.float64) + 0.5) * spacing
    return x + np.random.default_rng(seed).uniform(-0.5, 0.5, x.shape) * spacing


def box_record(centre, half, vel=(0, 0, 0), feels: bool = False, body: int = 0) -> np.ndarray:
    r = np.zeros(24, np.float32)
    r[0:3], r[6], r[7:10], r[10:13] = centre, 1.0, half, vel
    r[19], r[20] = 1.0 if feels else 0.0, body
    return r


def tank_boxes(lo, hi, wall: float = 0.1) -> np.ndarray:
    """An open-top tank lo .. hi: floor and four walls ``wall`` thick, outside the box. The walls reach down
    through the floor, so no wall's bottom face lies along the floor's top (a particle in that seam would be pushed
    from one into the other)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h, w = (lo + hi) / 2, (hi - lo) / 2, wall
    zc, zh = (lo[2] - 2 * w + hi[2]) / 2, (hi[2] - lo[2] + 2 * w) / 2
    walls = [((c[0], c[1], lo[2] - w), (h[0], h[1], w)),
             ((lo[0] - w, c[1], zc), (w, h[1] + 2 * w, zh)), ((hi[0] + w, c[1], zc), (w, h[1] + 2 * w, zh)),
             ((c[0], lo[1] - w, zc), (h[0], w, zh)), ((c[0], hi[1] + w, zc), (h[0], w, zh))]
    return np.stack([box_record(p, e) for p, e in walls])


def front(x: np.ndarray, flags: np.ndarray, dx: float, floor: float = 0.0, q: float = 99.5) -> float:
    """Surge front: the ``q`` percentile of x of the water (spray too: the thin tip) within one cell of the floor."""
    m = (flags != 2) & (x[:, 2] < floor + dx)
    return float(np.percentile(x[m, 0], q)) if m.any() else 0.0


def martin_moyce(dx: float, a: float = 0.2, frames: int = 24, fps: float = 60.0, width_cells: int = 4, **kw):
    """Dam break of a column a wide, 2a high in a channel; returns (T, Z) of the front each frame and the core."""
    from .core import FlipCore

    L = 6.0 * a
    w = width_cells * dx
    x = seed_box((0, 0, 0), (a, w, 2 * a), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), **kw)
    c.set_boxes(tank_boxes((0, 0, 0), (L, w, 3 * a)))
    out = []
    for f in range(frames):
        c.run(1.0 / fps)
        t = (f + 1) / fps
        T = math.sqrt(2.0) * t * math.sqrt(9.81 / a)
        out.append((T, front(c.read("x"), c.read("flag"), dx) / a))
    return np.array(out), c


def front_error(TZ: np.ndarray, max_delay: float = 0.3) -> tuple[float, float]:
    """Largest relative error of the front against Martin and Moyce over the measured T range, and the start delay
    used: the experiment's T counts from when the gate began to lift, and a column that is not yet free runs late,
    so the error is the smallest over a start delay 0 .. ``max_delay`` (T 0.3 is 10 ms at their 5.7 cm column).
    An inviscid sim with a slip floor runs ahead of the experiment without it (12-13 % at dx a/20)."""
    ref = MARTIN_MOYCE_N2
    best = (np.inf, 0.0)
    for d in np.arange(0.0, max_delay + 1e-9, 0.05):
        T = TZ[:, 0] + d
        m = (T >= ref[0, 0]) & (T <= ref[-1, 0])
        z = np.interp(T[m], ref[:, 0], ref[:, 1])
        e = float(np.max(np.abs(TZ[m, 1] - z) / z))
        if e < best[0]:
            best = (e, float(d))
    return best


def wall_pressure(c, x_wall: float, heights, y: float | None = None) -> np.ndarray:
    """Pressure [Pa] on a wall facing -x at ``x_wall`` at each height: the liquid cells next to the wall, linear in
    z between their centres (at y nearest ``y``; the wall's mean over y if None). 0 where no liquid touches it."""
    cells, P = c.read_pressure()
    if not len(cells):
        return np.zeros(len(heights))
    ctr = c.cell_centre(cells)
    last = ctr[:, 0] > x_wall - c.dx
    if not last.any():
        return np.zeros(len(heights))
    ctr, P = ctr[last], P[last]
    if y is not None:
        ys = np.unique(ctr[:, 1])
        keep = np.isclose(ctr[:, 1], ys[np.argmin(np.abs(ys - y))])
        ctr, P = ctr[keep], P[keep]
    zs = np.unique(ctr[:, 2])
    pz = np.array([P[ctr[:, 2] == z].mean() for z in zs])
    return np.array([float(np.interp(h, zs, pz, left=pz[0], right=0.0)) if zs[0] - c.dx < h < zs[-1] + c.dx else 0.0
                     for h in heights])


def lobovsky(dx: float, t_end: float = 0.8, dt: float = 1.0 / 500.0, **kw):
    """Lobovsky et al.'s dam break (H = 0.3 m): the peak far-wall pressure at each sensor height and its time."""
    from .core import FlipCore

    L, W, H, Lw = 1.61, 0.15, 0.3, 0.6
    x = seed_box((0, 0, 0), (Lw, W, H), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), **kw)
    c.set_boxes(tank_boxes((0, 0, 0), (L, W, 0.8)))
    hs = sorted(LOBOVSKY_H03)
    peak, when = np.zeros(len(hs)), np.zeros(len(hs))
    t = 0.0
    while t < t_end - 1e-9:
        c.run(dt)
        t += dt
        p = wall_pressure(c, L, hs)
        up = p > peak
        peak[up], when[up] = p[up], t
    return dict(zip(hs, peak, strict=True)), dict(zip(hs, when, strict=True)), c
