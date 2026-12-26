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
- Kleefsman et al. 2005, "A volume-of-fluid based simulation method for wave impact problems", J. Comput. Phys. 206
  (MARIN's experiment, SPHERIC test 2): 0.55 m of water 1.228 m long let go in a 3.22 x 1 m tank against a box;
  pressure on the box's face 21 and 101 mm up. Read off the paper's plots by the PySPH project (BSD 3-clause,
  pysph/examples/db_exp_data.py), as p / (rho g H) against t sqrt(g / H).
"""

from __future__ import annotations

import math

import numpy as np

MARTIN_MOYCE_N2 = np.array([  # (T, Z), n^2 = 2
    (0.41, 1.11), (0.84, 1.22), (1.19, 1.44), (1.43, 1.67), (1.63, 1.89), (1.83, 2.11), (1.98, 2.33), (2.20, 2.56),
    (2.32, 2.78), (2.51, 3.00), (2.65, 3.22), (2.83, 3.44), (2.98, 3.67), (3.11, 3.89), (3.33, 4.11)])
LOBOVSKY_H03 = {0.003: 9144.0, 0.015: 5749.0, 0.030: 4376.0, 0.080: 3015.0}  # Pa, peak medians, H = 0.3 m
PEAKS_BAND = {0.003: (7506.0, 13098.0), 0.015: (5326.0, 6331.0), 0.030: (3979.0, 4962.0), 0.080: (2418.0, 3632.0)}

KLEEFSMAN_P1 = np.array([
    (0.38, 0.014), (0.804, 0.012), (1.228, 0.011), (1.575, 0.03), (1.672, 0.447), (1.678, 0.909), (1.684, 1.435),
    (1.711, 2.022), (1.778, 1.721), (1.948, 1.358), (2.308, 1.08), (2.733, 0.776), (3.157, 0.686), (3.581, 0.641),
    (4.006, 0.586), (4.43, 0.556), (4.854, 0.538), (5.279, 0.527), (5.703, 0.463), (6.127, 0.501), (6.552, 0.515),
    (6.976, 0.512), (7.4, 0.543), (7.824, 0.547), (8.249, 0.551), (8.673, 0.55), (9.097, 0.544), (9.522, 0.511),
    (9.946, 0.486), (10.37, 0.472), (10.795, 0.448), (11.219, 0.424), (11.643, 0.388), (12.068, 0.359),
    (12.492, 0.341), (12.916, 0.314), (13.341, 0.308), (13.765, 0.299), (14.189, 0.295), (14.614, 0.288),
    (15.038, 0.286), (15.462, 0.265), (15.886, 0.256), (16.311, 0.238), (16.735, 0.224), (17.159, 0.224),
    (17.584, 0.218)])
KLEEFSMAN_P3 = np.array([
    (0.291, 0.007), (0.716, 0.005), (1.141, 0.005), (1.565, 0.004), (1.778, 0.596), (1.797, 0.744), (1.816, 0.945),
    (1.934, 1.217), (1.997, 1.107), (2.079, 0.981), (2.338, 0.92), (2.531, 0.776), (2.84, 0.684), (3.265, 0.693),
    (3.69, 0.677), (4.115, 0.61), (4.54, 0.579), (4.965, 0.511), (5.223, 0.454), (5.584, 0.412), (6.009, 0.397),
    (6.434, 0.377), (6.859, 0.4), (7.284, 0.405), (7.709, 0.409), (8.134, 0.42), (8.559, 0.432), (8.984, 0.432),
    (9.409, 0.42), (9.834, 0.403), (10.259, 0.377), (10.683, 0.349), (11.108, 0.319), (11.533, 0.289),
    (11.958, 0.263), (12.383, 0.241), (12.808, 0.221), (13.233, 0.215), (13.658, 0.204), (14.083, 0.215),
    (14.508, 0.205), (14.933, 0.2), (15.358, 0.184), (15.783, 0.159), (16.208, 0.151), (16.633, 0.14),
    (17.058, 0.137), (17.483, 0.131), (17.773, 0.122)])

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
    through the floor, and floor and walls overlap at every edge: a face that ended where the next one starts would
    leave a seam, and a particle pushed out of one's end would land in the other and fall out along it."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h, w = (lo + hi) / 2, (hi - lo) / 2, wall
    zc, zh = (lo[2] - 2 * w + hi[2]) / 2, (hi[2] - lo[2] + 2 * w) / 2
    walls = [((c[0], c[1], lo[2] - w), (h[0] + 2 * w, h[1] + 2 * w, w)),
             ((lo[0] - w, c[1], zc), (w, h[1] + 2 * w, zh)), ((hi[0] + w, c[1], zc), (w, h[1] + 2 * w, zh)),
             ((c[0], lo[1] - w, zc), (h[0] + 2 * w, w, zh)), ((c[0], hi[1] + w, zc), (h[0] + 2 * w, w, zh))]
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


def wall_pressure(c, x_wall: float, heights, y: float | None = None, behind: bool = True) -> np.ndarray:
    """Pressure [Pa] on a wall facing -x at ``x_wall`` at each height: the liquid cells next to the wall, linear in
    z between their centres (at y nearest ``y``; the wall's mean over y if None). 0 where no liquid touches it.
    ``behind`` False: the wall is a box's face, with water past it that does not count."""
    cells, P = c.read_pressure()
    if not len(cells):
        return np.zeros(len(heights))
    ctr = c.cell_centre(cells)
    last = ctr[:, 0] > x_wall - c.dx
    if not behind:
        last &= ctr[:, 0] < x_wall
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


def kleefsman(dx: float, t_end: float = 4.0, dt: float = 1.0 / 240.0, **kw):
    """Kleefsman et al.'s dam break against a box: (samples, 3) of T = t sqrt(g / H) and the pressures on the box's
    face at P1 and P3 [rho g H], and the core. The flow runs towards +x."""
    from .core import FlipCore

    L, W, H, Lw = 3.22, 1.0, 0.55, 1.228
    face, half = L - 0.8245, np.array([0.0805, 0.2015, 0.0805])
    x = seed_box((0, -W / 2, 0), (Lw, W / 2, H), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), **kw)
    # the box stands through the floor, as the tank's walls do (no seam under it)
    box = box_record((face + half[0], 0.0, 0.0), (half[0], half[1], 2 * half[2]))
    c.set_boxes(np.concatenate([tank_boxes((0, -W / 2, 0), (L, W / 2, 1.0)), box[None]]))
    out = []
    for f in range(math.ceil(t_end / dt - 1e-9)):
        c.run(dt)
        p = wall_pressure(c, face, (0.021, 0.101), y=0.0, behind=False)
        out.append(((f + 1) * dt * math.sqrt(9.81 / H), *(p / (float(c.density) * 9.81 * H))))
    return np.array(out), c


def kleefsman_errors(TP: np.ndarray) -> dict:
    """The sim against the experiment: when the water reaches P1 (seconds late, half the first half-peak in both),
    the peak at P1 over the measured one, and the mean pressure at P1 and P3 while the water piles up against the
    box and runs back (T 2.3 to 6) and until the wave returns (T 6 to 16), over the measured means."""
    root = math.sqrt(9.81 / 0.55)

    def arrival(T, p):
        i = int(np.argmax(p >= 0.45))
        return T[i] if p[i] >= 0.45 else np.inf

    out = {"late": float(arrival(TP[:, 0], TP[:, 1]) - arrival(*KLEEFSMAN_P1.T)) / root,
           "peak": float(TP[:, 1].max() / KLEEFSMAN_P1[:, 1].max())}
    for name, ref, col in (("P1", KLEEFSMAN_P1, 1), ("P3", KLEEFSMAN_P3, 2)):
        for part, (a, b) in {"pile": (2.3, 6.0), "back": (6.0, 16.0)}.items():
            m = (TP[:, 0] >= a) & (TP[:, 0] <= b)
            if m.any() and TP[-1, 0] >= b - 0.1:
                out[f"{name} {part}"] = float(TP[m, col].mean() / np.interp(TP[m, 0], *ref.T).mean())
    return out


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
