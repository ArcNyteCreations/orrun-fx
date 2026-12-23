# SPDX-License-Identifier: GPL-3.0-or-later
"""The raindrops and snowflakes near the camera, one by one (docs/WEATHER.md). They keep no state: every drop is a pure
function of the shot's time, so any frame can be drawn first and always gives the same drops.

- Raindrop sizes: Marshall and Palmer 1948, N(D) = N0 exp(-L D), L = 4.1 R^-0.21 per mm; speeds: Atlas, Srivastava
  and Sekhon 1973, v = 9.65 - 10.3 exp(-0.6 D). Snowflakes: Gunn and Marshall 1958 sizes (of the melted drop), flake
  size and mass from Locatelli and Hobbs 1974 (aggregates: m = 0.037 D^1.9 mg), about 1 m/s with a flutter.
- N0 is scaled so that the drops of every size together carry exactly the asked rate.
- A drop is drawn while it is big enough on screen to be seen (its distance under ``REACH`` times its size); all
  the rest, and all that is further off, is the haze ``extinction`` gives.

The air is tiled with copies of one box of drops, B metres a side, that falls and drifts with the wind: drop i is at
``(home + velocity t) mod B`` in each copy. Different sizes use different boxes. When the rate changes, drops come or
go and the others stay on their way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_area = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # (its name before numpy 2)
REACH = {"rain": 4000.0, "snow": 1500.0}  # a drop is drawn this many of its sizes away (1 mm: 4 m)
SIZES = {"rain": np.array([0.4, 0.7, 1.0, 1.4, 1.9, 2.6, 3.5, 5.0, 8.0]),
         "snow": np.array([0.8, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0, 20.0, 30.0, 40.0])}  # edges of the size classes [mm]
MAX_DROPS = 60_000
LENS = {"rain": 300.0, "snow": 80.0}  # nearer than this many of its sizes a drop is on the lens
BIG = 4.0  # splashes [1/m^2/s] for every mm/h
SPLASH_LIFE, SPLASH_CELL = 0.12, 0.15  # [s], [m]
FAR = 4000.0  # [m] this far from the world's middle no drops are drawn: what falls there is another place's weather, and
# 32-bit positions are too coarse for millimetre drops
LEAST = 1e-3  # mm/h: less than this is nothing falling
BOX_DROPS = 40_000  # drops of a class in one box when it falls HEAVY
HEAVY = {"rain": 50.0, "snow": 5.0}  # mm/h
USUAL = {"rain": 5.0, "snow": 2.0}  # mm/h: the rate whose sizes the drops of a class have


def rain_speed(D):
    """Fall speed [m/s] of a raindrop of diameter D [mm] (Atlas et al. 1973)."""
    return np.maximum(9.65 - 10.3 * np.exp(-0.6 * np.asarray(D, np.float64)), 0.1)


def snow_speed(D):
    """Fall speed [m/s] of an unrimed aggregate of diameter D [mm] (Locatelli and Hobbs 1974: 0.8 D^0.16)."""
    return 0.8 * np.asarray(D, np.float64) ** 0.16


def flake_mass(D):
    """Mass [kg] of an aggregate of diameter D [mm] (Locatelli and Hobbs 1974)."""
    return 0.037e-6 * np.asarray(D, np.float64) ** 1.9


def drop_mass(D):
    return math.pi / 6.0 * 1000.0 * (np.asarray(D, np.float64) * 1e-3) ** 3


def spectrum(kind: str, rate: float):
    """(diameters [mm], number per m^3 per mm, mass [kg], speed [m/s]) for ``rate`` mm of water an hour, scaled so the
    whole spectrum carries that rate."""
    D = np.linspace(0.1, 8.0 if kind == "rain" else 40.0, 1600)
    if kind == "rain":
        n = np.exp(-4.1 * rate**-0.21 * D)
        m, v = drop_mass(D), rain_speed(D)
    else:
        m, v = flake_mass(D), snow_speed(D)
        melted = (6.0 * m / (math.pi * 1000.0)) ** (1.0 / 3.0) * 1e3
        n = np.exp(-2.55 * rate**-0.48 * melted) * np.gradient(melted, D)
    flux = float(_area(n * m * v, D))  # kg/m^2/s
    return D, n * (rate / 3600.0) / flux, m, v


def extinction(kind: str, rate: float) -> float:
    """How fast light is lost through the falling drops [1/m] (geometric optics: twice their cross-section)."""
    if rate < LEAST:
        return 0.0
    D, n, _, _ = spectrum(kind, rate)
    fill = 1.0 if kind == "rain" else 0.35  # an aggregate's branches cover about a third of its disc
    return float(_area(n * 2.0 * fill * math.pi / 4.0 * (D * 1e-3) ** 2, D))


@dataclass
class Drops:
    kind: str
    pos: np.ndarray  # (n, 3) at the frame's time
    vel: np.ndarray  # (n, 3) m/s
    size: np.ndarray  # diameter [m]
    index: np.ndarray  # stable id


def _copies(R: float, B: float, f, half_angle: float):
    """The copies of a box ``B`` wide (whole steps from the camera) with something in the view cone within ``R``."""
    k = np.arange(math.floor(-R / B), math.ceil(R / B))
    k = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    mid, half = (k + 0.5) * B, 0.5 * 3.0**0.5 * B
    ok = np.linalg.norm(np.maximum(np.abs(mid) - 0.5 * B, 0.0), axis=1) < R
    if f is not None and half_angle < 0.5 * math.pi:
        on = mid @ f
        off = np.linalg.norm(mid - on[:, None] * f, axis=1)
        side = off * math.cos(half_angle) - on * math.sin(half_angle)  # how far outside the cone
        ok &= side < half + 0.25 / max(math.sin(half_angle), 0.1)
    return k[ok]


def falling(kind: str, rate: float, wind: tuple[float, float], t: float, eye, forward=None, half_angle: float = math.pi,
            seed: int = 0, cap: int = MAX_DROPS, reach: float = 1.0) -> Drops:
    """The drops in sight at time ``t``. ``forward`` and ``half_angle``: only those in that cone round the view.
    ``reach`` scales how far they are drawn; past ``cap`` it shrinks for all of them alike."""
    empty = Drops(kind, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64))
    if rate < LEAST:
        return empty
    eye = np.asarray(eye, np.float64)
    D, n, m, v = spectrum(kind, rate)
    _, usual, _, _ = spectrum(kind, USUAL[kind])
    edges = SIZES[kind]
    parts = []
    cone = 1.0 if forward is None else 0.5 * (1.0 - math.cos(min(half_angle, math.pi)))
    f = None if forward is None else np.asarray(forward, np.float64) / np.linalg.norm(forward)

    # Sizes inside a class are drawn from the usual spectrum, whatever the rate; how many there are makes up the rate
    grids = [np.linspace(edges[b], edges[b + 1], 65) for b in range(len(edges) - 1)]
    pdfs = [np.interp(g, D, usual) for g in grids]
    per_drop = [_area(w * np.interp(g, D, m * v), g) / _area(w, g) for g, w in zip(grids, pdfs, strict=True)]

    def density(n):  # drops per m^3 of every class
        return [float(_area(np.interp(g, D, n * m * v), g) / k) for g, k in zip(grids, per_drop, strict=True)]

    dens, heavy = density(n), density(spectrum(kind, HEAVY[kind])[1])
    expect = sum(d * 4.0 / 3.0 * math.pi * (REACH[kind] * edges[b + 1] * 1e-3 * reach) ** 3 * cone for b, d in enumerate(dens))
    if expect > cap:
        reach *= (cap / expect) ** (1.0 / 3.0)
    for b, d in enumerate(dens):
        R = REACH[kind] * edges[b + 1] * 1e-3 * reach
        # the box is the same for every rate and view, so nothing jumps when they change
        B = min(2.0 * REACH[kind] * edges[b + 1] * 1e-3, (BOX_DROPS / heavy[b]) ** (1.0 / 3.0))
        rng = np.random.default_rng((seed, b, 77))
        N = int(d * B**3 + rng.random())
        if N <= 0:
            continue
        u = rng.random((N, 8))  # row by row: more rain adds drops and leaves the others where they are
        home = u[:, :3] * B
        g, w = grids[b], pdfs[b]
        c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]))])
        size = np.interp(u[:, 3] * c[-1], c, g)
        fall = rain_speed(size) if kind == "rain" else snow_speed(size) * (0.8 + 0.4 * u[:, 4])
        vel = np.stack([np.full(N, float(wind[0])), np.full(N, float(wind[1])), -fall], 1)
        p = home + vel * t
        if kind == "snow":  # flakes swing as they fall
            a, k, ph = 0.02 + 0.05 * u[:, 5], 2.0 + 4.0 * u[:, 6], u[:, [7, 4]] * 2.0 * math.pi
            p[:, 0] += a * np.sin(k * t + ph[:, 0])
            p[:, 1] += a * np.sin(1.13 * k * t + ph[:, 1])
            vel[:, 0] += a * k * np.cos(k * t + ph[:, 0])
            vel[:, 1] += 1.13 * a * k * np.cos(1.13 * k * t + ph[:, 1])
        at = np.floor((p - eye) / B).astype(np.int64)
        q0 = p - eye - at * B  # in the copy of the box that starts at the camera
        far = REACH[kind] * size * 1e-3 * reach
        for k in _copies(R, B, f, half_angle):
            q = q0 + k * B
            r2 = np.einsum("ij,ij->i", q, q)
            keep = np.flatnonzero((r2 < far**2) & (r2 > 0.12**2))
            if f is not None:
                keep = keep[(q[keep] @ f) > np.sqrt(r2[keep]) * math.cos(min(half_angle, math.pi)) - 0.25]
            c = (k - at[keep]) & 15  # which copy of the box, counted in the world
            index = keep + (((c[:, 0] << 8) + (c[:, 1] << 4) + c[:, 2]) << 28) + (b << 40)
            parts.append((q[keep] + eye, vel[keep], size[keep] * 1e-3, index))
    if not parts:
        return empty
    return Drops(kind, *(np.concatenate([x[k] for x in parts]) for k in range(4)))


def under_cover(d: Drops, height: np.ndarray, lo_xy, cell: float) -> np.ndarray:
    """Which drops could not be there: under the ground, or with something above them in the way they came."""
    ny, nx = height.shape
    top = float(height.max())
    n = len(d.pos)
    hidden = np.zeros(n, bool)
    if not n:
        return hidden

    def read(x, y):
        i, j = np.floor((x - lo_xy[0]) / cell).astype(np.int64), np.floor((y - lo_xy[1]) / cell).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
        return np.where(ok, height[np.clip(j, 0, ny - 1), np.clip(i, 0, nx - 1)], -np.inf)

    z = d.pos[:, 2]
    hidden |= z < read(d.pos[:, 0], d.pos[:, 1])
    lean = d.vel[:, :2] / np.maximum(-d.vel[:, 2:3], 0.1)
    steps = 24
    for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
        up = np.maximum(top - z, 0.0) * s
        x = d.pos[:, :2] - lean * up[:, None]
        hidden |= (up > 0.0) & (z + up < read(x[:, 0], x[:, 1]) - 1e-3)
    return hidden


def _noise(*ints) -> np.ndarray:
    """0..1 from whole numbers, the same every time."""
    h = np.zeros(np.broadcast_shapes(*(np.shape(i) for i in ints)), np.uint64)
    for i in ints:
        h = (h ^ (np.asarray(i, np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(29)
    return (h >> np.uint64(11)).astype(np.float64) / 2.0**53


def splashes(w: dict, eye, forward, half_angle: float, reach: float = 9.0) -> Drops:
    """The crowns of droplets that raindrops throw up where they land, within ``reach`` metres: big drops (over some
    1.5 mm, about ``BIG`` a square metre a second for every mm/h) each fling a ring of droplets a few centimetres up
    (speeds after Allen 1988: about a fifth of the drop's own)."""
    none = Drops("rain", np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64))
    if w["rain"] < LEAST or "height" not in w:
        return none
    eye, f = np.asarray(eye, float), np.asarray(forward, float) / np.linalg.norm(forward)
    s = SPLASH_CELL
    lo, hi = np.floor((eye[:2] - reach) / s).astype(int), np.ceil((eye[:2] + reach) / s).astype(int)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"))
    seed, turn = w["seed"], w["time"] / SPLASH_LIFE + _noise(w["seed"], i, j)
    n = np.floor(turn).astype(np.int64)
    k = _noise(seed + 1, i, j, n) < BIG * w["rain"] * SPLASH_LIFE * s * s
    i, j, n, age = i[k], j[k], n[k], ((turn - n) * SPLASH_LIFE)[k]
    x, y = (i + _noise(seed + 2, i, j, n)) * s, (j + _noise(seed + 3, i, j, n)) * s
    h, cell, (x0, y0) = w["height"], w["cell"], w["lo_xy"]
    a, b = np.floor((x - x0) / cell).astype(int), np.floor((y - y0) / cell).astype(int)
    on = (a >= 0) & (b >= 0) & (a < h.shape[1]) & (b < h.shape[0])
    z = np.where(on, h[np.clip(b, 0, h.shape[0] - 1), np.clip(a, 0, h.shape[1] - 1)], h[0, 0] if w["flat"] else np.nan)
    p = np.stack([x, y, z], 1)
    q = p - eye
    r = np.linalg.norm(q, axis=1)
    k = np.isfinite(z) & (r < reach) & (q @ f > r * math.cos(min(half_angle, math.pi)) - 0.1)
    came = Drops("rain", p[k] + [0.0, 0.0, 2e-3], np.tile([*w["wind"], -7.0], (int(k.sum()), 1)), r[k], n[k])
    k = np.flatnonzero(k)[~under_cover(came, h, (x0, y0), cell)]
    if not len(k):
        return none
    m = np.arange(8)[None]
    i, j, n, t = i[k, None], j[k, None], n[k, None], age[k, None]
    round_ = 2.0 * math.pi * (m + _noise(seed + 4, i, j, n, m)) / 8.0
    out, up = 0.3 + 0.5 * _noise(seed + 5, i, j, n, m), 0.35 + 0.6 * _noise(seed + 6, i, j, n, m)
    pos = np.stack([out * np.cos(round_) * t, out * np.sin(round_) * t, up * t - 4.905 * t * t], -1)
    vel = np.stack([out * np.cos(round_), out * np.sin(round_), np.broadcast_to(up - 9.81 * t, out.shape)], -1)
    size = (0.4 + 0.7 * _noise(seed + 7, i, j, n, m)) * 1e-3
    keep = pos[..., 2] > 0.0
    index = (((i & 0xFFFF) << 24) + ((j & 0xFFFF) << 8) + m + (1 << 50))[keep]
    return Drops("rain", (pos + p[k][:, None])[keep], vel[keep], size[keep], index)


def in_sight(w: dict, eye, forward, half_angle: float, cap: int = MAX_DROPS, bold: float = 1.0) -> list[Drops]:
    """The rain and snow of ``w`` (solvers.weather.WeatherSolver.view) in the view cone, without the drops that a roof or
    the ground keeps out, and the splashes where rain lands. ``bold``: raindrops this many times their size, seen from
    as much further off. Drops on the lens, that would hide the scene, are left out."""
    out = []
    if np.linalg.norm(eye) > FAR:
        return out
    for kind in ("rain", "snow"):
        if w[kind] < LEAST:
            continue
        big = bold if kind == "rain" else 1.0
        d = falling(kind, w[kind], w["wind"], w["time"], eye, forward, half_angle, w["seed"], cap, big)
        keep = np.linalg.norm(d.pos - eye, axis=1) > LENS[kind] * big * d.size
        d = Drops(kind, d.pos[keep], d.vel[keep], d.size[keep] * big, d.index[keep])
        if "height" in w and len(d.pos):
            keep = ~under_cover(d, w["height"], w["lo_xy"], w["cell"])
            d = Drops(kind, d.pos[keep], d.vel[keep], d.size[keep], d.index[keep])
        out.append(d)
        if kind == "rain" and len((s := splashes(w, eye, forward, half_angle)).pos):
            out.append(Drops(kind, s.pos, s.vel, s.size * big, s.index))
    return out


def haze(w: dict) -> float:
    """Extinction [1/m] of everything ``w`` lets fall."""
    return extinction("rain", w["rain"]) + extinction("snow", w["snow"])


def view_cone(fov: float, aspect: float) -> float:
    """Half the angle of the cone round a picture with vertical field of view ``fov`` [rad]."""
    return math.atan(math.tan(0.5 * fov) * math.hypot(1.0, aspect))


# ---------------------------------------------------------------------------------------------------------------
# shapes for renders
def _ball():
    t = (1.0 + 5.0**0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int64)
    return v / np.linalg.norm(v[0]), f


def _flake(seed: int):
    """An aggregate of a few flat six-armed crystals at odd angles, in a ball of radius 1."""
    rng = np.random.default_rng(seed)
    V, F = [], []
    for k in range(4):
        q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        r = 0.45 + 0.35 * rng.random()
        a = np.arange(12) * math.pi / 6.0
        rad = np.where(np.arange(12) % 2 == 0, 1.0, 0.42) * r
        ring = np.stack([rad * np.cos(a), rad * np.sin(a), np.zeros(12)], 1)
        pts = np.concatenate([[[0.0, 0.0, 0.0]], ring]) @ q.T + (rng.random(3) - 0.5) * 0.9 * (k > 0)
        n = 13 * k
        F += [[n, n + 1 + i, n + 1 + (i + 1) % 12] for i in range(12)]
        V.append(pts)
    v = np.concatenate(V)
    return v / np.linalg.norm(v, axis=1).max(), np.array(F, np.int64)


def mesh(d: Drops, seed: int = 0, streak: float = 0.0):
    """(points, triangles, velocity per point) of the drops as shapes: rain as drops flattened by the air they fall
    through (Pruppacher and Beard 1970), or with ``streak`` as clear needles as long as they fall in that many seconds
    (they carry their blur in their shape, so their velocity is 0); snow as small aggregates of crystals."""
    if not len(d.pos):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3))
    if d.kind == "rain":
        v, f = _ball()
        flat = np.clip(1.03 - 62.0 * d.size, 0.5, 1.0)[:, None, None]
        shape = np.repeat(v[None], len(d.pos), 0) * np.concatenate([np.ones((1, 1, 2)), np.ones((1, 1, 1))], 2)
        shape[..., 2:] *= flat
        P = d.pos[:, None] + 0.5 * d.size[:, None, None] * shape
        if streak > 0.0:
            P -= np.sign(v[:, 2])[None, :, None] * 0.5 * streak * d.vel[:, None]
            d = Drops(d.kind, d.pos, np.zeros_like(d.vel), d.size, d.index)
        n, F = len(v), f
        T = (F[None] + (np.arange(len(d.pos)) * n)[:, None, None]).reshape(-1, 3)
    else:
        kinds = [_flake(seed + k) for k in range(8)]
        n = len(kinds[0][0])
        which = (d.index % 8).astype(int)
        base = np.stack([k[0] for k in kinds])[which]
        tri = np.stack([k[1] for k in kinds])[which]
        P = d.pos[:, None] + 0.5 * d.size[:, None, None] * base
        T = (tri + (np.arange(len(d.pos)) * n)[:, None, None]).reshape(-1, 3)
    return P.reshape(-1, 3), T, np.repeat(d.vel, n, axis=0)
