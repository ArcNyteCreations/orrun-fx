# SPDX-License-Identifier: GPL-3.0-or-later
"""Lightning (docs/WEATHER.md "Lightning"): when it strikes, the shape of its channel and how bright it is, all pure
functions of the shot's time and the seed, so any frame can be drawn first.

- When: a Poisson process at the asked rate. About a third of the flashes reach the ground; the others run inside the
  cloud (Rakov and Uman 2003). A flash is one to six strokes some 60 ms apart down the same channel, each fading within
  tens of milliseconds: the flicker.
- Shape: segments that each turn away from the way ahead by 16 degrees on average (Hill 1968), which gives real
  channels their tortuosity, with branches that leave downwards and fade out (Reed and Wyvill 1994).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BUCKET = 10.0  # [s] flashes are drawn for this much time at once
TO_GROUND = 0.35  # share of the flashes that strike the ground
TURN = math.radians(16.0)
FADE = 0.045  # [s] a stroke's light falls to a third in
LONGEST = 0.8  # [s]
POWER = 8.0e9  # [W] of light in a stroke at strength 1
CHANNEL = 2.0  # [m] the least drawn radius: the hot channel is centimetres wide, its glare in a lens is what is seen
GLARE = 6.0e-4  # [rad] and it is never drawn thinner than this from the camera
COLOUR = (0.80, 0.86, 1.0)
WATTS_IN_CLOUD = 0.75  # share of a ground flash's light given off inside the cloud


@dataclass
class Flash:
    start: float
    strokes: list  # [(seconds after the start, strength)]
    path: np.ndarray  # (n, 3) the channel, from inside the cloud
    ground: bool
    branches: list = field(default_factory=list)  # [(points, share of the brightness)]

    def light(self, t: float, shutter: float) -> float:
        """Mean strength while the shutter is open from ``t`` on (1: a strong stroke at its peak)."""
        s = 0.0
        for at, much in self.strokes:
            a, b = t - self.start - at, t + shutter - self.start - at
            if b <= 0.0:
                continue
            a = max(a, 0.0)
            s += much * FADE * (math.exp(-a / FADE) - math.exp(-b / FADE)) / max(shutter, 1e-6)
        return s


def _channel(rng, a, b, step: float) -> np.ndarray:
    """A crooked line from ``a`` to ``b``."""
    p, b = np.asarray(a, float), np.asarray(b, float)
    out = [p]
    for _ in range(4000):
        to = b - p
        far = float(np.linalg.norm(to))
        if far < 1.5 * step:
            break
        d = to / far
        side = np.cross(d, rng.standard_normal(3))
        side /= max(float(np.linalg.norm(side)), 1e-9)
        turn = abs(rng.normal(0.0, TURN * math.sqrt(math.pi / 2.0))) * 1.6
        p = p + step * (math.cos(turn) * d + math.sin(turn) * side)
        out.append(p)
    return np.array([*out, b])


def flashes(rate: float, seed: int, t0: float, t1: float, centre, base: float, spread: float, ground: float = 0.0) -> list[Flash]:
    """The flashes that may shine between ``t0`` and ``t1``: ``rate`` a minute, strewn round ``centre`` (x, y) about
    ``spread`` metres out, from a cloud whose underside is ``base`` metres up. ``ground``: its height."""
    out: list[Flash] = []
    if rate <= 0.0:
        return out
    for b in range(math.floor((t0 - LONGEST) / BUCKET), math.floor(t1 / BUCKET) + 1):
        rng = np.random.default_rng([seed + 9001, b & 0xFFFFFFFF])
        mean = rate * BUCKET / 60.0  # (a Poisson process along the rate: a higher one only adds flashes)
        come = np.cumsum(rng.exponential(size=int(mean + 10.0 * math.sqrt(mean) + 20.0)))
        for k in range(int(np.searchsorted(come, mean))):
            r = np.random.default_rng([seed + 9002, b & 0xFFFFFFFF, k])
            start = (b + r.random()) * BUCKET
            at, strokes = 0.0, []
            for n in range(1 + min(int(r.geometric(0.4)) - 1, 5)):
                strokes.append((at, float(r.uniform(0.6, 1.2) if n == 0 else r.uniform(0.3, 0.9))))
                at += float(np.clip(r.lognormal(math.log(0.06), 0.4), 0.02, 0.2))
            if start + at + 5.0 * FADE < t0 or start > t1:
                continue
            far, turn = spread * math.sqrt(-2.0 * math.log(1.0 - 0.95 * r.random())) * 0.7, r.uniform(0.0, 2.0 * math.pi)
            x, y = centre[0] + far * math.cos(turn), centre[1] + far * math.sin(turn)
            deep = ground + base + r.uniform(500.0, 1100.0)
            down = bool(r.random() < TO_GROUND)
            if down:
                lean = r.normal(0.0, 0.25 * base, 2)
                path = _channel(r, (x, y, deep), (x + lean[0], y + lean[1], ground), 28.0)
            else:
                turn, run = r.uniform(0.0, 2.0 * math.pi), r.uniform(2000.0, 5000.0)
                path = _channel(r, (x, y, deep), (x + run * math.cos(turn), y + run * math.sin(turn), deep + r.uniform(-200.0, 500.0)), 80.0)
            f = Flash(start, strokes, path, down)
            if down:
                for j in np.flatnonzero(r.random(len(path)) < 0.07):
                    left = 1.0 - j / len(path)
                    ahead = path[-1] - path[j]
                    side = r.standard_normal(3) * [1.0, 1.0, 0.3]
                    to = path[j] + r.uniform(0.2, 0.55) * (ahead + 0.7 * np.linalg.norm(ahead) * side / np.linalg.norm(side))
                    if left > 0.08 and to[2] > ground:
                        f.branches.append((_channel(r, path[j], to, 24.0), float(r.uniform(0.15, 0.45))))
            out.append(f)
    return out


def now(w: dict, shutter: float = 1.0 / 48.0) -> list[tuple[Flash, float]]:
    """The flashes alight in a snapshot's weather, with how bright each is."""
    q = w.get("lightning")
    if not q:
        return []
    t = float(w["time"])
    lit = [(f, f.light(t, shutter)) for f in flashes(q["rate"], w["seed"], t, t + shutter, q["centre"], q["base"], q["spread"], q["ground"])]
    return [(f, s) for f, s in lit if s > 0.01]


def tube(points: np.ndarray, radius: float, taper: float = 0.0, sides: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of a line as a thin tube, ``taper`` of its width gone at the far end."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    up = np.where(np.abs(d[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(d, up)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)
    a = np.arange(sides) * 2.0 * math.pi / sides
    r = radius * (1.0 - taper * np.linspace(0.0, 1.0, len(p)))[:, None, None]
    pts = p[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None])
    i = np.arange(len(p) - 1)[:, None] * sides
    k, n = np.arange(sides)[None], (np.arange(sides)[None] + 1) % sides
    quads = np.stack([i + k, i + n, i + sides + n, i + sides + k], -1).reshape(-1, 4)
    return pts.reshape(-1, 3), np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def glow_points(f: Flash, base: float, ground: float, most: int = 6) -> np.ndarray:
    """Points along the part of the channel that is inside the cloud."""
    p = f.path[f.path[:, 2] > ground + base + 150.0]
    if len(p) < 2:
        p = f.path[:2]
    return p[np.unique(np.linspace(0, len(p) - 1, min(most, len(p))).round().astype(int))]


HIDDEN = 0.03  # less than this of its light getting through, a channel is not seen


def seen_up_to(f: Flash, clouds: dict, eye) -> float:
    """The height [m] over which the clouds (look.volume's dict) hide a channel from ``eye``."""
    from .look import transmittance

    a, b = 0, len(f.path) - 1  # its foot is taken as seen, the cloud as thicker the higher up
    while b - a > 1:
        k = (a + b) // 2
        if transmittance(clouds, f.path[k], np.asarray(eye, float) - f.path[k]) > HIDDEN:
            b = k
        else:
            a = k
    return float(f.path[b, 2]) if b > 1 else math.inf


def under(path: np.ndarray, top: float) -> np.ndarray:
    """What of a channel is under ``top``: from its last point over it down."""
    over = np.flatnonzero(path[:, 2] > top)
    return path if not len(over) else path[over[-1] + 1 :]
