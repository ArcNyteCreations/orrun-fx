# SPDX-License-Identifier: GPL-3.0-or-later
"""A black hole that bends light, with a glowing disk, and a sky of stars for it to bend (film mode, ``hole.slang``).

Light near a hole without spin (Schwarzschild) runs in a plane and obeys u'' + u = 3/2 r_s u^2 for u = 1/r over the
angle. In Cartesian form, with h = x cross v constant, that is x'' = -3/2 r_s h^2 x / |x|^5, which the renderer steps
(4th order Runge-Kutta, steps a fixed share of the distance to the hole). Each step is a short straight ray through the
scene, so objects, gas and the disk are seen along the bent path. The pull fades out between half the reach and the
reach, past which space is flat. Black below 1.5 r_s inwards: no path that comes from outside turns back there.

The disk is a volume that glows and hides (no scattering): Gaussian across its thickness, streaks from noise that turns
with the gas (faster inside, Kepler), colour from a blackbody that cools outwards. ``shift`` turns on what motion and
gravity do to its colour and brightness (off in the film Interstellar: James et al. 2015, arXiv 1502.03808).

The functions here are the reference the shader is checked against: the same steps in float64 and, independently,
the bending angle by quadrature of the orbit equation (Bruneton 2020, arXiv 2010.08735, uses the same integral).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SHADOW = 1.5 * math.sqrt(3.0)  # radius of the shadow in horizon radii: the impact parameter of the circling ray
STEP = 0.08  # a step's length over the distance to the hole
MAX_STEPS = 1200


@dataclass
class BlackHole:
    """``radius``: of the horizon (scene units). ``normal``: the disk's axis. Disk sizes are in horizon radii."""

    position: tuple = (0.0, 0.0, 0.0)
    radius: float = 1.0
    normal: tuple = (0.0, 0.0, 1.0)
    reach: float = 100.0  # where space is flat again, in horizon radii
    disk: bool = True
    inner: float = 3.0  # (the innermost steady orbit)
    outer: float = 13.0
    thickness: float = 0.03  # half thickness over distance
    brightness: float = 8.0  # radiance of a solid disk at its inner edge
    opacity: float = 1.0  # how much the disk hides: optical depth straight through its middle
    temperature: float = 4500.0  # at the inner edge [K]
    falloff: float = 0.4  # temperature goes as distance^-falloff (a physical thin disk: 0.75)
    tint: tuple = (1.0, 1.0, 1.0)
    streaks: float = 0.75  # 0: even, 1: broken up by dark lanes
    detail: float = 1.0  # how fine the streaks are
    turn: float = 0.0  # turns the inner edge has made (animate this)
    shift: float = 0.0  # colour and brightness shift of moving gas, 0..1
    seed: int = 0
    lightgroup: str = ""
    name: str = "black hole"

    def __post_init__(self):
        n = np.asarray(self.normal, np.float64)
        if not float(np.linalg.norm(n)) > 0.0:
            raise ValueError("a black hole's disk normal can't be zero")
        self.normal = tuple(float(c) for c in n / np.linalg.norm(n))
        if not self.radius > 0.0:
            raise ValueError("a black hole's radius must be positive")
        if not self.reach >= 8.0:
            raise ValueError("a black hole's reach must be at least 8 horizon radii")
        if self.disk and not 1.5 <= self.inner < self.outer:
            raise ValueError("the disk goes from an inner to a larger outer radius, at least 1.5 horizon radii")
        if self.thickness <= 0.0 or self.temperature <= 0.0:
            raise ValueError("disk thickness and temperature must be positive")

    def rows(self, group: int = -1) -> np.ndarray:
        """The shader's g_hole rows (hole.slang)."""
        n = np.asarray(self.normal)
        return np.array([[*self.position, self.radius],
                         [*n, self.reach],
                         [self.inner, self.outer, self.thickness, max(self.opacity, 0.0)],
                         [max(self.brightness, 0.0) if self.disk else 0.0, self.temperature, self.falloff,
                          min(max(self.shift, 0.0), 1.0)],
                         [*np.clip(self.tint, 0.0, None), min(max(self.streaks, 0.0), 1.0)],
                         [max(self.detail, 0.05), self.turn, float(self.seed % 4096), 1.0 if self.disk else 0.0],
                         [group, 0.0, 0.0, 0.0]], np.float32)


@dataclass
class Stars:
    """A sky of stars behind everything (added to the world, seen by the camera and in sharp reflections): points of
    light by size and colour, and a faint band with dust lanes. Drawn from noise, so a black hole can stretch it."""

    density: float = 1.0  # 1: about as many as a dark night shows
    brightness: float = 1.0
    size: float = 0.05  # a star's radius [degrees]
    band: float = 0.5  # the milky way
    colour: float = 0.6  # 0: white, 1: blue to orange
    seed: int = 0
    normal: tuple = (0.35, 0.25, 0.9)  # the band's axis
    meta: dict = field(default_factory=dict)

    def rows(self) -> np.ndarray:
        n = np.asarray(self.normal, np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        return np.array([[max(self.density, 0.0), max(self.brightness, 0.0), math.radians(max(self.size, 1e-3)),
                          float(self.seed % 4096)],
                         [*n, max(self.band, 0.0)], [min(max(self.colour, 0.0), 1.0), 0.0, 0.0, 0.0]], np.float32)


# -- reference (tests) ------------------------------------------------------------------------------------------------
def _pull(x, h2, reach):
    r2 = (x * x).sum(-1)
    r = np.sqrt(r2)
    s = np.clip((r / reach - 0.5) / 0.5, 0.0, 1.0)
    return (-1.5 * h2 * (1.0 - s * s * (3.0 - 2.0 * s)) / (r2 * r2 * r))[..., None] * x


def trace(x, v, reach: float = 1e9, step: float = STEP, stop: float | None = None):
    """Paths from ``x`` along ``v`` (n, 3) round a hole of horizon radius 1 at the origin, as the shader steps them.
    Returns (escaped (n,) bool, end point, end direction)."""
    x, v = np.array(x, np.float64).reshape(-1, 3), np.array(v, np.float64).reshape(-1, 3)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    h2 = (np.cross(x, v) ** 2).sum(1)
    stop = min(reach, 1e4) if stop is None else stop
    going, out = np.ones(len(x), bool), np.zeros(len(x), bool)
    for _ in range(20000):
        r = np.linalg.norm(x, axis=1)
        inward = (x * v).sum(1) < 0
        fell = going & ((r < 1.02) | ((r < 1.5) & inward))
        left = going & ~inward & (r >= stop)
        out |= left
        going &= ~(fell | left)
        i = np.flatnonzero(going)
        if not len(i):
            break
        X, V, H = x[i], v[i], h2[i]
        dt = (step * np.linalg.norm(X, axis=1) / np.linalg.norm(V, axis=1))[:, None]
        k1 = _pull(X, H, reach)
        x2, v2 = X + 0.5 * dt * V, V + 0.5 * dt * k1
        k2 = _pull(x2, H, reach)
        x3, v3 = X + 0.5 * dt * v2, V + 0.5 * dt * k2
        k3 = _pull(x3, H, reach)
        x4, v4 = X + dt * v3, V + dt * k3
        x[i] = X + dt / 6 * (V + 2 * v2 + 2 * v3 + v4)
        v[i] = V + dt / 6 * (k1 + 2 * k2 + 2 * k3 + _pull(x4, H, reach))
    return out, x, v / np.linalg.norm(v, axis=1, keepdims=True)


def impact(x, v) -> np.ndarray:
    """The impact parameter (in horizon radii) of the path through ``x`` along ``v``: 1/b^2 = 1/p^2 - 1/r^3 with p the
    distance of the straight line from the hole."""
    x, v = np.asarray(x, np.float64).reshape(-1, 3), np.asarray(v, np.float64).reshape(-1, 3)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    p2 = (np.cross(x, v) ** 2).sum(1)
    return 1.0 / np.sqrt(1.0 / p2 - 1.0 / np.linalg.norm(x, axis=1) ** 3)


def deflection(b: float) -> float:
    """The angle a ray that passes with impact parameter ``b`` > SHADOW is turned by, by quadrature of the orbit
    equation (independent of the stepping): 2 int_0^u1 du / sqrt(1/b^2 - u^2 + u^3) - pi."""
    from scipy.integrate import quad

    roots = np.roots([1.0, -1.0, 0.0, 1.0 / b**2])
    u1 = min(float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    # u = u1 (1 - s^2) takes the root's square-root pole away; the cubic over (u1 - u) is a quadratic
    others = np.array([r for r in roots if abs(r - u1) > 1e-9])
    f = lambda s: 2.0 * u1 * s / math.sqrt(max(s * s * u1 * float(np.real(  # noqa: E731
        (others[0] - u1 * (1 - s * s)) * (u1 * (1 - s * s) - others[1]))), 1e-300))
    return 2.0 * quad(f, 0.0, 1.0, limit=400)[0] - math.pi
