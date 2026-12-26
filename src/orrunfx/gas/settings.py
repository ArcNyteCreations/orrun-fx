# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas solver settings shared by both engines (Warp ``gas.solver`` and the Slang simkit ``gas.vk``): channels,
sources and domain settings. No GPU code."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .tiles import HI_X, HI_Y, HI_Z, LO_X, LO_Y, LO_Z

SPHERE = 0
BOX = 1
GRID = 2  # distances sampled over the shape's box (gas/shape.py)
CAPSULES = 3  # balls drawn out along paths, in the world's axes
ADVECTION = ("conservative", "maccormack")  # how scalars are carried (GasSettings.scalar_advection)
VELOCITY_ADVECTION = ("maccormack", "flow_map")  # how velocity is carried (GasSettings.velocity_advection)
SIDES = {"-x": LO_X, "+x": HI_X, "-y": LO_Y, "+y": HI_Y, "-z": LO_Z, "+z": HI_Z}


@dataclass
class Channel:
    """A scalar the gas carries (density, temperature, fuel...)."""

    name: str
    decay: float = 0.0  # 1/s: exponential fade toward 0
    threshold: float = 1.0e-3  # tiles holding more than this stay active
    nonneg: bool = True
    intensive: bool = False  # a temperature or a mixture share: swelling gas does not thin it (gas_undilute)
    diffuses: bool = True  # mixed by the subgrid model (soot particles hardly diffuse)


@dataclass
class Source:
    """An emitter in solver terms (see ``scene.GasSource`` for the artist-facing one)."""

    shape: int = SPHERE
    transform: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # position, quaternion xyzw
    size: tuple = (0.2, 0.2, 0.2)
    values: dict = field(default_factory=dict)  # channel -> amount
    velocity: tuple = (0.0, 0.0, 0.0)
    spin: tuple = (0.0, 0.0, 0.0)
    push_out: float = 0.0  # m/s along the shape's outward normal
    mode: int = 0  # 0 max, 1 add, 2 remove (whatever the gas carries inside the shape goes)
    noise: float = 0.0
    noise_size: float = 0.25
    active: bool = True
    seed: int = 0
    attach: str = ""  # body it rides on (the adapter moves it)
    heat_release: float = 0.0  # kW of heat poured in evenly over the shape (simkit engine), on top of ``values``
    fire_power: float = 0.0  # kW: fuel poured in evenly over the shape by the heat it gives once burned (simkit engine)
    inflow_turbulence: float = 0.0  # intensity: horizontal velocity noise as a fraction of the source's own speed
    field: Any = None  # gas.shape.Field of a GRID or CAPSULES source
    speed: float = 0.0  # m/s along the shape's own Z, fanned out over a cone ``spread`` degrees from it
    spread: float = 0.0

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        p = np.array(self.transform[:3], dtype=np.float64)
        r = float(self.size[0]) if self.shape == SPHERE else float(np.linalg.norm(self.size))
        if self.shape == GRID:  # its turned box: a wide flat one is far from a ball
            u, w = np.array(self.transform[3:6]), float(self.transform[6])
            E = np.eye(3)
            t = 2.0 * np.cross(u, E)
            r = np.abs(E + w * t + np.cross(u, t)).T @ np.array(self.size, float)
        elif self.shape == CAPSULES:
            lo, hi = (np.array(x) for x in zip(*self.field.boxes, strict=True))
            return lo.min(0), hi.max(0)
        return p - r, p + r

    def boxes(self) -> list:
        """The parts of space it feeds: its bounds, or those of each of its paths."""
        return self.field.boxes if self.shape == CAPSULES else [self.bounds()]

    @property
    def fan(self) -> float:
        return math.tan(math.radians(min(max(self.spread, 0.0), 89.0)))


@dataclass
class GasSettings:
    lo: tuple = (-1.0, -1.0, 0.0)
    hi: tuple = (1.0, 1.0, 3.0)
    dx: float = 0.05
    closed: int = LO_Z
    gravity: tuple = (0.0, 0.0, -9.81)
    ambient: float = 293.15
    buoyancy: float = 1.0
    smoke_weight: float = 0.0
    vorticity: float = 0.3
    flame_vorticity: float = 0.0  # more of it where the gas is hot enough to burn
    wind: tuple = (0.0, 0.0, 0.0)  # background air velocity [m/s]; everything is carried by it
    pad: int = 1  # tiles kept active around busy ones
    max_tiles: int = 100_000  # budget of active tiles (~40 KB each): past it the gas stops spreading, with a warning
    pressure_tolerance: float = 1.0e-4
    pressure_iterations: int = 200
    multigrid: bool = True
    maccormack: bool = True
    # scalars (smoke, heat, fuel...): "maccormack" (backtrace, sharp, does not keep mass) or "conservative"
    # (finite volume: what leaves one voxel enters the next, so mass stays; substeps to a total Courant of
    # ``courant``). Velocity is always carried by MacCormack (or first order with ``maccormack=False``).
    scalar_advection: str = "maccormack"
    courant: float = 0.9
    seed: int = 0
    # subgrid turbulence (simkit engine): "none" or "deardorff" (eddy viscosity as FDS, NIST SP 1018)
    subgrid: str = "none"
    subgrid_cv: float = 0.1
    molecular: bool = False  # air's own mixing too, which rules flames a few centimetres across (simkit engine)
    # heat, fuel, oxygen and smoke on voxels of half ``dx``, the air and its pressure on ``dx`` (simkit engine): fine
    # flames for about a quarter of the memory and a fraction of the time of solving it all finely
    split: bool = False
    detail: float = 1.0  # with ``split``: swirls between the two voxel sizes, 1 = as strong as the subgrid energy says
    light_gas: bool = False  # hot gas weighs less, so pressure pushes it harder (simkit engine): what makes fires puff
    prandtl_t: float = 0.5  # turbulent Prandtl / Schmidt number for heat, smoke and fuel
    # velocity (simkit engine): "maccormack" (one back-trace a step) or "flow_map" (Leapfrog Flow Maps, Sun et al.
    # 2025: leapfrog midpoint steps, and every ``flow_map_steps`` steps the velocity is carried from the cycle's
    # start through the whole flow map at once, so swirls and vortex rings keep their strength far longer)
    velocity_advection: str = "maccormack"
    flow_map_steps: int = 5
    # a cycle also ends once its map may have stretched by exp(this): the sum over its steps of dt x the largest strain
    # rate anywhere. A stretched map no longer fits the grid and hands energy back to the air (0: no limit)
    flow_map_strain: float = 1.0
    flow_map_clamp: bool = True  # clamp the BFECC correction to the neighbours' range (as the paper's runs)


def burning_channels(dissipation: float = 0.0, cooling: float = 0.0) -> list[Channel]:
    """What burning with oxygen carries: smoke, heat, fuel, soot ("flame", ppm) and the share of the air used up. Air
    that is only lukewarm and holds no smoke sleeps: it is most of a fire's plume and nothing in it shows."""
    return [Channel("density", decay=dissipation, threshold=5e-3),
            Channel("temperature", decay=cooling, threshold=150.0, intensive=True),
            Channel("fuel", threshold=0.02, intensive=True), Channel("flame", threshold=0.01, diffuses=False),
            Channel("burnt", threshold=0.3, intensive=True)]
