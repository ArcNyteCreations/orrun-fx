# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport draws of one simulated frame: plain numpy arrays, no Qt, so a simulation running in
another process (core/livesim.py) can send it over a pipe."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.commands import Engine
from . import character_view, cloth_view


@dataclass
class Snapshot:
    frame: int
    time: float
    points: np.ndarray | None = None  # fluid particle positions (N, 3)
    speeds: np.ndarray | None = None  # particle speeds (N,)
    bodies: np.ndarray | None = None  # rigid transforms (B, 7): position + quaternion (x, y, z, w)
    gas_points: np.ndarray | None = None  # smoky or hot voxel centres (G, 3)
    gas_density: np.ndarray | None = None  # their smoke density (G,)
    gas_heat: np.ndarray | None = None  # their flame or heat, 0..1 (G,)
    gas_voxel: float = 0.05
    stats: dict = field(default_factory=dict)
    step_ms: float = 0.0
    characters: dict = field(default_factory=dict)  # name -> posed mesh and surfels (character_view.gather)
    cloth: dict = field(default_factory=dict)  # name -> cloth mesh by panel (cloth_view.gather)
    hair: dict = field(default_factory=dict)  # name -> simulated fibres as (segments (2K, 3), rgb (K, 3))
    joints: np.ndarray | None = None  # world points of joint bonds that still hold (M, 3)
    debris: np.ndarray | None = None  # debris chunk positions (K, 3)
    debris_size: float = 0.0  # their mean radius (m)
    dust: np.ndarray | None = None  # live dust points (D, 3)
    sheets: dict = field(default_factory=dict)  # metal sheet name -> (points (V, 3), triangles (F, 3))


def snapshot(engine: Engine, step_ms: float = 0.0) -> Snapshot:
    sim = engine.sim
    if sim is None:
        return Snapshot(0, 0.0, characters=character_view.gather(engine), cloth=cloth_view.gather(engine))
    s = Snapshot(sim.frame, sim.time, stats=sim.stats(), step_ms=step_ms)
    if "fluid" in sim.solvers:
        f = sim.solvers["fluid"]
        s.points = f.positions().copy()
        s.speeds = np.linalg.norm(f.v.numpy(), axis=1)
    if "rigid" in sim.solvers:
        s.bodies = sim.solvers["rigid"].body_transforms().copy()
        s.joints = sim.solvers["rigid"].joint_points()
        deb = getattr(sim.solvers["rigid"], "debris", None)
        if deb is not None:
            x, r, _ = deb.chunks()
            s.debris, s.debris_size = x, float(r.mean()) if len(r) else 0.0
            s.dust = deb.dust()[0]
    if "metal" in sim.solvers:
        m = sim.solvers["metal"]
        s.sheets = {sh.name: (m.positions(sh.name), m.triangles(sh.name)) for sh in m.sheets}
    s.characters = character_view.gather(engine)
    s.cloth = cloth_view.gather(engine)
    if "hair" in sim.solvers:
        h = sim.solvers["hair"]
        s.hair = {name: h.segments(name) for name in h.solvers}
    if "gas" in sim.solvers and sim.solvers["gas"].gas is not None:
        gas = sim.solvers["gas"]
        s.gas_points, s.gas_density, s.gas_heat = gas.preview()
        s.gas_voxel = float(gas.gas.grid.dx)
    return s
