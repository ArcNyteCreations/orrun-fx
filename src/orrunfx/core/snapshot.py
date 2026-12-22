# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport draws of one simulated frame: plain numpy arrays, no Qt, so a simulation running in
another process (core/livesim.py) can send it over a pipe."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import warp as wp

from .commands import Engine
from . import character_view, cloth_view


@dataclass
class Snapshot:
    frame: int
    time: float
    points: np.ndarray | None = None  # fluid particle positions (N, 3); every k-th of them past VIEW_POINTS
    speeds: np.ndarray | None = None  # particle speeds (N,)
    points_total: int = 0  # how many particles the fluid has (more than len(points) when thinned for the view)
    bodies: np.ndarray | None = None  # rigid transforms (B, 7): position + quaternion (x, y, z, w)
    gas_points: np.ndarray | None = None  # smoky or hot voxel centres (G, 3)
    gas_density: np.ndarray | None = None  # their smoke density (G,)
    gas_heat: np.ndarray | None = None  # their flame or heat, 0..1 (G,)
    gas_voxel: float = 0.05
    # the gas as a volume (solvers.gas.GasAdapter.volume: sparse leaves of density / temperature / flame)
    gas_volume: dict | None = None
    stats: dict = field(default_factory=dict)
    step_ms: float = 0.0
    characters: dict = field(default_factory=dict)  # name -> posed mesh and surfels (character_view.gather)
    cloth: dict = field(default_factory=dict)  # name -> cloth mesh by panel (cloth_view.gather)
    hair: dict = field(default_factory=dict)  # name -> simulated fibres as (segments (2K, 3), rgb (K, 3))
    joints: np.ndarray | None = None  # world points of joint bonds that still hold (M, 3)
    debris: np.ndarray | None = None  # debris chunk positions (K, 3)
    debris_size: float = 0.0  # their mean radius (m)
    dust: np.ndarray | None = None  # live dust points (D, 3)
    # the same chunks for renders: x (K, 3), r (K,), v (K, 3) [m/s], q (K, 4), id (K,), the same all through
    # a shot, and kind (K,), the index of the breakable among those the rigid solver has
    chunks: dict | None = None
    cuts: np.ndarray | None = None  # pieces that broke again so far (destruction.cuts.to_array), None: none can
    bars: dict | None = None  # steel bars in broken things, as drawn (solvers/rigid_slang.py bar_lines)
    dust_age: np.ndarray | None = None  # each dust point's age, 0 new to 1 gone (D,)
    sheets: dict = field(default_factory=dict)  # metal sheet name -> (points (V, 3), triangles (F, 3))
    sheet_v: dict = field(default_factory=dict)  # of the sheets that can tear: the points' velocities [m/s]
    # MPM body name -> (positions (N, 3), speeds (N,), material colour (3,)); every k-th past VIEW_POINTS in all
    mpm: dict = field(default_factory=dict)
    mpm_radius: float = 0.0
    # MPM body name -> its surface as a brick store (orrunfx.mpm.surface, built on the sims' GPU), traced like a field
    mpm_surfaces: dict = field(default_factory=dict)
    # MPM body name -> its render grains (sand): (positions (G, 3), shades 0..1 (G,), grain radius), drawn over the
    # surface; every k-th past GRAIN_POINTS in all
    mpm_grains: dict = field(default_factory=dict)
    # water (the FLIP liquid solver): its surface as a brick store, spray as droplets in it ({first body: store})
    liquid_surfaces: dict = field(default_factory=dict)
    seas: dict = field(default_factory=dict)  # the open sea round an ocean's simulated piece: name -> (points, triangles)
    # weather (docs/WEATHER.md): the clouds as a volume (kept apart from the smoke), what falls and how wet the ground
    # is (solvers.weather.WeatherSolver.view); its snow lies in mpm_surfaces, its puddles in liquid_surfaces
    cloud_volume: dict | None = None
    weather: dict | None = None
    # Heatmap's temperature [K]: fluid particle temperatures (N,) when the liquid carries heat, gas voxel temperatures
    # (G,), and every model's surface samples name -> (points (S, 3), K (S,)) (thermal.py)
    temps: np.ndarray | None = None
    gas_temp: np.ndarray | None = None
    thermal: dict = field(default_factory=dict)


# The most fluid particles a frame carries to the viewport (B19). Past it, every k-th particle is gathered on the
# solver's device, so a big fluid never copies all its positions and velocities to the host every frame. The
# same particles are taken every frame (by index), so the view does not shimmer. Simulation and caches keep all.
VIEW_POINTS = int(os.environ.get("ORRUNFX_VIEW_POINTS", 2_000_000))
# The most sand render grains a frame carries (16 bytes each): grains are small, so it takes millions to read as sand
GRAIN_POINTS = int(os.environ.get("ORRUNFX_GRAIN_POINTS", 8_000_000))


def fluid_view(x, v, cap: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Positions and speeds of a fluid's particles for the viewport: all of them up to ``cap`` (VIEW_POINTS),
    else every k-th. ``x``, ``v`` are the solver's Warp arrays; the speed is taken on the device, so the host
    gets 4 floats per drawn particle, not 6 per particle."""
    cap = cap or VIEW_POINTS
    n = len(x)
    step = max(1, -(-n // cap))
    m = -(-n // step) if n else 0
    pos = wp.empty(m, dtype=wp.vec3, device=x.device)
    spd = wp.empty(m, dtype=wp.float32, device=x.device)
    if m:
        wp.launch(_gather_view, dim=m, inputs=[x, v, step], outputs=[pos, spd], device=x.device)
    return pos.numpy().copy(), spd.numpy().copy()  # copies: on the CPU .numpy() is a view of the buffer


def mpm_view(m, cap: int = 0) -> tuple[dict, float]:
    """Each MPM body's particles for the viewport (positions, speeds, material colour), all of them up to
    ``cap`` in all (VIEW_POINTS), else every k-th, the same ones every frame."""
    cap = cap or VIEW_POINTS
    x, v = m.positions(), m.velocities()
    step = max(1, -(-len(x) // cap))
    out = {}
    for b, mat in zip(m.bodies, m.materials, strict=True):
        a, e = m.ranges[b.name]
        out[b.name] = (x[a:e:step].copy(), np.linalg.norm(v[a:e:step], axis=1).astype(np.float32),
                       np.asarray(mat.colour, np.float32), np.asarray(mat.colour2, np.float32), float(mat.roughness),
                       {"mottle": tuple(mat.mottle), "f0": float(mat.f0), "micro": tuple(mat.micro),
                        "glints": float(mat.glints), "wrap": tuple(mat.wrap)})
    return out, float(m.particle_radius()) * (step ** (1.0 / 3.0))


@wp.kernel
def _gather_view(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), step: int,
                 pos: wp.array(dtype=wp.vec3), spd: wp.array(dtype=wp.float32)):
    i = wp.tid()
    pos[i] = x[i * step]
    spd[i] = wp.length(v[i * step])


def rubble(rigid) -> tuple[dict, np.ndarray, np.ndarray] | None:
    """Everything small a rigid solver's cracks threw out: (chunks as ``Snapshot.chunks``, dust points, their ages), or
    None when it throws nothing."""
    pools = [d for d in (getattr(rigid, "debris", None), getattr(rigid, "shards", None)) if d is not None]
    if not pools:
        return None
    parts, base = [], 0
    for d in pools:
        x, r, v = d.chunks()
        n = len(x)
        q, kind = d.turns() if hasattr(d, "turns") else (np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1)), np.zeros(n, np.int32))
        ids = d.ids() if hasattr(d, "ids") else np.arange(n)
        parts.append({"x": x, "r": r, "v": v, "q": q, "kind": kind, "id": ids + base})
        base += 1 << 24
    dust = [d.dust() for d in pools]
    return ({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate([d[0] for d in dust]),
            np.concatenate([d[1] for d in dust]))


def cuts_of(rigid) -> np.ndarray | None:
    """The pieces of a rigid solver that broke again so far, as numbers (destruction/cuts.py); None: none did."""
    from ..destruction.cuts import to_array

    br = getattr(rigid, "breaker", None)
    return to_array(br.cuts) if br is not None and br.cuts else None


def snapshot(engine: Engine, step_ms: float = 0.0, full: bool = False) -> Snapshot:
    """The engine's frame for the viewport; ``full``: every fluid particle (final renders), not the view's share."""
    sim = engine.sim
    if sim is None:
        return Snapshot(0, 0.0, characters=character_view.gather(engine), cloth=cloth_view.gather(engine))
    s = Snapshot(sim.frame, sim.time, stats=sim.stats(), step_ms=step_ms)
    if "fluid" in sim.solvers:
        f: Any = sim.solvers["fluid"]  # an SPHFluidSolver
        s.points, s.speeds = fluid_view(f.x, f.v, cap=len(f.x) if full else 0)
        s.points_total = len(f.x)
    if "rigid" in sim.solvers:
        s.bodies = sim.solvers["rigid"].body_transforms().copy()
        s.cuts = cuts_of(sim.solvers["rigid"])
        s.bars = sim.solvers["rigid"].bar_lines() if hasattr(sim.solvers["rigid"], "bar_lines") else None
        s.joints = sim.solvers["rigid"].joint_points()
        rub = rubble(sim.solvers["rigid"])
        if rub is not None:
            s.chunks, s.dust, s.dust_age = rub
            r = s.chunks["r"]
            s.debris, s.debris_size = s.chunks["x"], float(r.mean()) if len(r) else 0.0
    if "metal" in sim.solvers:
        m = sim.solvers["metal"]
        s.sheets = {sh.name: (m.positions(sh.name), m.triangles(sh.name)) for sh in m.sheets}
        s.sheet_v = {sh.name: m.core.velocities(sh.name) for sh in m.sheets if sh.tear > 0}
    s.characters = character_view.gather(engine)
    s.cloth = cloth_view.gather(engine)
    if "hair" in sim.solvers:
        h = sim.solvers["hair"]
        s.hair = {name: h.segments(name) for name in h.solvers}
    if "mpm" in sim.solvers:
        s.mpm, s.mpm_radius = mpm_view(sim.solvers["mpm"])
        s.mpm_surfaces = {k: st for k, st in sim.solvers["mpm"].surface_stores().items() if st is not None}
        s.mpm_grains = sim.solvers["mpm"].grain_view(GRAIN_POINTS)
    if "liquid" in sim.solvers:
        s.liquid_surfaces = {k: st for k, st in sim.solvers["liquid"].surface_stores().items() if st is not None}
        s.seas = sim.solvers["liquid"].sea_meshes()
    if "gas" in sim.solvers and sim.solvers["gas"].gas is not None:
        gas = sim.solvers["gas"]
        s.gas_points, s.gas_density, s.gas_heat = gas.preview()
        s.gas_voxel = float(gas.gas.grid.dx)
        s.gas_volume = gas.volume()  # ty: ignore[missing-union-attribute]
    if "weather" in sim.solvers:
        _weather(s, sim.solvers["weather"], full)
    _thermal(engine, s, sim, full)
    return s


# powder snow as the sand and snow bodies draw it (mpm.materials): colour, second colour, roughness, small-scale look
def _snow_look():
    from ..mpm.materials import PRESETS

    m = PRESETS["powder_snow"]
    return (np.asarray(m.colour, np.float32), np.asarray(m.colour2, np.float32), float(m.roughness),
            {"mottle": tuple(m.mottle), "f0": float(m.f0), "micro": tuple(m.micro), "glints": float(m.glints),
             "wrap": tuple(m.wrap)})


def _weather(s: Snapshot, w, full: bool) -> None:
    s.weather = {**w.view(s.time), "snow_look": _snow_look()}
    s.cloud_volume = w.volume(full, float(s.time))
    if s.cloud_volume is not None and w.w.eye_adjusts:
        from ..weather.cover import ADAPT

        s.weather["stops"] = ADAPT * float(s.cloud_volume.get("stops", 0.0))
    snow, puddles = w.layers()
    if snow is not None:
        s.mpm_surfaces = {**s.mpm_surfaces, snow.name: snow}
        s.mpm = {**s.mpm, snow.name: (np.zeros((0, 3), np.float32), np.zeros(0, np.float32), *_snow_look())}
    if puddles is not None:
        s.liquid_surfaces = {**s.liquid_surfaces, puddles.name: puddles}


def _thermal(engine: Engine, s: Snapshot, sim, full: bool) -> None:
    """Fill the temperature data of the frame: only when something in the scene can heat or cool a model (gas, or a
    liquid that carries heat); a scene without either has nothing to show and costs nothing."""
    from .. import thermal as T

    fluid = sim.solvers.get("fluid")
    hot_liquid = fluid is not None and getattr(fluid, "heat", False)
    gas = T.GasLookup.from_volume(s.gas_volume)
    if not hot_liquid and gas is None:
        engine.__dict__.pop("_thermal_state", None)
        return
    liquid = None
    if hot_liquid:
        k = max(1, -(-len(fluid.x) // (len(fluid.x) if full else VIEW_POINTS)))  # the stride fluid_view took
        s.temps = np.asarray(fluid.temperatures()[::k], np.float32)
        liquid = (s.points, s.temps, 2.0 * float(getattr(fluid, "spacing", 0.04)))
    if gas is not None and s.gas_points is not None and len(s.gas_points):
        s.gas_temp = (gas.ambient + gas.at(s.gas_points)).astype(np.float32)
    models: dict = {}
    if s.bodies is not None:
        for i, b in enumerate(engine.scene.rigid_boxes):
            if i < len(s.bodies):
                models["rigid:" + b.name] = ("rigid", T.box_samples(s.bodies[i][:3], s.bodies[i][3:], b.half_extents))
    for name, c in s.cloth.items():
        models["cloth:" + name] = ("cloth", T.thin(np.asarray(c["points"], np.float32)))
    for name, c in s.characters.items():
        mesh = c.get("mesh")
        if mesh is not None:
            models["character:" + name] = ("character", T.thin(np.asarray(mesh["points"], np.float32)))
    state = engine.__dict__.setdefault("_thermal_state", T.ThermalState())
    s.thermal = state.step(float(s.time), models, gas, liquid)
