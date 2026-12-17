# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas solver adapter: a scene's GasDomain and GasSources on the shared clock.

The gas takes as few steps per frame as its speed allows (CFL), not one per coupling handover: when it
shares the clock with a rigid solver handing over 24 times a frame, the gas still steps 1 to 8 times,
on handovers spread evenly through the frame, so frames end with the gas exactly at frame time.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp

from ..gas.combustion import Combustion, Turbulence, flame_decay
from ..coupling.interfaces import BoxColliders, FieldColliders, ForceBatch
from ..gas.coupling import GasField, k_box_drag, k_rasterize_boxes, k_rasterize_fields
from ..gas.solver import ADVECTION, SIDES, Channel, GasSettings, GasSolver, Source
from ..gas.burning import BurningSolids
from ..gas.sources import BOX, SPHERE
from ..scene.scene import GasDomain, GasSource, Scene

MIN_SYNC_FPS = 24.0


def _divisor_at_least(n: int, total: int) -> int:
    for d in range(max(1, n), total + 1):
        if total % d == 0:
            return d
    return total


class GasDomainSolver:
    offscreen_policies = ("catch_up", "proxy")  # besides freeze (core/activity.py)
    PROXY_CFL = 4.0  # off screen a proxy step may carry gas this many voxels (the tile margin is a whole tile)
    PROXY_STRIDE = 4  # and a slow plume steps only every few frames, with their time added up

    def __init__(self, name: str = "gas"):
        self.name = name
        self.substeps = 1  # handovers it is called on; Simulation matches the other solvers' count
        self.max_dt = None
        self.gas: GasSolver | None = None
        self._colliders: dict[str, BoxColliders] = {}
        self._fields: dict[str, FieldColliders] = {}  # field parts (FS4): solid, never pushed
        self._out: dict[str, ForceBatch] = {}
        self._dt = 1.0 / 24.0

    # -- build ---------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        domains = [d for d in scene.gas_domains if d.solver == self.name]
        if len(domains) != 1:
            raise ValueError(f"gas solver {self.name!r} needs exactly one gas domain, found {len(domains)}")
        dom: GasDomain = domains[0]
        self.domain = dom
        self.device = device
        self.fps = scene.settings.fps
        if dom.advection not in ADVECTION:
            raise ValueError(f"gas domain {dom.name!r}: advection must be one of {', '.join(ADVECTION)}")
        closed = 0
        for side in dom.closed:
            if side not in SIDES:
                raise ValueError(f"gas domain {dom.name!r}: unknown side {side!r} (use -x, +x, -y, +y, -z, +z)")
            closed |= SIDES[side]
        st = GasSettings(lo=tuple(dom.lo), hi=tuple(dom.hi), dx=dom.voxel_size, closed=closed,
                         gravity=tuple(scene.settings.gravity), ambient=dom.ambient, buoyancy=dom.buoyancy,
                         smoke_weight=dom.smoke_weight, vorticity=dom.vorticity, wind=tuple(dom.wind),
                         scalar_advection=dom.advection, seed=scene.settings.seed)
        channels = [Channel("density", decay=dom.dissipation), Channel("temperature", decay=dom.cooling, threshold=0.5)]
        self.scene_sources: list[GasSource] = [s for s in scene.gas_sources if s.solver == self.name]
        self.burns = any(s.fuel > 0.0 for s in self.scene_sources)
        # solids that burn (wood breakables) light from the gas and feed it fuel (gas/burning.py)
        self.burner = None
        if _flammable(scene):
            self.burns = True
            self.burner = BurningSolids(heat=dom.heat, ambient=dom.ambient)
        if self.burns:
            channels += [Channel("fuel"), Channel("flame", decay=flame_decay(dom.flame_lifetime))]
        self.gas = GasSolver(st, channels, device=device)
        if self.burner is not None:
            self.gas.reactions.append(self.burner)  # its fuel burns in the same step
        if self.burns:
            self.gas.reactions.append(Combustion(ignition=dom.ignition, burn_rate=dom.burn_rate, heat=dom.heat,
                                                 max_temperature=dom.max_temperature, soot=dom.soot,
                                                 expansion=dom.expansion))
        # who each source can ride on: collider index by solver, in the order those solvers build them
        self._bodies = {}
        for i, b in enumerate([b for b in scene.rigid_boxes if b.solver == "rigid"]):
            self._bodies[b.name] = ("rigid", i)
        for i, b in enumerate([b for b in scene.animated_boxes if b.solver == "anim"]):
            self._bodies[b.name] = ("anim", i)
        for s in self.scene_sources:
            if s.attach_to and s.attach_to not in self._bodies:
                raise ValueError(f"gas source {s.name!r} rides on {s.attach_to!r}, which is not a rigid or animated box")
        self.gas.colliders.append(self._rasterize)
        if dom.turbulence > 0.0:
            self.gas.forces.append(Turbulence(strength=dom.turbulence, size=dom.turbulence_size,
                                              seed=scene.settings.seed))
        self.reset()

    def _sources(self, frame: int) -> list[Source]:
        out = []
        for i, s in enumerate(self.scene_sources):
            if s.shape not in ("sphere", "box"):
                raise ValueError(f"gas source {s.name!r}: shape must be sphere or box")
            active = frame >= s.start and (s.end < 0 or frame < s.end)
            size = (s.size[0],) * 3 if s.shape == "sphere" else tuple(s.size)
            out.append(Source(shape=SPHERE if s.shape == "sphere" else BOX,
                              transform=(*s.center, 0.0, 0.0, 0.0, 1.0), size=size, attach=s.attach_to,
                              values={"density": s.density, "temperature": s.temperature, "fuel": s.fuel},
                              velocity=tuple(s.velocity), mode=0 if s.mode == "max" else 1, noise=s.noise,
                              noise_size=s.noise_size, active=active, seed=self.gas.s.seed * 7919 + i))
        return out

    def reset(self) -> None:
        self.gas.reset()
        if self.burner is not None:
            self.burner.reset()
        self._calls = 0
        self._acc = 0.0
        self.frame = 0
        self.steps_last_frame = 0
        self._steps_this_frame = 0
        self.frozen = False  # dormant off screen (core/activity.py): steps are skipped, state kept
        self.frozen_steps = 0
        self.proxy = False  # dormant with policy proxy: few big steps (PROXY_CFL, PROXY_STRIDE)
        self.proxy_steps = 0
        self.missed = 0.0  # seconds frozen under policy catch_up, still to simulate
        self.catch_up_steps = 0
        self._policy = "freeze"
        self._stride = 1
        self._skip = 0  # proxy: frames still to skip (their time is carried to the next step)
        self.gas.sources = self._sources(0)
        self._plan_frame()

    # -- clock -----------------------------------------------------------------
    def calls_per_frame(self) -> int:
        """How often the scheduler calls ``step`` in a frame when ``max_dt`` is not set."""
        frame_dt = 1.0 / self.fps
        return self.substeps * max(1, math.ceil(frame_dt * MIN_SYNC_FPS - 1e-9))

    def _plan_frame(self) -> None:
        """Steps for the coming frame from the fastest gas now (CFL). Planned at the end of the previous
        frame, so the scheduler sees ``max_dt`` before the frame starts."""
        frame_dt = 1.0 / self.fps
        speed = self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))
        reach = self.domain.cfl * self.domain.voxel_size * (self.PROXY_CFL if self.proxy else 1.0)
        n = math.ceil(speed * frame_dt / max(reach, 1e-9) - 1e-9)
        n = min(max(n, 1), max(1, self.domain.max_steps))
        self._stride = 1
        if self.proxy and n == 1:  # slow: one step every few frames, still within the reach
            self._stride = int(min(self.PROXY_STRIDE, max(1, reach // max(speed * frame_dt, 1e-9))))
        calls = self.calls_per_frame()
        if n <= calls:
            self._n = _divisor_at_least(n, calls)  # steps fall evenly on the handovers
            self.max_dt = None
            self._every = calls // self._n
            self._total_calls = calls
        else:
            self._n = calls * math.ceil(n / calls)
            self.max_dt = frame_dt / self._n  # the scheduler splits each handover into n / calls calls
            self._every = 1
            self._total_calls = self._n

    def step(self, dt: float) -> None:
        self._calls += 1
        self._acc += dt
        self._dt = dt
        due = self._calls % self._every == 0
        if due and self.frozen:
            self._acc = 0.0
            self.frozen_steps += 1
        elif due and not self._skip:
            self._ride()
            self.gas.step(self._acc)
            self._acc = 0.0
            self._steps_this_frame += 1
            self.proxy_steps += int(self.proxy)
        if self._calls >= self._total_calls:
            self._calls = 0
            self.frame += 1
            self.steps_last_frame = self._steps_this_frame
            self._steps_this_frame = 0
            if self.frozen and self._policy == "catch_up":
                self.missed += 1.0 / self.fps
            self.gas.sources = self._sources(self.frame)
            if self._skip:  # a proxy frame without a step: its time goes into the next one
                self._skip -= 1
            else:
                self._acc = 0.0
                self._plan_frame()
                self._skip = self._stride - 1

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def regions(self):
        """The smoke's box and its fastest flow, plus active sources (fire about to start). One region: a
        domain is one pressure solve, so it runs or freezes whole."""
        from ..core.activity import Regions

        g = self.gas.grid
        boxes = []
        if g.n_active:
            t = g.active_tiles()
            boxes.append((g.origin + t.min(0) * 8 * g.dx, g.origin + (t.max(0) + 1) * 8 * g.dx))
        for src in self.gas.sources:
            if src.active:
                boxes.append(src.bounds())
        if not boxes:
            return Regions.empty()
        lo = np.min([np.asarray(b[0], float) for b in boxes], axis=0)
        hi = np.max([np.asarray(b[1], float) for b in boxes], axis=0)
        speed = self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))
        return Regions(lo[None], hi[None], np.array([speed]))

    def set_relevance(self, levels, policy: str = "freeze") -> bool:
        """Dormant: freeze (policy freeze or catch_up) or step as a proxy. Between frames."""
        dormant = levels is not None and len(levels) > 0 and int(levels[0]) == 0
        self._policy = policy
        self.frozen = dormant and policy != "proxy"
        if policy != "catch_up":
            self.missed = 0.0
        proxy = dormant and policy == "proxy"
        if proxy != self.proxy:
            self.proxy = proxy
            self._skip = 0
            self.missed += self._acc  # time of skipped proxy frames: caught up in CFL steps, not one big step
            self._acc = 0.0
            self._plan_frame()  # the coming frame already steps the new way
        return False  # never part of a frame graph (graph_safe is False)

    def catch_up(self, budget: float) -> float:
        """Relevant again after catch_up: simulate up to ``budget`` seconds of the time it missed, in CFL steps
        with the sources as they are now (between frames). Returns the time still missed."""
        t = min(self.missed, budget)
        if t <= 0.0 or self.frozen:
            return self.missed
        speed = self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))
        n = math.ceil(speed * t / max(self.domain.cfl * self.domain.voxel_size, 1e-9) - 1e-9)
        n = min(max(n, 1), max(1, self.domain.max_steps * math.ceil(t * self.fps - 1e-9)))
        for _ in range(n):
            self._ride()
            self.gas.step(t / n)
        self.catch_up_steps += n
        self.missed = max(0.0, self.missed - t)
        self._plan_frame()
        return self.missed

    # -- coupling ----------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders | FieldColliders) -> None:
        if isinstance(colliders, FieldColliders):
            self._fields[source] = colliders
            return
        self._colliders[source] = colliders
        if self.burner is not None:
            self.burner.watch(source, colliders)

    def _rasterize(self, gas: GasSolver) -> None:
        g = gas.grid
        for cols in self._colliders.values():
            if cols.count:
                wp.launch(k_rasterize_boxes, g.threads, [g.view, cols.count, cols.transform, cols.half_extents,
                                                         cols.velocity, g["solid"], g["su"], g["sv"], g["sw"]],
                          device=self.device)
        for fc in self._fields.values():
            wp.launch(k_rasterize_fields, g.threads, [g.view, fc.count, fc.volumes, fc.transform, fc.velocity, fc.lower,
                                                      fc.upper, fc.band, g["solid"], g["su"], g["sv"], g["sw"]],
                      device=self.device)

    def _ride(self) -> None:
        """Move sources that ride on bodies to where their body is now, with its velocity and spin."""
        cache = {}
        for s, src in zip(self.scene_sources, self.gas.sources, strict=True):
            if not s.attach_to:
                continue
            solver, i = self._bodies[s.attach_to]
            cols = self._colliders.get(solver)
            if cols is None:
                continue  # no coupling rule brings that solver's bodies here yet
            if solver not in cache:
                cache[solver] = (cols.transform.numpy(), cols.velocity.numpy())
            q, qd = cache[solver]
            p, r = np.array(q[i, :3], float), np.array(q[i, 3:], float)
            off = _rotate(r, np.array(s.center, float))
            src.transform = (*(p + off), *r)
            src.velocity = tuple(np.array(s.velocity, float) + qd[i, :3])
            src.spin = tuple(float(x) for x in qd[i, 3:])

    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Air drag of the gas on the bodies of ``source`` (lagged two-way coupling)."""
        cols = self._colliders.get(source)
        if cols is None or not cols.count:
            return None
        out = self._out.get(source)
        if out is None or out.force.shape[0] != cols.count:
            out = self._out[source] = ForceBatch(wp.zeros(cols.count, dtype=wp.vec3, device=self.device),
                                                 wp.zeros(cols.count, dtype=wp.vec3, device=self.device))
        g = self.gas.grid
        if (g.n_active == 0 and not any(self.domain.wind)) or self.domain.drag <= 0.0:
            out.force.zero_()
            return out
        mass = cols.mass if cols.mass is not None else wp.zeros(cols.count, dtype=float, device=self.device)
        wp.launch(k_box_drag, cols.count, [g.view, g["u"], g["v"], g["w"], g["temperature"], float(self.domain.ambient),
                                           cols.transform, cols.half_extents, cols.velocity, mass,
                                           int(cols.mass is not None), float(self._dt), float(self.domain.drag),
                                           out.force, out.torque], device=self.device)
        return out

    def velocity_field(self) -> GasField | None:
        g = self.gas.grid
        temp = g["temperature"] if "temperature" in self.gas.channels else None
        return GasField(g.view, g["u"], g["v"], g["w"], temp)

    def graph_safe(self) -> bool:
        return False  # tiles wake and sleep between steps (host bookkeeping)

    # -- read-out --------------------------------------------------------------
    def stats(self) -> dict:
        g = self.gas.grid
        last = self.gas.last
        return {
            "active_tiles": g.n_active,
            "active_voxels": g.voxels,
            "steps_last_frame": self.steps_last_frame,
            "frozen": self.frozen,
            "frozen_steps": self.frozen_steps,
            "proxy": self.proxy,
            "proxy_steps": self.proxy_steps,
            "catch_up_steps": self.catch_up_steps,
            "pressure_iterations": last.get("pressure_iterations", 0),
            "smoke": self.gas.total("density"),
            **({"fuel": self.gas.total("fuel"), "flame": self.gas.total("flame"),
                "max_temperature": self.max_value("temperature")} if self.burns else {}),
            **({"burning": self.burner.stats()} if self.burner is not None else {}),
        }

    def max_value(self, channel: str) -> float:
        v = self.gas.grid.values(channel)
        return float(v.max()) if v.size else 0.0

    def preview(self, max_points: int = 40_000, threshold: float = 0.02):
        """Voxels worth drawing in the viewport: centres (N, 3), smoke density (N,) and heat 0..1 (N,), where
        heat is the flame (or, without fire, temperature over 600 K). Thinned evenly past ``max_points``."""
        g = self.gas.grid
        if not g.n_active:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        dens = g.values("density")
        heat = (np.clip(g.values("flame"), 0.0, 1.0) if "flame" in self.gas.channels
                else np.clip(g.values("temperature") / 600.0, 0.0, 1.0))
        keep = np.flatnonzero((dens > threshold) | (heat > threshold))
        if len(keep) > max_points:
            keep = keep[:: -(-len(keep) // max_points)]
        centres = g.origin + (g.voxel_coords()[keep] + 0.5) * g.dx
        return centres.astype(np.float32), dens[keep].astype(np.float32), heat[keep].astype(np.float32)

    def render_grids(self) -> dict:
        """This frame's density, temperature (kelvin above ambient) and flame as sparse grids in ``read_vdb``'s layout
        (``{name: {"tiles", "blocks", "voxel_size", "translation", "metadata"}}``): what a final render reads,
        the same grids ``write_vdb`` writes, without the file."""
        from ..gas.vdb import grids_from_tilegrid

        gas = self.gas
        if gas is None:
            return {}
        names = {c: c for c in gas.channels if c in ("density", "temperature", "flame")}
        out = {}
        for gr in grids_from_tilegrid(gas.grid, names):
            out[gr.name] = {"tiles": gr.tiles, "blocks": gr.blocks, "voxel_size": gr.voxel_size,
                            "translation": gr.translation, "metadata": {"orrunfx_ambient": float(self.domain.ambient)}}
        return out

    def state_arrays(self) -> list:
        g = self.gas.grid
        return [g[n] for n in ("u", "v", "w", *self.gas.channels)]

    def write_vdb(self, path: str | Path) -> Path:
        """This frame's gas as one OpenVDB file: density, temperature (kelvin above ambient), fuel and flame when
        it burns, velocity."""
        from ..gas.vdb import grids_from_tilegrid, write_vdb

        names = {c: c for c in self.gas.channels}
        names["velocity"] = "velocity"
        grids = grids_from_tilegrid(self.gas.grid, names)
        for gr in grids:
            gr.metadata["orrunfx_ambient"] = float(self.domain.ambient)
        return write_vdb(path, grids)


def _flammable(scene: Scene) -> bool:
    """Whether the scene holds solids that can burn (breakables of a material with a char rate)."""
    if not scene.breakables:
        return False
    from ..destruction.build import material_of

    return any(material_of(b).char_rate > 0.0 for b in scene.breakables)


def _rotate(q, v):
    """Rotate vector v by quaternion q (x, y, z, w)."""
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)
