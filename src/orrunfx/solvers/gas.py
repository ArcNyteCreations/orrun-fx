# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas solver adapter: a scene's GasDomain and GasSources on the shared clock.

The gas takes as few steps per frame as its speed allows (CFL), not one per coupling handover: when it
shares the clock with a rigid solver handing over 24 times a frame, the gas still steps 1 to 8 times,
on handovers spread evenly through the frame, so frames end with the gas exactly at frame time.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ..gas.combustion import Combustion, Turbulence, flame_decay
from ..coupling.interfaces import BoxColliders, FieldColliders, ForceBatch
from ..gas.coupling import GasField, k_box_drag, k_rasterize_boxes, k_rasterize_fields
from ..gas.solver import ADVECTION, SIDES, Channel, GasSettings, GasSolver, Source
from ..gas.burning import BurningSolids
from ..gas.settings import VELOCITY_ADVECTION, burning_channels
from ..gas.shape import capsules, extent, of_source, trail
from ..gas.sources import BOX, CAPSULES, GRID, SPHERE
from ..coupling.forces import _rotate as _euler
from ..scene.scene import GasDomain, GasSource, Scene

ENGINES = ("simkit", "warp")
FIRE_FPS = 96  # fewest steps a second for burning with oxygen
COMBUSTION = ("simple", "oxygen")
MODES = {"max": 0, "add": 1, "remove": 2}  # GasSource.mode, as gas.settings.Source has it

MIN_SYNC_FPS = 24.0
STRAIGHT = (0.0, 0.0, 0.0, 1.0)  # not turned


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
        self.splits = 1  # times the scheduler repeats them in a frame, when it says so (set_splits)
        self.max_dt = None
        self.gas: Any = None  # GasSolver (Warp) or vk.VkGasSolver (simkit): the same API
        self._colliders: dict[str, BoxColliders] = {}
        self._fields: dict[str, FieldColliders] = {}  # field parts (FS4): solid, never pushed
        self._out: dict[str, ForceBatch] = {}
        self._simbricks: dict = {}  # field colliders as bricks on the sim device (simkit engine), per source
        self._mirror = None  # the gas copied into Warp arrays for solvers that read it in Warp (cloth, hair)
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
                         gravity=tuple(c * dom.gravity_scale for c in scene.settings.gravity), ambient=dom.ambient, buoyancy=dom.buoyancy,
                         smoke_weight=dom.smoke_weight, vorticity=dom.vorticity,
                         flame_vorticity=dom.flame_vorticity, wind=tuple(dom.wind),
                         scalar_advection=dom.advection, seed=scene.settings.seed, subgrid=dom.subgrid,
                         velocity_advection=dom.velocity_advection, pad=dom.pad, max_tiles=dom.max_tiles)
        if dom.velocity_advection not in VELOCITY_ADVECTION:
            raise ValueError(f"gas domain {dom.name!r}: velocity_advection must be one of "
                             f"{', '.join(VELOCITY_ADVECTION)}")
        if dom.combustion not in COMBUSTION:
            raise ValueError(f"gas domain {dom.name!r}: combustion must be one of {', '.join(COMBUSTION)}")
        self.split = False  # the air on voxels twice the size of the gas's (GasDomain.air "fast")
        self.oxygen = False  # burning with oxygen (gas/vk.py VkOxygenCombustion): set below once the engine is known
        channels = [Channel("density", decay=dom.dissipation), Channel("temperature", decay=dom.cooling, threshold=0.5)]
        self.scene_sources: list[GasSource] = [s for s in scene.gas_sources if s.solver == self.name]
        self.burns = any((s.fuel > 0.0 or s.fire_power > 0.0) and s.mode != "remove" for s in self.scene_sources)
        if dom.engine not in ENGINES:
            raise ValueError(f"gas domain {dom.name!r}: engine must be one of {', '.join(ENGINES)}")
        self.vk = dom.engine == "simkit"
        self.note = ""
        if self.vk and not _sims_vulkan():
            # no Vulkan device (a machine without a driver, a hosted CI runner): the Warp engine is simkit's twin
            # (same results to float rounding), less the simkit-only subgrid model; a heat-release or inflow
            # turbulence source still needs simkit, so it refuses below
            self.vk = False
            lost = [what for what, on in (("subgrid turbulence", st.subgrid != "none"),
                                          ("flow-map air motion", st.velocity_advection != "maccormack"),
                                          ("burning with oxygen", self.burns and dom.combustion == "oxygen"),
                                          ("flame vorticity", self.burns and dom.flame_vorticity > 0.0),
                                          ("outward push", any(s.push_out for s in self.scene_sources))) if on]
            if lost:
                st = replace(st, subgrid="none", velocity_advection="maccormack")
                self.note = (f"gas domain {dom.name!r}: no Vulkan device, so it runs on the Warp engine without "
                             + " and ".join(lost))
            print(f"[orrunfx] {self.note or f'gas domain {dom.name!r}: no Vulkan device, running on the Warp engine'}",
                  file=sys.stderr)
        if not self.vk and (st.subgrid != "none" or st.velocity_advection != "maccormack" or any(x.heat_release > 0.0 or x.inflow_turbulence > 0.0
                                                          for x in self.scene_sources)):
            raise ValueError(f"gas domain {dom.name!r}: subgrid turbulence, flow-map air motion, heat release and "
                             "inflow turbulence need "
                             "the simkit engine (Gas Domain node version 3 or later) and a Vulkan device")
        if dom.engine == "warp" and ((self.burns and dom.flame_vorticity > 0.0) or any(s.push_out for s in self.scene_sources)):
            self.note = f"gas domain {dom.name!r}: flame vorticity and outward push need the simkit engine, so they do nothing here"
            print(f"[orrunfx] {self.note}", file=sys.stderr)
        if self.vk:
            from ..gas import vk
        # solids that burn (wood breakables) light from the gas and feed it fuel (gas/burning.py)
        self.burner = None
        if _flammable(scene):
            self.burns = True
            self.burner = (vk.VkBurning if self.vk else BurningSolids)(heat=dom.heat, ambient=dom.ambient)
        self.oxygen = self.vk and self.burns and dom.combustion == "oxygen"
        self.split = (self.vk and dom.air == "fast" and dom.advection == "conservative"
                      and dom.velocity_advection == "maccormack")
        if self.split:
            st = replace(st, dx=2.0 * dom.voxel_size, split=True)
        if self.oxygen:
            st = replace(st, molecular=True, light_gas=st.velocity_advection == "maccormack")
            channels = burning_channels(dom.dissipation, dom.cooling)
        elif self.burns:
            channels += [Channel("fuel"), Channel("flame", decay=flame_decay(dom.flame_lifetime))]
        self.gas = vk.VkGasSolver(st, channels) if self.vk else GasSolver(st, channels, device=device)
        if self.burner is not None:
            self.gas.reactions.append(self.burner)  # its fuel burns in the same step
        if self.oxygen:
            self.gas.fuel_heat, self.gas.flame_rise = dom.heat, dom.max_temperature
            self.gas.reactions.append(vk.VkOxygenCombustion(ignition=dom.ignition, heat=dom.heat, soot=dom.soot,
                                                            max_temperature=dom.max_temperature,
                                                            expansion=dom.expansion))
        elif self.burns:
            self.gas.reactions.append((vk.VkCombustion if self.vk else Combustion)(
                ignition=dom.ignition, burn_rate=dom.burn_rate, heat=dom.heat, max_temperature=dom.max_temperature,
                soot=dom.soot, expansion=dom.expansion))
        # who each source can ride on: collider index by solver, in the order those solvers build them
        self._bodies = {}
        for i, b in enumerate([b for b in scene.rigid_boxes if b.solver == "rigid"]):
            self._bodies[b.name] = ("rigid", i)
        for i, b in enumerate([b for b in scene.animated_boxes if b.solver == "anim"]):
            self._bodies[b.name] = ("anim", i)
        broken = {b.name for b in scene.breakables if b.solver == "rigid"}
        for s in self.scene_sources:
            if s.attach_to and s.attach_to not in self._bodies and s.attach_to not in broken:
                raise ValueError(f"gas source {s.name!r} rides on {s.attach_to!r}, which is not a rigid or animated box or a breakable")
        self.pieces: Any = None  # (breakable, least speed) -> places, velocities, sizes of its flying pieces (set by the simulation)
        self._shapes = [of_source(scene, s) for s in self.scene_sources]
        self._turned = [tuple(Rotation.from_matrix(_euler(s.rotation)).as_quat()) if any(s.rotation) else STRAIGHT for s in self.scene_sources]
        n = len(self.scene_sources)
        self._last = np.zeros((n, 7))  # where each source was at the last step, and whether there was one
        self._was = np.zeros(n, bool)
        self._thrown = np.zeros((n, 7))  # and where it threw its trails from
        self._threw = np.zeros(n, bool)
        self.gas.colliders.append(self._rasterize_vk if self.vk else self._rasterize)
        if dom.turbulence > 0.0:
            self.gas.forces.append((vk.VkTurbulence if self.vk else Turbulence)(
                strength=dom.turbulence, size=dom.turbulence_size, seed=scene.settings.seed))
        # unified cloth pushes the air back (format 20+, settings.cloth_unified): its drag impulses go in here
        self.cloth_push = None
        if getattr(scene.settings, "cloth_unified", False):
            from ..gas.coupling import PointImpulses

            self.cloth_push = PointImpulses()
            self.gas.forces.append(self.cloth_push)
        self.dust = None  # gas.dust.CrackDust when things that break give it dust
        self.blow = None  # gas.blow.Blow when the scene has force objects
        self.mixture = None  # gas.mixture.Mixture when water or MPM material shares the gas's cells
        # format 24+: smoke and air meet water and MPM material, both ways (the simkit engine only)
        self.together = bool(getattr(scene.settings, "sims_together", False))
        self.mixes = self.vk and self.together
        self.reset()

    def set_dust(self, rigid) -> None:
        """Take the dust of the rigid solver's cracks (gas/dust.py; the simkit engine only)."""
        from ..gas.dust import CrackDust

        if not self.vk or getattr(rigid, "cracks", None) is None:
            return
        self.dust = CrackDust(rigid, seed=self.gas.s.seed)
        self.gas.forces.append(self.dust)
        self.gas.reactions.append(self.dust.react)
        self.gas.colliders.append(self.dust.clear)

    def set_forces(self, field) -> None:
        """Force objects blow the smoke along (docs/FORCES.md)."""
        from ..gas.blow import Blow

        self.blow = Blow(field, field.row(self.domain), 1.0 / self.fps)
        self.gas.forces.insert(0, self.blow)  # before the drag of what flies in this air
        if self.mixture is not None:
            self.mixture.wind = field

    def simulated(self, x) -> np.ndarray:
        """Which points (n, 3) lie in tiles the gas is solved in now."""
        g = self.gas.grid
        if not g.n_active or self.frozen:
            return np.zeros(len(x), bool)
        t = np.floor((np.asarray(x, float) - np.asarray(g.origin, float)) / (8.0 * g.dx)).astype(np.int64)
        return g.slots_of(t) >= 0

    def _top_speed(self) -> float:
        """The fastest the gas may move in the coming steps, for their length."""
        speed = self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))
        return speed if self.blow is None else max(speed, self.blow.speed(self.gas.grid))

    def set_mixture(self, source: str, src) -> None:
        """Couple with a solver whose particles share the gas's cells (Coupler, mode "mixture")."""
        from ..gas.mixture import Mixture

        if not self.vk:
            return  # the Warp engine (no Vulkan device) has no such kernels, nor do the sims that would share it
        if self.mixture is None:
            self.mixture = Mixture()
            self.mixture.wind = self.blow.field if self.blow is not None else None
            self.gas.forces.append(self.mixture.force)
            self.gas.colliders.append(self.mixture.walls)
        add = self.mixture.add_water if src.takes_mixture == "water" else self.mixture.add_material
        add(source, src)

    def mixture_exchange(self, source: str) -> dict:
        """The last step's exchange with the source's loose material [N s], and the gas voxels all of them fill."""
        m = self.mixture
        return {} if m is None else {"impulse": m.shares().get(source, 0.0), "walls": m.packed}

    def set_air_impulses(self, source: str, points, impulses) -> None:
        """Cloth ``source`` pushed the air: impulses [N s] at points, put in at the next gas step (lagged)."""
        if self.cloth_push is not None:
            self.cloth_push.add(points, impulses)

    def _sources(self, frame: int) -> list[Source]:
        out = []
        for i, s in enumerate(self.scene_sources):
            active = frame >= s.start and (s.end < 0 or frame < s.end) and not self._on_pieces(s)
            size = extent(s)
            field = self._shapes[i]
            kind = GRID if field is not None else SPHERE if s.shape == "sphere" else BOX
            pose = (*s.center, *self._turned[i])
            if s.mode == "remove":  # a drain: it only takes away
                out.append(Source(shape=kind, size=size, attach=s.attach_to, field=field, transform=pose, mode=MODES[s.mode], noise=s.noise,
                                  noise_size=s.noise_size, active=active, seed=self.gas.s.seed * 7919 + i))
                continue
            out.append(Source(shape=kind, transform=pose, size=size, attach=s.attach_to, field=field, speed=s.speed, spread=s.spread,
                              values={"density": s.density, "temperature": s.temperature,
                                      # without oxygen burning (no Vulkan) a fire of so many kW is just fuel
                                      "fuel": s.fuel if self.oxygen or s.fire_power <= 0.0 else max(s.fuel, 1.0)},
                              fire_power=s.fire_power if self.oxygen else 0.0,
                              velocity=tuple(s.velocity), mode=MODES[s.mode], push_out=s.push_out, noise=s.noise,
                              noise_size=s.noise_size, active=active, seed=self.gas.s.seed * 7919 + i,
                              heat_release=s.heat_release, inflow_turbulence=s.inflow_turbulence))
        return out

    def _on_pieces(self, s) -> bool:
        return bool(s.attach_to) and s.attach_to not in self._bodies

    def _feed(self, dt: float, behind: float = 0.0) -> None:
        """The sources of the step of ``dt`` gas seconds that comes now (or came ``behind`` seconds ago): moved with what they ride on, those that move fast also
        at places between, and the trails of what flies."""
        at = self.frame + self._calls / max(1, self._total_calls) - behind * self.fps
        frame = self.frame if behind <= 0.0 else max(int(at + 1e-6), 0)
        self.gas.sources = self._sources(frame)
        self._ride()
        out: list[Source] = []
        now = at / self.fps * self.domain.time_scale
        floor = self.domain.lo[2] if "-z" in self.domain.closed else None
        for i, (s, src) in enumerate(zip(self.scene_sources, self.gas.sources, strict=True)):
            pose = np.asarray(src.transform, float)
            out += self._between(src, self._last[i], int(s.substeps)) if s.substeps > 1 and self._was[i] and src.active else [src]
            self._last[i], self._was[i] = pose, True
            smoke = None
            if self._on_pieces(s):
                if self.pieces is not None and frame >= s.start and (s.end < 0 or frame < s.end):
                    x, v, r = self.pieces(s.attach_to, s.trail_least)
                    if len(x):
                        back = v * dt / self.domain.time_scale
                        smoke = capsules(x - back, x, np.minimum(r, s.trail_size)), 1.0
            elif s.trails > 0 and frame >= s.start:
                if not self._threw[i]:
                    self._thrown[i], self._threw[i] = pose, True
                t = now - s.start / self.fps * self.domain.time_scale
                smoke = trail(s, self._thrown[i], t, t - dt, 9.81 * self.domain.gravity_scale, floor, src.seed)
            if smoke is not None:
                field, left = smoke
                fuel = s.fuel if s.fire_power <= 0.0 else max(s.fuel, 1.0)  # a fire's kilowatts are for its whole shape: here, plain fuel
                out.append(Source(shape=CAPSULES, field=field, mode=src.mode, noise=s.noise, noise_size=s.noise_size, seed=src.seed,
                                  values={"density": s.density * left, "temperature": s.temperature * left, "fuel": fuel * left}))
        self.gas.sources = out

    @staticmethod
    def _between(src: Source, last, n: int) -> list[Source]:
        """``src`` at ``n`` places on its way from ``last``, sharing out what it pours in by the second."""
        a, b = np.asarray(last, float), np.asarray(src.transform, float)
        if np.allclose(a, b, atol=1e-7):
            return [src]
        if a[3:] @ b[3:] < 0:
            a[3:] = -a[3:]
        out = []
        for k in range(1, n + 1):
            p = a + (b - a) * k / n
            p[3:] /= np.linalg.norm(p[3:])
            values = {c: v / n for c, v in src.values.items()} if src.mode == MODES["add"] else src.values
            out.append(replace(src, transform=tuple(p), values=values, heat_release=src.heat_release / n, fire_power=src.fire_power / n))
        return out

    def reset(self) -> None:
        self.gas.reset()
        self._was[:] = self._threw[:] = False
        if getattr(self, "cloth_push", None) is not None:
            self.cloth_push._take()
        if getattr(self, "mixture", None) is not None:
            self.mixture.reset()
        if self.burner is not None:
            self.burner.reset()
        dust = getattr(self, "dust", None)
        if dust is not None:
            dust.reset()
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
        return self.substeps * max(1, math.ceil(frame_dt * MIN_SYNC_FPS - 1e-9), self.splits)

    def set_splits(self, n: int) -> None:
        """How often the scheduler repeats a frame's handovers (a Sim Scene node can ask for more of them)."""
        if n != self.splits:
            self.splits = int(n)
            if self.gas is not None and self._calls == 0:
                self._plan_frame()

    def _plan_frame(self) -> None:
        """Steps for the coming frame from the fastest gas now (CFL). Planned at the end of the previous
        frame, so the scheduler sees ``max_dt`` before the frame starts."""
        frame_dt = self.domain.time_scale / self.fps  # the gas's own seconds in a frame
        speed = self._top_speed()
        reach = self._reach() * (self.PROXY_CFL if self.proxy else 1.0)
        n = math.ceil(speed * frame_dt / max(reach, 1e-9) - 1e-9)
        least = math.ceil(frame_dt * FIRE_FPS - 1e-9) if self.oxygen and not self.proxy else 1  # soot forms in 20 ms
        n = min(max(n, least, 1 if self.proxy else self.domain.min_steps), max(1, self.domain.max_steps))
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
            self.max_dt = 1.0 / self.fps / self._n  # the scheduler splits each handover into n / calls calls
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
            self._feed(self._acc * self.domain.time_scale)
            self.gas.step(self._acc * self.domain.time_scale)
            if self.mixture is not None:
                self.mixture.finish()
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

        g = self._cells
        boxes = []
        if g.n_active:
            t = g.active_tiles()
            boxes.append((g.origin + t.min(0) * 8 * g.dx, g.origin + (t.max(0) + 1) * 8 * g.dx))
        for src in self.gas.sources:
            if src.active:
                boxes += src.boxes()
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
        with what sources ride on as it is now (between frames). Returns the time still missed."""
        t = min(self.missed, budget)
        if t <= 0.0 or self.frozen:
            return self.missed
        ts = self.domain.time_scale
        speed = (self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))) * ts
        n = math.ceil(speed * t / max(self._reach(), 1e-9) - 1e-9)
        least = math.ceil(t * ts * FIRE_FPS - 1e-9) if self.oxygen else 1
        n = min(max(n, least, 1), max(1, self.domain.max_steps * math.ceil(t * self.fps - 1e-9)))
        for k in range(n):
            self._feed(t * ts / n, self.missed - t * (k + 1) / n)
            self.gas.step(t * ts / n)
            if self.mixture is not None:
                self.mixture.finish()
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

    @property
    def _cells(self):
        """The grid smoke, heat and fire live on (finer than the air's with a split)."""
        return self.gas.cg if self.vk else self.gas.grid

    def _reach(self) -> float:
        """How far the air may move in a step: cfl voxels of the grid it is solved on."""
        return self.domain.cfl * self.domain.voxel_size * (2.0 if self.split else 1.0)

    def _rasterize(self, gas: GasSolver) -> None:
        g = gas.grid
        ts = self.domain.time_scale  # as _rasterize_vk
        slow = lambda v: v if ts == 1.0 else wp.array(v.numpy() / ts, dtype=v.dtype, device=v.device)  # noqa: E731
        for cols in self._colliders.values():
            if cols.count:
                wp.launch(k_rasterize_boxes, g.threads, [g.view, cols.count, cols.transform, cols.half_extents,
                                                         slow(cols.velocity), g["solid"], g["su"], g["sv"], g["sw"]],
                          device=self.device)
        for fc in self._fields.values():
            wp.launch(k_rasterize_fields, g.threads, [g.view, fc.count, fc.volumes, fc.transform, slow(fc.velocity), fc.lower,
                                                      fc.upper, fc.band, g["solid"], g["su"], g["sv"], g["sw"]],
                      device=self.device)

    def _rasterize_vk(self, gas, pl) -> None:
        """Boxes and field parts as solids on the sim device (their poses handed over as numpy)."""
        from ..gas.vk import PARTF, VkBoxes

        g = gas.grid
        ts = self.domain.time_scale  # walls move at the shot's speed, seen from the gas's own time
        for cols in self._colliders.values():
            if cols.count:
                rec = VkBoxes.pack(cols.transform.numpy(), cols.half_extents.numpy(), cols.velocity.numpy() / ts)
                pl.add("gas_rasterize_boxes", g.threads, g.addr, p=(gas.r.buffer(0, rec), g["solid"], g["su"],
                                                                    g["sv"], g["sw"]), i=(cols.count,))
        for source, fc in self._fields.items():
            if not fc.count or fc.bricks is None:
                continue
            key = (source, fc.version)
            if self._simbricks.get(source, (None,))[0] != key:
                from ..simkit.bricks import SimBricks

                self._simbricks[source] = (key, SimBricks(gas.r.dev, fc.bricks()))
            sb = self._simbricks[source][1]
            parts = np.zeros((fc.count, PARTF), np.float32)
            parts[:, 0:7] = fc.transform.numpy().reshape(-1, 7)
            parts[:, 7:13] = fc.velocity.numpy().reshape(-1, 6) / ts
            parts[:, 13] = np.arange(fc.count)
            parts[:, 16:19] = fc.lower.numpy().reshape(-1, 3)
            parts[:, 19:22] = fc.upper.numpy().reshape(-1, 3)
            pl.add("gas_rasterize_fields", g.threads, g.addr,
                   p=(gas.r.buffer(0, parts), g["solid"], g["su"], g["sv"], g["sw"], int(sb.info.device_address)),
                   i=(fc.count,))

    def _ride(self) -> None:
        """Move sources that ride on bodies to where their body is now, with its velocity and spin."""
        cache = {}
        for s, src in zip(self.scene_sources, self.gas.sources, strict=True):
            if getattr(s, "path", None):  # it hangs on something that keys move (core/attach.py)
                self._along(s, src)
                continue
            if not s.attach_to or self._on_pieces(s):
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
            src.transform = (*(p + off), *(r if src.transform[3:] == STRAIGHT else (Rotation.from_quat(r) * Rotation.from_quat(src.transform[3:])).as_quat()))
            share = s.ride_push / self.domain.time_scale  # the gas's seconds are not the body's
            src.velocity = tuple(np.array(s.velocity, float) + share * qd[i, :3])
            src.spin = tuple(float(share * x) for x in qd[i, 3:])

    def _along(self, s, src) -> None:
        """Move a source along the path it was given, a place and a turn a frame, with that motion's velocity and spin."""
        t = self.frame + self._calls / max(1, self._total_calls)
        last = len(s.path) - 1
        i = min(int(t), last)
        j = min(i + 1, last)
        w = min(t, last) - i
        (_, a, Ra), (_, b, Rb) = s.path[i], s.path[j]
        a, b = np.asarray(a, float), np.asarray(b, float)
        turn = Rotation.from_matrix(np.asarray(Rb) @ np.asarray(Ra).T).as_rotvec()
        R = Rotation.from_rotvec(w * turn).as_matrix() @ np.asarray(Ra)
        src.transform = (*((1.0 - w) * a + w * b), *(Rotation.from_matrix(R) * Rotation.from_quat(src.transform[3:])).as_quat())
        share = s.ride_push * self.fps / self.domain.time_scale  # the gas's seconds are not the source's
        src.velocity = tuple(R @ np.array(s.velocity, float) + share * (b - a))
        src.spin = tuple(float(share * x) for x in turn)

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
        if self.vk:
            from ..gas.vk import VkBoxes

            gs = self.gas
            rec = VkBoxes.pack(cols.transform.numpy(), cols.half_extents.numpy(), cols.velocity.numpy())
            mass = cols.mass.numpy() if cols.mass is not None else np.zeros(cols.count, np.float32)
            outb = gs.r.buffer(0, np.zeros(cols.count * 6, np.float32))
            pl = gs.r.plan()
            pl.add("gas_box_drag", cols.count, g.addr, p=(g["u"], g["v"], g["w"], g["temperature"],
                                                         gs.r.buffer(0, rec), gs.r.buffer(0, np.float32(mass)), outb),
                   s=(float(self.domain.ambient), float(self._dt), float(self.domain.drag)),
                   i=(cols.count, int(cols.mass is not None)))
            pl.run()
            ft = outb.to_numpy().view(np.float32)[: cols.count * 6].reshape(-1, 6)
            out.force.assign(np.ascontiguousarray(ft[:, :3]))
            out.torque.assign(np.ascontiguousarray(ft[:, 3:]))
            return out
        mass = cols.mass if cols.mass is not None else wp.zeros(cols.count, dtype=float, device=self.device)
        wp.launch(k_box_drag, cols.count, [g.view, g["u"], g["v"], g["w"], g["temperature"], float(self.domain.ambient),
                                           cols.transform, cols.half_extents, cols.velocity, mass,
                                           int(cols.mass is not None), float(self._dt), float(self.domain.drag),
                                           out.force, out.torque], device=self.device)
        return out

    def velocity_field(self) -> GasField | None:
        if self.vk:
            return self._warp_mirror()
        g = self.gas.grid
        temp = g["temperature"] if "temperature" in self.gas.channels else None
        return GasField(g.view, g["u"], g["v"], g["w"], temp)

    def _warp_mirror(self) -> GasField:
        """The gas copied into a Warp grid for solvers that still read it in Warp kernels (cloth VBD, hair) until
        they move to the sim device too (off-Warp plan phases 3 and 5). Copied once per gas step."""
        from ..gas.grid import TileGrid

        g = self.gas.grid
        key = (self.gas.steps, self.gas.time)
        m = self._mirror
        if m is None or m[0] != key:
            wg = m[1] if m is not None else TileGrid(g.origin, g.origin + np.array(g.shape) * g.dx, g.dx,
                                                     device=self.device, closed=g.closed, wind=g.wind)
            wg.set_tiles(g.active_tiles())
            names = ["u", "v", "w"] + (["temperature"] if "temperature" in self.gas.channels else [])
            for name in names:
                wg.add_field(name)
                _copy_blocks(wg, g, name)
            self._mirror = m = (key, wg)
        wg = m[1]
        return GasField(wg.view, wg["u"], wg["v"], wg["w"], wg["temperature"] if "temperature" in wg.fields else None)

    def graph_safe(self) -> bool:
        return False  # tiles wake and sleep between steps (host bookkeeping)

    # -- read-out --------------------------------------------------------------
    def stats(self) -> dict:
        g = self._cells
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
            **({"material": {"impulse": self.mixture.impulse, "walls": self.mixture.packed}}
               if self.mixture is not None else {}),
            **({"burning": self.burner.stats()} if self.burner is not None else {}),
        }

    def max_value(self, channel: str) -> float:
        v = self._cells.values(channel)
        return float(v.max()) if v.size else 0.0

    def preview(self, max_points: int = 40_000, threshold: float = 0.02):
        """Voxels worth drawing in the viewport: centres (N, 3), smoke density (N,) and heat 0..1 (N,), where
        heat is the flame (or, without fire, temperature over 600 K). Thinned evenly past ``max_points``."""
        g = self._cells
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

    def volume(self, threshold: float = 1.0e-3) -> dict | None:
        """This frame's gas for drawing as a volume, in the film renderer's sparse layout
        (``orrunrender.volume.Grid``: leaf coordinates, (n, 8, 8, 8) blocks indexed [x, y, z], voxel size, the
        centre of voxel 0): density, temperature above ambient and flame (when it burns) on the leaves that hold
        smoke or heat, as float16 (it crosses to the viewport's process). None when there is nothing to draw."""
        g = self._cells
        if not g.n_active:
            return None
        dens = g.tile_values("density")
        temp = g.tile_values("temperature") if "temperature" in self.gas.channels else None
        flame = g.tile_values("flame") if "flame" in self.gas.channels else None
        live = dens.reshape(len(dens), -1).max(1) > threshold
        if flame is not None:
            live |= flame.reshape(len(flame), -1).max(1) > threshold
        if not live.any():
            return None
        out = {"tiles": g.active_tiles()[live].astype(np.int32), "voxel_size": float(g.dx),
               "translation": tuple(float(v) for v in g.origin + 0.5 * g.dx), "ambient": float(self.domain.ambient),
               **self.domain.drawn(),
               "fire": "soot" if self.oxygen else "flame",
               "density": dens[live].astype(np.float16)}
        if temp is not None:
            out["temperature"] = temp[live].astype(np.float16)
        if flame is not None:
            out["flame"] = flame[live].astype(np.float16)
        out["velocity"] = self._drift(out["tiles"]).astype(np.float16)
        return out

    def _drift(self, tiles: np.ndarray) -> np.ndarray:
        """How fast the drawn leaves' gas goes [m/s of the shot]: (n, 4, 4, 4, 3), a value every other voxel (motion blur)."""
        from ..gas.tiles import tile_keys
        from ..gas.vdb import _centred

        g = self.gas.grid
        want, have = tile_keys(tiles // 2 if self.split else tiles), tile_keys(g.active_tiles())
        if not len(have):
            return np.zeros((len(tiles), 4, 4, 4, 3), np.float32)
        order = np.argsort(have, kind="stable")
        rows = order[np.minimum(np.searchsorted(have[order], want), len(have) - 1)]
        used, at = np.unique(rows, return_inverse=True)  # (only what is drawn is copied)
        uvw = g.centre_velocity(used) if hasattr(g, "centre_velocity") else [_centred(g, c, a)[used] for a, c in enumerate("uvw")]
        if self.split:  # the air's voxels are twice as wide: an eighth of its leaf is one of the smoke's
            cells = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1)[None] + (tiles % 2 * 4)[:, None, None, None]
            out = np.stack([c[at[:, None, None, None], cells[..., 0], cells[..., 1], cells[..., 2]] for c in uvw], -1)
        else:
            for ax in (1, 2, 3):  # the mean of each two voxels, axis by axis
                uvw = [0.5 * (c[(slice(None),) * ax + (slice(0, None, 2),)] + c[(slice(None),) * ax + (slice(1, None, 2),)]) for c in uvw]
            out = np.stack(uvw, -1)[at]
        out[have[rows] != want] = 0.0
        return np.nan_to_num(out) * np.float32(self.domain.time_scale)

    def nonfinite(self) -> int:
        return self.gas.nonfinite() if self.vk and self.gas is not None else 0

    def close(self) -> None:
        if self.vk and self.gas is not None:
            self.gas.close()

    def state_arrays(self) -> list:
        if self.vk:
            return []  # not Warp: unstable_solvers reads nonfinite() instead
        g = self.gas.grid
        return [g[n] for n in ("u", "v", "w", *self.gas.channels)]

    def write_vdb(self, path: str | Path) -> Path:
        """This frame's gas as one OpenVDB file: density, temperature (kelvin above ambient), fuel and flame when
        it burns, velocity."""
        from ..gas.vdb import grids_from_tilegrid, write_vdb

        names = {c: c for c in self.gas.channels}
        if self.split:
            grids = grids_from_tilegrid(self._cells, names)
            grids += grids_from_tilegrid(self.gas.grid, {"velocity": "velocity"})
        else:
            names["velocity"] = "velocity"
            grids = grids_from_tilegrid(self.gas.grid, names)
        for gr in grids:
            if gr.name == "velocity":
                gr.blocks = gr.blocks * np.float32(self.domain.time_scale)  # metres per second of the shot
            gr.metadata["orrunfx_ambient"] = float(self.domain.ambient)
            gr.metadata["orrunfx_fire"] = "soot" if self.oxygen else "flame"
        return write_vdb(path, grids)


def default_rules(solvers: dict, rules: list, named: bool = False) -> list[dict]:
    """Coupling the scene gets for its gas unless it names its own (files of format 24 and newer): bodies stir the
    smoke and feel it, cloth blows in it and pushes it. ``rules``: those there already, ``named``: the scene itself
    says what goes into its gas."""
    if not getattr(solvers.get("gas"), "together", False):
        return []
    have = {(r.source, r.target) for r in rules}
    out = []
    if not named:
        for src, mode in (("rigid", "lagged"), ("anim", "one_way"), ("field", "one_way")):
            if src in solvers and (src, "gas") not in have:
                out.append({"source": src, "target": "gas", "mode": mode})
    if ("gas", "cloth") not in have and hasattr(solvers.get("cloth"), "set_velocity_field"):
        out.append({"source": "gas", "target": "cloth", "mode": "field"})
    return out


def _copy_blocks(dst, src, name: str) -> None:
    """Copy a field tile by tile between two grids holding the same active tiles (slots may differ)."""
    blocks = src.tile_values(name)
    f = np.zeros((dst.capacity, 8, 8, 8), np.float32)
    f[dst._active] = blocks
    dst[name].assign(f.reshape(-1))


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


def _sims_vulkan() -> bool:
    """The sims' Vulkan device can be made here (simkit.device.sim_device's own test)."""
    from ..core import vulkan_backend

    return vulkan_backend.pick().usable
