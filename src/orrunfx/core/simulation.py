# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds solvers from a Scene, wires the coupler and runs the clock."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import warp as wp

from ..coupling import sim_scene
from ..coupling.coupler import Coupler, CouplingRule
from . import determinism
from ..coupling.scheduler import Scheduler
from ..scene.scene import Scene

log = logging.getLogger(__name__)


def default_device(requested: str | None = None) -> str:
    """The scene's own device, else ORRUNFX_DEVICE (Preferences > System > Compute Device), else the best one."""
    wp.init()
    if requested:
        return requested
    env = os.environ.get("ORRUNFX_DEVICE", "").strip()
    if env == "cpu" or (env.startswith("cuda") and env in {str(d) for d in wp.get_cuda_devices()}):
        return env  # a GPU that is gone (unplugged, other PC) falls through to the best one
    return "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def _count_bad(x: wp.array[float], bad: wp.array[wp.int32]):
    i = wp.tid()
    if not wp.isfinite(x[i]):
        wp.atomic_add(bad, 0, 1)


def nonfinite_count(arrays) -> int:
    """How many NaN/inf numbers the arrays hold. Warp arrays on a GPU are counted there (one int copied back per
    GPU). Host arrays are counted on the host, also when the scene runs on a GPU: the unified cloth solver keeps its
    state there, and a CUDA kernel that reads host memory loses the whole device."""
    bad: dict[str, wp.array] = {}
    host = 0
    for a in arrays:
        if a is None or a.size == 0:
            continue
        if not isinstance(a, np.ndarray) and a.device.is_cuda:
            flat = a.view(dtype=float).flatten()
            count = bad.setdefault(str(a.device), wp.zeros(1, dtype=wp.int32, device=a.device))
            wp.launch(_count_bad, flat.size, [flat, count], device=a.device)
            continue
        host += int(np.count_nonzero(~np.isfinite(a if isinstance(a, np.ndarray) else a.numpy())))
    return host + sum(int(b.numpy()[0]) for b in bad.values())


TINY_BOX = 0.01  # half extent [m] below which rigid boxes keep the full substep count


def _rigid_solver(substeps: int):
    """The rigid solver (rigid bodies and breakables). It runs on the sims' Vulkan device and needs one."""
    from ..simkit.device import need_sim_device
    from ..solvers.rigid_slang import SlangRigidSolver

    need_sim_device("Rigid bodies and breakables")
    return SlangRigidSolver(substeps=substeps)


class Simulation:
    def __init__(
        self,
        scene: Scene,
        substeps: int = 48,
        sync_steps: int | None = None,
        rigid_substeps: int | None = 24,
        cloth_substeps: int = 48,
    ):
        self.scene = scene
        if scene.garments or scene.straps:
            from ..coupling.blades import with_blades

            scene = with_blades(scene)
        self.device = default_device(scene.settings.device)
        solvers = {}
        if scene.animated_boxes:
            from ..solvers.animated import AnimatedSolver

            solvers["anim"] = AnimatedSolver()
        if scene.rigid_boxes or scene.breakables:
            # XPBD rigid bodies stay stable at half the full substeps (gate results within 1 cm, see
            # docs/PERFORMANCE.md) and the rigid solver is most of a frame's kernel launches.
            rs = rigid_substeps or substeps
            if scene.rigid_boxes and min(min(b.half_extents) for b in scene.rigid_boxes) < TINY_BOX:
                # boxes under ~2 cm need the full step and handover rate, or lagged contact
                # forces can spin them up (found by the extreme-settings test)
                rs = max(rs, substeps)
            solvers["rigid"] = _rigid_solver(rs)
        if scene.garments or scene.straps or scene.hardware:
            from ..solvers.cloth_unified import SUBSTEPS, UnifiedClothSolver

            solvers["cloth"] = UnifiedClothSolver(substeps=min(cloth_substeps, SUBSTEPS))
        if getattr(scene, "characters", None):
            from ..solvers.character import CharacterSolver

            solvers["character"] = CharacterSolver()
        if getattr(scene, "metal_sheets", None):
            from ..solvers.metal_shell import MetalSheetSolver

            metal = solvers["metal"] = MetalSheetSolver()
            # called on every handover of the others, never changing their rate; it skips those it has nothing to do on
            metal.max_dt = 1.0 / (scene.settings.fps * metal.substeps)
            metal.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0 and s is not metal), default=metal.substeps)
        if getattr(scene, "hair", None):
            from ..solvers.hair import HairSolver

            hair = HairSolver()
            want = max(h.substeps for h in scene.hair)
            # called on every handover of the others (never changing their rate); max_dt adds calls where
            # the others hand over less often than the hair needs to step
            hair.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=want)
            hair.max_dt = 1.0 / (scene.settings.fps * want)
            solvers["hair"] = hair
        if getattr(scene, "field_colliders", None):
            from ..solvers.field_collider import FieldColliderSolver

            solvers["field"] = FieldColliderSolver()
        from ..gas import dust as crack_dust

        if scene.gas_domains or crack_dust.wanted(scene):
            from ..solvers.gas import GasDomainSolver

            gas = GasDomainSolver()
            # called once per coupling handover; it takes only the steps its speed needs (see solvers/gas.py)
            gas.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=1)
            solvers["gas"] = gas
        if getattr(scene, "mpm_bodies", None):
            from ..solvers.mpm import MpmSolver

            mpm = MpmSolver()
            # called once per coupling handover; it takes the substeps its explicit limit needs (solvers/mpm.py)
            mpm.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=1)
            solvers["mpm"] = mpm
        if getattr(scene, "liquid_bodies", None):
            from ..solvers.liquid import LiquidSolver

            liquid = LiquidSolver()
            # called once per coupling handover; it takes the substeps its CFL limit needs (solvers/liquid.py)
            liquid.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=1)
            solvers["liquid"] = liquid
        if getattr(scene, "weathers", None):
            from ..solvers.weather import WeatherSolver

            weather = WeatherSolver()
            # called once per coupling handover; it does the whole frame's weather on the last one
            weather.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=1)
            solvers["weather"] = weather
        from ..solvers import forces as force_objects

        if force_objects.wanted(scene, solvers):
            solvers["force"] = force_objects.ForceSolver()
        determinism.use(scene.settings.repeatable)  # after the solver modules are imported, before they build
        for name, s in solvers.items():
            s.build(crack_dust.with_domain(scene) if name == "gas" else scene, self.device)
        rules = [CouplingRule.from_dict(r) for r in scene.coupling if r["source"] in solvers and r["target"] in solvers]
        if any(r.source == "character" and r.target == "cloth" for r in rules):
            cloth: Any = solvers["cloth"]
            cloth.press_on(solvers["character"])  # the cloth meets skins that move, frame by frame
        if any(c.tier == "tissue" for c in scene.characters):
            flesh: Any = solvers["character"]
            flesh.touch([solvers[k] for k in ("rigid", "anim") if k in solvers])
        gas_named = any(r.target == "gas" and r.mode.value != "mixture" for r in rules)  # the scene's own say
        if "metal" in solvers and not any(r.target == "metal" for r in rules):
            # metal sheets are hit by whatever moves unless the scene says otherwise
            for src, mode in (("rigid", "lagged"), ("anim", "one_way")):
                if src in solvers:
                    rules.append(CouplingRule.from_dict({"source": src, "target": "metal", "mode": mode}))
        if getattr(solvers.get("gas"), "burner", None) is not None and "rigid" in solvers and not any(
                r.source == "rigid" and r.target == "gas" for r in rules) and gas_named:
            # wood that can burn has to be seen by the fire (and stirs the smoke) unless the scene says otherwise
            # (where sims act on each other the gas's default rules below give it both ways)
            rules.append(CouplingRule.from_dict({"source": "rigid", "target": "gas", "mode": "one_way"}))
        if "gas" in solvers and "rigid" in solvers and crack_dust.wanted(scene):
            air: Any = solvers["gas"]
            air.set_dust(solvers["rigid"])
            if gas_named and not any(r.source == "rigid" and r.target == "gas" for r in rules):  # falling pieces stir their dust
                rules.append(CouplingRule.from_dict({"source": "rigid", "target": "gas", "mode": "one_way"}))
        trailing = {b.name for b in scene.breakables} & {s.attach_to for s in scene.gas_sources}
        if "gas" in solvers and trailing:
            smoky: Any = solvers["gas"]
            solid: Any = solvers.get("rigid")
            if not hasattr(solid, "flying"):
                raise ValueError(f"smoke behind the pieces of {min(trailing)!r} needs the Slang rigid engine and a Vulkan device")
            smoky.pieces = solid.flying
        if "field" in solvers and not any(r.source == "field" for r in rules):
            # field parts are walls for liquid, smoke and cloth unless the scene says otherwise (FS4)
            for dst in ("gas", "cloth"):
                if dst in solvers:
                    rules.append(CouplingRule.from_dict({"source": "field", "target": dst, "mode": "one_way"}))
        if "mpm" in solvers:
            from ..solvers.mpm import default_rules

            rules += [CouplingRule.from_dict(r) for r in default_rules(solvers, rules)]
        if "liquid" in solvers:
            from ..solvers.liquid import default_rules as liquid_rules

            rules += [CouplingRule.from_dict(r) for r in liquid_rules(solvers, rules)]
        if not solvers and (scene.forces or any(n["type"] == "effect_output" for n in (scene.graph or {}).get("nodes", {}).values())):
            from ..solvers.animated import AnimatedSolver

            # forces with nothing to push yet, effects and other node geometry alone (docs/EFFECTS.md): nothing to solve, but the frames still go by
            solvers["anim"] = AnimatedSolver()
            solvers["anim"].build(scene, self.device)
        self.solvers = solvers
        if "gas" in solvers:
            from ..solvers.gas import default_rules as gas_rules

            rules += [CouplingRule.from_dict(r) for r in gas_rules(solvers, rules, gas_named)]
        if "hair" in solvers:
            from ..solvers.hair import default_rules as hair_rules

            rules += [CouplingRule.from_dict(r) for r in hair_rules(solvers, rules)]
        rules += [CouplingRule.from_dict(r) for r in force_objects.default_rules(solvers, scene)]
        rules = sim_scene.allowed(scene, rules)
        if "liquid" in solvers and hasattr(solvers["liquid"], "meet"):
            liquid_solver: Any = solvers["liquid"]
            liquid_solver.meet(solvers)
        if "force" in solvers:
            force: Any = solvers["force"]
            force.meet(scene, solvers, rules)
        self.coupler = Coupler(solvers, rules)
        self.scheduler = Scheduler(solvers, self.coupler, scene.settings.fps, sync_steps,
                                   handovers=sim_scene.handovers(scene))
        from .activity import Activity

        # repeatable runs (film frames) never depend on where someone looked: views are ignored there
        self.activity = Activity(solvers, enabled=not scene.settings.repeatable)
        self.scheduler.activity = self.activity

    @property
    def frame(self) -> int:
        return self.scheduler.frame

    @property
    def time(self) -> float:
        return self.scheduler.time

    def step(self, frames: int = 1) -> None:
        with wp.ScopedDevice(self.device):
            for _ in range(frames):
                self.scheduler.step_frame()

    def set_views(self, view_projs, lookahead: float | None = None, always=(), policies=None) -> bool:
        """Simulate only where it matters to these views (4x4 view-projection matrices, OpenGL clip space):
        busy regions that are out of view and cannot reach the view within ``lookahead`` seconds freeze until
        they can (docs/SPARSE_SOLVERS.md). ``always`` names solvers never frozen; ``policies`` picks what a solver's
        dormant regions do instead of freezing (``{"gas": "proxy"}``, core/activity.py). An
        empty list runs everything again. Ignored in repeatable runs; returns whether the views take effect."""
        return self.activity.set_views(view_projs, lookahead, always, policies)

    def close(self) -> None:
        """Release solver resources held outside Python."""
        self.closed = True
        for s in self.solvers.values():
            if hasattr(s, "close"):
                s.close()

    def reset(self) -> None:
        self.scheduler.reset()

    def unstable_solvers(self) -> list[str]:
        """Solvers whose state holds NaN or inf (cheap: counted on the device)."""
        out = []
        for name, s in self.solvers.items():
            arrays = s.state_arrays() if hasattr(s, "state_arrays") else []
            if arrays and nonfinite_count(arrays):
                out.append(name)
            else:
                count = getattr(s, "nonfinite", None)  # a solver on another GPU API counts its own
                if callable(count) and count():
                    out.append(name)
        return out

    def stats(self) -> dict:
        out = {"frame": self.frame, "time": self.time, "device": self.device,
               "activity": self.activity.stats()}
        for name, s in self.solvers.items():
            out[name] = s.stats()
        return out
