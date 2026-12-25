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
from ..scene.scene import AnimatedBox, Scene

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


def resolve_cloth_backend(scene: Scene, requested: str | None = None, preview: bool = False) -> str:
    """The cloth backend to use: the request, else the scene's setting. "auto" picks NeDO for a preview (the app's
    live view in fast runs) of soft garments when it is installed and on a CUDA GPU, else ZOZO where it fits, else
    VBD. Film frames and caches (repeatable runs, bakes: ``preview`` False) never get NeDO."""
    backend = requested or scene.settings.cloth_backend
    if backend != "auto":
        return backend
    if preview and not scene.settings.repeatable and default_device(scene.settings.device).startswith("cuda"):
        from ..solvers import cloth_nedo

        if cloth_nedo.available()[0] and cloth_nedo.scene_refusal(scene) is None:
            return "nedo"
    from ..solvers.cloth_zozo import available

    if any(r["target"] == "cloth" and r.get("mode") == "field" for r in scene.coupling):
        return "vbd"  # gas and wind blowing on cloth: the VBD backend samples them (ZOZO does not yet)
    field_rules = [r for r in scene.coupling if r["source"] == "field"]
    if getattr(scene, "field_colliders", None) and (not field_rules or any(r["target"] == "cloth" for r in field_rules)):
        return "vbd"  # field parts as colliders (FS4): the VBD backend reads them (ZOZO does not yet)
    if any(r["source"] == "cloth" and r["target"] == "hair" and r.get("mode", "lagged") == "lagged"
           for r in scene.coupling):
        return "vbd"  # hair pushing back on cloth (a hood resting on the hair): ZOZO would keep it one way (#365)
    from ..coupling.forces import feels

    if any(f.cloth and feels(f, [*scene.garments, *scene.straps]) for f in getattr(scene, "forces", ())):
        return "vbd"  # wind from force objects (docs/FORCES.md), which ZOZO does not take
    sources = {r["source"] for r in scene.coupling if r["target"] == "cloth"}
    two_way = any(o.solver in sources and not isinstance(o, AnimatedBox) for o in scene.colliders())
    return "zozo" if available()[0] and not two_way else "vbd"


TINY_BOX = 0.01  # half extent [m] below which rigid boxes keep the full substep count


def _cloth_solver(backend: str, substeps: int):
    if backend == "zozo":
        from ..solvers.cloth_zozo import ZozoClothSolver

        return ZozoClothSolver(substeps=substeps)
    if backend == "unified":
        from ..solvers.cloth_unified import SUBSTEPS, UnifiedClothSolver

        return UnifiedClothSolver(substeps=min(substeps, SUBSTEPS))
    if backend == "nedo":  # VBD takes over inside it for whatever NeDO cannot solve
        from ..solvers.cloth_nedo import NedoClothSolver

        return NedoClothSolver(substeps=substeps)
    from ..solvers.cloth_vbd import ClothSolver

    return ClothSolver(substeps=substeps, backend=backend)


def _rigid_solver(scene, substeps: int):
    """The rigid solver the scene asks for. Without a Vulkan device for the sims, Newton takes the bodies."""
    engine = getattr(scene.settings, "rigid_engine", "newton")
    if engine not in ("slang", "newton"):
        raise ValueError(f"settings.rigid_engine must be 'slang' or 'newton', not {engine!r}")
    if engine == "slang":
        from ..simkit.device import sim_device

        try:
            sim_device()
        except Exception as exc:  # noqa: BLE001 - no usable GPU driver, whatever it says
            log.warning("no Vulkan device for the rigid solver (%s); Newton takes the bodies", str(exc))  # its text: a log that keeps the error keeps the whole old solver
        else:
            from ..solvers.rigid_slang import SlangRigidSolver

            return SlangRigidSolver(substeps=substeps)
    from ..solvers.rigid_newton import NewtonRigidSolver

    return NewtonRigidSolver(substeps=substeps)


class Simulation:
    def _build_auto_nedo(self, s, scene: Scene, substeps: int):
        """Build the NeDO cloth "auto" picked; if the scene turns out to need something NeDO lacks (a moving body
        for ZOZO, a collider NeDO cannot take), build what "auto" picks without NeDO instead (ZOZO or VBD)."""
        try:
            s.build(scene, self.device)
            if s.fallback is None:
                return s
        except (ValueError, TypeError, NotImplementedError):
            pass
        s.close()
        other = _cloth_solver(resolve_cloth_backend(scene, "auto", preview=False), substeps)
        other.build(scene, self.device)
        return other

    def _build_auto_unified(self, s, scene: Scene, substeps: int):
        """Build the unified cloth "auto" picked; if its build finds something it can't take yet (a collider kind,
        a body mesh), VBD takes the scene, as in files before format 20."""
        try:
            s.build(scene, self.device)
            return s
        except (ValueError, TypeError, NotImplementedError) as exc:
            s.close()
            self.cloth_plan.notes.append(f"unified solver could not build ({exc}); VBD took the cloth")
        other = _cloth_solver("vbd", substeps)
        other.build(scene, self.device)
        return other

    def __init__(
        self,
        scene: Scene,
        substeps: int = 48,
        sync_steps: int | None = None,
        rigid_substeps: int | None = 24,
        cloth_substeps: int = 48,
        cloth_backend: str | None = None,
        preview: bool = False,
    ):
        """``preview``: a live view while working (the app), where "auto" may pick the fast NeDO cloth backend;
        False for film frames, caches and tests (see ``resolve_cloth_backend``)."""
        from ..solvers.sph_fluid import SPHFluidSolver

        self.scene = scene
        if scene.garments or scene.straps:
            from ..cloth.groups import with_blades

            scene = with_blades(scene)
        self.device = default_device(scene.settings.device)
        solvers = {}
        auto_nedo = auto_unified = False
        if scene.animated_boxes:
            from ..solvers.animated import AnimatedSolver

            solvers["anim"] = AnimatedSolver()
        if scene.rigid_boxes or scene.breakables:
            # XPBD rigid bodies stay stable at half the fluid's substeps (gate results within 1 cm, see
            # docs/PERFORMANCE.md) and the rigid solver is most of a frame's kernel launches.
            rs = rigid_substeps or substeps
            if scene.rigid_boxes and min(min(b.half_extents) for b in scene.rigid_boxes) < TINY_BOX:
                # boxes under ~2 cm need the fluid's full step and handover rate, or lagged contact
                # forces can spin them up (found by the extreme-settings test)
                rs = max(rs, substeps)
            solvers["rigid"] = _rigid_solver(scene, rs)
        if scene.fluids:
            solvers["fluid"] = SPHFluidSolver(substeps=substeps)
        if scene.garments or scene.straps or scene.hardware:
            from ..cloth.groups import plan as cloth_plan

            cplan = cloth_plan(scene, cloth_backend, preview)
            if len(cplan.backends) > 1:  # contact groups on different solvers behind the one name "cloth"
                from ..solvers.cloth_groups import ClothGroups

                parts = {b: _cloth_solver(b, cloth_substeps) for b in cplan.backends}
                solvers["cloth"] = ClothGroups(cplan, parts)
            else:
                cloth_backend = cplan.backends[0]
                # "auto" chose NeDO: if the build shows it cannot run this scene after all, auto chooses again without it
                auto_nedo = cloth_backend == "nedo" and not any(g.pinned for g in cplan.groups)
                auto_unified = cloth_backend == "unified" and not any(g.pinned == "unified" for g in cplan.groups)
                solvers["cloth"] = _cloth_solver(cloth_backend, cloth_substeps)
            self.cloth_plan = cplan
        if getattr(scene, "characters", None):
            from ..solvers.character import CharacterSolver

            solvers["character"] = CharacterSolver()
        if getattr(scene, "metal_sheets", None):
            from ..solvers.metal_shell import MetalSheetSolver

            solvers["metal"] = MetalSheetSolver()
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
        for name, s in list(solvers.items()):
            if name == "cloth" and auto_nedo:
                solvers[name] = self._build_auto_nedo(s, scene, cloth_substeps)
            elif name == "cloth" and auto_unified:
                solvers[name] = self._build_auto_unified(s, scene, cloth_substeps)
            else:
                s.build(crack_dust.with_domain(scene) if name == "gas" else scene, self.device)
        rules = [CouplingRule.from_dict(r) for r in scene.coupling if r["source"] in solvers and r["target"] in solvers]
        if any(r.source == "character" and r.target == "cloth" for r in rules) and any(c.tier == "tissue" for c in scene.characters):
            cloth = solvers["cloth"]
            for part in getattr(cloth, "parts", {"": cloth}).values():
                if hasattr(part, "press_on"):  # the cloth presses into the simulated flesh, frame by frame
                    part.press_on(solvers["character"])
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
                r.source == "rigid" and r.target == "gas" for r in rules) and (gas_named or not getattr(solvers["gas"], "together", False)):
            # wood that can burn has to be seen by the fire (and stirs the smoke) unless the scene says otherwise
            # (where sims act on each other the gas's default rules below give it both ways)
            rules.append(CouplingRule.from_dict({"source": "rigid", "target": "gas", "mode": "one_way"}))
        if "gas" in solvers and "rigid" in solvers and crack_dust.wanted(scene):
            air: Any = solvers["gas"]
            air.set_dust(solvers["rigid"])
            if not any(r.source == "rigid" and r.target == "gas" for r in rules) and (
                    gas_named or not getattr(solvers["gas"], "together", False)):  # falling pieces stir their dust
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
            for dst in ("fluid", "gas", "cloth"):
                if dst in solvers and not (dst == "cloth" and type(solvers[dst]).__name__ == "ZozoClothSolver"):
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
        # Frame graphs replay a recorded frame in one launch. Repeatable CUDA runs read counts back to the
        # host after every atomic launch, which a graph cannot hold, so those step directly.
        graphs = not (self.device.startswith("cuda") and scene.settings.repeatable)
        self.scheduler = Scheduler(solvers, self.coupler, scene.settings.fps, sync_steps, graphs=graphs,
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
        dormant regions do instead of freezing (``{"gas": "proxy", "fluid": "catch_up"}``, core/activity.py). An
        empty list runs everything again. Ignored in repeatable runs; returns whether the views take effect."""
        return self.activity.set_views(view_projs, lookahead, always, policies)

    def close(self) -> None:
        """Release solver resources held outside Python (e.g. a ZOZO solver process)."""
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
        out = {"frame": self.frame, "time": self.time, "device": self.device, "frame_graph": self.scheduler.graphs,
               "activity": self.activity.stats()}
        for name, s in self.solvers.items():
            out[name] = s.stats()
        return out
