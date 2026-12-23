# SPDX-License-Identifier: GPL-3.0-or-later
"""The Sim Scene: which sims act on each other and how often they hand over (docs/COUPLING_SIMS.md). Without one,
every pair is on and the handover rate is automatic; a Sim Scene node writes ``Scene.sim_scene``."""

from __future__ import annotations

import numpy as np

SOLID = ("rigid", "anim", "field", "character")
WATER = ("liquid", "fluid")
# pair -> the solvers on its two sides
PAIRS = {
    "sand_water": (("mpm",), WATER),
    "sand_air": (("mpm",), ("gas",)),
    "water_air": (WATER, ("gas",)),
    "solids_water": (SOLID, WATER),
    "solids_sand": (SOLID, ("mpm",)),
    "solids_air": (SOLID, ("gas",)),
    "cloth_water": (("cloth",), WATER),
    "cloth_sand": (("cloth",), ("mpm",)),
    "cloth_air": (("cloth",), ("gas",)),
    "hair_water": (("hair",), WATER),
    "hair_air": (("hair",), ("gas",)),
    "hair_cloth": (("hair",), ("cloth",)),
}
MAX_HANDOVERS = 240


def pair_of(source: str, target: str) -> str | None:
    """The pair a coupling rule belongs to, whichever way it points."""
    return next((k for k, (a, b) in PAIRS.items() if (source in a and target in b) or (source in b and target in a)), None)


def allowed(scene, rules: list) -> list:
    """``rules`` less those of pairs the scene switches off."""
    off = set((getattr(scene, "sim_scene", None) or {}).get("off", ()))
    return [r for r in rules if pair_of(r.source, r.target) not in off] if off else rules


def present(scene) -> set[str]:
    """The solvers a scene's objects need."""
    has = {"mpm": scene.mpm_bodies, "liquid": scene.liquid_bodies, "fluid": scene.fluids, "gas": scene.gas_domains,
           "rigid": scene.rigid_boxes or scene.breakables, "anim": scene.animated_boxes, "field": scene.field_colliders,
           "character": scene.characters, "cloth": scene.garments or scene.straps or scene.hardware, "hair": scene.hair}
    return {k for k, v in has.items() if v}


def pairs_in(scene) -> dict[str, bool]:
    """The pairs with something of the scene on both sides, and whether each is on. Reads the scene only, so it can
    be asked before anything is simulated."""
    here = present(scene)
    off = set((getattr(scene, "sim_scene", None) or {}).get("off", ()))
    if not getattr(scene.settings, "sims_together", False):  # an older file: what met only through these passed by
        off |= {"sand_water", "sand_air", "water_air", "solids_air", "cloth_air", "hair_water", "hair_air", "hair_cloth"}
    return {k: k not in off for k, (a, b) in PAIRS.items() if here & set(a) and here & set(b)}


def handovers(scene) -> int:
    """The fewest handovers a frame the scene asks for (0: automatic)."""
    n = int((getattr(scene, "sim_scene", None) or {}).get("handovers", 0))
    return min(max(n, 0), MAX_HANDOVERS)


def _size(batch) -> float:
    f = np.asarray(batch.force.numpy(), np.float64).reshape(-1, 3)
    return float(np.sqrt((f**2).sum(1)).sum())


def exchange(coupler, rule) -> dict:
    """What a rule's two solvers gave each other last (read from the device: for reports, not every step)."""
    src, dst = coupler.solvers[rule.source], coupler.solvers[rule.target]
    if rule.mode.value == "mixture":
        return dst.mixture_exchange(rule.source) if hasattr(dst, "mixture_exchange") else {}
    if rule in coupler.last.given:
        return dict(coupler.last.given[rule])
    if rule.mode.value == "lagged" and hasattr(dst, "reaction_forces") and hasattr(src, "apply_forces"):
        batch = dst.reaction_forces(rule.source)
        return {} if batch is None else {"force": _size(batch)}
    return {}


def report(sim) -> dict:
    """Who acts on whom in a built simulation: handovers a frame, and per rule its pair, whether it goes both ways
    and the size of the last exchange (``force`` in N, ``impulse`` in N s, ``walls`` in gas voxels)."""
    sch = sim.scheduler
    pairs = [{"source": r.source, "target": r.target, "pair": pair_of(r.source, r.target), "mode": r.mode.value,
              "two_way": r.mode.value in ("lagged", "mixture", "strong"), "last": exchange(sim.coupler, r)}
             for r in sim.coupler.rules]
    return {"handovers": sch.sync_steps * sch.frame_splits(), "pairs": pairs}
