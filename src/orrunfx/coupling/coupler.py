# SPDX-License-Identifier: GPL-3.0-or-later
"""Moves colliders and forces between solvers at sync points."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

import numpy as np
import warp as wp

from .interfaces import ColliderConsumer, ColliderProvider, ForceBatch, ForceEmitter, ForceReceiver

log = logging.getLogger(__name__)


@wp.kernel
def _add_batch(f: wp.array[wp.vec3], t: wp.array[wp.vec3], out_f: wp.array[wp.vec3], out_t: wp.array[wp.vec3]):
    i = wp.tid()
    out_f[i] = out_f[i] + f[i]
    out_t[i] = out_t[i] + t[i]


def sum_batches(batches: list[ForceBatch], out: ForceBatch | None = None) -> ForceBatch:
    """Add reaction forces from several solvers acting on the same bodies.

    Pass ``out`` (buffers of the right size) to write into it instead of allocating. A solver that knows only the
    first bodies (cloth: not the pieces of pieces that broke again) gives a shorter batch; the rest get nothing from it.
    """
    batches = sorted(batches, key=lambda b: -b.force.shape[0])
    first = batches[0]
    if out is None:
        out = ForceBatch(wp.clone(first.force), wp.clone(first.torque))
    else:
        wp.copy(out.force, first.force)
        wp.copy(out.torque, first.torque)
    for b in batches[1:]:
        wp.launch(_add_batch, b.force.shape[0], [b.force, b.torque, out.force, out.torque], device=out.force.device)
    heavy = [b.added_mass.numpy() for b in batches if b.added_mass is not None]
    if heavy:  # the inertia a body gets from all of them (water, a sheet it holds)
        total = np.zeros(out.force.shape[0], np.float32)
        for m in heavy:
            total[: len(m)] += m
        if out.added_mass is None:
            out.added_mass = wp.zeros(len(total), dtype=float, device=out.force.device)
        out.added_mass.assign(total)
    else:
        out.added_mass = None
    return out


class CouplingMode(str, Enum):
    ONE_WAY = "one_way"  # source pushes target; target does not push back
    LAGGED = "lagged"  # two-way; source feels target's reaction one sync step late
    STRONG = "strong"  # two-way, iterated to balance; interface only in phase 1
    MIXTURE = "mixture"  # two-way through the target's grid: the source's material shares its cells (sand in water)
    FIELD = "field"  # source's velocity field (gas, wind) blows on the target (cloth, particles)


@dataclass(frozen=True)
class CouplingRule:
    source: str  # solver providing colliders (e.g. "rigid")
    target: str  # solver receiving them (e.g. "liquid")
    mode: CouplingMode = CouplingMode.LAGGED

    @classmethod
    def from_dict(cls, d: dict) -> CouplingRule:
        return cls(d["source"], d["target"], CouplingMode(d.get("mode", "lagged")))


def _surface_rule(r: CouplingRule, src, dst) -> bool:
    """A cloth-like source handing its mesh surface to a target that keeps clear of it (hair under a hood):
    one_way, or lagged when the target's pushes go back to the cloth as forces."""
    return r.mode in (CouplingMode.ONE_WAY, CouplingMode.LAGGED) and hasattr(src, "surface") and hasattr(dst, "set_surface")


def _skin_rule(src, dst) -> bool:
    """Characters whose skin the cloth meets within the frame (coupling/body.py), pushed back when the rule is lagged."""
    return hasattr(src, "press_skins") and bool(getattr(dst, "live_skins", None))


def _total(vectors) -> float:
    """The sum of the vectors' lengths."""
    return 0.0 if vectors is None else float(np.linalg.norm(np.asarray(vectors, np.float64).reshape(-1, 3), axis=1).sum())


class Coupler:
    def __init__(self, solvers: dict, rules: list[CouplingRule]):
        self.solvers = solvers
        self.rules = list(rules)
        self.time = 0.0  # s, where the handover stands (the scheduler sets it)
        self._sums: dict[str, ForceBatch] = {}  # per-source sum buffers, reused every sync step
        # rule -> what cloth and its partner gave each other last (sim_scene.report; not a type checkpoints walk into)
        self.last = SimpleNamespace(given={})
        self._one_way: set[CouplingRule] = set()  # two-way surface rules the source could not take forces for
        for r in self.rules:
            if r.mode is CouplingMode.STRONG:
                raise NotImplementedError("strong two-way coupling is planned for a later phase")
            src, dst = self._get(r.source), self._get(r.target)
            if r.mode is CouplingMode.MIXTURE:
                if not (hasattr(dst, "set_mixture") and hasattr(src, "takes_mixture")):
                    raise TypeError(f"{r.source} -> {r.target}: solvers do not share a grid")
                dst.set_mixture(r.source, src)
                continue
            if r.mode is CouplingMode.FIELD:
                gas = hasattr(src, "velocity_field") and hasattr(dst, "set_velocity_field")
                liquid = hasattr(src, "liquid_field") and hasattr(dst, "set_liquid_field")
                if not (gas or liquid):
                    raise TypeError(f"{r.source} -> {r.target}: no velocity field to share")
                continue
            if _skin_rule(src, dst):
                for flesh in src.press_skins():
                    if flesh.name in dst.live_skins:
                        dst.set_body_surface(flesh.body_surface())
                continue
            if _surface_rule(r, src, dst):
                continue  # a mesh surface (cloth garments) the target keeps clear of (hair under a hood)
            if not isinstance(src, ColliderProvider) or not isinstance(dst, ColliderConsumer):
                raise TypeError(f"{r.source} -> {r.target}: solvers do not support collider exchange")
            if r.mode is CouplingMode.LAGGED and not (
                isinstance(dst, ForceEmitter) and isinstance(src, ForceReceiver)
            ):
                raise TypeError(f"{r.source} <-> {r.target}: solvers do not support force exchange")

    def _push_back(self, r: CouplingRule, src, dst) -> None:
        """A surface rule made two-way: what the target pressed on the surface goes back to the source as forces
        on its points, felt from the next sync step on. A source that cannot take them (ZOZO cloth) keeps the
        rule one way, with a warning once."""
        if r in self._one_way:
            return
        if hasattr(dst, "surface_flow") and hasattr(src, "set_surface_flow"):
            # water: the cloth's drag impulse goes in as a force, then the flow at the cloth comes back, which the
            # cloth follows through an implicit drag in its own solve (solvers/liquid.py set_surface)
            if hasattr(src, "surface_impulses") and hasattr(dst, "set_surface_impulses"):
                j = src.surface_impulses(r.target)
                self.last.given[r] = {"impulse": _total(j)}
                dst.set_surface_impulses(r.source, j)
            src.set_surface_flow(r.target, dst.surface_flow(r.source))
            return
        if not hasattr(dst, "surface_forces") or not hasattr(src, "set_surface_forces"):
            return
        forces = dst.surface_forces(r.source)
        self.last.given[r] = {"force": _total(forces)}
        try:
            src.set_surface_forces(r.target, forces)
        except NotImplementedError as e:
            self._one_way.add(r)
            log.warning("%s <-> %s stays one way: %s", r.source, r.target, e)

    def _get(self, name: str):
        try:
            return self.solvers[name]
        except KeyError:
            raise KeyError(f"coupling names unknown solver {name!r}") from None

    def push_colliders(self) -> None:
        """Before the substeps: each target gets the latest colliders of its sources."""
        for r in self.rules:
            if r.mode is CouplingMode.MIXTURE:
                continue  # the target reads the source's particles itself when it steps
            if r.mode is CouplingMode.FIELD:
                src, dst = self.solvers[r.source], self.solvers[r.target]
                if hasattr(src, "liquid_field") and hasattr(dst, "set_liquid_field"):
                    liquid = src.liquid_field()  # water the target gets wet in (hair)
                    if liquid is not None:
                        dst.set_liquid_field(r.source, liquid)
                    continue
                # a solver on the sims' own device samples the gas where it is; the others get it as Warp arrays
                field = src if getattr(dst, "samples_gas", False) else src.velocity_field()
                if field is not None:
                    dst.set_velocity_field(r.source, field)
                if hasattr(dst, "air_impulses") and hasattr(src, "set_air_impulses"):
                    got = dst.air_impulses(r.source)  # cloth pushing the air back (two-way, lagged one step)
                    if got is not None:
                        self.last.given[r] = {"impulse": _total(got[1])}
                        src.set_air_impulses(r.target, *got)
                continue
            src, dst = self.solvers[r.source], self.solvers[r.target]
            if _surface_rule(r, src, dst):
                dst.set_surface(r.source, src.surface())
                if (r.mode is CouplingMode.LAGGED and r not in self._one_way and hasattr(dst, "volume_hulls")
                        and hasattr(src, "set_volume_collider")):
                    # two way: the cloth also rests on the hair's volume (a hood on hair, not between guides)
                    for name, (pts, vel) in dst.volume_hulls().items():
                        src.set_volume_collider(r.target, name, pts, vel)
                continue
            if _skin_rule(src, dst):
                for flesh in src.pressed.values():
                    if flesh.name in dst.live_skins:
                        dst.set_body_surface(flesh.body_surface(max(self.time - flesh.time, 0.0)))
                continue
            cols = self.solvers[r.source].colliders()
            if cols is not None:
                self.solvers[r.target].set_colliders(r.source, cols)

    def pull_forces(self) -> None:
        """After the substeps: two-way sources receive the reactions, applied next sync step.

        A source coupled two-way to several solvers (a crate in water and under
        cloth) receives the sum of their reactions.
        """
        per_source: dict[str, list] = {}
        for r in self.rules:
            if r.mode is CouplingMode.MIXTURE:
                continue
            src, dst = self.solvers[r.source], self.solvers[r.target]
            if _skin_rule(src, dst):
                if r.mode is CouplingMode.LAGGED:
                    for flesh in src.pressed.values():
                        if flesh.name in dst.live_skins:
                            flesh.apply_contact(dst.body_contact(flesh.name))
                continue
            if r.mode is CouplingMode.LAGGED and _surface_rule(r, src, dst):
                self._push_back(r, src, dst)
                continue
            if r.mode is CouplingMode.LAGGED:
                batch = self.solvers[r.target].reaction_forces(r.source)
                if batch is not None:
                    per_source.setdefault(r.source, []).append(batch)
        for source, batches in per_source.items():
            if len(batches) == 1:
                self.solvers[source].apply_forces(batches[0])
                continue
            out = self._sums.get(source)
            first = max(batches, key=lambda b: b.force.shape[0])
            if out is None or out.force.shape != first.force.shape:
                out = self._sums[source] = ForceBatch(wp.empty_like(first.force), wp.empty_like(first.torque))
            self.solvers[source].apply_forces(sum_batches(batches, out))
