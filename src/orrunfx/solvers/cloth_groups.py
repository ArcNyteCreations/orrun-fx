# SPDX-License-Identifier: GPL-3.0-or-later
"""Several cloth solvers behind the one name "cloth" (docs/plans/cloth-contact-groups.md).

A scene whose contact groups run on different solvers (a soft tunic on VBD, leather armour on ZOZO) builds one solver
per kind from a scene view holding only that kind's groups. This wrapper is what the scheduler, the coupler and the
viewers see: it steps the parts in plan order (heavier first), routes a name to the part that owns it and
joins what they all hold. One kind in use needs no wrapper: ``Simulation`` then builds the plain solver.
"""

from __future__ import annotations

import numpy as np

from ..cloth.groups import TIER, ClothPlan, restrict


class ClothGroups:
    name = "cloth"

    def __init__(self, plan: ClothPlan, parts: dict):
        self.plan = plan
        self.parts = parts  # backend -> solver, in solve order
        self.order = [b for b in plan.backends if b in parts]
        self.substeps = min(p.substeps for p in parts.values())
        self._owner: dict[str, object] = {}
        self.handover_applied: list[str] = []
        self.handover_skipped: list[str] = []

    # -- build -------------------------------------------------------------------------------------------------
    def build(self, scene, device: str) -> None:
        for b in self.order:
            part = self.parts[b]
            part.build(restrict(scene, self.plan.view(b)), device)
        for b in self.order:
            for n in self.plan.view(b)["garments"] | self.plan.view(b)["straps"] | self.plan.view(b)["hardware"]:
                self._owner[n] = self.parts[b]
        self._pair_handover()

    def _pair_handover(self) -> None:
        """First group solved first: its surface is a moving collider for the groups after it, when the solver
        taking it can (``set_cloth_collider``). A solver that cannot is listed in ``handover_skipped``."""
        by_name = {g.name: g for g in self.plan.groups}
        for first, then in self.plan.handover:
            a, b = by_name[first], by_name[then]
            tgt = self.parts.get(b.backend)
            label = f"{first} ({TIER[a.backend]}) -> {then} ({TIER[b.backend]})"
            (self.handover_applied if hasattr(tgt, "set_cloth_collider") else self.handover_skipped).append(label)

    def _each(self):
        return [self.parts[b] for b in self.order]

    def _of(self, name):
        return self._owner[name]

    # -- stepping ----------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        for s in self._each():
            self._give_colliders(s)
            s.step(dt)

    def _give_colliders(self, target) -> None:
        if not hasattr(target, "set_cloth_collider"):
            return
        mine = next(b for b, p in self.parts.items() if p is target)
        by_name = {g.name: g for g in self.plan.groups}
        for first, then in self.plan.handover:
            if by_name[then].backend == mine:
                src = self.parts[by_name[first].backend]
                pts, vel, tris, thick = src.surface()
                target.set_cloth_collider(first, pts, vel, tris)

    def end_frame(self, frame_dt: float) -> None:
        for s in self._each():
            if hasattr(s, "end_frame"):
                s.end_frame(frame_dt)

    def reset(self) -> None:
        for s in self._each():
            s.reset()

    def close(self) -> None:
        for s in self._each():
            if hasattr(s, "close"):
                s.close()

    def sewing(self) -> bool:
        return any(s.sewing() for s in self._each() if hasattr(s, "sewing"))

    def regions(self):
        out = []
        for s in self._each():
            if hasattr(s, "regions"):
                r = s.regions()
                out += list(r) if r is not None else []
        return out

    def set_relevance(self, levels, policy: str = "freeze") -> bool:
        return any([s.set_relevance(levels, policy) for s in self._each() if hasattr(s, "set_relevance")])

    # -- coupling (the Coupler checks these by class, so they are written out) ---------------------------------------
    def set_colliders(self, source: str, colliders) -> None:
        """Every part sees the colliders; a part that cannot take a kind of collider ignores it as it does alone."""
        for s in self._each():
            s.set_colliders(source, colliders)

    def reaction_forces(self, source: str):
        """What the parts push back on ``source``: the first that has anything (only two-way parts do)."""
        for s in self._each():
            batch = s.reaction_forces(source)
            if batch is not None:
                return batch
        return None

    # -- what the others read -----------------------------------------------------------------------------------
    def stats(self) -> dict:
        out = {}
        for s in self._each():
            for k, v in s.stats().items():
                out[k] = v if k not in out or not isinstance(v, (int, float)) else out[k] + v
        out.update({"groups": [{"name": g.name, "tier": g.tier, "reason": g.reason, "items": g.items}
                          for g in self.plan.groups],
               "handover": {"applied": self.handover_applied, "not_applied": self.handover_skipped},
               "notes": list(self.plan.notes)})
        out["solvers"] = {b: type(p).__name__ for b, p in self.parts.items()}
        return out

    def state_arrays(self) -> list:
        return [a for s in self._each() for a in s.state_arrays()]

    def nonfinite(self) -> int:
        return sum(int(s.nonfinite()) for s in self._each() if callable(getattr(s, "nonfinite", None)))

    def positions(self, name: str | None = None) -> np.ndarray:
        if name is None:
            return np.concatenate([np.asarray(s.positions()).reshape(-1, 3) for s in self._each()])
        return self._of(name).positions(name)

    def surface(self):
        parts = [s.surface() for s in self._each()]
        pts, vel, tri, thick = ([] for _ in range(4))
        base = 0
        for p, v, t, th in parts:
            pts.append(p), vel.append(v), tri.append(np.asarray(t) + base), thick.append(th)
            base += len(p)
        return np.concatenate(pts), np.concatenate(vel), np.concatenate(tri), np.concatenate(thick)

    def body_transforms(self) -> np.ndarray:
        arrs = [np.asarray(s.body_transforms()) for s in self._each()]
        return np.concatenate([a for a in arrs if a.size]) if any(a.size for a in arrs) else arrs[0]

    def hardware_names(self) -> list[str]:
        return [n for s in self._each() for n in s.hardware_names()]

    def attachment_error(self) -> float:
        return max(s.attachment_error() for s in self._each())

    def __getattr__(self, attr):
        """Anything else: calls with an item name go to its owner (``max_stretch(name)``, ``triangles(name)``,
        ``select(obj, ...)``); the rest go to every part (``set_colliders``, ``set_velocity_field``, ...), returning the
        first answer."""
        if attr.startswith("_") or attr in ("parts", "plan", "order"):
            raise AttributeError(attr)
        owners = [getattr(p, attr, None) for p in self.parts.values()]
        if not any(callable(o) for o in owners):
            if all(o is None for o in owners):
                raise AttributeError(attr)
            return next(o for o in owners if o is not None)

        def call(*args, **kw):
            if args and isinstance(args[0], str) and args[0] in self._owner:
                return getattr(self._owner[args[0]], attr)(*args, **kw)
            res = [getattr(self.parts[b], attr)(*args, **kw) for b in self.order if hasattr(self.parts[b], attr)]
            return res[0] if res else None

        return call
