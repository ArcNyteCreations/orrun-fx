# SPDX-License-Identifier: GPL-3.0-or-later
"""The Force Solver: moves the scene's force objects (docs/FORCES.md) through the shot and gives rigid bodies their push.

Every other simulation reads the shared ``ForceField`` in its own step (``set_forces``), where it can treat the air's
drag as its own. Rigid bodies meet it through the Coupler instead (rule rigid -> force, lagged), so whichever rigid solver a
scene has feels it: it hands over its bodies as for any other solver and gets forces and torques back.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from ..coupling.forces import AIR_DENSITY, BOX_DRAG, FEELS, ForceField, _matrix, is_iron, pulled
from ..coupling.interfaces import BoxColliders, ForceBatch
from ..scene.scene import Scene

log = logging.getLogger(__name__)
# the eight points of a box its forces are taken at (two Gauss points an axis: exact for forces that vary as a cubic)
GAUSS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3.0)
# solver -> the switch it goes by
SIMS = {"cloth": "cloth", "hair": "hair", "mpm": "sand", "liquid": "water", "gas": "smoke"}


class ForceSolver:
    substeps = 0  # driven by time, not stepped

    def __init__(self, name: str = "force"):
        self.name = name

    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        self.field = ForceField([f for f in scene.forces if f.on], scene.settings.fps)
        self._first = 1.0 / 576.0  # s, the handover's length until one has gone by
        self._t = SimpleNamespace(riders=[], cols=None, solvers={}, rides={f.attach_to for f in scene.forces if f.on and f.attach_to})
        self.deaf: list[str] = []  # simulations of the scene that cannot feel a force meant for them
        self.reset()

    def meet(self, scene: Scene, solvers: dict, rules: list) -> None:
        """Give every simulation the forces (after all are built). ``rules``: the scene's coupling, for whose air the gas
        already gives."""
        self._t.solvers = {k: s for k, s in solvers.items() if k in ("rigid", "anim")}
        if "rigid" in solvers:
            self._iron = self._which_iron(scene, solvers["rigid"])
        gas = solvers.get("gas")
        if gas is not None and hasattr(gas, "simulated"):
            fed = {r.source if r.target == "gas" else r.target for r in rules if "gas" in (r.source, r.target)}
            bits = sum(FEELS[b] for n, b in (("rigid", "solids"), ("cloth", "cloth"), ("hair", "hair")) if n in fed)
            self.field.use_gas(gas, bits)
        for name, s in solvers.items():
            felt = any(getattr(f, SIMS[name]) for f in scene.forces if f.on) if name in SIMS else False
            if not felt:
                continue
            for part in getattr(s, "parts", {"": s}).values():
                if hasattr(part, "set_forces"):
                    part.set_forces(self.field)
                else:
                    self.deaf.append(f"{name}: {type(part).__name__}")
        for name in ("fluid", "metal"):
            if name in solvers:
                self.deaf.append(name)
        if self.deaf:
            log.warning("force objects are not felt by %s", ", ".join(self.deaf))
        self.advance_to(0.0)

    @staticmethod
    def _which_iron(scene: Scene, rigid) -> np.ndarray:
        """1 for each body of the rigid solver a magnet pulls."""
        named = pulled(scene.forces)
        objs = {o.name: o for o in (*scene.rigid_boxes, *scene.breakables)}
        yes = {n for n, o in objs.items() if n in named or is_iron(o)}
        out = np.array([n in yes for n in rigid.names], float)
        pieces = getattr(rigid, "breakables", None) or []
        n = max([len(out), *(b.first_body + len(b.fracture.pieces) for b in pieces)])
        out = np.concatenate([out, np.zeros(n - len(out))])
        for b in pieces:
            out[b.first_body : b.first_body + len(b.fracture.pieces)] = b.name in yes
        return out

    # -- clock ---------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.time, self._dt = 0.0, self._first
        self.field.advance(0.0)

    def advance_to(self, t: float) -> None:
        if t > self.time:
            self._dt = t - self.time
        self.time = float(t)
        self.field.advance(self.time, self._where())

    def _where(self) -> dict:
        """Position and rotation of the boxes a force rides on."""
        out: dict = {}
        if not self._t.rides:
            return out
        for name, s in self._t.solvers.items():
            names = s.names if name == "rigid" else [b.name for b in s.boxes]
            if self._t.rides & set(names):
                q = s.body_transforms()
                out |= {n: (q[i, :3], q[i, 3:7]) for i, n in enumerate(names) if n in self._t.rides}
        return out

    def step(self, dt: float) -> None:
        self.advance_to(self.time + dt)

    def graph_safe(self) -> bool:
        return False

    # -- rigid bodies (Coupler) ----------------------------------------------------------------------------------------
    def set_colliders(self, source: str, colliders) -> None:
        self._t.cols = colliders if isinstance(colliders, BoxColliders) else None

    def reaction_forces(self, source: str) -> ForceBatch | None:
        import warp as wp

        c = self._t.cols
        if c is None or not c.count or c.mass is None:
            return None
        f, t = self.on_bodies(c.transform.numpy(), c.half_extents.numpy(), c.velocity.numpy(), c.mass.numpy())
        return ForceBatch(wp.array(f.astype(np.float32), dtype=wp.vec3, device=self.device),
                          wp.array(t.astype(np.float32), dtype=wp.vec3, device=self.device))

    def on_bodies(self, q, half, vel, mass) -> tuple[np.ndarray, np.ndarray]:
        """Force and torque on boxes: the wind's drag on their faces, and what magnets pull. Each is taken at eight
        points, so uneven air or a near pole turns a body; the drag is that at the end of the handover, which keeps
        light bodies in a storm steady."""
        who, n = FEELS["solids"], len(q)
        q, half, vel, mass = (np.asarray(a, float) for a in (q, half, vel, mass))
        R = np.array([_matrix(a) for a in q[:, 3:7]])
        arm = np.einsum("nij,nkj->nki", R, GAUSS[None] * half[:, None, :])  # (n, 8, 3), from the centre
        x = (q[:, None, :3] + arm).reshape(-1, 3)
        F, T = np.zeros((n, 3)), np.zeros((n, 3))
        safe = np.maximum(mass, 1e-12)
        if self.field.has_air(who):
            u, w, _ = self.field.air(x, who)
            w = np.where(self.field.outside_gas(x, who), w, 0.0).reshape(n, 8)
            slip = u.reshape(n, 8, 3) - (vel[:, None, :3] + np.cross(vel[:, None, 3:6], arm))
            size = np.linalg.norm(slip, axis=2)
            along = np.abs(np.einsum("nji,nkj->nki", R, slip)) / np.maximum(size, 1e-12)[..., None]  # in the box's frame
            face = 4.0 * np.stack([half[:, 1] * half[:, 2], half[:, 0] * half[:, 2], half[:, 0] * half[:, 1]], 1)
            k = 0.5 * AIR_DENSITY * BOX_DRAG / 8.0 * (along * face[:, None]).sum(2) * size * w  # N s/m at each point
            f = k[..., None] * slip
            sq = half**2
            inertia = safe / 3.0 * (sq.sum(1) - sq.max(1))  # the smallest
            F += f.sum(1) / (1.0 + self._dt * k.sum(1) / safe)[:, None]
            T += np.cross(arm, f).sum(1) / (1.0 + self._dt * (k * (arm**2).sum(2)).sum(1) / np.maximum(inertia, 1e-18))[:, None]
        if self.field.has_pull(who) and self._iron[:n].any():
            f = (self._iron[:n] * mass / 8.0)[:, None, None] * self.field.pull(x, who).reshape(n, 8, 3)
            iron = np.flatnonzero((self._iron[:n] > 0) & (mass > 0))
            total = f.sum(1)
            total[iron] = mass[iron, None] * self._steady(total[iron] / mass[iron, None], q[iron, :3], vel[iron, :3], who)
            F += total
            T += np.cross(arm, f).sum(1)
        F[mass <= 0.0] = T[mass <= 0.0] = 0.0
        return F, T

    def _steady(self, a, x, v, who) -> np.ndarray:
        """The pull ``a`` as it is at the end of the handover. Close to a pole it changes within millimetres, and one held
        still for a whole handover would overshoot the pole and gain speed on every pass; where it varies little over
        the way a body goes, this changes nothing."""
        h, dt = 0.002, self._dt
        steps = h * np.eye(3)
        J = np.stack([(self.field.pull(x + e, who) - self.field.pull(x - e, who)) / (2 * h) for e in steps], 2)
        w, V = np.linalg.eigh(0.5 * (J + J.transpose(0, 2, 1)))
        w = np.minimum(w, 0.0)  # only directions that pull back: they are the ones that overshoot
        along = np.einsum("nji,nj->ni", V, a) + dt * w * np.einsum("nji,nj->ni", V, v)
        return np.einsum("nij,nj->ni", V, along / (1.0 - dt * dt * w))

    # -- reports -------------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        return {"forces": len(self.field.recs), "deaf": list(self.deaf)}


def wanted(scene: Scene) -> bool:
    """Whether the scene has a force that is on (with none, nothing about its simulations changes)."""
    return any(f.on for f in getattr(scene, "forces", ()))


def default_rules(solvers: dict, scene: Scene) -> list[dict]:
    if "force" in solvers and "rigid" in solvers and any(f.on and f.solids for f in scene.forces):
        return [{"source": "rigid", "target": "force", "mode": "lagged"}]
    return []
