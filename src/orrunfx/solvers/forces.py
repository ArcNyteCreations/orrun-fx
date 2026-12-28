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

from ..coupling.forces import AIR_DENSITY, BOX_DRAG, FEELS, ForceField, _matrix, act_at, kick, things
from ..coupling.interfaces import BoxColliders, ForceBatch
from ..coupling.coupler import CouplingMode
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
        self.field = ForceField([f for f in scene.forces if f.on], scene.settings.fps, things(scene))
        self._first = 1.0 / 576.0  # s, the handover's length until one has gone by
        self._t = SimpleNamespace(riders=[], cols=None, solvers={}, rides={f.attach_to for f in scene.forces if f.on and f.attach_to})
        self.deaf: list[str] = []  # simulations of the scene that cannot feel a force meant for them
        self.reset()

    def meet(self, scene: Scene, solvers: dict, rules: list) -> None:
        """Give every simulation the forces (after all are built). ``rules``: the scene's coupling, for whose air the gas
        already gives."""
        self._t.solvers = {k: s for k, s in solvers.items() if k in ("rigid", "anim")}
        if "rigid" in solvers:
            self._rows = self._which_rows(scene, solvers["rigid"])
        gas = solvers.get("gas")
        if gas is not None and hasattr(gas, "simulated"):
            # who the gas's air pushes: lagged rules hand its drag back to their source, field rules its flow to their target
            fed = {r.source for r in rules if r.target == "gas" and r.mode is CouplingMode.LAGGED}
            fed |= {r.target for r in rules if r.source == "gas" and r.mode is CouplingMode.FIELD}
            bits = sum(FEELS[b] for n, b in (("rigid", "solids"), ("cloth", "cloth"), ("hair", "hair")) if n in fed)
            self.field.use_gas(gas, bits)
        water = solvers.get("liquid")
        if water is not None and hasattr(water, "c"):
            from ..coupling.forces_gpu import Water

            self.field.use_water(Water(water))
        for name, s in solvers.items():
            felt = any(getattr(f, SIMS[name]) for f in scene.forces if f.on) if name in SIMS else False
            if not felt:
                continue
            for part in getattr(s, "parts", {"": s}).values():
                if hasattr(part, "set_forces"):
                    part.set_forces(self.field)
                else:
                    self.deaf.append(f"{name}: {type(part).__name__}")
        if "metal" in solvers:
            self.deaf.append("metal")
        if self.deaf:
            log.warning("force objects are not felt by %s", ", ".join(self.deaf))
        self.advance_to(0.0)

    def _which_rows(self, scene: Scene, rigid) -> np.ndarray:
        """The row of weights of each body of the rigid solver."""
        yes = {o.name: self.field.row(o) for o in (*scene.rigid_boxes, *scene.breakables)}
        out = np.array([yes.get(n, 0) for n in rigid.names], np.int64)
        pieces = getattr(rigid, "breakables", None) or []
        n = max([len(out), *(b.first_body + len(b.fracture.pieces) for b in pieces)])
        out = np.concatenate([out, np.zeros(n - len(out), np.int64)])
        for b in pieces:
            out[b.first_body : b.first_body + len(b.fracture.pieces)] = yes[b.name]
        return out

    def _rows_now(self, n: int) -> np.ndarray:
        """The rows of all ``n`` bodies the rigid solver hands over. Past those it began with is its room for pieces of
        pieces (``Breakable.breaks``): each has the row of the breakable it came off, and what isn't used yet has none."""
        if n <= len(self._rows):
            return self._rows[:n]
        out = np.concatenate([self._rows, np.zeros(n - len(self._rows), np.int64)])
        rigid = self._t.solvers["rigid"]
        if getattr(rigid, "breaker", None) is not None:
            for b, k in rigid.breaker.owner.items():
                if b >= len(self._rows):
                    out[b] = self._rows[rigid.breakables[k].first_body]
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
        light bodies in a storm steady. Pushes, springs, drag and bends act on its mass."""
        who, n = FEELS["solids"], len(q)
        q, half, vel, mass = (np.asarray(a, float) for a in (q, half, vel, mass))
        R = np.array([_matrix(a) for a in q[:, 3:7]])
        arm = np.einsum("nij,nkj->nki", R, GAUSS[None] * half[:, None, :])  # (n, 8, 3), from the centre
        x = (q[:, None, :3] + arm).reshape(-1, 3)
        F, T = np.zeros((n, 3)), np.zeros((n, 3))
        safe = np.maximum(mass, 1e-12)
        sq = half**2
        inertia = safe / 3.0 * (sq.sum(1) - sq.max(1))  # the smallest
        rows = self._rows_now(n)
        eight = np.repeat(rows, 8)
        slipping = vel[:, None, :3] + np.cross(vel[:, None, 3:6], arm)
        if self.field.has_air(who):
            dry = self._dry(x, R, half)
            face = None
            for moves, turns, only in self._effects(who):
                u, w = self.field.wind(x, who, rows=eight, only=only)
                w = (w * dry).reshape(n, 8)
                slip = u.reshape(n, 8, 3) - slipping
                size = np.linalg.norm(slip, axis=2)
                along = np.abs(np.einsum("nji,nkj->nki", R, slip)) / np.maximum(size, 1e-12)[..., None]  # in the box's frame
                if face is None:
                    face = 4.0 * np.stack([half[:, 1] * half[:, 2], half[:, 0] * half[:, 2], half[:, 0] * half[:, 1]], 1)
                    face *= self._bare(q, R, half, face)
                k = 0.5 * AIR_DENSITY * BOX_DRAG / 8.0 * (along * face[:, None]).sum(2) * size * w  # N s/m at each point
                f = k[..., None] * slip
                if moves:
                    F += f.sum(1) / (1.0 + self._dt * k.sum(1) / safe)[:, None]
                if turns:
                    T += np.cross(arm, f).sum(1) / (1.0 + self._dt * (k * (arm**2).sum(2)).sum(1) / np.maximum(inertia, 1e-18))[:, None]
        if self.field.has_pull(who, rows):
            live = np.flatnonzero((self.field.weights(rows) != 0.0).any(1) & (mass > 0))
            dt, m = self._dt, mass[live, None]
            for moves, turns, only in self._effects(who):
                recs = self.field.recs if only is None else self.field.recs[self.field.recs[:, only] != 0.0]
                wt = self.field.weights(eight.reshape(n, 8)[live].ravel())
                a, c, s = act_at(recs, x.reshape(n, 8, 3)[live].reshape(-1, 3), slipping[live].reshape(-1, 3), who, wt)
                a, c, s = a.reshape(-1, 8, 3), c.reshape(-1, 8), s.reshape(-1, 8, 3)
                if moves:
                    v = vel[live, :3]
                    steady = self._steady(a.mean(1), q[live, :3], v, who, rows[live], recs)
                    F[live] += m * (kick(v, (steady, c.mean(1), s.mean(1)), dt) - v) / dt
                if turns:
                    part = (m / 8.0)[:, None]
                    slow = 1.0 / (1.0 + dt * c.mean(1))[:, None]
                    T[live] += slow * np.cross(arm[live], part * (a - c[..., None] * slipping[live])).sum(1)
        F[mass <= 0.0] = T[mass <= 0.0] = 0.0
        return F, T

    def _effects(self, who: int) -> list[tuple[bool, bool, int | None]]:
        """(push along, spin, column of the records that says which forces) of each sum there is to make: one, unless some
        force only moves bodies or only turns them."""
        r = self.field._mine(who)
        if (r[:, 46:48] != 0.0).all():
            return [(True, True, None)]
        return [(True, False, 46), (False, True, 47)]

    def _dry(self, x, R, half) -> np.ndarray:
        """Share of the wind that reaches each of the bodies' points: none under water, asked just outside the faces next
        to the point (there is no water inside a body)."""
        water = self.field._in.water
        if water is None or water.liquid.c is None:
            return np.ones(len(x))
        out = half[:, None, :] * (1.0 - np.abs(GAUSS)[None]) + water.liquid.c.dx
        steps = np.einsum("nij,nkj->nkij", R, np.sign(GAUSS)[None] * out)  # (n, 8, 3, axis)
        at = x.reshape(-1, 8, 3, 1) + steps
        return self.field.dry(np.moveaxis(at, 3, 2).reshape(-1, 3)).reshape(-1, 3).min(1)

    def _bare(self, q, R, half, face) -> np.ndarray:
        """Share of each body's faces (n, 3) the wind reaches: pieces still glued together are blown as the one solid they
        make, not each on faces that touch the next piece."""
        glue, n = getattr(self._t.solvers.get("rigid"), "glue", None), len(q)
        out = np.ones((n, 3))
        if glue is None:
            return out
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        a, b = (np.asarray(e.numpy() if hasattr(e, "numpy") else e, np.int64) for e in (glue.body_a, glue.body_b))
        ok = (a >= 0) & (b >= 0) & (a < n) & (b < n) & ~np.asarray(glue.broken_mask(), bool)
        _, group = connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(n, n)), directed=False)
        first = np.unique(group, return_index=True)[1]
        F = R[first][group]  # the frame of each group's first piece: they were cut from one solid, so they share it
        x = np.einsum("nji,nj->ni", F, q[:, :3])
        ext = np.einsum("nij,nj->ni", np.abs(np.einsum("nji,njk->nik", F, R)), half)
        lo, hi = np.full((len(first), 3), np.inf), np.full((len(first), 3), -np.inf)
        np.minimum.at(lo, group, x - ext)
        np.maximum.at(hi, group, x + ext)
        size = hi - lo
        whole = np.stack([size[:, 1] * size[:, 2], size[:, 0] * size[:, 2], size[:, 0] * size[:, 1]], 1)
        parts = np.zeros((len(first), 3))
        np.add.at(parts, group, face)
        many = np.bincount(group)[group] > 1
        out[many] = np.minimum(1.0, whole / np.maximum(parts, 1e-30))[group][many]
        return out

    def _steady(self, a, x, v, who, rows, recs) -> np.ndarray:
        """The pull ``a`` as it is at the end of the handover. Close to a pole it changes within millimetres, and one held
        still for a whole handover would overshoot the pole and gain speed on every pass; where it varies little over
        the way a body goes, this changes nothing."""
        h, dt = 0.002, self._dt
        steps = h * np.eye(3)
        wt = self.field.weights(rows)
        at = lambda y: act_at(recs, y, 0.0 * y, who, wt)[0]  # noqa: E731
        J = np.stack([(at(x + e) - at(x - e)) / (2 * h) for e in steps], 2)
        w, V = np.linalg.eigh(0.5 * (J + J.transpose(0, 2, 1)))
        w = np.minimum(w, 0.0)  # only directions that pull back: they are the ones that overshoot
        along = np.einsum("nji,nj->ni", V, a) + dt * w * np.einsum("nji,nj->ni", V, v)
        return np.einsum("nij,nj->ni", V, along / (1.0 - dt * dt * w))

    # -- reports -------------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        return {"forces": len(self.field.recs), "deaf": list(self.deaf)}


def wanted(scene: Scene, solvers) -> bool:
    """Whether any of the scene's simulations feels a force that is on (if none does, nothing about them changes: the
    rigid solver, for one, takes other steps when it is coupled to something)."""
    on = [f for f in getattr(scene, "forces", ()) if f.on]
    if any(getattr(f, sim) for f in on for name, sim in SIMS.items() if name in solvers) or "metal" in solvers:
        return bool(on)
    return "rigid" in solvers and _solids_feel(scene)


def _solids_feel(scene: Scene) -> bool:
    """Whether any force has a solid body to act on."""
    on = [f for f in scene.forces if f.on and f.solids]
    solid = (*scene.rigid_boxes, *scene.breakables)
    field = ForceField(on, scene.settings.fps, solid)
    return bool(len(on)) and any((field.weights(field.row(o)) != 0.0).any() for o in solid)


def default_rules(solvers: dict, scene: Scene) -> list[dict]:
    if "force" in solvers and "rigid" in solvers and _solids_feel(scene):
        return [{"source": "rigid", "target": "force", "mode": "lagged"}]
    return []
