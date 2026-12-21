# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth through the unified Slang solver (docs/plans/unified-solid-solver.md).

``UnifiedClothSolver`` builds the scene exactly as the VBD backend does (``ClothSolver.build``: patterns sewn,
straps, attachments, materials, colliders, all as a Newton model on the CPU), reads that model as plain arrays
(``solid.model.from_newton``) and steps it with ``solid.core.SolidCore`` on the sims' Vulkan device: a whole-sheet
projected Newton step per substep, so stiff leather holds its real bending rigidity. Positions and velocities
are written back into the Newton state after each step, so everything that reads a cloth solver (the cache,
surfaces, attachments, gates) reads this one unchanged.

What it does not take yet is listed by ``scene_refusal``; the contact-group selector keeps such groups on VBD.
"""

from __future__ import annotations

import numpy as np

from ..scene.scene import Scene
from .cloth_vbd import ClothSolver

SUBSTEPS = 24
_SAMPLE = None


def _gas_sampler():
    """A Warp kernel that samples a gas field's air velocity at points (the field lives on the gas solver's device)."""
    global _SAMPLE
    if _SAMPLE is None:
        import warp as wp

        from ..gas.grid import GridView
        from ..gas.grid import velocity as gas_velocity

        @wp.kernel
        def k_sample(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                     p: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            out[i] = gas_velocity(g, u, v, w, p[i])

        _SAMPLE = k_sample
    return _SAMPLE


_AVAILABLE: tuple[bool, str] | None = None


def available() -> tuple[bool, str]:
    """Whether the sims' Vulkan device opens here (the solver's only need), and why not."""
    global _AVAILABLE
    if _AVAILABLE is None:
        try:
            from ..simkit import device as simdev

            simdev.sim_device()
            _AVAILABLE = (True, "")
        except Exception as exc:  # noqa: BLE001 - no Vulkan device, driver or SlangPy: say why
            _AVAILABLE = (False, f"no Vulkan device for the sims ({exc})")
    return _AVAILABLE


def scene_refusal(scene: Scene, solver: str = "cloth") -> str | None:
    """Why this solver can't run the scene's cloth (None = it can)."""
    for h in scene.hardware:
        if h.solver == solver:
            return f"hardware {h.name!r} (rigid pieces on cloth come with the unified rigid bodies)"
    for a in scene.attachments:
        if a.target not in ("world",) and not any(m.name == a.target for m in scene.mesh_colliders):
            return f"attachment of {a.object} to {a.target!r} (attachments to moving bodies need the rigid bodies)"
        if a.path is not None or a.release is not None:
            return f"timed attachment on {a.object} (drags and releases come later)"
        if a.stiffness is not None:
            return f"springy attachment on {a.object} (comes later)"
    for h in scene.hair:
        if getattr(h, "cloth_rests_on_hair", False) and any(
                r["source"] == solver and r["target"] == h.solver for r in scene.coupling):
            return f"cloth resting on hair {h.name!r} (comes later)"
    return None


class UnifiedClothSolver(ClothSolver):
    """The cloth solver interface (SolverAdapter) over solid.core.SolidCore."""

    def __init__(self, name: str = "cloth", substeps: int = SUBSTEPS, newton_steps: int = 2, cg_iterations: int = 60,
                 self_contact: bool = True, air_drag: float = 1.0):
        super().__init__(name, substeps=substeps, iterations=1, backend="vbd", self_contact=False, air_drag=air_drag)
        self.backend = "unified"
        self.newton_steps = newton_steps
        self.cg_iterations = cg_iterations
        self.unified_self_contact = self_contact
        self.core = None

    def build(self, scene: Scene, device: str) -> None:
        why = scene_refusal(scene, self.name)
        if why is not None:
            raise ValueError(f"the unified cloth solver can't take this scene yet: {why}")
        super().build(scene, "cpu")  # the Newton model is only read: it lives on the host
        from ..solid.core import SolidCore
        from ..solid.model import from_newton

        m, cols = from_newton(self.model)
        if cols["skipped"]:
            raise ValueError(f"the unified cloth solver can't take colliders of type {sorted(set(cols['skipped']))} yet")
        m.self_contact = bool(self.unified_self_contact)
        m.mu = float(self.friction)
        m.gravity = tuple(self.gravity)
        # air drag: Newton's per-face drag lumped to the vertices (each gets a third of its triangles' area)
        drag = np.zeros(m.n, np.float32)
        if len(m.tri):
            np.add.at(drag, m.tri.ravel(), np.repeat(m.tri_p[:, 4] / 3.0, 3))
        m.drag = drag * float(self.air_drag)
        self._shape_ids = list(cols["shape_ids"])
        mirror_bodies = {b for ids in self.mirror_ids.values() for b in ids}
        sb = self.model.shape_body.numpy() if self.model.shape_count else np.zeros(0, np.int32)
        self._shape_body = np.array([sb[i] for i in self._shape_ids], np.int64)
        self._mirror_shape = [k for k, b in enumerate(self._shape_body) if b in mirror_bodies]
        for k in self._mirror_shape:  # two way: their reactions go back to the rigid solver
            m.shapes[k, 18] = float(k)
        self.core = SolidCore(m)
        self.core.mode = "newton"
        self.core.newton_steps = self.newton_steps
        self.core.cg_iterations = self.cg_iterations
        self._static_mesh = (cols["mesh_points"], cols["mesh_tris"])
        self._bodies: dict[str, tuple] = {}  # name -> (first point in the collider mesh, count, triangles)
        self._body_dt: dict[str, float] = {}
        self._imp_acc = None
        self._push_mesh(rebuild=True)
        self._spring_seen = None

    # -- bodies under the cloth (coupling/body.py) -----------------------------------------------------------------
    def _push_mesh(self, rebuild: bool, surf=None) -> None:
        pts0, tri0 = self._static_mesh
        parts_x = [] if pts0 is None else [pts0]
        parts_v = [] if pts0 is None else [np.zeros_like(pts0)]
        parts_t = [] if tri0 is None else [tri0]
        for start, _cnt, tris, x, v in self._bodies.values():
            parts_x.append(x)
            parts_v.append(v)
            parts_t.append(tris + start)
        if not parts_x:
            return
        x, v, t = np.concatenate(parts_x), np.concatenate(parts_v), np.concatenate(parts_t)
        self.core.set_collider_mesh(x, t if rebuild else None, v)

    def set_body_surface(self, surf) -> None:
        """A body under the cloth (coupling.body.BodySurface): its skin as it is now (it may change shape every
        call). The first call for a name adds it."""
        x = np.ascontiguousarray(surf.x, np.float32).reshape(-1, 3)
        v = np.ascontiguousarray(surf.v, np.float32).reshape(-1, 3)
        new = surf.name not in self._bodies
        if new:
            pts0 = self._static_mesh[0]
            start = (0 if pts0 is None else len(pts0)) + sum(b[1] for b in self._bodies.values())
            from ..solid.model import outward

            tris = outward(x, np.asarray(surf.triangles, np.int64).reshape(-1, 3)).astype(np.int32)
            self._bodies[surf.name] = (start, len(x), tris, x, v)
            self._imp_acc = None  # the collider mesh grows: impulses start again
        else:
            start, cnt, tris, _, _ = self._bodies[surf.name]
            if len(x) != cnt:
                raise ValueError(f"body {surf.name!r}: the skin's point count changed ({cnt} -> {len(x)})")
            self._bodies[surf.name] = (start, cnt, tris, x, v)
        self._push_mesh(rebuild=new)

    def body_contact(self, name: str):
        """What the cloth pressed on body ``name`` since the last call (coupling.body.BodyContact)."""
        from ..coupling.body import contact_from_impulses

        start, cnt, tris, x, _ = self._bodies[name]
        got = self.core.body_impulses()
        if self._imp_acc is None or len(self._imp_acc) != len(got):
            self._imp_acc = np.zeros_like(got)
        self._imp_acc += got
        imp = self._imp_acc[start:start + cnt].copy()
        self._imp_acc[start:start + cnt] = 0.0
        dt, self._body_dt[name] = self._body_dt.get(name, 0.0), 0.0
        return contact_from_impulses(name, imp, dt, x, tris)

    def snapshot(self):
        return (self.core.positions(), self.core.velocities(), self.core.read("vprev"), self.time, self._tau)

    def restore(self, snap) -> None:
        x, v, vp, self.time, self._tau = snap
        self.core.write_state(x, v)
        self.core.b["vprev"].copy_from_numpy(np.ascontiguousarray(vp, np.float32).ravel())
        self.core._fresh = False
        self.state_0.particle_q.assign(x)
        self.state_0.particle_qd.assign(v)

    def reset(self) -> None:
        super().reset()
        if self.core is not None:
            q = self.state_0.particle_q.numpy()
            self.core.write_state(q, np.zeros_like(q))
            self.core._fresh = True

    def _update_shapes(self, dt: float) -> None:
        if not len(self._shape_ids) or not self.model.body_count:
            return
        from ..solid.model import world_pose

        bq = self.state_0.body_q.numpy().reshape(-1, 7)
        bqd = self.state_0.body_qd.numpy().reshape(-1, 6)
        sx = self.model.shape_transform.numpy().reshape(-1, 7)
        s = self.core.shapes.copy()
        for k, (i, b) in enumerate(zip(self._shape_ids, self._shape_body, strict=True)):
            if b < 0:
                continue
            p, q = world_pose(sx[i], bq[b])
            s[k, 1:4], s[k, 4:8] = p, q
            s[k, 11:14], s[k, 14:17] = bqd[b, :3], bqd[b, 3:]  # Newton's body_qd: linear, then angular
        self.core.set_shapes(s)

    def graph_safe(self) -> bool:
        return False  # host work every step (it reads and writes the Newton state)

    def step(self, dt: float) -> None:
        self.step_many(dt, 1)

    def step_many(self, dt: float, n: int) -> None:
        """``n`` substeps of ``dt`` in one submit (at most 64 at a time)."""
        while n > 64:
            self.step_many(dt, 64)
            n -= 64
        if self._sewing != self.sewing:
            self._sewing = self.sewing
            self.core.friction_scale = 0.0 if self._sewing else 1.0
            self.core.gravity_on = 0.0 if self._sewing else 1.0
        self._sew()
        if self._springs:
            rest = self.model.spring_rest_length.numpy()
            if self._spring_seen is None or not np.array_equal(rest, self._spring_seen):
                self.core.set_spring_rest(rest)
                self._spring_seen = rest.copy()
        self.time += dt * n
        self._tau += dt * n
        if self._all_mirrors.shape[0]:
            import warp as wp

            from .cloth_vbd import _drive_mirrors

            wp.launch(_drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device="cpu")  # fmt: skip
        self._update_shapes(dt)
        f = np.zeros((self.core.m.n, 3), np.float32)
        sf = getattr(self, "_surface_forces", {})
        if sf and getattr(self, "_surface_ids", None) is not None:
            ids = self._surface_ids.numpy()
            for ff in sf.values():
                np.add.at(f, ids, ff.numpy().reshape(-1, 3))
        field = getattr(self, "_gas_field", None)
        if field is not None and self.air_drag > 0 and self.core.m.n:
            # moving air (coupling mode "field"): the drag's c v part is implicit in the solve, its c u part comes in
            # as a force, so the cloth is pulled towards the air's velocity as VBD's face drag pulls it
            import warp as wp

            dev = field.u.device
            pts = wp.array(self.core.positions(), dtype=wp.vec3, device=dev)
            out = wp.zeros(self.core.m.n, dtype=wp.vec3, device=dev)
            wp.launch(_gas_sampler(), self.core.m.n, [field.view, field.u, field.v, field.w, pts, out], device=dev)
            f += self.core.m.drag[:, None] * out.numpy()
        self.core.set_external_forces(f)
        self.core.step(dt * n, n)
        for b in self._bodies:
            self._body_dt[b] = self._body_dt.get(b, 0.0) + dt * n
        x, v = self.core.positions(), self.core.velocities()
        if self._sewing:
            v = v * np.float32(np.exp(-self.SEW_DAMPING_RATE * dt * n))
            self.core.write_state(None, v)
        self.state_0.particle_q.assign(x)
        self.state_0.particle_qd.assign(v)
        if self._fields:
            import warp as wp

            from ..coupling.field_sdf import k_field_push_free, push_args

            for fc in self._fields.values():
                wp.launch(k_field_push_free, self.model.particle_count,
                          [self.state_0.particle_q, self.state_0.particle_qd, self.model.particle_inv_mass,
                           self.model.particle_radius, fc.thickness, fc.friction, *push_args(fc)], device="cpu")
            self.core.write_state(self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy())
        if self._mirror_shape:
            imp = self.core.shape_impulses()
            af, at = self._acc_f.numpy(), self._acc_t.numpy()
            for k in self._mirror_shape:
                b = int(self._shape_body[k])
                af[b] += imp[k, :3] / dt
                at[b] += imp[k, 3:] / dt
            self._acc_f.assign(af)
            self._acc_t.assign(at)
            for k in self._acc_steps:
                self._acc_steps[k] += n

    SEW_DAMPING_RATE = 0.0  # set from cloth_vbd.SEW_DAMPING at import

    def close(self) -> None:
        if self.core is not None:
            self.core.close()
            self.core = None
        if hasattr(super(), "close"):
            super().close()


def _init() -> None:
    from . import cloth_vbd

    UnifiedClothSolver.SEW_DAMPING_RATE = float(getattr(cloth_vbd, "SEW_DAMPING", 0.0))


_init()
