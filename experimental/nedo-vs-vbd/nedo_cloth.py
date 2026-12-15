# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO (learned cloth optimizer, github.com/zhojyu/nedo, Apache-2.0) in the cloth solver's slot, for the
NeDO vs VBD head-to-head (project files orrun-fx/cloth/nedo-vs-vbd/BRIEF.md). Test code only: nothing ships.

``NedoClothSolver`` subclasses the VBD ``ClothSolver`` so everything around the solve is unchanged: the scene is
built into the same Newton model (particles, flat rest shape, per-edge bending, seam springs, pins, colliders,
hair volume shells), and ``positions``, ``surface``, ``stats``, ``max_stretch`` read the same state. Only the time
step is swapped: after sewing (dressing stays on VBD: NeDO has no gradual seam closing), every ``stride`` calls
of ``step`` run one NeDO implicit-Euler step of ``stride * dt``.

Mapping (both energies have the same form, so these are exact, not fits):
- membrane: NeDO's shifted Neo-Hookean takes (mu, lambda) like Newton's StVK triangles; NeDO has one material
  per model, so area-weighted means are used (a mixed-material scene is approximated, reported in stats).
- bending: Newton VBD E = 0.5 ke L theta^2, NeDO E = 0.5 w theta^2: per-hinge w = ke L from the same edges.
- mass: Newton's per-particle mass (areal density x area / 3) is copied in.
- seams: zero-length stitches with the seam springs' stiffness (laced seams with a gap are refused).
- pins: world pins (mass 0) and rigid attachments to kinematic colliders become NeDO pins with moving targets.
- colliders: planes, boxes and meshes (incl. the hair volume shell, moved at each handover) are triangulated
  into NeDO's body mesh; mirrors of other solvers' colliders move with their driven poses.
- external forces (hair pushing a hood, air drag): a constant force f over the step is exactly a shift of the
  inertial target by h^2 f / m, so velocity += h f / m before the step (same lag as VBD's particle_f).
- NeDO is Y-up with gravity along -y: positions are rotated (x, y, z) -> (x, z, -y) going in.
Refused (BackendUnavailable): rigid hardware (buckles), timed pins and drags, springy attachments, laced seams,
snaps, sphere/capsule/other colliders, gravity not along -z.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

from orrunfx.solvers import cloth_vbd as V
from orrunfx.solvers.cloth_vbd import BackendUnavailable, ClothSolver

NEDO_ROOT = Path(os.environ.get("NEDO_ROOT", Path(__file__).parent / "nedo"))
WEIGHTS = os.environ.get("NEDO_WEIGHTS", "checkpoints/2026-12-08.pt")


def _nedo():
    if str(NEDO_ROOT) not in sys.path:
        sys.path.insert(0, str(NEDO_ROOT))
    import nedo  # noqa: F401

    return nedo


def to_n(p: torch.Tensor) -> torch.Tensor:
    """Our Z-up frame to NeDO's Y-up frame (a proper rotation about x)."""
    return torch.stack((p[..., 0], p[..., 2], -p[..., 1]), -1)


def from_n(q: torch.Tensor) -> torch.Tensor:
    return torch.stack((q[..., 0], -q[..., 2], q[..., 1]), -1)


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v (..., 3) by unit quaternions q (..., 4) stored x, y, z, w (Warp's order)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def _box(he) -> tuple[np.ndarray, np.ndarray]:
    """Box corners (bit 0 -> +x, bit 1 -> +y, bit 2 -> +z) and 12 outward-facing triangles."""
    c = np.array([[1 if i & 1 else -1, 1 if i & 2 else -1, 1 if i & 4 else -1] for i in range(8)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    t = np.array([tri for a, b, cc, d in quads for tri in ((a, b, cc), (a, cc, d))], np.int64)
    return c * np.asarray(he, float), t


def _fix_winding(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Closed shell triangles turned to face outwards (positive signed volume)."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
    return t if vol >= 0 else t[:, ::-1].copy()


def _closed(f: np.ndarray) -> bool:
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool((n == 2).all())


class NedoClothSolver(ClothSolver):
    """The VBD cloth solver with its time step replaced by NeDO (see the module docstring)."""

    def __init__(self, name="cloth", substeps=48, iterations=10, backend="vbd", self_contact=False, air_drag=1.0):
        super().__init__(name, substeps, iterations, "vbd", self_contact, air_drag)
        self.backend = "nedo"
        self.stride = int(os.environ.get("NEDO_STRIDE", "4"))  # 48 substeps / 4 = 12 NeDO steps a frame (1/288 s)
        self.nedo_iterations = int(os.environ.get("NEDO_ITERS", "15"))
        self.nedo = None
        self.nedo_steps = 0
        self.nedo_seconds = 0.0

    # -- build -----------------------------------------------------------------------------------------
    def build(self, scene, device: str) -> None:
        super().build(scene, device)
        if not str(device).startswith("cuda"):
            raise BackendUnavailable("NeDO needs a CUDA GPU")
        if self.hardware:
            raise BackendUnavailable("NeDO adapter: rigid hardware (buckles, rings) is not supported "
                                     "(standalone NeDO has no rigid bodies; Newton's SolverNeDO PR is unmerged)")
        if self._timed:
            raise BackendUnavailable("NeDO adapter: timed pins and drags are not supported")
        if any(sn.solver == self.name for sn in scene.snaps):
            raise BackendUnavailable("NeDO adapter: snaps are not supported")
        g = np.asarray(scene.settings.gravity, float)
        if not (abs(g[0]) < 1e-9 and abs(g[1]) < 1e-9 and g[2] < 0):
            raise BackendUnavailable("NeDO adapter: gravity must point along -z")
        self._gravity_mag = float(-g[2])
        self._body_shapes()  # refuse unsupported colliders now, not mid-run
        self._acc = 0.0
        self.nedo = None

    def _body_shapes(self) -> None:
        """Triangulated colliders: per shape local vertices (shape transform applied), body index, triangles."""
        import newton

        m = self.model
        GT = newton.GeoType
        types = m.shape_type.numpy() if m.shape_count else np.zeros(0, int)
        flags = m.shape_flags.numpy() if m.shape_count else np.zeros(0, int)
        bodies = m.shape_body.numpy() if m.shape_count else np.zeros(0, int)
        xf = m.shape_transform.numpy() if m.shape_count else np.zeros((0, 7))
        scale = m.shape_scale.numpy() if m.shape_count else np.zeros((0, 3))
        hair_shapes = {s: name for name, (s, _) in self._hair_volumes.items()}
        verts, tris, owner, dynamic, closed = [], [], [], [], []
        off = 0
        for s in range(len(types)):
            if not flags[s] & int(newton.ShapeFlags.COLLIDE_PARTICLES):
                continue
            t = int(types[s])
            if t == GT.PLANE:
                L = 20.0
                v = np.array([[-L, -L, 0], [L, -L, 0], [L, L, 0], [-L, L, 0]], float)
                f = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
            elif t == GT.BOX:
                v, f = _box(scale[s])
            elif t == GT.MESH:
                src = m.shape_source[s]
                v = np.asarray(src.vertices, float) * scale[s]
                f = np.asarray(src.indices, np.int64).reshape(-1, 3)
                if s not in hair_shapes and _closed(f):
                    f = _fix_winding(v, f)
            else:
                raise BackendUnavailable(f"NeDO adapter: collider shape type {GT(t).name} is not triangulated here")
            # shape transform into its body's frame
            p, q = xf[s, :3], xf[s, 3:]
            vt = _quat_rotate(torch.tensor(q, dtype=torch.float64).expand(len(v), 4),
                              torch.tensor(v, dtype=torch.float64)).numpy() + p
            if s in hair_shapes:
                dynamic.append((hair_shapes[s], off, len(v)))
            verts.append(vt)
            closed.append(np.full(len(f), t != GT.PLANE and s not in hair_shapes and _closed(f)))
            tris.append(f + off)
            owner.append(np.full(len(v), int(bodies[s])))
            off += len(v)
        if not verts:
            raise BackendUnavailable("NeDO adapter: no colliders")
        self._body_local = np.concatenate(verts)
        self._body_tris = np.concatenate(tris)
        self._body_owner = np.concatenate(owner)
        self._body_dynamic = dynamic
        self._body_closed = np.concatenate(closed)

    def body_points(self) -> np.ndarray:
        """Collider vertices in world space now (our frame), for the measures."""
        return from_n(self._body_now()).cpu().numpy() if self.nedo else self._body_world_host()

    def _body_world_host(self) -> np.ndarray:
        q = self.state_0.body_q.numpy() if self.model.body_count else np.zeros((0, 7))
        out = self._body_local.copy()
        moving = self._body_owner >= 0
        if moving.any():
            bq = q[self._body_owner[moving]]
            out[moving] = _quat_rotate(torch.tensor(bq[:, 3:], dtype=torch.float64), torch.tensor(out[moving])).numpy() + bq[:, :3]
        for name, a, n in self._body_dynamic:
            out[a:a + n] = self._hair_volumes[name][1].mesh.points.numpy()
        return out

    # -- NeDO set-up, at the first step after sewing -------------------------------------------------
    def _start_nedo(self, h: float) -> None:
        _nedo()
        from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
        from nedo.energy import StitchEnergy
        from nedo.model import ModelBuilder
        from nedo.nn.network import LearnedOptimizer
        from nedo.solver.solver import Solver
        from nedo.state import State

        dev = torch.device(str(self.device))
        m = self.model
        N = m.particle_count
        rest = np.zeros((N, 3))
        covered = np.zeros(N, bool)
        for o in self.objects.values():
            rest[o["start"]:o["start"] + o["count"]] = o["flat"]
            covered[o["start"]:o["start"] + o["count"]] = True
        if not covered.all():
            raise BackendUnavailable("NeDO adapter: particles outside cloth objects")
        faces = m.tri_indices.numpy().astype(np.int64)

        # pins: world pins (mass 0 / inactive) and rigid attachments to kinematic bodies
        mass = m.particle_mass.numpy().astype(np.float64)
        pinned = mass <= 0
        att_ids, att_body, att_local = [], [], []
        stiff = getattr(m, "attachment_particle_body_stiffness", None)
        if stiff is not None and stiff.shape[0] and np.isfinite(stiff.numpy()).any():
            raise BackendUnavailable("NeDO adapter: springy attachments are not supported")
        for i, body, local in self.attachment_records:
            att_ids.append(i)
            att_body.append(body)
            att_local.append(local)
        pinned[att_ids] = True
        self._pin_ids = torch.tensor(np.flatnonzero(pinned), device=dev)
        self._pin_static = torch.tensor(self.state_0.particle_q.numpy()[pinned], device=dev, dtype=torch.float32)
        pin_index = {int(p): k for k, p in enumerate(np.flatnonzero(pinned))}
        self._att_rows = torch.tensor([pin_index[i] for i in att_ids], device=dev, dtype=torch.long)
        self._att_body = torch.tensor(att_body, device=dev, dtype=torch.long)
        self._att_local = torch.tensor(np.asarray(att_local, float).reshape(-1, 3), device=dev, dtype=torch.float32)

        # material: one per model in NeDO (area-weighted means), exact per-vertex mass and per-hinge bending
        tm = m.tri_materials.numpy()  # ke (mu), ka (lambda), kd, drag, lift
        area = m.tri_areas.numpy()
        mu = float((tm[:, 0] * area).sum() / area.sum())
        lam = float((tm[:, 1] * area).sum() / area.sum())
        self.material_spread = float(np.ptp(tm[:, 0]) / max(mu, 1e-9))
        radius = float(np.median(m.particle_radius.numpy()))
        friction = float(self.friction)
        material = Material(density=1.0, tri_ke=mu, tri_ka=lam, edge_ke=0.0, friction=friction, cloth_friction=friction)
        physics = PhysicsConfig(dt=float(h), gravity=self._gravity_mag, damping_rate=0.0,
                                body_contact_radius=radius, body_contact_stiffness=float(os.environ.get("NEDO_KC", "1000")),
                                cloth_contact_radius=radius, cloth_contact_stiffness=float(os.environ.get("NEDO_KC", "1000")),
                                friction_eps=0.01)
        solver_cfg = SolverConfig(iterations=self.nedo_iterations, cuda_graph=True, reuse_contacts=True, dat=True,
                                  query_radius=0.02, initialization="adaptive", filter_rings=2, edge_eps=1e-5,
                                  collision_backend="counting")

        # seams: zero-length stitches (i, j, j) with ratio 0
        stitches = None
        stitch_k = 0.0
        if self._springs:
            if np.any(self._seam_gap1 > 1e-6):
                raise BackendUnavailable("NeDO adapter: laced seams (a gap that stays) are not supported")
            sp = np.asarray(self._springs, np.int64)
            idx = torch.tensor(np.stack([sp[:, 0], sp[:, 1], sp[:, 1]], 1), device=dev)
            stitches = (idx, torch.zeros(len(sp), device=dev))
            stitch_k = float(np.mean(m.spring_stiffness.numpy()))

        rest_n = to_n(torch.tensor(rest, device=dev, dtype=torch.float32))
        builder = ModelBuilder(rest_n, torch.tensor(faces, device=dev),
                               pinned=torch.tensor(pinned, device=dev), stitches=stitches)
        model = builder.build(material, physics, filter_rings=solver_cfg.filter_rings)
        safe_mass = np.where(mass > 0, mass, np.maximum(model.vertex_mass.cpu().numpy() * 0.2, 1e-6))
        model.vertex_mass = torch.tensor(safe_mass, device=dev, dtype=torch.float32)
        self._inv_mass = torch.tensor(np.where(pinned, 0.0, 1.0 / safe_mass), device=dev, dtype=torch.float32)
        # per-hinge bending from Newton's edges (same energy form)
        ek = {}
        if m.edge_count:
            ei = m.edge_indices.numpy()
            ke = m.edge_bending_properties.numpy()[:, 0]
            for (o0, o1, v0, v1), k in zip(ei, ke, strict=True):
                ek[(min(v0, v1), max(v0, v1))] = float(k)
        bi = model.bending_indices.cpu().numpy()
        L = np.linalg.norm(rest[bi[:, 3]] - rest[bi[:, 2]], axis=1)
        w = np.array([ek.get((min(a, b), max(a, b)), 0.0) for a, b in bi[:, 2:]]) * L
        model.bending_weight = torch.tensor(w, device=dev, dtype=torch.float32)

        weights = inference_weights(load_checkpoint(NEDO_ROOT / WEIGHTS))
        network = LearnedOptimizer(**weights["config"]["network"]).to(dev).eval()
        network.load_state_dict(weights["network"])
        body_faces = torch.tensor(self._body_tris, device=dev)
        self._body_local_t = torch.tensor(self._body_local, device=dev, dtype=torch.float32)
        self._body_owner_t = torch.tensor(self._body_owner, device=dev, dtype=torch.long)
        solver = Solver(model, network, body_faces, config=solver_cfg, prescribe_pins=False)
        if stitches is not None:
            solver.energy = StitchEnergy(solver.energy, stitches[0], stitches[1], stitch_k,
                                         torch.empty(0, dtype=torch.long, device=dev), 0.0)
        x = wp.to_torch(self.state_0.particle_q).float()
        v = wp.to_torch(self.state_0.particle_qd).float()
        self.nedo = {"solver": solver, "state": State(to_n(x).contiguous(), to_n(v).contiguous()), "h": float(h),
                     "model": model, "stitch_k": stitch_k, "mu": mu, "lambda": lam}
        self._prev_body = self._body_now()
        self._surface_ids_t = None

    def _body_now(self) -> torch.Tensor:
        """Collider vertices in NeDO's frame now."""
        out = self._body_local_t.clone()
        moving = self._body_owner_t >= 0
        if bool(moving.any()):
            bq = wp.to_torch(self.state_0.body_q).float()[self._body_owner_t[moving]]
            out[moving] = _quat_rotate(bq[:, 3:], out[moving]) + bq[:, :3]
        for name, a, n in self._body_dynamic:
            out[a:a + n] = wp.to_torch(self._hair_volumes[name][1].mesh.points).float()
        return to_n(out).contiguous()

    def _pins_now(self) -> torch.Tensor | None:
        if self._pin_ids.numel() == 0:
            return None
        p = self._pin_static.clone()
        if self._att_rows.numel():
            bq = wp.to_torch(self.state_0.body_q).float()[self._att_body]
            p[self._att_rows] = _quat_rotate(bq[:, 3:], self._att_local) + bq[:, :3]
        return to_n(p).contiguous()

    def _external_forces(self) -> torch.Tensor | None:
        """Lagged surface forces (hair) and air drag [N] per particle, our frame."""
        x = wp.to_torch(self.state_0.particle_q).float()
        f = None
        sf = getattr(self, "_surface_forces", {})
        if sf:
            if self._surface_ids_t is None:
                self._surface_ids_t = wp.to_torch(self._surface_ids).long()
            f = torch.zeros_like(x)
            for arr in sf.values():
                f.index_add_(0, self._surface_ids_t, wp.to_torch(arr).float())
        if self.air_drag > 0 and self.model.tri_count:
            if getattr(self, "_gas_field", None) is not None:
                raise BackendUnavailable("NeDO adapter: moving air (gas field) is not wired in")
            v = wp.to_torch(self.state_0.particle_qd).float()
            tri = wp.to_torch(self.model.tri_indices).long()
            c = torch.linalg.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]], dim=-1)
            a2 = c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            n = c / a2
            vr = v[tri].mean(1)
            vn = (vr * n).sum(-1, keepdim=True) * n
            ft = -(self.air_drag * vn + 0.1 * self.air_drag * (vr - vn)) * (0.5 * a2 / 3.0)
            f = torch.zeros_like(x) if f is None else f
            for k in range(3):
                f.index_add_(0, tri[:, k], ft)
        return f

    # -- step ------------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        if self.sewing:
            super().step(dt)  # dressing stays on VBD (seams drawn shut gradually)
            return
        self.time += dt
        self._tau += dt
        if self._all_mirrors.shape[0]:
            wp.launch(V._drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device=self.device)  # fmt: skip
        self._acc += dt
        if self._acc < self.stride * dt * (1 - 1e-6):
            return
        h = self._acc
        self._acc = 0.0
        if self.nedo is None:
            self._start_nedo(h)
        from nedo.state import Control

        n = self.nedo
        solver, state = n["solver"], n["state"]
        wp.synchronize_device(self.device)  # Warp's stream (mirrors, hair handovers) before Torch reads
        f = self._external_forces()
        if f is not None:
            state.velocity = state.velocity + h * to_n(f) * self._inv_mass[:, None]
            if solver.iteration_graph is not None:
                solver.iteration_graph.resident = None  # the graph re-loads the changed velocity
        body = self._body_now()
        solver.step(state, Control(self._prev_body, body, self._pins_now(), None), compute_energy=False)
        self._prev_body = body
        wp.to_torch(self.state_0.particle_q).copy_(from_n(state.positions))
        wp.to_torch(self.state_0.particle_qd).copy_(from_n(state.velocity))
        torch.cuda.current_stream().synchronize()  # Torch's writes before Warp reads (hair, measures)
        self.nedo_steps += 1

    def stats(self) -> dict:
        out = super().stats()
        out["nedo"] = {"steps": self.nedo_steps, "iterations": self.nedo_iterations, "stride": self.stride,
                       "material_spread": getattr(self, "material_spread", 0.0)}
        return out


def install(force: str | None = None) -> None:
    """Make the Simulation build ``NedoClothSolver`` wherever it would build the VBD ``ClothSolver``
    (force="nedo"), or leave VBD (None)."""
    V.ClothSolver = NedoClothSolver if force == "nedo" else ClothSolver

