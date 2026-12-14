# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid bodies through Newton (XPBD solver, Newton's collision pipeline).

Implements ColliderProvider (its boxes) and ForceReceiver (fluid reactions).

Breakable solids (destruction) are broken into pieces before the shot; each piece is a body with a
convex-hull collision shape, and touching pieces are held by breakable glue (destruction/glue.py),
solved after every rigid step. Bodies are ordered: rigid boxes first, then the pieces of each
breakable in turn, so box indices never change when breakables are added.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from ..core.limits import index32
from ..coupling.interfaces import BoxColliders, ForceBatch
from ..scene.scene import Scene
from .statics import WALL, add_static_colliders  # noqa: F401  (WALL re-exported)

# Fast or bit-exact re-runs on GPU is chosen per scene; core/determinism.py sets this module's option.
from ..core import determinism  # noqa: E402

# Spin limit [rad/s] (~80 turns a second). Deeply overlapping light or thin boxes can make
# XPBD spin a body up until it turns NaN; real objects never spin this fast in a shot.
MAX_SPIN = 500.0


@wp.kernel
def _write_wrench(force: wp.array[wp.vec3], torque: wp.array[wp.vec3], out: wp.array[wp.spatial_vector]):
    i = wp.tid()
    out[i] = wp.spatial_vector(force[i], torque[i])


@wp.kernel
def _stabilized_wrench(
    force: wp.array[wp.vec3], torque: wp.array[wp.vec3], added: wp.array[float], mass: wp.array[float],
    g: wp.vec3, out: wp.array[wp.spatial_vector],
):
    # Lagged fluid forces on a body much lighter than the fluid it displaces overshoot and
    # blow up (the added-mass instability). Give the wetted body the inertia of the fluid it
    # drags along, m_a, for fluid forces and gravity:
    #   (m + m_a) a = F + m g
    #   (I + I_a) alpha = tau
    # Every equilibrium (a = 0) is unchanged and a dry body (m_a = 0) falls exactly as before.
    i = wp.tid()
    m = mass[i]
    ma = added[i]
    if m <= 0.0 or ma <= 0.0:
        out[i] = wp.spatial_vector(force[i], torque[i])
        return
    w = m / (m + ma)
    f = w * force[i] - (1.0 - w) * m * g
    # rotation: the dragged fluid adds inertia in the same ratio (I_a / I ~ m_a / m)
    out[i] = wp.spatial_vector(f, w * torque[i])


@wp.kernel
def _limit_spin(qd: wp.array[wp.spatial_vector], max_spin: float):
    i = wp.tid()
    v = wp.spatial_top(qd[i])
    w = wp.spatial_bottom(qd[i])
    s = wp.length(w)
    if s > max_spin:
        qd[i] = wp.spatial_vector(v, w * (max_spin / s))


@wp.kernel
def _copy_wrench(src: wp.array[wp.spatial_vector], dst: wp.array[wp.spatial_vector]):
    i = wp.tid()
    dst[i] = src[i]


BREAKABLE_ITERATIONS = 32


def D_floor(scene: Scene) -> float:
    from ..destruction.build import floor_height

    return floor_height(scene)


INTERLEAVE = True


class _GluedXPBD(newton.solvers.SolverXPBD):
    """Newton's XPBD with our glue bonds swept inside its iterations, after each pass of contact (and joint)
    corrections. Solved only after the step, glue let a heavy body push a small glued piece out of the way
    every substep (the contact saw only the piece's own mass) and a slug went through a glass pane unbroken."""

    glue = None

    def _apply_body_deltas(self, model, state_in, state_out, body_deltas, dt, rigid_contact_inv_weight=None):
        q, qd = super()._apply_body_deltas(model, state_in, state_out, body_deltas, dt, rigid_contact_inv_weight)
        if self.glue is not None:
            self.glue.sweep(model, q, qd, dt)
        return q, qd


def _filter_overlapping_hulls(b, hulls: list, min_volume: float = 1.0e-9) -> None:
    """Pieces of different solids whose collision hulls overlap from the start never collide with each other.

    A piece is collided by its convex hull, which also covers any hollow in it: a grip's socket round the
    guard fills in, and the guard's pieces start millimetres deep in the grip's. Contact then threw both apart
    at tens of metres a second before anything happened (a sword dropped from rest). Such parts are modeled
    touching, so they are joined or resting where they were built; pieces that only touch still collide."""
    if len(hulls) < 2:
        return
    lo = np.array([h[2].min(axis=0) for h in hulls])
    hi = np.array([h[2].max(axis=0) for h in hulls])
    cand = _box_pairs(lo, hi, [h[0] for h in hulls])
    if not cand:
        return
    import manifold3d as m3

    solid = {}
    for i, j in cand:
        for k in (i, j):
            if k not in solid:
                solid[k] = m3.Manifold.hull_points(hulls[k][2].astype(float))
        if (solid[i] ^ solid[j]).volume() > min_volume:
            b.add_shape_collision_filter_pair(hulls[i][1], hulls[j][1])


def _box_pairs(lo: np.ndarray, hi: np.ndarray, owner: list) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, sorted, of boxes from different owners whose interiors overlap: sweep and prune on x
    (each box meets only the boxes that start inside its x span), not every pair (B44: O(n^2) in pieces)."""
    _, group = np.unique(np.asarray(owner, dtype=object).astype(str), return_inverse=True)
    order = np.argsort(lo[:, 0], kind="stable")
    starts = lo[order, 0]
    out: list[tuple[int, int]] = []
    for a, i in enumerate(order):
        js = order[a + 1:np.searchsorted(starts, hi[i, 0], side="left")]
        if not len(js):
            continue
        hit = js[(group[js] != group[i]) & (lo[js] < hi[i]).all(axis=1) & (lo[i] < hi[js]).all(axis=1)]
        out += [(int(min(i, j)), int(max(i, j))) for j in hit]
    return sorted(out)


class NewtonRigidSolver:
    def __init__(self, name: str = "rigid", substeps: int = 48, iterations: int = 8):
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.model = None

    # -- SolverAdapter -----------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(*scene.settings.gravity))
        self._add_tank(b, scene)
        boxes = [o for o in scene.colliders() if o.solver == self.name]
        self.names = [o.name for o in boxes]
        index = {o.name: i for i, o in enumerate(boxes)}
        for o in boxes:
            weld = getattr(o, "weld", "")
            if weld and (weld not in index or getattr(boxes[index[weld]], "weld", "")):
                raise ValueError(f"rigid box {o.name!r} is welded to {weld!r}, which is not a free rigid box")
            body = b.add_link(xform=wp.transform(o.position, wp.quat_identity()), label=o.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=o.density, mu=0.5)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2], cfg=cfg)
        # each free box floats on a free joint; a box welded to it hangs on a fixed joint in the same articulation
        for k, o in enumerate(boxes):
            if getattr(o, "weld", ""):
                continue
            joints = [b.add_joint_free(child=k, label=f"{o.name}_free_joint")]
            for c in boxes:
                if getattr(c, "weld", "") == o.name:
                    rel = wp.vec3(*(np.array(c.position, float) - np.array(o.position, float)))
                    joints.append(b.add_joint_fixed(k, index[c.name], parent_xform=wp.transform(rel, wp.quat_identity()),
                                                    child_xform=wp.transform_identity(), collision_filter_parent=True,
                                                    label=f"{c.name}_weld"))  # fmt: skip
            b.add_articulation(joints, label=f"{o.name}_articulation")
        half = [list(o.half_extents) for o in boxes]
        init_vel = [o.velocity for o in boxes]
        bonds = self._add_breakables(b, scene, half, init_vel)
        bonds += self._add_joints(scene, boxes, len(bonds))
        self.model = b.finalize(device=device)
        # XPBD averages contact corrections per body (Jacobi), which hands energy and momentum to small pieces
        # pressed between a heavy body and glued neighbours; a wall breaking under a ram gained 30 % energy at 8
        # iterations and none at 32 (docs/DESTRUCTION.md "Energy"). Scenes without breakables keep the default.
        iters = max(self.iterations, BREAKABLE_ITERATIONS) if bonds or self.breakables else self.iterations
        self.solver = _GluedXPBD(self.model, iterations=iters, deterministic=determinism.mode())
        self.sleeping = bool(getattr(scene.settings, "sleep", False)) and self.model.body_count > 0
        # sleeping bodies are flagged kinematic: drop pairs of two of them (or one and the ground) from the broad
        # phase. With nothing asleep no body is kinematic, so the filter changes nothing.
        self.pipeline = newton.CollisionPipeline(self.model, deterministic=determinism.mode(),
                                                 include_static_kinematic_pairs=not self.sleeping)
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()
        n = self.model.body_count
        self._half = wp.array(np.array(half, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        self._planes, self._plane_range = (None, None)
        if self.breakables:  # pieces are not boxes: hand coupled solvers their real (convex) shapes
            self._planes, self._plane_range = self._collider_planes(half, device)
        self._burn = self._burn_table(n, device)
        self._body_idx = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
        self._wrench = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self._gravity = wp.vec3(*scene.settings.gravity)
        # substep limit for fps far below 24 (contacts need small steps); see Scheduler
        # the longest stable step: the default 24 substeps at 24 fps (lower frame rates take more steps)
        self.max_dt = 1.0 / (24.0 * 24.0)
        self._init_vel = init_vel
        self.glue = None
        if bonds:
            from ..destruction.glue import GlueNetwork

            self.glue = GlueNetwork(bonds, self.model.body_q.numpy(), device, iterations=self.glue_iterations,
                                    inv_mass=self.model.body_inv_mass.numpy(), dt=self.max_dt)
            self.solver.glue = self.glue if INTERLEAVE else None
            # sleeping bodies weigh nothing to the glue either (equal to the model's masses while all are awake)
            self.glue.inv_mass = self.solver.body_inv_mass_effective
            self.glue.inv_inertia = self.solver.body_inv_inertia_effective
        self.sleep = None
        if self.sleeping:
            from .rigid_sleep import RigidSleep

            self.sleep = RigidSleep(self)
        self.debris = self._make_debris(scene, len(bonds), device)
        self.reset()

    glue_iterations = 8

    def _burn_table(self, n: int, device: str):
        """Per body: how its material burns (BoxColliders.burn), or None when nothing here can burn."""
        rows = np.zeros((n, 4), np.float32)
        for bb in self.breakables:
            m = bb.material
            if m.char_rate <= 0.0:
                continue
            for p in bb.fracture.pieces:
                # charred from every side: through once the front reaches the middle of its thinnest side
                rows[bb.first_body + p.index] = (m.char_rate, m.ignition, m.density * m.heat_of_combustion,
                                                 0.5 * float(np.ptp(p.hull_vertices, axis=0).min()))
        return wp.array(rows, dtype=wp.vec4, device=device) if rows[:, 0].any() else None

    def _collider_planes(self, half: list, device: str):
        from ..coupling.interfaces import box_planes, hull_planes

        shapes = [box_planes(h) for h in half[: len(half) - sum(len(bb.fracture.pieces) for bb in self.breakables)]]
        for bb in self.breakables:
            shapes += [hull_planes(p.hull_vertices) for p in bb.fracture.pieces]
        flat = [pl for sh in shapes for pl in sh]
        starts = np.cumsum([0] + [len(sh) for sh in shapes[:-1]])
        rng = np.stack([starts, [len(sh) for sh in shapes]], axis=1).astype(np.int32)
        return (wp.array(np.asarray(flat, np.float32).reshape(-1, 4), dtype=wp.vec4, device=device),
                wp.array(rng, dtype=wp.vec2i, device=device))

    def _add_breakables(self, b, scene: Scene, half: list, init_vel: list) -> list:
        """Pieces of every breakable as convex-hull bodies; returns the glue bonds between them."""
        from ..destruction import build as D

        self.breakables: list = []
        bonds: list = []
        floor = D.floor_height(scene)
        hulls: list = []  # (breakable, shape, world hull points) for the overlap filter below
        for br in [x for x in scene.breakables if x.solver == self.name]:
            fr = D.break_up(br)
            mat = D.material_of(br)
            first = b.body_count
            cfg = newton.ModelBuilder.ShapeConfig(density=mat.density, mu=mat.friction, restitution=mat.restitution)
            for p in fr.pieces:
                body = b.add_body(xform=wp.transform(tuple(p.centre), wp.quat_identity()), label=f"{br.name}/{p.index}")
                mesh = newton.Mesh(p.hull_vertices.astype(np.float32), index32(p.hull_faces, "hull faces", ravel=True),
                                   compute_inertia=True)
                shape = b.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
                hulls.append((br.name, shape, p.hull_vertices + p.centre))
                half.append(list(0.5 * np.ptp(p.hull_vertices, axis=0)))
                init_vel.append(tuple(br.velocity))
            new = D.bonds_for(br, fr, first, floor)
            self.breakables.append(D.BuiltBreakable(br.name, first, fr, mat, range(len(bonds), len(bonds) + len(new))))
            bonds += new
        _filter_overlapping_hulls(b, hulls)
        return bonds

    def _add_joints(self, scene: Scene, boxes: list, first_bond: int) -> list:
        """Bonds of the scene's joints (constraint networks) between this solver's bodies."""
        self.joints: dict[str, range] = {}
        if not getattr(scene, "joints", None):
            return []
        from ..destruction import build as D
        from ..destruction import joints as J

        parts = {o.name: [J.box_part(i, o.position, o.half_extents)] for i, o in enumerate(boxes)
                 if o in scene.rigid_boxes}
        for built in self.breakables:
            parts[built.name] = [J.hull_part(built.first_body + p.index, p.hull_vertices + p.centre)
                                 for p in built.fracture.pieces]
        bonds, ranges = J.network_bonds(scene.joints, parts, D.floor_height(scene))
        self.joints = {k: range(r.start + first_bond, r.stop + first_bond) for k, r in ranges.items()}
        return bonds

    def _make_debris(self, scene: Scene, n_bonds: int, device: str):
        """Debris chunks and dust thrown out where a breakable's glue breaks (none for joints)."""
        if not n_bonds or not any(bb for bb in self.breakables):
            return None
        from ..destruction.debris import CHUNKS_PER_BREAK, DUST_PER_BREAK, Debris, dust_share

        chunks = np.zeros(n_bonds, np.int32)
        dust = np.zeros(n_bonds, np.int32)
        size = np.zeros(n_bonds, np.float32)
        by_name = {br.name: br for br in scene.breakables}
        for bb in self.breakables:
            br = by_name[bb.name]
            piece = (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3)
            r = slice(bb.bonds.start, bb.bonds.stop)
            chunks[r] = int(round(CHUNKS_PER_BREAK * br.debris))
            dust[r] = int(round(DUST_PER_BREAK * dust_share(bb.material.name) * br.dust))
            size[r] = 0.08 * piece
        if not chunks.any() and not dust.any():
            return None
        return Debris(chunks, dust, size, device, D_floor(scene), scene.settings.gravity)

    def _add_tank(self, b, scene: Scene) -> None:
        add_static_colliders(b, scene, mu=0.5)

    def reset(self) -> None:
        if getattr(self, "_frozen", None) is not None and self._frozen.any():  # thaw what activity froze
            f = self.model.body_flags.numpy()
            self.model.body_flags.assign(f & ~int(newton.BodyFlags.KINEMATIC))
            self.solver._refresh_kinematic_state()
        self._frozen = None
        self._frozen_qd = None
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        if self.model.body_count:
            qd = self.state_0.body_qd.numpy()
            qd[:, :3] = np.array(self._init_vel, dtype=np.float32)
            self.state_0.body_qd.assign(qd)
        self._wrench.zero_()
        if self.glue is not None:
            self.glue.reset()
        if getattr(self, "debris", None) is not None:
            self.debris.reset()
        if getattr(self, "sleep", None) is not None:
            self.sleep.reset()

    def after_restore(self) -> None:
        """After a checkpoint was written back (core/checkpoint.py): bodies asleep there are kinematic."""
        if getattr(self, "sleep", None) is not None:
            self.solver._refresh_kinematic_state()

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def frozen_mask(self) -> np.ndarray:
        f = getattr(self, "_frozen", None)
        return f if f is not None else np.zeros(self.model.body_count, bool)

    def _radius(self) -> np.ndarray:
        """Per body: how far its shapes reach from its origin (once)."""
        r = getattr(self, "_body_r", None)
        if r is None:
            m = self.model
            n = m.body_count
            r = np.zeros(n)
            sb = m.shape_body.numpy()
            reach = m.shape_collision_radius.numpy() + np.linalg.norm(m.shape_transform.numpy()[:, :3], axis=1)
            ok = sb >= 0
            np.maximum.at(r, sb[ok], reach[ok])
            self._body_r = r
        return r

    def regions(self):
        """Busy islands (bodies moving together), for relevance. Sleeping bodies are not busy."""
        from ..core.activity import Regions
        from .rigid_sleep import island_labels

        n = self.model.body_count
        if not n:
            return Regions.empty()
        asleep = self.sleep.asleep.numpy().astype(bool) if self.sleep is not None else np.zeros(n, bool)
        label = island_labels(self, [self.sleep._joint_pairs] if self.sleep is not None else [])
        q = self.state_0.body_q.numpy()[:, :3].astype(np.float64)
        qd = self.state_0.body_qd.numpy().astype(np.float64)
        frozen = self.frozen_mask()
        if frozen.any():  # a frozen body moves as it did when it froze
            qd[frozen] = self._frozen_qd[frozen]
        r = self._radius()
        speed = np.linalg.norm(qd[:, :3], axis=1) + np.linalg.norm(qd[:, 3:], axis=1) * r
        busy = ~asleep
        ids = np.unique(label[busy])
        self._region_of = np.full(n, -1, np.int64)
        if not len(ids):
            return Regions.empty()
        k = np.searchsorted(ids, label)
        k[~busy | (k >= len(ids)) | (ids[np.minimum(k, len(ids) - 1)] != label)] = -1
        self._region_of = k
        lo = np.full((len(ids), 3), np.inf)
        hi = np.full((len(ids), 3), -np.inf)
        sp = np.zeros(len(ids))
        m = k >= 0
        np.minimum.at(lo, k[m], q[m] - r[m, None])
        np.maximum.at(hi, k[m], q[m] + r[m, None])
        np.maximum.at(sp, k[m], speed[m])
        return Regions(lo, hi, sp)

    def set_relevance(self, levels, policy: str = "freeze") -> None:
        """Freeze dormant islands (kinematic, still; velocity kept) and thaw relevant ones. None thaws all."""
        n = self.model.body_count
        if not n:
            return
        frozen = self.frozen_mask().copy()
        if levels is None:
            want = np.zeros(n, bool)
        else:
            k = self._region_of
            want = (k >= 0) & (np.asarray(levels)[np.maximum(k, 0)] == 0)
            want |= frozen & (k < 0)  # nothing moved it: stays frozen
        if np.array_equal(want, frozen):
            return
        KINEMATIC = int(newton.BodyFlags.KINEMATIC)
        qd = self.state_0.body_qd.numpy()
        flags = self.model.body_flags.numpy()
        if getattr(self, "_frozen_qd", None) is None:
            self._frozen_qd = np.zeros_like(qd)
        freeze, thaw = want & ~frozen, frozen & ~want
        self._frozen_qd[freeze] = qd[freeze]
        qd[freeze] = 0.0
        flags[freeze] |= KINEMATIC
        qd[thaw] = self._frozen_qd[thaw]
        asleep = self.sleep.asleep.numpy().astype(bool) if self.sleep is not None else np.zeros(n, bool)
        flags[thaw & ~asleep] &= ~KINEMATIC
        self.state_0.body_qd.assign(qd)
        self.model.body_flags.assign(flags)
        self._frozen = want
        self.solver._refresh_kinematic_state()

    def end_frame(self, frame_dt: float) -> None:
        """Once a frame, outside any recorded graph: put still islands to sleep (rigid_sleep.py)."""
        if self.sleep is not None:
            self.sleep.end_frame(frame_dt)
        f = getattr(self, "_frozen", None)
        if f is not None:
            self.frozen_frames = getattr(self, "frozen_frames", 0) + int(f.sum())

    def step(self, dt: float) -> None:
        if self.model.body_count:
            wp.launch(_copy_wrench, self.model.body_count, [self._wrench, self.state_0.body_f], device=self.device)
        self.pipeline.collide(self.state_0, self.contacts)
        if self.sleep is not None:
            self.sleep.wake_up(self.contacts, self._wrench)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
        if self.glue is not None:
            self.glue.solve(self.model, self.state_1, dt)
            if self.debris is not None:
                self.debris.step(self.glue, self.model, self.state_1, dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        if self.model.body_count:
            wp.launch(_limit_spin, self.model.body_count, [self.state_0.body_qd, MAX_SPIN], device=self.device)

    def graph_safe(self) -> bool:
        """A captured frame replays on fixed buffers, so it must end with state_0 where it began:
        an even number of steps (each step swaps the two states)."""
        return self.substeps % 2 == 0

    def stats(self) -> dict:
        q = self.state_0.body_q.numpy()
        out = {
            "bodies": {n: {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()} for i, n in enumerate(self.names)}
        }
        if self.breakables:
            broken = self.glue.broken_mask() if self.glue is not None else np.zeros(0, bool)
            out["breakables"] = {}
            for bb in self.breakables:
                n = len(bb.fracture.pieces)
                mine = broken[bb.bonds.start:bb.bonds.stop] if len(broken) else broken
                cen = q[bb.first_body:bb.first_body + n, :3]
                out["breakables"][bb.name] = {
                    "pieces": n, "bonds": len(bb.bonds), "broken": int(mine.sum()),
                    "centre": cen.mean(axis=0).tolist(), "lowest": float(cen[:, 2].min()),
                }
        if getattr(self, "debris", None) is not None:
            out["debris"] = self.debris.counts()
        if getattr(self, "sleep", None) is not None:
            out["sleep"] = self.sleep.stats()
        if getattr(self, "_frozen", None) is not None:
            out["frozen"] = {"bodies": int(self._frozen.sum()), "body_frames": int(getattr(self, "frozen_frames", 0))}
        if getattr(self, "joints", None):
            broken = self.glue.broken_mask()
            out["joints"] = {k: {"bonds": len(r), "broken": int(broken[r.start:r.stop].sum())}
                             for k, r in self.joints.items()}
        return out

    def joint_points(self) -> np.ndarray:
        """World positions (M, 3) of the joint bonds that still hold (for the viewport's joint markers)."""
        if not getattr(self, "joints", None):
            return np.zeros((0, 3))
        idx = np.concatenate([np.arange(r.start, r.stop) for r in self.joints.values()]).astype(int)
        idx = idx[~self.glue.broken_mask()[idx]]
        if not len(idx):
            return np.zeros((0, 3))
        q = self.state_0.body_q.numpy()
        a = self.glue.body_a.numpy()[idx]
        loc = self.glue.anchor_a.numpy()[idx].astype(float)
        out = loc.copy()
        moving = a >= 0
        if moving.any():
            xf = q[a[moving]]
            v, w = xf[:, 3:6], xf[:, 6:7]  # rotate the anchors by each body's quaternion (x, y, z, w)
            p = loc[moving]
            t = 2.0 * np.cross(v, p)
            out[moving] = xf[:, :3] + p + w * t + np.cross(v, t)
        return out

    def joint_forces(self, name: str) -> np.ndarray:
        """Per bond of a joint, last substep: (tension N, shear N, torque N m); broken bonds read 0."""
        r = self.joints[name]
        f = self.glue.forces()[r.start:r.stop]
        return np.where(self.glue.broken_mask()[r.start:r.stop, None], 0.0, f)

    def piece_transforms(self, name: str) -> np.ndarray:
        """World transforms (x, y, z, qx, qy, qz, qw) of a breakable's pieces, in piece order."""
        for bb in self.breakables:
            if bb.name == name:
                return self.state_0.body_q.numpy()[bb.first_body:bb.first_body + len(bb.fracture.pieces)]
        raise KeyError(name)

    # -- coupling ------------------------------------------------------------
    def colliders(self) -> BoxColliders | None:
        n = self.model.body_count
        if n == 0:
            return None
        return BoxColliders(n, self.state_0.body_q, self._half, self.state_0.body_qd, self._body_idx,
                            self.model.body_mass, self._planes, self._plane_range, burn=self._burn)

    def apply_forces(self, batch: ForceBatch) -> None:
        n = self.model.body_count
        if batch.added_mass is None:
            wp.launch(_write_wrench, n, [batch.force, batch.torque, self._wrench], device=self.device)
        else:
            wp.launch(_stabilized_wrench, n, [batch.force, batch.torque, batch.added_mass, self.model.body_mass,
                                              self._gravity, self._wrench], device=self.device)

    # -- data out ---------------------------------------------------------------
    def state_arrays(self) -> list:
        return [self.state_0.body_q, self.state_0.body_qd] if self.model.body_count else []

    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q.numpy()
