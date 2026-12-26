# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth, straps and garment hardware through Newton's VBD solver.

One solver owns every garment, strap and hardware piece tagged with its name
and solves them together, so a heavy buckle and the strap it hangs from push
on each other inside the same implicit solve (two-way, no lag).

Materials: every panel, strap and hardware piece names a material from
``orrunfx.cloth.materials``. Sheet stiffness is per unit area and bending
rigidity is converted per edge from the flat rest mesh, so a material
behaves the same at any mesh resolution.

Coupling:

* ``ColliderConsumer``: colliders of other solvers (rigid boxes, animated
  boxes) are mirrored as kinematic bodies. Between sync points they move on
  with the velocity they were given, so fast colliders do not jump.
* ``ForceEmitter``: contact forces the cloth puts on each mirrored body are
  averaged over the sync interval and sent back (lagged two-way). Attachments
  to colliders are one way: the collider drives the cloth.

Backends: ``vbd`` (Newton SolverVBD, this module) and ``zozo`` (the ZOZO
contact solver, ``cloth_zozo.ZozoClothSolver``, the hero backend) and ``nedo`` (NeDO, the
learned cloth optimizer: ``cloth_nedo.NedoClothSolver``, fast previews of soft garments, VBD
taking over for anything it cannot solve).
"""

from __future__ import annotations

import math

import newton
from typing import Any

import numpy as np
import warp as wp

from ..core.limits import index32
from ..cloth import materials as mats
from ..cloth.stitching import seam_rest, seam_stiffness
from ..cloth.layers import box_obstacle, check_layers, stack_layers, vertex_layers
from ..cloth.pattern import check_path, nearest_in_panel, parse_point, path_at
from ..cloth.pattern import build_garment, euler_matrix, lay_strap, place, strap_length, strip_mesh
from ..cloth.walkers import Walker
from ..coupling.field_sdf import k_field_push_free, push_args
from ..coupling.interfaces import BoxColliders, FieldColliders, ForceBatch, moving_near
from ..gas.grid import GridView
from ..gas.grid import velocity as gas_velocity
from ..cloth.hardware import hardware_boxes, mesh_surface
from ..scene.scene import AnimatedBox, Attachment, Garment, Hardware, RigidBox, Scene, Strap
from .statics import add_static_colliders

from ..core import determinism  # noqa: E402  (fast or repeatable; sets this module's option)

BACKENDS = ("vbd", "zozo", "nedo")
SEW_DAMPING = 20.0  # 1/s, velocity damping while sewing, so closing seams do not fling fabric


DART_STIFFNESS = 2.0e3  # N/m per dart point while sewing (as a seam's default)

class BackendUnavailable(RuntimeError):
    pass


def backend_available(backend: str) -> tuple[bool, str]:
    if backend == "vbd":
        return True, f"Newton {newton.__version__} SolverVBD"
    if backend == "zozo":
        from .cloth_zozo import available

        return available()
    if backend == "nedo":
        from .cloth_nedo import available

        return available()
    return False, f"unknown cloth backend {backend!r}; choose from {list(BACKENDS)}"


# -- kernels ------------------------------------------------------------------------
@wp.kernel
def _set_mirrors(
    ids: wp.array[wp.int32],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    base_q: wp.array[wp.transform],
    base_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    b = ids[i]
    base_q[b] = q[i]
    base_qd[b] = qd[i]


@wp.kernel
def _drive_mirrors(
    ids: wp.array[wp.int32],
    tau: float,
    base_q: wp.array[wp.transform],
    base_qd: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    b = ids[i]
    x = base_q[b]
    v = wp.spatial_top(base_qd[b])
    w = wp.spatial_bottom(base_qd[b])
    p = wp.transform_get_translation(x) + v * tau
    r = wp.transform_get_rotation(x)
    wl = wp.length(w)
    if wl > 1.0e-9:
        r = wp.normalize(wp.quat_from_axis_angle(w / wl, wl * tau) * r)
    body_q[b] = wp.transform(p, r)
    body_qd[b] = base_qd[b]


@wp.kernel
def _add_surface_forces(ids: wp.array(dtype=wp.int32), f: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    wp.atomic_add(out, ids[i], f[i])


@wp.kernel
def _air_drag(
    tri: wp.array2d[wp.int32],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    wind: wp.vec3,
    normal_c: float,
    tangent_c: float,
    f: wp.array[wp.vec3],
):
    """Air resistance per triangle: strong against the face, weak along it (cloth slices through air edge-on)."""
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    c = wp.cross(x[j] - x[i], x[k] - x[i])
    a2 = wp.length(c)
    if a2 < 1.0e-12:
        return
    n = c / a2
    area = 0.5 * a2
    vr = (v[i] + v[j] + v[k]) / 3.0 - wind
    vn = wp.dot(vr, n) * n
    ft = -(normal_c * vn + tangent_c * (vr - vn)) * (area / 3.0)
    wp.atomic_add(f, i, ft)
    wp.atomic_add(f, j, ft)
    wp.atomic_add(f, k, ft)


@wp.kernel
def _air_drag_gas(
    tri: wp.array2d[wp.int32],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    g: GridView,
    gu: wp.array[float],
    gv: wp.array[float],
    gw: wp.array[float],
    normal_c: float,
    tangent_c: float,
    f: wp.array[wp.vec3],
):
    """Air drag against the gas solver's moving air (smoke, blast, wind) sampled at each triangle."""
    t = wp.tid()
    i, j, k = tri[t, 0], tri[t, 1], tri[t, 2]
    c = wp.cross(x[j] - x[i], x[k] - x[i])
    a2 = wp.length(c)
    if a2 < 1.0e-12:
        return
    n = c / a2
    area = 0.5 * a2
    wind = gas_velocity(g, gu, gv, gw, (x[i] + x[j] + x[k]) / 3.0)
    vr = (v[i] + v[j] + v[k]) / 3.0 - wind
    vn = wp.dot(vr, n) * n
    ft = -(normal_c * vn + tangent_c * (vr - vn)) * (area / 3.0)
    wp.atomic_add(f, i, ft)
    wp.atomic_add(f, j, ft)
    wp.atomic_add(f, k, ft)


@wp.kernel
def _damp_velocities(qd: wp.array[wp.vec3], f: float):
    i = wp.tid()
    qd[i] = qd[i] * f


@wp.kernel
def _accumulate_reactions(
    soft_count: wp.array[wp.int32],
    soft_shape: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    is_mirror: wp.array[wp.int32],
    contact_f: wp.array[wp.spatial_vector],
    row0: int,
    acc_f: wp.array[wp.vec3],
    acc_t: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid >= soft_count[0]:
        return
    s = soft_shape[tid]
    if s < 0:
        return
    b = shape_body[s]
    if b < 0 or is_mirror[b] == 0:
        return
    w = contact_f[row0 + tid]
    wp.atomic_add(acc_f, b, wp.spatial_top(w))
    wp.atomic_add(acc_t, b, wp.spatial_bottom(w))


@wp.kernel
def _gather_reactions(
    ids: wp.array[wp.int32],
    scale: float,
    acc_f: wp.array[wp.vec3],
    acc_t: wp.array[wp.vec3],
    out_f: wp.array[wp.vec3],
    out_t: wp.array[wp.vec3],
):
    i = wp.tid()
    b = ids[i]
    out_f[i] = acc_f[b] * scale
    out_t[i] = acc_t[b] * scale
    acc_f[b] = wp.vec3(0.0)
    acc_t[b] = wp.vec3(0.0)


def _rotate(q, v):
    """Rotate v by quaternion q = (x, y, z, w)."""
    u, w = np.asarray(q[:3], float), float(q[3])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat(deg) -> wp.quat:
    m = euler_matrix(deg)
    return wp.quat_from_matrix(wp.mat33(*m.ravel().tolist()))


# -- the solver -----------------------------------------------------------------------
BOW = 2.0e-3  # how far a flat darted panel starts out of flat, as a share of its half size


def grain_scale(m, fold) -> float:
    """How much stiffer than ``m.bend`` the fabric folds across a line that runs along ``fold`` in the pattern: a fold line
    along the warp (v) bends the weft (u) threads."""
    if m.bend_weft_scale == m.bend_warp_scale:
        return float(m.bend_weft_scale)
    u, v = float(fold[0]) ** 2, float(fold[1]) ** 2
    return (m.bend_weft_scale * v + m.bend_warp_scale * u) / max(u + v, 1e-30)


class ClothSolver:
    can_walk = False  # whether mesh bodies may move, snaps join and garments be inflated (the unified solver's can)
    can_tear = False  # whether garments and straps may rip (the unified solver's can)
    ckpt_borrowed = ("_wind",)  # the scene's force objects, shared by its solvers (core/checkpoint.py)

    def __init__(
        self,
        name: str = "cloth",
        substeps: int = 24,
        iterations: int = 10,
        backend: str = "vbd",
        self_contact: bool = False,
        air_drag: float = 1.0,
    ):
        if backend == "zozo":
            raise ValueError("backend 'zozo' is ZozoClothSolver (orrunfx.solvers.cloth_zozo), not ClothSolver")
        if backend == "nedo":
            raise ValueError("backend 'nedo' is NedoClothSolver (orrunfx.solvers.cloth_nedo), not ClothSolver")
        ok, why = backend_available(backend)
        if not ok:
            raise BackendUnavailable(why)
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.backend = backend
        self.self_contact = self_contact
        # Linear air resistance [N s / m^3]: force per unit area per unit speed against the cloth face.
        # Without it cloth swings as if in a vacuum. Wind from field emitters plugs in here in phase 3.
        self.air_drag = air_drag
        self.model = None
        self._fields: dict[str, FieldColliders] = {}  # field parts (FS4), one way
        self._field_version: dict[str, int] = {}

    # -- build -----------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        self.scene = scene
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(*scene.settings.gravity))
        add_static_colliders(b, scene, mu=0.5)

        # mirrors of colliders owned by solvers coupled into this one
        sources = {r["source"] for r in scene.coupling if r["target"] == self.name}
        self.mirror_ids: dict[str, list[int]] = {}
        self.body_of: dict[str, int] = {}
        for o in scene.colliders():
            if o.solver == self.name or o.solver not in sources:
                continue
            pos, rot = self._initial_pose(o)
            body = b.add_body(xform=wp.transform(pos, rot), is_kinematic=True, label=o.name)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2],
                            cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0))  # fmt: skip
            self.mirror_ids.setdefault(o.solver, []).append(body)
            self.body_of[o.name] = body
        self._mirror_pieces(b, scene, sources)

        # mesh bodies: still ones only (a deforming body needs the zozo backend)
        from .cloth_bodies import body_frames

        self._walkers: dict[str, Walker] = {}  # bodies that change shape through the shot
        self._on_walkers: dict[int, str] = {}  # attachment row -> the walker it rides
        for mc in scene.mesh_colliders:
            if mc.solver != self.name:
                continue
            times, frames, tris, mu = body_frames(mc)
            if len(times) > 1 and self.can_walk:
                self._walkers[mc.name] = Walker(times, frames, tris, mu)
                continue
            if len(times) > 1:
                raise ValueError(f"mesh collider {mc.name!r} moves; a moving body needs the zozo cloth backend")
            tri_ids = index32(tris, "collider triangles", ravel=True)
            mesh = newton.Mesh(frames[0].astype(np.float32), tri_ids, is_solid=False)
            b.add_shape_mesh(-1, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=mu), label=mc.name)
        if "character" in sources:  # a character that holds still (rule character -> cloth)
            two_way = any(r["source"] == "character" and r["target"] == self.name and r.get("mode") == "lagged"
                          for r in scene.coupling)
            from .character import character_frames, moves_until

            for c in scene.characters:
                if self.takes_live(c):
                    continue
                if two_way and c.tier == "tissue":
                    raise ValueError(f"cloth pressing on character {c.name!r} needs the unified cloth solver")
                if moves_until(c) > 0.0:
                    raise ValueError(f"character {c.name!r} moves; cloth on a moving character needs the zozo backend")
                times, frames, tris, mu = character_frames(c, float(scene.settings.fps), device)
                tri_ids = index32(tris, "character triangles", ravel=True)
                mesh = newton.Mesh(frames[-1].astype(np.float32), tri_ids, is_solid=False)
                b.add_shape_mesh(-1, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=mu), label=c.name)

        # hair volumes (two-way hair, rule cloth <-> hair lagged): a closed shell round each Hair Object's fibres,
        # moved at every handover (set_volume_collider), so the cloth rests on the hair (#365). It starts as the
        # groom's own shell; the hair hands over its live one before the first step.
        self._hair_volumes: dict[str, tuple[int, newton.Mesh]] = {}
        self._volume_seen: dict[str, np.ndarray] = {}  # shell points when the cloth last looked (sleep)
        lagged_to = {r["target"] for r in scene.coupling
                     if r["source"] == self.name and r.get("mode", "lagged") == "lagged"}
        for h in scene.hair:
            if h.solver in lagged_to and h.cloth_rests_on_hair:
                from ..hair import cooked
                from ..hair.cloth_contact import FRICTION
                from ..hair.hull import HairHull, roots_centre

                got = cooked.get(h.groom)
                if got is None:
                    continue  # no groom cooked: the hair solver refuses the scene itself
                st = got[0]
                P = np.asarray(st.points, np.float64).reshape(len(st), -1, 3)
                hull = HairHull()
                start = hull.points(P, *roots_centre(P[:, 0]))
                mesh = newton.Mesh(start, index32(hull.triangles, "hair volume triangles", ravel=True), is_solid=True)
                cfg = newton.ModelBuilder.ShapeConfig(mu=FRICTION, has_shape_collision=False)
                self._hair_volumes[h.name] = (b.add_shape_mesh(-1, mesh=mesh, cfg=cfg, label=f"hair volume {h.name}"),
                                              mesh)
                self._volume_seen[h.name] = start

        # hardware: dynamic rigid pieces solved with the cloth
        self.hardware = [h for h in scene.hardware if h.solver == self.name]
        self._hw_init_vel = []
        for h in self.hardware:
            m = mats.rigid(h.material)
            if h.keys and self.backend == "vbd":
                raise ValueError(f"hardware {h.name!r}: moving a fixed piece by keys needs the unified or zozo cloth backend")
            # fixed hardware is kinematic: it keeps its pose, as if riveted to something solid
            body = b.add_body(xform=wp.transform(h.position, _quat(h.rotation)), is_kinematic=h.fixed, label=h.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=h.density or m.density, mu=m.friction)
            if h.shape == "mesh":  # a modeled piece collides with its own surface, as a solid
                v, f = mesh_surface(h)
                solid = newton.Mesh(v.astype(np.float32), index32(f, "solid triangles", ravel=True), is_solid=True)
                b.add_shape_mesh(body, mesh=solid, cfg=cfg)
            for centre, half in [] if h.shape == "mesh" else hardware_boxes(h):  # a frame is its bars, one body
                b.add_shape_box(body, xform=wp.transform(centre, wp.quat_identity()), hx=half[0], hy=half[1], hz=half[2], cfg=cfg)
            self.body_of[h.name] = body
            self._hw_init_vel.append((body, h.velocity))

        # sheets: garments and straps
        self.objects: dict[str, dict] = {}
        self._buckling: list[np.ndarray] = []  # per sheet, per bending edge: the share of stiffness lost past an angle, that angle
        self.attachment_records: list[tuple[int, int, tuple]] = []  # (particle, body, body-local point)
        self._springs: list[tuple[int, int]] = []
        self._timed: list[dict] = []  # pins that let go, or follow a path (drags)
        self._spring_rest: list[float] = []  # where each seam spring ends up (a laced seam keeps its gap)
        if not self.can_walk and any(sn.solver == self.name for sn in scene.snaps):
            raise ValueError("snaps need the zozo cloth backend")
        garments = [g for g in scene.garments if g.solver == self.name]
        meshes = self._stacked_garments(scene, garments)
        for g in garments:
            self._add_garment(b, g, meshes[g.name])
        for s in scene.straps:
            if s.solver == self.name:
                self._add_strap(b, s)

        for a in scene.attachments:
            if a.object in self.objects:
                self._attach(b, a)

        b.color(include_bending=True)
        if self._springs:
            self._recolor_with_springs(b)
        self.model = b.finalize(device=device)
        if self._springs:
            x0 = self.model.particle_q.numpy()
            sp = np.array(self._springs)
            self._seam_gap0 = np.linalg.norm(x0[sp[:, 0]] - x0[sp[:, 1]], axis=1).astype(np.float32)
            self._seam_gap1 = np.array(self._spring_rest, np.float32)
        self.model.soft_contact_ke = 1.0e4
        self.model.soft_contact_kd = 1.0e-2
        self.friction = 0.5
        self.gravity = tuple(scene.settings.gravity)
        self.model.soft_contact_mu = self.friction
        # Sewing phase (as in Marvelous Designer): contact is frictionless until the seams have closed,
        # otherwise friction against the body locks the panels apart.
        self.sew_time = max((g.sew_time for g in scene.garments if g.solver == self.name), default=0.0)
        self.sew_time = self.sew_time if self._springs else 0.0

        thickness = [o["thickness"] for o in self.objects.values()] or [0.002]
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.iterations,
            particle_enable_self_contact=self.self_contact,
            particle_self_contact_radius=0.5 * min(thickness) if self.self_contact else None,
            particle_self_contact_margin=1.0 * min(thickness) if self.self_contact else None,
            deterministic=determinism.mode(),
        )
        self.pipeline = newton.CollisionPipeline(self.model, include_static_kinematic_pairs=False)
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()

        nb = max(self.model.body_count, 1)
        mirror_flag = np.zeros(nb, np.int32)
        for ids in self.mirror_ids.values():
            mirror_flag[ids] = 1
        self._is_mirror = wp.array(mirror_flag, dtype=wp.int32, device=device)
        self._mirror_arr = {k: wp.array(v, dtype=wp.int32, device=device) for k, v in self.mirror_ids.items()}
        self._all_mirrors = wp.array(sorted(self.body_of[n] for n in self._mirror_names()), dtype=wp.int32, device=device)
        self._base_q = wp.clone(self.model.body_q) if self.model.body_count else wp.zeros(1, dtype=wp.transform, device=device)
        self._base_qd = wp.zeros(nb, dtype=wp.spatial_vector, device=device)
        self._acc_f = wp.zeros(nb, dtype=wp.vec3, device=device)
        self._acc_t = wp.zeros(nb, dtype=wp.vec3, device=device)
        self.observables = None
        if self.mirror_ids and self.model.particle_count:
            self.observables = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.sleep_on = bool(getattr(scene.settings, "sleep", False))
        self._flags0 = self.model.particle_flags.numpy().copy() if self.model.particle_count else None
        self.reset()

    def _mirror_names(self) -> list[str]:
        mirrored = {i for ids in self.mirror_ids.values() for i in ids}
        return [n for n, i in self.body_of.items() if i in mirrored]

    def _mirror_pieces(self, b, scene: Scene, sources: set) -> None:
        """Breakable pieces of a coupled rigid solver, as kinematic mirrors with their real convex shapes, in
        the rigid solver's body order (its boxes, then each breakable's pieces)."""
        from ..destruction import build as D

        for br in getattr(scene, "breakables", []):
            if br.solver not in sources or br.solver == self.name:
                continue
            for p in D.break_up(br).pieces:
                body = b.add_body(xform=wp.transform(tuple(p.centre), wp.quat_identity()), is_kinematic=True,
                                  label=f"{br.name}/{p.index}")
                mesh = newton.Mesh(p.hull_vertices.astype(np.float32), index32(p.hull_faces, "hull faces", ravel=True),
                                   compute_inertia=False)
                b.add_shape_convex_hull(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0))
                self.mirror_ids.setdefault(br.solver, []).append(body)
                self.body_of[f"{br.name}/{p.index}"] = body

    @staticmethod
    def _initial_pose(o):
        if isinstance(o, AnimatedBox):
            from .animated import sample

            p, q = sample(o, 0.0)
            return wp.vec3(*p), wp.quat(*q)
        return wp.vec3(*o.position), wp.quat(*o.start_turn()) if isinstance(o, RigidBox) else wp.quat_identity()

    def _add_sheet(self, b, name, kind, rest_uv, flat, placed, tris, tri_mat, panel_ranges=None, edges=None, offset=0.0, item=None):
        """Add one sheet object. ``flat`` positions give the rest shape; ``placed`` the start pose."""
        start = b.particle_count
        n = len(flat)
        tears = self.can_tear and item is not None and (item.tear > 0 or bool(item.cut_by.strip()))
        p0 = flat[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(flat[tris[:, 1]] - p0, flat[tris[:, 2]] - p0), axis=1)
        mass = np.zeros(n)
        radius = np.zeros(n)
        for t, (tri, m) in enumerate(zip(tris, tri_mat, strict=True)):
            mass[tri] += m.areal_density * area[t] / 3.0
            radius[tri] = np.maximum(radius[tri], 0.5 * m.thickness + offset)  # contact offset: kept this much further out
        b.add_particles(flat.tolist(), [(0.0, 0.0, 0.0)] * n, mass.tolist(), radius=radius.tolist())
        if tears:  # points for its rips to split into, out of play until then
            off = int(newton.ParticleFlags.ACTIVE)
            b.add_particles([tuple(flat[0].tolist())] * n, [(0.0, 0.0, 0.0)] * n, [0.0] * n, radius=[max(radius.tolist())] * n,
                            flags=[int(b.particle_flags[start]) & ~off] * n)
        for m in set(tri_mat):
            mats.check_bending(m)
        lame = [mats.membrane_lame(m) for m in tri_mat]
        g = tris + start
        b.add_triangles(g[:, 0], g[:, 1], g[:, 2], tri_ke=[x[0] for x in lame], tri_ka=[x[1] for x in lame],
                        tri_kd=[m.damping for m in tri_mat])  # fmt: skip

        # bending: discrete shells, k_edge = 6 D L / (A1 + A2) so stiffness is resolution independent
        from newton._src.utils.mesh import MeshAdjacency

        adj = MeshAdjacency(g.tolist())
        e = np.asarray(adj.edge_indices)
        if len(e):
            tri_of = {}
            for t, tri in enumerate(g):
                for a, c in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    tri_of.setdefault((min(a, c), max(a, c)), []).append(t)
            ke, kd, buckling = [], [], []
            for o0, o1, v0, v1 in e:
                ts = tri_of.get((min(v0, v1), max(v0, v1)), [])
                L = float(np.linalg.norm(flat[v0 - start] - flat[v1 - start]))
                a_sum = float(sum(area[t] for t in ts))
                D = float(np.mean([tri_mat[t].bend * grain_scale(tri_mat[t], rest_uv[v1 - start] - rest_uv[v0 - start]) for t in ts])) if ts else 0.0
                ke.append(6.0 * D * L / a_sum if (o0 >= 0 and o1 >= 0 and a_sum > 0) else 0.0)
                kd.append(float(np.mean([tri_mat[t].damping for t in ts])) if ts else 0.0)
                lost = 1.0 - float(np.mean([tri_mat[t].buckle_ratio for t in ts])) if ts else 0.0
                curve = float(np.mean([tri_mat[t].buckle_curvature for t in ts])) if ts else 0.0
                buckling.append((lost, curve * 2.0 * a_sum / (3.0 * max(L, 1e-9))))  # what a fold turns by at that curvature
            self._buckling.append(np.array(buckling, np.float32).reshape(-1, 2))
            b.add_edges(e[:, 0].tolist(), e[:, 1].tolist(), e[:, 2].tolist(), e[:, 3].tolist(),
                        rest=[0.0] * len(e), edge_ke=ke, edge_kd=kd)  # fmt: skip
        # start pose (may be curved); the rest shape stays flat
        for i in range(n):
            b.particle_q[start + i] = wp.vec3(*placed[i])
        thick = max(m.thickness for m in tri_mat)
        stretch = float(np.mean([m.stretch for m in tri_mat]))
        self.objects[name] = {
            "kind": kind,
            "start": start,
            "count": n,
            "triangles": tris.copy(),
            "rest_uv": rest_uv,
            "flat": flat,
            "panel_ranges": panel_ranges or {},
            "edges": edges or {},
            "thickness": thick,
            "stretch": stretch,
        }
        if tears:
            e = flat[tris] - flat[np.roll(tris, -1, 1)]
            self.objects[name] |= {
                "count": 2 * n, "spare": n,
                "rest_uv": np.concatenate([rest_uv, np.repeat(rest_uv[:1], n, 0)]), "flat": np.concatenate([flat, np.repeat(flat[:1], n, 0)]),
                "tear": min(m.tear_strain for m in tri_mat) * float(item.tear), "size": float(np.median(np.linalg.norm(e, axis=2))),
                "longest": float(np.linalg.norm(e, axis=2).max()), "density": np.array([m.areal_density for m in tri_mat]),
                "cut_by": tuple(x.strip() for x in item.cut_by.split(",") if x.strip())}
        return start

    def _stacked_garments(self, scene: Scene, garments: list[Garment]) -> dict:
        """Each garment meshed and placed, higher layers pushed out clear of the lower ones."""
        from .cloth_bodies import body_frames

        check_layers(garments)
        meshes = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in garments}
        obstacles = []
        for mc in scene.mesh_colliders:
            if mc.solver == self.name:
                _, frames, tris, _ = body_frames(mc)
                obstacles.append((frames[0], tris))
        for o in scene.colliders():
            pos, rot = self._initial_pose(o)
            r = np.array(wp.quat_to_matrix(rot), float).reshape(3, 3)
            obstacles.append(box_obstacle(np.array(pos, float), o.half_extents, r))
        sheets = [{"name": g.name, "positions": meshes[g.name].positions, "triangles": meshes[g.name].triangles,
                   "layers": vertex_layers(g, meshes[g.name].vertex_panel), "resolution": g.resolution,
                   "offset": g.contact_offset} for g in garments]  # fmt: skip
        self.layer_push = stack_layers(sheets, obstacles)
        return meshes

    def _add_garment(self, b, g: Garment, gm=None) -> None:
        if g.pressure < 0:
            raise ValueError(f"garment {g.name!r}: pressure must not be negative")
        if g.pressure and not self.can_walk:
            raise ValueError(f"garment {g.name!r}: inflation pressure needs the zozo cloth backend")
        gm = gm if gm is not None else build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        cut_uv = gm.rest.copy()  # pattern metres as cut, for "panel@u,v" points
        if g.shrink_weft != 1.0 or g.shrink_warp != 1.0:
            # VBD's rest shape is fixed at build: the garment starts already shrunk (ZOZO shrinks it while sewing)
            gm.rest = gm.rest * np.array([g.shrink_weft, g.shrink_warp])
        flat = np.zeros_like(gm.positions)
        ranges = {}
        offs = gm.panel_offset + [len(gm.rest)]
        for i, p in enumerate(g.panels):
            lo, hi = offs[i], offs[i + 1]
            flat[lo:hi] = place(gm.rest[lo:hi], p.position, p.rotation, 0.0)
            ranges[p.name] = (lo, hi)
        fabrics = [mats.of_panel(p) for p in g.panels]
        if any(f.lock for f in fabrics):
            raise ValueError(f"garment {g.name!r}: mail is simulated by ZOZO; set the scene's cloth backend to zozo")
        tri_mat = [fabrics[i] for i in gm.tri_panel]
        edges = {g.panels[i].name: gm.panel_edges[i] for i in range(len(g.panels))}
        start = self._add_sheet(b, g.name, "garment", gm.rest, flat, self._bowed(g, gm, ranges), gm.triangles, tri_mat, ranges, edges,
                                offset=g.contact_offset, item=g)  # fmt: skip
        rest = seam_rest(g, gm, 0.0)  # laced seams stay their gap apart
        for i, ((a, c), si) in enumerate(zip(gm.seam_pairs, gm.seam_of_pair, strict=True)):
            # critically damped seam springs: seams close without snapping the panels around
            joins = g.seams + g.tacks
            if si < len(g.seams):
                k = seam_stiffness(g.seams[si])  # a stitch style sets it unless the seam does
            else:
                k = float(joins[si].stiffness) if si < len(joins) else DART_STIFFNESS  # darts come after the tacks
            m_pair = 0.5 * (b.particle_mass[int(a) + start] + b.particle_mass[int(c) + start])
            b.add_spring(int(a) + start, int(c) + start, k, 2.0 * math.sqrt(k * max(m_pair, 1e-9)), 0.0)
            b.spring_rest_length[-1] = 0.0
            self._springs.append((int(a) + start, int(c) + start))
            self._spring_rest.append(0.0 if rest is None else float(rest[i]))
        self.objects[g.name]["pressure"] = float(g.pressure)
        self.objects[g.name]["seam_pairs"] = gm.seam_pairs + start
        self.objects[g.name]["cut_uv"] = cut_uv

    @staticmethod
    def _bowed(g: Garment, gm, ranges) -> np.ndarray:
        """Where the garment starts. A flat panel with darts is bowed by a hair's breadth: perfectly flat, nothing would tell
        the cloth which way to cup when the darts close, and it would only crumple in its own plane."""
        x = np.array(gm.positions, float)
        for p in g.panels:
            if not (p.darts or p.inner_darts) or g.sew_time <= 0:
                continue
            lo, hi = ranges[p.name]
            d = x[lo:hi] - x[lo:hi].mean(axis=0)
            size, normal = np.linalg.svd(d, full_matrices=False)[1:]
            if size[2] < 1e-6 * size[0]:
                far = (d * d).sum(axis=1)
                x[lo:hi] += (BOW * np.sqrt(far.max()) * (1.0 - far / far.max()))[:, None] * normal[2] * np.sign(normal[2][np.argmax(np.abs(normal[2]))])
        return x

    def _add_strap(self, b, s: Strap) -> None:
        m = strip_mesh(s.width, strap_length(s), s.resolution, s.holes)
        pos = lay_strap(s, m.uv)
        tri_mat = [mats.sheet(s.material)] * len(m.triangles)
        edges = {"start": m.edges[0], "end": m.edges[2], "right": m.edges[1], "left": m.edges[3]}
        self._add_sheet(b, s.name, "strap", m.uv, pos, pos, m.triangles, tri_mat, edges=edges, item=s)

    # -- attachments -------------------------------------------------------------------
    def select(self, obj: str, where: str, length: float = 0.0) -> list[int]:
        """Global particle ids for an attachment location (see Attachment.where and .length)."""
        o = self.objects[obj]
        if o["kind"] == "strap":
            if where not in o["edges"]:
                raise ValueError(f"strap {obj!r}: where must be one of {sorted(o['edges'])}, got {where!r}")
            ids = set(o["edges"][where])
            if length > 0 and where in ("start", "end"):
                v = o["rest_uv"][:, 1]
                near = v <= v.min() + length + 1e-9 if where == "start" else v >= v.max() - length - 1e-9
                near = near[: o["count"] - o.get("spare", 0)]  # (not the points kept for rips)
                ids |= set(np.nonzero(near)[0].tolist())
            return [o["start"] + i for i in sorted(ids)]
        pt = parse_point(where)
        if pt is not None:  # a point inside a panel: its nearest vertex
            if pt[0] not in o.get("panel_ranges", {}):
                raise ValueError(f"garment {obj!r} has no panel {pt[0]!r}")
            lo, hi = o["panel_ranges"][pt[0]]
            uv = o.get("cut_uv", o["rest_uv"])
            tris = np.asarray(o["triangles"])
            tris = tris[np.all((tris >= lo) & (tris < hi), axis=1)]
            return [o["start"] + nearest_in_panel(uv, tris, np.arange(lo, hi), pt[1:], f"garment {obj!r}: {where!r}")]
        parts = where.split(":")
        if len(parts) == 2 and parts[1].startswith("@") and parts[0] in o.get("panel_ranges", {}):
            # a line across the panel at this share of the way along its u (0 = its left end, 1 = its right)
            lo, hi = o["panel_ranges"][parts[0]]
            u = o["rest_uv"][lo:hi, 0]
            try:
                share = float(parts[1][1:])
            except ValueError:
                raise ValueError(f"garment {obj!r}: {where!r}: give the share along the panel as '@0.5'") from None
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"garment {obj!r}: {where!r}: the share along the panel is outside 0 to 1")
            d = np.abs(u - (u.min() + share * (u.max() - u.min())))
            return [o["start"] + lo + int(i) for i in np.nonzero(d <= d.min() + 0.006)[0]]
        if len(parts) not in (2, 3) or parts[0] not in o["edges"]:
            raise ValueError(f"garment {obj!r}: where must be 'panel:edge', 'panel:edge:k', 'panel:@share' or 'panel@u,v', got {where!r}")
        edge_list = o["edges"][parts[0]]
        e = int(parts[1])
        if not 0 <= e < len(edge_list):
            raise ValueError(f"panel {parts[0]!r} has no edge {e}")
        vs = edge_list[e]
        if len(parts) == 3:
            vs = [vs[int(parts[2])]]
        return [o["start"] + v for v in vs]

    def _attach(self, b, a: Attachment) -> None:
        ids = self.select(a.object, a.where, a.length)
        still_body = any(m.name == a.target and m.solver == self.name for m in self.scene.mesh_colliders)
        path = check_path(a.path, a.release, f"attachment {a.object} {a.where}")
        if path is not None:
            if a.target != "world":
                raise ValueError(f"attachment {a.object} {a.where}: a path pulls to world positions; its target must be 'world'")
            # a drag: a kinematic handle per attachment, moved along the path; the pin is off until the path starts
            body = b.add_body(xform=wp.transform(wp.vec3(*path_at(path, 0.0)), wp.quat_identity()), is_kinematic=True,
                              label=f"__drag_{len(self._timed)}")  # fmt: skip
            k = math.inf if a.stiffness is None else float(a.stiffness)
            first = b.attachment_particle_body_count
            for i in ids:
                b.add_attachment_particle_body(i, body, body_point=(0.0, 0.0, 0.0), stiffness=k, enabled=False)
            self._timed.append({"att": list(range(first, first + len(ids))), "ids": ids, "body": body, "path": path,
                                "release": a.release, "on": None})  # fmt: skip
            return
        if a.release is not None and a.release <= 0:
            raise ValueError(f"attachment {a.object} {a.where}: release must be after 0 s")
        timed = a.release is not None
        if a.target == "world" or still_body:  # VBD's mesh bodies never move (a moving one needs zozo)
            if a.stiffness is None and not timed and a.target not in self._walkers:
                for i in ids:
                    b.particle_mass[i] = 0.0
                    b.particle_flags[i] = int(b.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
                return
            anchor = self.body_of.get("__world__")
            if anchor is None:
                anchor = b.add_body(xform=wp.transform_identity(), is_kinematic=True, label="__world__")
                self.body_of["__world__"] = anchor
            body, xf = anchor, (np.zeros(3), np.eye(3))
        elif a.target in self.body_of:
            body = self.body_of[a.target]
            tq = b.body_q[body]
            xf = (np.array(tq[:3], float), np.array(wp.quat_to_matrix(wp.quat(*tq[3:])), float).reshape(3, 3))
        else:
            raise ValueError(
                f"attachment target {a.target!r} is not 'world', hardware of this solver, or a collider coupled into it"
            )
        k = math.inf if a.stiffness is None else float(a.stiffness)
        first = b.attachment_particle_body_count
        for i in ids:
            p = np.array(b.particle_q[i], float)
            local = xf[1].T @ (p - xf[0])
            b.add_attachment_particle_body(i, body, body_point=tuple(local.tolist()), stiffness=k)
            if a.target in self._walkers:
                self._on_walkers[b.attachment_particle_body_count - 1] = a.target
                continue
            self.attachment_records.append((i, body, tuple(local.tolist())))
        if timed:  # lets go at its release time
            self._timed.append({"att": list(range(first, first + len(ids))), "ids": ids, "body": None, "path": None,
                                "release": a.release, "on": True})  # fmt: skip

    def _drive_timed(self, dt: float) -> None:
        """Pins that let go at their release time, and drag handles moved along their paths: a drag's pin
        switches on when its path starts, holding the points where they are then around the handle."""
        t = self.time
        m = self.model
        enabled = m.attachment_particle_body_enabled.numpy()
        changed = False
        q = qd = None
        for tp in self._timed:
            path = tp["path"]
            on = (path is None or t >= path[0, 0]) and (tp["release"] is None or t < tp["release"])
            if path is not None and on:
                if q is None:
                    q, qd = self.state_0.body_q.numpy(), self.state_0.body_qd.numpy()
                if not tp["on"]:  # starts now: the points keep their spread around the handle
                    x = self.state_0.particle_q.numpy()[tp["ids"]]
                    pts = m.attachment_particle_body_body_point.numpy()
                    pts[tp["att"]] = x - x.mean(axis=0)
                    m.attachment_particle_body_body_point.assign(pts)
                pos = path_at(path, t)
                q[tp["body"], :3] = pos
                q[tp["body"], 3:] = (0.0, 0.0, 0.0, 1.0)
                qd[tp["body"]] = 0.0
                qd[tp["body"], :3] = (pos - path_at(path, t - dt)) / dt
            if bool(on) != bool(tp["on"]):
                enabled[tp["att"]] = on
                tp["on"] = on
                changed = True
        if changed:
            m.attachment_particle_body_enabled.assign(enabled)
        if q is not None:
            self.state_0.body_q.assign(q)
            self.state_0.body_qd.assign(qd)

    def _recolor_with_springs(self, b) -> None:
        """VBD colors only triangles and bending edges; seam springs must not join two same-color particles."""
        from newton._src.sim.graph_coloring import color_graph, construct_particle_graph

        tri = index32(b.tri_indices, "cloth triangles")
        edges = index32(b.edge_indices, "cloth edges")
        graph = construct_particle_graph(tri, None, edges, None, None, None).numpy()
        allg = np.concatenate([graph, index32(np.asarray(self._springs, np.int64).reshape(-1, 2), "seam springs")])
        groups = color_graph(b.particle_count, wp.array(allg, dtype=wp.int32, device="cpu"))
        b.set_coloring(groups)

    # -- SolverAdapter -------------------------------------------------------------------
    def reset(self) -> None:
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        if self._hw_init_vel:
            qd = self.state_0.body_qd.numpy()
            for body, v in self._hw_init_vel:
                qd[body, :3] = v
            self.state_0.body_qd.assign(qd)
        if self.model.body_count:
            wp.copy(self._base_q, self.model.body_q)
        self._base_qd.zero_()
        self._tau = 0.0
        self.time = 0.0
        self._sewing = None
        self._sew_done = False
        self._acc_f.zero_()
        self._acc_t.zero_()
        self._acc_steps = {k: 0 for k in self.mirror_ids}
        if self._timed:  # pins back to how they start: drags off, timed pins on
            en = self.model.attachment_particle_body_enabled.numpy()
            for tp in self._timed:
                tp["on"] = None if tp["path"] is not None else True
                en[tp["att"]] = tp["path"] is None
            self.model.attachment_particle_body_enabled.assign(en)
        self.solver.reset(self.state_0)
        self._sleep_reset()

    # -- sleeping garments (docs/SPARSE_SOLVERS.md) ----------------------------------------------
    SLEEP_SPEED = 2.0e-3  # m/s: every vertex of a piece slower than this counts as still
    VOLUME_WAKE = 1.0e-3  # m a hair volume under sleeping cloth may shift before the cloth wakes
    QUIET_TIME = 0.5  # s still before a piece sleeps

    def _sleep_reset(self) -> None:
        self.frozen: dict[str, np.ndarray] = {}  # pieces dormant off screen (core/activity.py): saved velocities
        self.frozen_frames = 0
        self.asleep = {n: False for n in self.objects}
        self._quiet = {n: 0.0 for n in self.objects}
        self._last_reaction = {}
        self.frames_asleep = 0
        if getattr(self, "_flags0", None) is not None:
            self.model.particle_flags.assign(self._flags0)

    def _wake_all(self) -> None:
        if self._flags0 is not None:
            self.model.particle_flags.assign(self._hold_frozen(self._flags0.copy()))
        for n in self.asleep:
            self.asleep[n] = False
            self._quiet[n] = 0.0

    def _all_asleep(self) -> bool:
        return bool(self.sleep_on and self.objects and not self.hardware and all(self.asleep.values()))

    def end_frame(self, frame_dt: float) -> None:
        """Once a frame (host, between frames): a garment or strap that has been still for QUIET_TIME falls asleep,
        with every piece its bounds touch: its vertices are made inactive, which VBD treats as fixed and Newton's
        collision leaves out. Anything moving in this solver (a collider mirror, hardware) or a moving piece
        reaching it wakes it at the next frame. Moving air (a gas field) keeps everything awake."""
        if not self.sleep_on or self.sewing or not self.objects or self._flags0 is None:
            return
        self.frames_asleep += sum(self.asleep.values())
        x = self.state_0.particle_q.numpy()
        v = self.state_0.particle_qd.numpy()
        names = list(self.objects)
        rng = [(self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]) for n in names]
        speed = np.array([np.linalg.norm(v[a:b], axis=1).max() if b > a else 0.0 for a, b in rng])
        lo = np.array([x[a:b].min(0) for a, b in rng]) - 0.01
        hi = np.array([x[a:b].max(0) for a, b in rng]) + 0.01
        moving_world = getattr(self, "_gas_field", None) is not None
        if self.model.body_count:  # hardware solved here (mirrors of other solvers' colliders wake at handovers)
            qd = self.state_0.body_qd.numpy()
            own = np.ones(len(qd), bool)
            own[[i for ids in self.mirror_ids.values() for i in ids]] = False
            moving_world |= bool((np.linalg.norm(qd[own, :3], axis=1) > self.SLEEP_SPEED).any()
                                 or (np.linalg.norm(qd[own, 3:], axis=1) > 10 * self.SLEEP_SPEED).any())
        for i, n in enumerate(names):
            if not self.asleep[n] and n not in self.frozen:  # frozen is held, not still
                self._quiet[n] = self._quiet[n] + frame_dt if speed[i] < self.SLEEP_SPEED else 0.0
        # pieces whose bounds touch share an island; it sleeps (or wakes) as one
        k = len(names)
        touch = ((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None])).all(2)
        from scipy.sparse.csgraph import connected_components

        _, label = connected_components(touch, directed=False)
        flags = None
        for isl in np.unique(label):
            members = [names[i] for i in range(k) if label[i] == isl]
            if moving_world or any(not self.asleep[m] and self._quiet[m] < self.QUIET_TIME for m in members):
                want = False
            else:
                want = True
            for m in members:
                if self.asleep[m] == want or m in self.frozen:
                    continue
                flags = self.model.particle_flags.numpy() if flags is None else flags
                a, b = self.objects[m]["start"], self.objects[m]["start"] + self.objects[m]["count"]
                if want:
                    flags[a:b] = self._flags0[a:b] & ~int(newton.ParticleFlags.ACTIVE)
                    v[a:b] = 0.0
                else:
                    flags[a:b] = self._flags0[a:b]
                    self._quiet[m] = 0.0
                self.asleep[m] = want
        if flags is not None:
            self.model.particle_flags.assign(flags)
            self.state_0.particle_qd.assign(v)

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def _pieces(self) -> list[str]:
        return [n for n, o in self.objects.items() if o.get("kind") in ("garment", "strap") and not n.startswith("__")]

    def _hold_frozen(self, flags: np.ndarray) -> np.ndarray:
        """``flags`` with frozen pieces' vertices inactive (VBD keeps them where they are)."""
        for n in self.frozen:
            a, b = self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]
            flags[a:b] &= ~int(newton.ParticleFlags.ACTIVE)
        return flags

    def _all_held(self) -> bool:
        return bool(self.frozen and not self.hardware and not self.model.body_count
                    and all(n in self.frozen or self.asleep.get(n) for n in self.objects))

    def regions(self):
        """One region per garment or strap: its box and fastest vertex. None while sewing (the seams draw every
        panel on one clock)."""
        from ..core.activity import Regions

        names = self._pieces()
        if not names or self.sewing or self._flags0 is None:
            return Regions.empty()
        x, v = self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy()
        lo, hi, sp = [], [], []
        for n in names:
            a, b = self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]
            vel = self.frozen.get(n, v[a:b])
            lo.append(x[a:b].min(0))
            hi.append(x[a:b].max(0))
            sp.append(float(np.linalg.norm(vel, axis=1).max(initial=0.0)))
        self._region_names = names
        return Regions(np.array(lo, float), np.array(hi, float), np.array(sp))

    def set_relevance(self, levels, policy: str = "freeze") -> None:
        """Freeze dormant pieces (vertices inactive, velocity kept aside) and thaw relevant ones. None thaws all."""
        if self._flags0 is None:
            return
        names = getattr(self, "_region_names", [])
        want = set() if levels is None else {n for n, lv in zip(names, levels, strict=True) if int(lv) == 0}
        want |= {n for n in self.frozen if n not in names and levels is not None}  # not listed: stays as it was
        self.frozen_frames += len(want)
        if want == set(self.frozen):
            return
        v = self.state_0.particle_qd.numpy()
        flags = self.model.particle_flags.numpy()
        for n in want - set(self.frozen):
            a, b = self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]
            self.frozen[n] = v[a:b].copy()
            v[a:b] = 0.0
        for n in set(self.frozen) - want:
            a, b = self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]
            v[a:b] = self.frozen.pop(n)
            flags[a:b] = self._flags0[a:b] if not self.asleep.get(n) else flags[a:b]
            self._quiet[n] = 0.0
        self.model.particle_flags.assign(self._hold_frozen(flags))
        self.state_0.particle_qd.assign(v)

    @property
    def sewing(self) -> bool:
        return self.time < self.sew_time

    def _sew(self) -> None:
        """Seams close at a steady pace: each seam spring's rest length shrinks from the starting
        gap to zero (a laced seam: to its gap) over the first 70 % of the sewing time, so panels are drawn together instead
        of snapping shut and flinging fabric."""
        if not self._springs:
            return
        u = 1.0 if self.sew_time <= 0 else min(1.0, self.time / (0.7 * self.sew_time))
        if u >= 1.0 and self._sew_done:
            return
        self.model.spring_rest_length.assign(self._seam_gap0 * (1.0 - u) + self._seam_gap1 * u)
        self._sew_done = u >= 1.0

    def step(self, dt: float) -> None:
        if self._sewing != self.sewing:
            # Sewing phase: no gravity and no friction while the seams draw the panels together
            # around the body, then the garment settles under gravity (as Marvelous Designer does).
            self._sewing = self.sewing
            self.model.soft_contact_mu = 0.0 if self._sewing else self.friction
            self.model.set_gravity((0.0, 0.0, 0.0) if self._sewing else self.gravity)
        self._sew()
        self.time += dt
        if self._timed:
            self._drive_timed(dt)
        self._tau += dt
        if self._all_mirrors.shape[0]:
            wp.launch(_drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device=self.device)  # fmt: skip
        if getattr(self, "_wind", None) is not None:
            self._press_wind()
        if self._all_asleep() or self._all_held():
            return  # every piece sleeps (or is frozen) and nothing near moves (checked each frame): nothing to solve
        self.state_0.clear_forces()
        for f in getattr(self, "_surface_forces", {}).values():  # lagged pushes from other solvers (hair)
            wp.launch(_add_surface_forces, f.shape[0], [self._surface_ids, f, self.state_0.particle_f], device=self.device)
        field = getattr(self, "_gas_field", None)
        if self.air_drag > 0 and self.model.tri_count and field is not None:
            wp.launch(_air_drag_gas, self.model.tri_count,
                      [self.model.tri_indices, self.state_0.particle_q, self.state_0.particle_qd, field.view, field.u,
                       field.v, field.w, self.air_drag, 0.1 * self.air_drag, self.state_0.particle_f],
                      device=self.device)  # fmt: skip
        elif self.air_drag > 0 and self.model.tri_count:
            wp.launch(_air_drag, self.model.tri_count,
                      [self.model.tri_indices, self.state_0.particle_q, self.state_0.particle_qd, wp.vec3(0.0, 0.0, 0.0),
                       self.air_drag, 0.1 * self.air_drag, self.state_0.particle_f],
                      device=self.device)  # fmt: skip
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt, observables=self.observables)
        self.state_0, self.state_1 = self.state_1, self.state_0
        for fc in self._fields.values():
            if self.model.particle_count:
                wp.launch(k_field_push_free, self.model.particle_count,
                          [self.state_0.particle_q, self.state_0.particle_qd, self.model.particle_inv_mass,
                           self.model.particle_radius, fc.thickness, fc.friction, *push_args(fc)], device=self.device)
        if self._sewing and self.model.particle_count:
            wp.launch(_damp_velocities, self.model.particle_count, [self.state_0.particle_qd, math.exp(-SEW_DAMPING * dt)],
                      device=self.device)  # fmt: skip
        if self.observables is not None:
            c = self.contacts
            wp.launch(_accumulate_reactions, c.soft_contact_max,
                      [c.soft_contact_count, c.soft_contact_shape, self.model.shape_body, self._is_mirror,
                       self.observables.contact_f, c.rigid_contact_max, self._acc_f, self._acc_t],
                      device=self.device)  # fmt: skip
            for k in self._acc_steps:
                self._acc_steps[k] += 1

    def stats(self) -> dict:
        # a cloth solver holding only hardware (or nothing yet) has no particle array (ui-stress seed 30015)
        q = self.state_0.particle_q
        x = q.numpy() if q is not None else np.zeros((0, 3), np.float32)
        out = {"backend": self.backend, "sewing": self.sewing, "objects": {}, "hardware": {}}
        if self.sleep_on:
            out["sleep"] = {"asleep": sorted(n for n, a in self.asleep.items() if a), "frames_asleep": self.frames_asleep}
        if self.frozen or self.frozen_frames:
            out["frozen"] = {"pieces": sorted(self.frozen), "frames": self.frozen_frames}
        for name, o in self.objects.items():
            p = x[o["start"] : o["start"] + o["count"]]
            out["objects"][name] = {
                "kind": o["kind"],
                "vertices": o["count"],
                "triangles": len(o["triangles"]),
                "min_z": float(p[:, 2].min()),
                "centroid": p.mean(0).tolist(),
                "max_stretch": self.max_stretch(name),
            }
            if o["kind"] == "garment":
                out["objects"][name]["seam_gap"] = self.seam_gap(name)
            else:
                out["objects"][name]["tension"] = self.strap_tension(name)
        if self.hardware:
            q = self.state_0.body_q.numpy()
            for h in self.hardware:
                i = self.body_of[h.name]
                out["hardware"][h.name] = {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()}
        return out

    # -- coupling ---------------------------------------------------------------------------
    def set_velocity_field(self, source: str, field) -> None:
        """Feel a gas solver's moving air (coupling rule mode "field"): drag pulls the cloth along with it."""
        self._gas_field = field

    def takes_live(self, c) -> bool:
        """Whether this solver meets character ``c``'s skin as it moves instead of as a fixed shape built once."""
        return False

    def set_colliders(self, source: str, colliders: BoxColliders | FieldColliders) -> None:
        if isinstance(colliders, FieldColliders):  # field parts (FS4): pushed out after every substep
            seen = self._field_version.get(source)
            if self.sleep_on and any(self.asleep.values()) and (
                    (seen is not None and seen != colliders.version)  # it changed shape (a hole): what rested may fall
                    or float(np.abs(colliders.velocity.numpy()).max(initial=0.0)) > self.SLEEP_SPEED):  # it moves
                self._wake_all()
            self._fields[source] = colliders
            self._field_version[source] = colliders.version
            return
        ids = self._mirror_arr.get(source)
        if ids is None:
            return
        if colliders.late:  # pieces that broke again: cloth meets the first ones only, and not where one is gone
            colliders = colliders.first_only()
        if colliders.count != ids.shape[0]:
            raise ValueError(f"{source}: expected {ids.shape[0]} colliders, got {colliders.count}")
        if self.sleep_on and any(self.asleep.values()):
            # a collider moving towards sleeping cloth wakes it at this handover, not at the frame's end
            x = self.state_0.particle_q.numpy()
            if moving_near(colliders, (x.min(0), x.max(0)), self.SLEEP_SPEED, 2.0 / self.scene.settings.fps):
                self._wake_all()
        # the source solver may live on another device (e.g. animated colliders on the CPU, cloth on CUDA)
        q = colliders.transform if colliders.transform.device == ids.device else colliders.transform.to(ids.device)
        qd = colliders.velocity if colliders.velocity.device == ids.device else colliders.velocity.to(ids.device)
        wp.launch(_set_mirrors, colliders.count, [ids, q, qd, self._base_q, self._base_qd], device=self.device)
        self._tau = 0.0

    def set_forces(self, field) -> None:
        """Feel the scene's force objects (docs/FORCES.md)."""
        self._wind = field
        self._wind_at = -1.0
        self._wind_rows = self._force_rows(field)

    def _force_rows(self, field) -> np.ndarray:
        """The row of weights of each particle, by the garment or strap it belongs to."""
        model: Any = self.model
        out = np.zeros(model.particle_count, np.int64)
        for name, o in self.objects.items():
            if o.get("kind") in ("garment", "strap"):
                out[o["start"] : o["start"] + o["count"]] = field.row(name)
        return out

    def _press_wind(self) -> None:
        """Once per handover: the wind's push on each triangle, by its angle to it, and what acts on the cloth's mass, as
        forces on the surface's points."""
        from ..coupling.forces import FEELS, kick, slip_at

        field, who = self._wind, FEELS["cloth"]
        if field.time == self._wind_at:
            return
        since, self._wind_at = field.time - self._wind_at, field.time
        air = field.has_air(who) and self.air_drag > 0
        x, v, tris, _ = self.surface()
        ids = self._surface_points().numpy()
        rows = self._wind_rows[ids]
        pull = field.has_pull(who, rows)
        if not air and not pull:
            self.set_surface_forces("force", None)
            return
        x, v = np.asarray(x, float), np.asarray(v, float)
        out = np.zeros_like(x)
        if pull:
            dt = since if 0.0 < since < 0.1 else 1.0 / 576.0
            model: Any = self.model
            out += (model.particle_mass.numpy()[ids] / dt)[:, None] * (kick(v, field.act(x, v, who, rows), dt) - v)
        if not air:
            self.set_surface_forces("force", out)
            return
        a, b, c = (x[tris[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        twice = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        n /= twice[:, None]
        mid = (a + b + c) / 3.0
        row = rows[tris[:, 0]]
        u, w = field.wind(mid, who, rows=row)
        w = w * field.dry(mid)
        # the solver's own drag holds the cloth to still air; this turns it into drag to the wind, times its grip
        push = w[:, None] * u - np.maximum(w - 1.0, 0.0)[:, None] * v[tris].mean(1)
        square = (push * n).sum(1)[:, None] * n
        slip = slip_at(field.recs, mid, who, field.weights(row))
        f = self.air_drag * (square + 0.1 * (1.0 - slip)[:, None] * (push - square)) * (twice / 6.0)[:, None]
        for k in range(3):
            np.add.at(out, tris[:, k], f)
        self.set_surface_forces("force", out)

    def _surface_points(self) -> Any:
        """The particles of ``surface()``'s points, in its order."""
        if getattr(self, "_surface_ids", None) is None:
            ids = [np.arange(o["start"], o["start"] + o["count"]) for n, o in self.objects.items()
                   if o.get("kind") in ("garment", "strap") and not n.startswith("__")]  # fmt: skip
            self._surface_ids = wp.array(index32(np.concatenate(ids), "cloth surface ids") if ids
                                         else np.zeros(0, np.int32),
                                         dtype=wp.int32, device=self.device)  # fmt: skip
        return self._surface_ids

    def set_surface_forces(self, source: str, forces) -> None:
        """Forces [N] from another solver on the cloth surface, one per point of ``surface()`` (garment and strap
        vertices, same order), applied as a lagged external force at every substep until the next handover
        (hair pushing a hood out of it). An empty or None ``forces`` clears that source's."""
        if not hasattr(self, "_surface_forces"):
            self._surface_forces: dict[str, wp.array] = {}
        if forces is None or len(forces) == 0:
            self._surface_forces.pop(source, None)
            return
        n = self._surface_points().shape[0]
        if isinstance(forces, wp.array):
            f = forces if forces.device == self._surface_ids.device else forces.to(self._surface_ids.device)
            host = None
        else:
            host = np.asarray(forces, np.float32).reshape(-1, 3)
            f = wp.array(host, dtype=wp.vec3, device=self.device)
        if f.shape[0] != n:
            raise ValueError(f"{source}: expected {n} surface forces (one per surface point), got {f.shape[0]}")
        if self.sleep_on and any(self.asleep.values()):
            host = f.numpy() if host is None else host
            if float(np.abs(host).max(initial=0.0)) > 1e-6:
                self._wake_all()  # pushed: sleeping cloth wakes at this handover
        self._surface_forces[source] = f

    def set_volume_collider(self, source: str, name: str, points: np.ndarray, velocities: np.ndarray) -> None:
        """Move Hair Object ``name``'s volume shell (``HairSolver.volume_hulls``): the same topology every time,
        points (V, 3) and their velocities (V, 3), which the cloth's friction against it uses. Unknown names (a
        Hair Object version 1, or another solver's) are ignored."""
        got = self._hair_volumes.get(name)
        if got is None:
            return
        shape, mesh = got
        P = np.ascontiguousarray(points, np.float32)
        Vel = np.ascontiguousarray(velocities, np.float32)
        wm = mesh.mesh  # the Warp mesh the collision pipeline queries
        m = self.model
        assert m is not None
        lo_a, hi_a, rad_a = m.shape_collision_aabb_lower, m.shape_collision_aabb_upper, m.shape_collision_radius
        assert wm is not None and lo_a is not None and hi_a is not None and rad_a is not None  # set at finalize
        if P.shape != tuple(wm.points.shape) + (3,):
            raise ValueError(f"{source}: hair volume {name!r} has {len(P)} points, the cloth built it with "
                             f"{wm.points.shape[0]}")
        if self.sleep_on and any(self.asleep.values()):
            # the hair under sleeping cloth has moved by more than a cloth's thickness: what rests on it may slide
            if float(np.abs(P - self._volume_seen[name]).max(initial=0.0)) > self.VOLUME_WAKE:
                self._wake_all()
                self._volume_seen[name] = P
        else:
            self._volume_seen[name] = P
        wm.points.assign(P)
        wm.velocities.assign(Vel)
        wm.refit()
        # the broad phase culls by the shape's local bounds (static shape: local = world)
        lo, hi, rad = lo_a.numpy(), hi_a.numpy(), rad_a.numpy()
        lo[shape], hi[shape] = P.min(0), P.max(0)
        rad[shape] = float(np.sqrt(np.max(np.einsum("ij,ij->i", P, P))))
        lo_a.assign(lo)
        hi_a.assign(hi)
        rad_a.assign(rad)

    def reaction_forces(self, source: str) -> ForceBatch | None:
        ids = self._mirror_arr.get(source)
        if ids is None:
            return None
        n = ids.shape[0]
        steps = self._acc_steps.get(source, 0)
        last = getattr(self, "_last_reaction", {}).get(source)
        if steps == 0 and self._all_asleep() and last is not None:
            return last  # nothing moved: a sleeping garment still rests on what it rested on
        out = ForceBatch(wp.zeros(n, dtype=wp.vec3, device=self.device), wp.zeros(n, dtype=wp.vec3, device=self.device))
        wp.launch(_gather_reactions, n, [ids, 1.0 / max(steps, 1), self._acc_f, self._acc_t, out.force, out.torque],
                  device=self.device)  # fmt: skip
        self._acc_steps[source] = 0
        if not hasattr(self, "_last_reaction"):
            self._last_reaction = {}
        self._last_reaction[source] = out
        return out

    # -- data out ---------------------------------------------------------------------------
    def state_arrays(self) -> list:
        """What the engine's NaN guard checks after every frame."""
        st = self.state_0
        return [a for a in (st.particle_q, st.particle_qd, st.body_q, st.body_qd) if a is not None and a.size]

    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.state_0.particle_q.numpy()
        if name is None:
            return x
        o = self.objects[name]
        return x[o["start"] : o["start"] + o["count"]]

    def triangles(self, name: str) -> np.ndarray:
        return self.objects[name]["triangles"]

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every garment and strap as one mesh for other solvers to collide with (hair under a hood), read
        only: points (V, 3), velocities (V, 3), triangles (F, 3) and each triangle's collision thickness (F,)."""
        return cloth_surface(self.objects, self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy())

    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q.numpy()

    def max_stretch(self, name: str) -> float:
        """Largest edge length over its flat rest length, minus 1 (0.02 = 2 % stretch)."""
        o = self.objects[name]
        p = self.positions(name)
        t = o["triangles"]
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        rest = np.linalg.norm(o["flat"][e[:, 0]] - o["flat"][e[:, 1]], axis=1)
        cur = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        return float((cur / np.maximum(rest, 1e-12)).max() - 1.0)

    def strap_tension(self, name: str) -> float:
        """Axial tension in a strap [N], from the mean stretch of its lengthwise edges.

        Uses the material's membrane stiffness, so it is the force the strap
        carries: a hanging buckle's weight shows up here.
        """
        o = self.objects[name]
        if o["kind"] != "strap":
            raise ValueError(f"{name!r} is not a strap")
        p = self.positions(name)
        uv = o["rest_uv"]
        t = o["triangles"]
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        d = uv[e[:, 1]] - uv[e[:, 0]]
        along = np.abs(d[:, 0]) < 1e-9  # edges parallel to the strap
        e = e[along]
        rest = np.abs(d[along, 1])
        strain = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / rest - 1.0
        width = float(uv[:, 0].max() - uv[:, 0].min())
        return float(o["stretch"] * width * strain.mean())

    def seam_gap(self, name: str) -> float:
        """Largest distance between two sewn points (0 once a garment is fully sewn)."""
        pairs = self.objects[name].get("seam_pairs")
        if pairs is None or not len(pairs):
            return 0.0
        x = self.state_0.particle_q.numpy()
        return float(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).max())

    def attachment_error(self) -> float:
        """Largest distance between an attached particle and its anchor on the body [m]."""
        if not self.attachment_records:
            return 0.0
        x = self.state_0.particle_q.numpy()
        q = self.state_0.body_q.numpy()
        worst = 0.0
        for i, body, local in self.attachment_records:
            t = q[body]
            anchor = _rotate(t[3:], np.array(local)) + t[:3]
            worst = max(worst, float(np.linalg.norm(x[i] - anchor)))
        return worst

    def hardware_names(self) -> list[str]:
        return [h.name for h in self.hardware]

    def hardware_transform(self, name: str) -> np.ndarray:
        return self.state_0.body_q.numpy()[self.body_of[name]]

    def hardware_mass(self, name: str) -> float:
        return float(self.model.body_mass.numpy()[self.body_of[name]])


__all__ = ["BACKENDS", "BackendUnavailable", "ClothSolver", "Hardware", "backend_available"]


def cloth_surface(objects: dict, x: np.ndarray, v: np.ndarray):
    """Garments and straps of a cloth solver's ``objects`` concatenated into one mesh (see ``surface``); snap
    triangles, hardware, colliders and helper objects (names starting "__") are left out."""
    P, V, T, H = [], [], [], []
    off = 0
    for name, o in objects.items():
        if o.get("kind") not in ("garment", "strap") or name.startswith("__"):
            continue
        s, c = o["start"], o["count"]
        tri = np.asarray(o["triangles"], np.int64)
        P.append(np.asarray(x[s:s + c], np.float64))
        V.append(np.asarray(v[s:s + c], np.float64))
        T.append(tri + off)
        H.append(np.full(len(tri), float(o["thickness"])))
        off += c
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0)
    return np.concatenate(P), np.concatenate(V), np.concatenate(T), np.concatenate(H)
