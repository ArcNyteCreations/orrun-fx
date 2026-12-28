# SPDX-License-Identifier: GPL-3.0-or-later
"""A scene's garments, straps and garment hardware, built for the cloth solver (cloth_unified.UnifiedClothSolver).

One solver owns every garment, strap and hardware piece tagged with its name and solves them together, so a heavy buckle
and the strap it hangs from push on each other inside the same solve.

Materials: every panel, strap and hardware piece names a material from ``orrunfx.cloth.materials``. Sheet stiffness is per
unit area and bending rigidity is converted per edge from the flat rest mesh, so a material behaves the same at any mesh
resolution.

Coupling: colliders of other solvers (rigid boxes, broken pieces, animated boxes) are mirrored as bodies that move on with
the velocity they were given between two handovers; the contact forces the cloth puts on each are averaged over that time
and sent back. Attachments to colliders are one way: the collider drives the cloth."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..cloth import materials as mats
from ..cloth.hardware import contact_boxes, hardware_boxes, mesh_surface
from ..cloth.hero import vertex_normals
from ..cloth.closures import interfaced
from ..cloth.layers import box_obstacle, check_layers, lay_over, tube_cores, vertex_layers
from ..cloth.pattern import (
    build_garment,
    check_path,
    clipped,
    euler_matrix,
    folded_rest,
    lay_strap,
    nearest_in_panel,
    parse_point,
    path_at,
    place,
    shrunk,
    strap_length,
    strip_mesh,
)
from ..cloth.stitching import seam_rest, seam_stiffness
from ..cloth.walkers import Walker
from ..coupling.interfaces import BoxColliders, FieldColliders, ForceBatch, moving_near
from ..scene.scene import AnimatedBox, Attachment, Garment, RigidBox, Scene, Strap
from ..solid.build import ACTIVE, UPRIGHT, SceneBuilder, SceneModel, host, mesh_edges, quat_of, triangle_rest
from ..solid.model import _angles, quat_matrix, quat_mul
from ..solid.rigid import quat_from_rotvec

SEWN = 0.7  # of the sewing time, and the seams are closed
WALL = 0.1  # half thickness of a tank's walls [m]
SEW_DAMPING = 600.0  # 1/s, velocity damping while sewing: nothing grips yet, and a tight layer under it would shoot cloth along the body
DART_STIFFNESS = 2.0e3  # N/m per dart point while sewing (as a seam's default)
INTERFACED = 25.0  # how many times stiffer against bending cloth is with a tailor's interfacing behind it (suiting on hair canvas)
AT_HAND = 0.05  # m: hardware nearer than this to cloth that is being put on goes where that cloth goes
RUBBLE_CELLS = 24  # along the longest side of a breakable's piece: there can be hundreds, all convex
UNEVEN = 2.0e-5  # m: no cloth is laid out flatter than this. Perfectly flat, a flag held at one side would stand out like a board
BOW = 2.0e-3  # how far a flat darted panel starts out of flat, as a share of its half size


def grain_scale(m, fold) -> float:
    """How much stiffer than ``m.bend`` the fabric folds across a line that runs along ``fold`` in the pattern: a fold line
    along the warp (v) bends the weft (u) threads."""
    if m.bend_weft_scale == m.bend_warp_scale:
        return float(m.bend_weft_scale)
    u, v = float(fold[0]) ** 2, float(fold[1]) ** 2
    return (m.bend_weft_scale * v + m.bend_warp_scale * u) / max(u + v, 1e-30)


class ClothScene:
    """The scene side of the cloth solver: what it is made of, how it is sewn, what it touches, what others read of it."""

    ckpt_borrowed = ("_wind",)  # the scene's force objects, shared by its solvers (core/checkpoint.py)
    model: SceneModel
    worn_bodies: dict = {}  # people in sewn outfits (cloth_bodies.Body)
    state_0: Any  # particle_q, particle_qd, body_q, body_qd

    def __init__(self, name: str = "cloth", substeps: int = 24, air_drag: float = 1.0):
        self.name = name
        self.substeps = substeps
        # Linear air resistance [N s / m^3]: force per unit area per unit speed against the cloth face. Without it cloth
        # swings as if in a vacuum.
        self.air_drag = air_drag
        self._fields: dict[str, FieldColliders] = {}  # field parts (FS4), one way
        self._field_version: dict[str, int] = {}

    # -- build ---------------------------------------------------------------------------------------------------

    def build(self, scene: Scene, device: str) -> None:
        self.scene = scene
        b = SceneBuilder()
        self._add_statics(b, scene)

        # mirrors of colliders owned by solvers coupled into this one
        sources = {r["source"] for r in scene.coupling if r["target"] == self.name}
        self.mirror_ids: dict[str, list[int]] = {}
        self.body_of: dict[str, int] = {}
        for o in scene.colliders():
            if o.solver == self.name or o.solver not in sources:
                continue
            at, turn = self._initial_pose(o)
            body = b.body(at, turn)
            b.box(body, o.half_extents)
            self.mirror_ids.setdefault(o.solver, []).append(body)
            self.body_of[o.name] = body
        self._mirror_pieces(b, scene, sources)

        from ..cloth.worn import starts
        from .cloth_bodies import body_frames, character_bodies

        self.starts = starts(scene)  # outfits fitted to people: their pieces start as they were draped
        self.worn_bodies, self.bodies, self.used = {}, {}, {}
        self._walkers: dict[str, Walker] = {}  # bodies that change shape through the shot
        self._on_walkers: dict[int, str] = {}  # hold -> the walker it rides
        for mc in scene.mesh_colliders:
            if mc.solver != self.name:
                continue
            times, frames, tris, mu = body_frames(mc)
            if len(times) > 1:
                self._walkers[mc.name] = Walker(times, frames, tris, mu)
            else:
                b.mesh(-1, frames[0], tris, mu)
        if "character" in sources:  # a character that holds still (rule character -> cloth)
            from .character import character_frames

            # who wears a sewn outfit is posed ahead of time, with room for the cloth in the folds of their skin
            dressed = {r["character"] for r in scene.outfits} | set(getattr(scene, "body_frames", {}))
            self.worn_bodies = character_bodies(scene, dressed, float(scene.settings.fps), device) if dressed else {}
            self.bodies = {n: (w.times, w.frames, w.triangles, w.friction) for n, w in self.worn_bodies.items()}
            self.used = {n: w.used for n, w in self.worn_bodies.items()}
            for name, body in self.worn_bodies.items():
                self._walkers[name] = Walker(body.times, body.frames, body.triangles, body.friction)
            for c in scene.characters:
                if c.name not in self.worn_bodies and not self.takes_live(c):
                    _, frames, tris, mu = character_frames(c, float(scene.settings.fps), device)
                    b.mesh(-1, frames[-1], tris, mu)

        # hair volumes (two-way hair, rule cloth <-> hair lagged): a closed shell round each Hair Object's fibres,
        # moved at every handover (set_volume_collider), so the cloth rests on the hair (#365). It starts as the
        # groom's own shell; the hair hands over its live one before the first step.
        self._hair_volumes: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # points, triangles
        lagged_to = {r["target"] for r in scene.coupling
                     if r["source"] == self.name and r.get("mode", "lagged") == "lagged"}
        for h in scene.hair:
            if h.solver in lagged_to and h.cloth_rests_on_hair:
                from ..hair import cooked
                from ..hair.hull import HairHull, roots_centre

                got = cooked.get(h.groom)
                if got is None:
                    continue  # no groom cooked: the hair solver refuses the scene itself
                st = got[0]
                P = np.asarray(st.points, np.float64).reshape(len(st), -1, 3)
                hull = HairHull()
                self._hair_volumes[h.name] = (hull.points(P, *roots_centre(P[:, 0])), hull.triangles)

        # hardware: rigid pieces solved with the cloth; a fixed one keeps its pose, as if riveted to something solid
        garments = [replace(g, sew_time=0.0) if g.name in self.starts else g for g in scene.garments if g.solver == self.name]
        meshes = self._stacked_garments(scene, garments)
        self.hardware = self._carried([replace(h, **self.starts[h.name]) if h.name in self.starts else h
                                       for h in scene.hardware if h.solver == self.name], garments, meshes)
        for h in self.hardware:
            m = mats.rigid(h.material)
            body = b.body(h.position, quat_of(euler_matrix(h.rotation)))
            density = h.density or m.density
            if h.shape == "mesh":  # a modeled piece collides with its own surface, as a solid
                b.mesh(body, *mesh_surface(h), m.friction, density)
            else:  # a frame is its bars, one body
                for (centre, half), (_, meets) in zip(hardware_boxes(h), contact_boxes(h), strict=True):
                    b.box(body, half, centre, mu=m.friction, density=density, meets=meets)
            self.body_of[h.name] = body

        # sheets: garments and straps
        self.objects: dict[str, dict] = {}
        self._buckling: list[np.ndarray] = []  # per sheet, per bending edge: the share of stiffness lost past an angle, that angle
        self.attachment_records: list[tuple[int, int, tuple]] = []  # (particle, body, body-local point)
        self._springs: list[tuple[int, int]] = []
        self._timed: list[dict] = []  # pins that let go, or follow a path (drags)
        self._spring_rest: list[float] = []  # where each seam spring ends up (a laced seam keeps its gap)
        self._locks: list[tuple[int, int, float]] = []  # mail: from which triangle, how many, the most they stretch
        self._straight: list[tuple[np.ndarray, float, float]] = []  # woven cloth: triangles, from which size on it stiffens, by how much [N/m]
        self._slides: dict[int, np.ndarray] = {}  # hold -> how far from its place it starts, drawn there while sewing
        self._ride_goals: dict[int, np.ndarray] = {}  # hold on a walker -> where on the body it belongs
        self._sew_for = max((g.sew_time for g in garments), default=0.0)
        for g in garments:
            self._add_garment(b, g, meshes[g.name])
        for s in scene.straps:
            if s.solver == self.name:
                self._add_strap(b, s)
        for a in scene.attachments:
            if a.object in self.objects:
                self._attach(b, a)

        self.model = b.finish()
        if self._springs:
            x0, sp = self.model.particle_q, np.array(self._springs)
            self._seam_gap0 = np.linalg.norm(x0[sp[:, 0]] - x0[sp[:, 1]], axis=1).astype(np.float32)
            self._seam_gap1 = np.array(self._spring_rest, np.float32)
        self.friction = 0.5
        self.gravity = tuple(scene.settings.gravity)
        # Sewing phase (as in Marvelous Designer): contact is frictionless until the seams have closed,
        # otherwise friction against the body locks the panels apart.
        self.sew_time = max((g.sew_time for g in garments), default=0.0) if (
            self._springs or self._slides or any(o.get("put_on") for o in self.objects.values())) else 0.0
        nb = self.model.body_count
        self._mirrors = np.array(sorted(i for ids in self.mirror_ids.values() for i in ids), np.int64)
        self._base_q, self._base_qd = np.array(self.model.body_q), np.zeros((nb, 6), np.float32)
        self._acc_f, self._acc_t = np.zeros((nb, 3)), np.zeros((nb, 3))
        self.sleep_on = bool(getattr(scene.settings, "sleep", False))
        self._flags0 = np.array(self.model.particle_flags) if self.model.particle_count else None
        self.reset()

    @staticmethod
    def _add_statics(b: SceneBuilder, scene: Scene) -> None:
        """What always stands: the tank, or the ground."""
        if scene.tank is None:
            b.ground(scene.ground_height(), 0.5)
            return
        lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
        c, h, w = (lo + hi) / 2, (hi - lo) / 2, WALL
        b.box(-1, (h[0] + 2 * w, h[1] + 2 * w, w), (c[0], c[1], lo[2] - w))
        for x in (lo[0] - w, hi[0] + w):
            b.box(-1, (w, h[1] + 2 * w, h[2]), (x, c[1], c[2]))
        for y in (lo[1] - w, hi[1] + w):
            b.box(-1, (h[0], w, h[2]), (c[0], y, c[2]))

    def _mirror_pieces(self, b: SceneBuilder, scene: Scene, sources: set) -> None:
        """Breakable pieces of a coupled rigid solver, with their real convex shapes, in the rigid solver's body order (its
        boxes, then each breakable's pieces)."""
        from ..destruction import build as D

        for br in getattr(scene, "breakables", []):
            if br.solver not in sources or br.solver == self.name:
                continue
            for p in D.break_up(br).pieces:
                body = b.body(p.centre)
                b.mesh(body, p.hull_vertices, p.hull_faces, cells=RUBBLE_CELLS)
                self.mirror_ids.setdefault(br.solver, []).append(body)
                self.body_of[f"{br.name}/{p.index}"] = body

    @staticmethod
    def _initial_pose(o):
        if isinstance(o, AnimatedBox):
            from .animated import sample

            return sample(o, 0.0)
        return o.position, o.start_turn() if isinstance(o, RigidBox) else UPRIGHT

    def _add_sheet(self, b, name, kind, rest_uv, flat, placed, tris, tri_mat, panel_ranges=None, edges=None, offset=0.0, item=None, bent=None, faced=None):
        """Add one sheet object. ``flat`` positions give the rest shape; ``placed`` the start pose; ``bent`` the shape its folds
        rest in, if not flat; ``faced`` the points with interfacing behind them."""
        start = len(b.particle_q)
        n = len(flat)
        tears = item is not None and (item.tear > 0 or bool(item.cut_by.strip()))
        p0 = flat[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(flat[tris[:, 1]] - p0, flat[tris[:, 2]] - p0), axis=1)
        mass = np.zeros(n)
        half: np.ndarray = np.zeros(n)
        for t, (tri, m) in enumerate(zip(tris, tri_mat, strict=True)):
            mass[tri] += m.areal_density * area[t] / 3.0
            half[tri] = np.maximum(half[tri], 0.5 * m.thickness)
        radius = half + offset  # contact offset: kept this much further from the rest, not from itself (seams close)
        b.particles(flat, mass, radius, own=half, sheet=start)
        if tears:  # points for its rips to split into, out of play until then
            b.particles(np.repeat(flat[:1], n, 0), np.zeros(n), np.full(n, radius.max()), flags=0, own=half.max(), sheet=start)
        for m in set(tri_mat):
            mats.check_bending(m)
        g = tris + start
        b.triangles(g, [(*mats.membrane_lame(m), m.damping) for m in tri_mat])

        # bending: discrete shells, k_edge = 6 D L / (A1 + A2) so stiffness is resolution independent
        e = mesh_edges(g)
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
                if faced is not None and faced[v0 - start] and faced[v1 - start]:
                    D *= INTERFACED
                ke.append(6.0 * D * L / a_sum if (o0 >= 0 and o1 >= 0 and a_sum > 0) else 0.0)
                kd.append(float(np.mean([tri_mat[t].damping for t in ts])) if ts else 0.0)
                lost = 1.0 - float(np.mean([tri_mat[t].buckle_ratio for t in ts])) if ts else 0.0
                curve = float(np.mean([tri_mat[t].buckle_curvature for t in ts])) if ts else 0.0
                buckling.append((lost, curve * 2.0 * a_sum / (3.0 * max(L, 1e-9))))  # what a fold turns by at that curvature
            self._buckling.append(np.array(buckling, np.float32).reshape(-1, 2))
            rest = None
            if bent is not None:
                inner = (e[:, 0] >= 0) & (e[:, 1] >= 0)
                rest = np.zeros(len(e))
                rest[inner] = _angles(np.asarray(bent, float), e[inner] - start)
            b.edges(e, np.stack([ke, kd], 1), rest)
        # start pose (may be curved); the rest shape stays flat
        placed = np.array(placed, float)
        laid = placed.copy()
        if name not in self.starts:
            placed += UNEVEN * vertex_normals(placed, tris) * np.random.default_rng(0).uniform(-1.0, 1.0, (n, 1))
        b.particle_q[start : start + n] = placed.tolist()
        thick = max(m.thickness for m in tri_mat)
        stretch = float(np.mean([m.stretch for m in tri_mat]))
        self.objects[name] = {
            "kind": kind,
            "start": start,
            "count": n,
            "triangles": tris.copy(),
            "rest_uv": rest_uv,
            "flat": flat,
            "laid": laid,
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
                "longest": float(np.linalg.norm(e, axis=2).max()), "density": np.array([m.areal_density for m in tri_mat])[triangle_rest(flat, tris)[1] > 0],
                "cut_by": tuple(x.strip() for x in item.cut_by.split(",") if x.strip())}
        return start

    def _stacked_garments(self, scene: Scene, garments: list[Garment]) -> dict:
        """Each garment meshed and placed, higher layers pushed out clear of the lower ones, and what is put on now clear of what is
        worn."""
        from .cloth_bodies import body_frames

        check_layers(garments)
        meshes = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in garments}
        for g in garments:
            if g.name in self.starts:
                meshes[g.name].positions = self._worn_start(g.name, len(meshes[g.name].positions))
        obstacles = [(body.frames[0], body.triangles) for body in self.worn_bodies.values()]
        for mc in scene.mesh_colliders:
            if mc.solver == self.name:
                _, frames, tris, _ = body_frames(mc)
                obstacles.append((frames[0], tris))
        for o in scene.colliders():
            pos, rot = self._initial_pose(o)
            obstacles.append(box_obstacle(np.array(pos, float), o.half_extents, quat_matrix(rot)))
        sheets = [{"name": g.name, "positions": meshes[g.name].positions, "triangles": meshes[g.name].triangles,
                   "rest": np.column_stack([meshes[g.name].rest, 1e3 * np.asarray(meshes[g.name].vertex_panel)]),  # (panels far from each other)
                   "layers": vertex_layers(g, meshes[g.name].vertex_panel) + 10 * (g.name not in self.starts), "resolution": g.resolution,
                   "offset": g.contact_offset, "worn": g.name in self.starts,
                   "cores": tube_cores(g, meshes[g.name])} for g in garments]  # fmt: skip
        self.layer_push = lay_over(sheets, obstacles)
        return meshes

    def _worn_start(self, name: str, count: int) -> np.ndarray:
        """A fitted piece as it was draped. (Its fitting ended on the very skin the shot starts with, so it lies clear of it.)"""
        x = self.starts[name]["points"]
        if len(x) != count:
            raise ValueError(f"{name!r} was cut differently since it was fitted: run Fit Outfit again")
        return x

    def _carried(self, hardware: list, garments: list[Garment], meshes: dict) -> list:
        """The hardware, with what is put on now moved along with the cloth it lies at: a belt laid out wider takes its buckle with it."""
        moved = [g for g in garments if g.name not in self.starts and self.layer_push.get(g.name, 0.0) > 0]
        if not self.starts or not moved:
            return hardware
        cut = np.concatenate([build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners).positions for g in moved])
        by = np.concatenate([meshes[g.name].positions for g in moved]) - cut
        out = []
        for h in hardware:
            if h.name not in self.starts and not h.keys:
                far = np.linalg.norm(cut - np.asarray(h.position, float), axis=1)
                if far.min() < AT_HAND:
                    h = replace(h, position=tuple((np.asarray(h.position, float) + by[far < far.min() + 0.01].mean(axis=0)).tolist()))
            out.append(h)
        return out

    def _add_garment(self, b, g: Garment, gm=None) -> None:
        if g.pressure < 0:
            raise ValueError(f"garment {g.name!r}: pressure must not be negative")
        gm = gm if gm is not None else build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        cut_uv = gm.rest.copy()  # pattern metres as cut, for "panel@u,v" points
        fabrics = [mats.of_panel(p) for p in g.panels]
        lock = max(f.lock for f in fabrics)
        if lock:
            if any(f.lock != lock for f in fabrics):
                raise ValueError("mail and cloth can't share one garment: cut the mail as a piece of its own")
            if g.pressure or g.shrink_weft != 1.0 or g.shrink_warp != 1.0:
                raise ValueError(f"garment {g.name!r}: mail has no shrink or pressure")
            # it rests opened as far as its rings let it, and closes from there almost freely
            gm.rest = gm.rest * np.array([(f.open_weft, f.open_warp) for f in fabrics])[np.asarray(gm.vertex_panel)]
        if g.shrink_weft != 1.0 or g.shrink_warp != 1.0:
            # the rest shape is fixed at build: the garment starts already shrunk
            gm.rest = shrunk(gm, g, clipped(gm, g, self.scene))
        flat = np.zeros_like(gm.positions)
        ranges = {}
        offs = gm.panel_offset + [len(gm.rest)]
        for i, p in enumerate(g.panels):
            lo, hi = offs[i], offs[i + 1]
            flat[lo:hi] = place(gm.rest[lo:hi], p.position, p.rotation, 0.0)
            ranges[p.name] = (lo, hi)
        bent = None
        if any(gm.panel_folds):
            bent = np.concatenate([folded_rest(gm.rest[lo:hi], gm.panel_folds[i]) for i, (lo, hi) in enumerate(ranges.values())])
        tri_mat = [fabrics[i] for i in gm.tri_panel]
        edges = {g.panels[i].name: gm.panel_edges[i] for i in range(len(g.panels))}
        whole = triangle_rest(flat, np.asarray(gm.triangles))[1] > 0  # (one without an area is left out: SceneBuilder.triangles)
        if lock:
            self._locks.append((len(b.tri), int(whole.sum()), 1.0 + lock))
        for i, f in enumerate(fabrics):
            if f.straight > 0.0 and not f.lock:
                own = len(b.tri) + np.flatnonzero(np.asarray(gm.tri_panel)[whole] == i)
                self._straight.append((own, 1.0 + f.straight, (mats.STIFFENS - 1.0) * f.stretch))
        start = self._add_sheet(b, g.name, "garment", gm.rest, flat, self._bowed(g, gm, ranges), gm.triangles, tri_mat, ranges, edges,
                                offset=g.contact_offset, item=g, bent=bent, faced=interfaced(g, gm) if g.interfacing and not lock else None)  # fmt: skip
        rest = seam_rest(g, gm, 0.0)  # laced seams stay their gap apart
        for i, ((a, c), si) in enumerate(zip(gm.seam_pairs, gm.seam_of_pair, strict=True)):
            # critically damped seam springs: seams close without snapping the panels around
            joins = g.seams + g.tacks
            if si < len(g.seams):
                k = seam_stiffness(g.seams[si])  # a stitch style sets it unless the seam does
            else:
                k = float(joins[si].stiffness) if si < len(joins) else DART_STIFFNESS  # darts come after the tacks
            m_pair = 0.5 * (b.particle_mass[int(a) + start] + b.particle_mass[int(c) + start])
            b.join(int(a) + start, int(c) + start, k, 2.0 * math.sqrt(k * max(m_pair, 1e-9)))
            self._springs.append((int(a) + start, int(c) + start))
            self._spring_rest.append(0.0 if rest is None else float(rest[i]))
        self.objects[g.name]["pressure"] = float(g.pressure)
        self.objects[g.name]["seam_pairs"] = gm.seam_pairs + start
        # a belt laid round the body has no seams, yet it is put on like the rest: held calm, its buckle weightless
        self.objects[g.name]["put_on"] = g.sew_time > 0 and (len(gm.seam_pairs) > 0 or any(q.path for q in g.panels))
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
        pos = flat = lay_strap(s, m.uv)
        if s.name in self.starts:
            pos = self._worn_start(s.name, len(m.uv))
        tri_mat = [mats.sheet(s.material)] * len(m.triangles)
        edges = {"start": m.edges[0], "end": m.edges[2], "right": m.edges[1], "left": m.edges[3]}
        self._add_sheet(b, s.name, "strap", m.uv, flat, pos, m.triangles, tri_mat, edges=edges, item=s)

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
            body = b.body(path_at(path, 0.0))
            k = math.inf if a.stiffness is None else float(a.stiffness)
            held = [b.hold(i, body, (0.0, 0.0, 0.0), k) for i in ids]
            self._timed.append({"att": held, "path": path, "release": a.release})
            return
        if a.release is not None and a.release <= 0:
            raise ValueError(f"attachment {a.object} {a.where}: release must be after 0 s")
        timed = a.release is not None
        o = self.objects[a.object]
        for i in ids:  # held points lie exactly where they were put: a clamp only 0.02 mm uneven tilts a stiff strap's end by 0.3 mm
            b.particle_q[i] = o["laid"][i - o["start"]].tolist()
        slides = self._slide_of(a, ids)
        if a.target == "world" or still_body or a.target in self.worn_bodies:
            if a.stiffness is None and not timed and a.target not in self._walkers:
                for i in ids:
                    b.particle_mass[i] = 0.0
                    b.particle_flags[i] = b.particle_flags[i] & ~ACTIVE
                return
            anchor = self.body_of.get("__world__")
            if anchor is None:
                anchor = b.body()
                self.body_of["__world__"] = anchor
            body, xf = anchor, (np.zeros(3), np.eye(3))
        elif a.target in self.body_of:
            body = self.body_of[a.target]
            tq = b.body_q[body]
            xf = (np.array(tq[:3], float), quat_matrix(tq[3:]))
        else:
            raise ValueError(
                f"attachment target {a.target!r} is not 'world', hardware of this solver, or a collider coupled into it"
            )
        k = math.inf if a.stiffness is None else float(a.stiffness)
        held = []
        for i in ids:
            p = np.array(b.particle_q[i], float)
            local = xf[1].T @ (p - xf[0])
            goal = local if slides is None else slides(local)
            held.append(b.hold(i, body, goal, k))
            if slides is not None:
                self._slides[held[-1]] = local - goal
            if a.target in self._walkers:
                self._on_walkers[held[-1]] = a.target
                self._ride_goals[held[-1]] = goal
            if a.target in self._walkers or slides is not None:
                continue
            self.attachment_records.append((i, body, tuple(local.tolist())))
        if timed:  # lets go at its release time
            self._timed.append({"att": held, "path": None, "release": a.release})

    def _slide_of(self, a: Attachment, ids: list[int]):
        """Where in its holder's frame an attachment's points are drawn to while the clothes are sewn (``slide_to``, ``gather``), as a
        function of where they start there. None: they stay where they are."""
        if a.object in self.starts or (a.slide_to is None and a.gather == 1.0) or a.target == "world":
            return None
        if self._sew_for <= 0:
            raise ValueError("a sliding or gathered attachment needs a garment with a sewing time to slide in")
        if a.slide_to is None:
            if not 0.3 <= a.gather <= 1.0:
                raise ValueError(f"attachment gather {a.gather} is outside 0.3 to 1.0")
            return lambda local: local * np.array([a.gather, a.gather, 1.0])
        if len(ids) != 1:
            raise ValueError("slide_to moves one pinned point: attach it with 'panel:edge:k'")
        person = next((c for c in self.scene.characters if c.name == a.target), None)
        goal = np.asarray(a.slide_to, float) + (np.asarray(person.position, float) if person is not None else 0.0)
        return lambda local: goal

    # -- SolverAdapter -------------------------------------------------------------------
    def reset(self) -> None:
        m = self.model
        self.state_0 = SimpleNamespace(particle_q=host(m.particle_q), particle_qd=host(np.zeros((m.particle_count, 3))),
                                       body_q=host(m.body_q), body_qd=host(np.zeros((m.body_count, 6))))
        for h in self.hardware:
            self.state_0.body_qd[self.body_of[h.name], :3] = h.velocity
        self._base_q[:], self._base_qd[:] = m.body_q, 0.0
        self._tau = 0.0
        self.time = 0.0
        self._sewing: bool | None = None
        self._sew_done = False
        self._acc_f[:] = self._acc_t[:] = 0.0
        self._acc_steps = {k: 0 for k in self.mirror_ids}
        self._sleep_reset()

    # -- sleeping garments (docs/SPARSE_SOLVERS.md) ----------------------------------------------
    SLEEP_SPEED = 2.0e-3  # m/s: a piece none of whose vertices moves faster counts as still
    VOLUME_WAKE = 1.0e-3  # m a hair volume under sleeping cloth may shift before the cloth wakes
    QUIET_TIME = 0.5  # s still before a piece sleeps

    def _sleep_reset(self) -> None:
        self.frozen: dict[str, np.ndarray] = {}  # pieces dormant off screen (core/activity.py): saved velocities
        self.frozen_frames = 0
        self.asleep = {n: False for n in self.objects}
        self._quiet = {n: 0.0 for n in self.objects}
        self._last_reaction = {}
        self.frames_asleep = 0
        self._last_x: np.ndarray | None = None  # the points at the end of the last frame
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
        with every piece its bounds touch: its vertices are marked inactive. Anything moving in this solver (a collider mirror, hardware) or a moving piece
        reaching it wakes it at the next frame. Moving air (a gas field) keeps everything awake."""
        if not self.sleep_on or self.sewing or not self.objects or self._flags0 is None:
            return
        self.frames_asleep += sum(self.asleep.values())
        x = self.state_0.particle_q
        v = self.state_0.particle_qd
        names = list(self.objects)
        rng = [(self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]) for n in names]
        moved = v if self._last_x is None else (x - self._last_x) / frame_dt  # over the frame: one substep's jerk is no motion
        self._last_x = np.array(x)
        speed = np.array([np.linalg.norm(moved[a:b], axis=1).max() if b > a else 0.0 for a, b in rng])
        lo = np.array([x[a:b].min(0) for a, b in rng]) - 0.01
        hi = np.array([x[a:b].max(0) for a, b in rng]) + 0.01
        moving_world = getattr(self, "_gas_field", None) is not None
        if self.model.body_count:  # hardware solved here (mirrors of other solvers' colliders wake at handovers)
            qd = self.state_0.body_qd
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
                flags = self.model.particle_flags if flags is None else flags
                a, b = self.objects[m]["start"], self.objects[m]["start"] + self.objects[m]["count"]
                if want:
                    flags[a:b] = self._flags0[a:b] & ~ACTIVE
                    v[a:b] = 0.0
                else:
                    flags[a:b] = self._flags0[a:b]
                    self._quiet[m] = 0.0
                self.asleep[m] = want
        if flags is not None:
            self.model.particle_flags.assign(flags)
            self.state_0.particle_qd.assign(v)

    def _pieces(self) -> list[str]:
        return [n for n, o in self.objects.items() if o.get("kind") in ("garment", "strap") and not n.startswith("__")]

    def _hold_frozen(self, flags: np.ndarray) -> np.ndarray:
        """``flags`` with frozen pieces' vertices inactive."""
        for n in self.frozen:
            a, b = self.objects[n]["start"], self.objects[n]["start"] + self.objects[n]["count"]
            flags[a:b] &= ~ACTIVE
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
        x, v = self.state_0.particle_q, self.state_0.particle_qd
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
        v = self.state_0.particle_qd
        flags = self.model.particle_flags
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
        u = 1.0 if self.sew_time <= 0 else min(1.0, self.time / (SEWN * self.sew_time))
        if u >= 1.0 and self._sew_done:
            return
        self.model.spring_rest_length.assign(self._seam_gap0 * (1.0 - u) + self._seam_gap1 * u)
        self._sew_done = u >= 1.0

    def stats(self) -> dict:
        # a cloth solver holding only hardware (or nothing yet) has no particle array (ui-stress seed 30015)
        q = self.state_0.particle_q
        x = q.numpy() if q is not None else np.zeros((0, 3), np.float32)
        out = {"sewing": self.sewing, "objects": {}, "hardware": {}}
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
                "min_z": float(np.min(p[:, 2])),
                "centroid": p.mean(0).tolist(),
                "max_stretch": self.max_stretch(name),
            }
            if o["kind"] == "garment":
                out["objects"][name]["seam_gap"] = self.seam_gap(name)
            else:
                out["objects"][name]["tension"] = self.strap_tension(name)
        if self.hardware:
            q = self.state_0.body_q
            for h in self.hardware:
                i = self.body_of[h.name]
                out["hardware"][h.name] = {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()}
        return out

    # -- coupling ---------------------------------------------------------------------------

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
        ids = self.mirror_ids.get(source)
        if ids is None:
            return
        if colliders.late:  # pieces that broke again: cloth meets the first ones only, and not where one is gone
            colliders = colliders.first_only()
        if colliders.count != len(ids):
            raise ValueError(f"{source}: expected {len(ids)} colliders, got {colliders.count}")
        if self.sleep_on and any(self.asleep.values()):
            # a collider moving towards sleeping cloth wakes it at this handover, not at the frame's end
            x = self.state_0.particle_q
            if moving_near(colliders, (x.min(0), x.max(0)), self.SLEEP_SPEED, 2.0 / self.scene.settings.fps):
                self._wake_all()
        self._base_q[ids] = colliders.transform.numpy().reshape(-1, 7)
        self._base_qd[ids] = colliders.velocity.numpy().reshape(-1, 6)
        self._tau = 0.0

    def _drive(self) -> None:
        """Move the mirrored colliders on with the velocity they were given."""
        i = self._mirrors
        if not len(i):
            return
        q, qd = self._base_q[i].astype(float), self._base_qd[i]
        for k, at, v in zip(i, q, qd.astype(float) * self._tau, strict=True):
            self.state_0.body_q[k] = *(at[:3] + v[:3]), *quat_mul(quat_from_rotvec(v[3:]), at[3:])
        self.state_0.body_qd[i] = qd

    def _force_rows(self, field) -> np.ndarray:
        """The row of weights of each particle, by the garment or strap it belongs to."""
        model: Any = self.model
        out = np.zeros(model.particle_count, np.int64)
        for name, o in self.objects.items():
            if o.get("kind") in ("garment", "strap"):
                out[o["start"] : o["start"] + o["count"]] = field.row(name)
        return out

    def _surface_points(self) -> np.ndarray:
        """The particles of ``surface()``'s points, in its order."""
        if getattr(self, "_surface_ids", None) is None:
            ids = [np.arange(o["start"], o["start"] + o["count"]) for n, o in self.objects.items()
                   if o.get("kind") in ("garment", "strap") and not n.startswith("__")]  # fmt: skip
            self._surface_ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        return self._surface_ids

    def set_surface_forces(self, source: str, forces) -> None:
        """Forces [N] from another solver on the cloth surface, one per point of ``surface()`` (garment and strap
        vertices, same order), applied as a lagged external force at every substep until the next handover
        (hair pushing a hood out of it). An empty or None ``forces`` clears that source's."""
        if not hasattr(self, "_surface_forces"):
            self._surface_forces: dict[str, np.ndarray] = {}
        if forces is None or len(forces) == 0:
            self._surface_forces.pop(source, None)
            return
        f = np.array(forces.numpy() if hasattr(forces, "numpy") else forces, np.float32).reshape(-1, 3)
        n = len(self._surface_points())
        if len(f) != n:
            raise ValueError(f"{source}: expected {n} surface forces (one per surface point), got {len(f)}")
        if self.sleep_on and any(self.asleep.values()) and float(np.abs(f).max(initial=0.0)) > 1e-6:
            self._wake_all()  # pushed: sleeping cloth wakes at this handover
        self._surface_forces[source] = f

    def reaction_forces(self, source: str) -> ForceBatch | None:
        ids = self.mirror_ids.get(source)
        if ids is None:
            return None
        steps = self._acc_steps.get(source, 0)
        last = getattr(self, "_last_reaction", {}).get(source)
        if steps == 0 and self._all_asleep() and last is not None:
            return last  # nothing moved: a sleeping garment still rests on what it rested on
        import warp as wp

        push: list[Any] = [wp.array(a[ids] / max(steps, 1), dtype=wp.vec3, device="cpu") for a in (self._acc_f, self._acc_t)]
        self._acc_f[ids] = self._acc_t[ids] = 0.0
        out = ForceBatch(*push)
        self._acc_steps[source] = 0
        self._last_reaction[source] = out
        return out

    # -- data out ---------------------------------------------------------------------------

    def state_arrays(self) -> list:
        """What the engine's NaN guard checks after every frame."""
        st = self.state_0
        return [a for a in (st.particle_q, st.particle_qd, st.body_q, st.body_qd) if a is not None and a.size]

    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.state_0.particle_q
        if name is None:
            return x
        o = self.objects[name]
        return x[o["start"] : o["start"] + o["count"]]

    def velocities(self, name: str) -> np.ndarray:
        o = self.objects[name]
        return np.asarray(self.state_0.particle_qd[o["start"] : o["start"] + o["count"]])

    def triangles(self, name: str) -> np.ndarray:
        return self.objects[name]["triangles"]

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every garment and strap as one mesh for other solvers to collide with (hair under a hood), read
        only: points (V, 3), velocities (V, 3), triangles (F, 3) and each triangle's collision thickness (F,)."""
        return cloth_surface(self.objects, self.state_0.particle_q, self.state_0.particle_qd)

    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q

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
        x = self.state_0.particle_q
        return float(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).max())

    def attachment_error(self) -> float:
        """Largest distance between an attached particle and its anchor on the body [m]."""
        if not self.attachment_records:
            return 0.0
        x = self.state_0.particle_q
        q = self.state_0.body_q
        worst = 0.0
        for i, body, local in self.attachment_records:
            t = q[body]
            anchor = quat_matrix(t[3:]) @ np.array(local) + t[:3]
            worst = max(worst, float(np.linalg.norm(x[i] - anchor)))
        return worst

    def hardware_names(self) -> list[str]:
        return [h.name for h in self.hardware]

    def hardware_transform(self, name: str) -> np.ndarray:
        return self.state_0.body_q[self.body_of[name]]

    def hardware_mass(self, name: str) -> float:
        return float(self.model.body_mass[self.body_of[name]])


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
