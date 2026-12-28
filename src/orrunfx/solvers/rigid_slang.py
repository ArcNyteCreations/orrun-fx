# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid bodies and breakables on the sims' own GPU device (orrunfx/rigid, Slang on Vulkan).

Bodies are ordered: rigid boxes first, then the pieces of each breakable in turn.
Warp arrays appear only where coupled solvers expect them (``colliders``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..coupling.interfaces import BoxColliders, ForceBatch, box_planes, hull_planes
from ..destruction.bonds import FAILURES, KIND_GLUE, Bond, solver_stiffness
from ..destruction.joints import SEAM_KINDS
from ..destruction.rebar import GROUP as REBAR
from ..destruction.rebar import LOOSE, STRETCH
from ..rigid.bonds import BondTable
from ..rigid.core import GONE, MAX_EVENTS, WAITS, Part, Plane, RigidCore
from ..rigid.field_parts import field_statics
from ..rigid.hull import box, convex_hull
from ..rigid.sleep import SlangRigidSleep, island_labels
from ..scene.scene import Scene

WALL = 0.1  # half-thickness of the tank's walls [m]
LIKE_MASSES = 10.0  # heaviest over lightest body up to which a pile needs only half the iterations (a heavy body on a light one more)
FROZEN = 2


class _View:
    """A solver array other code reads (``numpy``) or sets (``assign``), like a Warp array."""

    def __init__(self, get, put=None):
        self.numpy = get
        self.assign = put


class _Glue:
    """The bonds' side of the solver, as the reports read it."""

    def __init__(self, core: RigidCore, table: BondTable):
        self.core, self.table, self.bonds, self.count = core, table, table.bonds, len(table)
        self.body_a, self.body_b = table.a, table.b
        self.stiffness = table.stiffness

    def forces(self) -> np.ndarray:
        """Per bond, in the last substep: tension (N, negative = compression), shear (N), torque (N m)."""
        return self.core.read("bforce")[: 3 * self.count].reshape(-1, 3).astype(float)

    def broken_mask(self) -> np.ndarray:
        return self.core.read("broken", np.int32)[: self.count] != 0

    def break_events(self) -> list[tuple[int, int, str]]:
        """(bond, substep, failure) for every break so far, in the order they happened."""
        n = min(int(self.core.read("counters", np.int32)[0]), MAX_EVENTS)
        ev = self.core.read("events", np.int32)[: 4 * n].reshape(-1, 4)
        return sorted(((int(e[0]), int(e[1]), FAILURES.get(int(e[2]), "?")) for e in ev), key=lambda e: (e[1], e[0]))


def tank_statics(scene, mu: float = 0.5) -> list:
    """The tank's floor and walls, or a ground plane."""
    if scene.tank is None:
        return [Plane((0.0, 0.0, scene.ground_height()), friction=mu)]
    lo, hi = np.array(scene.tank.lo, float), np.array(scene.tank.hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    walls = [((c[0], c[1], lo[2] - WALL), (h[0] + 2 * WALL, h[1] + 2 * WALL, WALL))]
    walls += [((x, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])) for x in (lo[0] - WALL, hi[0] + WALL)]
    walls += [((c[0], y, c[2]), (h[0], WALL, h[2])) for y in (lo[1] - WALL, hi[1] + WALL)]
    return [Part(box(he), np.array(p, float), friction=mu) for p, he in walls]


RIM = 120.0  # how far the floor round a pit goes [m]


def ground_statics(scene) -> list:
    """``tank_statics``, with a pit under ground that a crack runs through (Breakable.fissure): the floor stays all
    round it."""
    from ..destruction.build import pit_of

    pit = pit_of(scene)
    if pit is None:
        return tank_statics(scene)
    xy, tris = pit.rim(np.concatenate(pit.outlines).mean(0), RIM)
    rim = []
    for t in tris:  # each triangle of the floor that is left is a block down to the bottom
        block = convex_hull(np.concatenate([np.column_stack([xy[t], np.full(3, z)]) for z in (pit.bottom, pit.floor)]))
        rim.append(Part(block, block.com))
    return [Plane(point=(0.0, 0.0, pit.bottom)), *rim]


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)


def _motion(o, friction: float) -> dict:
    """What a Part takes of how a solid of the scene moves and meets others."""
    return {"friction": friction, "bounce": o.bounce, "spin": tuple(np.radians(np.asarray(o.spin, float))),
            "damping": (o.move_damping, o.turn_damping)}


def _middle(fr) -> np.ndarray:
    w = np.array([p.volume for p in fr.pieces], float)
    return (np.array([p.centre for p in fr.pieces], float) * w[:, None]).sum(0) / w.sum()


class SlangRigidSolver:
    # follows from the scene and the pieces that broke again, which the core puts back (rigid/breaker.py): there can be
    # more of it in a checkpoint than in a fresh build
    ckpt_borrowed = ("glue", "breaker", "_planes", "_fixed", "_com", "_half", "_radii", "_burn", "_colliders", "_mirrored")

    def __init__(self, name: str = "rigid", substeps: int = 48, iterations: int = 8):
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.model: Any = None
        self.glue: Any = None

    # -- SolverAdapter -----------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        boxes = [o for o in scene.colliders() if o.solver == self.name]
        self.names = [o.name for o in boxes]
        index = {n: i for i, n in enumerate(self.names)}
        parts: list = []
        self._com: Any = []  # centre of mass in the body's reported frame
        half, self._planes = [], []
        for o in boxes:
            weld = getattr(o, "weld", "")
            if weld and (weld not in index or getattr(boxes[index[weld]], "weld", "")):
                raise ValueError(f"rigid box {o.name!r} is welded to {weld!r}, which is not a free rigid box")
            parts.append(Part(box(o.half_extents), np.array(o.position, float), density=o.density, rotation=np.array(o.start_turn()), velocity=o.velocity,
                              asleep=len(parts) if o.asleep else -1, **_motion(o, o.friction)))
            self._com.append(np.zeros(3))
            half.append(list(o.half_extents))
            self._planes.append(box_planes(o.half_extents))
        skip: list = []
        bonds = self._add_breakables(scene, parts, half, skip)
        bonds += self._add_joints(scene, boxes, len(bonds))
        bonds += self._add_rebar(scene, len(bonds))
        self._reported = len(bonds)  # welds come after: they never break and no report counts them
        skip += [(b.a, b.b, k) for k, b in enumerate(bonds) if b.b >= 0 and b.kind == KIND_GLUE and not b.group.startswith(REBAR)]
        skip += self._passing(scene, bonds)
        for i, o in enumerate(boxes):
            if getattr(o, "weld", ""):
                j = index[o.weld]
                mid = 0.5 * (np.array(o.position, float) + np.array(boxes[j].position, float))
                bonds.append(Bond(i, j, mid, np.array([0.0, 0.0, 1.0]), group="weld"))
                skip.append((i, j, -1))
        # the longest step: half where bonds can break (a blow has to travel through the
        # pieces before the next bond is tested, or too few bonds break)
        from ..rigid.breaker import BONDS_PER_BODY, Breaker, room_of

        by_name = {b.name: b for b in scene.breakables}
        again = [(by_name[bb.name], bb) for bb in self.breakables if by_name[bb.name].breaks > 0]
        room = sum(room_of(br, len(bb.fracture.pieces)) for br, bb in again)
        self.max_dt = 1.0 / (24.0 * 24.0 * (2.0 if bonds or room else 1.0))
        n = len(parts)
        mass = np.array([p.density * p.hull.volume for p in parts])
        table = None
        if bonds or room:  # (pieces that break again bring bonds, also where there are none yet)
            table = BondTable(bonds, np.array([p.position for p in parts]), np.array([p.rotation for p in parts]),
                              solver_stiffness(bonds, 1.0 / mass, self.max_dt))
        self._gravity = tuple(float(g) for g in scene.settings.gravity)
        fine, rounds = scene.settings.rigid_substeps, scene.settings.rigid_iterations
        if fine > 0:
            self.max_dt = min(self.max_dt, 1.0 / (scene.settings.fps * fine))
        iterations = rounds or self.iterations
        self._easy = table is None and n > 0 and not (fine or rounds) and bool(mass.max() <= LIKE_MASSES * mass.min())
        if self._easy:
            iterations = max(1, iterations // 2)  # loose bodies of like mass settle in half the rounds
        self.core = RigidCore(parts, ground_statics(scene) + field_statics(scene), table, skip, self._gravity, iterations, room=room,
                              bond_room=BONDS_PER_BODY * room, yields=any(br.bend > 0 for br, _ in again))
        self._com = np.array(self._com, float).reshape(-1, 3)
        self._half = np.array(half, np.float32).reshape(-1, 3)
        self._fixed = (self._com, self._half, list(self._planes))  # of the bodies there are from the start
        self._radii = np.array([np.linalg.norm(p.hull.verts, axis=1).max() for p in parts])
        self.glue = _Glue(self.core, table) if table is not None else None
        self._views()
        self._colliders: Any = None
        self._mirrored = False  # the boxes handed out are where the bodies are now
        self._scene = scene
        self.breaker = None
        self._set_cues(scene, table)
        self._pad()
        self._burn = self._burn_table(self.core.nb)
        self.sleep = SlangRigidSleep(self) if getattr(scene.settings, "sleep", False) and n else None
        self.debris = self._make_debris(scene, table)
        self.shards = self._make_shards(scene, table)
        self.cracks = self._make_cracks(scene, table)
        if room:
            self.breaker = self.core.breaker = Breaker(self.core, [(by_name[bb.name], bb) for bb in self.breakables], skip, self.max_dt,
                                                       self._broke_up)
        self.reset()

    def _set_cues(self, scene: Scene, table) -> None:
        """What waits, and for when: breakables with a first frame, ground a crack runs through."""
        from ..destruction import fissure

        by_name = {b.name: b for b in scene.breakables}
        mine = [(by_name[bb.name], bb) for bb in self.breakables]
        if not any(br.active_from > 0 or br.fissure for br, _ in mine):
            return
        fps = float(scene.settings.fps)
        n = self.core.made
        body, kick, bond = np.full(n, np.nan), np.zeros((n, 6)), np.full(len(table) if table is not None else 0, np.inf)
        for br, bb in mine:
            r = slice(bb.first_body, bb.first_body + len(bb.fracture.pieces))
            f = fissure.parse(br.fissure)
            if f is not None:
                c = fissure.cues(f, br.seed, bb.fracture, fps, float(np.linalg.norm(self._gravity)) or 9.81)
                body[r], kick[r] = c.piece, c.kick
                # (pieces start turned as they are, about their own centres: the kick is the centre's)
                if len(bb.bonds):
                    bond[bb.bonds.start:bb.bonds.start + len(c.facet)] = c.facet
            if br.active_from > 0:
                t = br.active_from / fps
                body[r] = np.where(np.isnan(body[r]), t, np.maximum(body[r], t))
        self.core.set_cues(body, kick, bond)

    def _pad(self) -> None:
        """The per-body tables with a row for every body there may be: those not there are specks where they last were."""
        com, half, planes = self._fixed
        core, n = self.core, self.core.nb
        late = n - len(com)
        self._com = np.concatenate([com, np.zeros((late, 3))])
        self._half = np.concatenate([half, np.full((late, 3), 1.0e-5, np.float32)])
        speck = box_planes((1.0e-5,) * 3)
        self._planes = [*planes, *[speck] * late]
        br = getattr(self, "breaker", None)
        if br is not None:
            for b in range(core.made, len(core.bodies)):
                p = br.pieces[b]
                self._com[b] = core.bodies[b].hull.com
                self._half[b] = 0.5 * np.ptp(p.hull_vertices, axis=0)
                self._planes[b] = hull_planes(p.hull_vertices)
            for b in br.dead:
                self._half[b], self._planes[b] = 1.0e-5, speck
        self._radii = np.array([np.linalg.norm(p.hull.verts, axis=1).max() for p in core.bodies] + [1.0e-5] * (n - len(core.bodies)))

    def after_restore(self) -> None:
        self._mirrored = False  # the boxes handed out are of where the bodies were before

    def _broke_up(self) -> None:
        """Pieces broke again, or a checkpoint took that back: what is told of bodies and bonds follows."""
        core = self.core
        self._pad()
        self._colliders, self._mirrored = None, False
        self._burn = self._burn_table(core.nb)
        if core.bonds is None:
            return
        self.glue = _Glue(core, core.bonds)
        self.cracks = self._make_cracks(self._scene, core.bonds)
        if self.shards is not None:
            self.shards.set_bonds(*self._shard_rows(self._scene, core.bonds))
        if self.debris is not None:
            self.debris.set_bonds(*self._debris_rows(self._scene))

    def _late_bonds(self) -> list:
        """The bonds that came with pieces breaking again, as (breakable, their numbers), nothing for the others."""
        if self.breaker is None:
            return []
        name = [b.group for b in self.breaker.bond_list[self.breaker.bonds0:]]
        return [(bb, self.breaker.bonds0 + np.flatnonzero([n == bb.name for n in name])) for bb in self.breakables]

    def _views(self) -> None:
        core = self.core

        def flags():
            return np.where(core.read("held", np.int32)[: core.nb] != 0, 2, 1).astype(np.int32)

        self.model = SimpleNamespace(
            body_count=core.nb, body_mass=_View(lambda: core.mass.astype(np.float32)), gravity=_View(lambda: np.array([self._gravity])),
            body_inertia=_View(lambda: core.inertia.astype(np.float32)), body_com=_View(lambda: self._com.astype(np.float32)),
            body_flags=_View(flags))  # fmt: skip
        self.state_0 = SimpleNamespace(body_q=_View(self.body_transforms, self._set_q),
                                       body_qd=_View(lambda: core.read("v")[: 6 * core.nb].reshape(-1, 6), self._set_qd))

    def flying(self, name: str, least: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(places, velocities, half the smallest width) of a breakable's pieces that move at ``least`` [m/s] or faster."""
        bb = next(b for b in self.breakables if b.name == name)
        ids, r = [bb.first_body + p.index for p in bb.fracture.pieces], [p.hull_vertices for p in bb.fracture.pieces]
        if self.breaker is not None:
            for b in range(self.core.made, len(self.core.bodies)):
                if self.breakables[self.breaker.owner[b]].name == name:
                    ids.append(b)
                    r.append(self.breaker.pieces[b].hull_vertices)
        dead = self.breaker.dead if self.breaker is not None else ()
        x, v = self.core.read("x").reshape(-1, 3).astype(float), self.core.read("v").reshape(-1, 6)[:, :3].astype(float)
        on = [k for k, b in enumerate(ids) if b not in dead and np.linalg.norm(v[b]) >= max(least, 1e-6)]
        at = np.array([ids[k] for k in on], int)
        return x[at], v[at], np.array([0.5 * float(np.ptp(r[k], axis=0).min()) for k in on])

    def _burn_table(self, n: int):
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
        if self.breaker is not None:
            for b in range(self.core.made, len(self.core.bodies)):
                own = self.breakables[self.breaker.owner[b]]
                rows[b] = rows[own.first_body]
                rows[b, 3] = 0.5 * float(np.ptp(self.breaker.pieces[b].hull_vertices, axis=0).min())
        return rows if rows[:, 0].any() else None

    def _add_breakables(self, scene: Scene, parts: list, half: list, skip: list) -> list:
        """Pieces of every breakable as convex bodies; returns the bonds between them."""
        from ..destruction import build as D
        from ..rigid.build import overlapping_hulls

        self.breakables: list = []
        bonds: list = []
        floor = D.floor_height(scene)
        hulls: list = []
        for br in [x for x in scene.breakables if x.solver == self.name]:
            fr, mat, first = D.break_up(br), D.material_of(br), len(parts)
            f, mid = br.friction if br.friction >= 0 else mat.friction, _middle(fr)
            spin, how = np.radians(np.asarray(br.spin, float)), _motion(br, f)
            for p in fr.pieces:
                h = convex_hull(p.hull_vertices)
                hulls.append((br.name, len(parts), p.hull_vertices + p.centre))
                parts.append(Part(h, np.asarray(p.centre, float) + h.com, density=mat.density, asleep=first if br.asleep else -1,
                                  velocity=tuple(np.add(br.velocity, np.cross(spin, np.asarray(p.centre, float) + h.com - mid))), **how))
                self._com.append(h.com)
                half.append(list(0.5 * np.ptp(p.hull_vertices, axis=0)))
                self._planes.append(hull_planes(p.hull_vertices))
            new = D.bonds_for(br, fr, first, floor)
            self.breakables.append(D.BuiltBreakable(br.name, first, fr, mat, range(len(bonds), len(bonds) + len(new))))
            bonds += new
        skip += [(i, j, -1) for i, j in overlapping_hulls(hulls)]
        return bonds

    def _add_rebar(self, scene: Scene, first_bond: int) -> list:
        """Bonds of the steel bars in breakables that have them."""
        from ..destruction import build as D
        from ..destruction.rebar import cast

        self.bars: list = []  # rebar.Cast
        by_name = {b.name: b for b in scene.breakables}
        bonds: list = []
        for bb in self.breakables:
            br = by_name[bb.name]
            if br.rebar > 0:
                got, new = cast(br, bb.fracture, D.world_mesh(br)[0], bb.first_body, first_bond + len(bonds))
                self.bars += got
                bonds += new
        return bonds

    def bar_lines(self) -> dict | None:
        """The bars as they are now, for drawing: ``x`` (N, 3) points, ``n`` how many each run has, ``r`` its radius. A
        snapped bar is two runs, and so is one in a piece that broke again into parts that went apart."""
        if not self.bars:
            return None
        x, q = (a.astype(float) for a in self._poses())
        broken = self.core.read("broken", np.int32) != 0
        rest = self.core.x0
        pts, count, radius = [], [], []
        for c in self.bars:
            body = np.array([self._part_at(b, p) for b, p in zip(c.body, c.at, strict=True)])
            p = x[body] + _rotate(q[body], np.array(c.at) - rest[body])
            drawn = np.linalg.norm(np.diff(p, axis=0), axis=1) - np.linalg.norm(np.diff(c.at, axis=0), axis=1)
            apart = np.concatenate([[False], (np.diff(body) != 0) & (drawn > 3 * STRETCH * LOOSE * 2 * c.radius)])
            cut = [0, *[k for k, i in enumerate(c.link) if k and (apart[k] or (i >= 0 and broken[i]))], len(p)]
            for a, b in zip(cut[:-1], cut[1:], strict=True):
                pts.append(p[a:b])
                count.append(b - a)
                radius.append(c.radius)
        return {"x": np.concatenate(pts).astype(np.float32), "n": np.array(count, np.int32), "r": np.array(radius, np.float32)}

    def _part_at(self, body: int, at: np.ndarray) -> int:
        """The body that now has the rest place ``at`` of a piece that may have broken again."""
        br = self.breaker
        while br is not None and body in br.dead:
            c = next(c for c in br.cuts if c.body == body)
            body = min(range(c.first, c.first + c.count), key=lambda b: float(np.linalg.norm(br.pieces[b].centre - at)))
        return body

    def _add_joints(self, scene: Scene, boxes: list, first_bond: int) -> list:
        """Bonds of the scene's joints (constraint networks) between this solver's bodies."""
        self.joints: dict[str, range] = {}
        if not getattr(scene, "joints", None):
            return []
        from ..destruction import build as D
        from ..destruction import joints as J
        from .metal_bolts import of_sheets

        parts = {o.name: [J.box_part(i, o.position, o.half_extents, o.start_turn())] for i, o in enumerate(boxes)
                 if o in scene.rigid_boxes}
        for built in self.breakables:
            parts[built.name] = [J.hull_part(built.first_body + p.index, p.hull_vertices + p.centre)
                                 for p in built.fracture.pieces]
        elsewhere = {j.name for j in of_sheets(scene)}  # (the metal solver holds those)
        bonds, ranges = J.network_bonds([j for j in scene.joints if j.name not in elsewhere], parts, D.floor_height(scene))
        self.joints = {k: range(r.start + first_bond, r.stop + first_bond) for k, r in ranges.items()}
        return bonds

    def _passing(self, scene: Scene, bonds: list) -> list:
        """Parts that go through each other while the joint between them holds: (body, body, bond)."""
        out = []
        for j in scene.joints:
            if not j.pass_through or j.kind in SEAM_KINDS:  # (what is glued does not meet anyway)
                continue
            for k in self.joints.get(j.name, ()):
                b = bonds[k]
                if b.b >= 0:
                    out += [(x, y, k) for x in self._pieces_of(b.a) for y in self._pieces_of(b.b)]
        return out

    def _pieces_of(self, body: int, most: int = 200):
        """All of the solid a body is of, or just that one of a solid in very many pieces."""
        for bb in self.breakables:
            n = len(bb.fracture.pieces)
            if bb.first_body <= body < bb.first_body + n and n <= most:
                return range(bb.first_body, bb.first_body + n)
        return (body,)

    def _make_debris(self, scene: Scene, table):
        """Debris chunks and dust thrown out where a breakable's bonds break (none for joints)."""
        if table is None or not self.breakables:
            return None
        from ..destruction.build import floor_height, pit_of
        from ..rigid.debris import RigidDebris

        from ..rigid.build import debris_of

        by_name = {b.name: b for b in scene.breakables}
        if not any(any(debris_of(by_name[bb.name], bb)[:2]) for bb in self.breakables):
            return None
        chunks, dust, size, kind = self._debris_rows(scene)
        return RigidDebris(self.core, chunks, dust, size, floor_height(scene), kind=kind, pit=pit_of(scene))

    def _debris_rows(self, scene: Scene):
        from ..rigid.build import debris_of, debris_table

        n = self.core.nbond
        chunks, dust, size = debris_table(scene, self.breakables, n)
        kind = np.zeros(n, np.int32)
        for i, bb in enumerate(self.breakables):
            kind[bb.bonds.start:bb.bonds.stop] = i
        by_name = {b.name: b for b in scene.breakables}
        for i, (bb, late) in enumerate(self._late_bonds()):
            c, d, r = debris_of(by_name[bb.name], bb)
            chunks[late], dust[late], size[late], kind[late] = c, d, 0.5 * r, i
        return chunks, dust, size, kind

    def _make_cracks(self, scene: Scene, table):
        """Where each bond's crack is and the dust it holds (density times volume, gas/dust.py), for the gas to read."""
        from ..gas.dust import PER_AREA, _share

        if table is None:
            return None
        area = np.maximum(np.asarray(table.area, float), 0.0)
        dust, blows = np.zeros(len(area)), np.zeros(len(area), bool)
        by_name = {b.name: b for b in scene.breakables}
        for bb in self.breakables:
            r = slice(bb.bonds.start, bb.bonds.stop)
            dust[r] = PER_AREA * _share(by_name[bb.name]) * area[r]
            blows[r] = bool(by_name[bb.name].fissure)
        for bb, late in self._late_bonds():
            dust[late] = PER_AREA * _share(by_name[bb.name]) * area[late]
            blows[late] = bool(by_name[bb.name].fissure)
        return SimpleNamespace(a=np.asarray(table.a), b=np.asarray(table.b), anchor_a=np.asarray(table.anchor_a, float),
                               anchor_b=np.asarray(table.anchor_b, float), normal=np.asarray(table.normal_a, float),
                               area=area, dust=dust, blows=blows)

    def _make_shards(self, scene: Scene, table):
        """Shards of the cracks of breakables that ask for them (Breakable.shards)."""
        if table is None or not any(br.shards > 0 for br in scene.breakables if br.solver == self.name):
            return None
        from ..rigid.shards import RigidShards, sizes

        n, facet, kind = self._shard_rows(scene, table)
        # pieces that break again open about as much crack as there was
        more = 2.0 if self.core.nbond > len(table) else 1.0
        by_name = {b.name: b for b in scene.breakables}
        # or, of a solid in one piece, about the crack that takes its size apart into eight
        whole = sum(by_name[bb.name].shards * 3.0 * bb.fracture.volume ** (2 / 3) for bb in self.breakables
                    if by_name[bb.name].breaks > 0 and len(bb.fracture.pieces) == 1)
        late = [0.6 * (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3) for bb in self.breakables
                if by_name[bb.name].breaks > 0 and by_name[bb.name].shards > 0]
        return RigidShards(self.core, n, facet, kind, seed=scene.settings.seed, room=int(more * n.sum() + whole),
                           largest=max([sizes(d)[1] for d in late], default=0.0))

    def _shard_rows(self, scene: Scene, table):
        from ..rigid.build import shard_table

        area = np.zeros(self.core.nbond)
        area[: len(table)] = np.asarray(table.area)
        return shard_table(scene, self.breakables, area, self._late_bonds())

    def reset(self) -> None:
        self._mirrored = False
        self._idle = None  # the forces every body sleeps under, once all of them do (step has nothing to do then)
        n = self.core.nb  # (arrays from the start: a checkpoint of a frozen body thaws after a resume)
        self._frozen = np.zeros(n, bool)
        self._frozen_qd = np.zeros((n, 6), np.float32)
        self._region_of = np.full(n, -1, np.int64)
        self.frozen_frames = 0
        self.core.reset()
        if self.debris is not None:
            self.debris.reset()
        if self.shards is not None:
            self.shards.reset()
        if self.sleep is not None:
            self.sleep.reset()

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def frozen_mask(self) -> np.ndarray:
        return self._frozen

    def regions(self):
        """Busy islands (bodies moving together), for relevance. Sleeping bodies are not busy."""
        from ..core.activity import Regions

        n = self.core.nb
        if not n:
            return Regions.empty()
        busy = (self.core.read("held", np.int32)[:n] & (1 | GONE | WAITS)) == 0  # (room for later pieces is no body)
        label = island_labels(self)
        x = self.core.read("x")[: 3 * n].reshape(n, 3).astype(np.float64)
        v = self.core.read("v")[: 6 * n].reshape(n, 6).astype(np.float64)
        frozen = self.frozen_mask()
        if frozen.any():  # a frozen body moves as it did when it froze
            v[frozen] = np.asarray(self._frozen_qd)[frozen]
        r = self._radii
        speed = np.linalg.norm(v[:, :3], axis=1) + np.linalg.norm(v[:, 3:], axis=1) * r
        ids = np.unique(label[busy])
        self._region_of = np.full(n, -1, np.int64)
        if not len(ids):
            return Regions.empty()
        k = np.searchsorted(ids, label)
        k[~busy | (k >= len(ids)) | (ids[np.minimum(k, len(ids) - 1)] != label)] = -1
        self._region_of = k
        lo, hi, sp = np.full((len(ids), 3), np.inf), np.full((len(ids), 3), -np.inf), np.zeros(len(ids))
        m = k >= 0
        np.minimum.at(lo, k[m], x[m] - r[m, None])
        np.maximum.at(hi, k[m], x[m] + r[m, None])
        np.maximum.at(sp, k[m], speed[m])
        return Regions(lo, hi, sp)

    def set_relevance(self, levels, policy: str = "freeze") -> None:
        """Freeze dormant islands (held still; velocity kept) and thaw relevant ones. None thaws all."""
        n = self.core.nb
        if not n:
            return
        frozen = self.frozen_mask().copy()
        if levels is None:
            want = np.zeros(n, bool)
        elif not len(levels):  # nothing moves: all as it is
            return
        else:
            k = self._region_of
            want = (k >= 0) & (np.asarray(levels)[np.maximum(k, 0)] == 0)
            want |= frozen & (k < 0)  # nothing moved it: stays frozen
        if np.array_equal(want, frozen):
            return
        v = self.core.read("v")[: 6 * n].reshape(n, 6)
        held = self.core.read("held", np.int32)[:n]
        freeze, thaw = want & ~frozen, frozen & ~want
        self._frozen_qd[freeze] = v[freeze]
        v[freeze] = 0.0
        v[thaw] = self._frozen_qd[thaw]
        self._set_qd(v)
        self.core.write("held", np.where(want, held | FROZEN, held & ~FROZEN), np.int32)
        self._frozen = want

    def end_frame(self, frame_dt: float) -> None:
        """Once a frame: put still islands to sleep, and make room for more contacts before they run out."""
        self._mirrored = False
        if self._idle is not None:
            assert self.sleep is not None
            self.sleep.frames_asleep += self.core.nb
            return
        self.core.end_frame()
        if self.sleep is not None:
            if self.sleep.end_frame(frame_dt) and self.debris is None and self.shards is None and not self._frozen.any():
                self._idle = self.core.read("force")[: 6 * self.core.nb].reshape(-1, 6)
        if self._frozen.any():
            self.frozen_frames += int(self._frozen.sum())

    def step(self, dt: float) -> None:
        self.step_many(dt, 1)

    joins_syncs = True  # a frame's sync steps may come in one step_many when no other solver is there

    def step_many(self, dt: float, n: int) -> None:
        self._mirrored = False
        if self._idle is None:  # with every body asleep and nothing new pushing, a step would change nothing
            if self._easy and n % 2 == 0:  # nobody to meet in between, and such bodies hold in steps twice as long
                dt, n = 2.0 * dt, n // 2
            self.core.step(dt, n)

    def after_steps(self) -> None:
        """The boxes handed out follow the bodies to where the steps left them: whoever pushes back at the end of this
        handover reads them there, not one handover behind (a skin's springs shake with the extra lag)."""
        if self._colliders is not None:
            self.colliders()
            self._mirrored = True

    # -- reports -------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        q = self.body_transforms()
        out: dict[str, Any] = {"bodies": {n: {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()} for i, n in enumerate(self.names)}}
        broken = self.glue.broken_mask() if self.glue is not None else np.zeros(0, bool)
        if self.breakables:
            out["breakables"] = {}
            for bb in self.breakables:
                n = len(bb.fracture.pieces)
                cen = q[bb.first_body:bb.first_body + n, :3]
                out["breakables"][bb.name] = {
                    "pieces": n, "bonds": len(bb.bonds), "broken": int(broken[bb.bonds.start:bb.bonds.stop].sum()),
                    "centre": cen.mean(axis=0).tolist(), "lowest": float(cen[:, 2].min()),
                }
            if self.breaker is not None:
                gone = np.array(sorted(self.breaker.dead), int)
                owner = np.array([self.breaker.owner.get(b, -1) for b in range(len(self.core.bodies))])
                owner[gone] = -1
                late = {bb.name: k for bb, k in self._late_bonds()}
                for i, bb in enumerate(self.breakables):
                    mine, r, o = np.flatnonzero(owner == i), late[bb.name], out["breakables"][bb.name]
                    cen = q[mine, :3]
                    o.update(pieces=len(mine), bonds=len(bb.bonds) + len(r), broken=o["broken"] + int(broken[r].sum()),
                             centre=cen.mean(axis=0).tolist(), lowest=float(cen[:, 2].min()),
                             broke_again=sum(c.breakable == i for c in self.breaker.cuts))
        if self.debris is not None:
            out["debris"] = self.debris.counts()
        if self.shards is not None:
            both = out.setdefault("debris", {})
            for k, v in self.shards.counts().items():
                both[k] = both.get(k, 0) + v
        if self.sleep is not None:
            out["sleep"] = self.sleep.stats()
        if self._frozen.any() or self.frozen_frames:
            out["frozen"] = {"bodies": int(self._frozen.sum()), "body_frames": int(self.frozen_frames)}
        if self.joints:
            out["joints"] = {k: {"bonds": len(r), "broken": int(broken[r.start:r.stop].sum())} for k, r in self.joints.items()}
        return out

    def joint_points(self) -> np.ndarray:
        """World positions (M, 3) of the joint bonds that still hold (for the viewport's joint markers)."""
        if not self.joints:
            return np.zeros((0, 3))
        idx = np.concatenate([np.arange(r.start, r.stop) for r in self.joints.values()]).astype(int)
        idx = idx[~self.glue.broken_mask()[idx]]
        a, out = self.glue.body_a[idx], self.glue.table.anchor_a[idx].copy()
        on = a >= 0
        if on.any():
            x, q = self._poses()
            out[on] = x[a[on]] + _rotate(q[a[on]], out[on])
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
                return self.body_transforms()[bb.first_body:bb.first_body + len(bb.fracture.pieces)]
        raise KeyError(name)

    # -- coupling ------------------------------------------------------------
    def held(self) -> np.ndarray:
        """Which bodies still hang on the world, through bonds that have not broken."""
        n = self.core.nb
        t = self.glue.table if self.glue is not None else None
        if t is None or not self.glue.count:
            return np.zeros(n, bool)
        on = ~self.glue.broken_mask()
        ends = np.stack([np.asarray(t.a), np.asarray(t.b)], 1)[: len(on)][on]
        ends = np.where(ends < 0, n, ends)
        part = connected_components(coo_matrix((np.ones(len(ends), np.int8), (ends[:, 0], ends[:, 1])), shape=(n + 1, n + 1)), directed=False)[1]
        return part[:n] == part[n]

    def colliders(self) -> BoxColliders | None:
        n, d = self.core.nb, self.device
        if n == 0:
            return None
        if self._mirrored and self._colliders is not None:  # nothing moved since after_steps
            self._mirrored = False
            return self._colliders
        q, v = self.body_transforms(), self.state_0.body_qd.numpy()
        # speeds are asked for at the reported centre, not the centre of mass
        v[:, :3] -= np.cross(v[:, 3:], _rotate(q[:, 3:], self._com)).astype(np.float32)
        c = self._colliders
        if c is None:
            shapes: dict[str, Any] = {}
            if self.breakables:  # pieces are not boxes: hand coupled solvers their real (convex) shapes
                count = np.array([len(p) for p in self._planes], np.int32)
                start = np.concatenate([[0], np.cumsum(count)[:-1]])
                shapes["planes"] = wp.array(np.concatenate([np.asarray(p, np.float32).reshape(-1, 4) for p in self._planes]), dtype=wp.vec4, device=d)
                shapes["plane_range"] = wp.array(np.stack([start, count], 1).astype(np.int32), dtype=wp.vec2i, device=d)
            self._colliders = c = BoxColliders(
                n, wp.array(q, dtype=wp.transform, device=d), wp.array(self._half, dtype=wp.vec3, device=d),
                wp.array(v, dtype=wp.spatial_vector, device=d), wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=d),
                wp.array(self.model.body_mass.numpy(), dtype=float, device=d), **shapes,
                burn=wp.array(self._burn, dtype=wp.vec4, device=d) if self._burn is not None else None,
                names=(*self.names, *(f"{b.name}/{p.index}" for b in self.breakables for p in b.fracture.pieces)), held=self.held)  # fmt: skip
            c.late = n - self.core.made
            c.gone = tuple(sorted(self.breaker.dead)) if self.breaker is not None else ()
            return c
        c.transform.assign(q)
        c.velocity.assign(v)
        return c

    def apply_forces(self, batch: ForceBatch) -> None:
        f, t = batch.force.numpy().astype(np.float64), batch.torque.numpy().astype(np.float64)
        if len(f) < self.core.nb:  # from a solver that knows only the first pieces
            more = np.zeros((self.core.nb - len(f), 3))
            f, t = np.concatenate([f, more]), np.concatenate([t, more])
            if batch.added_mass is not None:
                mass: Any = wp.array(np.concatenate([batch.added_mass.numpy(), more[:, 0]]), dtype=float, device="cpu")
                batch = ForceBatch(batch.force, batch.torque, mass, batch.shift)
        if batch.added_mass is not None:
            # lagged forces on a body much lighter than the fluid it displaces overshoot: give it the inertia of the
            # fluid it drags along ; every equilibrium stays where it was
            m, ma = self.core.mass, batch.added_mass.numpy().astype(np.float64)
            w = np.where(ma > 0, m / (m + np.maximum(ma, 0.0)), 1.0)[:, None]
            f = w * f - (1.0 - w) * m[:, None] * np.asarray(self._gravity)
            t = w * t
        if self._idle is not None:  # the GPU's own wake rule (rb_wake_mark), asked before the step is skipped
            g = float(np.linalg.norm(self._gravity))
            if (np.linalg.norm(f - self._idle[:, :3], axis=1) > self.core.force_share * self.core.mass[: len(f)] * g).any():
                self._idle = None
        self.core.write("force", np.concatenate([f, t], 1))
        if batch.shift is not None:
            self._moved_by(batch.shift)

    def _moved_by(self, shift: np.ndarray) -> None:
        """Another solver moved some bodies along with its own (a ram and the plate it dents): add what that changed."""
        k = np.flatnonzero(shift.any(1))
        x, q = self._poses()
        v = self.core.read("v")[: 6 * self.core.nb].reshape(-1, 6).copy()
        x, q = x.astype(np.float64), q.astype(np.float64)
        x[k] += shift[k, :3]
        a = np.linalg.norm(shift[k, 3:6], axis=1)
        half = np.where(a > 1e-9, np.sin(0.5 * a) / np.maximum(a, 1e-9), 0.5)
        r, w = shift[k, 3:6] * half[:, None], np.cos(0.5 * a)[:, None]
        p, s = q[k, :3], q[k, 3:]
        q[k] = np.concatenate([w * p + s * r + np.cross(r, p), w * s - (r * p).sum(1)[:, None]], 1)
        v[k] += shift[k, 6:]
        self._mirrored, self._idle = False, None
        self.core.write("x", x)
        self.core.write("q", q)
        self.core.write("v", v)

    # -- data out ---------------------------------------------------------------
    def _poses(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.core.nb
        return self.core.read("x")[: 3 * n].reshape(n, 3), self.core.read("q")[: 4 * n].reshape(n, 4)

    def body_transforms(self) -> np.ndarray:
        x, q = self._poses()
        return np.concatenate([x - _rotate(q, self._com), q], 1).astype(np.float32)

    def _set_qd(self, v) -> None:
        self._mirrored, self._idle = False, None
        self.core.write("v", v)

    def _set_q(self, a) -> None:
        self._mirrored, self._idle = False, None
        a = np.asarray(a, np.float64).reshape(-1, 7)
        self.core.write("x", a[:, :3] + _rotate(a[:, 3:], self._com))
        self.core.write("q", a[:, 3:])

    def nonfinite(self) -> int:
        """NaN or infinite numbers in the bodies' state (core/simulation.py asks every solver)."""
        return int(sum((~np.isfinite(self.core.read(k))).sum() for k in ("x", "q", "v")))
