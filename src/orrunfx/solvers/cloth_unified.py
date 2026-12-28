# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth through the unified Slang solver (docs/plans/unified-solid-solver.md).

``UnifiedClothSolver`` takes the scene as ``cloth_scene.ClothScene`` builds it (patterns sewn, straps, attachments,
materials, colliders, all as plain arrays) and steps it with ``solid.core.SolidCore`` on the sims' Vulkan device: a whole-sheet
projected Newton step per substep, so stiff leather holds its real bending rigidity. Positions and velocities
are written back into ``state_0`` after each step, so everything that reads a cloth solver (the cache,
surfaces, attachments, gates) reads this one unchanged.

What it does not take is listed by ``scene_refusal``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..core.limits import index32
from ..scene.scene import Scene
from ..cloth.snaps import SNAP_GAP, SnapSet
from ..cloth.walkers import Flesh, Riders
from .cloth_scene import SEW_DAMPING, SEWN, ClothScene

if TYPE_CHECKING:
    from ..solid.core import SolidCore

SUBSTEPS = 24
FLESH = 2.0e5  # [Pa/m] how hard soft flesh pushes back on clothes: about 8 kPa stiff and 4 cm deep
EASED = (0.3, 3.0)  # start sizes a garment is eased from (against its cut)
TEAR_SUBSTEPS = 4  # cloth steps between two looks at what has torn
ASIDE = np.array([0.0, 0.0, -1.0e5])  # where the points no rip has used yet wait [m]
SKIN_SUBSTEPS = 4  # cloth steps between two looks at a moving skin (press_on, a walker), a closing snap or a garment's air
STRAIGHT_SETS = 0.25  # s after the seams are shut over which woven cloth comes to stiffen where it is pulled straight
SEAM_HOLDS, SEAM_SETS = 10.0, 0.15  # closed, a stitch holds this many times harder than while closing, reached over so much of the sewing time


def _gas_sampler():
    """A Warp kernel that samples a gas field's air velocity at points (the field lives on the gas solver's device)."""
    from ..gas.coupling import k_sample_velocity

    return k_sample_velocity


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
    pieces = {h.name for h in scene.hardware if h.solver == solver}
    movers = {b.name for b in scene.animated_boxes} | {b.name for b in scene.rigid_boxes}
    for a in scene.attachments:
        if a.target != "world" and a.target not in pieces and a.target not in movers and not any(
                m.name == a.target for m in (*scene.mesh_colliders, *scene.characters)):
            return f"attachment of {a.object} to {a.target!r} (only world, colliders, hardware and moving boxes)"
    return None


class UnifiedClothSolver(ClothScene):
    """The cloth solver interface (SolverAdapter) over solid.core.SolidCore."""

    # what build() leaves (every method but build/close runs after it)
    tears: Any  # solid.tear.Tears when a garment or strap may rip or be cut, else None
    core: SolidCore
    rigid: Any  # solid.rigid.RigidSet when the cloth holds pieces, else None
    _imp_acc: Any
    _blow: Any  # the force objects' wind on the points (coupling.forces_gpu), None until one blows
    _air_j: Any

    def __init__(self, name: str = "cloth", substeps: int = SUBSTEPS, newton_steps: int = 2, cg_iterations: int = 30,
                 self_contact: bool = True, air_drag: float = 1.0):
        super().__init__(name, substeps=substeps, air_drag=air_drag)
        self.newton_steps = newton_steps
        self.cg_iterations = cg_iterations
        self.coarse = 48  # nodes of the coarse level (SolidCore.coarse)
        self.unified_self_contact = self_contact
        self.core = cast("SolidCore", None)  # set by build()
        self.rigid = None
        self.tears = None
        self._air_u = None
        self._air_told = None  # the drag the core knows as the sheet's in still air
        self.rides = None  # solid.rigid.RideSet: the pieces solved inside the cloth's step
        self._hold_none()
        self._soft: dict[str, Flesh] = {}  # the skin that gives way under clothes, per person
        self._slippery: tuple[float, float] | None = None
        self._grips = False
        self.snaps = SnapSet([])
        self._snap_ends: list[tuple] = []  # per snap: (cloth point, spring) or (cloth point, pin, piece, point on it)
        self._paths: dict[int, Any] = {}  # fixed pieces moved by keys: piece -> the keyed box it moves like
        self._piece_index: dict = {}
        self._shape_imp_left = None
        self._skins: Any = None  # the character solver whose moving skins this cloth meets (press_on)

    def takes_live(self, c) -> bool:
        from .character import skin_moves

        return c.name not in self.worn_bodies and skin_moves(c)

    def build(self, scene: Scene, device: str) -> None:
        why = scene_refusal(scene, self.name)
        if why is not None:
            raise ValueError(f"the unified cloth solver can't take this scene yet: {why}")
        super().build(scene, device)
        from ..solid.core import SolidCore
        from ..solid.model import from_scene, outward

        m, cols = from_scene(self.model, np.concatenate(self._buckling) if self._buckling else None)
        for first, count, most in self._locks:
            m.set_lock(slice(first, first + count), most)
        m.self_contact = bool(self.unified_self_contact)
        m.mu = float(self.friction)
        m.gravity = tuple(self.gravity)
        # air drag: a per-face drag lumped to the vertices (each gets a third of its triangles' area)
        drag = np.zeros(m.n, np.float32)
        if len(m.tri):
            np.add.at(drag, m.tri.ravel(), np.repeat(m.tri_p[:, 4] / 3.0, 3))
        m.drag = drag * float(self.air_drag)
        self._shape_ids = list(cols["shape_ids"])
        mirror_bodies = {b for ids in self.mirror_ids.values() for b in ids}
        sb = self.model.shape_body
        self._shape_body = np.array([sb[i] for i in self._shape_ids], np.int64)
        self._mirror_shape = [k for k, b in enumerate(self._shape_body) if b in mirror_bodies]
        for k in self._mirror_shape:  # two way: their reactions go back to the rigid solver
            m.shapes[k, 18] = float(k)
        self._setup_pieces(m, cols)
        self._setup_snaps(scene, m)
        self._setup_tears(scene, m)
        self._stiffened = -1.0
        if self.tears is not None:  # (torn cloth grows new triangles, which have no limit of their own)
            self._straight = []
        for tris, size, k in self._straight:
            m.set_lock(tris, size, k)
        self._cut, self._eased = None, (1.0, 1.0)  # _ease_rest
        self._sews_along = any(self.objects.get(g.name, {}).get("put_on") and min(g.shrink_weft, g.shrink_warp) >= 1.0 for g in scene.garments)
        self.core = SolidCore(m)
        self.core.rest_flat = True
        if self.tears is not None:
            self.core.tears = True
            self.core.rest_min = 2.3 * max(o["longest"] for o in self.objects.values() if "spare" in o)
        self.core.slide = True
        self.core.newton_steps = self.newton_steps
        self.core.cg_iterations = self.cg_iterations
        self.core.coarse = self.coarse
        if self.rides is not None:
            self.core.set_riders(self.rides.counts, self.rides.body, self.rides.vertex, self.rides.local)
        self._static_mesh = (cols["mesh_points"], cols["mesh_tris"])
        self._static_mu = cols["mesh_mu"]
        self._body_mu = {name: w.friction for name, w in self._walkers.items()}
        self._bodies: dict[str, tuple] = {}  # name -> (first point in the collider mesh, count, triangles)
        self._body_dt: dict[str, float] = {}
        self._body_seen: dict[str, float] = {}  # when each body's surface was last told
        self._imp_acc = None
        for name, (x, tris) in self._hair_volumes.items():  # the hair moves them on (set_volume_collider)
            self._bodies[self._hair_body(name)] = (self._mesh_start(), len(x), index32(tris).reshape(-1, 3),
                                                   x, np.zeros_like(x))
        self._soft = {name: Flesh(self._walkers[name], b.gives, FLESH) for name, b in self.worn_bodies.items()
                      if b.gives is not None and b.gives.any() and len(b.times) > 1}
        self._grips = False
        self._slippery = getattr(scene, "body_slides", None)  # a fitting lets cloth slide into place while the body moves: (friction, until)
        for name, w in self._walkers.items():
            x = w.frames[0].astype(np.float32)
            self._bodies[name] = (self._mesh_start(), len(x), index32(outward(x, w.triangles)), x, np.zeros_like(x))
        self._setup_pressure(m)
        self.core.cmesh_glides = bool(self._walkers)
        self._push_mesh(rebuild=True)
        self._spring_seen = None
        self._shape_imp_left = None

    # -- cloth that rips and is cut (solid/tear.py) ----------------------------------------------------------------
    def _setup_tears(self, scene: Scene, m) -> None:
        self.tears = None
        self._flat, self._apart = np.zeros((m.n, 3)), np.zeros((m.n, 3))
        at = 0
        for o in self.objects.values():
            self._flat[o["start"]:o["start"] + o["count"]] = o["flat"]
            for lo, hi in o["panel_ranges"].values() or [(0, o["count"])]:  # panels and pieces far apart where contact_rest measures
                at += 1
                self._apart[o["start"] + lo:o["start"] + hi, 2] = 20.0 * at
        m.contact_rest = self._contact_rest()
        if self._springs:  # (a laced seam's halves stay apart, and touch like any cloth)
            m.sewn = np.array(self._springs)[np.array(self._spring_rest) <= 0.0]
        torn = {n: o for n, o in self.objects.items() if "spare" in o}
        self._blades: dict[str, tuple] = {}  # box -> (body, half sizes)
        if not torn:
            return
        from ..solid.tear import Part, Tears

        boxes = {b.name: b for b in (*scene.animated_boxes, *scene.rigid_boxes)}
        for n, o in torn.items():
            for b in o["cut_by"]:
                if b not in boxes:
                    raise ValueError(f"{n!r} is cut by {b!r}, which is not a rigid or animated box")
                if b not in self.body_of:
                    raise ValueError(f"{n!r} is cut by {b!r}, which does not reach the cloth")
                self._blades[b] = (self.body_of[b], np.asarray(boxes[b].half_extents, float))
        far = [k for k, i in enumerate(self._shape_body) if i in {b for b, _h in self._blades.values()}]
        self._blade_shapes = np.array(far, np.int64)  # a blade parts the cloth instead of pushing it
        m.shapes[self._blade_shapes, 1:4] = ASIDE
        rest = np.array(m.x, np.float64)
        density = np.zeros(len(m.tri))
        parts = []
        for n, o in torn.items():
            a, c = o["start"], o["count"]
            rest[a:a + c] = o["flat"]
            density[(m.tri[:, 0] >= a) & (m.tri[:, 0] < a + c)] = o["density"]
            parts.append(Part(n, a, c - o["spare"], o["spare"], o["tear"], o["size"]))
            m.x[a + c - o["spare"]:a + c] = ASIDE
        self.tears = Tears(m, parts, rest, density)
        self._whole_drag = np.array(m.drag, copy=True)  # of the untorn cloth
        self._blade_q = np.zeros((len(self._blades), 7))  # where the blades were at the last look

    def _ease_rest(self) -> None:
        """While it is sewn a garment eases from the size its panels start at into the size it is cut (or shrinks) to, in step with
        its seams. All at once, a belt a fifth too wide snaps through the waist it goes round. Over clothes that are
        on, what starts wide stays so until its seams are all but closed: drawn in sooner, a top's edges meet inside a fold of the
        trousers under it. One that shrinks (a belt) waits
        for the seams of the clothes sewn along with it: drawn tight while those still close, it holds a tunic down and its shoulders
        are stretched to meet. It comes to rest gently, or it lands on the waist with a jerk that pulls its hole off the prong."""
        if self.sew_time <= 0.0:
            return
        part = self.time / self.sew_time
        late = float(np.clip(2.0 * part - 1.0, 0.0, 1.0)) if self._sews_along else min(1.0, part)
        over = bool(self.starts)  # it goes over clothes that are on
        done, late = float(np.clip((part - 0.55) / 0.45 if over else part / SEWN, 0.0, 1.0)), late * late * (3.0 - 2.0 * late)
        if (done, late) == self._eased:
            return
        m = self.core.m
        if self._cut is None:
            t, x = m.tri, self.model.particle_q.astype(float)
            inv = m.tri_p[:, :4].reshape(-1, 2, 2).astype(float)
            f = np.stack([x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]], 2) @ inv
            size, along = np.linalg.eigh(np.swapaxes(f, 1, 2) @ f)
            size = np.sqrt(np.clip(size, *np.square(EASED)))
            for name in self.starts:  # sewn already: it starts as it was fitted
                o = self.objects.get(name)
                if o is not None:
                    size[(t[:, 0] >= o["start"]) & (t[:, 0] < o["start"] + o["count"])] = 1.0
            cinches = np.zeros(len(t), bool)
            for g in self.scene.garments:
                o = self.objects.get(g.name)
                if o is not None and min(g.shrink_weft, g.shrink_warp) < 1.0:
                    cinches[(t[:, 0] >= o["start"]) & (t[:, 0] < o["start"] + o["count"])] = True
            self._cut = inv, size, along, cinches
        inv, size, along, cinches = self._cut
        part_done = np.where(cinches, late, done)[:, None]
        at = 1.0 / ((1.0 - part_done) * size + part_done)
        self.core.set_triangle_rest(inv if late >= 1.0 else inv @ (along * at[:, None, :]) @ np.swapaxes(along, 1, 2))
        self._eased = done, late

    def _contact_rest(self) -> np.ndarray:
        if self.tears is None:
            return (self._flat + self._apart).astype(np.float32)
        return (self.tears.rest + self._apart[self.tears.host]).astype(np.float32)

    def _look_for_tears(self) -> None:
        from ..solid.model import quat_matrix

        t = self.tears
        if self._sewing:
            t.looked = False
            return
        x, v = self.core.positions(), self.core.velocities()
        now = self._blade_q
        if self._blades:  # (a scene without a body has no places of bodies)
            now = self.state_0.body_q.reshape(-1, 7).astype(float)[[b for b, _h in self._blades.values()]]
        blades = [([n for n, o in self.objects.items() if name in o.get("cut_by", ())], half, *((p[:3], quat_matrix(p[3:])) for p in (was, at)))
                  for (name, (_b, half)), was, at in zip(self._blades.items(), self._blade_q.copy(), now, strict=True)]
        self._blade_q[...] = now
        if not t.look(x, v, blades):
            return
        m = self.core.m
        drag = np.zeros(m.n, np.float32)
        np.add.at(drag, m.tri.ravel(), np.repeat(m.tri_p[:, 4] / 3.0, 3))
        m.drag = drag * float(self.air_drag)
        self.core.retopo(x, v, t.host, self._contact_rest())
        self._still = set()  # the points have their masses again: what sleeps is held anew
        self._sync_torn(x, v)

    def _sync_torn(self, x=None, v=None) -> None:
        """What the rest of the app reads: each piece's triangles, and the masses the forces go by."""
        m = self.core.m
        for o in self.objects.values():
            if "spare" in o:
                a, c = o["start"], o["count"]
                o["triangles"] = (m.tri[(m.tri[:, 0] >= a) & (m.tri[:, 0] < a + c)] - a).astype(o["triangles"].dtype)
        self.model.particle_mass.assign(m.mass)
        self.model.particle_inv_mass.assign(np.where(m.mass > 0, 1.0 / np.maximum(m.mass, 1e-30), 0.0).astype(np.float32))
        if x is not None:
            self.state_0.particle_q.assign(self._seen(x))
            self.state_0.particle_qd.assign(v)

    def _seen(self, x: np.ndarray) -> np.ndarray:
        """The points as others see them: those no rip has used yet lie on their piece's first one."""
        if self.tears is not None:
            for k, p in enumerate(self.tears.parts):
                x[p.start + p.count + int(self.tears.used[k]):p.start + p.count + p.spare] = x[p.start]
        return x

    # -- rigid pieces (hardware) and points held by moving bodies (solid/rigid.py) -------------------------------
    def _setup_pieces(self, m, cols) -> None:
        from ..solid.rigid import Body, RideSet, RigidSet, box_samples

        bq, bqd = self.state_0.body_q, self.state_0.body_qd
        piece_ids = [self.body_of[h.name] for h in self.hardware]
        self._piece_index = {b: k for k, b in enumerate(piece_ids)}
        mass, inertia, com = self.model.body_mass, self.model.body_inertia, self.model.body_com
        sx, ss = self.model.shape_transform, self.model.shape_scale
        modeled = {i: local[::max(1, len(local) // 96)] for i, _, local in cols["body_meshes"]}
        bodies = []
        for h, b in zip(self.hardware, piece_ids, strict=True):
            samples = []
            for k, i in enumerate(self._shape_ids):
                if self._shape_body[k] == b:
                    samples.append(modeled[i] if i in modeled else box_samples(sx[i][:3], ss[i], sx[i][3:]))
                    m.shapes[k, 18] = float(k)  # two way: the cloth's push comes back to the piece
            bodies.append(Body(b, bq[b, :3].astype(float), bq[b, 3:].astype(float), bqd[b, :3].astype(float),
                               bqd[b, 3:].astype(float), float(mass[b]), inertia[b].astype(float), com[b].astype(float),
                               bool(h.fixed), np.concatenate(samples) if samples else np.zeros((0, 3))))
        self.rigid = RigidSet(bodies, self.gravity, self._piece_statics(m.shapes), m.grids) if bodies else None
        # moving colliders' poses change every substep, so the pieces' copy is refreshed then
        self._moving_statics = any(int(b) >= 0 and int(b) not in self._piece_index for b in self._shape_body)
        if self.rigid is not None:
            self.rigid.contact_radius = max(float(m.radius), 1e-4)
        from ..cloth.hardware import hardware_path

        self._paths = {k: p for k, h in enumerate(self.hardware) if (p := hardware_path(h)) is not None}
        self.rides = None
        ridden = self._setup_holds(m, bodies)

        index: list[int] = []
        if ridden:
            self._refuse_shared(ridden, self._hold_v)
            index = sorted({k for k, _, _ in ridden})
            for k in index:
                bodies[k].ridden = True
            self.rides = RideSet(bodies, index, ridden)
            self.rides.sewn = np.array([k in self._put_on_with(ridden) for k in index])
        for k, b in enumerate(self._shape_body):  # which piece each collider belongs to (solid.slang SHAPE)
            p = self._piece_index.get(int(b))
            if p is not None:
                m.shapes[k, 19] = 2 + index.index(p) if bodies[p].ridden else 1

    def _put_on_with(self, ridden: list) -> set[int]:
        """The pieces a garment being sewn holds, straight or on a strap tied to one it holds: a canteen under its ring. Weightless
        until the garment is on, for nothing grips it yet: a canteen's weight drew the belt over the hips before it had closed.
        Pieces on a strap of their own fall at once: held level, it would be caught in the seams that close round it."""
        ties = {(k, name) for k, i, _ in ridden for name, o in self.objects.items() if o["start"] <= i < o["start"] + o["count"]}
        on, held = {name for name, o in self.objects.items() if o.get("put_on")}, set()
        while more := {k for k, name in ties if name in on} - held:
            held |= more
            on |= {name for k, name in ties if k in more}
        return held

    # -- cloth points held by something: pinned, sprung, dragged, let go -----------------------------------------
    def _hold_none(self) -> None:
        self._hold_v = np.zeros(0, np.int64)  # per pin: its cloth point
        self._hold_b = np.zeros(0, np.int64)  # the body that holds it
        self._hold_at = np.zeros((0, 3))  # where, in that body's frame (a drag: from the hand)
        self._hold_k = np.zeros(0)  # its spring's stiffness [N/m], 0 for a hard pin
        self._hold_span = np.zeros((0, 2))  # from when until when it holds [s]
        self._hold_drag = np.zeros(0, np.int64)  # the path it follows (into _hold_paths), -1 for none
        self._hold_paths: list[np.ndarray] = []
        self._hold_riders: list[tuple[np.ndarray, Riders]] = []  # pins that ride a body's moving skin
        self._hold_on: Any = np.zeros(0, bool)
        self._hold_slide: dict[int, np.ndarray] = {}  # pin -> how far from its place it starts
        self._ride_v = np.zeros(0, np.int64)  # cloth points a free piece lets go
        self._ride_end = np.zeros(0)  # when [s]
        self._ride_gone = np.zeros(0, bool)

    def _setup_holds(self, m, bodies: list) -> list:
        """Reads the model's attachments. Points a free piece holds hard are points of that piece, solved with it
        (rigid.RideSet): returned as (piece, cloth point, point on the piece). Every other one is a pin, aimed each substep
        (``_aim_pins``): hard, or a spring that a free piece feels too."""
        self._hold_none()
        if not self.model.holds:
            return []
        timed = {a: tp for tp in self._timed for a in tp["att"]}
        drags = {id(tp): q for q, tp in enumerate(t for t in self._timed if t["path"] is not None)}
        self._hold_paths = [tp["path"] for tp in self._timed if tp["path"] is not None]
        ridden, pins, going, kept = [], [], [], []
        for a, (i, b, at, k) in enumerate(self.model.holds):
            tp = timed.get(a, {"path": None, "release": None})
            end = np.inf if tp["release"] is None else float(tp["release"])
            piece = self._piece_index.get(int(b))
            if piece is not None and not bodies[piece].kinematic and not np.isfinite(k):
                ridden.append((piece, int(i), np.asarray(at, float)))
                if np.isfinite(end):
                    going.append((int(i), end))
                continue
            stiff = float(k) if np.isfinite(k) else 0.0
            if np.isfinite(k) and stiff <= 0.0:
                continue  # a spring that pulls with nothing
            m.add_pin(int(i), k=stiff)
            kept.append(a)
            pins.append((int(i), int(b), np.asarray(at, float), stiff, -np.inf if tp["path"] is None else float(tp["path"][0, 0]),
                         end, drags.get(id(tp), -1)))
        rows: dict[str, list[int]] = {}
        for q, a in enumerate(kept):
            if a in self._on_walkers:
                rows.setdefault(self._on_walkers[a], []).append(q)
        self._hold_slide = {q: self._slides[a] for q, a in enumerate(kept) if a in self._slides}
        self._hold_riders = [(np.array(q), Riders(self._walkers[name], np.array([self._ride_goals[kept[i]] for i in q]))) for name, q in rows.items()]
        if pins:
            v, b, at, k, t0, t1, drag = zip(*pins, strict=True)
            self._hold_v, self._hold_b, self._hold_drag = (np.array(c, np.int64) for c in (v, b, drag))
            self._hold_at, self._hold_k, self._hold_span = np.array(at), np.array(k), np.stack([t0, t1], 1)
            self._hold_on = np.zeros(len(pins), bool)
        if going:
            self._ride_v, self._ride_end = np.array([i for i, _ in going], np.int64), np.array([t for _, t in going])
            self._ride_gone = np.zeros(len(going), bool)
        return ridden

    def _aim_pins(self, bq: np.ndarray, h: float) -> np.ndarray:
        """Switch the pins that start or let go now and point each at where its holder is. Returns the targets. A drag
        takes its points as they lie when it starts, and keeps their spread around the hand."""
        from ..cloth.pattern import path_at
        from ..solid.model import quat_matrix

        t = self.time
        on: Any = (t >= self._hold_span[:, 0]) & (t < self._hold_span[:, 1])
        gone = t >= self._ride_end
        for q in np.unique(self._hold_drag[on & np.logical_not(self._hold_on) & (self._hold_drag >= 0)]):
            mine = self._hold_drag == q
            x = self.core.positions()[self._hold_v[mine]].astype(float)
            self._hold_at[mine] = x - x.mean(axis=0)
        if not (np.array_equal(on, self.core.pins_on) and np.array_equal(gone, self._ride_gone)):
            self.core.set_pins_on(on, self._ride_v[gone & ~self._ride_gone])
        self._hold_on, self._ride_gone = on, gone
        targets = self.core.pin_p[:, :3].astype(float)
        for b in np.unique(self._hold_b[self._hold_drag < 0]):
            mine = (self._hold_b == b) & (self._hold_drag < 0)
            targets[mine] = bq[b, :3] + self._hold_at[mine] @ quat_matrix(bq[b, 3:]).T
        for mine, riders in self._hold_riders:
            targets[mine] = riders.at(t)
        left = max(0.0, 1.0 - t / self.sew_time) if self.sew_time > 0 else 0.0
        if left > 0.0:
            for q, off in self._hold_slide.items():
                targets[q] += quat_matrix(bq[self._hold_b[q], 3:]) @ off * left
        for q, path in enumerate(self._hold_paths):
            mine = self._hold_drag == q
            targets[mine] = path_at(path, t) + self._hold_at[mine]
        self._hold_off = np.zeros_like(targets)  # how far from its target's point on the piece each is held
        self._damped = {}
        for sn, end in zip(self.snaps.snaps, self._snap_ends, strict=True):
            if len(end) > 2 and self.snaps.holds(sn, t):  # drawn to its piece from where the snap caught it
                apart = self.snaps.shut[sn.name][1]
                self._hold_off[end[1]] = apart * (self.snaps.gap(sn, t) / max(float(np.linalg.norm(apart)), 1e-12))
        targets -= self._hold_off
        self._damp_snaps(targets, h)
        self.core.set_pin_targets(targets)
        return targets

    def _damp_snaps(self, targets: np.ndarray, h: float) -> None:
        """A snap onto a loose piece pulls as a damped spring, on both halves alike: a bare spring threw a charm up twice as fast as it
        was drawn in. The solver knows held points by a target and a stiffness, so the damper goes into those two."""
        from ..solid.model import quat_matrix

        ends = [(sn, *end) for sn, end in zip(self.snaps.snaps, self._snap_ends, strict=True) if len(end) > 2 and self.snaps.holds(sn, self.time)]
        if not ends:
            return
        x = self.core.positions().astype(float)
        for sn, v, q, k, at in ends:
            b, stiff = self.rigid.bodies[k], float(self._hold_k[q])
            damp = 2.0 * float(np.sqrt(stiff * b.mass)) / h  # critical for the piece
            was = b.x + quat_matrix(b.q) @ at  # where the snap's half on the piece starts this substep
            nearer = self._hold_off[q] * (1.0 - self.snaps.gap(sn, self.time - h) / self.snaps.gap(sn, self.time))  # drawn in by now
            goes = targets[q] + self._hold_off[q] - was - nearer
            targets[q] = (stiff * targets[q] + damp * (x[v] + goes)) / (stiff + damp)
            self.core.pin_p[q, 3] = stiff + damp
            self._damped[q] = damp, x[v] - nearer, was

    def attachment_error(self) -> float:
        x = self.state_0.particle_q
        if self.time < self.sew_time and self._hold_slide:
            return super().attachment_error()  # still on their way
        off = [np.linalg.norm(x[self._hold_v[q]] - riders.at(self.time), axis=1).max() for q, riders in self._hold_riders]
        return max([super().attachment_error(), *map(float, off)])

    # -- snaps (cloth/snaps.py) ------------------------------------------------------------------------------------
    def _setup_snaps(self, scene: Scene, m) -> None:
        """A snap between two points of cloth is a spring, one to a rigid piece a springy pin: slack until it shuts."""
        from ..cloth.hardware import nearest_on_piece
        from ..solid.model import quat_matrix

        self.snaps, self._snap_ends = SnapSet([sn for sn in scene.snaps if sn.solver == self.name], SNAP_GAP), []
        self._seam_springs = len(m.spring)
        self._seam_k = m.spring_p[:, 1].copy()
        self._snap_damping = np.zeros(len(self.snaps.snaps))
        for sn in self.snaps.snaps:
            a = self._snap_point(sn.name, sn.a, sn.a_where, m.x)
            if sn.b in self._piece_index_of:
                k = self._piece_index_of[sn.b]
                h = self.hardware[k]
                if h.fixed:
                    raise ValueError(f"snap {sn.name!r}: {sn.b!r} is fixed hardware; attach the cloth to it instead")
                if sn.b_where:
                    raise ValueError(f"snap {sn.name!r}: hardware {sn.b!r} takes no location; its nearest point is used")
                if a in self._hold_v or m.mass[a] <= 0.0 or self.rides is not None and a in self.rides.vertex:
                    raise ValueError(f"snap {sn.name!r}: its first half is held by something already")
                body = self.rigid.bodies[k]
                at = nearest_on_piece(h, quat_matrix(body.q).T @ (np.asarray(m.x[a], float) - body.x))
                self._snap_ends.append((a, len(self._hold_v), k, at))
                m.add_pin(a, k=float(sn.stiffness))
                self._hold_v, self._hold_b = np.append(self._hold_v, a), np.append(self._hold_b, body.index)
                self._hold_at, self._hold_k = np.vstack([self._hold_at, at]), np.append(self._hold_k, float(sn.stiffness))
                self._hold_span = np.vstack([self._hold_span, [np.inf, np.inf]])
                self._hold_drag, self._hold_on = np.append(self._hold_drag, -1), np.append(self._hold_on, False)
                continue
            b = self._snap_point(sn.name, sn.b, sn.b_where, m.x)
            if a == b:
                raise ValueError(f"snap {sn.name!r} joins a point to itself")
            light = min([w for w in (float(m.mass[a]), float(m.mass[b])) if w > 0.0], default=0.0)
            self._snap_damping[len(self._snap_ends)] = 2.0 * float(np.sqrt(sn.stiffness * light))  # critical
            self._snap_ends.append((a, m.add_spring(a, b, 0.0)))
            if m.radii is not None:  # cloth this thick holds the halves that far apart
                self.snaps.touch = max(self.snaps.touch, float(m.radii[a, 0] + m.radii[b, 0]))

    @property
    def _piece_index_of(self) -> dict[str, int]:
        return {h.name: k for k, h in enumerate(self.hardware)}

    def _snap_point(self, snap: str, obj: str, where: str, x: np.ndarray) -> int:
        """The cloth point a snap's half sits on: the middle one where the place is a row of them."""
        if obj in self._piece_index_of:
            raise ValueError(f"snap {snap!r}: the first half must be on cloth, not on hardware {obj!r}")
        if obj not in self.objects:
            raise ValueError(f"snap {snap!r} joins garments, straps and hardware; {obj!r} is none of them (or not on this solver)")
        ids = np.array(self.select(obj, where))
        return int(ids[np.argmin(np.linalg.norm(x[ids] - x[ids].mean(axis=0), axis=1))])

    def _snaps_apart(self) -> np.ndarray:
        """From each snap's first half to its second, now."""
        from ..solid.model import quat_matrix

        x = self.core.positions().astype(float)
        out = []
        for end in self._snap_ends:
            if len(end) == 2:
                out.append(x[self.core.m.spring[end[1], 1]] - x[end[0]])
            else:
                b = self.rigid.bodies[end[2]]
                out.append(b.x + quat_matrix(b.q) @ end[3] - x[end[0]])
        return np.array(out).reshape(-1, 3)

    def _drive_snaps(self) -> None:
        """Shut the snaps whose time or whose other half has come."""
        self.snaps.look(self.time, self._snaps_apart())
        for sn, end in zip(self.snaps.snaps, self._snap_ends, strict=True):
            if len(end) > 2 and sn.name in self.snaps.shut:
                self._hold_span[end[1]] = self.snaps.shut[sn.name][0], np.inf if sn.release_time is None else sn.release_time

    def snap_gap(self, name: str) -> float:
        """How far apart a snap's two halves are now [m]."""
        return float(np.linalg.norm(self._snaps_apart()[[sn.name for sn in self.snaps.snaps].index(name)]))

    def snap_state(self, name: str) -> dict:
        """Whether a snap is shut, when it engaged (None: not yet), and how far apart its halves are."""
        return self.snaps.state(name, self.time, self.snap_gap(name))

    def _aim_springs(self) -> None:
        """Seams closing, and snaps shutting and opening."""
        if not len(self.core.m.spring):
            return
        n = self._seam_springs
        rest, k, damping = self.core.m.spring_p[:, :3].copy().T
        if n:
            rest[:n] = self.model.spring_rest_length
            # closed, the thread holds: a seam under load (gathers, a snagged hem) would stand millimetres open at the pull it was sewn
            # with, and a fold of what is worn under it would slip out there as the garment is drawn in
            held = np.clip((self.time / self._sew_for - SEWN) / SEAM_SETS, 0.0, 1.0) if self._sew_for > 0.0 else 1.0
            k[:n] = self._seam_k * np.where(np.array(self._spring_rest) > 0.0, 1.0, 1.0 + (SEAM_HOLDS - 1.0) * held)
        if len(rest) > n:
            got = self.snaps.springs(self.time)
            for q, end in enumerate(self._snap_ends):
                if len(end) == 2:
                    rest[end[1]], k[end[1]] = got[0][q], got[1][q]
                    damping[end[1]] = self._snap_damping[q] if k[end[1]] > 0 else 0.0  # an open snap drags at nothing
        now = np.stack([rest, k])
        if self._spring_seen is None or not np.array_equal(now, self._spring_seen):
            self.core.set_spring_rest(rest, k, damping)
            self._spring_seen = now

    def _stiffen(self) -> None:
        """Woven cloth gives less once its threads are pulled straight, but not before the garment is sewn: the seams draw its
        panels in far past that, and cloth that stiff would be snatched over the body's edges."""
        now = float(np.clip((self.time - self._sew_for) / STRAIGHT_SETS, 0.0, 1.0)) if self._sew_for > 0.0 else 1.0
        if not self._straight or now == self._stiffened:
            return
        self._stiffened = now
        lock = self.core.m.tri_lock.copy()
        for tris, _size, k in self._straight:
            lock[tris, 1] = now * k
        self.core.set_locks(lock)

    # -- a garment blown up from inside ----------------------------------------------------------------------------
    def _setup_pressure(self, m) -> None:
        """Per point of an inflated garment's triangles: the pressure, signed so that it pushes away from the garment's middle
        (panel by panel, as the garment starts)."""
        self._puff: np.ndarray | None = None
        p = np.zeros(len(m.tri))
        for o in self.objects.values():
            if not o.get("pressure"):
                continue
            a, c = o["start"], o["count"]
            x = m.x[a:a + c].astype(float)
            mine = np.flatnonzero((m.tri[:, 0] >= a) & (m.tri[:, 0] < a + c))
            for lo, hi in o["panel_ranges"].values() or [(0, c)]:
                sel = mine[(m.tri[mine, 0] >= a + lo) & (m.tri[mine, 0] < a + hi)]
                t = m.tri[sel] - a
                out = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]).sum(0) @ (x[lo:hi].mean(0) - x.mean(0))
                p[sel] = o["pressure"] if out >= 0 else -o["pressure"]
        if p.any():
            self._puff = p

    def _press_out(self, f: np.ndarray) -> None:
        assert self._puff is not None
        x, t = self.core.positions().astype(float), self.core.m.tri
        push = (self._puff / 6.0)[:, None] * np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        for c in range(3):
            np.add.at(f, t[:, c], push.astype(np.float32))

    # -- bodies that change shape through the shot (cloth/walkers.py) ---------------------------------------------------
    def _walk(self, dt: float) -> None:
        """Set the walkers where they are now: they glide on through the ``dt`` ahead (SolidCore.cmesh_glides)."""
        t = self.time
        if self._soft:
            self._collect_body_impulses()
        moved = False
        for name, w in self._walkers.items():
            if len(w.times) < 2:
                continue
            moved = True
            start, cnt, tris, _, _ = self._bodies[name]
            x, v = w.at(t)
            soft = self._soft.get(name)
            if soft is not None:
                felt, self._body_dt[name] = self._body_dt.get(name, 0.0), 0.0
                if felt > 0:
                    soft.press(self._imp_acc[start:start + cnt], felt, dt)
                    self._imp_acc[start:start + cnt] = 0.0
                x[soft.ids] += soft.at
                v[soft.ids] += soft.v
            self._bodies[name] = (start, cnt, tris, x.astype(np.float32), v.astype(np.float32))
        grips = self._slippery is not None and self.time >= self._slippery[1]
        if grips != self._grips:
            self._grips = grips
            self._push_mesh(rebuild=True)
        elif moved:
            self._push_mesh(rebuild=False)

    def _look_often(self, dt: float) -> bool:
        return (self._skins is not None or self._puff is not None or self.snaps.busy(self.time, dt)
                or bool(self._soft) or any(w.moves(self.time, dt) for w in self._walkers.values()))

    def _holds_from(self, on, at, gone) -> None:
        """Put the pins and the points a piece holds back as they were (``reset``, ``restore``)."""
        self._hold_on, self._hold_at, self._ride_gone = on.copy(), at.copy(), gone.copy()
        if len(self._ride_v) and self.rides is not None:
            self.core.set_riders(self.rides.counts, self.rides.body, self.rides.vertex, self.rides.local)
        if len(self._hold_v) or len(self._ride_v):
            self.core.set_pins_on(on, self._ride_v[gone])

    def _refuse_shared(self, ridden: list, held: np.ndarray) -> None:
        """A cloth point a free piece holds is a point of that piece, so nothing else can hold it as well."""
        mass = self.model.particle_mass
        pinned = {int(i) for i in held}
        owner: dict[int, int] = {}
        for k, i, _ in ridden:
            other = None
            if owner.setdefault(i, k) != k:
                other = f"hardware {self.hardware[owner[i]].name!r}"
            elif i in pinned or mass[i] <= 0.0:
                other = "something fixed or moving"
            if other:
                raise ValueError(f"cloth held by free hardware {self.hardware[k].name!r} and {other} at the same points "
                                 "(the unified cloth solver takes one holder a point)")

    def _piece_statics(self, shapes: np.ndarray) -> np.ndarray:
        """The colliders the pieces bump into, where they are now: static ones and moving ones (a turning torso),
        not the pieces themselves. A piece that passed through a moving body would drag its held cloth points into
        it, and the pins and the body's contact would pull those points apart until the solve blew up."""
        from ..solid.model import S_GRID, S_PLANE

        keep = [k for k, b in enumerate(self._shape_body)
                if int(b) not in self._piece_index and int(shapes[k, 0]) in (S_PLANE, 1, 2, 3, S_GRID)]
        return np.asarray(shapes[keep], np.float32).reshape(len(keep), shapes.shape[1] if len(shapes) else 24)

    def _mesh_start(self) -> int:
        pts0 = self._static_mesh[0]
        return (0 if pts0 is None else len(pts0)) + sum(b[1] for b in self._bodies.values())

    def _collect_body_impulses(self) -> None:
        got = self.core.body_impulses()
        if self._imp_acc is None or len(self._imp_acc) != len(got):
            self._imp_acc = np.zeros_like(got)
        self._imp_acc += got

    # -- bodies under the cloth (coupling/body.py) -----------------------------------------------------------------
    def _push_mesh(self, rebuild: bool, surf=None) -> None:
        pts0, tri0 = self._static_mesh
        parts_x = [] if pts0 is None else [pts0]
        parts_v = [] if pts0 is None else [np.zeros_like(pts0)]
        parts_t = [] if tri0 is None else [tri0]
        for name, (start, _cnt, tris, x, v) in self._bodies.items():
            late = self.time - self._body_seen.get(name, self.time)  # a hair's shell, told less often than the skins: it has glided on
            parts_x.append(x + np.float32(late) * v if self.core.cmesh_glides and late > 0 else x)
            parts_v.append(v)
            parts_t.append(tris + start)
        if not parts_x:
            return
        x, v, t = np.concatenate(parts_x), np.concatenate(parts_v), np.concatenate(parts_t)
        if not rebuild:
            self.core.set_collider_mesh(x, None, v)
            return
        mu = np.full(len(x), -1.0, np.float32)
        if self._static_mu is not None:
            mu[:len(self._static_mu)] = self._static_mu
        for name, (start, cnt, *_) in self._bodies.items():
            mu[start:start + cnt] = self._body_mu.get(name, -1.0)
            if name in self.worn_bodies and self._slippery is not None and not self._grips:
                mu[start:start + cnt] = self._slippery[0]
        self.core.set_collider_mesh(x, t, v, mu)

    @staticmethod
    def _hair_body(name: str) -> str:
        return f"hair volume {name}"

    def set_volume_collider(self, source: str, name: str, points: np.ndarray, velocities: np.ndarray) -> None:
        """Move Hair Object ``name``'s volume shell (``HairSolver.volume_hulls``)."""
        from ..coupling.body import BodySurface

        if name in self._hair_volumes:
            tris = self._bodies[self._hair_body(name)][2]
            self.set_body_surface(BodySurface(self._hair_body(name), points, velocities, tris))

    def set_body_surface(self, surf) -> None:
        """A body under the cloth (coupling.body.BodySurface): its skin as it is now (it may change shape every
        call). The first call for a name adds it."""
        x = np.ascontiguousarray(surf.x, np.float32).reshape(-1, 3)
        v = np.ascontiguousarray(surf.v, np.float32).reshape(-1, 3)
        new = surf.name not in self._bodies
        if new:
            start = self._mesh_start()
            from ..solid.model import outward

            tris = outward(x, np.asarray(surf.triangles, np.int64).reshape(-1, 3)).astype(np.int32)
            self._bodies[surf.name] = (start, len(x), tris, x, v)
            self._imp_acc = None  # the collider mesh grows: impulses start again
        else:
            start, cnt, tris, _, _ = self._bodies[surf.name]
            if len(x) != cnt:
                raise ValueError(f"body {surf.name!r}: the skin's point count changed ({cnt} -> {len(x)})")
            self._bodies[surf.name] = (start, cnt, tris, x, v)
        self._body_seen[surf.name] = self.time
        self._push_mesh(rebuild=new)

    def press_on(self, characters) -> None:
        """Cloth on skin that moves (solvers/character.py ``flesh_ahead``, ``press_flesh``): every frame the cloth meets the
        skin on its way to where the character solver has it at the frame's end, and what the cloth pressed on it goes into
        simulated flesh's next frame."""
        self._skins, self._skin_frame, self._skin_way = characters, -1, {}
        self.core.cmesh_glides = True

    def _skin_move(self, dt: float) -> None:
        """The skins under the cloth, ``dt`` on from now."""
        from ..coupling.body import BodySurface

        fps = float(self.scene.settings.fps)
        frame = int(np.floor(self.time * fps + 1e-3))
        if frame != self._skin_frame:
            if frame > self._skin_frame >= 0:
                for name in self._skin_way:
                    self._skins.press_flesh(self.body_contact(name))
            self._skin_frame = frame
            self._skin_way = {n: w for n, w in self._skins.flesh_ahead(frame / fps).items() if n not in self.worn_bodies}
        w = min(1.0, max(0.0, self.time * fps - frame))
        for name, (a, b, tris) in self._skin_way.items():
            self.set_body_surface(BodySurface(name, a + w * (b - a), (b - a) * fps, tris))

    def positions(self, name: str | None = None) -> np.ndarray:
        if name is not None and name in self.worn_bodies:  # the body as the clothes meet it, pressed in where they lie
            return self._bodies[name][3]
        return super().positions(name)

    def body_contact(self, name: str):
        """What the cloth pressed on body ``name`` since the last call (coupling.body.BodyContact)."""
        from ..coupling.body import contact_from_impulses

        start, cnt, tris, x, _ = self._bodies[name]
        self._collect_body_impulses()
        imp = self._imp_acc[start:start + cnt].copy()
        self._imp_acc[start:start + cnt] = 0.0
        dt, self._body_dt[name] = self._body_dt.get(name, 0.0), 0.0
        return contact_from_impulses(name, imp, dt, x, tris)

    def snapshot(self):
        pieces: list | None = None
        if self.rigid is not None:
            pieces = [(b.x.copy(), b.q.copy(), b.v.copy(), b.w.copy()) for b in self.rigid.bodies]
            if self.rides is not None:
                pieces.append(tuple(a.copy() for a in self.rides.kept()))
        bodies = (self.state_0.body_q.copy(), self.state_0.body_qd.copy()) if self.model.body_count else None
        holds = (self._hold_on.copy(), self._hold_at.copy(), self._ride_gone.copy(), self._hold_span.copy(), self.snaps.saved(),
                 {n: (s.at.copy(), s.v.copy()) for n, s in self._soft.items()})
        return (self.core.positions(), self.core.velocities(), self.core.read("vprev"), self.time, self._tau, pieces, bodies, holds)

    def restore(self, snap) -> None:
        x, v, vp, self.time, self._tau, pieces, bodies, holds = snap
        self._hold_span = holds[3].copy()
        self.snaps.restore(holds[4])
        for n, (at, sv) in holds[5].items():
            self._soft[n].at[:], self._soft[n].v[:] = at, sv
        if not (np.array_equal(holds[0], self._hold_on) and np.array_equal(holds[2], self._ride_gone)):
            self._holds_from(*holds[:3])
        if pieces is not None:
            if self.rides is not None:
                rd = self.rides
                rd.rate, rd.rate_before, rd.have_rate, rd.push, rd.push_k = (a.copy() for a in pieces[-1])
                pieces = pieces[:-1]
            for b, (bx, q, bv, w) in zip(self.rigid.bodies, pieces, strict=True):
                b.x, b.q, b.v, b.w = bx.copy(), q.copy(), bv.copy(), w.copy()
        if bodies is not None:
            self.state_0.body_q.assign(bodies[0])
            self.state_0.body_qd.assign(bodies[1])
        self.core.write_state(x, v)
        self.core.b["vprev"].copy_from_numpy(np.ascontiguousarray(vp, np.float32).ravel())
        self.core._fresh = False
        self.state_0.particle_q.assign(x)
        self.state_0.particle_qd.assign(v)

    def reset(self) -> None:
        super().reset()
        self._skin_frame, self._skin_way = -1, {}
        for soft in self._soft.values():
            soft.reset()
        if self._grips:
            self._grips = False
            self._push_mesh(rebuild=True)
        if self.core is not None and self._still:
            self.core.hold(np.zeros(self.core.m.n, bool), self.state_0.particle_qd)
        self._still: set[str] = set()  # the pieces the core holds in place (_hold_still)
        self.snaps.reset()
        for end in self._snap_ends:
            if len(end) > 2:
                self._hold_span[end[1]] = np.inf
        # nothing a run handed over or held survives it: drag impulses for the water and air, the water's last
        # flow, the impulses and times owed to the bodies
        self._air_j = None
        self._water_j = {}
        self._flows = {}
        self._imp_acc = None
        self._body_dt, self._body_seen = {}, {}
        if self.rigid is not None:
            bq = self.state_0.body_q.reshape(-1, 7)
            bqd = self.state_0.body_qd.reshape(-1, 6)
            for b in self.rigid.bodies:
                b.x, b.q = bq[b.index, :3].astype(float), bq[b.index, 3:].astype(float)
                b.v, b.w = bqd[b.index, :3].astype(float), bqd[b.index, 3:].astype(float)
            if self.rides is not None:
                self.rides.reset()
        if self.core is not None:
            q = self.state_0.particle_q
            if self.tears is not None:
                self.tears.reset()
                self.core.m.drag = self._whole_drag.copy()
                q = q.copy()
                for p in self.tears.parts:
                    q[p.start + p.count:p.start + p.count + p.spare] = ASIDE
                self.core.retopo(q, np.zeros_like(q), self.tears.host, self._contact_rest())
                self._sync_torn()
            self.core.write_state(q, np.zeros_like(q))
            self.core._fresh = True
            self.core.coarse_again()
            self._holds_from(np.zeros(len(self._hold_v), bool), self._hold_at, np.zeros(len(self._ride_v), bool))

    def _update_shapes(self, dt: float) -> None:
        if not len(self._shape_ids) or not self.model.body_count:
            return
        from ..solid.model import world_pose

        bq = self.state_0.body_q.reshape(-1, 7)
        bqd = self.state_0.body_qd.reshape(-1, 6)
        sx = self.model.shape_transform.reshape(-1, 7)
        com = self.model.body_com.reshape(-1, 3)
        s = self.core.shapes.copy()
        for k, (i, b) in enumerate(zip(self._shape_ids, self._shape_body, strict=True)):
            if b < 0:
                continue
            p, q = world_pose(sx[i], bq[b])
            s[k, 1:4], s[k, 4:8] = p, q
            # body_qd: the centre of mass's velocity, then angular; the shape's centre moves with both
            c = world_pose(np.array([*com[b], 0, 0, 0, 1.0]), bq[b])[0]
            s[k, 11:14], s[k, 14:17] = bqd[b, :3] + np.cross(bqd[b, 3:], p - c), bqd[b, 3:]
        if self._blades:
            s[self._blade_shapes, 1:4] = ASIDE
        self.core.set_shapes(s)

    def step(self, dt: float) -> None:
        self.step_many(dt, 1)

    def step_many(self, dt: float, n: int) -> None:
        """``n`` substeps of ``dt`` in one submit (at most 64 at a time)."""
        if any(self.asleep.values()) and self._due(dt * n):
            self._wake_all()
        if self._hold_still():
            self.time += dt * n
            self._tau += dt * n
            return
        most = min(SKIN_SUBSTEPS if self._look_often(dt * n) else 64, 64 if self.tears is None else TEAR_SUBSTEPS)
        while n > most:
            self.step_many(dt, most)
            n -= most
        if self._skins is not None:
            self._skin_move(dt * n)
        if self._walkers:
            self._walk(dt * n)
        if self._snap_ends:
            self._drive_snaps()
        if self._sewing != self.sewing:
            self._sewing = self.sewing
            self.core.friction_scale = 0.0 if self._sewing else 1.0
            self.core.gravity_on = 0.0 if self._sewing else 1.0
            # an older matrix knows nothing of the seams and contacts that just closed, and its steps throw the cloth about
            self.core.coarse_every = 0.0 if self._sewing else self.core.COARSE_EVERY
        self._sew()
        self._ease_rest()
        self._aim_springs()
        self._stiffen()
        self._sync_field_parts()
        f = self._forces()  # so far what presses on the surface, and the drag's pull towards a gas's moving air
        water = self._water_drag(dt)
        blown = None if self._air_u is None else self._drag()[:, None] * self._air_u
        pull = np.zeros_like(f)
        wind = self._force_wind(pull)
        f += pull
        self._still_air(wind, blown if wind is None else pull if blown is None else pull + blown)
        self._force_push(f, dt * n)
        if self._puff is not None:
            self._press_out(f)
        if water is not None or wind is not None:
            c = (self._drag() if wind is None else wind).astype(np.float64)
            for ids, k, target in (water or {}).values():
                np.add.at(c, ids, k)
                np.add.at(f, ids, (k[:, None] * target).astype(np.float32))
            self.core.set_drag(c.astype(np.float32))
            self._water_on = True
        elif getattr(self, "_water_on", False):
            self.core.set_drag(self._drag())
            self._water_on = False
        self.core.set_external_forces(f)
        if self.rigid is not None or len(self._hold_v):
            for _ in range(n):
                self._substep_with_pieces(dt)
        else:
            self.time += dt * n
            self._tau += dt * n
            self._drive()
            self._update_shapes(dt)
            self.core.step(dt * n, n)
            self._after(dt, n)
        if self.tears is not None:
            self._look_for_tears()
        air_u = getattr(self, "_air_u", None)
        if air_u is not None and getattr(self, "_gas_src", None) is not None:
            # the air drag's impulse goes back to the gas reversed, at the points' end positions (air_impulses)
            slow = air_u - self.core.velocities()
            nn = self._normals()
            slow = 0.1 * slow + 0.9 * (slow * nn).sum(1)[:, None] * nn  # along the sheet a tenth acts (solid.slang air_slip)
            j = -(self._drag()[:, None].astype(np.float64) * slow) * dt * n
            self._air_j = j if getattr(self, "_air_j", None) is None or self._air_j.shape != j.shape else self._air_j + j
        if water is not None:  # the drag's impulse, over the call at the end velocity, goes to the water reversed
            v = self.core.velocities().astype(np.float64)
            acc = self.__dict__.setdefault("_water_j", {})
            for src, (ids, k, target) in water.items():
                j = -(k[:, None] * (target - v[ids])) * dt * n
                acc[src] = j if src not in acc or acc[src].shape != j.shape else acc[src] + j

    def _due(self, dt: float) -> bool:
        """Whether the clock moves something in the next ``dt``, which sleeping cloth has to wake for: a pin or a snap that
        takes hold or lets go, a drag under way, a body that walks."""
        t0, t1 = self.time - 1e-9, self.time + dt + 1e-9
        when = [*self._hold_span.ravel(), *self._ride_end]
        for sn in self.snaps.snaps:
            when += [t for t in (sn.engage_time, sn.release_time) if t is not None]
            if self.snaps.holds(sn, self.time) and self.snaps.gap(sn, self.time) > self.snaps.touch:
                return True  # still closing
        return (any(t0 <= t <= t1 for t in when) or any(p[0, 0] < t1 and p[-1, 0] > t0 for p in self._hold_paths)
                or self._skins is not None or any(w.moves(self.time, dt) for w in self._walkers.values()))

    def _hold_still(self) -> bool:
        """Pieces asleep, or frozen off screen, stay where they are. True when that is all of them: nothing to solve."""
        still = {n for n in self.objects if self.asleep.get(n) or n in self.frozen}
        if still != self._still:
            held = np.zeros(self.core.m.n, bool)
            for n in still:
                held[self.objects[n]["start"] : self.objects[n]["start"] + self.objects[n]["count"]] = True
            self.core.hold(held, self.state_0.particle_qd)
            self._still = still
        return self._all_asleep() or self._all_held()

    def _still_air(self, c, pull) -> None:
        """Tell the core which part of the drag is the sheet's in air, and how that air moves: its pull ``pull`` [N] over
        its drag ``c`` (None: the cloth's own)."""
        own = c is None
        c = self._drag() if own else c
        if own and pull is None:
            if self._air_told is c:
                return
            self.core.set_air(None, c)
            self._air_told = c
            return
        self.core.set_air(np.divide(pull, c[:, None], out=np.zeros_like(pull), where=c[:, None] > 0), c)
        self._air_told = None

    def _normals(self) -> np.ndarray:
        x, tris = self.core.positions().astype(float), np.asarray(self.core.m.tri, np.int64)
        n = np.zeros_like(x)
        face = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
        for k in range(3):
            np.add.at(n, tris[:, k], face)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]

    def _forces(self) -> np.ndarray:
        f = np.zeros((self.core.m.n, 3), np.float32)
        sf = getattr(self, "_surface_forces", {})
        if sf and getattr(self, "_surface_ids", None) is not None:
            ids = self._surface_ids
            for ff in sf.values():
                np.add.at(f, ids, ff)
        field = getattr(self, "_gas_field", None)
        if field is not None and self.air_drag > 0 and self.core.m.n:
            # moving air (coupling mode "field"): the drag's c v part is implicit in the solve, its c u part comes in
            # as a force, so the cloth is pulled towards the air's velocity as its faces' drag would
            import warp as wp

            dev = field.u.device
            pts = wp.array(self.core.positions(), dtype=wp.vec3, device=dev)
            out = wp.zeros(self.core.m.n, dtype=wp.vec3, device=dev)
            wp.launch(_gas_sampler(), self.core.m.n, [field.view, field.u, field.v, field.w, pts, out], device=dev)
            self._air_u = out.numpy()
            f += self._drag()[:, None] * self._air_u
        else:
            self._air_u = None
        return f

    # -- the scene's force objects (docs/FORCES.md) ------------------------------------------------------------
    def set_forces(self, field) -> None:
        self._wind = field
        self._wind_rows = self._force_rows(field)

    def _force_push(self, f: np.ndarray, dt: float) -> None:
        """Add to ``f`` what acts on the cloth's mass: pushes, springs, drag, magnets."""
        from ..coupling.forces import FEELS, kick

        field, who = getattr(self, "_wind", None), FEELS["cloth"]
        if field is None or not self.core.m.n or not field.has_pull(who, self._wind_rows):
            return
        x, v = self.core.positions().astype(float), self.core.velocities().astype(float)
        mass = self.model.particle_mass
        f += ((mass / dt)[:, None] * (kick(v, field.act(x, v, who, self._wind_rows), dt) - v)).astype(np.float32)

    def _force_wind(self, f: np.ndarray) -> np.ndarray | None:
        """Add the pull of the wind of force objects to ``f``; returns the drag that goes with it (the cloth's own, more
        where a force grips harder), or None when none blows."""
        from ..coupling.forces import FEELS, slip_at

        field, who = getattr(self, "_wind", None), FEELS["cloth"]
        if field is None or not field.has_air(who) or self.air_drag <= 0 or not self.core.m.n:
            return None
        if getattr(self, "_blow", None) is None:
            from ..coupling.forces_gpu import PointForces

            self._blow = SimpleNamespace(points=PointForces(self.core.dev, field, who))
        x = self.core.positions().astype(float)
        rows = self._wind_rows
        same = bool(len(rows)) and bool((rows == rows[0]).all())
        u, w = field.wind(x, who, self._blow.points, rows=int(rows[0]) if same else rows)
        w = w * field.dry(x)
        slip = slip_at(field.recs, x, who, field.weights(rows))
        if slip.any():  # only the wind square to the sheet
            n = self._normals()
            u = u - slip[:, None] * (u - (u * n).sum(1)[:, None] * n)
        f += ((self._drag() * w)[:, None] * u).astype(np.float32)
        return self._drag() * np.maximum(w, 1.0)

    # -- field parts (FS4) read from their bricks in the contact solve ----------------------------------------
    def _sync_field_parts(self) -> None:
        """Field parts that come as bricks are contacts inside the solve (S_FIELD shapes: edge points, friction,
        implicit stiffness, like the analytic colliders); their stores are packed once per shape version."""
        fields = [(name, fc) for name, fc in sorted(self._fields.items()) if fc.bricks is not None and fc.count]
        if not fields:
            if getattr(self, "_part_key", None):
                self.core.set_field_parts(None, None)
                self._part_key = None
            return
        from ..simkit.bricks import SimBricks
        from ..solid.model import field_part_records

        key = tuple((name, fc.version, fc.count) for name, fc in fields)
        if key != getattr(self, "_part_key", None):
            stores = [st for _, fc in fields for st in (fc.bricks() if fc.bricks is not None else [])]
            self._simbricks = SimBricks(self.core.dev, stores)
            self._part_key = key
        rows, base = [], 0
        for _, fc in fields:
            r = field_part_records(fc)
            r[:, 22] += base
            base += fc.count
            rows.append(r)
        self.core.set_field_parts(self._simbricks, np.concatenate(rows))

    # -- cloth in moving air (gas, coupling rule "field") ------------------------------------------------------
    def set_velocity_field(self, source: str, field) -> None:
        """Feel a gas solver's moving air: drag pulls the cloth along with it, and (gas solvers that take it)
        the same drag's impulse goes back into the air through ``air_impulses``."""
        self._gas_field = field
        self._gas_src = source if field is not None else None

    def air_impulses(self, target: str):
        """(points, impulses [N s]) this cloth's air drag gave ``target``'s air since the last call; resets."""
        j = getattr(self, "_air_j", None)
        if j is None or getattr(self, "_gas_src", None) != target:
            return None
        self._air_j = None
        return self.core.positions(), j

    # -- cloth in water (solvers/liquid.py set_surface: a porous sheet) -------------------------------------------
    def set_surface_flow(self, source: str, flow) -> None:
        """The water at the cloth (rule cloth -> liquid, lagged): (water density, cell, share of the water's last
        step each surface point sat in water, the water's velocity there). Each wet point follows the water's
        velocity along its normal through a drag implicit in this solve, ``c = rho_w A dx / h`` (a cell of water
        carried with the point over a substep), so a light sheet is stopped by the water's mass instead of
        punching through, and sinks only as fast as its weight beats that drag. None clears it."""
        if not hasattr(self, "_flows"):
            self._flows = {}
        if flow is None:
            self._flows.pop(source, None)
        else:
            self._flows[source] = flow

    def surface_impulses(self, target: str):
        """The impulse [N s] this cloth's water drag gave ``target``'s water at each surface point since the last
        call (equal and opposite to what the cloth took); resets."""
        acc = getattr(self, "_water_j", {}).pop(target, None)
        return acc

    def _surface_objects(self) -> list:
        return [o for name, o in self.objects.items() if o.get("kind") in ("garment", "strap") and not name.startswith("__")]

    def _water_drag(self, h: float):
        """Per source: (surface ids, drag [N s/m] per surface point, target velocity per point); None if dry."""
        flows = getattr(self, "_flows", None)
        if not flows:
            return None
        objs = self._surface_objects()
        if not objs:
            return None
        ids = np.concatenate([np.arange(o["start"], o["start"] + o["count"]) for o in objs])  # surface() order
        n = self.core.m.n
        x, v = self.core.positions().astype(np.float64), self.core.velocities().astype(np.float64)
        tris = np.concatenate([o["triangles"] + o["start"] for o in objs])
        fn = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
        nrm, area = np.zeros((n, 3)), np.zeros(n)
        for j in range(3):
            np.add.at(nrm, tris[:, j], fn)
            np.add.at(area, tris[:, j], np.linalg.norm(fn, axis=1) / 6.0)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
        out = {}
        for src, (rho, dx, wet, u) in flows.items():
            if len(wet) != len(ids):
                continue
            k = rho * area[ids] * np.asarray(wet, np.float64) * dx / h
            nn = nrm[ids]
            un = np.einsum("ij,ij->i", np.asarray(u, np.float64), nn)
            vi = v[ids]
            target = vi + (un - np.einsum("ij,ij->i", vi, nn))[:, None] * nn  # the water's normal velocity, own tangent
            out[src] = (ids, k, target)
        return out or None

    def _substep_with_pieces(self, h: float) -> None:
        """One substep with rigid pieces and held points: pieces the cloth holds are solved with it; loose ones step
        after it, against what the cloth did (solid/rigid.py)."""
        from ..solid.model import quat_mul
        from ..solid.rigid import rotvec_of

        self.time += h
        self._tau += h
        self._drive()
        rs = self.rigid
        bq = self.state_0.body_q.reshape(-1, 7)
        bqd = self.state_0.body_qd.reshape(-1, 6)
        if rs is not None:
            self._move_by_keys(h)
            rs.predict(h)
            rows = np.zeros((0, 1), np.float32)
            if self.rides is not None:
                rows = self.rides.begin(h, rs.gravity, bool(self._sewing))
                self.core.b["rb"].copy_from_numpy(rows.ravel())
            for b in rs.bodies:  # the cloth sees the pieces where they are predicted to be, moving as they move
                bq[b.index, :3], bq[b.index, 3:] = b.xp, b.qp
                if b.ridden:
                    turn = rotvec_of(quat_mul(b.qp, np.array([-b.q[0], -b.q[1], -b.q[2], b.q[3]])))
                    bqd[b.index, :3], bqd[b.index, 3:] = (b.centre(b.xp, b.qp) - b.centre()) / h, turn / h
                    continue
                bqd[b.index, :3], bqd[b.index, 3:] = b.v + (0 if b.kinematic else h) * rs.gravity, b.w
            self.state_0.body_q.assign(bq)
            self.state_0.body_qd.assign(bqd)
        self._update_shapes(h)
        if rs is not None and self._moving_statics:
            rs.statics = self._piece_statics(self.core.shapes)
        if len(self._hold_v) or len(self._ride_v):
            self._aim_pins(bq, h)
        self.core.step(h, 1)
        if rs is not None:
            loads, springs = self._piece_loads(h, bq), self._piece_springs()
            if self.rides is not None:
                got = self.core.b["rb"].to_numpy().view(np.float32).reshape(-1, rows.shape[1])[:len(rows)]
                self.rides.end(h, got, springs)
            rs.solve(h, springs, loads)
            for b in rs.bodies:
                bq[b.index, :3], bq[b.index, 3:] = b.x, b.q
                bqd[b.index, :3], bqd[b.index, 3:] = b.v, b.w
            self.state_0.body_q.assign(bq)
            self.state_0.body_qd.assign(bqd)
        self._after(h, 1)

    def _move_by_keys(self, h: float) -> None:
        """Fixed pieces with keys: where they are at the end of this substep, moving as they get there."""
        from ..solid.model import quat_mul
        from ..solid.rigid import rotvec_of
        from .animated import sample

        for k, path in self._paths.items():
            b = self.rigid.bodies[k]
            (x0, q0), (b.x, b.q) = sample(path, self.time - h), sample(path, self.time)
            b.v = (b.centre() - b.centre(x0, q0)) / h
            b.w = rotvec_of(quat_mul(b.q, np.array([-q0[0], -q0[1], -q0[2], q0[3]]))) / h

    def _piece_springs(self) -> list:
        """What springy attachments pull free pieces by: (piece, point on it, where that is drawn to, stiffness): the push back of
        the pull on the cloth point (_aim_pins), or the two would drive each other along."""
        from ..solid.model import quat_matrix

        free = [q for q in np.flatnonzero(self._hold_on & (self._hold_k > 0))
                if (k := self._piece_index.get(int(self._hold_b[q]))) is not None and not self.rigid.bodies[k].kinematic]
        if not free:
            return []
        x = self.core.positions().astype(float)
        out = []
        for q in free:
            k, at, v, stiff, more = self._piece_index[int(self._hold_b[q])], self._hold_at[q], x[self._hold_v[q]], self._hold_k[q], np.zeros(3)
            pulled = v + self._hold_off[q]
            if q in self._damped:  # the damper's pull now, with its stiffness counted in
                damp, start, was = self._damped[q]
                b = self.rigid.bodies[k]
                at_now = b.xp + quat_matrix(b.qp) @ at
                more = damp * ((v - start) - (at_now - was)) - damp * (pulled - at_now)
                stiff += damp
            out.append((k, at, pulled, stiff, more))
        return out

    def _piece_loads(self, h: float, bq: np.ndarray) -> dict[int, tuple]:
        """What the cloth's contact gave each piece over the substep: force and torque about its centre of mass."""
        from ..solid.model import quat_matrix

        loads: dict[int, list] = {}
        rs = self.rigid
        centre = {k: b.xp + quat_matrix(b.qp) @ b.com for k, b in enumerate(rs.bodies)}
        imp = self.core.shape_impulses() if len(self._shape_ids) else np.zeros((0, 6))
        self._shape_imp_left = imp  # mirror reactions still read it in _after

        def add(k, F, T, pts, fs):
            acc = loads.setdefault(k, [np.zeros(3), np.zeros(3), [], []])
            acc[0] += F
            acc[1] += T
            acc[2].append(pts)
            acc[3].append(fs)

        vimp, vshape = self.core.vertex_shape_impulses() if len(imp) else (np.zeros((0, 3)), np.zeros(0, np.int32))
        x = self.core.positions().astype(float) if len(imp) else np.zeros((0, 3))
        for k_shape, b in enumerate(self._shape_body):
            k = self._piece_index.get(int(b))
            if k is None or not len(imp):
                continue
            F = imp[k_shape, :3] / h
            p = self.core.shapes[k_shape, 1:4].astype(float)
            on = vshape == k_shape  # where the cloth pushes: the stiffness acts at those points
            add(k, F, imp[k_shape, 3:] / h + np.cross(p - centre[k], F), x[on], vimp[on] / h)
        return {k: (v[0], v[1], np.concatenate(v[2]), np.concatenate(v[3])) for k, v in loads.items()}

    def _after(self, dt: float, n: int) -> None:
        """Write the cloth back into the state others read, push it out of field parts, hand reactions to the rigid solver."""
        for b in self._bodies:
            self._body_dt[b] = self._body_dt.get(b, 0.0) + dt * n
        if self.model.particle_count:
            x, v = self.core.positions(), self.core.velocities()
            if self._sewing:
                v = v * np.float32(np.exp(-SEW_DAMPING * dt * n))
                self.core.write_state(None, v)
                if self.rides is not None:
                    self._calm_pieces(np.exp(-SEW_DAMPING * dt * n))
            self.state_0.particle_q.assign(self._seen(x))
            self.state_0.particle_qd.assign(v)
        if any(fc.bricks is None for fc in self._fields.values()) and self.model.particle_count:
            import warp as wp

            from ..coupling.field_sdf import k_field_push_free, push_args

            for fc in self._fields.values():
                if fc.bricks is not None:
                    continue  # read from its bricks inside the contact solve (_sync_field_parts)
                q, qd = (wp.array(np.asarray(a), dtype=wp.vec3, device="cpu") for a in (self.state_0.particle_q, self.state_0.particle_qd))
                w, radius = (wp.array(np.asarray(a), dtype=float, device="cpu") for a in (self.model.particle_inv_mass, self.model.particle_radius))
                wp.launch(k_field_push_free, self.model.particle_count,
                          [q, qd, w, radius, fc.thickness, fc.friction, *push_args(fc)], device="cpu")
                self.state_0.particle_q.assign(q.numpy())
                self.state_0.particle_qd.assign(qd.numpy())
            self.core.write_state(self.state_0.particle_q, self.state_0.particle_qd)
        if self._mirror_shape:
            imp = self._shape_imp_left if self._shape_imp_left is not None else self.core.shape_impulses()
            self._shape_imp_left = None
            for k in self._mirror_shape:
                b = int(self._shape_body[k])
                self._acc_f[b] += imp[k, :3] / dt
                self._acc_t[b] += imp[k, 3:] / dt
            for k in self._acc_steps:
                self._acc_steps[k] += n
        self._shape_imp_left = None

    def _calm_pieces(self, left: float) -> None:
        """Pieces on what is being put on slow down with it, or the calm cloth would swing on them."""
        assert self.rides is not None
        for k in np.array(self.rides.index)[self.rides.sewn]:
            b = self.rigid.bodies[k]
            b.v, b.w = b.v * left, b.w * left

    def _drag(self) -> np.ndarray:
        """Per-vertex air drag the core holds (build sets it; zeros before)."""
        d = self.core.m.drag
        return d if d is not None else np.zeros(self.core.m.n, np.float32)

    def close(self) -> None:
        if getattr(self, "_blow", None) is not None:
            self._blow.points.rp.close()
            self._blow = None
        if self.core is not None:
            self.core.close()
            self.core = cast("SolidCore", None)
