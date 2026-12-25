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

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..core.limits import index32
from ..scene.scene import Scene
from .cloth_vbd import ClothSolver

if TYPE_CHECKING:
    from ..solid.core import SolidCore

SUBSTEPS = 24
TEAR_SUBSTEPS = 4  # cloth steps between two looks at what has torn
ASIDE = np.array([0.0, 0.0, -1.0e5])  # where the points no rip has used yet wait [m]
SKIN_SUBSTEPS = 4  # cloth steps between two looks at a moving simulated skin (press_on)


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
    for h in scene.hardware:
        if h.solver == solver and h.keys:
            return f"hardware {h.name!r} moved by keys (a fixed piece on a path comes later)"
    pieces = {h.name for h in scene.hardware if h.solver == solver}
    movers = {b.name for b in scene.animated_boxes} | {b.name for b in scene.rigid_boxes}
    for a in scene.attachments:
        if a.target != "world" and a.target not in pieces and a.target not in movers and not any(
                m.name == a.target for m in scene.mesh_colliders):
            return f"attachment of {a.object} to {a.target!r} (only world, colliders, hardware and moving boxes)"
        if a.path is not None or a.release is not None:
            return f"timed attachment on {a.object} (drags and releases come later)"
        if a.stiffness is not None:
            return f"springy attachment on {a.object} (comes later)"
    for h in scene.hair:
        if getattr(h, "cloth_rests_on_hair", False) and any(
                r["source"] == solver and r["target"] == h.solver for r in scene.coupling):
            return f"cloth resting on hair {h.name!r} (comes later)"
    return None


def auto_refusal(scene: Scene, solver: str = "cloth") -> str | None:
    """Why "auto" keeps this scene's cloth off the unified solver though the solver can run it (None = it may take
    it): a file from before format 29 keeps VBD where a free piece hangs on cloth, as saved; so does a group with a
    modeled piece (a mesh ring), whose own surface its cloth points would push against."""
    refusal = scene_refusal(scene, solver)
    if refusal is not None:
        return refusal
    hung = {h.name for h in scene.hardware if h.solver == solver and not h.fixed}
    if getattr(scene.settings, "cloth_unified_hung", True):
        modeled = [h.name for h in scene.hardware if h.solver == solver and h.shape == "mesh"]
        if modeled and any(a.target in hung for a in scene.attachments):
            return f"free hardware hanging on cloth with a modeled piece ({modeled[0]!r}) in its group (comes later)"
        return None
    for a in scene.attachments:
        if a.target in hung:
            return f"free hardware {a.target!r} hanging on {a.object} (a file from before format 29 keeps VBD)"
    return None


class UnifiedClothSolver(ClothSolver):
    """The cloth solver interface (SolverAdapter) over solid.core.SolidCore."""

    # what build() leaves (every method but build/close runs after it): the Newton model and state as built, the core
    model: Any
    state_0: Any
    can_tear = True
    tears: Any  # solid.tear.Tears when a garment or strap may rip or be cut, else None
    core: SolidCore
    rigid: Any  # solid.rigid.RigidSet when the cloth holds pieces, else None
    _imp_acc: Any
    _blow: Any  # the force objects' wind on the points (coupling.forces_gpu), None until one blows
    _air_j: Any

    def __init__(self, name: str = "cloth", substeps: int = SUBSTEPS, newton_steps: int = 2, cg_iterations: int = 60,
                 self_contact: bool = True, air_drag: float = 1.0):
        super().__init__(name, substeps=substeps, iterations=1, backend="vbd", self_contact=False, air_drag=air_drag)
        self.backend = "unified"
        self.newton_steps = newton_steps
        self.cg_iterations = cg_iterations
        self.unified_self_contact = self_contact
        self.core = cast("SolidCore", None)  # set by build()
        self.rigid = None
        self.tears = None
        self._air_u = None
        self.rides = None  # solid.rigid.RideSet: the pieces solved inside the cloth's step
        self._held: list = []
        self._piece_meshes: dict = {}
        self._piece_index: dict = {}
        self._shape_imp_left = None
        self._skins: Any = None  # the character solver whose simulated flesh this cloth presses on (press_on)

    def takes_live(self, c) -> bool:
        return c.tier == "tissue"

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
        self._setup_pieces(m, cols)
        self._setup_tears(scene, m)
        self.core = SolidCore(m)
        if self.tears is not None:
            self.core.tears = True
            self.core.rest_min = 2.3 * max(o["longest"] for o in self.objects.values() if "spare" in o)
        self.core.mode = "newton"
        self.core.newton_steps = self.newton_steps
        self.core.cg_iterations = self.cg_iterations
        if self.rides is not None:
            self.core.set_riders(self.rides.counts, self.rides.body, self.rides.vertex, self.rides.local)
        self._static_mesh = (cols["mesh_points"], cols["mesh_tris"])
        self._bodies: dict[str, tuple] = {}  # name -> (first point in the collider mesh, count, triangles)
        self._body_dt: dict[str, float] = {}
        self._imp_acc = None
        for name, (body, local, tris) in self._piece_meshes.items():
            x = self._piece_points(body, local)
            self._bodies[name] = (self._mesh_start(), len(x), index32(tris, f"collider {name!r} triangles"), x,
                                  np.zeros_like(x))
        self._push_mesh(rebuild=True)
        self._spring_seen = None
        self._shape_imp_left = None

    # -- cloth that rips and is cut (solid/tear.py) ----------------------------------------------------------------
    def _setup_tears(self, scene: Scene, m) -> None:
        self.tears = None
        torn = {n: o for n, o in self.objects.items() if "spare" in o}
        self._blades: dict[str, tuple] = {}  # box -> (Newton body, half sizes)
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
        self._apart = np.zeros((m.n, 3), np.float32)  # keeps panels and pieces far apart where rest_min measures
        at = 0
        for o in self.objects.values():
            for lo, hi in o["panel_ranges"].values() or [(0, o["count"])]:
                at += 1
                self._apart[o["start"] + lo:o["start"] + hi, 0] = 50.0 * at
        m.contact_rest = self._contact_rest()
        self._blade_q = np.zeros((len(self._blades), 7))  # where the blades were at the last look

    def _contact_rest(self) -> np.ndarray:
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
            now = self.state_0.body_q.numpy().reshape(-1, 7).astype(float)[[b for b, _h in self._blades.values()]]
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

        # the state, not the model: VBD's reset put the pieces' starting velocities (Hardware.velocity) there only
        st = self.state_0 if getattr(self, "state_0", None) is not None else self.model
        bq = st.body_q.numpy().reshape(-1, 7) if self.model.body_count else np.zeros((0, 7))
        bqd = st.body_qd.numpy().reshape(-1, 6) if self.model.body_count else np.zeros((0, 6))
        piece_ids = [self.body_of[h.name] for h in self.hardware]
        self._piece_index = {b: k for k, b in enumerate(piece_ids)}
        mass = self.model.body_mass.numpy() if self.model.body_count else np.zeros(0)
        inertia = self.model.body_inertia.numpy().reshape(-1, 3, 3) if self.model.body_count else np.zeros((0, 3, 3))
        com = self.model.body_com.numpy().reshape(-1, 3) if self.model.body_count else np.zeros((0, 3))
        sx = self.model.shape_transform.numpy().reshape(-1, 7) if self.model.shape_count else np.zeros((0, 7))
        ss = self.model.shape_scale.numpy().reshape(-1, 3) if self.model.shape_count else np.zeros((0, 3))
        bodies = []
        for h, b in zip(self.hardware, piece_ids, strict=True):
            samples = []
            for k, i in enumerate(self._shape_ids):
                if self._shape_body[k] == b:
                    samples.append(box_samples(sx[i][:3], ss[i], sx[i][3:]))
                    m.shapes[k, 18] = float(k)  # two way: the cloth's push comes back to the piece
            meshes = [bm for bm in cols["body_meshes"] if bm[1] == b]
            for _, _, local, _ in meshes:
                step = max(1, len(local) // 96)
                samples.append(local[::step])
            bodies.append(Body(b, bq[b, :3].astype(float), bq[b, 3:].astype(float), bqd[b, :3].astype(float),
                               bqd[b, 3:].astype(float), float(mass[b]), inertia[b].astype(float), com[b].astype(float),
                               bool(h.fixed), np.concatenate(samples) if samples else np.zeros((0, 3))))
        skipped = [bm for bm in cols["body_meshes"] if bm[1] not in self._piece_index]
        if skipped:
            raise ValueError("the unified cloth solver takes meshes on bodies only as hardware")
        self._piece_meshes = {f"__piece_{b}_{i}": (b, local, tris) for i, b, local, tris in cols["body_meshes"]}
        self.rigid = RigidSet(bodies, self.gravity, self._piece_statics(m.shapes)) if bodies else None
        # moving colliders' poses change every substep, so the pieces' copy is refreshed then
        self._moving_statics = any(int(b) >= 0 and int(b) not in self._piece_index for b in self._shape_body)
        if self.rigid is not None:
            self.rigid.contact_radius = max(float(m.radius), 1e-4)
        # cloth points held by a free piece: points of that piece, solved with it (rigid.RideSet). Points held by a
        # fixed piece or a moving collider: hard pins re-aimed every substep
        self._held = []  # (pin, particle, body, body-frame point)
        self.rides = None
        ridden = []
        for i, b, local in self.attachment_records:
            if b == self.body_of.get("__world__"):
                continue
            k = self._piece_index.get(b)
            if k is not None and not bodies[k].kinematic:
                ridden.append((k, int(i), np.asarray(local, float)))
                continue
            self._held.append((m.add_pin(i), i, b, np.asarray(local, float)))

        index: list[int] = []
        if ridden:
            self._refuse_shared(ridden, self._held)
            index = sorted({k for k, _, _ in ridden})
            for k in index:
                bodies[k].ridden = True
            self.rides = RideSet(bodies, index, ridden)
            # a weight on a garment being sewn would drag its open panels down. One on a strap falls at once: held level,
            # the strap would be caught in the seams that close round it
            sewn = [range(o["start"], o["start"] + o["count"]) for o in self.objects.values() if len(o.get("seam_pairs", ()))]
            self.rides.sewn = np.array([any(i in r for j, i, _ in ridden if j == k for r in sewn) for k in index])
            self.rides.meet_mesh = not self._piece_meshes  # modeled pieces are in that mesh too, their own included
        for k, b in enumerate(self._shape_body):  # which piece each collider belongs to (solid.slang SHAPE)
            p = self._piece_index.get(int(b))
            if p is not None:
                m.shapes[k, 19] = 2 + index.index(p) if bodies[p].ridden else 1

    def _refuse_shared(self, ridden: list, held: list) -> None:
        """A cloth point a free piece holds is a point of that piece, so nothing else can hold it as well."""
        mass = self.model.particle_mass.numpy()
        pinned = {int(i) for _, i, _, _ in held}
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
        from ..solid.model import S_PLANE

        keep = [k for k, b in enumerate(self._shape_body)
                if int(b) not in self._piece_index and int(shapes[k, 0]) in (S_PLANE, 1, 2, 3)]
        return np.asarray(shapes[keep], np.float32).reshape(len(keep), shapes.shape[1] if len(shapes) else 24)

    def _mesh_start(self) -> int:
        pts0 = self._static_mesh[0]
        return (0 if pts0 is None else len(pts0)) + sum(b[1] for b in self._bodies.values())

    def _piece_points(self, body: int, local: np.ndarray, pose=None) -> np.ndarray:
        from ..solid.model import quat_matrix

        if pose is None:
            pose = self.state_0.body_q.numpy().reshape(-1, 7)[body]
        return (local @ quat_matrix(pose[3:]).T + pose[:3]).astype(np.float32)

    def _collect_body_impulses(self) -> None:
        got = self.core.body_impulses()
        if self._imp_acc is None or len(self._imp_acc) != len(got):
            self._imp_acc = np.zeros_like(got)
        self._imp_acc += got

    def _meets_live(self, character, two_way: bool) -> bool:
        # no flesh to press on a crowd or far character, but its skin still moves only with its keys
        from splatchar.flesh.solver import FleshSettings

        sim = FleshSettings.preset(character.tier, **character.flesh).mode == "sim"
        from .character import moves_until

        return sim and (two_way or moves_until(character) > 0.0)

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
        self._push_mesh(rebuild=new)

    def press_on(self, characters) -> None:
        """Cloth on simulated flesh (solvers/character.py ``flesh_ahead``, ``press_flesh``): every frame the cloth meets the
        skin on its way to where the flesh solver has it at the frame's end, and what the cloth pressed on it goes into the
        flesh's next frame."""
        self._skins, self._skin_frame, self._skin_way = characters, -1, {}

    def _skin_move(self, dt: float) -> None:
        """The skins under the cloth, ``dt`` on from now."""
        from ..coupling.body import BodySurface

        fps = float(self.scene.settings.fps)
        frame = int(np.floor(self.time * fps + 1e-3))
        if frame != self._skin_frame:
            if frame > self._skin_frame >= 0:
                for name in self._skin_way:
                    self._skins.press_flesh(self.body_contact(name))
            self._skin_frame, self._skin_way = frame, self._skins.flesh_ahead(frame / fps)
        w = min(1.0, (self.time + 0.5 * dt) * fps - frame)
        for name, (a, b, tris) in self._skin_way.items():
            self.set_body_surface(BodySurface(name, a + w * (b - a), (b - a) * fps, tris))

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
                pieces.append(tuple(a.copy() for a in (self.rides.rate, self.rides.have_rate, self.rides.push, self.rides.push_k)))
        bodies = (self.state_0.body_q.numpy().copy(), self.state_0.body_qd.numpy().copy()) if self.model.body_count else None
        return (self.core.positions(), self.core.velocities(), self.core.read("vprev"), self.time, self._tau, pieces, bodies)

    def restore(self, snap) -> None:
        x, v, vp, self.time, self._tau, pieces, bodies = snap
        if pieces is not None:
            if self.rides is not None:
                rd = self.rides
                rd.rate, rd.have_rate, rd.push, rd.push_k = (a.copy() for a in pieces[-1])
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
        # nothing a run handed over or held survives it: drag impulses for the water and air, the water's last
        # flow, the impulses and times owed to the bodies
        self._air_j = None
        self._water_j = {}
        self._flows = {}
        self._imp_acc = None
        self._body_dt = {}
        if self.rigid is not None:
            bq = self.state_0.body_q.numpy().reshape(-1, 7)
            bqd = self.state_0.body_qd.numpy().reshape(-1, 6)
            for b in self.rigid.bodies:
                b.x, b.q = bq[b.index, :3].astype(float), bq[b.index, 3:].astype(float)
                b.v, b.w = bqd[b.index, :3].astype(float), bqd[b.index, 3:].astype(float)
            if self.rides is not None:
                self.rides.reset()
        if self.core is not None:
            q = self.state_0.particle_q.numpy()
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

    def _update_shapes(self, dt: float) -> None:
        if not len(self._shape_ids) or not self.model.body_count:
            return
        from ..solid.model import world_pose

        bq = self.state_0.body_q.numpy().reshape(-1, 7)
        bqd = self.state_0.body_qd.numpy().reshape(-1, 6)
        sx = self.model.shape_transform.numpy().reshape(-1, 7)
        com = self.model.body_com.numpy().reshape(-1, 3)
        s = self.core.shapes.copy()
        for k, (i, b) in enumerate(zip(self._shape_ids, self._shape_body, strict=True)):
            if b < 0:
                continue
            p, q = world_pose(sx[i], bq[b])
            s[k, 1:4], s[k, 4:8] = p, q
            # Newton's body_qd: the centre of mass's velocity, then angular; the shape's centre moves with both
            c = world_pose(np.array([*com[b], 0, 0, 0, 1.0]), bq[b])[0]
            s[k, 11:14], s[k, 14:17] = bqd[b, :3] + np.cross(bqd[b, 3:], p - c), bqd[b, 3:]
        if self._blades:
            s[self._blade_shapes, 1:4] = ASIDE
        self.core.set_shapes(s)

    def graph_safe(self) -> bool:
        return False  # host work every step (it reads and writes the Newton state)

    def step(self, dt: float) -> None:
        self.step_many(dt, 1)

    def step_many(self, dt: float, n: int) -> None:
        """``n`` substeps of ``dt`` in one submit (at most 64 at a time)."""
        most = min(64 if self._skins is None else SKIN_SUBSTEPS, 64 if self.tears is None else TEAR_SUBSTEPS)
        while n > most:
            self.step_many(dt, most)
            n -= most
        if self._skins is not None:
            self._skin_move(dt * n)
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
        self._sync_field_parts()
        f = self._forces()
        water = self._water_drag(dt)
        self._force_push(f, dt * n)
        wind = self._force_wind(f)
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
        if self.rigid is not None or self._held:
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
            j = -(self._drag()[:, None].astype(np.float64) * (air_u - self.core.velocities())) * dt * n
            self._air_j = j if getattr(self, "_air_j", None) is None or self._air_j.shape != j.shape else self._air_j + j
        if water is not None:  # the drag's impulse, over the call at the end velocity, goes to the water reversed
            v = self.core.velocities().astype(np.float64)
            acc = self.__dict__.setdefault("_water_j", {})
            for src, (ids, k, target) in water.items():
                j = -(k[:, None] * (target - v[ids])) * dt * n
                acc[src] = j if src not in acc or acc[src].shape != j.shape else acc[src] + j

    def _drive(self) -> None:
        if self._all_mirrors.shape[0]:
            import warp as wp

            from .cloth_vbd import _drive_mirrors

            wp.launch(_drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device="cpu")  # fmt: skip

    def _forces(self) -> np.ndarray:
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
        mass = self.model.particle_mass.numpy()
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
            tris = np.asarray(self.core.m.tri, np.int64)
            n = np.zeros_like(x)
            face = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
            for k in range(3):
                np.add.at(n, tris[:, k], face)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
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
        from ..solid.model import quat_matrix, quat_mul
        from ..solid.rigid import rotvec_of

        self.time += h
        self._tau += h
        self._drive()
        rs = self.rigid
        bq = self.state_0.body_q.numpy().reshape(-1, 7)
        bqd = self.state_0.body_qd.numpy().reshape(-1, 6)
        if rs is not None:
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
        if self._held:
            targets = self.core.pin_p[:, :3].copy()
            for q, _i, b, local in self._held:
                targets[q] = bq[b, :3] + quat_matrix(bq[b, 3:]) @ local
            self.core.set_pin_targets(targets)
        if self._piece_meshes:
            for name, (b, local, _t) in self._piece_meshes.items():
                x = self._piece_points(b, local, bq[b])
                k = self._piece_index[b]
                body = rs.bodies[k]
                c = body.xp + quat_matrix(body.qp) @ body.com
                v = (bqd[b, :3] + np.cross(bqd[b, 3:], x - c)).astype(np.float32)
                start, cnt, tris, _, _ = self._bodies[name]
                self._bodies[name] = (start, cnt, tris, x, v)
            self._push_mesh(rebuild=False)
        self.core.step(h, 1)
        if rs is not None:
            loads = self._piece_loads(h, bq)
            if self.rides is not None:
                got = self.core.b["rb"].to_numpy().view(np.float32).reshape(-1, rows.shape[1])[:len(rows)]
                self.rides.end(h, got, loads, rs.contact_radius)
            rs.solve(h, [], loads)
            for b in rs.bodies:
                bq[b.index, :3], bq[b.index, 3:] = b.x, b.q
                bqd[b.index, :3], bqd[b.index, 3:] = b.v, b.w
            self.state_0.body_q.assign(bq)
            self.state_0.body_qd.assign(bqd)
        self._after(h, 1)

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
        if self._piece_meshes:
            self._collect_body_impulses()
            for name, (b, _local, _t) in self._piece_meshes.items():
                k = self._piece_index[b]
                start, cnt, _tris, x, _v = self._bodies[name]
                F = self._imp_acc[start:start + cnt].copy() / h
                self._imp_acc[start:start + cnt] = 0.0
                hit = np.abs(F).sum(1) > 0
                add(k, F.sum(0), np.cross(x - centre[k], F).sum(0), x[hit].astype(float), F[hit])
        return {k: (v[0], v[1], np.concatenate(v[2]), np.concatenate(v[3])) for k, v in loads.items()}

    def _after(self, dt: float, n: int) -> None:
        """Write the cloth back into the Newton state, push it out of field parts, hand reactions to the rigid solver."""
        for b in self._bodies:
            self._body_dt[b] = self._body_dt.get(b, 0.0) + dt * n
        if self.model.particle_count:
            x, v = self.core.positions(), self.core.velocities()
            if self._sewing:
                v = v * np.float32(np.exp(-self.SEW_DAMPING_RATE * dt * n))
                self.core.write_state(None, v)
            self.state_0.particle_q.assign(self._seen(x))
            self.state_0.particle_qd.assign(v)
        if any(fc.bricks is None for fc in self._fields.values()) and self.model.particle_count:
            import warp as wp

            from ..coupling.field_sdf import k_field_push_free, push_args

            for fc in self._fields.values():
                if fc.bricks is not None:
                    continue  # read from its bricks inside the contact solve (_sync_field_parts)
                wp.launch(k_field_push_free, self.model.particle_count,
                          [self.state_0.particle_q, self.state_0.particle_qd, self.model.particle_inv_mass,
                           self.model.particle_radius, fc.thickness, fc.friction, *push_args(fc)], device="cpu")
            self.core.write_state(self.state_0.particle_q.numpy(), self.state_0.particle_qd.numpy())
        if self._mirror_shape:
            imp = self._shape_imp_left if self._shape_imp_left is not None else self.core.shape_impulses()
            self._shape_imp_left = None
            af, at = self._acc_f.numpy(), self._acc_t.numpy()
            for k in self._mirror_shape:
                b = int(self._shape_body[k])
                af[b] += imp[k, :3] / dt
                at[b] += imp[k, 3:] / dt
            self._acc_f.assign(af)
            self._acc_t.assign(at)
            for k in self._acc_steps:
                self._acc_steps[k] += n
        self._shape_imp_left = None

    def _drag(self) -> np.ndarray:
        """Per-vertex air drag the core holds (build sets it; zeros before)."""
        d = self.core.m.drag
        return d if d is not None else np.zeros(self.core.m.n, np.float32)

    SEW_DAMPING_RATE = 0.0  # set from cloth_vbd.SEW_DAMPING at import

    def close(self) -> None:
        if getattr(self, "_blow", None) is not None:
            self._blow.points.rp.close()
            self._blow = None
        if self.core is not None:
            self.core.close()
            self.core = cast("SolidCore", None)
        parent_close = getattr(super(), "close", None)
        if parent_close is not None:
            parent_close()


def _init() -> None:
    from . import cloth_vbd

    UnifiedClothSolver.SEW_DAMPING_RATE = float(getattr(cloth_vbd, "SEW_DAMPING", 0.0))


_init()
