# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 of "grow bodies from anatomy": a member's hand grown from its traits, as a C1 source and a C3 pose.

``splatchar.grown.GrownHand`` grows the bones, tissue and skin envelope from the member's traits. Here that hand
becomes what the C1 stores and C3 shell already take:

- ``GrownHandSource``: a ``CharacterSource`` whose skin is the grown hand's own closed mesh (a fixed-topology
  template carried from the neutral hand and settled on this member's envelope), placed at the member's wrist in
  its hand frame. Its joints are the grown skeleton's (``l_wrist``, ``l_index1``... as MHR names them), its skin
  weights the bones each skin vertex is bound to, its skin traits the member's. ``stores.skin_store``,
  ``nails``, ``veins`` and the C2 recipe bake from it unchanged. The forearm end (proximal of the wrist) eases
  onto the member's own skin over 2.5 cm, so the hero store meets the body store's skin in their blend band.
- ``GrownHandPose``: a ``posing.CharacterPose`` whose sheet moves with the anatomy instead of skinning: the bones
  turn rigidly about their joints, the skin is carried by its bones, then settled on the posed envelope and slid
  along it as a membrane. C3's contact, sliding, shell and wrinkle gains follow unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import functools

import numpy as np

from . import posing as P
from .skin_surface import CharacterSource, SkinSurface, _unit

if TYPE_CHECKING:
    from splatchar.grown import GrownHand

SKIN_LEVELS = 2  # Loop levels over the ~1.2 mm template: ~0.3 mm triangles, as fine as the hero store's cell
CUT = -0.045  # the grown skin's mesh ends 4.5 cm up the forearm (past the hero store's 3 cm reach)
SHEET_LEVELS = 1  # the posing sheet: ~0.65 mm triangles (C3's hand sheet was ~1.1 mm)
OFF_BONE_REACH = 0.02  # contact after skin is moved off a bone searches this far (the fist check's reach)
POSE_CARRY = True  # the sheet is posed by the skin field's own carry (see GrownHandPose.sheet_points)
FIT_FIELD_MAX = 0.005  # GrownHandPose.for_model(fit_field=True) moves a sheet point at most this far onto the field
FIT_FIELD_SMOOTH = 3  # ... with its move smoothed over its neighbours this many rounds
SHELL_REACH = -0.034  # the shell covers the skin from this far up the forearm (the hero store reaches 3 cm)
CONTACT_REACH = 0.003  # skin contact is the anatomy's (``envelope``'s owner field): the mesh passes are local
CREASE_REACH = 0.003  # skin folding into itself in a flexion crease (the control mesh's contact pass)
FIELD_FADE = (-0.028, 0.012)  # along the hand (m): the measured skin field fades in across the wrist
SEAM = (-0.005, -0.030)  # from the wrist to 3 cm up the forearm the grown skin eases onto the member's skin
JOINT_OF = {"pp": "1", "mp": "2", "dp": "3"}


def bone_joint(b: str, side: str) -> str:
    """The skeleton joint that moves bone ``b`` (MHR names)."""
    if b in ("radius", "ulna"):
        return f"{side}_lowarm"
    if b == "mc_thumb":
        return f"{side}_thumb1"
    if b in ("pp_thumb", "dp_thumb"):
        return f"{side}_thumb{2 if b.startswith('pp') else 3}"
    if b[:3] in ("pp_", "mp_", "dp_"):
        return f"{side}_{b[3:]}{JOINT_OF[b[:2]]}"
    return f"{side}_wrist"


def member_params(member: CharacterSource):
    """Grown-hand parameters from a member: its sex modifier (0 female .. 1 male; 0.5 when unset), stature and
    heritable hand traits."""
    from splatchar.family.species import height_of
    from splatchar.grown import hand_params

    sex = float(member.modifiers.get("sex", 0.5)) if member.modifiers else 0.5
    t = {
        k: float(np.asarray(v).ravel()[0])
        for k, v in member.traits.items()
        if np.asarray(v).size == 1 and np.issubdtype(np.asarray(v).dtype, np.number)  # option traits are text
    }
    return hand_params(sex, height_of(member.mesh_points), t)


@dataclass
class GrownHandModel:
    """A member's grown hand in its world: the anatomy, the frame (3x4, hand -> world), the rest skin (hand
    frame) and its binding to the bones."""

    hand: GrownHand
    xf: np.ndarray
    side: str
    skin: np.ndarray  # rest skin vertices, hand frame
    faces: np.ndarray
    bind: tuple
    rest_len: np.ndarray
    edges: np.ndarray
    seam: np.ndarray  # per vertex 0 (grown) .. 1 (member's skin)

    def to_world(self, p):
        return p @ self.xf[:3, :3].T + self.xf[:3, 3]

    def to_hand(self, p):
        return (p - self.xf[:3, 3]) @ self.xf[:3, :3]


def grow_member_hand(member: CharacterSource, side: str = "l", params=None, iters: int = 6) -> GrownHandModel:
    """Grow a member's hand: its bones from its traits, the skin template (``splatchar.grown.skin``) registered
    onto them with every bone kept inside, eased onto the member's own forearm skin."""
    from splatchar.grown import GrownHand
    from splatchar.grown.hand import SKIN, _edges
    from splatchar.grown.skin import clear_bones, register, relax
    from splatchar.grown.skin_field import SkinField

    if side != "l":
        raise NotImplementedError("P1 grows the left hand (the right is its mirror, P2)")
    params = params or member_params(member)
    hand = GrownHand.grow(params)
    # the skin template (MakeHuman's hand, CC0) registered onto this member's bones at the member's hand breadth,
    # swollen smoothly where a bone comes nearer than the thinnest real cover
    v, f, cap = register(dict(zip(hand.joints, hand.joint_pos)), breadth=params.hand_breadth)
    v = clear_bones(hand, relax(v, f, fixed=cap), f, fixed=cap)
    # the sheet is only the posing cage: its shape is the measured skin field's (splatchar.grown.skin_field),
    # read through this member's bones; the skin bricks bake from that field itself (grown_source)
    skin_field = SkinField.load()
    for _ in range(8):  # onto the field a little at a time, evening the cage out in between (no bunching, no folds)
        v = relax(v, f, fixed=cap, smooth=2)
        t = _field_fade(v[:, 0]) * ~cap
        v = v + t[:, None] * (skin_field.project(hand, v, steps=2) - v)
    v = np.where(cap[:, None], v, hand.keep_off_bones(relax(v, f, fixed=cap, smooth=0), least=SKIN + 0.00005))
    e = _edges(f)
    o, ax = member.hand_frame(side)
    xf = np.concatenate([ax.T, o[:, None]], 1)
    # the forearm end eases onto the member's skin
    w = np.clip((v[:, 0] - SEAM[0]) / (SEAM[1] - SEAM[0]), 0, 1)
    w = w * w * (3 - 2 * w)
    if (w > 0).any():  # along the skin's normals (snapping to closest points would bunch the skin)
        sel = w > 0
        n = _vertex_normals(v, f)[sel]
        d = member.distance(v[sel] @ ax + o)
        v[sel] = v[sel] - (w[sel] * d)[:, None] * n
        # the two skins differ there by millimetres: smooth the band's kinks (plain Laplacian, band only)
        band = sel & ~cap
        for _ in range(8):
            acc = np.zeros_like(v)
            cnt = np.zeros(len(v))
            np.add.at(acc, e[:, 0], v[e[:, 1]])
            np.add.at(acc, e[:, 1], v[e[:, 0]])
            np.add.at(cnt, e[:, 0], 1)
            np.add.at(cnt, e[:, 1], 1)
            v[band] += 0.5 * (acc[band] / cnt[band, None] - v[band])
    rest_len = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
    return GrownHandModel(hand, xf, side, v, f, hand.binding(v), rest_len, e, w)


@functools.lru_cache(maxsize=1)
def _skin_field():
    """The measured skin field (read once)."""
    from splatchar.grown.skin_field import SkinField

    return SkinField.load()


def _field_fade(x: np.ndarray) -> np.ndarray:
    """How much the measured skin field counts at a point ``x`` along the hand: 0 up the forearm, 1 in the hand."""
    t = np.clip((x - FIELD_FADE[0]) / (FIELD_FADE[1] - FIELD_FADE[0]), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def _affine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least-squares 4x4 affine map taking points a onto b."""
    A = np.c_[a, np.ones(len(a))]
    M = np.linalg.lstsq(A, b, rcond=None)[0].T
    return np.vstack([M, [0, 0, 0, 1.0]])


def grown_source(member: CharacterSource, model: GrownHandModel, levels: int = SKIN_LEVELS) -> CharacterSource:
    """A C1 source for the grown hand: its skin mesh (world), its skeleton and skin weights, the member's skin
    traits and seed."""
    h, side = model.hand, model.side
    names = [f"{side}_lowarm"] + [f"{side}_{j}" for j in h.joints]
    joints = np.vstack([model.to_world(np.array([[-0.05, 0.0, 0.0]])), model.to_world(h.joint_pos)])
    bone_names = list(h.bones)
    order, w = model.bind
    ji = np.vectorize(lambda i: names.index(bone_joint(bone_names[i], side)))(order)
    src = CharacterSource.from_arrays(
        f"{member.name} grown hand",
        model.to_world(model.skin),
        model.faces,
        names,
        joints,
        ji,
        w,
        traits=dict(member.traits),
        modifiers=dict(member.modifiers),
        seed=member.seed,
        levels=levels,
    )
    src._distance = FieldDistance(src.distance, model)
    src.joints_in_bones = True  # nails and the like measure the finger on its skin, not from the joints
    return src


class FieldDistance:
    """The grown hand's skin distance (world points): the measured skin field read through the member's bones
    (``splatchar.grown.skin_field``), so the skin bricks bake from the field and not from the posing cage. The
    cage's mesh answers closest-point questions, and its distance takes over up the forearm, where the field ends
    and the member's own skin carries on."""

    def __init__(self, mesh, model: GrownHandModel):
        from splatchar.grown.skin_field import SkinField

        self.mesh, self.model, self.field = mesh, model, SkinField.load()
        self.closest = mesh.closest

    def __getattr__(self, name):  # ray casts and the rest of the mesh's interface stay the cage mesh's
        return getattr(self.__dict__["mesh"], name)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        q = self.model.to_hand(p)
        t = _field_fade(q[:, 0])  # 0 up the forearm, 1 past the wrist
        d = np.empty(len(p))
        hand = t > 0
        if hand.any():
            d[hand] = self.field.distance(self.model.hand, q[hand])
        arm = t < 1
        if arm.any():
            d[arm] = (1 - t[arm]) * np.asarray(self.mesh(p[arm]), np.float64) + t[arm] * np.where(
                hand[arm], d[arm], 0.0
            )
        return d

    def query(self, p: np.ndarray, batch: int = 4_000_000):
        _d, face, bary = self.mesh.query(p, batch)
        return self(p), face, bary


class HandSkeleton:
    """The grown hand's skeleton in the shape ``posing.hand_pose`` takes (bind matrices, parents, names)."""

    def __init__(self, src: CharacterSource):
        self.joints = list(src.joint_names)
        n = len(self.joints)
        self.bind = np.tile(np.eye(4), (n, 1, 1))
        self.bind[:, :3, 3] = src.joints
        self.parents = np.full(n, -1)
        for k, name in enumerate(self.joints):
            self.parents[k] = self._parent(name)

    def _parent(self, name: str) -> int:
        side, j = name.split("_", 1)
        if j == "lowarm":
            return -1
        if j == "wrist":
            return self.index(f"{side}_lowarm")
        base = j.rstrip("0123").replace("_null", "")
        k = 4 if j.endswith("_null") else int(j[-1])
        return self.index(f"{side}_wrist" if k == 1 else f"{side}_{base}{k - 1}")

    def index(self, name: str) -> int:
        return self.joints.index(name)


def _owner(m: GrownHandModel) -> np.ndarray:
    from splatchar.grown.hand import skin_owner

    return skin_owner(m.hand, m.bind[0])


def _fit_sheet(model: GrownHandModel, surf, keep, tris, reach: float, check=None) -> np.ndarray:
    """``surf``'s points moved onto the measured skin field (``GrownHandPose.for_model(fit_field=True)``): each at
    most ``FIT_FIELD_MAX`` (a gradient step can jump to another finger's skin, or off the field's end at the
    wrist), faded out toward the forearm seam, the move smoothed over neighbours ``FIT_FIELD_SMOOTH`` rounds (a lone
    point moved against its neighbours folds the shell's prisms). ``check`` (on the cropped sheet ``keep``/``tris``)
    marks vertices that must stay; they and two rings of neighbours keep the cage's place, a few rounds."""
    q = model.to_hand(surf.points)
    fade = np.clip((q[:, 0] - reach) / 0.01, 0.0, 1.0)[:, None]  # as sheet_points' pose change fades
    on = fade[:, 0] > 0
    moved = _skin_field().project(model.hand, q[on]) - q[on]
    moved[np.linalg.norm(moved, axis=1) > FIT_FIELD_MAX] = 0.0
    full = np.zeros_like(q)
    full[on] = moved * fade[on]
    f = np.asarray(surf.faces, np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    deg = np.bincount(e[:, 0], minlength=len(q)) + np.bincount(e[:, 1], minlength=len(q))
    for _ in range(FIT_FIELD_SMOOTH):
        acc = np.zeros_like(full)
        np.add.at(acc, e[:, 0], full[e[:, 1]])
        np.add.at(acc, e[:, 1], full[e[:, 0]])
        full = 0.5 * full + 0.5 * acc / np.maximum(deg, 1)[:, None]
    for _ in range(6 if check is not None else 0):
        assert check is not None  # the loop runs only when a check was given
        pts = model.to_world(q + full)
        bad = np.zeros(len(q), bool)
        bad[keep[np.asarray(check(pts[keep], tris), bool)]] = True
        if not bad.any():
            break
        for _r in range(2):
            grow = bad.copy()
            grow[e[:, 0][bad[e[:, 1]]]] = True
            grow[e[:, 1][bad[e[:, 0]]]] = True
            bad = grow
        full[bad] = 0.0
    return model.to_world(q + full)


@dataclass
class GrownHandPose(P.CharacterPose):
    """C3's posing sheet for a grown hand: the anatomy moves the skin (bones -> carried skin -> posed envelope ->
    membrane), then C3's contact, sliding and shell."""

    grown: GrownHandModel | None = None
    iters: int = 8
    ctrl_inside: np.ndarray | None = None  # control-mesh vertices inside other skin at rest (and the seam band)
    last_ctrl: np.ndarray | None = None  # the last pose's control mesh (hand frame)
    crease: bool = True  # the control mesh's crease contact pass (``pose(contact=False)`` turns it off)

    @classmethod
    def for_model(
        cls,
        src: CharacterSource,
        model: GrownHandModel,
        levels: int = SHEET_LEVELS,
        reach: float = SHELL_REACH,
        inner: float = P.SHELL_IN,
        outer: float = P.SHELL_OUT,
        shell_map=None,
        fit_field: bool = False,
        fit_check=None,
    ):
        """The grown hand's sheet (its skin's interpolating Loop surface ``levels`` deep) and the FR9 shell over
        the part from ``reach`` m up the forearm on (the hero store's reach; the cap and seam stay out).
        ``shell_map``: ``orrunrender.shell.ShellMap`` (the caller's; orrunfx may not import the renderer).
        ``fit_field``: the sheet's rest points are first moved onto the measured skin field (the stores bake from
        the field, which lies up to ~4 mm off the cage's surface: a 2 mm shell over the cage doesn't hold the
        stores, and the renderer refuses them). Posing carries the rest sheet by the bones (``POSE_CARRY``), so
        the posed sheet stays on the field too; the forearm seam fades back to the cage. ``fit_check(points,
        tris) -> bool mask``: the shell's own test of the cropped sheet (vertices whose shell would have no depth,
        e.g. ``auto_thickness`` 0 where two fingers' fitted skins touch); those and their neighbours stay on the
        cage."""
        ShellMap = P._shell_class(shell_map)

        surf = SkinSurface.from_mesh(src.mesh_points, src.mesh_faces, levels)
        tris = np.asarray(surf.faces, np.int64)
        local = model.to_hand(surf.points)
        tris = tris[(local[tris][:, :, 0] > reach).all(1)]
        keep, idx = np.unique(tris, return_inverse=True)
        tris = idx.reshape(-1, 3)
        if fit_field:
            surf.points = _fit_sheet(model, surf, keep, tris, reach, fit_check)
        sh = ShellMap.build(surf.points[keep], tris, inner=inner, outer=outer, subdivide=P.SHELL_SUBDIVIDE, name="skin")
        return cls(
            src,
            HandSkeleton(src),
            surf,
            keep,
            tris,
            sh,
            contact_reach=CONTACT_REACH,
            contact_method="nearest",
            grown=model,
        )

    @property
    def model(self) -> GrownHandModel:
        if self.grown is None:
            raise ValueError("a GrownHandPose needs its grown hand: build it with GrownHandPose.for_model")
        return self.grown

    def hand_world(self, world: np.ndarray) -> np.ndarray:
        """Grown-hand joint matrices (hand frame, its own joint order) from source-skeleton world matrices."""
        m = self.model
        sk = self.character
        T = np.eye(4)
        T[:3, :4] = m.xf
        Ti = np.linalg.inv(T)
        rest = m.hand.rest_world()
        out = []
        for k, j in enumerate(m.hand.joints):
            i = sk.index(f"{m.side}_{j}")
            M = Ti @ world[i] @ np.linalg.inv(sk.bind[i]) @ T  # the joint's rest -> posed map, hand frame
            out.append(M @ rest[k])
        return np.stack(out)

    def member_points(
        self, world: np.ndarray, solver: str = "anatomy", device: str | None = None, contact: bool | None = None
    ) -> tuple:
        if solver != "anatomy":
            raise ValueError(f"a grown hand is posed by its anatomy, not {solver!r}")
        from splatchar.grown.skin import clear_bones

        m = self.model
        hw = self.hand_world(world)
        X = m.hand.bone_transforms(hw)
        x = m.hand.carry(m.skin, m.bind, X)
        fixed = m.seam > 0.999
        self._turns, self._hw = X, hw  # the sheet takes the skin's measured change with pose (sheet_points)
        x = clear_bones(m.hand, x, m.faces, world=hw, fixed=fixed)
        # the seam band follows its own (unposed) forearm skin
        x = np.where(m.seam[:, None] > 0, m.skin + (x - m.skin) * (1 - m.seam[:, None]), x)
        # parts pressing on each other meet on the envelope already; what is left is skin folding into itself in
        # the flexion creases (the mesh, not the tissue): a short local contact pass flattens it
        if self.ctrl_inside is None:
            self.ctrl_inside = (m.seam > 0) | P.inside_other_skin(m.skin, m.faces)
        res, it = 0.0, 0
        if self.crease if contact is None else contact:
            x0 = x.copy()
            x, _push, res, it = P.resolve_contact(x, m.faces, skip=self.ctrl_inside, reach=CREASE_REACH)
            # the mesh pass cannot tell a crease (one part's skin folded on itself) from two parts that already
            # meet on the envelope's contact surface, and can push the latter off it: those go back onto it,
            # and the crease pass runs once more on just them
            moved = (np.linalg.norm(x - x0, axis=1) > 1e-7) & (m.seam <= 0)
            if moved.any():
                x, _p2, res, it2 = P.resolve_contact(x, m.faces, skip=self.ctrl_inside, reach=CREASE_REACH, only=moved)
                it += it2
        # skin is never thinner than itself over bone, whatever the passes above did to a vertex or two
        from splatchar.grown.hand import SKIN

        x = np.where((m.seam > 0)[:, None], x, m.hand.keep_off_bones(x, hw, least=SKIN + 0.00005))
        self.last_ctrl = x
        return m.to_world(x), {
            "solver": "anatomy",
            "iterations": self.iters,
            "crease_left_mm": res * 1e3,
            "crease_iterations": it,
        }

    def sheet_points(self, member_points: np.ndarray) -> np.ndarray:
        """The sheet through the posed cage, then what bones alone cannot say: the skin's measured change with
        each joint's turn (knuckles standing out of a fist, the pads bunching in the creases), read from the skin
        field at each sheet vertex's rest place and applied along the posed normal. On the sheet, not the cage:
        the cage's ~1.2 mm triangles are too coarse for the valleys between knuckles."""
        from splatchar.grown.skin_field import joint_turns, turn_features

        full = super().sheet_points(member_points)
        field = _skin_field()
        turns = getattr(self, "_turns", None)
        if field.pose is None or turns is None:
            return full
        m = self.model
        if getattr(self, "_sheet_rest", None) is None:
            rest = m.to_hand(self.surface.points)
            fade = np.clip((rest[:, 0] - SHELL_REACH) / 0.01, 0.0, 1.0)  # nothing at the seam to the forearm
            self._sheet_rest = (rest, fade)
        rest, fade = self._sheet_rest
        out = field.pose_change(m.hand, rest, turn_features(m.hand, joint_turns(m.hand, turns))) * fade
        faces = np.asarray(self.surface.faces, np.int64)
        if POSE_CARRY:
            # the change was measured against the scans' skin carried by the smooth bone weights (pull_back.py):
            # the sheet starts from that same carry, so the change lands on what it was learned on
            from splatchar.grown.skin_field import carry

            maps = np.stack([turns[b][:3, :] for b in m.hand.bones])
            moved = m.to_world(carry(m.hand, rest, maps))
            full = full + (moved - full) * fade[:, None]
        full = full + _vertex_normals(full, faces) * out[:, None]
        # the sheet between cage vertices, and the change, may cut into a bone: never thinner than the skin
        from splatchar.grown.hand import SKIN

        on = fade > 0
        x = m.to_hand(full[on])
        full[on] = m.to_world(m.hand.keep_off_bones(x, self._hw, least=SKIN + 0.00005))
        return full

    def pose(self, world: np.ndarray, solver: str = "anatomy", contact: bool = True, device: str | None = None):
        if self.rest_inside is None:  # the forearm past the shell (cap and seam) takes no part in contact
            faces = np.asarray(self.surface.faces, np.int64)
            far = self.model.to_hand(self.surface.points)[:, 0] < SHELL_REACH - 0.004
            self.rest_inside = P.inside_other_skin(self.surface.points, faces) | far
        self.crease = contact  # member_points (called by CharacterPose.pose) skips the crease pass with it
        ps = super().pose(world, solver, contact, device)
        if contact and self.shell.subdiv is None and ps.closed is not None:
            # the shell's own contact passes run on its cropped (open) sheet, which has no inside: a last pass on
            # the whole closed skin catches what relaxing left in other skin
            faces = np.asarray(self.surface.faces, np.int64)
            closed, _p, res, it = P.resolve_contact(ps.closed, faces, skip=self.rest_inside, reach=self.contact_reach)
            moved = np.linalg.norm(closed[self.keep] - ps.verts, axis=1) > 0
            if moved.any():
                self.shell.pose(closed[self.keep])
            ps = P.PosedSheet(closed[self.keep], ps.contact, res, ps.iterations + it, ps.solver, closed)
            self.last = ps
        if ps.closed is not None and getattr(self, "_hw", None) is not None:
            ps = self._off_bones(ps, contact)
        return ps

    def _off_bones(self, ps, contact: bool):
        """Contact moves skin without knowing the bones under it (a thumb tip pressed on a finger is pushed into
        that finger's bone): skin is moved back out to its own thickness over bone, and contact runs again on
        just what moved, a few rounds."""
        from splatchar.grown.hand import SKIN

        m = self.model
        faces = np.asarray(self.surface.faces, np.int64)
        if getattr(self, "_posable", None) is None:
            self._posable = m.to_hand(self.surface.points)[:, 0] > SHELL_REACH  # the seam stays as it is
        on = self._posable
        closed = ps.closed.copy()
        res, it = ps.residual, ps.iterations
        for _ in range(12):
            x = m.to_hand(closed[on])
            y = m.hand.keep_off_bones(x, self._hw, least=SKIN + 0.00005)
            moved = np.zeros(len(closed), bool)
            moved[on] = np.linalg.norm(y - x, axis=1) > 1e-7
            if not moved.any():
                break
            closed[on] = m.to_world(y)
            if not contact:
                break
            closed, _p, res, it2 = P.resolve_contact(
                closed, faces, skip=self.rest_inside, reach=OFF_BONE_REACH, only=moved
            )
            it += it2
        self.shell.pose(closed[self.keep])
        self.last = P.PosedSheet(closed[self.keep], ps.contact, res, it, ps.solver, closed)
        return self.last


def palm_normal_world(model: GrownHandModel) -> np.ndarray:
    return _unit(model.xf[:3, :3] @ model.hand.palm)


# -- the shape gate: the grown skin measured as ANSUR II measures a hand -------------------------------------------
def _hull_perimeter(p2: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    h = ConvexHull(p2)
    q = p2[h.vertices]
    return float(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum())


def measure(model: GrownHandModel) -> dict:
    """The rest hand's ANSUR II measures (m), taken on the grown skin (hand frame, flat hand):

    - ``hand_length``: the radial styloid's tip (the wrist crease, ANSUR's stylion) to the middle fingertip,
      along the hand;
    - ``hand_breadth``: across the knuckles II-V (thumb excluded), a caliper's width;
    - ``hand_circumference``: a tape round the knuckles II-V (the convex hull of the skin's section there);
    - ``palm_length``: stylion to the crotch between the middle and ring fingers (the middle finger's base);
    - ``digit_ratio``: index over ring finger length, each from its web crotch to its tip (2D:4D)."""
    h = model.hand
    v = model.skin
    order, w = model.bind
    names = list(h.bones)
    thumb = np.isin(order[:, 0], [names.index(b) for b in ("mc_thumb", "pp_thumb", "dp_thumb")])
    j = {n: i for i, n in enumerate(h.joints)}
    sty = h.bones["radius"][:, 0].max()
    mid_axis_y = h.joint_pos[j["middle1"], 1]
    tipv = v[np.abs(v[:, 1] - h.joint_pos[j["middle_null"], 1]) < 0.006]
    hand_length = float(tipv[:, 0].max() - sty)
    xk = np.mean([h.joint_pos[j[f"{f}1"], 0] for f in ("index", "pinky")])
    sec = v[(np.abs(v[:, 0] - xk) < 0.002) & ~thumb]
    hand_breadth = float(sec[:, 1].max() - sec[:, 1].min())
    circ = _hull_perimeter(sec[:, 1:3])

    def crotch(fa, fb):
        """The web between two fingers: walking from past the fingertips toward the wrist along the line midway
        between them, where it first enters the skin (the palm side's web lies furthest out: several heights
        through the fingers' thickness, the furthest out counts)."""
        a = h.joints.index(f"{fa}1")
        xs = np.arange(h.joint_pos[a, 0] + 0.06, h.joint_pos[a, 0] - 0.02, -0.0002)

        def axis(f, k):  # the finger's joint line (MCP, PIP, DIP, tip) at each x
            jp = h.joint_pos[[h.joints.index(f"{f}{s}") for s in ("1", "2", "3", "_null")]]
            return np.interp(xs, jp[:, 0], jp[:, k])

        ym = 0.5 * (axis(fa, 1) + axis(fb, 1))
        zm = 0.5 * (axis(fa, 2) + axis(fb, 2))
        best = -np.inf
        for dz in np.linspace(-0.004, 0.004, 9):
            e = h.envelope(np.c_[xs, ym, zm + dz])
            inside = np.nonzero(e < 0)[0]
            if len(inside):
                best = max(best, float(xs[inside[0]]))
        return best

    palm = crotch("middle", "ring") - sty
    base = {"index": crotch("index", "middle"), "ring": 0.5 * (crotch("middle", "ring") + crotch("ring", "pinky"))}
    fl = {}
    for f in ("index", "ring"):
        tv = v[np.abs(v[:, 1] - h.joint_pos[j[f"{f}_null"], 1]) < 0.006]
        fl[f] = float(tv[:, 0].max() - base[f])
    return {
        "hand_length": hand_length,
        "hand_breadth": hand_breadth,
        "hand_circumference": circ,
        "palm_length": palm,
        "digit_ratio": fl["index"] / fl["ring"],
        "neutral_y": float(mid_axis_y),
    }


def shape_gate(model: GrownHandModel, sex: float) -> dict:
    """Each measure against ANSUR II for the member's sex: its z score, and pass when within the survey's 1st-99th
    percentile (|z| < 2.33). The palm's share of the hand length is checked too (it catches a hand of the right
    length with the wrong finger/palm split)."""
    from splatchar.grown.hand import reference

    m = measure(model)
    out = {}
    for k in ("hand_length", "hand_breadth", "hand_circumference", "palm_length"):
        mu, sd = reference(sex, k)
        z = (m[k] - mu) / sd
        out[k] = {
            "mm": round(m[k] * 1e3, 1),
            "ansur_mean_mm": round(mu * 1e3, 1),
            "z": round(z, 2),
            "pass": bool(abs(z) < 2.33),
        }
    pl, hl = reference(sex, "palm_length"), reference(sex, "hand_length")
    share, ref = m["palm_length"] / m["hand_length"], pl[0] / hl[0]
    out["palm_share"] = {"value": round(share, 3), "ansur": round(ref, 3), "pass": bool(abs(share - ref) < 0.03)}
    dr = reference(sex, "digit_ratio")
    out["digit_ratio"] = {
        "value": round(m["digit_ratio"], 3),
        "population": round(dr[0], 3),
        "pass": bool(abs(m["digit_ratio"] - dr[0]) < 3 * dr[1]),
    }
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


# -- poses ----------------------------------------------------------------------------------------------------------
def _turn(axis, deg: float, about: np.ndarray) -> np.ndarray:
    """4x4 rotation by ``deg`` about the line through ``about`` along ``axis``."""
    from scipy.spatial.transform import Rotation

    M = np.eye(4)
    M[:3, :3] = Rotation.from_rotvec(_unit_rows(axis) * np.radians(deg)).as_matrix()
    M[:3, 3] = about - M[:3, :3] @ about
    return M


def _unit_rows(v):
    v = np.asarray(v, np.float64)
    return v / max(np.linalg.norm(v), 1e-20)


def hand_maps(
    model: GrownHandModel, angles: dict[str, float], thumb_goal: np.ndarray | None = None, thumb_lift: float = 0.0
) -> np.ndarray:
    """Each grown-hand joint's rest -> posed map (J, 4, 4; hand frame) for flexion ``angles`` (degrees, by joint
    name: ``index1`` the MCP, ``index2`` the PIP...), each about its anatomical hinge axis carried by its parent.
    ``thumb_goal``: a hand-frame point the thumb tip reaches for (cyclic coordinate descent over its three joints,
    at most 60 degrees a turn), after its own angles. ``thumb_lift``: the thumb's knuckle (MCP) is then raised
    this far off the palm (by its base joint) and the tip reaches again with the two outer joints, so the
    thumb arches over the fingers instead of lying through them."""
    h = model.hand
    J = len(h.joints)
    M = np.tile(np.eye(4), (J, 1, 1))
    for k, name in enumerate(h.joints):
        par = M[h.parent[k]] if h.parent[k] >= 0 else np.eye(4)
        deg = float(angles.get(name, 0.0))
        M[k] = par @ _turn(h.joint_axes[k, 0], deg, h.joint_pos[k]) if deg else par.copy()
    if thumb_goal is not None:
        chain = [h.joints.index(f"thumb{i}") for i in (1, 2, 3)]
        tip = h.joints.index("thumb_null")
        kids = {j: [c for c in range(J) if _descends(h.parent, c, j)] for j in chain}

        def pos(k):
            return M[k][:3, :3] @ h.joint_pos[k] + M[k][:3, 3]

        def reach(j, src, dst, cap=60.0):
            p = pos(j)
            a, b = src - p, dst - p
            ax = np.cross(a, b)
            sn = np.linalg.norm(ax)
            if sn < 1e-12:
                return
            R = _turn(ax, min(np.degrees(np.arctan2(sn, a @ b)), cap), p)
            for c in [j] + kids[j]:
                M[c] = R @ M[c]

        for _ in range(12):
            for j in reversed(chain):
                reach(j, pos(tip), thumb_goal)
        if thumb_lift:
            k = chain[1]
            knuckle = pos(k) + h.palm * thumb_lift  # one fixed target: the outer joints pivot on the knuckle
            for _ in range(6):
                reach(chain[0], pos(k), knuckle)
                for _i in range(12):
                    for j in (chain[2], chain[1]):
                        reach(j, pos(tip), thumb_goal)
    return M


def _descends(parent, c, j) -> bool:
    while parent[c] >= 0:
        c = parent[c]
        if c == j:
            return True
    return False


def source_world(src: CharacterSource, model: GrownHandModel, maps: np.ndarray) -> np.ndarray:
    """Source-skeleton world matrices (the shape ``GrownHandPose.pose`` takes) from hand-frame joint maps."""
    sk = HandSkeleton(src)
    T = np.eye(4)
    T[:3, :4] = model.xf
    Ti = np.linalg.inv(T)
    W = sk.bind.copy()
    for k, j in enumerate(model.hand.joints):
        i = sk.index(f"{model.side}_{j}")
        W[i] = T @ maps[k] @ Ti @ sk.bind[i]
    return W


FIST_PRESS = (
    0.002  # in a fist the other part's tissue stops this far off a finger's bones (soft tissue gives, bone stops)
)
FIST_OVERCURL = 1.25  # a finger may close past C3's fist angles (times this) until its tissue meets the palm
THUMB_LIFT = 0.012  # the thumb's knuckle raised off the fingers in a fist (it arches over them)


def fist(
    src: CharacterSource, model: GrownHandModel, curl: float = 1.0, fingers=None, thumb: bool = True
) -> np.ndarray:
    """Source-skeleton world matrices for a clenched fist: C3's angles (MCP, PIP, DIP per finger) times ``curl``,
    each finger closing only until its tissue presses on the palm's (``fist_maps``), and the thumb's pad laid on
    the curled index and middle fingers' middle segments until it presses on their tissue."""
    return source_world(src, model, fist_maps(model, curl, fingers, thumb))


def _posed_bone_points(h, world, bones, every: int = 3) -> np.ndarray:
    X = h.bone_transforms(world)
    return np.concatenate([h.bones[b][::every] @ X[b][:3, :3].T + X[b][:3, 3] for b in bones])


def _clearance(h, maps, bones, against) -> float:
    """How far ``against``'s skin stays from ``bones`` in the pose ``maps`` (the least signed distance at the
    posed bone points; m, negative where that skin reaches into the bones). The skin is the measured field
    (``splatchar.grown.skin_field``): the palm does not move in a fist, so its skin is the rest field itself; a
    finger's is the rest field carried by each of its segments, read where that segment is the nearest bone."""
    from splatchar.grown.skin_field import bone_weights

    field = _skin_field()
    world = maps @ h.rest_world()  # rest -> posed maps to posed joint frames
    p = _posed_bone_points(h, world, bones)
    names = list(h.bones)
    least = np.inf
    X = h.bone_transforms(world)
    for part in against:
        if part == "palm":  # where a palm bone is the nearest: the rest fingers and thumb are not there in a fist
            moving = [k for k, b in enumerate(names) if b.startswith(("pp_", "mp_", "dp_", "mc_thumb"))]
            own = ~np.isin(bone_weights(h, p).argmax(1), moving)
            if own.any():
                least = min(least, float(field.distance(h, p[own]).min()))
            # the ball of the thumb goes with the thumb's metacarpal
            q = (p - X["mc_thumb"][:3, 3]) @ X["mc_thumb"][:3, :3]
            own = bone_weights(h, q).argmax(1) == names.index("mc_thumb")
            if own.any():
                least = min(least, float(field.distance(h, q[own]).min()))
            continue
        for seg in (f"pp_{part}", f"mp_{part}", f"dp_{part}"):
            q = (p - X[seg][:3, 3]) @ X[seg][:3, :3]  # the points in that segment's rest space
            own = bone_weights(h, q).argmax(1) == names.index(seg)
            if own.any():
                least = min(least, float(field.distance(h, q[own]).min()))
    return least


def fist_maps(model: GrownHandModel, curl: float = 1.0, fingers=None, thumb: bool = True) -> np.ndarray:
    """``fist``'s grown-hand joint maps (hand frame). A finger stops closing where the palm's tissue would come
    nearer than ``FIST_PRESS`` to its middle and tip bones (soft tissue presses, bone stops); the thumb tip is
    then moved out from the fingers' middle segments along the palm normal until the fingers' tissue stays
    ``FIST_PRESS`` off its bones."""
    h = model.hand
    fingers = P.FIST if fingers is None else fingers
    ang = {}
    for f, aa in fingers.items():
        lo, hi = 0.0, float(curl) * FIST_OVERCURL

        def maps_at(c, f=f, aa=aa):
            return hand_maps(model, {f"{f}{k + 1}": a * c for k, a in enumerate(aa)})

        bones = (f"mp_{f}", f"dp_{f}")
        if _clearance(h, maps_at(hi), bones, ("palm",)) < FIST_PRESS:  # closes until its tissue presses
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _clearance(h, maps_at(mid), bones, ("palm",)) >= FIST_PRESS else (lo, mid)
            hi = lo
        else:  # never meets the palm: the asked curl (closing further is only to reach it)
            hi = float(curl)
        ang.update({f"{f}{k + 1}": a * hi for k, a in enumerate(aa)})
    maps = hand_maps(model, ang)
    if not thumb or curl <= 0:
        return maps
    mids = []
    for f in ("index", "middle"):
        a, b = h.joints.index(f"{f}2"), h.joints.index(f"{f}3")
        pa = maps[a][:3, :3] @ h.joint_pos[a] + maps[a][:3, 3]
        pb = maps[b][:3, :3] @ h.joint_pos[b] + maps[b][:3, 3]
        mids.append(0.5 * (pa + pb))
    tip = h.joints.index("thumb_null")
    rest_tip = h.joint_pos[tip]
    centre = 0.5 * (mids[0] + mids[1])

    def thumb_at(out):
        goal = rest_tip + (centre + h.palm * out - rest_tip) * min(curl, 1.0)
        return hand_maps(model, ang, goal, THUMB_LIFT)

    bones, against = ("pp_thumb", "dp_thumb"), ("index", "middle")
    lo, hi = 0.0, 0.04
    for _ in range(10):  # the nearest the thumb comes with the fingers' tissue still off its bones
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _clearance(h, thumb_at(mid), bones, against) >= FIST_PRESS else (mid, hi)
    return thumb_at(hi)
