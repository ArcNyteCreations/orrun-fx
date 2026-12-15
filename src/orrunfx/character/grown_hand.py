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

import functools
from dataclasses import dataclass

import numpy as np

from . import posing as P
from .skin_surface import CharacterSource, SkinSurface, _unit

SKIN_LEVELS = 2  # Loop levels over the ~1.2 mm template: ~0.3 mm triangles, as fine as the hero store's cell
TEMPLATE_VOXEL = 0.0015
CUT = -0.045  # the grown skin's mesh ends 4.5 cm up the forearm (past the hero store's 3 cm reach)
SHEET_LEVELS = 1  # the posing sheet: ~0.65 mm triangles (C3's hand sheet was ~1.1 mm)
SHELL_REACH = -0.034  # the shell covers the skin from this far up the forearm (the hero store reaches 3 cm)
CONTACT_REACH = 0.015  # the anatomy step leaves skin up to ~1 cm inside other skin in a fist (C3: 0.02 m)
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


@functools.cache
def neutral_template(voxel: float = TEMPLATE_VOXEL):
    """The skin's material: a closed mesh on the neutral hand's rest envelope, and that hand. Cached per process."""
    from splatchar.grown import GrownHand

    h = GrownHand.grow()
    v, f = h.template(voxel, CUT)
    return h, v, f


def member_params(member: CharacterSource):
    """Grown-hand parameters from a member: its sex modifier (0 female .. 1 male; 0.5 when unset), stature and
    heritable hand traits."""
    from splatchar.family.species import height_of
    from splatchar.grown import hand_params

    sex = float(member.modifiers.get("sex", 0.5)) if member.modifiers else 0.5
    t = {k: float(np.asarray(v).ravel()[0]) for k, v in member.traits.items() if np.asarray(v).size == 1}
    return hand_params(sex, height_of(member.mesh_points), t)


@dataclass
class GrownHandModel:
    """A member's grown hand in its world: the anatomy, the frame (3x4, hand -> world), the rest skin (hand
    frame) and its binding to the bones."""

    hand: object  # splatchar.grown.GrownHand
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
    """Grow a member's hand: its bones from its traits, the template skin carried onto them and settled on its
    envelope, eased onto the member's own forearm skin."""
    from splatchar.grown import GrownHand
    from splatchar.grown.hand import _edges

    if side != "l":
        raise NotImplementedError("P1 grows the left hand (the right is its mirror, P2)")
    h0, v0, f = neutral_template()
    hand = GrownHand.grow(params or member_params(member))
    # carry: each neutral bone to this member's bone by the affine map between their vertices
    X0 = {b: np.eye(4) for b in h0.bones}
    X = {b: _affine(h0.bones[b], hand.bones[b]) for b in hand.bones}
    bind0 = h0.binding(v0)
    v = h0.carry(v0, bind0, X, X0)
    e = _edges(f)
    rest_len = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
    cap = v0[:, 0] < CUT + 1e-4
    v = hand.fit_skin(v, f, rest_len, iters=iters, fixed=cap)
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
        cap = v0[:, 0] < CUT + 1e-4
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
    return CharacterSource.from_arrays(
        f"{member.name} grown hand", model.to_world(model.skin), model.faces, names, joints, ji, w,
        traits=dict(member.traits), modifiers=dict(member.modifiers), seed=member.seed, levels=levels)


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


@dataclass
class GrownHandPose(P.CharacterPose):
    """C3's posing sheet for a grown hand: the anatomy moves the skin (bones -> carried skin -> posed envelope ->
    membrane), then C3's contact, sliding and shell."""

    model: GrownHandModel | None = None
    iters: int = 8

    @classmethod
    def for_model(cls, src: CharacterSource, model: GrownHandModel, levels: int = SHEET_LEVELS,
                  reach: float = SHELL_REACH, inner: float = P.SHELL_IN, outer: float = P.SHELL_OUT):
        """The grown hand's sheet (its skin's interpolating Loop surface ``levels`` deep) and the FR9 shell over
        the part from ``reach`` m up the forearm on (the hero store's reach; the cap and seam stay out)."""
        from orrunrender.shell import ShellMap

        surf = SkinSurface.from_mesh(src.mesh_points, src.mesh_faces, levels)
        tris = np.asarray(surf.faces, np.int64)
        local = model.to_hand(surf.points)
        tris = tris[(local[tris][:, :, 0] > reach).all(1)]
        keep, idx = np.unique(tris, return_inverse=True)
        tris = idx.reshape(-1, 3)
        sh = ShellMap.build(surf.points[keep], tris, inner=inner, outer=outer, subdivide=P.SHELL_SUBDIVIDE,
                            name="skin")
        return cls(src, HandSkeleton(src), surf, keep, tris, sh, contact_reach=CONTACT_REACH,
                   contact_method="ray", model=model)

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

    def member_points(self, world: np.ndarray, solver: str = "anatomy", device: str | None = None) -> tuple:
        m = self.model
        hw = self.hand_world(world)
        X = m.hand.bone_transforms(hw)
        x = m.hand.carry(m.skin, m.bind, X)
        fixed = m.seam > 0.999
        x = m.hand.fit_skin(x, m.faces, m.rest_len, world=hw, iters=self.iters, fixed=fixed)
        # the seam band follows its own (unposed) forearm skin
        x = np.where(m.seam[:, None] > 0, m.skin + (x - m.skin) * (1 - m.seam[:, None]), x)
        return m.to_world(x), {"solver": "anatomy", "iterations": self.iters}

    def pose(self, world: np.ndarray, solver: str = "anatomy", contact: bool = True, device: str | None = None):
        if self.rest_inside is None:  # the forearm past the shell (cap and seam) takes no part in contact
            faces = np.asarray(self.surface.faces, np.int64)
            far = self.model.to_hand(self.surface.points)[:, 0] < SHELL_REACH - 0.004
            self.rest_inside = P.inside_other_skin(self.surface.points, faces) | far
        return super().pose(world, solver, contact, device)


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
    base = {"index": crotch("index", "middle"),
            "ring": 0.5 * (crotch("middle", "ring") + crotch("ring", "pinky"))}
    fl = {}
    for f in ("index", "ring"):
        tv = v[np.abs(v[:, 1] - h.joint_pos[j[f"{f}_null"], 1]) < 0.006]
        fl[f] = float(tv[:, 0].max() - base[f])
    return {"hand_length": hand_length, "hand_breadth": hand_breadth, "hand_circumference": circ,
            "palm_length": palm, "digit_ratio": fl["index"] / fl["ring"], "neutral_y": float(mid_axis_y)}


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
        out[k] = {"mm": round(m[k] * 1e3, 1), "ansur_mean_mm": round(mu * 1e3, 1), "z": round(z, 2),
                  "pass": bool(abs(z) < 2.33)}
    pl, hl = reference(sex, "palm_length"), reference(sex, "hand_length")
    share, ref = m["palm_length"] / m["hand_length"], pl[0] / hl[0]
    out["palm_share"] = {"value": round(share, 3), "ansur": round(ref, 3), "pass": bool(abs(share - ref) < 0.03)}
    dr = reference(sex, "digit_ratio")
    out["digit_ratio"] = {"value": round(m["digit_ratio"], 3), "population": round(dr[0], 3),
                          "pass": bool(abs(m["digit_ratio"] - dr[0]) < 3 * dr[1])}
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


def hand_maps(model: GrownHandModel, angles: dict[str, float], thumb_goal: np.ndarray | None = None) -> np.ndarray:
    """Each grown-hand joint's rest -> posed map (J, 4, 4; hand frame) for flexion ``angles`` (degrees, by joint
    name: ``index1`` the MCP, ``index2`` the PIP...), each about its anatomical hinge axis carried by its parent.
    ``thumb_goal``: a hand-frame point the thumb tip reaches for (cyclic coordinate descent over its three joints,
    at most 60 degrees a turn), after its own angles."""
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

        for _ in range(12):
            for j in reversed(chain):
                p = pos(j)
                a, b = pos(tip) - p, thumb_goal - p
                ax = np.cross(a, b)
                sn = np.linalg.norm(ax)
                if sn < 1e-12:
                    continue
                R = _turn(ax, min(np.degrees(np.arctan2(sn, a @ b)), 60.0), p)
                for c in [j] + kids[j]:
                    M[c] = R @ M[c]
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


FIST_THUMB = 0.018  # thumb tip bone to the curled middle segments' axes: the two fingers' flesh radii (C3: 12 mm
# from the member mesh's joints)


def fist(src: CharacterSource, model: GrownHandModel, curl: float = 1.0, fingers=None,
         thumb: float | None = FIST_THUMB) -> np.ndarray:
    """Source-skeleton world matrices for a clenched fist (C3's angles: MCP, PIP, DIP per finger, ``curl`` 0..1)
    with the thumb tip over the curled index and middle fingers' middle segments, ``thumb`` m out from them on the
    palm side."""
    fingers = P.FIST if fingers is None else fingers
    ang = {f"{f}{k + 1}": a * curl for f, aa in fingers.items() for k, a in enumerate(aa)}
    maps = hand_maps(model, ang)
    goal = None
    if thumb is not None and curl > 0:
        h = model.hand
        mids = []
        for f in ("index", "middle"):
            a, b = h.joints.index(f"{f}2"), h.joints.index(f"{f}3")
            pa = maps[a][:3, :3] @ h.joint_pos[a] + maps[a][:3, 3]
            pb = maps[b][:3, :3] @ h.joint_pos[b] + maps[b][:3, 3]
            mids.append(0.5 * (pa + pb))
        out = h.palm * thumb
        tip = h.joints.index("thumb_null")
        rest_tip = h.joint_pos[tip]
        goal = rest_tip + (0.5 * (mids[0] + mids[1]) + out - rest_tip) * min(curl, 1.0)
        maps = hand_maps(model, ang, goal)
    return source_world(src, model, maps)
