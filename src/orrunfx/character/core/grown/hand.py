# SPDX-License-Identifier: GPL-3.0-or-later
"""A hand grown from anatomy (P1 of "grow bodies from anatomy"; docs/characters/grown/README.md).

Bones -> soft tissue -> skin, all from the member's heritable traits:

1. **Bones** (``HandBones``, ``data/grown_hand_bones.npz``): the phalanges of the index to little fingers are the
   OpenHands statistical shape model (CT scans of ten adults; mean and principal modes), the thumb, metacarpals,
   carpals and wrist end of the forearm are Z-Anatomy's (one real body). A member's bones are that template with
   its finger-bone shape modes, digit ratio, hand length and breadth applied (``HandParams``).
2. **Soft tissue** (``TISSUE``): a thickness around every bone, different on the back, palm and both sides of each
   segment, plus the hand's muscle masses (thenar, hypothenar) and the finger webs as capsules hung on the bones.
3. **The envelope** (``GrownHand.envelope``): each bone's signed distance minus its tissue thickness, blended
   (smooth minimum) within the palm and within each finger, and a finger joined to the palm but never to another
   finger. Blending only adds volume, so every point within a bone's minimum tissue thickness is inside the skin:
   **containment by construction**, not points pushed out afterwards.
4. **The skin** (``GrownHand.skin``): its own closed triangle mesh with fixed topology (a template made once from
   the neutral hand), so a skin vertex is a material point. Growing a member or posing it moves the bones, carries
   the skin with them and settles it on the envelope: projected onto it, then slid along it as a membrane
   (springs at the rest edge lengths, tangential moves only). The same solve regrows the hand when a trait changes.

Posing moves the bones rigidly about their joints (``GrownHand.pose``); the posed envelope moves the skin, so a
flexed knuckle's metacarpal head lifts the skin over it, which a skinned mesh cannot do.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "grown_hand_bones.npz"
FINGERS = ("index", "middle", "ring", "pinky")
DIGITS = ("thumb",) + FINGERS
GROUPS = ("palm",) + DIGITS  # the parts whose skins can press on each other

# ANSUR II (2012 US Army anthropometric survey, public domain): 5th and 95th percentiles in cm as published in the
# survey's summary tables (Gordon et al. 2014), read from the ANSUR II data explorer. Means are the mid-points and
# SDs (p95 - p5) / 3.29 (normal). Hand length: wrist crease to the middle fingertip; hand breadth: across the
# knuckles II-V; palm length: wrist crease to the middle finger's palmar base crease.
_P = {
    "female": {
        "hand_length": (16.5, 19.9),
        "hand_breadth": (7.2, 8.5),
        "hand_circumference": (17.3, 20.2),
        "palm_length": (10.0, 11.9),
        "wrist_circumference": (14.2, 16.8),
    },
    "male": {
        "hand_length": (17.7, 21.0),
        "hand_breadth": (8.1, 9.6),
        "hand_circumference": (19.5, 23.0),
        "palm_length": (10.7, 12.7),
        "wrist_circumference": (16.2, 19.1),
    },
}
ANSUR = {s: {k: ((a + b) / 200.0, (b - a) / 329.0) for k, (a, b) in d.items()} for s, d in _P.items()}
STATURE = {"female": (1.628, 0.064), "male": (1.756, 0.069)}  # same survey, m
HAND_STATURE_R = 0.70  # hand length vs stature (adult correlations in the literature are about 0.6-0.8)
BREADTH_LENGTH_R = 0.55  # hand breadth vs hand length
DIGIT_RATIO = {"female": (0.965, 0.03), "male": (0.947, 0.03)}  # 2D:4D, Manning's population figures

# tissue thickness (m) over each bone: back, palm, radial side, ulnar side, beyond the distal end (finger tips)
# Adult means; the fat share of each scales with the member's soft-tissue trait (``HandParams.tissue``).
SKIN = 0.0012  # skin (epidermis and dermis): never thinner than this over bone
KNUCKLE_R = 0.014  # round a metacarpal head the palm's blend narrows (the knuckle's own shape) ...
KNUCKLE_SHARP = 0.7  # ... by this share at the head
KNUCKLE = 0.0028  # over a metacarpal head along its axis (skin and the extensor hood: the knuckle in a fist)
TISSUE = {
    "pp": (0.0026, 0.0060, 0.0038, 0.0038, 0.0),
    "mp": (0.0023, 0.0050, 0.0034, 0.0034, 0.0),
    "dp": (0.0020, 0.0060, 0.0032, 0.0032, 0.0035),
    "mc_thumb": (0.0035, 0.0090, 0.0050, 0.0060, 0.0),
    "pp_thumb": (0.0028, 0.0065, 0.0040, 0.0040, 0.0),
    "dp_thumb": (0.0022, 0.0070, 0.0036, 0.0036, 0.0040),
    "mc": (0.0038, 0.0090, 0.0040, 0.0040, 0.0),
    "mc_index": (0.0038, 0.0090, 0.0050, 0.0040, 0.0),
    "mc_pinky": (0.0038, 0.0090, 0.0040, 0.0060, 0.0),
    "carpal": (0.0055, 0.0080, 0.0050, 0.0050, 0.0),
    "forearm": (0.0045, 0.0065, 0.0050, 0.0050, 0.0),
}
# muscle masses, the palm's fill and the webs: capsules between two ends, each end the mean of points on bones
# (bone, fraction along it, offset (back, palm, radial) in m), radius (m)
CAPSULES = {
    "thenar": ([("trapezium", 0.5, (0.0, 0.006, 0.002))], [("mc_thumb", 0.75, (0.0, 0.007, -0.002))], 0.010),
    "hypothenar": ([("pisiform", 0.5, (0.0, 0.003, -0.003))], [("mc_pinky", 0.70, (0.0, 0.005, -0.004))], 0.008),
    "first_web": ([("mc_thumb", 0.80, (0.0, 0.0, -0.004))], [("mc_index", 0.55, (0.0, 0.002, 0.004))], 0.0065),
    # interossei and lumbricals between the metacarpals, palmar fat and the palmar aponeurosis
    "palm_proximal": ([("mc_index", 0.25, (0.0, 0.006, 0.0))], [("mc_pinky", 0.25, (0.0, 0.006, 0.0))], 0.008),
    "palm_distal": ([("mc_index", 0.85, (0.0, 0.004, 0.0))], [("mc_pinky", 0.85, (0.0, 0.004, 0.0))], 0.0075),
    "web_index_middle": (
        [("pp_index", 0.50, (0.0, 0.002, -0.004))],
        [("pp_middle", 0.50, (0.0, 0.002, 0.004))],
        0.0045,
    ),
    "web_middle_ring": ([("pp_middle", 0.50, (0.0, 0.002, -0.004))], [("pp_ring", 0.50, (0.0, 0.002, 0.004))], 0.0045),
    "web_ring_pinky": ([("pp_ring", 0.50, (0.0, 0.002, -0.004))], [("pp_pinky", 0.50, (0.0, 0.002, 0.004))], 0.0045),
}
for _a, _b in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
    CAPSULES[f"interosseous_{_a}_{_b}"] = (
        [(f"mc_{_a}", 0.15, (0.0, 0.0, 0.0)), (f"mc_{_b}", 0.15, (0.0, 0.0, 0.0))],
        [(f"mc_{_a}", 0.62, (0.0, 0.0, 0.0)), (f"mc_{_b}", 0.62, (0.0, 0.0, 0.0))],
        0.0060,
    )  # stops short of the heads: the valleys between knuckles
# a phalanx's shaft is narrower than its heads; flesh fills the waist (m added mid-shaft: back, palm, sides)
SHAFT_FILL = (0.0008, 0.0020, 0.0018)
K_FINGER = 0.005  # smooth-minimum width within a finger
K_PALM = 0.014  # within the palm (fills between the metacarpals as the interossei do)
K_JOIN = 0.006  # a finger to the palm
K_THUMB = 0.008  # the thumb to the palm
JOIN_NEAR, JOIN_FAR = 0.016, 0.030  # a finger blends into the palm within these distances of its knuckle (MCP)
THUMB_NEAR, THUMB_FAR = 0.022, 0.040  # the thumb round its MCP joint (its metacarpal is all palm-blended)
TEMPLATE_VOXEL = 0.0008  # template skin lattice (vertex spacing about this)
FAR = 0.04  # a bone more than this from a point does not shape it
MAX_STEP = 0.002  # longest projection step
CONTACT_BASE = 0.05  # round a digit's own base its palm is not "other" tissue (added to the palm's field there)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def _smin_var(a, b, k):
    """``smin`` with a blend width per point (0: plain minimum)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / np.maximum(k, 1e-12)
    return np.minimum(a, b) - h * h * k * 0.25


def smin(a, b, k):
    """Polynomial smooth minimum (k = blend width); never above min(a, b)."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


# -- the bone data ---------------------------------------------------------------------------------------------------
@dataclass
class HandBones:
    """The template hand (left, rest frame: x wrist -> middle knuckle, y towards the index, z = x cross y)."""

    names: list[str]
    verts: dict[str, np.ndarray]
    faces: dict[str, np.ndarray]
    modes: dict[str, np.ndarray]  # (k, n, 3) at one SD
    joints: list[str]
    parent: np.ndarray
    joint_pos: np.ndarray
    joint_axes: np.ndarray  # (J, 3, 3) rows: flexion axis, back, long axis
    joint_bone: list[str]
    palm: np.ndarray

    @classmethod
    @functools.cache
    def load(cls, path: str | Path = DATA) -> HandBones:
        d = np.load(path)
        names = [str(b) for b in d["bones"]]
        return cls(
            names,
            {b: d[f"v_{b}"].astype(np.float64) for b in names},
            {b: d[f"f_{b}"].astype(np.int64) for b in names},
            {b: d[f"modes_{b}"].astype(np.float64) for b in names if f"modes_{b}" in d},
            [str(j) for j in d["joints"]],
            d["joint_parent"].astype(np.int64),
            d["joint_pos"].astype(np.float64),
            d["joint_axes"].astype(np.float64),
            [str(b) for b in d["joint_bones"]],
            d["palm"].astype(np.float64),
        )

    def digest(self) -> str:
        h = hashlib.sha1()
        for b in self.names:
            h.update(self.verts[b].astype(np.float32).tobytes())
        return h.hexdigest()[:12]


def bone_group(b: str) -> str:
    """The digit a bone belongs to (``palm`` for carpals, metacarpals 2-5 and the forearm)."""
    if b in ("radius", "ulna"):
        return "forearm"
    for f in DIGITS:
        if b.endswith("_" + f) and (b.startswith(("pp", "mp", "dp")) or b == "mc_thumb"):
            return f
    return "palm"


def bone_tissue(b: str) -> tuple:
    if b in TISSUE:
        return TISSUE[b]
    if b in ("radius", "ulna"):
        return TISSUE["forearm"]
    if b.startswith("mc_"):
        return TISSUE["mc"]
    if b.startswith(("pp_", "mp_", "dp_")):
        return TISSUE[b[:2]]
    return TISSUE["carpal"]


# -- traits -> parameters -----------------------------------------------------------------------------------------
@dataclass
class HandParams:
    """What a hand grows from: measured sizes (m), the 2D:4D digit ratio, finger-bone shape (OpenHands modes 2-4,
    in SDs) and soft tissue (SDs; scales the fat share of every thickness)."""

    hand_length: float = ANSUR["male"]["hand_length"][0]
    hand_breadth: float = ANSUR["male"]["hand_breadth"][0]
    digit_ratio: float = DIGIT_RATIO["male"][0]
    bone_shape: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tissue: float = 0.0
    sex: float = 1.0  # 0 female .. 1 male (picks the ANSUR reference)

    def key(self) -> tuple:
        return (
            round(self.hand_length, 6),
            round(self.hand_breadth, 6),
            round(self.digit_ratio, 5),
            tuple(round(x, 4) for x in self.bone_shape),
            round(self.tissue, 4),
            round(self.sex, 4),
        )


def _ref(sex: float, name: str) -> tuple[float, float]:
    f, m = ANSUR["female"][name], ANSUR["male"][name]
    s = float(np.clip(sex, 0.0, 1.0))
    return f[0] + s * (m[0] - f[0]), f[1] + s * (m[1] - f[1])


def reference(sex: float, name: str) -> tuple[float, float]:
    """ANSUR II mean and SD of a hand measure (m) for a sex value (0 female .. 1 male, interpolated)."""
    if name == "digit_ratio":
        s = float(np.clip(sex, 0.0, 1.0))
        f, m = DIGIT_RATIO["female"], DIGIT_RATIO["male"]
        return f[0] + s * (m[0] - f[0]), f[1]
    if name == "stature":
        s = float(np.clip(sex, 0.0, 1.0))
        f, m = STATURE["female"], STATURE["male"]
        return f[0] + s * (m[0] - f[0]), f[1] + s * (m[1] - f[1])
    return _ref(sex, name)


def hand_params(sex: float = 1.0, stature: float | None = None, traits: dict | None = None) -> HandParams:
    """A member's hand parameters from its sex, stature (m) and heritable hand traits (``hand_skeleton_traits``):
    hand length follows stature (correlation ``HAND_STATURE_R``) plus its own heritable part; breadth follows
    length plus its own part."""
    t = traits or {}
    zs = 0.0
    if stature is not None:
        m, s = reference(sex, "stature")
        zs = (float(stature) - m) / s
    zl = float(t.get("hand_length", 0.0))
    zb = float(t.get("hand_breadth", 0.0))
    zlen = HAND_STATURE_R * zs + np.sqrt(1 - HAND_STATURE_R**2) * zl
    zbr = BREADTH_LENGTH_R * zlen + np.sqrt(1 - BREADTH_LENGTH_R**2) * zb
    lm, ls = reference(sex, "hand_length")
    bm, bs = reference(sex, "hand_breadth")
    dm, _ds = reference(sex, "digit_ratio")
    return HandParams(
        hand_length=lm + ls * zlen,
        hand_breadth=bm + bs * zbr,
        digit_ratio=float(t.get("digit_ratio", dm)),
        bone_shape=tuple(float(t.get(f"finger_bones_{k}", 0.0)) for k in (1, 2, 3)),
        tissue=float(t.get("hand_tissue", 0.0)),
        sex=float(sex),
    )


def hand_skeleton_traits():
    """The heritable hand traits (``orrunfx.character.core.family.species.TraitSpec``), appended last to the human species so
    founders drawn from a seed keep every older trait's draw. Heritabilities from twin studies: hand and finger
    lengths about 0.8 (bone lengths are among the most heritable body measures), breadth about 0.7, the 2D:4D
    ratio 0.66 (Paul et al. 2006), soft tissue (fat) about 0.5. Sizes are in SDs: stature carries most of hand
    length (``hand_params``)."""
    from ..family.species import TraitSpec

    return {
        "hand_length": TraitSpec(
            "hand_length", "scalar", 0.80, "Hand length (own part, SD)", 0.2, mean=0.0, sigma=1.0, low=-3.0, high=3.0
        ),
        "hand_breadth": TraitSpec(
            "hand_breadth", "scalar", 0.70, "Hand breadth (own part, SD)", 0.2, mean=0.0, sigma=1.0, low=-3.0, high=3.0
        ),
        "digit_ratio": TraitSpec(
            "digit_ratio",
            "scalar",
            0.66,
            "Index to ring finger ratio (2D:4D)",
            0.3,
            mean=0.956,
            sigma=0.03,
            low=0.85,
            high=1.07,
        ),
        "finger_bones_1": TraitSpec(
            "finger_bones_1", "scalar", 0.75, "Finger bone shape 1 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "finger_bones_2": TraitSpec(
            "finger_bones_2", "scalar", 0.75, "Finger bone shape 2 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "finger_bones_3": TraitSpec(
            "finger_bones_3", "scalar", 0.75, "Finger bone shape 3 (SD)", 0.3, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
        "hand_tissue": TraitSpec(
            "hand_tissue", "scalar", 0.50, "Hand soft tissue (SD)", 0.4, mean=0.0, sigma=1.0, low=-2.5, high=2.5
        ),
    }


# -- distance to bone meshes (Warp BVH, CPU or GPU) --------------------------------------------------------------
@functools.cache
def _pool():
    import os
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1)))


@functools.cache
def _kernel():
    import warp as wp

    @wp.kernel
    def bone_distance(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), far: float, out: wp.array(dtype=float)):
        i = wp.tid()
        r = wp.mesh_query_point_sign_normal(mesh, q[i], far)
        if r.result:
            c = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
            out[i] = r.sign * wp.length(q[i] - c)
        else:
            out[i] = far

    return bone_distance


class _Mesh:
    def __init__(self, v: np.ndarray, f: np.ndarray, device: str, reach: float = FAR):
        import warp as wp

        self.device = device
        self.pts = wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device=device)
        self.idx = wp.array(np.asarray(f, np.int32).ravel(), dtype=int, device=device)
        self.mesh = wp.Mesh(points=self.pts, indices=self.idx)
        self.reach = reach
        self.lo = v.min(0) - reach
        self.hi = v.max(0) + reach

    def distance(self, q: np.ndarray) -> np.ndarray:
        import warp as wp

        out = np.full(len(q), FAR)
        sel = np.nonzero(((q > self.lo) & (q < self.hi)).all(1))[0]
        if len(sel):
            qa = wp.array(np.asarray(q[sel], np.float32), dtype=wp.vec3, device=self.device)
            o = wp.empty(len(sel), dtype=float, device=self.device)
            wp.launch(_kernel(), dim=len(sel), inputs=[self.mesh.id, qa, self.reach, o], device=self.device)
            out[sel] = np.minimum(o.numpy(), FAR)
        return out


# -- the grown hand -------------------------------------------------------------------------------------------------
@dataclass
class Frame:
    """A bone's rest frame: centre, axes rows (long axis distal, back, radial), half length."""

    centre: np.ndarray
    axes: np.ndarray
    length: float


@dataclass
class GrownHand:
    """One member's hand: grown bones, joints and envelope (left hand rest frame, m). Build with :meth:`grow`."""

    params: HandParams
    bones: dict[str, np.ndarray]  # grown rest vertices
    faces: dict[str, np.ndarray]
    joints: list[str]
    parent: np.ndarray
    joint_pos: np.ndarray  # grown rest joint centres
    joint_axes: np.ndarray
    joint_bone: list[str]
    frames: dict[str, Frame]
    palm: np.ndarray
    device: str = "cpu"
    _meshes: dict = field(default_factory=dict, repr=False)

    # -- growing ------------------------------------------------------------------------------------------------
    @classmethod
    def grow(cls, params: HandParams | None = None, device: str = "cpu", data: HandBones | None = None) -> GrownHand:
        p = params or HandParams()
        hb = data or HandBones.load()
        bones = {b: v.copy() for b, v in hb.verts.items()}
        jpos = hb.joint_pos.copy()
        # 1. finger-bone shape: OpenHands modes 2-4 (mode 1 is mostly size, which hand length sets)
        for b, m in hb.modes.items():
            for k, z in enumerate(p.bone_shape):
                if z:
                    bones[b] = bones[b] + z * m[k + 1]
        for j, name in enumerate(hb.joints):  # PIP/DIP/tip centres ride the head of the bone they sit on
            if name[-1] in "23" or name.endswith("_null"):
                pb = hb.joint_bone[hb.parent[j]]
                if pb in hb.modes:
                    near = np.argsort(np.linalg.norm(hb.verts[pb] - hb.joint_pos[j], axis=1))[:60]
                    jpos[j] = jpos[j] + (bones[pb][near] - hb.verts[pb][near]).mean(0)
        # 2. digit ratio: index and ring lengths (MCP to tip) moved apart about their knuckles, product kept
        idx = {n: i for i, n in enumerate(hb.joints)}
        r0 = _finger_len(jpos, idx, "index") / _finger_len(jpos, idx, "ring")
        q = np.sqrt(p.digit_ratio / r0)
        for f, s in (("index", q), ("ring", 1.0 / q)):
            _scale_finger(bones, jpos, hb, idx, f, s)
        # 3. size: uniform scale to hand length, then breadth across the hand (y)
        L0 = _bone_hand_length(bones, jpos, idx)
        s = (p.hand_length - TISSUE["dp"][4]) / L0
        for b in bones:
            bones[b] = bones[b] * s
        jpos = jpos * s
        B0 = _bone_breadth(bones)
        side = TISSUE["mc_index"][2] + TISSUE["mc_pinky"][3]
        by = (p.hand_breadth - side) / B0
        yc = jpos[idx["middle1"], 1]
        for b in bones:
            bones[b][:, 1] = yc + (bones[b][:, 1] - yc) * by
        jpos[:, 1] = yc + (jpos[:, 1] - yc) * by
        hand = cls(
            p,
            bones,
            dict(hb.faces),
            list(hb.joints),
            hb.parent.copy(),
            jpos,
            hb.joint_axes.copy(),
            list(hb.joint_bone),
            {},
            hb.palm.copy(),
            device,
        )
        hand.frames = {b: hand._frame(b) for b in bones}
        return hand

    def _frame(self, b: str) -> Frame:
        v = self.bones[b]
        c = 0.5 * (v.min(0) + v.max(0)) if b in ("radius", "ulna") else v.mean(0)
        grp = bone_group(b)
        if b in self.joint_bone:
            j = self.joint_bone.index(b)
            along, back = self.joint_axes[j, 2], self.joint_axes[j, 1]
        else:
            along = np.array([1.0, 0, 0])
            back = -self.palm
            if b.startswith("mc_"):
                a = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
                along = a if a[0] > 0 else -a
        if grp == "thumb" and b != "mc_thumb":
            pass
        back = _unit(back - along * (back @ along))
        radial = np.cross(along, back)
        if radial[1] < 0 and grp != "thumb":  # radial = towards the thumb (+y)
            radial = -radial
        s = (v - c) @ along
        return Frame(
            c + along * 0.5 * (s.max() + s.min()), np.stack([along, back, radial]), 0.5 * float(s.max() - s.min())
        )

    # -- joints and posing --------------------------------------------------------------------------------------
    def rest_world(self) -> np.ndarray:
        """Joint world matrices at rest (translation only)."""
        W = np.tile(np.eye(4), (len(self.joints), 1, 1))
        W[:, :3, 3] = self.joint_pos
        return W

    def bone_transforms(self, world: np.ndarray | None) -> dict[str, np.ndarray]:
        """4x4 rest -> posed transform of every bone for joint world matrices ``world`` (None: rest)."""
        out = {b: np.eye(4) for b in self.bones}
        if world is None:
            return out
        rest = self.rest_world()
        for j, b in enumerate(self.joint_bone):
            M = world[j] @ np.linalg.inv(rest[j])
            if b == "palm":
                for pb in self.bones:
                    if bone_group(pb) == "palm":
                        out[pb] = M
            elif b:
                out[b] = M
        return out

    # -- the envelope -------------------------------------------------------------------------------------------
    def mesh(self, b: str) -> _Mesh:
        if b not in self._meshes:
            # beyond its thickest tissue plus its group's blend width a bone cannot shape the skin
            k = K_PALM if bone_group(b) in ("palm", "forearm") else max(K_FINGER, K_JOIN, K_THUMB)
            reach = (max(bone_tissue(b)) + SHAFT_FILL[1]) * np.exp(0.15 * max(self.params.tissue, 0)) + k + 0.003
            self._meshes[b] = _Mesh(self.bones[b], self.faces[b], self.device, reach * self.size_scale())
        return self._meshes[b]

    def bone_distance(self, b: str, p: np.ndarray, xf: np.ndarray | None = None) -> np.ndarray:
        """Signed distance from (posed) points to bone ``b`` (its pose ``xf``)."""
        q = p if xf is None else (p - xf[:3, 3]) @ xf[:3, :3]
        return self.mesh(b).distance(q)

    def thickness(self, b: str, q: np.ndarray) -> np.ndarray:
        """Tissue thickness over bone ``b`` at rest-space points ``q`` (by direction from its axis)."""
        fr = self.frames[b]
        d, pa, ra, ul, tip = bone_tissue(b)
        r = q - fr.centre
        s = r @ fr.axes[0]
        perp = r - np.outer(s, fr.axes[0])
        n = _unit(perp)
        cb, cr = n @ fr.axes[1], n @ fr.axes[2]
        t = (
            d * np.maximum(cb, 0) ** 2
            + pa * np.maximum(-cb, 0) ** 2
            + ra * np.maximum(cr, 0) ** 2
            + ul * np.maximum(-cr, 0) ** 2
        )
        if b.startswith(("pp_", "mp_", "dp_")):  # fill the shaft's waist
            u = np.clip(s / max(fr.length, 1e-6), -1, 1)
            fb, fp, fs = SHAFT_FILL
            fill = fb * np.maximum(cb, 0) ** 2 + fp * np.maximum(-cb, 0) ** 2 + fs * cr**2
            t = t + fill * (1 - u * u) * (0.5 if b.startswith("dp_") else 1.0)
        if b.startswith("mc_") and b != "mc_thumb":  # over the head, along the axis: the knuckle
            ca = s / np.maximum(np.linalg.norm(r, axis=1), 1e-9)
            w = np.clip((ca - 0.55) / 0.35, 0, 1) * np.clip((s - 0.4 * fr.length) / (0.1 * fr.length + 1e-6), 0, 1)
            t = t + (KNUCKLE - t) * w * w * (3 - 2 * w)
        if tip > 0:  # past the distal end (finger tips): towards the tip thickness
            w = np.clip((s - fr.length * 0.6) / (0.4 * fr.length + 0.004), 0, 1) ** 2
            t = t + (tip - t) * w * np.clip(1 - np.linalg.norm(perp, axis=1) / 0.012, 0, 1)
        fat = np.exp(0.15 * self.params.tissue)  # the fat share scales with the soft-tissue trait
        return SKIN + (t - SKIN) * fat

    def _capsule(self, name: str, p: np.ndarray, X: dict) -> np.ndarray:
        e0, e1, rad = CAPSULES[name]
        ends = []
        for spec in (e0, e1):
            pts = []
            for b, f, (ob, op, orad) in spec:
                fr = self.frames[b]
                a = fr.centre + fr.axes[0] * fr.length * (2 * f - 1) + fr.axes[1] * (ob - op) + fr.axes[2] * orad
                M = X[b]
                pts.append(M[:3, :3] @ a + M[:3, 3])
            ends.append(np.mean(pts, 0))
        a, b = ends
        ab = b - a
        h = np.clip((p - a) @ ab / max(ab @ ab, 1e-20), 0, 1)
        return np.linalg.norm(p - (a + np.outer(h, ab)), axis=1) - rad * self.size_scale()

    def size_scale(self) -> float:
        return self.params.hand_length / ANSUR["male"]["hand_length"][0]

    def envelope(self, p: np.ndarray, world: np.ndarray | None = None, parts: bool = False, owner=None):
        """The skin envelope's value at (posed) points ``p`` (negative inside), for joint world matrices ``world``.
        ``parts``: also return each bone's ``distance - thickness`` (dict).

        ``owner``: per point the part (index into ``GROUPS``; -1 none) whose skin it is. A part's skin then sees
        the other parts pressed against it as soft tissue does: where two parts' tissue overlaps (a fingertip on
        the palm), the contact surface is where their fields are equal, ``max(union, (own - other) / 2)``. Both
        skins meet there, flattened and never through each other: contact by construction. A digit never presses
        on the palm round its own base, where the two blend (the base weight)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        groups, terms = self.group_fields(p, world)
        out = np.full(len(p), FAR)
        J = self.joint_world(world)
        base = {}
        for f in DIGITS:
            # a digit blends into the palm only round its base: a fingertip pressed on the palm stays two skins
            j = self.joints.index("thumb2" if f == "thumb" else f"{f}1")
            r0, r1 = (JOIN_NEAR, JOIN_FAR) if f != "thumb" else (THUMB_NEAR, THUMB_FAR)
            s = self.size_scale()
            w = np.clip((r1 * s - np.linalg.norm(p - J[j], axis=1)) / ((r1 - r0) * s), 0.0, 1.0)
            k = (K_THUMB if f == "thumb" else K_JOIN) * w * w * (3 - 2 * w)
            out = np.minimum(out, _smin_var(groups[f], groups["palm"], k))
            if f == "thumb":  # for contact the whole first metacarpal is the thumb's base (the thenar wraps it)
                j1 = self.joints.index("thumb1")
                w = np.maximum(w, np.clip((r1 * s - np.linalg.norm(p - J[j1], axis=1)) / ((r1 - r0) * s), 0.0, 1.0))
            base[f] = w
        if owner is not None:
            out = self._contact(out, groups, base, np.asarray(owner))
        return (out, terms) if parts else out

    def group_fields(self, p: np.ndarray, world: np.ndarray | None = None) -> tuple[dict, dict]:
        """Each part's own tissue field (``GROUPS``: the palm with its capsules, each digit) at points ``p``, and
        each bone's ``distance - thickness``."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        X = self.bone_transforms(world)
        terms = {}
        qs = {b: (p - X[b][:3, 3]) @ X[b][:3, :3] for b in self.bones}
        for b in self.bones:
            self.mesh(b)
        import warp as wp

        wp.load_module(_kernel().module, device=self.device)  # compiled once here, not by every thread at once
        # Warp's CPU launches release the GIL: one thread per core over the bones
        ds = dict(
            zip(self.bones, _pool().map(lambda b: self._meshes[b].distance(qs[b]), list(self.bones)), strict=True)
        )
        for b in self.bones:
            q, d = qs[b], ds[b]
            near = d < FAR
            t = np.zeros(len(p))
            if near.any():
                t[near] = self.thickness(b, q[near])
            terms[b] = np.where(near, d - t, FAR)
        # the palm blends its bones broadly, but not round the metacarpal heads: knuckles stand out of the back
        heads = np.array(
            [
                X[b][:3, :3] @ (self.frames[b].centre + self.frames[b].axes[0] * self.frames[b].length) + X[b][:3, 3]
                for b in (f"mc_{f}" for f in FINGERS)
            ]
        )
        near = np.linalg.norm(p[:, None, :] - heads[None], axis=2).min(1)
        kp = K_PALM * (1.0 - KNUCKLE_SHARP * np.clip(1.0 - near / (KNUCKLE_R * self.size_scale()), 0.0, 1.0))
        groups = {g: np.full(len(p), FAR) for g in ("palm",) + DIGITS}
        for b, v in terms.items():
            g = bone_group(b)
            g = "palm" if g == "forearm" else g
            groups[g] = _smin_var(groups[g], v, kp) if g == "palm" else smin(groups[g], v, K_FINGER)
        for c in CAPSULES:
            groups["palm"] = _smin_var(groups["palm"], self._capsule(c, p, X), kp * 0.6)
        return groups, terms

    @staticmethod
    def _contact(union, groups, base, owner):
        """``envelope``'s contact surface for each point's own part (see there)."""
        out = union.copy()
        for gi, g in enumerate(GROUPS):
            sel = owner == gi
            if not sel.any():
                continue
            if g == "palm":
                other = np.min([groups[f][sel] + CONTACT_BASE * base[f][sel] for f in DIGITS], axis=0)
            else:
                other = np.min(
                    [groups["palm"][sel] + CONTACT_BASE * base[g][sel]] + [groups[f][sel] for f in DIGITS if f != g],
                    axis=0,
                )
            out[sel] = np.maximum(union[sel], 0.5 * (groups[g][sel] - other))
        return out

    def joint_world(self, world: np.ndarray | None) -> np.ndarray:
        """Joint centres in the pose (rest when None)."""
        return self.joint_pos if world is None else np.asarray(world)[:, :3, 3]

    def gradient(self, p: np.ndarray, world=None, h: float = 0.0001, owner=None) -> tuple[np.ndarray, np.ndarray]:
        """Envelope value and gradient (central differences) at points ``p``."""
        p = np.asarray(p, np.float64)
        off = np.concatenate([np.zeros((1, 3)), np.eye(3) * h, -np.eye(3) * h])
        own = None if owner is None else np.repeat(np.asarray(owner), 7)
        v = self.envelope((p[:, None, :] + off[None]).reshape(-1, 3), world, owner=own).reshape(len(p), 7)
        g = (v[:, 1:4] - v[:, 4:7]) / (2 * h)
        return v[:, 0], g

    def project(self, p: np.ndarray, world=None, steps: int = 3, owner=None) -> np.ndarray:
        """Points moved onto the envelope (Newton steps along its gradient); ``owner`` as in ``envelope``."""
        x = np.asarray(p, np.float64).copy()
        own = None if owner is None else np.asarray(owner)
        for _ in range(steps):
            e, g = self.gradient(x, world, owner=own)
            gn = np.linalg.norm(g, axis=1)
            # off the plateau far from every bone the field says nothing: stay. Where two parts press (owner)
            # the field is a crease of two and its slope can be shallow: those steps are checked
            ok = gn > (0.2 if own is None else 0.02)
            step = np.clip(e / np.maximum(gn, 1e-6), -MAX_STEP, MAX_STEP)
            dx = np.zeros_like(x)
            dx[ok] = -(step[ok] / gn[ok])[:, None] * g[ok]
            if own is None:
                x += dx
                continue
            # a step must bring the point nearer the surface, else half of it (up to three times)
            todo = np.nonzero(ok)[0]
            for _h in range(4):
                if not len(todo):
                    break
                en = self.envelope(x[todo] + dx[todo], world, owner=own[todo])
                good = np.abs(en) < np.abs(e[todo])
                x[todo[good]] += dx[todo[good]]
                todo = todo[~good]
                dx[todo] *= 0.5
        return x

    # -- the skin -----------------------------------------------------------------------------------------------
    def box(self, world=None) -> tuple[np.ndarray, np.ndarray]:
        X = self.bone_transforms(world)
        pts = np.concatenate([self.bones[b] @ X[b][:3, :3].T + X[b][:3, 3] for b in self.bones])
        pad = 0.015 * self.size_scale()
        return pts.min(0) - pad, pts.max(0) + pad

    def template(self, voxel: float = TEMPLATE_VOXEL, cut: float = -0.045) -> tuple[np.ndarray, np.ndarray]:
        """A closed skin mesh on this hand's rest envelope (surface nets, triangulated), cut by a flat cap at
        ``cut`` m along the hand (into the forearm). Its topology is the skin's material: grow other members by
        :meth:`fit_skin` from it."""
        from ..body import surface_nets

        lo, hi = self.box()
        lo[0] = max(lo[0], cut - 2 * voxel)

        def fn(q):
            return np.maximum(self.envelope(q), cut - q[:, 0])

        v, quads = surface_nets(fn, lo, hi, voxel)
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        v, tris = _clean(v, tris, short=0.3 * voxel)
        v = _relax_on(self, v, tris, cut, iters=6)
        return v, tris

    def binding(self, v: np.ndarray, sigma: float = 0.003, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Which bones carry each rest skin vertex: the ``k`` bones whose envelope term is lowest there, weighted
        by exp(-(term - lowest) / sigma). Returns (bone index (V, k), weight (V, k))."""
        _e, terms = self.envelope(v, parts=True)
        names = list(self.bones)
        T = np.stack([terms[b] for b in names], 1)
        order = np.argsort(T, axis=1)[:, :k]
        t = np.take_along_axis(T, order, 1)
        w = np.exp(-(t - t[:, :1]) / sigma)
        return order, w / w.sum(1, keepdims=True)

    def carry(self, v: np.ndarray, bind, X: dict, rest_X: dict | None = None) -> np.ndarray:
        """Rest skin vertices carried by their bones' transforms (blended; ``rest_X``: where they were bound)."""
        names = list(self.bones)
        order, w = bind
        out = np.zeros_like(v)
        for k in range(order.shape[1]):
            M = np.stack([X[names[i]] for i in order[:, k]])
            if rest_X is not None:
                M = M @ np.linalg.inv(np.stack([rest_X[names[i]] for i in order[:, k]]))
            out += w[:, k : k + 1] * (np.einsum("nij,nj->ni", M[:, :3, :3], v) + M[:, :3, 3])
        return out

    def fit_skin(
        self,
        v0: np.ndarray,
        tris: np.ndarray,
        rest_len: np.ndarray,
        world=None,
        iters: int = 12,
        cut: float | None = None,
        fixed: np.ndarray | None = None,
        owner=None,
    ) -> np.ndarray:
        """Settle skin vertices on the (posed) envelope: project onto it, then slide along it as a membrane
        (edge springs at ``rest_len``, tangential moves only), ``iters`` times. ``fixed``: vertices that stay.
        ``owner``: each vertex's part (``skin_owner``), for skin pressed on skin (``envelope``)."""
        x = self.project(v0, world, owner=owner)
        if fixed is not None:
            x[fixed] = np.asarray(v0, np.float64)[fixed]
        e = _edges(tris)
        for _ in range(iters):
            x = _membrane_step(x, e, rest_len, self.gradient(x, world, owner=owner)[1], fixed)
            x2 = self.project(x, world, steps=2, owner=owner)
            if fixed is not None:
                x2[fixed] = x[fixed]
            x = x2
        return self.unfold(x, tris, world, fixed, owner)

    def keep_off_bones(
        self, x: np.ndarray, world=None, least: float = SKIN, skip=("radius", "ulna"), h: float = 0.0001
    ) -> np.ndarray:
        """Skin points moved out to at least ``least`` from every bone (the skin itself never thins below that):
        along each near bone's distance gradient."""
        x = np.asarray(x, np.float64).copy()
        X = self.bone_transforms(world)
        for b in self.bones:
            if b in skip:
                continue
            d = self.bone_distance(b, x, X[b])
            near = np.nonzero(d < least)[0]
            if not len(near):
                continue
            p = x[near]
            g = np.stack(
                [
                    (self.bone_distance(b, p + e, X[b]) - self.bone_distance(b, p - e, X[b])) / (2 * h)
                    for e in np.eye(3) * h
                ],
                1,
            )
            x[near] = p + _unit(g) * (least - d[near])[:, None]
        return x

    def unfold(self, x: np.ndarray, tris: np.ndarray, world=None, fixed=None, owner=None, rounds: int = 8):
        """Smooth out folds the fit left (a triangle turned back against its corners' normals, where the membrane
        bunched skin into a tight spot): tangential Laplacian over the fold and two rings round it, back onto the
        envelope, until none is left."""
        x = np.asarray(x, np.float64).copy()
        tris = np.asarray(tris, np.int64)
        e = _edges(tris)
        last = None
        for _ in range(rounds):
            bad = _folded(x, tris)
            if not bad.any() or (last is not None and bad.sum() >= last):
                break  # none left, or what is left is no fold this can open
            last = int(bad.sum())
            on = np.zeros(len(x), bool)
            on[tris[bad].ravel()] = True
            for _r in range(2):
                on[e[on[e[:, 0]], 1]] = True
                on[e[on[e[:, 1]], 0]] = True
            if fixed is not None:
                on &= ~fixed
            for _k in range(3):
                acc = np.zeros_like(x)
                cnt = np.zeros(len(x))
                np.add.at(acc, e[:, 0], x[e[:, 1]])
                np.add.at(acc, e[:, 1], x[e[:, 0]])
                np.add.at(cnt, e[:, 0], 1)
                np.add.at(cnt, e[:, 1], 1)
                lap = acc[on] / np.maximum(cnt[on], 1)[:, None] - x[on]
                own = None if owner is None else np.asarray(owner)[on]
                n = _unit(self.gradient(x[on], world, owner=own)[1])
                x[on] += 0.5 * (lap - n * (lap * n).sum(1, keepdims=True))
                x[on] = self.project(x[on], world, steps=2, owner=own)
        return x


def skin_owner(hand: GrownHand, order: np.ndarray) -> np.ndarray:
    """Each skin vertex's part (index into ``GROUPS``) from its nearest bone (``order[:, 0]`` of a binding)."""
    names = list(hand.bones)
    gi = np.array([GROUPS.index("palm" if bone_group(b) == "forearm" else bone_group(b)) for b in names])
    return gi[np.asarray(order)[:, 0]]


def _finger_len(jpos, idx, f):
    return float(np.linalg.norm(jpos[idx[f"{f}_null"]] - jpos[idx[f"{f}1"]]))


def _scale_finger(bones, jpos, hb, idx, f, s):
    """Lengthen a finger by ``s`` along its axis about its knuckle (bones and joints)."""
    a = hb.joint_axes[idx[f"{f}1"], 2]
    o = jpos[idx[f"{f}1"]]
    for b in (f"pp_{f}", f"mp_{f}", f"dp_{f}"):
        r = bones[b] - o
        bones[b] = o + r + np.outer((r @ a) * (s - 1), a)
    for j in (f"{f}2", f"{f}3", f"{f}_null"):
        r = jpos[idx[j]] - o
        jpos[idx[j]] = o + r + a * (r @ a) * (s - 1)


def _bone_hand_length(bones, jpos, idx) -> float:
    """Bone hand length: from the radial styloid's tip (the wrist crease) to the middle finger's tip bone, along x."""
    return float(jpos[idx["middle_null"], 0] - bones["radius"][:, 0].max())


def _bone_breadth(bones) -> float:
    """Bone breadth across the knuckles II-V (heads of the index and little metacarpals)."""
    hi = bones["mc_index"][bones["mc_index"][:, 0] > np.percentile(bones["mc_index"][:, 0], 80)]
    lo = bones["mc_pinky"][bones["mc_pinky"][:, 0] > np.percentile(bones["mc_pinky"][:, 0], 80)]
    return float(hi[:, 1].max() - lo[:, 1].min())


def _edges(tris: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    return np.unique(e, axis=0)


def _membrane_step(x, e, rest_len, grad, fixed=None, rate: float = 0.5):
    """One Jacobi step of edge springs at their rest lengths, keeping only the move along the surface."""
    d = x[e[:, 1]] - x[e[:, 0]]
    ln = np.linalg.norm(d, axis=1)
    corr = ((ln - rest_len) / np.maximum(ln, 1e-12))[:, None] * d * 0.5
    acc = np.zeros_like(x)
    cnt = np.zeros(len(x))
    np.add.at(acc, e[:, 0], corr)
    np.add.at(acc, e[:, 1], -corr)
    np.add.at(cnt, e[:, 0], 1)
    np.add.at(cnt, e[:, 1], 1)
    mv = rate * acc / np.maximum(cnt, 1)[:, None]
    n = _unit(grad)
    mv = mv - n * (mv * n).sum(1, keepdims=True)
    if fixed is not None:
        mv[fixed] = 0
    return x + mv


def _clean(v, tris, short: float = 0.0):
    """Merge the ends of edges shorter than ``short`` (surface nets leaves near-duplicate vertices), then drop
    degenerate and repeated triangles and unused vertices."""
    if short > 0:
        e = _edges(tris)
        ln = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
        root = np.arange(len(v))

        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i

        for a, b in e[ln < short]:
            ra, rb = find(a), find(b)
            if ra != rb:
                root[rb] = ra
        r = np.array([find(i) for i in range(len(v))])
        acc = np.zeros_like(v)
        np.add.at(acc, r, v)
        v = acc / np.maximum(np.bincount(r, minlength=len(v)), 1)[:, None]
        tris = r[tris]
        t = np.sort(tris, 1)
        _u, first = np.unique(t, axis=0, return_index=True)
        tris = tris[np.sort(first)]
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    tris = tris[ok]
    used, inv = np.unique(tris, return_inverse=True)
    return v[used], inv.reshape(-1, 3)


def _folded(v: np.ndarray, tris: np.ndarray, cmin: float = 0.0) -> np.ndarray:
    """Triangles whose normal turns more than acos(``cmin``) from one of their corners' vertex normals."""
    fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    fn, vn = _unit(fn), _unit(vn)
    return (np.einsum("tkc,tc->tk", vn[tris], fn) < cmin).any(1)


def _relax_on(hand: GrownHand, v, tris, cut, iters=4):
    """Even out a surface-nets mesh along the envelope (uniform Laplacian, tangential), cap vertices kept on the
    cut plane."""
    e = _edges(tris)
    cap = v[:, 0] < cut + 1e-4
    for _ in range(iters):
        acc = np.zeros_like(v)
        cnt = np.zeros(len(v))
        np.add.at(acc, e[:, 0], v[e[:, 1]])
        np.add.at(acc, e[:, 1], v[e[:, 0]])
        np.add.at(cnt, e[:, 0], 1)
        np.add.at(cnt, e[:, 1], 1)
        lap = acc / np.maximum(cnt, 1)[:, None] - v
        _e, g = hand.gradient(v)
        n = _unit(g)
        n[cap] = (-1.0, 0.0, 0.0)
        lap = lap - n * (lap * n).sum(1, keepdims=True)
        v = v + 0.5 * lap
        on = ~cap
        v[on] = hand.project(v[on], steps=2)
        v[cap, 0] = cut
    return v


def mirror(hand_points: np.ndarray) -> np.ndarray:
    """Left-hand rest-frame points as the right hand's (z flips; triangles must flip winding too)."""
    out = np.array(hand_points, np.float64)
    out[..., 2] *= -1
    return out


__all__ = [
    "ANSUR",
    "GrownHand",
    "HandBones",
    "HandParams",
    "hand_params",
    "hand_skeleton_traits",
    "mirror",
    "reference",
    "smin",
    "replace",
]
