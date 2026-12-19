# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole skeleton grown from traits (P2 of "grow bodies from anatomy"; docs/plans/grown-skeleton-p2.md).

One reference skeleton (MHR's 127 joints carrying Z-Anatomy's bones, ``full_body``) is sized per member:

1. **Measures** (``data/grown_body_ansur.json``, ANSUR II, public domain): stature and 19 skeletal measures
   (segment lengths between landmarks, breadths, head sizes), each a z-score with the population's sex-specific
   mean and SD. The measures are correlated as in the survey: each one is its regression on the measures before it
   (stature first) plus its own part, ``z = L u`` with ``L`` the Cholesky factor of the pooled within-sex
   correlation. The own parts ``u`` are the member's heritable skeleton traits (``skeleton_traits``), independent,
   each inherited with the heritability that makes the whole measure inherit as twin studies found.
2. **Segment scales**: every joint carries the bone it owns; that bone scales along its axis by its segment's
   measure over the reference's, and across by a skeletal breadth (limbs: bimalleolar breadth; trunk: chest and
   pelvis breadths; head, jaw and feet along the world axes). The hand takes the grown hand's length and breadth
   (``grown.hand.hand_params``), so the rig hand and the P1 hand agree.
3. **Joints**: each child joint's rest offset from its parent is scaled by the parent's scale, so joints follow
   the scaled bones, and the feet are put back on the ground. Rotations are unchanged: the grown skeleton is the
   reference skeleton with longer or shorter, wider or narrower bones, never a different pose.

The reference's own measure values are the survey's expectation for a body of its stature, halfway between the
sexes (MHR's neutral body is not one sex), so the average member of each sex is the survey's mean.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np

from ..skeleton import Skeleton

STATS_FILE = "data/grown_body_ansur.json"
TRAIT_PREFIX = "bone_"  # the own part of skeletal measure m is the heritable trait bone_<m>
TISSUE_PREFIX = "tissue_"  # ... and of a soft-tissue measure (a girth, P3) tissue_<m>

LIMB_BREADTH = "bimalleolarbreadth"
# (joint, along measure, across measures, axis child) on the left side and the centre; the right mirrors the left.
# Across measures: one name scales both cross directions; two names scale world x and world y (front-back).
SEGMENT_BONES = {
    "l_upleg": ("thigh", (LIMB_BREADTH,), "l_lowleg"),
    "l_lowleg": ("shank", (LIMB_BREADTH,), "l_foot"),
    "l_uparm": ("acromionradialelength", (LIMB_BREADTH,), "l_lowarm"),
    "l_lowarm": ("radialestylionlength", (LIMB_BREADTH,), "l_wrist"),
    "l_clavicle": ("biacromialbreadth", (LIMB_BREADTH,), "l_uparm"),
}
# joints scaled along the world axes: (x measure, y measure, z measure); None = ratio 1
WORLD_BONES = {
    "root": ("bicristalbreadth", "bicristalbreadth", "pelvis"),
    "c_spine0": ("bicristalbreadth", "chestdepth", "pelvis"),
    "c_spine1": ("bicristalbreadth", "chestdepth", "trunk"),
    "c_spine2": ("chestbreadth", "chestdepth", "trunk"),
    "c_spine3": ("chestbreadth", "chestdepth", "trunk"),
    "c_neck": ("headbreadth", "headlength", "neck"),
    "c_head": ("headbreadth", "headlength", "tragiontopofhead"),
    "c_jaw": ("bizygomaticbreadth", "headlength", "mentonsellionlength"),
    "l_foot": ("footbreadthhorizontal", "footlength", "ankle_height"),
}
FIXED = ("eye",)  # eyeballs keep their size (their position follows the head)
FOOT_JOINTS = ("talocrural", "subtalar", "transversetarsal", "ball")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SCALP = "scalp"  # distance from the skull's top to the vertex, kept from the reference


@cache
def stats() -> dict:
    return json.loads(resources.files("splatchar").joinpath(STATS_FILE).read_text())


def measure_names() -> list[str]:
    return list(stats()["measures"])


def tissue_names() -> list[str]:
    """The soft-tissue measures (girths, P3), after every skeletal one in ``measure_names``."""
    return list(stats().get("tissue", ()))


def trait_name(measure: str) -> str:
    """The heritable trait holding a measure's own part."""
    return (TISSUE_PREFIX if measure in tissue_names() else TRAIT_PREFIX) + measure


def _sex_mix(sex: float) -> float:
    return float(np.clip(sex, 0.0, 1.0))


def mean_sd(sex: float) -> tuple[np.ndarray, np.ndarray]:
    """Survey mean and SD (m) of every measure for a sex value (0 female .. 1 male, interpolated)."""
    d, s = stats(), _sex_mix(sex)
    f, m = d["female"], d["male"]
    mean = np.array(f["mean"]) + s * (np.array(m["mean"]) - np.array(f["mean"]))
    sd = np.array(f["sd"]) + s * (np.array(m["sd"]) - np.array(f["sd"]))
    return mean, sd


def chol() -> np.ndarray:
    return np.array(stats()["cholesky"])


def measures_from(sex: float, stature: float | None = None, traits: dict | None = None) -> dict[str, float]:
    """A member's measures (m) from its sex, stature (m, or its own trait) and heritable skeleton traits.
    Stature fixes the first z; every other measure is its regression on the ones before it plus its own part."""
    t = traits or {}
    names = measure_names()
    mean, sd = mean_sd(sex)
    u = np.array([float(t.get(trait_name(n), 0.0)) for n in names])
    L = chol()
    if stature is not None:
        u[0] = (float(stature) - mean[0]) / sd[0] / L[0, 0]
    z = L @ u
    return dict(zip(names, (mean + sd * z).tolist(), strict=True))


def own_parts(sex: float, values: dict[str, float]) -> dict[str, float]:
    """The heritable own parts (traits) that give these measures (inverse of ``measures_from``)."""
    names = measure_names()
    mean, sd = mean_sd(sex)
    z = (np.array([values[n] for n in names]) - mean) / sd
    u = np.linalg.solve(chol(), z)
    return {trait_name(n): float(v) for n, v in zip(names, u, strict=True)}


def conditional(sex: float, fixed: dict[str, float]) -> dict[str, float]:
    """The expected measures given some of them (m): the survey's conditional mean. The other measures move with
    the fixed ones as the population's correlations say (a longer leg comes with a longer thigh and shank)."""
    names = measure_names()
    mean, sd = mean_sd(sex)
    C = np.array(stats()["correlation"])
    idx = [names.index(k) for k in fixed]
    zf = np.array([(fixed[k] - mean[names.index(k)]) / sd[names.index(k)] for k in fixed])
    z = np.zeros(len(names))
    if idx:
        z = C[:, idx] @ np.linalg.solve(C[np.ix_(idx, idx)], zf)
        z[idx] = zf
    return dict(zip(names, (mean + sd * z).tolist(), strict=True))


@cache
def reference_measures() -> dict[str, float]:
    """The reference skeleton's own measures: the survey's expectation for its stature, halfway between sexes."""
    from ..full_body import mhr_neutral

    _sk, _body, height_cm = mhr_neutral()
    return conditional(0.5, {"stature": height_cm / 100.0})


def skeleton_traits() -> dict:
    """The heritable skeleton traits (``splatchar.family.species.TraitSpec``): each measure's own part in SDs
    (stature is the species' ``height`` trait, so it has none here). Heritabilities: ``own_heritability`` in
    ``grown_body_ansur.json``, from twin studies (sources listed there)."""
    from ..family.species import TraitSpec

    d = stats()
    out = {}
    for n, h in zip(d["measures"][1:], d["own_heritability"][1:], strict=True):
        label = n.replace("_", " ")
        kind = "Tissue" if n in tissue_names() else "Skeleton"
        out[trait_name(n)] = TraitSpec(
            trait_name(n),
            "scalar",
            float(h),
            f"{kind}: {label} (own part, SD)",
            0.2,
            mean=0.0,
            sigma=1.0,
            low=-3.0,
            high=3.0,
        )
    return out


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _along(axis, s_along: float, s_across: float) -> np.ndarray:
    a = _unit(axis)
    return s_across * np.eye(3) + (s_along - s_across) * np.outer(a, a)


def _side_name(side: str, short: str) -> str:
    return f"{side}_{short}"


@dataclass
class GrownSkeleton:
    """A member's grown skeleton: its measures, the rig ``Skeleton`` (same joints and rotations as the reference,
    grown offsets) and every joint's scale (3x3, world axes) for what the joint carries."""

    sex: float
    measures: dict[str, float]
    hand_length: float
    hand_breadth: float
    skeleton: Skeleton
    scales: np.ndarray  # (J, 3, 3) world-axis scale of each joint's bone
    reference: Skeleton
    ground: float = 0.0  # z lift applied to put the feet on the ground
    stature: float = 0.0  # vertex height (m) measured on the grown skeleton
    extras: dict = field(default_factory=dict)

    # -- carrying joint-local data -------------------------------------------------------------------------------
    def local_scale(self, joint: str | int) -> np.ndarray:
        """The scale of a joint's bone in its own bind frame (for points stored in that frame)."""
        j = joint if isinstance(joint, int) else self.skeleton.index(joint)
        R = self.reference.bind[j][:3, :3]
        return R.T @ self.scales[j] @ R

    def points(self, joint: str | int, local: np.ndarray) -> np.ndarray:
        """Points stored in a joint's bind frame (reference), carried to the grown bone (same frame)."""
        return np.asarray(local, np.float64) @ self.local_scale(joint).T

    def radius_scale(self, joint: str | int) -> float:
        """How a round cone's radius on this joint's bone grows: the geometric mean of the two smallest scales."""
        j = joint if isinstance(joint, int) else self.skeleton.index(joint)
        ev = np.sort(np.linalg.eigvalsh(0.5 * (self.scales[j] + self.scales[j].T)))
        return float(np.sqrt(ev[0] * ev[1]))

    def world(self, joint: str | int, rest_world: np.ndarray) -> np.ndarray:
        """Reference rest points (world) owned by a joint, carried to the grown skeleton."""
        j = joint if isinstance(joint, int) else self.skeleton.index(joint)
        t0 = self.reference.bind[j][:3, 3]
        t1 = self.skeleton.bind[j][:3, 3]
        return t1 + (np.asarray(rest_world, np.float64) - t0) @ self.scales[j].T

    def joint_positions(self) -> dict[str, np.ndarray]:
        return {n: self.skeleton.bind[i][:3, 3].copy() for i, n in enumerate(self.skeleton.joints)}


def _hand_ratio(sex: float, stature: float, traits: dict) -> tuple[float, float, float, float]:
    from .hand import hand_params

    ref = reference_measures()
    p = hand_params(sex, stature, traits)
    r = hand_params(0.5, ref["stature"], {})
    return p.hand_length / r.hand_length, p.hand_breadth / r.hand_breadth, p.hand_length, p.hand_breadth


def joint_scales(ref: Skeleton, ratio: dict[str, float], hand: tuple[float, float]) -> np.ndarray:
    """World-axis scale (J, 3, 3) of every joint's bone from measure ratios (member / reference)."""
    J = len(ref.joints)
    pos = {n: ref.bind[i][:3, 3] for i, n in enumerate(ref.joints)}
    S = np.tile(np.eye(3), (J, 1, 1))
    own = np.zeros(J, bool)

    def put(name: str, m: np.ndarray):
        if name in pos:
            i = ref.index(name)
            S[i] = m
            own[i] = True

    for side in "lr":
        mirror = np.diag([-1.0, 1.0, 1.0]) if side == "r" else np.eye(3)
        for short, (along, across, child) in SEGMENT_BONES.items():
            j = _side_name(side, short[2:])
            c = _side_name(side, child[2:])
            put(j, _along(pos[c] - pos[j], ratio[along], ratio[across[0]]))
        fx, fy, fz = WORLD_BONES["l_foot"]
        foot = np.diag([ratio[fx], ratio[fy], ratio[fz]])
        for short in ("foot",) + FOOT_JOINTS:
            put(_side_name(side, short), mirror @ foot @ mirror)
        w = _side_name(side, "wrist")
        if w in pos:
            hand_s = _along(pos[_side_name(side, "middle1")] - pos[w], hand[0], hand[1])
            for i in _descendants(ref, ref.index(w)) + [ref.index(_side_name(side, "wrist_twist"))]:
                S[i] = hand_s
                own[i] = True
    for j, (mx, my, mz) in WORLD_BONES.items():
        if j.startswith("l_"):
            continue
        put(j, np.diag([ratio[mx], ratio[my], ratio[mz]]))
    # helper joints (twists, nulls, tongue, teeth) carry their parent's scale; eyes keep their size
    for i, n in enumerate(ref.joints):
        if own[i] or any(f in n for f in FIXED):
            continue
        p = ref.parents[i]
        if p >= 0:
            S[i] = S[p]
    return S


def _descendants(sk: Skeleton, j: int) -> list[int]:
    out, front = [j], {j}
    for i, p in enumerate(sk.parents):
        if p in front:
            out.append(i)
            front.add(i)
    return out


def grow_bind(ref: Skeleton, S: np.ndarray) -> np.ndarray:
    """New bind matrices: each child's rest offset from its parent scaled by the parent's bone scale."""
    bind = ref.bind.copy()
    for i, p in enumerate(ref.parents):
        if p < 0:
            continue
        off = ref.bind[i][:3, 3] - ref.bind[p][:3, 3]
        bind[i][:3, 3] = bind[p][:3, 3] + S[p] @ off
    return bind


@cache
def _reference():
    from ..full_body import ANATOMY_FILE, _load, mhr_neutral

    sk, body, height_cm = mhr_neutral()
    chains = _load(ANATOMY_FILE)["bones"]
    return sk, body, height_cm / 100.0, chains


def _chain_points_world(sk: Skeleton, chains: dict, joints: tuple[str, ...]) -> list[tuple[str, np.ndarray]]:
    out = []
    for j in joints:
        b = sk.bind[sk.index(j)]
        for c in chains.get(j, []):
            out.append((j, np.asarray(c["points"]) @ b[:3, :3].T + b[:3, 3]))
    return out


def grow_skeleton(sex: float = 0.5, stature: float | None = None, traits: dict | None = None) -> GrownSkeleton:
    """A member's grown skeleton from sex (0 female .. 1 male), stature (m; None = the stature trait or the mean)
    and heritable skeleton and hand traits."""
    t = dict(traits or {})
    ref_sk, _body, ref_height, chains = _reference()
    m = measures_from(sex, stature, t)
    refm = reference_measures()
    ratio = {k: m[k] / refm[k] for k in m}
    # the neck: what stature leaves above the cervicale, less the head above the ear (tragion to vertex)
    cerv = sum(m[k] for k in ("ankle_height", "shank", "thigh", "pelvis", "trunk"))
    rcerv = sum(refm[k] for k in ("ankle_height", "shank", "thigh", "pelvis", "trunk"))
    ratio["neck"] = (m["stature"] - cerv - m["tragiontopofhead"]) / (refm["stature"] - rcerv - refm["tragiontopofhead"])
    hl, hb, hand_len, hand_br = _hand_ratio(sex, m["stature"], t)
    S = joint_scales(ref_sk, ratio, (hl, hb))
    bind = grow_bind(ref_sk, S)
    grown = Skeleton(list(ref_sk.joints), list(ref_sk.parents), bind)
    gs = GrownSkeleton(sex, m, hand_len, hand_br, grown, S, ref_sk)
    feet = ("l_foot", "r_foot") + tuple(f"{s}_{f}" for s in "lr" for f in FOOT_JOINTS)
    ref_sole = min(p[:, 2].min() for _j, p in _chain_points_world(ref_sk, chains, feet))
    sole = min(gs.world(j, p)[:, 2].min() for j, p in _chain_points_world(ref_sk, chains, feet))
    lift = ref_sole - sole
    grown.bind[:, 2, 3] += lift
    grown.bind[0, 2, 3] -= lift  # body_world stays at the origin
    gs.ground = lift
    gs.stature = vertex_height(gs)
    return gs


def vertex_height(gs: GrownSkeleton) -> float:
    """Stature measured on the grown skeleton: the skull's top plus the reference's scalp (vertex over skull)."""
    ref_sk, _body, ref_height, chains = _reference()
    top0 = max(p[:, 2].max() for _j, p in _chain_points_world(ref_sk, chains, ("c_head",)))
    top = max(gs.world(j, p)[:, 2].max() for j, p in _chain_points_world(ref_sk, chains, ("c_head",)))
    return float(top + (ref_height - top0))


def segment_lengths(gs: GrownSkeleton) -> dict[str, float]:
    """Joint-to-joint lengths (m) of the left limb segments and the shoulder and hip spacings."""
    p = gs.joint_positions()

    def d(a, b):
        return float(np.linalg.norm(p[a] - p[b]))

    return {
        "thigh": d("l_upleg", "l_lowleg"),
        "shank": d("l_lowleg", "l_foot"),
        "upper_arm": d("l_uparm", "l_lowarm"),
        "forearm": d("l_lowarm", "l_wrist"),
        "shoulders": d("l_uparm", "r_uparm"),
        "hips": d("l_upleg", "r_upleg"),
    }


__all__ = [
    "GrownSkeleton",
    "conditional",
    "grow_skeleton",
    "mean_sd",
    "measure_names",
    "tissue_names",
    "trait_name",
    "measures_from",
    "own_parts",
    "reference_measures",
    "segment_lengths",
    "skeleton_traits",
    "vertex_height",
]
