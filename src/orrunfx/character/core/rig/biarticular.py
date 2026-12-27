# SPDX-License-Identifier: GPL-3.0-or-later
"""Two-joint muscles (anatomical rig A2b): the hamstrings and the rectus femoris of any limb.

Real limbs have muscles that cross two joints, and their fixed length couples the joints'
limits: with the knee straight the hamstrings stop the hip flexing early; with the knee bent
they go slack and the hip goes on until its capsule stops it. Every joint that moves, whose
parent moves and has a parent bone, gets two such muscles, one on each side of the lower joint:
from the grandparent's bone, over a via beside each joint (a condyle, a heel), to the moving
bone. Where the upper joint is a hinge resting at one end of its range (a straight knee or
elbow) only the muscle stretched at that end is kept, as in real limbs (the calf).

The tendon is sized so the muscle reaches full stretch (``limits.FIBRE_MAX``) three quarters
of the way, in angle, from rest to the corner that stretches it most (the upper joint at its
stretching end, the lower at its tightening end). Each joint keeps its whole range while the
other turns the muscle slack, and loses up to a quarter of it as the other turns it tight
(biped: hip flexion 82 degrees with the knee straight, 110 bent; ankle 37 and 50).
"""

from __future__ import annotations

import numpy as np

from ..anatomy import Muscle
from ..muscles import MuscleField, muscle_length, path_points, pose_world, resample_path, round_cone_rows
from ..skeleton import mirror_name
from .automuscle import PROFILE, _mirror, _side
from .limits import FIBRE_MAX

AROUND = 24
ORIGIN_AT = 0.3  # along the grandparent bone, back from the upper joint
INSERT_AT = 0.25  # along the moving bone, from the lower joint
LEVER = 2.5  # origin this many upper-bone radii off the upper joint's axis
VIA_LEVER = 3.0  # the via beside the lower joint (a condyle, a heel) this many radii off its axis
PROCESS_LEVER = 3.0  # a heel-like process this many radii behind the lower joint
REACH = 0.025  # but no attachment or via further than this (metres) off its bone's surface
THIN = 0.4  # radius as a share of the middle bone's (slimmer than the one-joint muscles under it)
ARM_MIN = 0.001  # metres of lever about the lower joint, everywhere in its range (as the A1 gate)
COUPLE = 0.75  # full stretch this far (in angle) from rest to the corner that stretches it most
TENDON_MAX = 0.92  # share of the length that may be visible tendon (hamstrings are mostly tendon)
COMPLEX = 0.05  # metres: joints closer than this are one joint complex
STIFF_MAX = 0.98  # with pennate fibres, the share that may not stretch (calf fibres ~5 cm of ~45)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _off(r: float, lever: float) -> float:
    """How far off a bone's axis an attachment sits: ``lever`` radii, within reach of its surface."""
    return min(lever * r, r + REACH)


def _ends(spec, sign: float) -> float:
    """The end of the first degree of freedom that turns the way ``sign`` says (+1 = max)."""
    d = spec.dofs[0]
    return d.max_deg if sign > 0 else d.min_deg


def grow_biarticular(plan, existing: list[Muscle] | None = None) -> list[Muscle]:
    ch = plan.character
    sk = ch.skeleton
    pos = sk.bind[:, :3, 3]
    specs = {s.joint: s for s in ch.joint_specs}
    out: list[Muscle] = []
    # the one-joint muscles already there: a two-joint muscle runs over them, not through them
    under = existing if existing is not None else list(ch.muscles)
    rows = None
    if under:
        saved, ch.muscles = ch.muscles, under
        try:
            rest = MuscleField(ch, include_bones=False).at_pose(sk.bind)
        finally:
            ch.muscles = saved
        rows = (rest.a, rest.b, rest.ra, rest.rb)
    t_belly = np.linspace(0.3, 0.7, 7)

    def buried(m) -> bool:
        if rows is None:
            return False
        axis = resample_path(path_points(sk, m, sk.bind), t_belly)
        return int((round_cone_rows(axis, *rows) < 0.0).any(1).sum()) >= 3

    for i, name in enumerate(sk.joints):
        spec = specs.get(name)
        p = sk.parents[i]
        if spec is None or not spec.dofs or p < 0 or name not in plan.main_child:
            continue
        if _side(name) == ".R" and mirror_name(name) in specs:
            continue
        pname = sk.joints[p]
        if not _side(pname):
            continue  # limbs only: a spine's segments are spanned by its long muscles already
        pspec = specs.get(pname)
        pp = sk.parents[p]
        if pspec is None or not pspec.dofs or pp < 0 or sk.parents[pp] < 0:
            continue
        ppname = sk.joints[pp]
        if specs.get(ppname) is None or specs[ppname].bone_radius is None or pspec.bone_radius is None:
            continue
        J, P, G = pos[i], pos[p], pos[pp]
        C = pos[sk.index(plan.main_child[name])]
        if np.linalg.norm(P - G) < 0.04 or np.linalg.norm(J - P) < 0.04:
            continue
        r_g = float(specs[ppname].bone_radius)
        r_p = float(pspec.bone_radius)
        r_j = float(spec.bone_radius or r_p)
        d_up, d_mid, d_out = _unit(P - G), _unit(J - P), _unit(C - J)
        e1 = _unit(np.cross(d_mid, [0.0, 0.0, 1.0] if abs(d_mid[2]) < 0.9 else [1.0, 0.0, 0.0]))
        e2 = np.cross(d_mid, e1)
        ang = np.linspace(0, 2 * np.pi, AROUND, endpoint=False)
        best = {}
        for side in (+1.0, -1.0):  # +1: shortens as the lower joint goes to its max (its flexor side)
            cands = []
            # the lower joint's flexor (or extensor) face: where a lever straight off the joint
            # (a process) pulls hardest that way
            face, strongest = None, 0.0
            for a, ins, wrap in ((a, ins, w) for a in ang for ins in ("shaft", "process") for w in (True, False)):
                n = np.cos(a) * e1 + np.sin(a) * e2
                if ins == "shaft":  # on the moving bone, past the joint
                    ins_off = d_out * INSERT_AT * np.linalg.norm(C - J) + n * _off(r_j, 1.6)
                else:  # on a process behind the joint (a heel, an olecranon)
                    ins_off = d_mid * 0.5 * r_j + n * _off(r_j, PROCESS_LEVER)
                if _side(name) == ".L" and (P + n * 2 * r_g)[0] < pos[p][0] - 1e-6 and abs(n[0]) > 0.7:
                    continue  # keep a left limb's muscle off its inner face toward the midline
                m = Muscle(
                    name="",
                    origin_joint=ppname,
                    insertion_joint=name,
                    # behind (or in front of) the upper joint by a lever, like an ischium or condyle
                    origin_offset=tuple(
                        P - d_up * ORIGIN_AT * np.linalg.norm(P - G) + n * _off(r_g, LEVER * r_p / r_g) - G
                    ),
                    insertion_offset=tuple(ins_off),
                    # over both joints on the same side: a condyle beside each joint, carried by
                    # the bone above it; or straight down to the insertion past the lower joint
                    via=[(ppname, tuple(P - d_up * 0.6 * r_g + n * _off(r_g, VIA_LEVER) - G))]
                    + ([(pname, tuple(J - d_mid * 0.6 * r_p + n * _off(r_p, VIA_LEVER) - P))] if wrap else []),
                    radii=PROFILE * THIN * r_p,
                    tendon_fraction=0.0,
                )

                def L(up, low, m=m, upper=(pname, pspec.dofs[0].name), lower=(name, spec.dofs[0].name)):
                    return muscle_length(sk, m, pose_world(ch, {upper[0]: {upper[1]: up}, lower[0]: {lower[1]: low}}))

                if buried(m):
                    continue
                lo_j, hi_j = spec.dofs[0].min_deg, spec.dofs[0].max_deg
                lo_p, hi_p = pspec.dofs[0].min_deg, pspec.dofs[0].max_deg
                # the lower joint's lever: shortening toward its max on the flexor side
                arm = (L(0.0, hi_j) - L(0.0, lo_j)) * side
                if ins == "process" and -arm > strongest:
                    face, strongest = n, -arm
                if arm >= -0.002:
                    continue
                # and keeps pulling that way over the whole range (no lever that flips over the joint)
                h = 1.0
                if any(
                    side * (L(0.0, a0 - h) - L(0.0, a0 + h)) / np.radians(2 * h) < ARM_MIN
                    for a0 in np.linspace(lo_j, hi_j, 7)
                ):
                    continue
                # the upper end that stretches it
                up_end = hi_p if L(hi_p, 0.0) > L(lo_p, 0.0) else lo_p
                slack_low = hi_j if side > 0 else lo_j  # where the lower joint slackens it
                tight_low = lo_j if side > 0 else hi_j
                L0 = L(0.0, 0.0)
                # full stretch COUPLE of the way (in angle) from rest to the corner that stretches it most
                # (the upper joint at its stretching end, the lower at its tightening end)
                Lmax = L(COUPLE * up_end, COUPLE * tight_low)
                # a joint resting mid-range (a hip, an ankle) is a template's reference pose: the
                # other joint keeps its whole range while it rests there. A hinge resting at one
                # end (a straight knee) is not: the hip's range assumes the knee bent, as in life.
                if lo_p < 0.0 < hi_p:
                    Lmax = max(Lmax, L(0.0, tight_low))
                if lo_j < 0.0 < hi_j:
                    Lmax = max(Lmax, L(up_end, 0.0))
                if lo_p >= 0.0 or hi_p <= 0.0:
                    # a hinge that rests at one end of its range (a straight knee or elbow): only
                    # the muscle its resting end stretches is real (the calf, the forearm flexors);
                    # one stretched by folding it would block the far joint in a common pose
                    if up_end != 0.0:
                        continue
                if L(up_end, tight_low) <= L0 * 1.004:
                    continue  # the corner barely stretches it
                if abs(L(hi_p, tight_low) - L(lo_p, tight_low)) < 0.004 * L0:
                    continue  # the upper joint barely changes it: it would couple nothing
                # the upper joint must never stretch it more than at its stretching end, or the
                # coupling would turn round part way (tight with the knee at 90, slack at 130)
                other = lo_p if up_end == hi_p else hi_p
                ups = np.linspace(up_end, other, 7)
                # (a bump of a tenth of the coupling is a hamstring rolling over its ischium)
                if any(
                    max(L(u, t) for u in ups) > L(up_end, t) + 0.1 * abs(L(up_end, t) - L(other, t))
                    for t in (0.5 * tight_low, tight_low)
                ):
                    continue
                cands.append((-arm, n, m, up_end, slack_low, tight_low, L0, Lmax))
            # a muscle more than 45 degrees round from that face is not this side's two-joint
            # muscle (it would cross the knee at the side and the ankle at the front)
            cands = [c for c in cands if face is not None and float(c[1] @ face) >= np.cos(np.radians(45))]
            if cands:
                best[side] = max(cands, key=lambda c: c[0])
        for side, (_arm, _n, m, _up, _slack, _tight, L0, Lmax) in best.items():
            if Lmax <= L0 * 1.001:
                continue
            stiff = (FIBRE_MAX * L0 - Lmax) / ((FIBRE_MAX - 1.0) * L0)  # inextensible share
            # where both joints shorten it, it goes slack (fibres buckle; a real hamstring does)
            stiff = float(np.clip(stiff, 0.0, STIFF_MAX))
            tf = min(stiff, TENDON_MAX)
            # past a visible tendon the rest is aponeurosis: short pennate fibres (the calf)
            m.fibre_fraction = None if stiff <= tf else 1.0 - stiff
            tag = "flexor" if side > 0 else "extensor"
            base = name[:-2] if _side(name) else name
            m.name = f"{base}_two_joint_{tag}{_side(name)}"
            m.tendon_fraction = tf
            m.group = f"{spec.dofs[0].name}_{'pos' if side > 0 else 'neg'}"
            out.append(m)
    mirrored = []
    for m in out:
        if _side(m.name) == ".L" and mirror_name(m.insertion_joint) in specs:
            mirrored.append(_mirror(m))
    return out + mirrored


def reaches(ch):
    """The joints' ranges and the muscles' lengths alone: what the fits below measure with. They can share one."""
    from .limits import JointLimits

    return JointLimits(ch, ligaments=[], bones=False, soft_tissue=False)


def fit_two_joint_for(ch, lim=None) -> list[str]:
    """For a character whose muscles were drawn, not grown (the full human): every muscle that
    crosses exactly two moving limb joints, one beyond the other (a hamstring over hip and knee,
    the calf over knee and ankle), gets the tendon and fibre shares that make it couple them by
    the same rule as ``grow_biarticular`` (through ``fibre_fraction`` only, so its drawn shape is
    kept): full stretch ``COUPLE`` of the way to the corner that
    stretches it most, each joint keeping its whole range while the other rests where it rests
    mid-range. Only ever tightens a muscle. Changes ``ch.muscles`` in place; returns the names."""
    from .body_build import _sided

    lim = lim or reaches(ch)
    sk = ch.skeleton
    dof_joints = {int(j) for j in lim._dof_joint}
    first = {}
    for k, j in enumerate(lim._dof_joint):
        first.setdefault(int(j), k)
    items = [
        (m.name, [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)])
        for m in ch.muscles
    ]
    paths = lim._paths_from(items)
    out = []
    for i, m in enumerate(ch.muscles):
        span = sorted(set(paths.span[i]) & dof_joints, key=lambda j: len(lim._anc[j]))
        if len(span) < 2 or not all(_sided(sk.joints[j]) for j in span):
            continue
        # the upper joint and the next one down; any further ones must hang below that (the
        # ankle's two joints under a calf)
        up, low = span[0], span[1]
        if up not in lim._anc[low] or any(low not in lim._anc[j] for j in span[2:]):
            continue
        # two joints with no bone between them are one joint complex (the ankle's talocrural and
        # subtalar joints under the soleus): nothing to couple
        if np.linalg.norm(sk.bind[low, :3, 3] - sk.bind[up, :3, 3]) < COMPLEX:
            continue
        kp, kj = first[up], first[low]
        lo_p, hi_p, lo_j, hi_j = lim.range_lo[kp], lim.range_hi[kp], lim.range_lo[kj], lim.range_hi[kj]

        one = lim._paths_from([items[i]])

        def L(a, b, one=one, kp=kp, kj=kj):
            q = np.zeros((1, lim.D))
            q[0, kp], q[0, kj] = a, b
            return float(lim._lengths(one, q)[0, 0])

        L0 = L(0.0, 0.0)
        up_end = hi_p if L(hi_p, 0.0) > L(lo_p, 0.0) else lo_p
        tight_low = hi_j if L(0.0, hi_j) > L(0.0, lo_j) else lo_j
        if (lo_p >= 0.0 or hi_p <= 0.0) and up_end != 0.0:
            continue  # stretched by folding a hinge that rests at one end (see grow_biarticular)
        if L(up_end, tight_low) <= L0 * 1.004:
            continue
        Lmax = L(COUPLE * up_end, COUPLE * tight_low)
        if lo_p < 0.0 < hi_p:
            Lmax = max(Lmax, L(0.0, tight_low))
        if lo_j < 0.0 < hi_j:
            Lmax = max(Lmax, L(up_end, 0.0))
        stiff = float(np.clip((FIBRE_MAX * L0 - Lmax) / ((FIBRE_MAX - 1.0) * L0), 0.0, STIFF_MAX))
        now = 1.0 - (m.fibre_fraction if m.fibre_fraction is not None else 1.0 - m.tendon_fraction)
        if stiff <= now + 1e-6:
            continue
        # a drawn muscle keeps its drawn shape (tendon share): only its fibre reach changes
        m.fibre_fraction = max(min(1.0 - stiff, 1.0 - m.tendon_fraction), 0.01)
        out.append(m.name)
    return out


def free_fists(ch, lim=None) -> list[str]:
    """Lets the hand close with the wrist straight, as real hands do: the long finger muscles run over the wrist and
    all three finger joints, and ``fit_two_joint_for`` gives them just enough reach for the first two. Each gets the
    fibre share that is at full stretch in a fist, so bending the wrist as well still opens the fingers. Changes
    ``ch.muscles``; returns the names."""
    from .limits import FIBRE_MAX

    lim = lim or reaches(ch)
    paths = lim._paths_from([
        (m.name, [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)])
        for m in ch.muscles
    ])  # fmt: skip
    rest = np.zeros((1, lim.D))
    out = []
    for sd in "lr":
        fist = {f"{sd}_{f}{i}": {"flexion": 0.95 * ch.joint_spec(f"{sd}_{f}{i}").dofs[0].max_deg}
                for f in ("index", "middle", "ring", "pinky") for i in (1, 2, 3)}  # fmt: skip
        hand = {lim.sk.index(j) for j in fist}
        L0, L1 = lim._lengths(paths, rest)[0], lim._lengths(paths, lim.vector(fist)[None])[0]
        for i, m in enumerate(ch.muscles):
            if len(hand & set(paths.span[i])) < 2:
                continue
            need = (L1[i] - L0[i]) / ((FIBRE_MAX - 1.0) * L0[i]) + 1e-6
            now = 1.0 - m.tendon_fraction if m.fibre_fraction is None else m.fibre_fraction
            if now < need:
                m.fibre_fraction = float(min(need, 1.0))
                out.append(m.name)
    return out
