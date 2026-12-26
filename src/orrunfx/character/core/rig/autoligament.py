# SPDX-License-Identifier: GPL-3.0-or-later
"""Grow ligaments for any skeleton (anatomical rig A2b).

Every joint that moves gets a capsule: for each of its degrees of freedom and each way it
turns, one band across the joint, wrapping over the end of the moving bone (as a capsule wraps
a condyle), on the side that stretches fastest past the end of that motion and never reaches its
limit inside any motion's range (the back of a knee for straightening, the front for bending). Its slack is set so
it reaches its limit (slack plus give) exactly at the end of the joint's range, so the
template's ranges become where the tissue stops the joint, not a box. A hinge also gets a
collateral band on each side of its axis: those barely stretch in the hinge's own motion and
hold it against sideways bending (they become limits once joints get those motions).
"""

from __future__ import annotations

import numpy as np

from ..anatomy import Ligament
from ..skeleton import mirror_name
from ..skinning import axis_angle

AROUND = 16  # candidate sides around the bone
REACH = (0.7, 1.4)  # attachments this many bone radii from the joint, along each bone
LIFT = 1.0  # and this many bone radii out from the axis (on the bone surface)
GIVE = 0.06


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _side(name: str) -> str:
    return name[-2:] if name.endswith((".L", ".R")) else ""


def _mirror_offset(o) -> tuple[float, float, float]:
    return (-float(o[0]), float(o[1]), float(o[2]))


def _radius(spec) -> float | None:
    """A joint's bone radius: its own, or the mean of its real bone shapes (a human's)."""
    if spec.bone_radius:
        return float(spec.bone_radius)
    rads = [float(np.mean(r)) for _, r in (spec.bone_chains or []) if len(r)]
    return float(np.mean(rads)) if rads else None


def main_children(ch) -> dict[str, str]:
    """Each joint's main child (the one its bone points to), by the body plans' rule: the first
    child, a centre joint's first centre child, a hand's middle finger; helper joints (twist, ``_proc``, ``_null``) only
    when there is nothing else."""
    sk = ch.skeleton
    x = sk.bind[:, 0, 3]
    # a real person's spine is not on x = 0 to the last digit: the human rig's centre joints are known by name too
    centre = [abs(x[j]) < 1e-9 or n == "root" or n.startswith("c_") for j, n in enumerate(sk.joints)]

    def helper(n):
        return "twist" in n or n.endswith("_proc") or n.endswith("_null")

    out = {}
    for j, name in enumerate(sk.joints):
        kids = [c for c, p in enumerate(sk.parents) if p == j]
        if not kids:
            continue
        real = [c for c in kids if not helper(sk.joints[c])] or kids
        if centre[j]:
            real = [c for c in real if centre[c]] or real
        middle = [c for c in real if "middle" in sk.joints[c]]  # a hand points down its middle finger
        out[name] = sk.joints[(middle or real)[0]]
    return out


def grow_ligaments_for(ch, give: float = GIVE, whole_range: bool = False) -> list[Ligament]:
    """``grow_ligaments`` for any character (a human body, not only a body plan)."""
    from types import SimpleNamespace

    return grow_ligaments(SimpleNamespace(character=ch, main_child=main_children(ch)), give, whole_range)


def grow_ligaments(plan, give: float = GIVE, whole_range: bool = False) -> list[Ligament]:
    """Capsule bands for every moving joint of a built plan's character (see the module doc).

    ``whole_range``: a band chosen although another motion stretches it a hair further (up to 0.1 %) gets that much
    more slack; without it such a band can stop that motion halfway."""
    ch = plan.character
    sk = ch.skeleton
    pos = sk.bind[:, :3, 3]
    specs = {s.joint: s for s in ch.joint_specs}
    out: list[Ligament] = []
    made: dict[str, list[Ligament]] = {}
    for i, name in enumerate(sk.joints):
        spec = specs.get(name)
        p = sk.parents[i]
        if spec is None or not spec.dofs or p < 0 or name not in plan.main_child:
            continue
        if _side(name) == ".R" and mirror_name(name) in specs:
            continue
        pname = sk.joints[p]
        # the bone before the joint: the parent's, or past a helper joint with no bone of its own
        # (a human's wrist hangs on a twist joint, its ankle on a foot joint at the same place)
        k = p
        while k >= 0 and (
            specs.get(sk.joints[k]) is None
            or _radius(specs[sk.joints[k]]) is None
            or np.linalg.norm(pos[k] - pos[i]) < 0.01
        ):
            k = sk.parents[k]
        if k < 0:
            continue
        J, P = pos[i], pos[p]
        D = pos[k]  # where the bone before the joint comes from
        C = pos[sk.index(plan.main_child[name])]
        # degrees of freedom turn about axes in the joint's bind frame; offsets are stored in
        # each joint's bind frame (a body plan's frames are world-aligned, a human's are not)
        Rj, Rp = sk.bind[i][:3, :3], sk.bind[p][:3, :3]

        def wax(dof, Rj=Rj):
            return Rj @ np.asarray(dof.axis, np.float64)

        d_in = _unit(J - D)  # parent bone direction, into the joint
        d_out = _unit(C - J)  # moving bone direction
        rp = float(_radius(specs[sk.joints[k]]))
        r = float(_radius(spec) or rp)
        # radial directions around the joint, perpendicular to the moving bone
        e1 = _unit(np.cross(d_out, [0.0, 0.0, 1.0] if abs(d_out[2]) < 0.9 else [1.0, 0.0, 0.0]))
        e2 = np.cross(d_out, e1)
        ang = np.linspace(0, 2 * np.pi, AROUND, endpoint=False)
        radial = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2  # (S, 3)
        # a band runs from the parent bone, over the joint (a via on the moving bone's end, like
        # a capsule wrapping a condyle), down the moving bone; twist bands spiral a quarter turn
        A = J - d_in * REACH[0] * rp + radial * LIFT * rp
        V = J + radial * LIFT * r
        B = J + d_out * REACH[1] * r + radial * LIFT * r
        # (A side, B side, wraps over V): capsule bands, spiral bands for twist, and crossed bands
        # through the joint (cruciate: taut in extension, slack when the joint bends)
        bands = [(k, k, True) for k in range(AROUND)]
        bands += [(k, (k + q) % AROUND, True) for k in range(AROUND) for q in (1, 2, 4, 6, -1, -2, -4, -6)]
        bands += [(k, (k + AROUND // 2) % AROUND, False) for k in range(AROUND)]
        # short oblique fibres across the joint (a disc's annulus): they stretch most in twist
        oblique = [(k, (k + q) % AROUND, False) for k in range(AROUND) for q in (1, 2, 3, -1, -2, -3)]
        n_cross = len(bands)
        bands += oblique
        ia = np.array([x[0] for x in bands])
        ib = np.array([x[1] for x in bands])
        wraps = np.array([x[2] for x in bands])
        Bc = J + d_out * REACH[1] * r + radial * 0.5 * r  # a crossed band ends inside the bone's end
        Bo = J + d_out * 0.2 * r + radial * LIFT * r  # an oblique fibre ends just past the joint
        Ao = J - d_in * 0.2 * rp + radial * LIFT * rp

        is_obl = np.arange(len(bands)) >= n_cross
        A_all = np.where(is_obl[:, None], Ao[ia], A[ia])
        B_all = np.where(wraps[:, None], B[ib], np.where(is_obl[:, None], Bo[ib], Bc[ib]))

        def lengths(dof, deg, V=V, ia=ia, J=J, B_all=B_all, A_all=A_all, wraps=wraps):
            R = axis_angle(wax(dof), np.radians(deg))
            v = (V[ia] - J) @ R.T + J
            b = (B_all - J) @ R.T + J
            wrapped = np.linalg.norm(v - A_all, axis=1) + np.linalg.norm(b - v, axis=1)
            return np.where(wraps, wrapped, np.linalg.norm(b - A_all, axis=1))

        # every single-motion pose inside the ranges, to keep a band from stopping another motion early
        inside = {
            dof.name: np.array([lengths(dof, x) for x in np.linspace(dof.min_deg, dof.max_deg, 25)])
            for dof in spec.dofs
        }
        mine: list[Ligament] = []
        for dof in spec.dofs:
            for end, sgn in ((dof.min_deg, -1.0), (dof.max_deg, 1.0)):
                L_end = lengths(dof, end)
                rate = (lengths(dof, end + sgn * 2.0) - L_end) / L_end  # stretching past the end
                # a band may not reach this length anywhere inside any motion's range
                over = np.max([np.max(v, axis=0) for v in inside.values()], axis=0) / L_end - 1.0
                valid = (rate > 1e-4) & (over <= 1e-3)
                if not valid.any():
                    continue  # nothing stretches for this motion alone (it is held by muscles or bone)
                k = int(np.argmax(np.where(valid, rate, -np.inf)))
                tag = "pos" if sgn > 0 else "neg"
                end_b = B_all[k]
                more = 0.0
                if whole_range:  # the longest it gets in any motion, looked at every half degree
                    more = max(max(lengths(d, x)[k] for x in np.arange(d.min_deg, d.max_deg, 0.5)) / L_end[k] - 1.0
                               for d in spec.dofs)  # fmt: skip
                    more = max(more, 0.0)
                mine.append(
                    Ligament(
                        name=f"{name[:-2] if _side(name) else name}_{dof.name}_{tag}{_side(name)}",
                        joint_a=pname,
                        joint_b=name,
                        offset_a=tuple(float(x) for x in Rp.T @ (A_all[k] - P)),
                        offset_b=tuple(float(x) for x in Rj.T @ (end_b - J)),
                        via=[(name, tuple(float(x) for x in Rj.T @ (V[ia[k]] - J)))] if wraps[k] else [],
                        # (a hair past the end, so a range that ends at rest holds in round-off)
                        slack=float(L_end[k] * (1.0 + 1e-5 + more) / (1.0 + give)),
                        give=give,
                        kind="capsule" if wraps[k] or is_obl[k] else "cruciate",
                    )
                )
        if len(spec.dofs) == 1:  # a hinge: collateral bands on each side of its axis
            h = _unit(wax(spec.dofs[0]))
            for sgn, tag in ((1, "lateral"), (-1, "medial")):
                a = J - d_in * REACH[0] * rp + sgn * h * LIFT * rp
                b = J + d_out * REACH[1] * r + sgn * h * LIFT * r
                L = max(
                    np.linalg.norm((b - J) @ axis_angle(h, np.radians(x)).T + J - a)
                    for x in np.linspace(spec.dofs[0].min_deg, spec.dofs[0].max_deg, 9)
                )
                mine.append(
                    Ligament(
                        name=f"{name[:-2] if _side(name) else name}_collateral_{tag}{_side(name)}",
                        joint_a=pname,
                        joint_b=name,
                        offset_a=tuple(float(x) for x in Rp.T @ (a - P)),
                        offset_b=tuple(float(x) for x in Rj.T @ (b - J)),
                        slack=float(L),  # taut only past the hinge's own range
                        give=give,
                        kind="collateral",
                    )
                )
        made[name] = mine
        out += mine
    # the right side mirrors the left
    for name in sk.joints:
        if _side(name) != ".R" or mirror_name(name) not in made:
            continue
        for li in made[mirror_name(name)]:
            out.append(
                Ligament(
                    name=mirror_name(li.name),
                    joint_a=mirror_name(li.joint_a) if _side(li.joint_a) else li.joint_a,
                    joint_b=name,
                    offset_a=_mirror_offset(li.offset_a),
                    offset_b=_mirror_offset(li.offset_b),
                    via=[(mirror_name(j) if _side(j) else j, _mirror_offset(o)) for j, o in li.via],
                    slack=li.slack,
                    give=li.give,
                    kind=li.kind,
                )
            )
    return out
