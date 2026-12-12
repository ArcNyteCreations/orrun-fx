# SPDX-License-Identifier: GPL-3.0-or-later
"""Grow muscles for any skeleton: an agonist and an antagonist for every degree of freedom.

For each joint that moves, and each of its degrees of freedom, two muscles are grown: one
that shortens when the angle grows and one that shortens when it falls. Each runs from one of
the parent's bones to the moving bone. Two shapes are tried in every direction around the
axis: a muscle over a via point beside the joint, fixed in the moving bone's frame (a tendon
over a condyle or a kneecap: leverage from the via), and a straight muscle to a point down the
moving bone (leverage grows as the joint bends, like a biceps).

A muscle's length is ``|origin - lever(theta)| + const`` where the lever point (via or
insertion) turns with the joint, so its moment arm over the whole range is analytic. Of all
candidates whose moment arm keeps its sign with at least ``MIN_ARM`` of leverage, and whose
fibres stay within reach at the range ends, the one with the most leverage (up to
``ARM_ENOUGH``, then the most room) is kept if its belly clears every bone and every muscle
grown so far. When nothing fits, thinner muscles are tried, then a superficial layer lifted over
the deep one. The anatomy validator then measures the result like hand-made anatomy.

Centre joints (a spine) get left and right copies of each muscle; a ``.R`` joint gets the
mirror image of its ``.L`` muscles, so both sides match exactly. A muscle's ``group`` names its
action (``bend_pos``): the mirror copy of a centre muscle that bends one way bends the other, so its
group says so while its name stays the mirror of its partner's (``spine01_bend_pos.R``).
"""

from __future__ import annotations

import numpy as np

from ..anatomy import Muscle
from ..skeleton import mirror_name
from ..skinning import axis_angle

TENDON_FRACTION = 0.1
ORIGINS_AT = (0.35, 0.12, 0.0)  # along a parent bone, from its start
INSERT_AT = 0.3  # along the moving bone, from the joint (muscles over a via)
INSERT_STRAIGHT = (0.12, 0.2, 0.3, 0.5)  # straight muscles: how far down the moving bone they insert
TWISTS = (0.0, 0.9, -0.9, 1.6, -1.6)  # origin turned around its bone from the lever's side, radians
DIRECTIONS = 24
MIN_ARM = 0.004  # metres of leverage the muscle must keep through the range
ARM_ENOUGH = 0.012
ANCHOR = 0.024  # metres off the bone surface an attachment may sit (the validator allows 3 cm)
FIBRES = (0.55, 1.65)  # belly length ratio at the range ends (the validator allows 0.45-1.8)
LAYERS = [(0.0, 1.0), (0.0, 0.65), (1.6, 0.8), (1.6, 0.5), (3.0, 0.5), (4.0, 0.35)]  # (lift in radii, size)
BELLY_T = np.linspace(0.3, 0.7, 7)  # where the validator samples a belly
CLEARANCE = 0.0015  # metres a belly's axis may dip into bone (the validator allows 2 mm)
BATCH = 48
MIN_SIZE = 0.004  # metres: thinner bellies slip between the skin mesher's samples
MIDLINE = 0.2  # |side component| below which a centre joint's muscle lies on the midline


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.maximum(n, 1e-12), v)


def _side(name: str) -> str:
    return name[-2:] if name.endswith((".L", ".R")) else ""


def _base(name: str) -> str:
    return name[:-2] if _side(name) else name


def _basis(a):
    t = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _unit(np.cross(a, t))
    return u, np.cross(a, u)


def _rotations(a: np.ndarray, angles: np.ndarray) -> np.ndarray:
    return np.stack([axis_angle(a, t) for t in angles])


def _resample3(path: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points at arc-length fractions ``t`` along (N, 3, 3) three-point paths."""
    s1 = np.linalg.norm(path[:, 1] - path[:, 0], axis=1)
    s2 = np.linalg.norm(path[:, 2] - path[:, 1], axis=1)
    L = np.maximum(s1 + s2, 1e-12)
    at = t[None] * L[:, None]  # (N, T)
    first = at <= s1[:, None]
    f1 = at / np.maximum(s1, 1e-12)[:, None]
    f2 = (at - s1[:, None]) / np.maximum(s2, 1e-12)[:, None]
    p1 = path[:, 0, None] + f1[..., None] * (path[:, 1] - path[:, 0])[:, None]
    p2 = path[:, 1, None] + f2[..., None] * (path[:, 2] - path[:, 1])[:, None]
    return np.where(first[..., None], p1, p2)


def _seg_dist(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances (Q, S) from points to segments, and the fraction along each segment."""
    ab = b - a
    l2 = np.maximum((ab * ab).sum(1), 1e-12)
    t = np.clip(((q[:, None] - a[None]) * ab[None]).sum(2) / l2[None], 0.0, 1.0)
    c = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(q[:, None] - c, axis=2), t


PROFILE = np.array([0.4, 1.0, 0.45])  # radii at origin, belly, insertion (times the muscle's size)
TUBE_T = np.linspace(0, 1, 13)


class _Placed:
    """The muscles grown so far: their tubes (for new bellies) and their bellies (for new tubes)."""

    def __init__(self):
        self.a, self.b, self.ra, self.rb, self.owner, self.bellies = [], [], [], [], [], []
        self.n = 0
        self._arr = None

    def add(self, path: np.ndarray, size: float):
        tube = _resample3(path[None], TUBE_T)[0]
        r = np.interp(TUBE_T, [0, 0.5, 1], PROFILE) * size
        self.a.append(tube[:-1])
        self.b.append(tube[1:])
        self.ra.append(r[:-1])
        self.rb.append(r[1:])
        self.owner.append(np.full(len(TUBE_T) - 1, self.n))
        self.bellies.append(_resample3(path[None], BELLY_T)[0])
        self.n += 1
        self._arr = None

    def near(self, centre: np.ndarray, reach: float):
        """Arrays of the muscles that come within ``reach`` of ``centre`` (owners renumbered)."""
        if not self.n:
            return None
        if self._arr is None:
            self._arr = tuple(np.concatenate(x) for x in (self.a, self.b, self.ra, self.rb, self.owner)) + (
                np.stack(self.bellies),
            )
        a, b, ra, rb, owner, bell = self._arr
        d, _ = _seg_dist(centre[None], a, b)
        close = np.unique(owner[d[0] - np.maximum(ra, rb) < reach])
        if not len(close):
            return None
        keep = np.isin(owner, close)
        remap = np.full(self.n, -1)
        remap[close] = np.arange(len(close))
        return a[keep], b[keep], ra[keep], rb[keep], remap[owner[keep]], bell[close]


def _clear(paths, radius, bones, near, sided, mirrored):
    """Which candidate paths (N, 3, 3) fit: bellies outside bone and other muscles, on their side."""
    from ..muscles import round_cone_rows

    N = len(paths)
    belly = _resample3(paths, BELLY_T)  # (N, 7, 3)
    flat = belly.reshape(-1, 3)
    a, b, ra, rb = bones
    ok = ~(round_cone_rows(flat, a, b, ra, rb).min(1).reshape(N, -1) < -CLEARANCE).any(1)
    if sided:
        ok &= ~(belly[..., 0] < 0.6 * radius).any(1)  # a left muscle's axis stays out of its mirror image
    if near is None:
        return ok
    pa, pb, pra, prb, owner, pbell = near
    M = len(pbell)
    for q in [flat] + ([flat * [-1.0, 1.0, 1.0]] if mirrored else []):
        d, t = _seg_dist(q, pa, pb)
        inside = d < pra + t * (prb - pra) + 0.25 * radius  # (N*7, S)
        hit = inside.reshape(len(q), M, len(TUBE_T) - 1).any(2)  # segments come in muscle order
        ok &= ~(hit.reshape(N, -1, M).sum(1) >= 2).any(1)
    # the other way round: earlier bellies must not lie inside the new tube
    tube = _resample3(paths, TUBE_T)  # (N, 13, 3)
    prof = np.interp(TUBE_T, [0, 0.5, 1], PROFILE) * radius
    pts = pbell.reshape(-1, 3)
    for i in np.nonzero(ok)[0]:
        for path_pts in [tube[i]] + ([tube[i] * [-1.0, 1.0, 1.0]] if mirrored else []):
            d, t = _seg_dist(pts, path_pts[:-1], path_pts[1:])
            inside = (d < prof[:-1] + t * (prof[1:] - prof[:-1]) + 0.25 * radius).any(1)
            if (inside.reshape(M, -1).sum(1) >= 2).any():
                ok[i] = False
                break
    return ok


def _candidates(J, C, origins, a, lo, hi, r_c, rm, sign, taken, where, lift, others=()):
    """Candidate paths (origin, lever, insertion) with the leverage and fibre range, best first.

    ``where``: "left" (side component >= MIDLINE), "mid" (on the midline) or "any". ``others``:
    (axis, lo, hi) of the joint's other degrees of freedom; the fibres must reach their ends too.
    Returns (paths (N, 3, 3), sides (N, 3), via (N,), origin bone index (N,))."""
    empty = np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0, bool), np.zeros(0, int)
    d_c, Lc = _unit(C - J), float(np.linalg.norm(C - J))
    u, v = _basis(a)
    phis = 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
    E = np.cos(phis)[:, None] * u + np.sin(phis)[:, None] * v  # (D, 3)
    if where == "left":
        E = E[E[:, 0] >= MIDLINE]
    elif where == "mid":
        E = E[np.abs(E[:, 0]) < MIDLINE]
    if not len(E):
        return empty
    r_big = max([o[2] for o in origins] + [r_c])
    R0 = r_big * 1.25 + rm + lift  # a lifted muscle passes over the deeper ones at the joint
    i_off = min(r_c + 0.8 * rm + lift, r_c + ANCHOR)  # attachments stay on the bone (aponeuroses)
    u_i = _unit(E - (E @ d_c)[:, None] * d_c)
    lever, ins, const, dirs, isvia = [], [], [], [], []
    for f in INSERT_STRAIGHT:
        q = J + f * Lc * d_c + i_off * u_i
        lever.append(q)
        ins.append(q)
        const.append(np.zeros(len(E)))
        dirs.append(E)
        isvia.append(np.zeros(len(E), bool))
    ok_via = np.abs(E @ d_c) < 0.75
    V = J + R0 * E
    I0 = J + INSERT_AT * Lc * d_c + i_off * u_i
    lever.append(V[ok_via])
    ins.append(I0[ok_via])
    const.append(np.linalg.norm(I0 - V, axis=1)[ok_via])
    dirs.append(E[ok_via])
    isvia.append(np.ones(int(ok_via.sum()), bool))
    Q, Ins, K, Ed, IsV = (np.concatenate(x) for x in (lever, ins, const, dirs, isvia))
    # origins: on each parent bone, at two places along it, turned around it
    cols = [[] for _ in range(8)]
    for oi, (A, B, r_p, _owner) in enumerate(origins):
        d_p, Lp = _unit(B - A), float(np.linalg.norm(B - A))
        o_off = min(r_p + rm + lift, r_p + ANCHOR)
        for tw in TWISTS:
            eo = Ed @ axis_angle(d_p, tw).T
            u_o = _unit(eo - (eo @ d_p)[:, None] * d_p)
            for at in ORIGINS_AT:
                for c, x in zip(
                    cols,
                    (
                        A + at * Lp * d_p + o_off * u_o,
                        Q,
                        Ins,
                        K,
                        Ed,
                        IsV,
                        np.full(len(Q), abs(tw) + 0.004 * oi),
                        np.full(len(Q), oi),
                    ),
                    strict=True,
                ):
                    c.append(x)
    Org, Q, Ins, K, Ed, IsV, Tw, Oi = (np.concatenate(c) for c in cols)
    th = np.radians(np.unique(np.r_[np.linspace(lo, hi, 9), 0.0]))
    rest = int(np.argmin(np.abs(th)))
    Rq = np.einsum("tij,nj->nti", _rotations(a, th), Q - J)  # (N, T, 3)
    rel = J + Rq - Org[:, None]
    L = np.linalg.norm(rel, axis=2)
    dL = (rel * np.cross(a, Rq)).sum(2) / np.maximum(L, 1e-12)  # dL/dtheta: the lever turns about a
    arm = (-sign * dL).min(1)
    Ls = L + K[:, None]
    for ax, olo, ohi in others:  # the validator also bends the joint to every other dof's limits
        Ro = _rotations(np.asarray(ax, np.float64), np.radians([olo, ohi]))
        Lo = np.linalg.norm(J + np.einsum("tij,nj->nti", Ro, Q - J) - Org[:, None], axis=2) + K[:, None]
        Ls = np.concatenate([Ls, Lo], 1)
    L0 = Ls[:, rest]
    T = TENDON_FRACTION * L0
    belly = (Ls - T[:, None]) / np.maximum(L0 - T, 1e-9)[:, None]
    keep = (arm >= MIN_ARM) & (belly.min(1) >= FIBRES[0]) & (belly.max(1) <= FIBRES[1])
    if not keep.any():
        return empty
    Org, Q, Ins, Ed, IsV, Tw, Oi, arm = (x[keep] for x in (Org, Q, Ins, Ed, IsV, Tw, Oi, arm))
    crowd = (Ed @ np.array(taken).T).max(1) if taken else np.full(len(Ed), -1.0)
    # enough leverage is enough: past ARM_ENOUGH, spread the muscles around the joint
    score = np.minimum(arm, ARM_ENOUGH) - 0.01 * np.maximum(0.0, crowd - 0.5) - 0.001 * Tw
    order = np.argsort(-score, kind="stable")
    mid = np.where(IsV[:, None], Q, 0.5 * (Org + Ins))  # a straight muscle's middle point is on its line
    return np.stack([Org, mid, Ins], 1)[order], Ed[order], IsV[order], Oi[order].astype(int)


def grow_muscles(plan) -> list[Muscle]:
    """Muscles for every degree of freedom of a built plan's character (see the module doc)."""
    from ..muscles import bone_segments

    ch = plan.character
    sk = ch.skeleton
    pos = sk.bind[:, :3, 3]
    specs = {s.joint: s for s in ch.joint_specs}
    girth = plan.girth
    segs = bone_segments(ch)
    bones_all = tuple(np.array([x[k] for x in segs]) for k in (2, 3, 4, 5))
    out: list[Muscle] = []
    made: dict[str, list[Muscle]] = {}
    placed = _Placed()
    for i, name in enumerate(sk.joints):
        spec = specs.get(name)
        p = sk.parents[i]
        if spec is None or not spec.dofs or p < 0 or name not in plan.main_child:
            continue
        if _side(name) == ".R" and mirror_name(name) in specs:
            continue  # mirrored below
        pname = sk.joints[p]
        if sk.parents[p] < 0 or specs[pname].bone_radius is None:
            continue  # the parent is a placement node with no bone to pull from
        J, P, C = pos[i], pos[p], pos[sk.index(plan.main_child[name])]
        r_p = float(specs[pname].bone_radius)
        r_c = float(spec.bone_radius or r_p)
        # origins: the parent's bone to this joint first, then its other bones (a ribcage, a pelvis)
        origins = [(P, J, r_p, p)]
        for c, pp in enumerate(sk.parents):
            if pp == p and c != i and np.linalg.norm(pos[c] - P) > 0.04 and not _crosses_mid(name, pos[c]):
                origins.append((P, pos[c], r_p, p))
        gp = sk.parents[p]
        if (
            gp >= 0
            and sk.parents[gp] >= 0
            and specs[sk.joints[gp]].bone_radius is not None
            and np.linalg.norm(P - pos[gp]) > 0.04
        ):
            # and the bone before the parent (a muscle that spans two joints, like a depressor of a girdle)
            origins.append((pos[gp], P, float(specs[sk.joints[gp]].bone_radius), gp))
        g = 0.5 * (girth.get(name, 0.03) + girth.get(pname, 0.03))
        rm = float(np.clip(0.55 * (g - min(r_p, r_c)) / max(1.0, 0.6 * len(spec.dofs)), 0.004, 0.035))
        reach = 1.2 * max(np.linalg.norm(J - P), np.linalg.norm(C - J)) + 0.1
        near_bones = _near_bones(bones_all, J, reach)
        centre = _side(name) == "" and abs(J[0]) < 1e-6
        taken: list[np.ndarray] = []
        mine: list[Muscle] = []
        for dof in spec.dofs:
            a = np.asarray(dof.axis, np.float64)
            for sign, tag in ((1, "pos"), (-1, "neg")):
                got = None
                near = placed.near(J, reach)
                # deep layer first, then thinner, then a superficial layer over the deep muscles
                for layer, scale in LAYERS:
                    size = max(rm * scale, MIN_SIZE)
                    for where in ("left", "mid") if centre else ("any",):
                        others = [(d.axis, d.min_deg, d.max_deg) for d in spec.dofs if d is not dof]
                        paths, sides, vias, obone = _candidates(
                            J,
                            C,
                            origins,
                            a,
                            dof.min_deg,
                            dof.max_deg,
                            r_c,
                            size,
                            sign,
                            taken,
                            where,
                            layer * max(rm, 0.008),
                            others,
                        )
                        sided = _side(name) == ".L" or where == "left"
                        for s in range(0, len(paths), BATCH):
                            mirrored = where == "left" or _side(name) == ".L"
                            ok = _clear(paths[s : s + BATCH], size, near_bones, near, sided, mirrored)
                            hit = np.nonzero(ok)[0]
                            if len(hit):
                                k = s + int(hit[0])
                                got = (paths[k], bool(vias[k]), sides[k], size, where == "left", origins[obone[k]][3])
                                break
                        if got is not None:
                            break
                    if got is not None:
                        break
                if got is None:
                    continue  # the validator will name the degree of freedom nobody turns
                path, via, e, size, paired, oj = got
                taken.append(e)
                Org, V, Ins = path
                m = Muscle(
                    f"{_base(name)}_{dof.name}_{tag}{'.L' if paired else _side(name)}",
                    sk.joints[oj],
                    name,
                    origin_offset=tuple((Org - pos[oj]).tolist()),
                    insertion_offset=tuple((Ins - J).tolist()),
                    profile="fusiform",
                    radii=PROFILE * size,
                    blend_radius=0.006,
                    group=f"{dof.name}_{tag}",
                    tendon_fraction=TENDON_FRACTION,
                    via=[(name, tuple((V - J).tolist()))] if via else [],
                )
                mine.append(m)
                placed.add(path, size)
                if paired:  # a centre joint's muscle off the midline comes with its mirror image
                    mm = _mirror(m)
                    # its action: the same for an axis that mirrors onto itself (flex), the other
                    # way for one that mirrors onto its opposite (bend, twist)
                    if np.dot(np.multiply(a, [1.0, -1.0, -1.0]), a) < 0:
                        mm.group = f"{dof.name}_{'neg' if sign > 0 else 'pos'}"
                    out.append(mm)
                    placed.add(path * [-1.0, 1.0, 1.0], size)
        made[name] = mine
        out += mine
    # right side: mirror images of the left
    for name in sk.joints:
        if _side(name) == ".R" and mirror_name(name) in made:
            out += [_mirror(m) for m in made[mirror_name(name)]]
    return out


def _near_bones(bones, centre, reach):
    a, b, ra, rb = bones
    d, _ = _seg_dist(centre[None], a, b)
    keep = d[0] - np.maximum(ra, rb) < reach
    return a[keep], b[keep], ra[keep], rb[keep]


def _crosses_mid(name: str, p) -> bool:
    """A left joint's muscles never start on a bone that runs to the right side."""
    return _side(name) == ".L" and p[0] < -1e-6


def _mirror(m: Muscle) -> Muscle:
    def mp(o):
        return (-o[0], o[1], o[2])

    return Muscle(
        mirror_name(m.name),
        mirror_name(m.origin_joint),
        mirror_name(m.insertion_joint),
        origin_offset=mp(m.origin_offset),
        insertion_offset=mp(m.insertion_offset),
        profile=m.profile,
        radii=m.radii.copy(),
        rest_volume=m.rest_volume,
        blend_radius=m.blend_radius,
        group=m.group,
        tendon_fraction=m.tendon_fraction,
        fibre_fraction=m.fibre_fraction,
        via=[(mirror_name(j), mp(o)) for j, o in m.via],
    )
