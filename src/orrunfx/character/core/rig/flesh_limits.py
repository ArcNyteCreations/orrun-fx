# SPDX-License-Identifier: GPL-3.0-or-later
"""The fourth stop of a joint (anatomical rig A2b part 2): flesh meets flesh.

A forearm folds onto the biceps, a thigh onto the belly, a calf onto the hamstrings. How far it
gets depends on the build: fat squashes a long way, muscle little. So the same skeleton stops
sooner when it is heavy or very muscular, and a thin one goes on until a ligament or bone
stops it, all from the character's own fat layer, muscle sizes and organs, with no per-body
tables.

The flesh is a cloud of spheres, each fixed to one body segment (its *home*: the joint whose
bone it sits on at rest):

- **muscle knots**: points along each muscle's path (posed with the path), radius from its
  drawn shape at rest, fattening as the belly shortens (volume kept), plus the fat over it;
- **organs**: their points, fixed in their joint, plus the fat over them;
- **bones**: points along each bone, plus the fat over it (a creature with few muscles).

For every moving joint, the spheres beyond it are paired with the spheres before it that
could meet them (clear of each other at rest, and at about the same distance from the joint,
so turning it can bring them together). A pair's value is its overlap divided by how much the
two can squash: ``SQUASH_FAT`` of their fat and ``SQUASH_MUSCLE`` of their muscle. The joint's
column is the worst pair; 1 is the limit, named ``soft_tissue:<joint>``.
"""

from __future__ import annotations

import numpy as np

from ..muscles import MuscleField, bone_segments, path_points, resample_path, shaped_radii

SQUASH_FAT = 0.5  # fat squashes to half its thickness before it stops a joint
SQUASH_MUSCLE = 0.12  # relaxed muscle gives a little
KNOTS = np.linspace(0.12, 0.88, 7)  # along each muscle
BONE_AT = (0.25, 0.5, 0.75)  # along each bone
CLEAR = 0.002  # metres: spheres closer than this at rest are neighbours, not a stop
MEET = 0.08  # metres: pairs that come this near in the joint's range can meet in some build
NEAR = 0.03  # metres beyond its own radius: a crossing muscle's knots this near the joint are left out
SURFACE = 0.01  # metres: flesh this close to a segment's outermost reach is on its outside
PER_SPHERE = 12  # candidates kept per sphere beyond the joint
CHUNK = 64  # poses per batch (each holds every pair)
CAL_STEPS = 37  # samples across each range when calibrating (a pair can pass by mid-range)


def _nearest_bone(X: np.ndarray, segs) -> np.ndarray:
    """The joint of the bone whose surface is nearest each point of ``X`` (n, 3)."""
    J = np.array([s[1] for s in segs], np.int64)
    A = np.array([s[2] for s in segs], np.float64)
    AB = np.array([s[3] for s in segs], np.float64) - A
    RA = np.array([s[4] for s in segs], np.float64)
    RB = np.array([s[5] for s in segs], np.float64)
    out = np.empty(len(X), np.int64)
    for s0 in range(0, len(X), 256):
        x = X[s0 : s0 + 256, None]  # (n, 1, 3)
        t = np.clip(((x - A) * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(x - (A + t[..., None] * AB), axis=-1) - (RA + t * (RB - RA))
        out[s0 : s0 + 256] = J[np.argmin(d, axis=1)]
    return out


def _sizes(ch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(radius, fat, muscle) of every sphere, in the order ``SoftTissue`` lists them: organ
    points, bone points, muscle knots."""
    fl = ch.fat_layer

    def fat(owner):
        return fl.thickness(owner) if fl is not None else 0.0

    rr, rf, rm = [], [], []
    for o in getattr(ch, "organs", []):
        f = fat(f"organ:{o.name}")
        for r in np.asarray(o.radii, np.float64).reshape(-1):
            rr.append(float(r) + f)
            rf.append(f)
            rm.append(float(r))
    for owner, _j, _a, _b, ra, rb in bone_segments(ch):
        f = fat(owner)
        for t in BONE_AT:
            rr.append(ra + t * (rb - ra) + f)
            rf.append(f)
            rm.append(0.0)
    if ch.muscles:
        field = MuscleField(ch, include_bones=False)
        for m in ch.muscles:
            r = shaped_radii(m, field.rest_length[m.name], field.rest_volume[m.name], t=KNOTS)
            f = fat(m.name)
            rr += list(r + f)
            rf += [f] * len(r)
            rm += list(r)
    return np.array(rr), np.array(rf), np.array(rm)


SLICES = 5
OUTER = 0.5  # spheres at least this much on the outside are where a fold meets
_ANGLES = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)


def _outside(X: np.ndarray, core: np.ndarray, home: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per sphere, 0 (buried) .. 1 (on the outside of its body segment): in how many of 12
    directions around the segment's long axis it reaches within ``SURFACE`` of the segment's
    outermost flesh (support functions, so a femur inside a thigh is buried, a bone with
    nothing on it is not, and the flesh at a segment's ends is judged sideways). Also the way
    its outside faces (unit, world, at rest), zero where it faces every way (a bare bone)."""
    out = np.zeros(len(X))
    normal = np.zeros((len(X), 3))
    for h in np.unique(home):
        idx = np.nonzero(home == h)[0]
        P = X[idx]
        axis = np.array([0.0, 0.0, 1.0])
        if len(idx) >= 3:
            w, V = np.linalg.eigh(np.cov((P - P.mean(0)).T))
            axis = V[:, -1]
        u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        D = np.cos(_ANGLES)[:, None] * u + np.sin(_ANGLES)[:, None] * v  # (12, 3)
        ext = P @ D.T + core[idx, None]
        # in slices along the segment (a thigh is thinner at the knee than mid-way)
        t = P @ axis
        sl = np.clip(((t - t.min()) / max(np.ptp(t), 1e-9) * SLICES).astype(int), 0, SLICES - 1)
        top = np.full((SLICES, len(D)), -np.inf)
        np.maximum.at(top, sl, ext)
        tops = ext >= top[sl] - SURFACE
        share = tops.mean(1)
        out[idx] = np.minimum(3.0 * share, 1.0)  # a sphere on one side tops about a third of them
        n = tops.astype(np.float64) @ D
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        normal[idx] = np.where(ln > 0.3 * np.maximum(tops.sum(1, keepdims=True), 1), n / np.maximum(ln, 1e-12), 0.0)
    return out, normal


def _swept(lim, j: int, rest: np.ndarray, home: np.ndarray, A: np.ndarray):
    """Positions of spheres ``A`` (carried rigidly by their home joints) at the poses that turn
    joint ``j`` to its range ends, alone and with its main child at either end."""
    ks = np.nonzero(lim._dof_joint == j)[0]
    child = [k for k in range(lim.D) if lim.sk.parents[int(lim._dof_joint[k])] == j][:1]
    rows = []
    for k in ks:
        for a in (lim.range_lo[k], 0.5 * (lim.range_lo[k] + lim.range_hi[k]), lim.range_hi[k]):
            for cv in [None] + [lim.range_lo[c] for c in child] + [lim.range_hi[c] for c in child]:
                q = np.zeros(lim.D)
                q[k] = a
                if cv is not None:
                    q[child[0]] = cv
                rows.append(q)
    if not rows:
        return
    R, t = lim._world(np.array(rows))
    R0, t0 = lim._world(np.zeros((1, lim.D)))
    h = home[A]
    local = np.einsum("sba,sb->sa", R0[0, h], rest[A] - t0[0, h])
    for n in range(len(rows)):
        yield np.einsum("sab,sb->sa", R[n, h], local) + t[n, h]


class SoftTissue:
    """Soft-tissue columns for a :class:`~orrunfx.character.core.rig.limits.JointLimits`."""

    def __init__(self, lim, ch, reference=None, squash_fat: float = SQUASH_FAT, squash_muscle: float = SQUASH_MUSCLE):
        """``reference``: the same character at an average build (default: ``ch`` with its body
        build undone, see ``rig.body_build``). It reaches every template range: only flesh that
        the build adds over it can stop a joint sooner."""
        sk = ch.skeleton
        self.lim = lim
        bind = sk.bind
        inv = np.linalg.inv(bind)
        fat_layer = ch.fat_layer
        fat = (lambda owner: fat_layer.thickness(owner)) if fat_layer is not None else (lambda owner: 0.0)
        segs = bone_segments(ch)
        # ---- spheres: rigid (organs, bones) and muscle knots
        rj, rp, rr, rf, rm, rhome, rstruct = [], [], [], [], [], [], []
        for o in getattr(ch, "organs", []):
            j = sk.index(o.joint)
            pts = np.asarray(o.points, np.float64).reshape(-1, 3)
            rad = np.asarray(o.radii, np.float64).reshape(-1)
            f = fat(f"organ:{o.name}")
            for x, r in zip(pts, rad, strict=True):
                rj.append(j)
                rp.append(x)
                rr.append(float(r) + f)
                rf.append(f)
                rm.append(float(r))  # organs squash like muscle (viscera are not fat)
                rhome.append(j)
                rstruct.append(f"organ:{o.name}")
        n_organ = len(rj)
        for owner, j, a, b, ra, rb in segs:
            f = fat(owner)
            for t in BONE_AT:
                x = a + t * (b - a)
                rj.append(j)
                rp.append((inv[j] @ np.r_[x, 1.0])[:3])
                rr.append(ra + t * (rb - ra) + f)
                rf.append(f)
                rm.append(0.0)
                rhome.append(j)
                rstruct.append(owner)
        n_rigid = len(rj)
        field = MuscleField(ch, include_bones=False) if ch.muscles else None
        mk_home, mk_r, mk_f, mk_m, mk_struct, mk_muscle, mk_t = [], [], [], [], [], [], []
        mk_chain = []
        mus = list(ch.muscles)
        for i, m in enumerate(mus):
            L0 = field.rest_length[m.name]
            r = shaped_radii(m, L0, field.rest_volume[m.name], t=KNOTS)
            P = resample_path(path_points(sk, m, bind), KNOTS)
            f = fat(m.name)
            homes = _nearest_bone(P, segs) if segs else [sk.index(m.insertion_joint)] * len(P)
            for k, _x in enumerate(P):
                mk_home.append(int(homes[k]))
                mk_r.append(float(r[k]) + f)
                mk_f.append(f)
                mk_m.append(float(r[k]))
                mk_struct.append(m.name)
                mk_muscle.append(i)
                mk_t.append(k)
                mk_chain.append({sk.index(x) for x in [m.origin_joint, *[v[0] for v in m.via], m.insertion_joint]})
        home = np.array(rhome + mk_home, np.int64)
        radius = np.array(rr + mk_r)
        fat_t = np.array(rf + mk_f)
        musc = np.array(rm + mk_m)
        struct = rstruct + mk_struct
        S = len(home)
        if reference is None:
            from .body_build import neutral

            reference = neutral(ch)
        ref_radius, ref_fat, ref_musc = _sizes(reference)
        if len(ref_radius) != S:
            raise ValueError("the reference character must have the same organs, bones and muscles")
        # rest positions
        rest = np.zeros((S, 3))
        for s in range(n_rigid):
            rest[s] = (bind[rj[s]] @ np.r_[rp[s], 1.0])[:3]
        for s in range(n_rigid, S):
            m = mus[mk_muscle[s - n_rigid]]
            rest[s] = resample_path(path_points(sk, m, bind), KNOTS[mk_t[s - n_rigid] : mk_t[s - n_rigid] + 1])[0]
        # fat is under the skin: only a structure on the outside carries it where flesh meets
        # flesh (a femur deep in the thigh does not). Share of a structure's outside that no
        # other structure covers, on the average body
        out, normal = _outside(rest, ref_radius - ref_fat, home)
        out[:n_organ] = 0.0  # viscera sit inside the trunk wall
        # where two outsides meet, the flesh a build adds squashes between them; side by side on
        # one skin it does not (it is one layer): it counts as far as each faces the other
        normal = np.einsum("sba,sb->sa", bind[home, :3, :3], normal)  # in its home's frame
        radius = radius - fat_t * (1.0 - out)
        ref_radius = ref_radius - ref_fat * (1.0 - out)
        fat_t = fat_t * out
        # ---- pairs per moving joint
        pos = bind[:, :3, 3]
        kids: dict[int, list[int]] = {}
        for c, p in enumerate(sk.parents):
            kids.setdefault(int(p), []).append(c)

        def subtree(j):
            out, stack = set(), [j]
            while stack:
                x = stack.pop()
                out.add(x)
                stack += kids.get(x, [])
            return out

        base = [x.split("__s")[0] for x in struct]  # a muscle split in strips is one sheet
        sid = {s: i for i, s in enumerate(dict.fromkeys(base))}
        sidx = np.array([sid[s] for s in base])
        cols_a, cols_b, cols_c = [], [], []
        self.names, self.spans = [], []
        moving = sorted({int(j) for j in lim._dof_joint if sk.parents[int(j)] >= 0})
        self._cal_joints, self._cal_near = [], []
        for j in moving:
            # the segments that meet when the joint turns: the one beyond it (and the next ones
            # out) against the one before it and the one before that (a thigh against the belly)
            p = int(sk.parents[j])
            pp = int(sk.parents[p]) if p >= 0 else -1
            beyond = {j, *kids.get(j, [])}
            before = {x for x in (p, pp) if x >= 0}
            # flesh at the joint turns with it (condyles, a muscle crossing it): only flesh well
            # away from the joint meets across it
            keep = np.linalg.norm(rest - pos[j], axis=1) >= ref_radius + NEAR
            keep &= out >= OUTER  # folds meet skin to skin: deep layers follow the outer ones
            sub_keep = np.isin(home, list(beyond)) & keep
            out_keep = np.isin(home, list(before)) & keep
            A, B = np.nonzero(sub_keep)[0], np.nonzero(out_keep)[0]
            if not len(A) or not len(B):
                continue
            d = np.linalg.norm(rest[A][:, None] - rest[B][None], axis=2)
            rsum = ref_radius[A][:, None] + ref_radius[B][None]  # the same pairs for every build
            ok = d - rsum > CLEAR
            ok &= sidx[A][:, None] != sidx[B][None]
            # how near each pair comes while the joint turns through its range (with its main
            # child at either end): a forearm meets the biceps only near full flexion
            dmin = d.copy()
            for X in _swept(lim, j, rest, home, A):
                np.minimum(dmin, np.linalg.norm(X[:, None] - rest[B][None], axis=2), out=dmin)
            ok &= dmin - rsum < MEET
            # each sphere beyond the joint meets the nearest flesh before it first: keep its few
            # nearest candidates (a spine has hundreds of spheres on either side)
            gap = np.where(ok, dmin - rsum, np.inf)
            if gap.shape[1] > PER_SPHERE:
                nth = np.partition(gap, PER_SPHERE - 1, axis=1)[:, PER_SPHERE - 1 : PER_SPHERE]
                ok &= gap <= nth
            ia, ib = np.nonzero(ok)
            if not len(ia):
                continue
            cols_a.append(A[ia])
            cols_b.append(B[ib])
            cols_c.append(np.full(len(ia), len(self.names)))
            self.names.append(f"soft_tissue:{sk.joints[j]}")
            self._cal_joints.append(j)
            # joints whose turning moves the pair: the chain between the homes, and every joint a
            # muscle knot's path hangs on
            span: set[int] = set()
            homes_a = set(home[A[ia]].tolist())
            homes_b = set(home[B[ib]].tolist())
            for ha in homes_a:
                for hb in homes_b:
                    span |= lim._span(ha, hb)
            for s in np.r_[A[ia], B[ib]]:
                if s >= n_rigid:
                    m = mus[mk_muscle[s - n_rigid]]
                    chain = [m.origin_joint, *[v[0] for v in m.via], m.insertion_joint]
                    idx = [sk.index(x) for x in chain]
                    for x in idx:
                        span |= lim._span(x, int(home[s]))
            span &= set(int(x) for x in lim._dof_joint)
            span.add(j)
            self.spans.append(span)
            self._cal_near.append(sorted(span | beyond | before))
        self.C = len(self.names)
        self.pa = np.concatenate(cols_a) if cols_a else np.zeros(0, np.int64)
        self.pb = np.concatenate(cols_b) if cols_b else np.zeros(0, np.int64)
        self.pc = np.concatenate(cols_c) if cols_c else np.zeros(0, np.int64)
        self.starts = np.r_[0, np.nonzero(np.diff(self.pc))[0] + 1] if len(self.pc) else np.zeros(0, np.int64)
        self._pfat = fat_t[self.pa] + fat_t[self.pb]
        self._pmus = musc[self.pa] + musc[self.pb]
        allow = squash_fat * self._pfat + squash_muscle * self._pmus
        self.allow = np.maximum(allow, 1e-4)
        # only the spheres some pair uses
        used = np.unique(np.r_[self.pa, self.pb])
        remap = -np.ones(S, np.int64)
        remap[used] = np.arange(len(used))
        self.pa, self.pb = remap[self.pa], remap[self.pb]
        self.radius = radius[used]
        self.musc = musc[used]
        self.ref_radius = ref_radius[used]
        self.ref_musc = ref_musc[used]
        self.normal = normal[used]
        rigid = used[used < n_rigid]
        self.rigid_slot = remap[rigid]
        self.rigid_j = np.array([rj[s] for s in rigid], np.int64)
        self.rigid_p = np.array([rp[s] for s in rigid]).reshape(-1, 3)
        knots = used[used >= n_rigid] - n_rigid
        self.knot_slot = remap[knots + n_rigid]
        used_m = sorted({mk_muscle[k] for k in knots})
        mi = {m: i for i, m in enumerate(used_m)}
        self.knot_m = np.array([mi[mk_muscle[k]] for k in knots], np.int64)
        self.knot_t = np.array([mk_t[k] for k in knots], np.int64)
        self.n_used = len(used)
        self.used_struct = [struct[u] for u in used]
        self.used_home = home[used]
        # muscle paths of the muscles in use
        K = max((len(mus[i].via) + 2 for i in used_m), default=2)
        self.m_j = np.zeros((len(used_m), K), np.int64)
        self.m_off = np.zeros((len(used_m), K, 3))
        self.m_L0 = np.zeros(len(used_m))
        self.m_tf = np.zeros(len(used_m))
        for r, i in enumerate(used_m):
            m = mus[i]
            chain = [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)]
            for k in range(K):
                jn, o = chain[min(k, len(chain) - 1)]
                self.m_j[r, k] = sk.index(jn)
                self.m_off[r, k] = o
            self.m_L0[r] = field.rest_length[m.name]
            self.m_tf[r] = m.tendon_fraction
        self._calibrate(lim)
        # flesh this body already presses together standing at rest is its own shape there
        self._extra = self.radius - self.ref_radius
        rest_pen = self._pen(np.zeros((1, lim.D)), self.radius, self.musc, extra=self._extra)[0]
        self.offset = np.maximum(self.offset, rest_pen)

    def values(self, Q: np.ndarray, cols=None) -> np.ndarray:
        """(N, C), or (N, len(cols)): worst pair overlap, past what the average build already
        has there, over what the pair can squash, per joint."""
        N = len(Q)
        if cols is not None:
            cols = np.asarray(cols, np.int64)
            sel = np.nonzero(np.isin(self.pc, cols))[0]
            out = np.full((N, self.C), -np.inf)
            pc = self.pc[sel]
            starts = np.r_[0, np.nonzero(np.diff(pc))[0] + 1] if len(sel) else np.zeros(0, np.int64)
            present = pc[starts] if len(sel) else np.zeros(0, np.int64)
            for s0 in range(0, N, CHUNK):
                if not len(sel):
                    break
                pen = self._pen(Q[s0 : s0 + CHUNK], self.radius, self.musc, sel, extra=self._extra)
                v = (pen - self.offset[sel]) / self.allow[sel]
                out[s0 : s0 + len(pen), present] = np.maximum.reduceat(v, starts, axis=1)
            return out[:, cols]
        out = np.zeros((N, self.C))
        if not self.C:
            return out
        for s0 in range(0, N, CHUNK):
            pen = self._pen(Q[s0 : s0 + CHUNK], self.radius, self.musc, extra=self._extra)
            v = (pen - self.offset) / self.allow
            out[s0 : s0 + len(pen)] = np.maximum.reduceat(v, self.starts, axis=1)  # pairs come in column order
        return out

    def _calibrate(self, lim):
        """Per pair, the overlap the reference build reaches inside the template ranges: each
        degree of freedom that moves the column's pairs swept alone, and the joint's own with its
        main child at either end."""
        sk = lim.sk
        rows, owner = [], []
        for c, (j, near) in enumerate(zip(self._cal_joints, self._cal_near, strict=True)):
            kids = [k for k in range(lim.D) if sk.parents[int(lim._dof_joint[k])] == j]
            child = kids[:1]
            # every single motion of the joints that move the pairs, and the joint's own motions
            # with its main child at either end
            for k in np.nonzero(np.isin(lim._dof_joint, near))[0]:
                for a in np.linspace(lim.range_lo[k], lim.range_hi[k], CAL_STEPS):
                    q = np.zeros(lim.D)
                    q[k] = a
                    rows.append(q)
                    owner.append(c)
            for k in np.nonzero(lim._dof_joint == j)[0]:
                for a in np.linspace(lim.range_lo[k], lim.range_hi[k], CAL_STEPS):
                    for cv in [None] + [v for ck in child for v in np.linspace(lim.range_lo[ck], lim.range_hi[ck], 5)]:
                        q = np.zeros(lim.D)
                        q[k] = a
                        if cv is not None:
                            q[child[0]] = cv
                        rows.append(q)
                        owner.append(c)
        self.offset = np.zeros(len(self.pa))
        if not rows:
            return
        Q, owner = np.array(rows), np.array(owner)
        for c in range(self.C):
            sel = np.nonzero(self.pc == c)[0]
            pen = self._pen(Q[owner == c], self.ref_radius, self.ref_musc, sel)
            self.offset[sel] = np.maximum(pen.max(0), 0.0)

    def _pen(self, q: np.ndarray, radius: np.ndarray, musc: np.ndarray, pairs=None, extra=None) -> np.ndarray:
        """(n, pairs) overlap of each pair's spheres, metres (negative: apart)."""
        pa, pb = (self.pa, self.pb) if pairs is None else (self.pa[pairs], self.pb[pairs])
        rs, rj, rp = self.rigid_slot, self.rigid_j, self.rigid_p
        ks, km, kt = self.knot_slot, self.knot_m, self.knot_t
        if pairs is not None:  # only the spheres these pairs use
            need = np.zeros(self.n_used, bool)
            need[pa] = need[pb] = True
            r_ = need[rs]
            k_ = need[ks]
            rs, rj, rp = rs[r_], rj[r_], rp[r_]
            ks, km, kt = ks[k_], km[k_], kt[k_]
        if True:
            R, t = self.lim._world(q)
            n = len(q)
            X = np.zeros((n, self.n_used, 3))
            rad = np.broadcast_to(radius, (n, self.n_used)).copy()
            if len(rs):
                X[:, rs] = np.einsum("nsab,sb->nsa", R[:, rj], rp) + t[:, rj]
            if len(ks):
                P = np.einsum("nmkab,mkb->nmka", R[:, self.m_j], self.m_off) + t[:, self.m_j]  # (n, M, K, 3)
                seg = np.linalg.norm(np.diff(P, axis=2), axis=3)  # (n, M, K-1)
                cum = np.concatenate([np.zeros(seg.shape[:2] + (1,)), np.cumsum(seg, 2)], 2)  # (n, M, K)
                L = cum[..., -1]
                target = KNOTS[kt][None] * L[:, km]  # (n, k)
                cm = cum[:, km]  # (n, k, K)
                idx = np.clip((cm[..., 1:] < target[..., None]).sum(-1), 0, cm.shape[-1] - 2)
                c0 = np.take_along_axis(cm, idx[..., None], -1)[..., 0]
                c1 = np.take_along_axis(cm, idx[..., None] + 1, -1)[..., 0]
                f = np.clip((target - c0) / np.maximum(c1 - c0, 1e-12), 0.0, 1.0)
                Pm = P[:, km]  # (n, k, K, 3)
                p0 = np.take_along_axis(Pm, idx[..., None, None].repeat(3, -1), 2)[:, :, 0]
                p1 = np.take_along_axis(Pm, (idx + 1)[..., None, None].repeat(3, -1), 2)[:, :, 0]
                X[:, ks] = p0 + f[..., None] * (p1 - p0)
                # a shorter belly is a thicker one (volume kept)
                L0, tf = self.m_L0[km], self.m_tf[km]
                belly = np.maximum(L[:, km] - tf * L0, 1e-6)
                grow = np.clip(np.sqrt((1 - tf) * L0 / belly), 0.6, 1.6)
                m = musc[ks]
                rad[:, ks] = rad[:, ks] + m * (grow - 1.0)
            u = X[:, pb] - X[:, pa]
            d = np.linalg.norm(u, axis=2)
            pen = rad[:, pa] + rad[:, pb] - d
            if extra is not None:  # flesh the build adds (or takes) counts where the outsides face
                u = u / np.maximum(d, 1e-12)[..., None]
                ha, hb = self.used_home[pa], self.used_home[pb]
                na = np.einsum("nsab,sb->nsa", R[:, ha], self.normal[pa])
                nb = np.einsum("nsab,sb->nsa", R[:, hb], self.normal[pb])
                fa = np.where(np.abs(self.normal[pa]).sum(1) > 0, np.clip((na * u).sum(2), 0.0, 1.0), 1.0)
                fb = np.where(np.abs(self.normal[pb]).sum(1) > 0, np.clip(-(nb * u).sum(2), 0.0, 1.0), 1.0)
                # face to face: layers stacked the same way (an oblique on an oblique) do not fold
                fab = np.minimum(fa, fb)
                pen = pen - (extra[pa] + extra[pb]) * (1.0 - fab)
            return pen
