# SPDX-License-Identifier: GPL-3.0-or-later
"""Joint limits that come from anatomy (anatomical rig phase A2b).

A joint stops where its ligaments and capsule go taut, where the muscles on the far side
reach full stretch, and where bone meets bone. None of these is a per-axis box, so the
limits are coupled: a hip flexes further with the knee bent (the hamstrings go slack), and a
ball joint's reach is an irregular cone.

:class:`JointLimits` evaluates every structure for many poses at once (compiled core, ``PoseLimits``):

- **ligaments** (``Character.ligaments``): value = path length / (slack * (1 + give));
- **muscles**: value = belly (fibre) length ratio / ``FIBRE_MAX``; the tendon does not stretch,
  so a muscle with a long tendon limits sooner (the hamstrings);
- **bones**: samples along each moving bone that are clear of the parent's bones at rest may
  not sink into them by more than ``BONE_TOL`` (bone meets bone; the joint's own surfaces,
  touching at rest, glide on cartilage and are left out);
- **range box**: the joint specs' per-axis ranges, widened by ``box_pad`` degrees, as a coarse
  safety net only.

A value of 1 is the limit. ``allowed`` says whether a pose is inside every limit, ``margin``
how far each joint is from its nearest limit and which structure sets it, ``project`` the
nearest allowed pose (each violated structure shrinks the joints it spans toward rest
together), ``sweep`` the emergent range of one degree of freedom with the rest of the pose
held, and ``passive_torque`` the pull of stretched ligaments near a limit.

Poses are ``{joint: {dof: degrees}}`` (as ``muscles.pose_world``) or arrays (N, D) in the
order of ``JointLimits.dofs``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ....core import native
from ..muscles import bone_segments, round_cone_sdf
from .collar import arms, raised

FIBRE_MAX = 1.65  # belly length ratio at full stretch (automuscle grows muscles within 0.55-1.65)
BONE_TOL = 0.0005  # metres a bone may sit deeper in its neighbour than at rest
BONE_SAMPLES = (0.35, 0.65, 1.0)  # along a moving bone
MIDLINE = 0.005  # metres from the body's midline (x = 0)
ARTICULAR = 0.15  # bone within this share of a segment's length from its joint is joint surface
CHUNK = 4096
MEMO = 4  # single poses whose full limit values are kept (rest, the dragged pose and its last steps)


@dataclass
class _Paths:
    """Constraints that are a path through attachment points (ligaments, muscles)."""

    names: list[str]
    joints: np.ndarray  # (C, K) joint index per point (padding repeats the last)
    offsets: np.ndarray  # (C, K, 4) homogeneous offsets in the joint's bind frame
    npts: np.ndarray  # (C,)
    limit_len: np.ndarray  # (C,) length at value 1, metres (ligaments)
    tendon: np.ndarray  # (C,) inextensible length (muscles), metres
    belly0: np.ndarray  # (C,) rest belly length (muscles); 0 for ligaments
    stiffness: np.ndarray  # (C,) N/m
    slack: np.ndarray  # (C,) metres
    span: list[set[int]]  # joints whose rotation changes each path's length


def _rodrigues(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations about one unit axis by N angles (radians)."""
    a = np.asarray(axis, np.float64)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class JointLimits:
    def __init__(
        self,
        ch,
        ligaments: list | None = None,
        muscles: bool = True,
        bones: bool = True,
        box_pad: float = 10.0,
        fibre_max: float = FIBRE_MAX,
        soft_tissue: bool | None = None,
    ):
        """``soft_tissue``: the flesh-on-flesh stop
        (``rig.flesh_limits``); by default on for a character with a body build
        (``rig.body_build``) and off for an average body, which reaches every template range
        anyway (and costs a few milliseconds a pose on the CPU)."""
        self.ch = ch
        sk = ch.skeleton
        self.sk = sk
        self.J = len(sk.joints)
        self.parents = np.asarray(sk.parents)
        self.rest_local = sk.rest_local()
        self.bind = sk.bind
        self.fibre_max = float(fibre_max)
        # degrees of freedom
        self.dofs: list[tuple[str, str]] = []
        self._dof_joint, self._dof_axis, lo, hi = [], [], [], []
        for spec in ch.joint_specs:
            for d in spec.dofs:
                self.dofs.append((spec.joint, d.name))
                self._dof_joint.append(sk.index(spec.joint))
                self._dof_axis.append(np.asarray(d.axis, np.float64))
                lo.append(d.min_deg)
                hi.append(d.max_deg)
        self._dof_joint = np.array(self._dof_joint, np.int64)
        self.range_lo, self.range_hi = np.array(lo), np.array(hi)
        self.box_lo, self.box_hi = self.range_lo - box_pad, self.range_hi + box_pad
        self.D = len(self.dofs)
        self._index = {jd: i for i, jd in enumerate(self.dofs)}
        # ancestors, for which joints a path spans
        self._anc = [self._ancestors(j) for j in range(self.J)]
        ligs = list(ch.ligaments if ligaments is None else ligaments)
        self.ligaments = ligs
        self.lig = self._paths_from(
            [(f"ligament:{li.name}", [(li.joint_a, li.offset_a), *li.via, (li.joint_b, li.offset_b)]) for li in ligs]
        )
        if len(ligs):
            L0 = self._lengths(self.lig, np.zeros((1, self.D)))[0]
            slack = np.array([li.slack or L0[i] for i, li in enumerate(ligs)])
            self.lig.slack = slack
            self.lig.limit_len = slack * (1 + np.array([li.give for li in ligs]))
            self.lig.stiffness = np.array([li.stiffness for li in ligs])
        mus = list(ch.muscles if muscles else [])
        self.unfit_muscles: list[str] = []

        def paths(ms):
            return self._paths_from(
                [
                    (
                        f"muscle:{m.name}",
                        [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)],
                    )
                    for m in ms
                ]
            )

        self.mus = paths(mus)
        if mus:
            # a muscle that a single joint, turned alone within its template range, stretches past
            # full stretch even if all of it were fibre has a path that cuts through bone where
            # the real one wraps round it (or a girdle that should turn along): it cannot stop that
            # joint, so it is left out of the stop and named in ``unfit_muscles``
            L0 = self._lengths(self.mus, np.zeros((1, self.D)))[0]
            Lmax = self._lengths(self.mus, self._single_dof_poses()).max(0)
            fit = (Lmax - L0) / np.maximum(L0, 1e-9) <= self.fibre_max - 1.0 + 1e-9
            if not fit.all():
                self.unfit_muscles = [m.name for m, f in zip(mus, fit, strict=True) if not f]
                mus = [m for m, f in zip(mus, fit, strict=True) if f]
                self.mus = paths(mus)
        if mus:
            L0 = self._lengths(self.mus, np.zeros((1, self.D)))[0]
            ff = np.array([1.0 - m.tendon_fraction if m.fibre_fraction is None else m.fibre_fraction for m in mus])
            self.mus.tendon = (1 - ff) * L0  # tendon and aponeurosis do not stretch
            self.mus.belly0 = ff * L0
        self._bones = self._bone_pairs() if bones else []
        if self._bones:
            # samples touching the parent's bone at rest are the joint's own surfaces (cartilage
            # glides there); only bone that is clear at rest can meet bone
            pen0 = self._bone_pen(np.zeros((1, self.D)))[0]
            keep = pen0 < -BONE_TOL
            # nor bone at the joint itself (a humeral head in its socket, the condyles): it turns
            # about the joint centre on cartilage, and a rig's joint centre is never exactly the
            # one the bones were drawn around, so it would grind in from the first degrees
            from .autoligament import main_children

            mc = main_children(ch)
            pos = self.bind[:, :3, 3]
            near = []
            for j, _p, samples, radii, _rows in self._bones:
                c = mc.get(sk.joints[j])
                reach = np.linalg.norm(pos[sk.index(c)] - pos[j]) if c else 0.0
                x = np.einsum("ab,sb->sa", self.bind[j], samples)[:, :3]
                near.append(np.linalg.norm(x - pos[j], axis=1) - radii < ARTICULAR * reach)
            keep &= ~np.concatenate(near)
            at = 0
            clear = []
            for j, p, samples, radii, rows in self._bones:
                m = keep[at : at + len(samples)]
                at += len(samples)
                if m.any():
                    clear.append((j, p, samples[m], radii[m], rows))
            self._bones = clear
        self._core = None  # the compiled limits, made on first use
        self.soft = None
        if soft_tissue is None:
            from .body_build import build_of

            soft_tissue = build_of(ch) != (0.0, 0.0)
        if soft_tissue and (ch.muscles or getattr(ch, "organs", None)):
            from .flesh_limits import SoftTissue

            self.soft = SoftTissue(self, ch)
            if not self.soft.C:
                self.soft = None

    # ------------------------------------------------------------ setup helpers
    def _ancestors(self, j: int) -> list[int]:
        out = []
        while j >= 0:
            out.append(j)
            j = int(self.parents[j])
        return out

    def _span(self, a: int, b: int) -> set[int]:
        """Joints whose own rotation changes the distance between points on joints a and b."""
        aa, bb = self._anc[a], self._anc[b]
        common = next(x for x in aa if x in set(bb))
        return set(aa[: aa.index(common)]) | set(bb[: bb.index(common)])

    def _paths_from(self, items) -> _Paths:
        sk = self.sk
        K = max((len(p) for _, p in items), default=2)
        C = len(items)
        joints = np.zeros((C, K), np.int64)
        offs = np.ones((C, K, 4))
        npts = np.zeros(C, np.int64)
        span = []
        number = {j: i for i, j in enumerate(sk.joints)}
        spans: dict[tuple[int, int], set[int]] = {}  # many paths cross the same few joints
        for c, (_, pts) in enumerate(items):
            npts[c] = n = len(pts)
            idx = [number[j] for j, _ in pts]
            joints[c, :n], joints[c, n:] = idx, idx[-1]
            offs[c, :n, :3] = [o for _, o in pts]
            offs[c, n:, :3] = pts[-1][1]
            s: set[int] = set()
            for ab in set(zip(idx[:-1], idx[1:], strict=True)):
                if ab not in spans:
                    spans[ab] = self._span(*ab)
                s |= spans[ab]
            span.append(s)
        z = np.zeros(C)
        return _Paths([n for n, _ in items], joints, offs, npts, z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), span)

    def _single_dof_poses(self, steps: int = 9) -> np.ndarray:
        """Every degree of freedom turned alone across its template range."""
        rows = []
        for k in range(self.D):
            for a in np.linspace(self.range_lo[k], self.range_hi[k], steps):
                q = np.zeros(self.D)
                q[k] = a
                rows.append(q)
        return np.array(rows) if rows else np.zeros((1, self.D))

    def _bone_pairs(self):
        """(child joint, parent joint, child samples (S, 4) bind-frame homogeneous, radii (S,),
        parent rows [(a4, b4, ra, rb)]) for every moving joint whose parent has bones."""
        segs = bone_segments(self.ch)
        by_joint: dict[int, list] = {}
        for _, j, a, b, ra, rb in segs:
            by_joint.setdefault(j, []).append((a, b, ra, rb))
        out = []
        inv = np.linalg.inv(self.bind)
        moving = set(int(j) for j in self._dof_joint)
        for j in sorted(moving):
            p = int(self.parents[j])
            if p < 0 or j not in by_joint or p not in by_joint:
                continue
            # a trunk joint (both bones on the midline: spine, neck, head, jaw) bends through
            # discs the rig lumps into one joint, and its bone shapes (vertebrae, ribs) overlap
            # across them: its stops are its ligaments
            if abs(self.bind[j, 0, 3]) < MIDLINE and abs(self.bind[p, 0, 3]) < MIDLINE:
                continue
            samples, radii = [], []
            for a, b, ra, rb in by_joint[j]:
                for t in BONE_SAMPLES:
                    x = a + t * (b - a)
                    samples.append(inv[j] @ np.r_[x, 1.0])
                    radii.append(ra + t * (rb - ra))
            rows = [(inv[p] @ np.r_[a, 1.0], inv[p] @ np.r_[b, 1.0], ra, rb) for a, b, ra, rb in by_joint[p]]
            out.append((j, p, np.array(samples), np.array(radii), rows))
        return out

    # ------------------------------------------------------------ poses
    def vector(self, pose: dict | None) -> np.ndarray:
        q = np.zeros(self.D)
        for joint, dv in (pose or {}).items():
            for d, v in dv.items():
                q[self._index[(joint, d)]] = float(v)
        return q

    def as_pose(self, q: np.ndarray) -> dict:
        out: dict = {}
        for (joint, d), v in zip(self.dofs, np.asarray(q, np.float64), strict=True):
            if v != 0.0:
                out.setdefault(joint, {})[d] = float(v)
        return out

    def _Q(self, pose) -> tuple[np.ndarray, bool]:
        if isinstance(pose, dict) or pose is None:
            return self.vector(pose)[None], True
        q = np.asarray(pose, np.float64)
        return (q[None], True) if q.ndim == 1 else (q, False)

    def world(self, Q: np.ndarray, joints=None) -> tuple[np.ndarray, np.ndarray]:
        """Batched forward kinematics: rotations (N, J, 3, 3) and positions (N, J, 3), with the collarbones raised as
        the character is shown (``rig.collar``). With ``joints`` (indices) only those and their ancestors are
        filled in (the rest stay zero): an IK step needs just the chain from the root to its goals."""
        return self._world(Q, joints, True)

    def _world(self, Q: np.ndarray, joints=None, collar: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``world``; without ``collar`` as posed, which the limits are measured on."""
        N = len(Q)
        if joints is None:
            order, dofs = range(self.J), range(self.D)
        else:
            order, dofs = self._chain(joints)
        R_loc = np.broadcast_to(self.rest_local[:, :3, :3], (N, self.J, 3, 3)).copy()
        rad = np.radians(Q)
        for k in dofs:
            j = self._dof_joint[k]
            if np.any(rad[:, k]):
                R_loc[:, j] = R_loc[:, j] @ _rodrigues(self._dof_axis[k], rad[:, k])
        if collar:
            R_loc = raised(self.sk, R_loc)
        t_loc = self.rest_local[:, :3, 3]
        R = np.empty_like(R_loc) if joints is None else np.zeros_like(R_loc)
        t = np.empty((N, self.J, 3)) if joints is None else np.zeros((N, self.J, 3))
        for j in order:
            p = self.parents[j]
            if p < 0:
                R[:, j], t[:, j] = R_loc[:, j], t_loc[j]
            else:
                R[:, j] = R[:, p] @ R_loc[:, j]
                t[:, j] = t[:, p] + np.einsum("nab,b->na", R[:, p], t_loc[j])
        return R, t

    def _chain(self, joints) -> tuple[list[int], list[int]]:
        """The joints from the root down to ``joints`` (parents first) and their degrees of freedom."""
        key = frozenset(int(j) for j in joints)
        memo = self.__dict__.setdefault("_chains", {})
        out = memo.get(key)
        if out is None:
            need: set[int] = set()
            for j in key:
                while j >= 0 and j not in need:
                    need.add(j)
                    j = int(self.parents[j])
            for a in arms(self.sk):  # where a collarbone is depends on its arm
                if a.c in need:
                    need.add(a.u)
            order = sorted(need)  # parents come before children
            if len(memo) > 64:
                memo.clear()
            out = memo[key] = (order, [k for k in range(self.D) if int(self._dof_joint[k]) in need])
        return out

    def _lengths(self, P: _Paths, Q: np.ndarray, W=None) -> np.ndarray:
        if not len(P.names):
            return np.zeros((len(Q), 0))
        R, t = W if W is not None else self._world(Q)
        # offsets are in the joint's bind frame: world = W_j @ inv(bind_j) @ bind_j @ o = W_j @ o_local
        # where o_local = o (joint-local, like muscles). Positions per path point:
        pts = []
        for k in range(P.joints.shape[1]):
            j = P.joints[:, k]
            o = P.offsets[:, k, :3]
            pts.append(np.einsum("ncab,cb->nca", R[:, j], o) + t[:, j])
        pts = np.stack(pts, 2)  # (N, C, K, 3)
        return np.linalg.norm(np.diff(pts, axis=2), axis=3).sum(2)

    def _bone_pen(self, Q: np.ndarray, W=None) -> np.ndarray:
        """(N, pairs * samples) how deep each moving-bone sample sits in its parent's bones."""
        if not self._bones:
            return np.zeros((len(Q), 0))
        R, t = W if W is not None else self._world(Q)
        cols = []
        for j, p, samples, radii, rows in self._bones:
            # samples in the parent's frame: inv(W_p) W_j s
            Rj, tj, Rp, tp = R[:, j], t[:, j], R[:, p], t[:, p]
            x = np.einsum("nab,sb->nsa", Rj, samples[:, :3]) + tj[:, None]
            xp = np.einsum("nba,nsb->nsa", Rp, x - tp[:, None])  # parent-local
            flat = xp.reshape(-1, 3)
            d = np.full(len(flat), np.inf)
            for a, b, ra, rb in rows:
                d = np.minimum(d, round_cone_sdf(flat, a[:3], b[:3], ra, rb))
            cols.append(radii[None] - d.reshape(len(Q), -1))
        return np.concatenate(cols, 1)

    # ------------------------------------------------------------ evaluation
    @property
    def names(self) -> list[str]:
        return list(self._names())

    def _names(self) -> list[str]:
        """``names``, built once (the structures never change after construction). Not to be changed."""
        out = self.__dict__.get("_names_memo")
        if out is not None:
            return out
        out = list(self.lig.names) + list(self.mus.names)
        for j, p, samples, *_ in self._bones:
            out += [f"bone:{self.sk.joints[j]}/{self.sk.joints[p]}"] * len(samples)
        out += [f"range:{j}.{d}" for j, d in self.dofs]
        if self.soft is not None:
            out += list(self.soft.names)
        self.__dict__["_names_memo"] = out
        return out

    def spans(self) -> list[set[int]]:
        return [set(sp) for sp in self._spans()]

    def _spans(self) -> list[set[int]]:
        """``spans``, built once. Not to be changed."""
        out = self.__dict__.get("_spans_memo")
        if out is not None:
            return out
        out = list(self.lig.span) + list(self.mus.span)
        for j, _p, samples, *_ in self._bones:
            out += [{j}] * len(samples)
        out += [{int(j)} for j in self._dof_joint]
        if self.soft is not None:
            out += [set(sp) for sp in self.soft.spans]
        self.__dict__["_spans_memo"] = out
        return out

    def _joint_columns(self):
        """Every (column, joint) a structure spans, sorted by joint then column, and the joints in the order the
        per-column walk meets them (``margin``'s order). Built once."""
        out = self.__dict__.get("_jc_memo")
        if out is None:
            pairs = [(c, j) for c, sp in enumerate(self._spans()) for j in sp]
            pc = np.array([c for c, _ in pairs], np.int64)
            pj = np.array([j for _, j in pairs], np.int64)
            o = np.lexsort((pc, pj))
            pc, pj = pc[o], pj[o]
            order = list(dict.fromkeys(j for _, j in pairs))  # as the per-column loop met them
            out = self.__dict__["_jc_memo"] = (pc, pj, np.array(order, np.int64))
        return out

    def columns_of(self, joints) -> np.ndarray:
        """The columns whose structures span any of ``joints`` (indices): only these change when just those
        joints turn. Kept per joint set (an interactive drag asks for the same set every step)."""
        key = frozenset(int(j) for j in joints)
        memo = self.__dict__.setdefault("_cols_of", {})
        out = memo.get(key)
        if out is None:
            if len(memo) > 64:
                memo.clear()
            out = memo[key] = np.array([c for c, sp in enumerate(self._spans()) if not key.isdisjoint(sp)], np.int64)
        return out

    def values(self, pose, cols=None) -> np.ndarray:
        """(N, C) or (C,): 1 is the limit, above is past it. Columns follow ``names``; ``cols``
        picks some of them."""
        Q, single = self._Q(pose)
        C0 = len(self._names()) - (self.soft.C if self.soft is not None else 0)
        if cols is None and single:
            return self._pose_values(Q[0])
        if cols is None:
            base = self._hard(Q)
            v = base if self.soft is None else np.concatenate([base, self.soft.values(Q)], 1)
            return v[0] if single else v
        cols = np.asarray(cols, np.int64)
        hard, soft = cols[cols < C0], cols[cols >= C0] - C0
        v = np.zeros((len(Q), len(cols)))
        if len(hard):
            v[:, cols < C0] = self._hard(Q, hard)
        if len(soft):
            v[:, cols >= C0] = self.soft.values(Q, soft)
        return v[0] if single else v

    def _pose_values(self, q: np.ndarray) -> np.ndarray:
        """Every column for one pose, kept for the last ``MEMO`` poses. A pose near a kept one (a drag step, a
        key) recomputes only the columns whose structures span a joint that turned: the rest cannot change."""
        q = np.ascontiguousarray(q, np.float64)
        with self.__dict__.setdefault("_memo_lock", threading.RLock()):  # look up, compute and keep as one step
            return self._pose_values_locked(q).copy()

    def _pose_values_locked(self, q: np.ndarray) -> np.ndarray:
        key = q.tobytes()
        memo = self.__dict__.setdefault("_vmemo", [])
        for i, (k, _, v) in enumerate(memo):
            if k == key:
                memo.insert(0, memo.pop(i))
                return v
        near = min(memo, key=lambda m: int(np.count_nonzero(m[1] != q))) if memo else None
        C = len(self._names())
        v = None
        if near is not None:
            changed = np.flatnonzero(~(near[1] == q))  # NaN counts as turned
            cols = self.columns_of({int(j) for j in self._dof_joint[changed]})
            if len(cols) <= C // 2:
                v = near[2].copy()
                if len(cols):
                    v[cols] = self.values(q[None], cols)[0]
        if v is None:
            base = self._hard(q[None])
            v = (base if self.soft is None else np.concatenate([base, self.soft.values(q[None])], 1))[0]
        memo.insert(0, (key, q.copy(), v))
        del memo[MEMO:]
        return v

    def __getstate__(self):
        state = dict(self.__dict__)  # a lock cannot be copied; kept values and the compiled limits are rebuilt on demand
        state["_core"] = None
        state.pop("_memo_lock", None)
        state.pop("_vmemo", None)
        state.pop("_readers", None)
        state.pop("_forward_one", None)  # fullbody's kinematics: a closure
        return state

    def _hard(self, Q: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
        """``values`` without the soft tissue, from the compiled core."""
        if self._core is None:
            self._core = self._compiled()
        return self._core.values(np.ascontiguousarray(Q, np.float64), cols)

    def _compiled(self):
        lig, mus = self.lig, self.mus
        sets = [(lig, 1.0 / lig.limit_len, np.zeros(len(lig.names))), (mus, 1.0 / (np.maximum(mus.belly0, 1e-9) * self.fibre_max), mus.tendon)]
        joint, at, count = [], [], [0]
        for P, _, _ in sets:
            for c, n in enumerate(P.npts):
                joint.append(P.joints[c, :n])
                at.append(P.offsets[c, :n, :3])
                count.append(int(n))
        of, place, ends_a, ends_b, radii = [], [], [], [], []
        for j, p, samples, r, rows in self._bones:
            of += [(j, p, len(radii), len(radii) + len(rows))] * len(samples)
            place += [(*x[:3], q) for x, q in zip(samples, r, strict=True)]
            for a, b, ra, rb in rows:
                ends_a.append(a[:3])
                ends_b.append(b[:3])
                radii.append((ra, rb))

        def table(rows, width: int, kind: type = np.float64) -> np.ndarray:
            return np.array(rows, kind).reshape(-1, width)

        return native.core("PoseLimits").PoseLimits(
            self.parents.astype(np.int64), np.ascontiguousarray(self.rest_local[:, :3, :4], np.float64), self._dof_joint, table(self._dof_axis, 3),
            np.cumsum(count, dtype=np.int64), np.concatenate([*joint, np.zeros(0, np.int64)]).astype(np.int64), np.concatenate([*at, np.zeros((0, 3))]),
            np.concatenate([s for _, s, _ in sets]), np.concatenate([t for _, _, t in sets]), table(of, 4, np.int64), table(place, 4),
            table(ends_a, 3), table(ends_b, 3), table(radii, 2), BONE_TOL,
            np.stack([(self.box_hi + self.box_lo) / 2, np.maximum((self.box_hi - self.box_lo) / 2, 1e-9)], 1).reshape(-1, 2))  # fmt: skip

    def allowed(self, pose) -> np.ndarray | bool:
        v = self.values(pose)
        ok = (v <= 1.0 + 1e-6).all(-1)
        return bool(ok) if np.ndim(ok) == 0 else ok

    def margin(self, pose) -> dict:
        """How far a pose is from its limits: overall and per joint, each with the structure that
        is nearest (``ligament:...``, ``muscle:...``, ``bone:a/b``, ``range:joint.dof``).
        Margin is 1 - value: 0 at the limit, negative past it."""
        v = self.values(pose)
        if v.ndim != 1:
            raise ValueError("margin takes one pose")
        return self._margin_of(v)

    def margins(self, poses) -> list[dict]:
        """``margin`` of many poses (N, D), their limits checked in one batch."""
        V = self.values(np.asarray(poses, np.float64).reshape(-1, self.D))
        return [self._margin_of(v) for v in V]

    def _margin_of(self, v: np.ndarray) -> dict:
        names = self._names()
        k = int(np.argmax(v))
        # per joint the column with the least margin (the first such column on a tie), joints in the order
        # their first column comes
        pc, pj, order = self._joint_columns()
        m = 1 - v[pc]
        o = np.lexsort((pc, m, pj))
        first = o[np.r_[True, pj[o][1:] != pj[o][:-1]]] if len(o) else o
        best = {int(pj[i]): i for i in first}
        per: dict[str, tuple[float, str]] = {}
        for j in order:
            i = best[int(j)]
            per[self.sk.joints[int(j)]] = (float(m[i]), names[int(pc[i])])
        return {"margin": float(1 - v[k]), "cause": names[k], "joints": per}

    def project(self, pose, grid: int = 17, rounds: int = 2):
        """The nearest allowed pose, always allowed. Joints are settled from the root out: each
        joint is turned back toward rest (bisection on its own share) until every structure
        that it and the joints already settled span is within its limit. A structure its own
        joint cannot clear (a hamstring with the hip already far up) turns all the joints it
        spans back together. Whatever is still past a limit at the end (rare) goes back toward
        rest as a whole."""
        Q, single = self._Q(pose)
        Q = Q.copy()
        steps_plan = self._project_plan()
        tol = 1.0 + 1e-6
        v0 = self.values(Q)  # one look at everything; rows are looked at again only once changed
        if v0.ndim == 1:
            v0 = v0[None]
        changed = np.zeros((len(Q), self.J), bool)

        def shrink(rows, dof, cols):
            """Largest share in [0, 1] of the rows' ``dof`` angles that keeps ``cols`` within limits:
            a grid of shares per round, all rows and shares in one batch, then a finer grid."""
            base = Q[rows].copy()
            n = len(rows)
            lo, hi = np.zeros(n), np.ones(n)
            if n * grid > 4096:  # big batches: plain bisection, fewer poses per step
                for _ in range(12):
                    mid = (lo + hi) / 2
                    trial = base.copy()
                    trial[:, dof] = base[:, dof] * mid[:, None]
                    ok = (self.values(trial, cols) <= tol).all(1)
                    lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
            for _ in range(rounds if n * grid <= 4096 else 0):
                f = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, grid)[None]  # (n, G)
                trial = np.repeat(base[:, None], grid, 1)
                trial[:, :, dof] *= f[:, :, None]
                ok = (self.values(trial.reshape(n * grid, -1), cols) <= tol).all(1).reshape(n, grid)
                ok[:, 0] |= lo == 0.0  # rest is allowed
                best = grid - 1 - np.argmax(ok[:, ::-1], 1)  # the largest share that is allowed
                new_lo = f[np.arange(n), best]
                hi = np.where(best < grid - 1, f[np.arange(n), np.minimum(best + 1, grid - 1)], hi)
                lo = new_lo
            Q[rows[:, None], dof[None]] = base[:, dof] * lo[:, None]
            moved = lo < 1.0
            changed[np.ix_(rows[moved], np.unique(self._dof_joint[dof]))] = True

        for dof_j, cols, span, joint_dofs in steps_plan:
            stale = np.nonzero(changed[:, span].any(1))[0]
            bad = (v0[:, cols] > tol).any(1)
            if len(stale):
                bad[stale] = (self.values(Q[stale], cols) > tol).any(1)
            rows = np.nonzero(bad)[0]
            if not len(rows):
                continue
            shrink(rows, dof_j, cols)
            # what the joint alone could not clear: every joint the structure spans, together
            v = self.values(Q[rows], cols)
            for ci in np.unique(np.nonzero(v > tol)[1]):
                bad = rows[v[:, ci] > tol]
                if len(bad):
                    shrink(bad, joint_dofs[ci], cols)
                    v = self.values(Q[rows], cols)
        stale = np.nonzero(changed.any(1))[0]
        ok = (v0 <= tol).all(1)
        if len(stale):
            ok[stale] = np.atleast_1d(self.allowed(Q[stale]))
        rows = np.nonzero(~ok)[0]
        if len(rows):
            shrink(rows, np.arange(self.D), None)
        return self.as_pose(Q[0]) if single and isinstance(pose, dict) else (Q[0] if single else Q)

    def steer(self, pose):
        """(limits, pose) for a solver that looks for angles from ``pose`` (an array, one pose or many): the pose inside the
        limits. ``rig.freedom`` gives a character whose limits only warn another answer."""
        if np.all(self.allowed(pose)):
            return self, pose
        return self, np.asarray(self.project(pose), np.float64).reshape(np.shape(pose))

    def _project_plan(self):
        """Per moving joint, root out: its dofs, the columns it settles, the joints those span,
        and per column the dofs of every joint the column spans."""
        if getattr(self, "_plan", None) is None:
            spans = self.spans()
            settled: set[int] = set()
            plan = []
            for j in sorted({int(j) for j in self._dof_joint}):  # parents come before children
                settled.add(j)
                cols = np.array([c for c, sp in enumerate(spans) if j in sp and sp <= settled], np.int64)
                if not len(cols):
                    continue
                span = np.array(sorted(set().union(*(spans[c] for c in cols))), np.int64)
                joint_dofs = [np.nonzero(np.isin(self._dof_joint, list(spans[c])))[0] for c in cols]
                plan.append((np.nonzero(self._dof_joint == j)[0], cols, span, joint_dofs))
            self._plan = plan
        return self._plan

    def sweep(self, joint: str, dof: str, pose: dict | None = None, step: float = 0.5, reach: float = 200.0) -> dict:
        """The emergent range of one degree of freedom with the rest of ``pose`` held: the angles
        where the first structure reaches its limit each way, and which structure that is."""
        k = self._index[(joint, dof)]
        q0 = self.vector(pose)
        angles = np.arange(-reach, reach + step, step)
        Q = np.repeat(q0[None], len(angles), 0)
        Q[:, k] = angles
        v = self.values(Q)
        names = self.names
        ok = (v <= 1.0 + 1e-6).all(1)
        start = int(np.argmin(np.abs(angles - q0[k])))
        if not ok[start]:
            return {"min": None, "max": None, "min_cause": names[int(v[start].argmax())], "max_cause": None}
        hi = start
        while hi + 1 < len(angles) and ok[hi + 1]:
            hi += 1
        lo = start
        while lo - 1 >= 0 and ok[lo - 1]:
            lo -= 1
        cause = lambda i: names[int(v[i].argmax())] if 0 <= i < len(angles) else None  # noqa: E731
        return {
            "min": float(angles[lo]),
            "max": float(angles[hi]),
            "min_cause": cause(lo - 1),
            "max_cause": cause(hi + 1),
        }

    def reach_cone(
        self,
        joint: str,
        dofs: tuple[str, str] | None = None,
        pose: dict | None = None,
        rays: int = 72,
        step: float = 1.0,
        reach: float = 200.0,
        shrink: float = 0.0,
    ) -> dict:
        """The reach of a ball joint (a shoulder, a hip) as a cone: two of its degrees of freedom
        (default its first two, the swing) taken as a plane around the rest of ``pose``, and on
        each of ``rays`` directions in that plane how far the joint swings before the first
        structure reaches its limit, and which one. Between two rays the cone keeps the nearer
        reach of the two (and ``shrink`` degrees less), so it holds no pose that tears a band or
        drives bone into bone (``cone_holds`` tests a pose). The twist, if any, stays as posed."""
        spec_dofs = [d for (j, d) in self.dofs if j == joint]
        a, b = dofs if dofs is not None else tuple(spec_dofs[:2])
        ka, kb = self._index[(joint, a)], self._index[(joint, b)]
        q0 = self.vector(pose)
        az = np.linspace(0.0, 360.0, rays, endpoint=False)
        r = np.arange(step, reach + step, step)
        dirs = np.stack([np.cos(np.radians(az)), np.sin(np.radians(az))], 1)  # (rays, 2)
        Q = np.repeat(q0[None], rays * len(r), 0)
        Q[:, ka] += (dirs[:, None, 0] * r[None]).reshape(-1)
        Q[:, kb] += (dirs[:, None, 1] * r[None]).reshape(-1)
        v = self.values(Q).reshape(rays, len(r), -1)
        bad = (v > 1.0 + 1e-6).any(2)
        first = np.where(bad.any(1), bad.argmax(1), len(r))
        radius = np.where(first > 0, r[np.maximum(first - 1, 0)], 0.0)
        names = self._names()
        cause = [names[int(v[i, first[i]].argmax())] if first[i] < len(r) else None for i in range(rays)]
        return {
            "joint": joint,
            "dofs": (a, b),
            "centre": (float(q0[ka]), float(q0[kb])),
            "azimuth": az,
            "radius": radius,
            "cause": cause,
            "shrink": float(shrink),
        }

    @staticmethod
    def cone_holds(cone: dict, qa, qb) -> np.ndarray:
        """Whether angles (``qa``, ``qb``) of the cone's two degrees of freedom lie inside it:
        within the nearer reach of the two rays either side, less the cone's shrink."""
        da = np.asarray(qa, np.float64) - cone["centre"][0]
        db = np.asarray(qb, np.float64) - cone["centre"][1]
        rad = np.hypot(da, db)
        ang = np.degrees(np.arctan2(db, da)) % 360.0
        az, R = cone["azimuth"], cone["radius"]
        w = 360.0 / len(az)
        i0 = np.floor(ang / w).astype(np.int64) % len(az)
        i1 = (i0 + 1) % len(az)
        lim = np.minimum(R[i0], R[i1]) - cone["shrink"]
        return rad <= lim

    def passive_torque(self, pose, eps: float = 0.25) -> np.ndarray:
        """Torque (N m) each stretched ligament puts on every degree of freedom, (D,) or (N, D):
        the band pulls with ``stiffness * (length - slack) ** 2 / (limit - slack)`` past its slack
        (a stiffening spring that reaches ``stiffness * (limit - slack)`` at the limit), times its
        lever (d length / d angle). Signs oppose the motion that stretches it."""
        Q, single = self._Q(pose)
        if not len(self.lig.names):
            out = np.zeros_like(Q)
            return out[0] if single else out
        P = self.lig

        def force(q):
            L = self._lengths(P, q)
            x = np.maximum(L - P.slack, 0.0)
            return P.stiffness * x * x / np.maximum(P.limit_len - P.slack, 1e-6), L

        F, _ = force(Q)
        tau = np.zeros_like(Q)
        h = np.radians(eps)
        for k in range(self.D):
            dq = np.zeros(self.D)
            dq[k] = eps
            Lp = self._lengths(P, Q + dq)
            Lm = self._lengths(P, Q - dq)
            tau[:, k] = -(F * (Lp - Lm) / (2 * h)).sum(1)
        return tau[0] if single else tau
