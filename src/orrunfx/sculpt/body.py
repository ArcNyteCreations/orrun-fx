# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpting a character's field body on its tissues (M3).

The body is ``orrunfx.character.core.body``'s field: bones, organs and muscles folded into an inner field, grown by fat into the
skin. A sculpt layer on a body names the tissue it lands on:

========  ============================================  ======================================================
tissue    what the stroke changes                       the frame the layer rides
========  ============================================  ======================================================
bone      bone shape under everything (jaw, brow)       each bone, rigidly; along the bone, scaled with its length
muscle    the muscle's shape                            each muscle's centre line: along it by arc length, across
                                                        it scaled by its radius, so a bulge moves and swells with
                                                        the muscle when the limb bends or the muscle flexes
fat       fat thickness                                 the bones, blended by nearness (as skinning would)
skin      the skin surface                              the bones, blended by nearness
detail    fine marks on the skin, on a fine grid        the bones, blended by nearness
========  ============================================  ======================================================

Bone and muscle layers change the inner field and the skin above it; fat, skin and detail only the skin. A layer is
kept at rest, in the frames the body had when the layer was made (``Frames``); posing, flexing and bone length changes
all map a point back to that rest through the frames, so layers stay attached. Strokes are recorded in that rest
space too, so replaying them never depends on the pose they were made in.

A layer can be a pose corrective: strokes sculpted with the body posed carry the driving joint's angle as their
``key``, and the layer blends its keyed grids by that joint's angle (0 at rest, smooth between keys, held past the
last), so a fix made at 120 degrees fades in without a pop.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .gens import BAND


TISSUES = ("bone", "muscle", "fat", "skin", "detail")
TISSUE_WORDS = {"bone": "Bone", "muscle": "Muscle", "fat": "Fat", "skin": "Skin", "detail": "Detail"}
INNER = ("bone", "muscle")  # tissues under the fat: they change the inner field too
CELLS = {"bone": 0.003, "muscle": 0.003, "fat": 0.003, "skin": 0.002, "detail": 0.0005}
SIGMA = 0.012  # metres: how softly neighbouring frames blend (distance between the nearest owner and the next)
MARGIN = 0.08  # metres around a layer's grid where frames are looked for
TOP = 4  # frames blended at a point


# -- the body at a pose ----------------------------------------------------------------------------------------------
def resized(ch, lengths: dict | None):
    """A copy of character ``ch`` whose bones are ``lengths[joint]`` times as long (a joint's bone runs to its
    children: they and everything under them move out along it)."""
    if not lengths:
        return ch
    from ..character.core.skeleton import Skeleton
    from ..character.core.skinning import world_transforms

    sk = ch.skeleton
    local = sk.rest_local().copy()
    for name, s in lengths.items():
        j = sk.index(name)
        s = float(s)
        for c, p in enumerate(sk.parents):
            if p == j:
                local[c][:3, 3] *= s
    out = copy.copy(ch)
    out.skeleton = Skeleton(list(sk.joints), list(sk.parents), world_transforms(sk, local), sk.collar)
    specs = []
    for spec in ch.joint_specs:
        s = float(lengths.get(spec.joint, 1.0))
        if s != 1.0 and (spec.bone_chains or spec.extra_segments):
            spec = copy.deepcopy(spec)
            j = sk.index(spec.joint)
            kids = [c for c, p in enumerate(sk.parents) if p == j]
            if kids:
                ax = local[kids[0]][:3, 3]
                ax = ax / max(np.linalg.norm(ax), 1e-12)

                def stretch(pts, ax=ax, s=s):
                    pts = np.asarray(pts, np.float64)
                    return pts + ((s - 1.0) * (pts @ ax))[..., None] * ax

                spec.bone_chains = [(stretch(p), r) for p, r in spec.bone_chains]
                spec.extra_segments = [(stretch(a), stretch(b)) for a, b in spec.extra_segments]
        specs.append(spec)
    out.joint_specs = specs
    return out


def pose_world(sk, pose: dict | None) -> np.ndarray:
    """World joint matrices for {joint: [x, y, z] degrees} (joint-local XYZ Euler, relative to the rest pose)."""
    from ..character.core.skinning import euler_xyz, rotate_about_joint, world_transforms

    rots = {j: euler_xyz(v) for j, v in (pose or {}).items() if j in sk.joints}
    return world_transforms(sk, rotate_about_joint(sk, rots))


def joint_angle(state: BodyState, joint: str) -> float:
    """How far a joint is turned from rest, in degrees (the angle of its joint-local rotation)."""
    v = (state.pose or {}).get(joint)
    if v is None:
        return 0.0
    from ..character.core.skinning import euler_xyz

    R = euler_xyz(v)
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class BodyState:
    """A character's field body with its bone lengths, pose and muscle activations applied."""

    def __init__(self, ch, lengths: dict | None = None, pose: dict | None = None, activations: dict | None = None):
        from ..character.core.body import BodyField

        self.template = ch
        self.lengths = dict(lengths or {})
        self.pose = {k: list(map(float, v)) for k, v in (pose or {}).items()}
        self.activations = dict(activations or {})
        self.ch = resized(ch, self.lengths)
        self.body = BodyField(self.ch)
        sk = self.ch.skeleton
        self.rest_world = sk.bind.copy()
        self.world = pose_world(sk, self.pose)
        self.posed = self.body.at_pose(self.world, self.activations)
        self.rest = self.posed if not self.pose and not self.activations else self.body.at_pose(self.rest_world)
        self.muscle_names = [m.name for m in self.ch.muscles]
        self.muscle_joint = {m.name: m.origin_joint for m in self.ch.muscles}
        f = self.body.field
        self._b_joint = [sk.joints[j] for j in f._b_j]

    # rows -----------------------------------------------------------------------------------------------------------
    def bone_rows(self, posed: bool = True):
        """(joint names, a, b, radius) of the bone rows."""
        ba, bb, r = self.body.field.bone_rows(self.world if posed else self.rest_world)
        return self._b_joint, ba, bb, r.max(1) if len(r) else np.zeros(0)

    def muscle_rows(self, posed: bool = True):
        """{muscle: (knots (T, 3), radii (T,))} at the pose (or at rest)."""
        pf = self.posed.inner if posed else self.rest.inner
        v = self.body.field._m_valid
        assert pf.knots is not None and pf.knot_radii is not None, "a body with muscles"
        out = {}
        for i, name in enumerate(self.muscle_names):
            n = int(v[i].sum()) + 1
            out[name] = (pf.knots[i, :n], pf.knot_radii[i, :n])
        return out

    def rotation(self, joint: str, posed: bool = True) -> np.ndarray:
        j = self.ch.skeleton.index(joint)
        return (self.world if posed else self.rest_world)[j][:3, :3]

    def key(self) -> str:
        import json

        return json.dumps({"ch": getattr(self.template, "name", ""), "l": self.lengths, "p": self.pose,
                           "a": self.activations}, sort_keys=True)  # fmt: skip


# -- frames ----------------------------------------------------------------------------------------------------------
def _seg_param(p: np.ndarray, a: np.ndarray, b: np.ndarray):
    """For points (N, 3) and segments (S, 3): parameter t (N, S) of the nearest point and the distance to it."""
    ab = b - a
    ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    t = np.clip(np.einsum("nij,ij->ni", p[:, None, :] - a[None], ab) / ll, 0.0, 1.0)
    c = a[None] + t[..., None] * ab[None]
    return t, np.linalg.norm(p[:, None, :] - c, axis=-1)


def _align(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotations (S, 3, 3) turning unit vectors u onto v by the shortest way."""
    w = np.cross(u, v)
    c = np.einsum("ij,ij->i", u, v)
    K = np.zeros((len(u), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -w[:, 2], w[:, 1], w[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -w[:, 0], -w[:, 1], w[:, 0]
    f = 1.0 / np.maximum(1.0 + c, 1e-9)
    return np.eye(3)[None] + K + np.einsum("sij,sjk->sik", K, K) * f[:, None, None]


@dataclass
class Frames:
    """A layer's rest frames: the bone rows and (for muscle layers) muscle centre lines the body had when the layer was
    made, inside the layer's reach. Plain data (``to_dict``), kept with the layer."""

    bones: list  # [joint, a0 (3), b0 (3), radius, R0 (9)]
    muscles: dict  # {muscle: {"knots": (T, 3), "radii": (T,), "joint": origin joint, "rot": R0 (9)}}

    @staticmethod
    def capture(state: BodyState, tissue: str, lo=None, hi=None) -> Frames:
        """The frames of ``state``'s rest pose (inside the box [lo, hi] plus a margin when given)."""
        names, a, b, r = state.bone_rows(posed=False)

        def inside(pa, pb, rad):
            if lo is None:
                return True
            m = MARGIN + rad
            return bool((np.minimum(pa, pb) <= np.asarray(hi) + m).all() and (np.maximum(pa, pb) >= np.asarray(lo) - m).all())

        bones = [[n, list(map(float, a[i])), list(map(float, b[i])), float(r[i]),
                  list(map(float, state.rotation(n, posed=False).ravel()))]
                 for i, n in enumerate(names) if inside(a[i], b[i], r[i])]  # fmt: skip
        muscles = {}
        if tissue == "muscle":
            for m, (k, rad) in state.muscle_rows(posed=False).items():
                if len(k) < 2 or not inside(k.min(0), k.max(0), float(rad.max())):
                    continue
                j = state.muscle_joint[m]
                muscles[m] = {"knots": k.tolist(), "radii": rad.tolist(), "joint": j,
                              "rot": list(map(float, state.rotation(j, posed=False).ravel()))}
        return Frames(bones, muscles)

    def to_dict(self) -> dict:
        r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
        return {"bones": [[n, r(a), r(b), round(rad, 6), r(R)] for n, a, b, rad, R in self.bones],
                "muscles": {m: {"knots": [r(k) for k in d["knots"]], "radii": r(d["radii"]), "joint": d["joint"],
                                "rot": r(d["rot"])} for m, d in self.muscles.items()}}  # fmt: skip

    @staticmethod
    def from_dict(d: dict) -> Frames:
        return Frames(list(d.get("bones") or []), dict(d.get("muscles") or {}))

    # the two ends of every frame: rest (as captured) and now (the state's pose) -------------------------------------
    def _bone_pairs(self, state: BodyState):
        names, a, b, r = state.bone_rows(posed=True)
        now = {}
        for i, n in enumerate(names):
            now.setdefault(n, []).append(i)
        used = {}
        rows = []
        for n, a0, b0, rad, R0 in self.bones:
            idx = now.get(n)
            if not idx:
                continue
            k = used.get(n, 0)
            used[n] = k + 1
            i = idx[min(k, len(idx) - 1)]
            rows.append((np.asarray(a0), np.asarray(b0), np.asarray(R0).reshape(3, 3), float(rad), a[i], b[i],
                         state.rotation(n), float(r[i])))
        return rows

    def _muscle_pairs(self, state: BodyState):
        now = state.muscle_rows(posed=True)
        out = []
        for m, d in self.muscles.items():
            if m not in now:
                continue
            k, rad = now[m]
            k0, r0 = np.asarray(d["knots"], np.float64), np.asarray(d["radii"], np.float64)
            n = min(len(k0), len(k))
            if n < 2:
                continue
            Rrel = state.rotation(d["joint"]) @ np.asarray(d["rot"]).reshape(3, 3).T
            out.append((k0[:n], r0[:n], k[:n], rad[:n], Rrel))
        return out

    def map(self, state: BodyState, p: np.ndarray, to_rest: bool = True) -> np.ndarray:
        """Points posed -> rest (``to_rest``) or rest -> posed, blended over the nearest frames."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        cands, dists = [], []
        for a0, b0, R0, r0, a, b, R, r in self._bone_pairs(state):
            src = (a, b, R, r) if to_rest else (a0, b0, R0, r0)
            dst = (a0, b0, R0, r0) if to_rest else (a, b, R, r)
            sa, sb, sR, sr = src
            da, db, dR, _ = dst
            t, d = _seg_param(p, sa[None], sb[None])
            L, L0 = np.linalg.norm(sb - sa), np.linalg.norm(db - da)
            loc = (p - sa) @ sR  # into the joint frame
            e = sR.T @ (sb - sa) / max(L, 1e-12)
            loc = loc + ((L0 / max(L, 1e-12) - 1.0) * (loc @ e))[:, None] * e
            cands.append(da + loc @ dR.T)
            dists.append(d[:, 0] - sr)
        for k0, r0, k, rad, Rrel in self._muscle_pairs(state):
            sk, sr, dk, dr = (k, rad, k0, r0) if to_rest else (k0, r0, k, rad)
            Rm = Rrel.T if to_rest else Rrel
            t, d = _seg_param(p, sk[:-1], sk[1:])
            surf = d - (sr[:-1][None] * (1 - t) + sr[1:][None] * t)
            i = np.argmin(surf, axis=1)
            ti = t[np.arange(len(p)), i]
            c = sk[i] + ti[:, None] * (sk[i + 1] - sk[i])
            c0 = dk[i] + ti[:, None] * (dk[i + 1] - dk[i])
            ts = sk[1:] - sk[:-1]
            ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-12)
            td = dk[1:] - dk[:-1]
            td /= np.maximum(np.linalg.norm(td, axis=1, keepdims=True), 1e-12)
            Q = np.einsum("sij,jk->sik", _align(ts @ Rm.T, td), Rm)  # source tangent -> dest tangent, with twist
            v = np.einsum("nij,nj->ni", Q[i], p - c)
            rs = sr[i] * (1 - ti) + sr[i + 1] * ti
            rd = dr[i] * (1 - ti) + dr[i + 1] * ti
            tan = td[i]
            ax = (v * tan).sum(1)[:, None] * tan
            cands.append(c0 + ax + (v - ax) * (rd / np.maximum(rs, 1e-9))[:, None])
            dists.append(surf[np.arange(len(p)), i])
        if not cands:
            return p.copy()
        C = np.stack(cands, 1)  # (N, F, 3)
        Dd = np.stack(dists, 1)
        k = min(TOP, Dd.shape[1])
        near = np.argpartition(Dd, k - 1, axis=1)[:, :k]
        dn = np.take_along_axis(Dd, near, 1)
        w = np.exp(-(dn - dn.min(1, keepdims=True)) / SIGMA)
        w /= w.sum(1, keepdims=True)
        return np.einsum("nk,nkd->nd", w, np.take_along_axis(C, near[..., None], 1))

    def identity(self, state: BodyState) -> bool:
        """True when the body is as it was when the frames were captured (no map needed; frames are saved to 1 µm)."""
        if state.pose or state.activations:
            return False
        for a0, b0, _R0, _r0, a, b, _R, _r in self._bone_pairs(state):
            if np.abs(a - a0).max() > 2e-6 or np.abs(b - b0).max() > 2e-6:
                return False
        return all(np.abs(k - k0).max() <= 2e-6 for k0, _r0, k, _r, _R in self._muscle_pairs(state))


# -- tissue gates ----------------------------------------------------------------------------------------------------
def tissue_gate(state: BodyState, tissue: str, bone: str | None = None, posed: bool = False):
    """A function of points -> 0..1: where a stroke on ``tissue`` may act. Muscle strokes act where the nearest
    tissue under the skin is muscle, bone strokes where it is bone; ``bone`` (a joint) limits a stroke to that bone's
    reach (mask by bone influence)."""
    if tissue in ("fat", "skin", "detail") and not bone:
        return None
    pf = state.posed.inner if posed else state.rest.inner

    def gate(p):
        p = np.asarray(p, np.float64).reshape(-1, 3)
        lo, hi = p.min(0) - MARGIN, p.max(0) + MARGIN
        rmax = np.maximum(pf.ra, pf.rb)
        sel = np.nonzero(((np.minimum(pf.a, pf.b) - rmax[:, None]) <= hi).all(1)
                         & ((np.maximum(pf.a, pf.b) + rmax[:, None]) >= lo).all(1))[0]  # fmt: skip
        if not len(sel):
            return np.zeros(len(p))
        from ..character.core.muscles import round_cone_rows

        d = round_cone_rows(p, pf.a[sel], pf.b[sel], pf.ra[sel], pf.rb[sel])
        own = np.asarray([pf.owner[i] for i in sel], object)[np.argmin(d, axis=1)]
        ok = np.ones(len(p), bool)
        if tissue == "muscle":
            ok = np.array([not (o.startswith("bone:") or o.startswith("organ:")) for o in own])
        elif tissue == "bone":
            ok = np.array([o.startswith("bone:") for o in own])
        if bone:
            ok &= np.array([o == f"bone:{bone}" or state.muscle_joint.get(o) == bone for o in own])
        return ok.astype(np.float64)

    return gate


# -- correctives -----------------------------------------------------------------------------------------------------
def key_weights(keys: list[float], angle: float) -> list[float]:
    """Weights of a corrective's keyed grids at a joint angle: 0 at rest, 1 at a key, smooth (smoothstep) between
    neighbouring keys, the last key held past it."""
    ks = sorted(float(k) for k in keys)
    out = {k: 0.0 for k in ks}
    xs = [0.0] + ks
    a = abs(float(angle))
    if not ks:
        return []
    if a >= xs[-1]:
        out[ks[-1]] = 1.0
    else:
        for i in range(len(xs) - 1):
            if xs[i] <= a <= xs[i + 1]:
                t = (a - xs[i]) / max(xs[i + 1] - xs[i], 1e-9)
                t = t * t * (3 - 2 * t)
                if i > 0:
                    out[xs[i]] = 1.0 - t
                out[xs[i + 1]] = t
                break
    return [out[float(k)] for k in keys]


# -- a body with sculpt layers ---------------------------------------------------------------------------------------
@dataclass
class BodyLayer:
    """A cooked sculpt layer on a body: its keyed grids (key None = not a corrective), frames, weight."""

    name: str
    tissue: str
    grids: dict  # {key: gens.Correction}
    frames: Frames
    opacity: float = 1.0
    driver: str = ""  # the joint whose angle drives a corrective
    support: float = float("inf")  # how far from the surface under it the layer can change anything (m)

    def weight_of(self, state: BodyState) -> dict:
        keys = [k for k in self.grids if k is not None]
        out = {k: self.opacity for k in self.grids if k is None}
        if keys:
            ang = joint_angle(state, self.driver) if self.driver else 0.0
            for k, w in zip(keys, key_weights(keys, ang), strict=True):
                out[k] = self.opacity * w
        return out

    def bounds(self):
        bs = [g.bounds() for g in self.grids.values() if g.bounds() is not None]
        if not bs:
            return None
        return np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)

    def tall(self) -> bool:
        """Whether strokes built past the band, so the layer matters to points beyond its own bricks."""
        return any(g.tall() is not None for g in self.grids.values())

    def sample(self, state: BodyState, p: np.ndarray, child: np.ndarray | None = None) -> np.ndarray:
        """This layer's correction at posed points; ``child``: the distance under the layer there."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.zeros(len(p))
        ws = {k: w for k, w in self.weight_of(state).items() if w != 0}
        b = self.bounds()
        if not ws or b is None:
            return out
        q = p if self.frames.identity(state) else None
        lo, hi = b
        if child is not None and self.tall():
            sel = np.arange(len(p))
            qs = p if q is not None else self.frames.map(state, p, to_rest=True)
        elif q is None:
            # only points whose rest image can land in the grid: cull by the posed frames' box around it
            pb = self.frames.map(state, np.array([[lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]],
                                                  [lo[0], hi[1], lo[2]], [hi[0], lo[1], hi[2]],
                                                  [lo[0], lo[1], hi[2]], [hi[0], hi[1], lo[2]],
                                                  [lo[0], hi[1], hi[2]], [hi[0], lo[1], lo[2]]]), to_rest=False)
            reach = float(np.linalg.norm(hi - lo)) * 0.5 + MARGIN
            ctr = pb.mean(0)
            sel = np.nonzero(np.linalg.norm(p - ctr, axis=1) <= reach + np.linalg.norm(pb - ctr, axis=1).max())[0]
            if not len(sel):
                return out
            qs = self.frames.map(state, p[sel], to_rest=True)
        else:
            sel = np.nonzero(((p >= lo - 1e-9) & (p <= hi + 1e-9)).all(1))[0]
            qs = p[sel]
        for k, w in ws.items():
            g = self.grids[k]
            if child is None or q is not None:
                out[sel] += w * g.sample(qs, None if child is None else child[sel])
                continue
            # The layer measured its distances on the body as it was. On a body that has moved, what the strokes added is
            # what counts, or a flexed muscle under them would go back to its old shape. Only past the band, where a page
            # can't tell how far the old surface is, does the layer's own distance take over.
            add, c = g.sample(qs), child[sel]
            if g.tall() is not None:
                t = np.clip(2.0 * np.abs(c) / (BAND * g.cell) - 1.0, 0.0, 1.0)
                add = add + t * (g.sample(qs, c) - add)
            out[sel] += w * add
        return out


class SculptedBody:
    """A posed body with sculpt layers: the distance to its skin and to its inner tissues."""

    def __init__(self, state: BodyState, layers: Sequence[BodyLayer] = ()):
        self.state = state
        self.layers = list(layers)

    def with_layer(self, layer: BodyLayer) -> SculptedBody:
        return SculptedBody(self.state, self.layers + [layer])

    def sdf(self, p: np.ndarray, upto: int | None = None) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        d = np.array(self.state.posed.sdf(p), np.float64)
        for ly in self.layers[:upto]:
            # a layer's strokes touched the surface only within their reach: farther points skip the frame mapping
            near = np.nonzero(np.abs(d) < 2.0 * ly.support)[0]  # twice: a pose stretches and folds the frames
            if len(near) == len(d) or ly.tall():
                d = d + ly.sample(self.state, p, d)
            elif len(near):
                d[near] += ly.sample(self.state, p[near], d[near])
        return d

    def inner_sdf(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        d = self.state.posed.inner_sdf(p)
        for ly in self.layers:
            if ly.tissue in INNER:
                d = d + ly.sample(self.state, p, d)
        return d

    def bounds(self):
        lo, hi = self.state.posed.bounds()
        reach = sum(max((g.reach() for g in ly.grids.values()), default=0.0) * max(ly.opacity, 0) for ly in self.layers)
        return lo - reach, hi + reach

    def lipschitz(self) -> float:
        s = 0.0
        for ly in self.layers:
            s += max((g.slope() for g in ly.grids.values()), default=0.0) * abs(ly.opacity)
        return 1.0 + s

    def key(self) -> str:
        return self.state.key() + "|" + "|".join(
            f"{ly.name}:{ly.tissue}:{ly.opacity}:{ly.driver}:" + ",".join(f"{k}={g.digest()}" for k, g in ly.grids.items())
            for ly in self.layers)  # fmt: skip
