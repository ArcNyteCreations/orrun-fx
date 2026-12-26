"""Muscle paths that wrap over the joints they cross.

An atlas muscle is a polyline through points that ride on bones. Turn the joint between two of
those points far enough and a straight piece cuts through the joint: the atlas brachialis read as an
elbow extensor past 60 degrees, the triceps lost its lever at deep flexion. Real muscles and tendons
slide over the joint's articular surfaces (trochlea, condyles, femoral head), which keeps their
lever arm nearly constant.

Only paths that need it change: ``cutting_paths`` sweeps each joint's first degree of freedom and
picks the (path, joint) pairs whose lever changes sign; a path drawn with its levers (automuscle's
condyle and kneecap vias) keeps its sign and is left as drawn. For those pairs:

- Via points on the parent's side beside the joint are dropped (``joint_vias``): the atlas drew them
  where the belly lay at rest, and pinned to one bone they made the path double back as the joint
  turned. Points on the moving bone beside the joint stay: they are levers (an olecranon).
- The piece across the joint gets a wrap cylinder on the joint's first degree of freedom: two
  tangent lines and an arc across the axis, climbing evenly along it (the obstacle-set idea of
  musculoskeletal models). Its radius is the joint's articular size (``articular_radii``: a bone
  radius there, at least ART_SHARE of the bone) capped by how far the piece passes at rest, so the
  rest length of what is kept is unchanged.
- The path remembers the side it passes the joint on (where the dropped vias were), turned by half
  the joint's angle, and goes the long way round once its line swings past the axis. Where that
  makes the length jump (the line slipping past the cylinder clear of it, as a twist can do),
  ``fit_sides`` lets the wrap take the short way instead.

A wrapped length is continuous where the line meets the cylinder, so lever arms from central
differences stay smooth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..muscles import bone_segments

ZONE = 3.0  # via points within this many articular radii of a crossed joint's axis are dropped
NEAR = 3.0  # a joint is wrapped when the path passes within NEAR x its articular radius at rest
MIN_RADIUS = 0.002  # metres; a path through the joint centre has no side and is left straight
ART_REACH = 0.02  # metres; bone rows this close to the joint centre set its articular radius
ART_DEFAULT = 0.01  # metres, when no bone row is near
ART_SHARE = 0.06  # an articular surface is at least this share of the longer bone beside it


@dataclass
class Wraps:
    """Wrap cylinders on path pieces. Each entry: path c, piece k (points k to k + 1), joint j and
    its parent p, radius r, the side the path passes at rest (hj in j's frame, hp in p's)."""

    c: np.ndarray
    k: np.ndarray
    j: np.ndarray
    p: np.ndarray
    r: np.ndarray
    hj: np.ndarray
    hp: np.ndarray
    aj: np.ndarray  # (W, 3) the cylinder's axis (the joint's first degree of freedom) in j's frame
    ap: np.ndarray  # (W, 3) the same axis in p's frame at rest
    names: list[str]  # "path@joint", for reports
    sided: np.ndarray  # (W,) bool: keeps its side (False where that made the length jump)
    dof: np.ndarray  # (W,) the joint's first degree of freedom (the cylinder's axis), index in Q

    def __len__(self) -> int:
        return len(self.c)


def articular_radii(lim, ch) -> np.ndarray:
    """(J,) articular size per joint: the largest bone radius of the joint's own or its parent's
    bone rows within ART_REACH of the joint centre, and at least ART_SHARE of the longer of the
    two bones (capsule bone rows are thin at the ends: a femoral condyle is far wider than the
    shaft that the rows follow)."""
    pos = lim.bind[:, :3, 3]
    out = np.full(lim.J, ART_DEFAULT)
    best = np.zeros(lim.J)
    by_joint: dict[int, list] = {}
    for _, j, a, b, ra, rb in bone_segments(ch):
        by_joint.setdefault(j, []).append((a, b, ra, rb))
    for j in range(lim.J):
        p = int(lim.parents[j])
        c = pos[j]
        for jj in (j, p):
            for a, b, ra, rb in by_joint.get(jj, []) if jj >= 0 else []:
                ab = b - a
                t = float(np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
                if np.linalg.norm(a + t * ab - c) < ART_REACH:
                    best[j] = max(best[j], ra + t * (rb - ra))
    out[best > 0] = best[best > 0]
    from .autoligament import main_children

    mc = main_children(ch)
    for j in range(lim.J):
        p = int(lim.parents[j])
        c = mc.get(lim.sk.joints[j])
        own = np.linalg.norm(pos[lim.sk.index(c)] - pos[j]) if c else 0.0
        up = np.linalg.norm(pos[j] - pos[p]) if p >= 0 else 0.0
        out[j] = max(out[j], ART_SHARE * max(own, up))
    return out


def _flat(x: np.ndarray, n: np.ndarray) -> np.ndarray:
    """x with its component along unit n removed."""
    return x - (x * n).sum(-1, keepdims=True) * n


def _closest(a: np.ndarray, b: np.ndarray, c: np.ndarray, clip: bool = True) -> np.ndarray:
    ab = b - a
    t = ((c - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)
    if clip:
        t = np.clip(t, 0.0, 1.0)
    return a + t[..., None] * ab


def _axes(lim) -> dict[int, np.ndarray]:
    """The first degree of freedom's axis of every turning joint, in its own frame."""
    return {j: a for j, (_, a) in _first_dofs(lim).items()}


def _first_dofs(lim) -> dict[int, tuple[int, np.ndarray]]:
    """Joint index to (index in Q, unit axis) of its first degree of freedom."""
    out: dict[int, tuple[int, np.ndarray]] = {}
    for k in range(lim.D):
        j = int(lim._dof_joint[k])
        if j not in out:
            a = np.asarray(lim._dof_axis[k], np.float64)
            out[j] = (k, a / np.linalg.norm(a))
    return out


def _turn(v: np.ndarray, a: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Vectors v turned about unit axes a by ang radians (Rodrigues), broadcast."""
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return v * c + np.cross(a, v) * s + a * (a * v).sum(-1, keepdims=True) * (1 - c)


def make_wraps(lim, P, ch=None, beside: dict | None = None) -> Wraps:
    """Wrap cylinders for paths ``P`` (a ``JointLimits._Paths``) over every turning joint they cross.
    ``beside`` maps (path, piece, joint) to rest world points the belly passed through beside the joint
    (dropped via points): they name the side the path wraps on."""
    ch = ch if ch is not None else lim.ch
    art = articular_radii(lim, ch)
    axes = _axes(lim)
    R0, t0 = lim.world(np.zeros((1, lim.D)))
    R0, t0 = R0[0], t0[0]
    rows: dict[tuple[int, int], tuple] = {}
    for c, name in enumerate(P.names):
        n = int(P.npts[c])
        js = [int(x) for x in P.joints[c, :n]]
        pts = np.einsum("kab,kb->ka", R0[js], P.offsets[c, :n, :3]) + t0[js]
        for j in sorted(P.span[c] & set(axes)):
            p = int(lim.parents[j])
            if p < 0:
                continue
            centre, ax = t0[j], R0[j] @ axes[j]
            best = None
            for k in range(n - 1):
                # the piece crosses j when exactly one of its ends rides on j's side
                below = [j in lim._anc[x] for x in (js[k], js[k + 1])]
                if below[0] == below[1]:
                    continue
                a, b = _flat(pts[k] - centre, ax), _flat(pts[k + 1] - centre, ax)
                d = float(np.linalg.norm(_closest(a, b, np.zeros(3))))
                if best is None or d < best[0]:
                    best = (d, k, a, b)
            if best is None:
                continue
            d, k, a, b = best
            if d > NEAR * art[j]:
                continue
            # how far the piece's line passes from the axis at rest: the radius never exceeds it,
            # so the rest length is the straight one
            q = _closest(a, b, np.zeros(3), clip=False)
            dl = float(np.linalg.norm(q))
            side = q / max(dl, 1e-12)
            if beside and (c, k, j) in beside:
                # the side the atlas drew the belly on beside the joint
                x = _flat(np.mean(beside[(c, k, j)], 0) - centre, ax)
                if np.linalg.norm(x) > 1e-9:
                    side = x / np.linalg.norm(x)
            ends = min(np.linalg.norm(a), np.linalg.norm(b))
            r = min(dl, art[j], 0.95 * ends)
            if r < MIN_RADIUS:
                continue
            key = (c, k)
            # one cylinder per piece: the joint it passes closest to (relative to its size)
            if key in rows and rows[key][0] <= d / art[j]:
                continue
            rows[key] = (
                d / art[j],
                c,
                k,
                j,
                p,
                r,
                R0[j].T @ side,
                R0[p].T @ side,
                axes[j],
                R0[p].T @ ax,
                f"{name}@{lim.sk.joints[j]}",
            )
    vals = list(rows.values())
    if not vals:
        z, v = np.zeros(0, np.int64), np.zeros((0, 3))
        return Wraps(z, z, z, z, np.zeros(0), v, v, v, v, [], np.zeros(0, bool), z)
    _, c, k, j, p, r, hj, hp, aj, ap, names = zip(*vals, strict=True)
    first = _first_dofs(lim)
    return Wraps(
        *(np.array(x) for x in (c, k, j, p, r, hj, hp, aj, ap)),
        list(names),
        np.ones(len(c), bool),
        np.array([first[x][0] for x in j]),
    )


def joint_vias(lim, P, ch=None, zone: float | None = None, only=None) -> dict[tuple[int, int], int]:
    """(path, point) to joint, for every via point on the parent's side within ``zone``
    articular radii (default ZONE) of the axis of a turning joint its path crosses (only the
    (path, joint) pairs in ``only``, when given)."""
    ch = ch if ch is not None else lim.ch
    zone = ZONE if zone is None else zone
    art = articular_radii(lim, ch)
    axes = _axes(lim)
    R0, t0 = lim.world(np.zeros((1, lim.D)))
    R0, t0 = R0[0], t0[0]
    out: dict[tuple[int, int], int] = {}
    for c in range(len(P.names)):
        n = int(P.npts[c])
        crossed = [j for j in P.span[c] & set(axes) if lim.parents[j] >= 0]
        for k in range(1, n - 1):
            jk = int(P.joints[c, k])
            x = R0[jk] @ P.offsets[c, k, :3] + t0[jk]
            for j in crossed:
                if only is not None and (c, j) not in only:
                    continue
                if j in lim._anc[jk]:
                    # riding on the moving bone beside the joint it is a lever (an olecranon, a
                    # tibial tuberosity, a kneecap, automuscle's condyle via): it stays
                    continue
                ax, rel = R0[j] @ axes[j], x - t0[j]
                if np.linalg.norm(_flat(rel, ax)) < zone * art[j] and abs(rel @ ax) < NEAR * art[j]:
                    out[(c, k)] = j
                    break
    return out


def wrapped_paths(lim, items, ch=None, zone: float | None = None):
    """(paths, wraps) for ``items`` [(name, [(joint, offset), ...])], as ``JointLimits._paths_from``
    takes them. Via points beside a joint the path crosses are dropped first (``joint_vias``): the
    atlas drew them where the belly lay at rest, and pinned to one bone they made the path double
    back as the joint turned (a brachialis turned extensor, a calf folded over the condyle). The
    joint's wrap cylinder takes their place, on the side they were on. Only paths that cut
    through a joint they cross (``cutting_paths``) are changed, and only at that joint."""
    ch = ch if ch is not None else lim.ch
    P0 = lim._paths_from(items)
    need = cutting_paths(lim, P0)
    drop = {ck: j for ck, j in joint_vias(lim, P0, ch, zone, need).items()}
    R0, t0 = lim.world(np.zeros((1, lim.D)))
    kept, beside = [], {}
    for c, (name, pts) in enumerate(items):
        out = []
        for k, x in enumerate(pts):
            if (c, k) in drop:
                j = lim.sk.index(x[0])
                rest = R0[0, j] @ np.asarray(x[1], np.float64) + t0[0, j]
                beside.setdefault((c, len(out) - 1, drop[(c, k)]), []).append(rest)
            else:
                out.append(x)
        kept.append((name, out))
    P = lim._paths_from(kept)
    W = make_wraps(lim, P, ch, beside)
    keep = np.array([(int(c), int(j)) in need for c, j in zip(W.c, W.j, strict=True)], bool)
    W = Wraps(
        *(x[keep] for x in (W.c, W.k, W.j, W.p, W.r, W.hj, W.hp, W.aj, W.ap)),
        [n for n, k in zip(W.names, keep, strict=True) if k],
        W.sided[keep],
        W.dof[keep],
    )
    fit_sides(lim, P, W)
    return P, W


def cutting_paths(lim, P, step: float = 2.0, tol: float = 0.002) -> set[tuple[int, int]]:
    """(path, joint) where the path's lever on a joint it crosses changes sign (by more than ``tol`` metres each way)
    as that joint's first degree of freedom sweeps its template range: the straight path cuts
    through the joint there. A path drawn with its levers (automuscle's condyle and kneecap vias)
    keeps its sign and is left as drawn."""
    out: set[tuple[int, int]] = set()
    for j, (k, _) in _first_dofs(lim).items():
        cols = [c for c in range(len(P.names)) if j in P.span[c]]
        if not cols:
            continue
        a = np.arange(lim.range_lo[k], lim.range_hi[k] + step / 2, step)
        Q = np.zeros((len(a), lim.D))
        Q[:, k] = a
        arm = -np.diff(lim._lengths(P, Q)[:, cols], axis=0) / np.radians(step)
        for c, lo, hi in zip(cols, arm.min(0), arm.max(0), strict=True):
            if lo < -tol and hi > tol:
                out.add((c, j))
    return out


def fit_sides(lim, P, W: Wraps, step: float = 2.0) -> list[str]:
    """Turn off the remembered side of a wrap where, as one degree of freedom sweeps its template
    range, the path's length jumps with it by more than its cylinder's radius (the line
    slipped past the cylinder clear of it, where the long way round is far longer). A jump from
    turning a joint is blamed on that joint's own wrap on the path when it has one. Returns the
    wraps changed."""
    if not len(W):
        return []
    off_w: set[int] = set()
    for k in range(lim.D):
        jk = int(lim._dof_joint[k])
        cols = sorted({int(c) for c in W.c if jk in P.span[c]})
        if not cols:
            continue
        a = np.arange(lim.range_lo[k], lim.range_hi[k] + step / 2, step)
        Q = np.zeros((len(a), lim.D))
        Q[:, k] = a
        world = lim.world(Q)
        on = np.abs(np.diff(wrapped_lengths(lim, P, W, Q, world)[:, cols], axis=0)).max(0)
        off = np.abs(np.diff(wrapped_lengths(lim, P, W, Q, world, side=False)[:, cols], axis=0)).max(0)
        for c, x, y in zip(cols, on, off, strict=True):
            mine = np.flatnonzero(W.c == c)
            if x - y <= W.r[mine].max():
                continue
            own = mine[W.j[mine] == jk]
            off_w.update((own if len(own) else mine).tolist())
    hit = np.zeros(len(W), bool)
    hit[sorted(off_w)] = True
    W.sided[hit] = False
    return [n for n, h in zip(W.names, hit, strict=True) if h]


def _half(R, j, p, vj, vp):
    """Unit vectors carried half way between joint j's and its parent p's frames."""
    v = np.einsum("nwab,wb->nwa", R[:, j], vj) + np.einsum("nwab,wb->nwa", R[:, p], vp)
    return v / np.maximum(np.linalg.norm(v, axis=-1), 1e-12)[..., None]


def wrap_length(a, b, centre, r, n, h=None) -> np.ndarray:
    """Length of a-b wrapped round the cylinder through ``centre`` along unit ``n``, radius r, on
    whichever side the straight line passes, batched over leading dimensions. Across the
    axis it is two tangent lines and an arc; along it the path climbs evenly (a helix on the
    cylinder), so the length is the hypotenuse of the two."""
    u, v = a - centre, b - centre
    du, dv = (u * n).sum(-1), (v * n).sum(-1)
    u, v = _flat(u, n), _flat(v, n)
    lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    flat = np.linalg.norm(v - u, axis=-1)
    re = np.minimum(r, 0.999 * np.minimum(lu, lv))
    total = np.arccos(np.clip((u * v).sum(-1) / np.maximum(lu * lv, 1e-18), -1, 1))
    if h is not None:
        # the remembered side: once the line has swung past the axis to the far side of the hint
        # the path goes the long way round (both ways are equally long as the line crosses the axis)
        ab = v - u
        tl = -(u * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)
        side = ((u + tl[..., None] * ab) * h).sum(-1)
        total = np.where(side >= 0, total, 2 * np.pi - total)
    au = np.arccos(np.clip(re / np.maximum(lu, 1e-12), -1, 1))
    av = np.arccos(np.clip(re / np.maximum(lv, 1e-12), -1, 1))
    arc = total - au - av
    wrapped = np.sqrt(np.maximum(lu**2 - re**2, 0)) + np.sqrt(np.maximum(lv**2 - re**2, 0)) + re * arc
    across = np.where(arc > 0, wrapped, flat)
    return np.sqrt(across**2 + (dv - du) ** 2)


def wrapped_lengths(lim, P, W: Wraps, Q: np.ndarray, world=None, side: bool = True) -> np.ndarray:
    """(N, C) path lengths at poses Q with the wrap cylinders applied."""
    if not len(P.names):
        return np.zeros((len(Q), 0))
    R, t = world if world is not None else lim.world(Q)
    pts = np.stack(
        [
            np.einsum("ncab,cb->nca", R[:, P.joints[:, k]], P.offsets[:, k, :3]) + t[:, P.joints[:, k]]
            for k in range(P.joints.shape[1])
        ],
        2,
    )  # (N, C, K, 3)
    seg = np.linalg.norm(np.diff(pts, axis=2), axis=3)  # (N, C, K-1)
    if len(W):
        a, b = pts[:, W.c, W.k], pts[:, W.c, W.k + 1]
        # the cylinder's axis is the joint's first degree of freedom, fixed in the parent's frame
        # (it turns first); the remembered side turns about it by half that degree of freedom's
        # angle only, so twisting or spreading the joint does not swing it round
        rest = np.einsum("nwab,wbc->nwac", R[:, W.p], lim.rest_local[W.j, :3, :3])
        n = np.einsum("nwab,wb->nwa", rest, W.aj)
        half = np.radians(np.asarray(Q, np.float64)[:, W.dof]) / 2
        h = _flat(np.einsum("nwab,nwb->nwa", rest, _turn(W.hj, W.aj, half)), n)
        h = h / np.maximum(np.linalg.norm(h, axis=-1), 1e-12)[..., None]
        L = wrap_length(a, b, t[:, W.j], W.r, n, h)
        if not side or not W.sided.all():
            short = wrap_length(a, b, t[:, W.j], W.r, n)
            L = np.where(W.sided & side, L, short)
        seg[:, W.c, W.k] = L
    return seg.sum(2)
