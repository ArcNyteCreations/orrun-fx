# SPDX-License-Identifier: GPL-3.0-or-later
"""The soft tissue between a character's fitted bones and its skin, as solver pieces (docs/plans/flesh-sim.md, step 3).

A grid of cells fills the skin. Skin walls that touch (armpit, thighs) are told apart from the skin itself, parts and joints
come from the fitted bones, and tissue slides where it does in life: blade over ribs, balls in their sockets, muscles over
the balls. Tissue beyond the region is not simulated; the region's rim follows the rig."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geom import filled, inside, sample
from .shapes import BONES, MUSCLES, PARTS, PASSIVE, ends, of_bone, of_joint

FINE = 4  # samples per cell side for the skin
EDGE = 99  # hold value of the region's rim
REGIONS = {"shoulder": ("humerus", 0.25), "hip": ("thigh", 0.27), "elbow": ("forearm", 0.16), "knee": ("shank", 0.2)}  # part whose joint it is round, radius [m]


class RigWeights:
    """Which parts carry a point, from the skin round it."""

    def __init__(self, skin, joints, ji, jw):
        self.W = np.zeros((len(skin), len(PARTS)))
        part = np.array([PARTS.index(of_joint(str(n))) for n in joints])
        for k in range(ji.shape[1]):
            np.add.at(self.W, (np.arange(len(skin)), part[ji[:, k]]), jw[:, k])
        self.tree = cKDTree(skin)

    def __call__(self, p):
        r, i = self.tree.query(p, 40)
        w = 1 / np.maximum(r, 1e-3) ** 2
        W = np.einsum("pk,pkg->pg", w, self.W[i])
        return W / W.sum(1, keepdims=True)


def ball_of(mesh, socket, reach=0.035):
    """Centre and radius of the round end of a long bone that sits in ``socket`` (points)."""
    p = sample(mesh, 60000)
    near = p[np.argmin(cKDTree(socket).query(p)[0])]
    c, r = near, reach
    for _ in range(12):
        q = p[np.linalg.norm(p - near, axis=1) < reach]
        s = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q**2).sum(1), rcond=None)[0]
        c, r = s[:3], float(np.sqrt(s[3] + s[:3] @ s[:3]))
        near = c + (near - c) / np.linalg.norm(near - c) * r
        reach = 0.8 * r + 0.008
    return c, r


def cage_of(cen, z_of, ribs, h):
    """Cells inside the rib cage: its outline at each height is the farthest rib in every direction from the middle."""
    out = np.zeros(len(cen), bool)
    for z in np.unique(z_of):
        w = z_of == z
        r = ribs[np.abs(ribs[:, 2] - cen[w][0, 2]) < 0.012][:, :2]
        if len(r) < 60:
            continue
        o = 0.5 * (r.min(0) + r.max(0))
        a, k = np.arctan2(*(r - o).T), np.linalg.norm(r - o, axis=1)
        bins = np.linspace(-np.pi, np.pi, 49)
        far = np.array([k[(a >= p) & (a < s)].max(initial=0) for p, s in zip(bins[:-1], bins[1:])])
        c = cen[w][:, :2] - o
        out[w] = np.linalg.norm(c, axis=1) < np.interp(np.arctan2(*c.T), 0.5 * (bins[1:] + bins[:-1]), far) - 0.3 * h
    return out


def grid(skin, faces, h, lo, hi):
    """Cells inside the skin, and which sides of each are open (tissue goes on) or closed by skin."""
    lo = np.floor(lo / h) * h
    dims = np.ceil((hi - lo) / h).astype(int)
    fine = filled((skin, faces), lo, h / FINE, dims * FINE)
    block = fine.reshape(dims[0], FINE, dims[1], FINE, dims[2], FINE)
    solid = block.mean((1, 3, 5)) > 0.35
    walls = []
    for k in range(3):
        b = np.moveaxis(block, (2 * k, 2 * k + 1), (0, 1))  # (cells along k, samples along k, ...)
        a, c = b[:-1, -1], b[1:, 0]
        open_ = (a & c).any((1, 3) if a.ndim == 4 else None)
        w = np.zeros(dims, bool)
        np.moveaxis(w, k, 0)[:-1] = ~open_
        walls.append(w)
    return lo, dims, solid, walls


def build(shape, skin, faces, joints, bind, ji, jw, cell: float = 0.008, region: str = "body", log=None) -> dict:
    """``shape``: name -> (vertices, faces) of the fitted bones and muscles; ``skin``, ``faces``: the body; ``joints``,
    ``bind``, ``ji``, ``jw``: its rig. ``region``: "body", or one joint such as "left shoulder". Returns plain arrays."""
    say, h = log or (lambda s: None), cell
    skin = np.asarray(skin, float)
    rig = RigWeights(skin, joints, ji, jw)
    say("Reading the bones")
    part_pts = {}
    for b in BONES:
        part_pts.setdefault(of_bone(b), []).append(sample(shape[b], 12000))
    part_pts = {k: np.concatenate(v) for k, v in part_pts.items()}
    balls = {}
    for s in ("left", "right"):
        balls[f"{s} humerus"] = ball_of(shape[f"{s.title()} humerus"], part_pts[f"{s} scapula"])
        balls[f"{s} thigh"] = ball_of(shape[f"{s.title()} femur"], sample(shape[f"{s.title()} hip bone"], 40000))
    joint = {}
    for i, n in enumerate(joints):
        joint.setdefault(of_joint(str(n)), bind[i, :3, 3])
    if region == "body":
        lo, hi, mid, reach = skin.min(0), skin.max(0), None, np.inf
    else:
        side, name = region.split()
        k, reach = REGIONS[name]
        mid = balls[f"{side} {k}"][0] if f"{side} {k}" in balls else joint[f"{side} {k}"]
        lo, hi = np.maximum(mid - reach, skin.min(0)), np.minimum(mid + reach, skin.max(0))
    say("Filling the body with tissue")
    lo, dims, solid, walls = grid(skin, faces, h, lo - 2 * h, hi + 2 * h)
    centre = lambda c: lo + h * (c + 0.5)  # noqa: E731
    every = np.argwhere(solid)
    keep = np.ones(len(every), bool) if mid is None else np.linalg.norm(centre(every) - mid, axis=1) < reach
    W = rig(centre(every))
    keep &= W[:, [PARTS.index(g) for g in PARTS if g == "skull" or g.endswith(("hand", "foot"))]].sum(1) < 0.5
    cells, wall = every[keep], [w[tuple(every[keep].T)] for w in walls]
    n = len(cells)
    cid = np.full(dims + 2, -1)
    cid[tuple(cells.T + 1)] = np.arange(n)
    cen = centre(cells)

    # what each cell is made of
    parts = [p for p in PARTS if p in part_pts]
    bone = {p: np.zeros(n, bool) for p in parts}
    for b in BONES:
        pts = sample(shape[b], 40000)
        if (pts.max(0) > cen.min(0) - h).all() and (pts.min(0) < cen.max(0) + h).all():
            bone[of_bone(b)] |= np.isfinite(cKDTree(pts).query(cen, distance_upper_bound=0.45 * h)[0]) | inside(shape[b], cen)
    cage = cage_of(cen, cells[:, 2], part_pts["chest"], h)
    bone["chest"] |= cage
    off = h * np.concatenate([np.zeros((1, 3)), 0.28 * np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), -1).reshape(-1, 3)])
    pts = (cen[:, None] + off).reshape(-1, 3)
    names = [m for m in MUSCLES if (shape[m][0].max(0) > cen.min(0)).all() and (shape[m][0].min(0) < cen.max(0)).all()]
    votes = np.stack([inside(shape[m], pts).reshape(n, -1).sum(1) for m in names], 1)
    names, votes = [m for m, v in zip(names, votes.sum(0)) if v], votes[:, votes.sum(0) > 0]
    muscle = np.where(votes.max(1) > 0, votes.argmax(1), -1)
    fill = np.minimum(votes.sum(1) / len(off), 1.0)
    of_muscle = lambda *k: np.isin(muscle, [i for i, m in enumerate(names) if any(q in m for q in k)])  # noqa: E731
    deep = cKDTree(skin).query(cen)[0] > 2.1 * h  # no sliding cut may reach the skin

    say("Finding where tissue slides")
    # where tissue slides: blade on ribs, balls in their sockets, muscles over the balls
    rules = []
    for s in ("left", "right"):
        S = s.title()
        blade = bone[f"{s} scapula"] | of_muscle(*(f"{S} {m}" for m in ("subscapularis", "supraspinatus", "infraspinatus", "teres major", "teres minor")))
        chest = bone["chest"] | of_muscle(f"{S} serratus anterior", f"{S} pectoralis minor")
        if blade.any() and chest.any():
            a, b = (cKDTree(cen[w]).query(cen)[0] for w in (blade, chest))
            near = (np.maximum(a, b) < 0.025) & deep
            sc = part_pts[f"{s} scapula"]  # its inner edge, where the straps from the spine hold on
            sign = 1 if s == "left" else -1
            z = np.arange(sc[:, 2].min() + 0.006, sc[:, 2].max() - 0.01, 0.004)
            edge = np.array([q[np.argmin(sign * q[:, 0])] for q in (sc[np.abs(sc[:, 2] - k) < 0.004] for k in z) if len(q)])
            hold_on = (cKDTree(edge).query(cen)[0] < 1.6 * h) | of_muscle(f"{S} rhomboid", f"{S} levator scapulae", f"of {s} trapezius")
            rules.append(lambda i, j, a=a < b, ok=near & ~hold_on: (a[i] != a[j]) & ok[i] & ok[j])
        for k, sock, over in (("humerus", f"{s} scapula", (f"{S} subscapularis", f"{S} supraspinatus", f"{S} infraspinatus", f"{S} teres minor", f"of {s} deltoid")),
                              ("thigh", "pelvis", (f"{S} iliacus", f"{S} psoas", f"{S} gluteus minimus", f"{S} obturator", f"{S} rectus femoris"))):
            c, r = balls[f"{s} {k}"]
            axis = c - part_pts[f"{s} {k}"].mean(0)
            axis /= np.linalg.norm(axis)
            socket = part_pts[sock][cKDTree(part_pts[sock]).query(c, 400)[1]].mean(0) - c
            v = cen - c
            head = bone[f"{s} {k}"] & (np.linalg.norm(v, axis=1) < 1.35 * r) & ((v @ axis > -0.2 * r) | (v @ socket > 0))
            slick = (bone[sock] | of_muscle(*over)) & (np.linalg.norm(v, axis=1) < 2.2 * r)
            rules.append(lambda i, j, a=head, b=slick: (a[i] & b[j]) | (a[j] & b[i]))
    cut = lambda i, j: np.any([r(i, j) for r in rules], 0) if rules else np.zeros(len(i), bool)  # noqa: E731

    # a corner is shared by the cells round it that hold together there: one copy of the node for each such group
    corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
    ci, cj = [], []
    code = np.array([4, 2, 1])
    for ax in range(3):
        step = np.eye(3, dtype=int)[ax]
        j = cid[tuple((cells + 1 + step).T)]
        i = np.nonzero(j >= 0)[0]
        j = j[i]
        c = wall[ax][i] | cut(i, j)
        i, j = i[~c], j[~c]
        for k, o in enumerate(corners):
            if o[ax] == 1:  # corner k of cell i is corner k - step of cell j
                ci.append(8 * i + k)
                cj.append(8 * j + int((o - step) @ code))
    g = sp.coo_matrix((np.ones(sum(map(len, ci))), (np.concatenate(ci), np.concatenate(cj))), shape=(8 * n, 8 * n))
    node = connected_components(g, directed=False)[1].reshape(n, 8)
    at_corner = cells[:, None] + corners[None]
    x = np.zeros((node.max() + 1, 3))
    x[node.ravel()] = lo + h * at_corner.reshape(-1, 3)
    corner = np.zeros(len(x), int)
    corner[node.ravel()] = np.ravel_multi_index(at_corner.reshape(-1, 3).T, dims + 1)
    split = np.bincount(corner)[corner] > 1

    e, tets = np.eye(3, dtype=int), []
    at = lambda o: node[:, int(o @ code)]  # noqa: E731
    for p in ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]):
        t = np.stack([at(e[0] * 0), at(e[p[0]]), at(e[p[0]] + e[p[1]]), at(np.ones(3, int))], 1)
        tets.append(t if np.linalg.det(np.stack([e[p[0]], e[p[0]] + e[p[1]], np.ones(3)], 1)) > 0 else t[:, [0, 2, 1, 3]])
    tet, of = np.concatenate(tets), np.tile(np.arange(n), 6)

    # the skin: outer faces with no tissue beyond them, in or out of the region
    f = np.concatenate([tet[:, k] for k in ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])])
    fc = np.tile(of, 4)
    _, first, count = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
    first = first[count == 1]
    f, fc = f[first], fc[first]
    ax = np.argmax(np.abs((x[f].mean(1) - cen[fc])), 1)  # the side of its cell a face is on
    v = np.where((x[f].mean(1) - cen[fc])[np.arange(len(f)), ax] > 0, 1, -1)
    a = cells[fc]
    b = a.copy()
    b[np.arange(len(f)), ax] += v
    low = np.where((v > 0)[:, None], a, b)
    inside_grid = ((b >= 0) & (b < dims)).all(1)
    beyond = np.zeros(len(f), bool)
    beyond[inside_grid] = solid[tuple(b[inside_grid].T)]
    shut = np.zeros(len(f), bool)
    for k in range(3):
        w = (ax == k) & beyond
        shut[w] = walls[k][tuple(low[w].T)]
    is_skin = ~beyond | shut
    # two skins closer than a cell share a face: which way each node's own tissue lies, to tell them apart
    apart = np.zeros((len(x), 3))
    for k in range(3):
        np.add.at(apart, f[shut, k], -(v[shut, None] * np.eye(3)[ax[shut]]))
    apart /= np.maximum(np.linalg.norm(apart, axis=1), 1e-9)[:, None]
    rim = np.zeros(len(x), bool)  # nodes on a face to tissue outside the region
    rim[f[beyond & ~shut & (cid[tuple((np.clip(b, 0, dims - 1) + 1).T)] < 0)].ravel()] = True

    say("Tying tissue to the bones")
    # nodes carried by bones; one that two bones could claim stays free (joint space). At a cut, the side that slides is
    # not bolted to the bone it slides on: only the copy that has bone in it is held.
    claim = np.zeros((len(x), len(parts)), bool)
    for b_ in BONES:
        k = parts.index(of_bone(b_))
        pts = sample(shape[b_], 40000)
        if (pts.max(0) > x.min(0) - h).all() and (pts.min(0) < x.max(0) + h).all():
            claim[:, k] |= np.isfinite(cKDTree(pts).query(x, distance_upper_bound=0.45 * h)[0]) | inside(shape[b_], x)
    for k, p in enumerate(parts):
        has = np.zeros(len(x), bool)
        has[node[bone[p]].ravel()] = True
        claim[:, k] &= has | ~split
    deep_in = np.ones(len(x), bool)
    np.logical_and.at(deep_in, node.ravel(), np.repeat(cage, 8))
    claim[:, parts.index("chest")] |= deep_in
    hold = np.where(claim.sum(1) == 1, np.array([PARTS.index(p) + 1 for p in parts])[claim.argmax(1)], 0)
    hold[rim] = EDGE

    # how much each part carries each node: 1 on its bone, the rig's own weights on the rim, smooth in between
    carry = np.zeros((len(x), len(PARTS)))
    fixed = hold > 0
    carry[np.nonzero(fixed & ~rim)[0], hold[fixed & ~rim] - 1] = 1.0
    carry[rim] = rig(x[rim])
    ed = np.concatenate([tet[:, p] for p in ([0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3])])
    A = sp.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(len(x),) * 2).tocsr()
    A = ((A + A.T) > 0).astype(float)
    lap = sp.diags(np.asarray(A.sum(1)).ravel() + 1e-6) - A
    fr = np.nonzero(~fixed)[0]
    inner = lap[fr][:, fr].tocsr()
    jacobi = sp.diags(1 / inner.diagonal())
    for k in np.nonzero(carry.any(0))[0]:
        carry[fr, k] = spl.cg(inner, -(lap[fr] @ carry[:, k]), rtol=1e-5, M=jacobi)[0]
    carry = np.maximum(carry, 0) / np.maximum(np.maximum(carry, 0).sum(1, keepdims=True), 1e-9)

    say("Laying the muscle fibres")
    # fibres: a smooth field from 0 where a muscle starts to 1 where it ends; its slope is the direction
    fib, along = np.zeros((len(tet), 3)), np.zeros(len(tet))
    m_of = muscle[of]
    G = np.linalg.inv(np.stack([x[tet[:, k]] - x[tet[:, 0]] for k in (1, 2, 3)], 1))
    trees = {k: cKDTree(v) for k, v in part_pts.items()}
    pulls = np.array([not any(k in m.lower() for k in PASSIVE) for m in names])
    for i, m in enumerate(names):
        w = np.nonzero(m_of == i)[0]
        if not len(w) or not pulls[i]:
            continue
        nn, loc = np.unique(tet[w], return_inverse=True)
        loc = loc.reshape(-1, 4)
        # the whole muscle's own two ends, so that a region that cuts it still gets the right direction
        mv = shape[m][0]
        spec = ends(m)
        if spec:
            dist = [np.min([trees[k].query(mv)[0] for k in s], 0) for s in spec]
            tips = [mv[q <= max(0.006, np.quantile(q, 0.04))] for q in dist]
        else:
            t = (mv - mv.mean(0)) @ np.linalg.svd(mv - mv.mean(0), full_matrices=False)[2][0]
            t *= np.sign(np.corrcoef(t, -mv[:, 2])[0, 1])  # from the top down
            tips = [mv[t <= np.quantile(t, 0.04)], mv[t >= np.quantile(t, 0.96)]]
        ta, tb = (cKDTree(q).query(x[nn])[0] for q in tips)
        fa, fb = (q <= 1.0 * h for q in (ta, tb))
        fa, fb = fa & (ta <= tb), fb & (tb < ta)
        guess = ta / np.maximum(ta + tb, 1e-9)
        fixed_ = fa | fb | (rim[nn] & ~(fa | fb))  # where the region cuts a muscle: how far along it is, by distance
        u = np.where(fa, 0.0, np.where(fb, 1.0, guess))
        Ge = np.concatenate([-G[w].sum(2)[:, :, None], G[w]], 2)
        K = np.einsum("tka,tkb->tab", Ge, Ge)
        A = sp.coo_matrix((K.ravel(), (np.repeat(loc, 4, 1).ravel(), np.tile(loc, (1, 4)).ravel())), shape=(len(nn),) * 2).tocsr()
        fr = np.nonzero(~fixed_)[0]
        if len(fr) and fixed_.any():
            u[fr] = spl.spsolve((A[fr][:, fr] + 1e-9 * sp.eye(len(fr))).tocsc(), -A[fr][:, np.nonzero(fixed_)[0]] @ u[fixed_])
        gu = np.einsum("tka,ta->tk", Ge, u[loc])
        ln = np.linalg.norm(gu, axis=1)
        fib[w] = np.where(ln[:, None] > 1e-6, gu / np.maximum(ln, 1e-12)[:, None], gu.sum(0) / max(np.linalg.norm(gu.sum(0)), 1e-9))
        along[w] = np.clip(u[loc].mean(1), 0, 1)
    say(f"{len(tet):,} pieces of tissue")
    return dict(x=x, tet=tet.astype(np.int32), muscle=m_of.astype(np.int16), fill=fill[of], fibre=fib, along=along, hold=hold.astype(np.int16),
                carry=carry, apart=apart, tri=f[is_skin].astype(np.int32), rim=np.nonzero(rim)[0], names=np.array(names), cell=h, **{f"ball {k}": np.r_[c, r] for k, (c, r) in balls.items()})
