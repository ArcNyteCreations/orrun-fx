# SPDX-License-Identifier: GPL-3.0-or-later
"""Build shoulder-<mm>.npz for the shoulder test (docs/plans/flesh-sim.md) from BodyParts3D 4.0 (CC BY 4.0).

    python build_shoulder.py isa_BP3D_4.0_obj_99.zip shoulder-8.npz 8

Left shoulder, half the chest and back, upper arm. Same steps as ../flesh-arm/build_arm.py, plus: tissue that slides is
cut apart (the armpit, shoulder blade on ribs, ball in socket), and fibres run from each muscle's own origin to its
insertion instead of along its centre line, so fan muscles come out right. Units out: metres, Z up."""
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import trimesh
import warp as wp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flesh-arm"))
from build_arm import inside, load  # noqa: E402

TRUNK, CLAVICLE, SCAPULA, HUMERUS, END = 1, 2, 3, 4, 5  # END: the arm's cut end (moves with the humerus)
NUM = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth", "Eleventh", "Twelfth")
RIBS = [f"Left {n.lower()} rib" for n in NUM[:10]]
SPINE = [f"{n} thoracic vertebra" for n in NUM[:11]] + ["Sixth cervical vertebra", "Seventh cervical vertebra"]
BONES = {"Left clavicle": CLAVICLE, "Left scapula": SCAPULA, "Left humerus": HUMERUS, "Body of sternum": TRUNK, "Manubrium": TRUNK,
         **dict.fromkeys(RIBS + SPINE, TRUNK)}
T, C, S, H, E = (TRUNK,), (CLAVICLE,), (SCAPULA,), (HUMERUS,), (END,)
MUSCLES = {  # name: (origin, insertion)
    "Acromial part of left deltoid": (S, H), "Clavicular part of left deltoid": (C, H), "Spinal part of left deltoid": (S, H),
    "Clavicular part of left pectoralis major": (C, H), "Sternocostal part of left pectoralis major": (T, H),
    "Abdominal part of left pectoralis major": (T, H), "Left pectoralis minor": (T, S), "Left serratus anterior": (T, S),
    "Left subclavius": (T, C), "Left subscapularis": (S, H), "Left supraspinatus": (S, H), "Left infraspinatus muscle": (S, H),
    "Left teres minor": (S, H), "Left teres major": (S, H), "Ascending part of left trapezius": (T, S),
    "Transverse part of left trapezius": (T, S), "Descending part of left trapezius": (T, S + C), "Left levator scapulae": (T, S),
    "Left rhomboid major": (T, S), "Left rhomboid minor": (T, S), "Left coracobrachialis": (S, H),
    "Long head of left biceps brachii": (S, E), "Short head of left biceps brachii": (S, E), "Left brachialis": (H, E),
    "Long head of left triceps brachii": (S, E), "Lateral head of left triceps brachii": (H, E), "Medial head of left triceps brachii": (H, E)}
NAMES = list(MUSCLES)
LO, HI = np.array([-4.0, -250.0, 1056.0]), np.array([300.0, 62.0, 1424.0])  # mm
PIT = 1215.0  # top of the armpit [mm]; the atlas skin joins the arm to the chest from 1120 up, so the pit is cut here
SIDE = 157.0  # x between arm and chest under it [mm]


def near_bone(mesh, pts, reach):
    """Inside a bone, or within ``reach`` of its surface (the shoulder blade is thinner than a cell)."""
    s = trimesh.Trimesh(*mesh, process=False).sample(40000, seed=0)
    d, _ = cKDTree(s).query(pts, distance_upper_bound=reach)
    return np.isfinite(d) | inside(mesh, pts)


def idx(*names):
    return [NAMES.index(n) for n in names]


def main(path, out, mm):
    wp.config.quiet = True
    parts = load(path, ["Skin", *BONES, *NAMES])
    dims = np.floor((HI - LO) / mm).astype(int)
    sub = max(int(round(mm / 1.25)), 2)
    fine = dims * sub
    wall = np.zeros(fine + 2, bool)  # one cell of outside all round
    v, f = parts["Skin"]
    near = ((v > LO - 20) & (v < HI + 20)).all(1)
    tm = trimesh.Trimesh(v, f[near[f].any(1)], process=False)
    q = np.floor((tm.sample(int(tm.area / 0.09), seed=0) - LO) / (mm / sub)).astype(int) + 1
    wall[tuple(q[((q >= 0) & (q < fine + 2)).all(1)].T)] = True
    lab, _ = nd.label(~wall[1:-1, 1:-1, 1:-1])
    solid = (lab != lab[-1, 0, 0]).reshape(dims[0], sub, dims[1], sub, dims[2], sub).mean((1, 3, 5)) > 0.35
    lab, _ = nd.label(solid)
    size = np.bincount(lab.ravel())
    size[0] = 0
    solid = size[lab] > 100
    cells = np.argwhere(solid)
    n = len(cells)
    cid = np.full(dims + 2, -1)
    cid[tuple(cells.T + 1)] = np.arange(n)
    cen = LO + mm * (cells + 0.5)

    # what each cell is made of
    bone = {k: np.zeros(n, bool) for k in (TRUNK, CLAVICLE, SCAPULA, HUMERUS)}
    for b, k in BONES.items():
        bone[k] |= near_bone(parts[b], cen, 0.45 * mm)
    ribs = np.concatenate([trimesh.Trimesh(*parts[b], process=False).sample(6000, seed=0) for b in RIBS + SPINE + ["Body of sternum", "Manubrium"]])
    cage = np.zeros(n, bool)  # inside the rib cage: moves with it
    for z in np.unique(cells[:, 2]):
        w = cells[:, 2] == z
        r = ribs[np.abs(ribs[:, 2] - cen[w][0, 2]) < 12][:, :2]
        if len(r) > 30:  # the cage's outline at this height, seen from its middle: farthest rib in each direction
            o = np.array([0.0, -70.0])
            a, d = np.arctan2(*(r - o).T), np.linalg.norm(r - o, axis=1)
            bins = np.linspace(-np.pi, np.pi, 49)
            far = np.array([d[(a >= p) & (a < s)].max(initial=0) for p, s in zip(bins[:-1], bins[1:])])
            c = cen[w][:, :2] - o
            cage[w] = np.linalg.norm(c, axis=1) < np.interp(np.arctan2(*c.T), 0.5 * (bins[1:] + bins[:-1]), far) - 0.3 * mm
    bone[TRUNK] |= cage
    bary = np.concatenate([np.full((1, 3), 0.5), 0.5 + 0.28 * (np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), -1).reshape(-1, 3))])
    votes = np.stack([inside(parts[m], (cen[:, None] + mm * (bary - 0.5)[None]).reshape(-1, 3)).reshape(n, -1).sum(1) for m in NAMES], 1)
    muscle = np.where(votes.max(1) > 0, votes.argmax(1), -1)
    fill = np.minimum(votes.sum(1) / len(bary), 1.0)

    # which neighbouring cells hold on to each other
    blade = bone[SCAPULA] | np.isin(muscle, idx("Left subscapularis", "Left supraspinatus", "Left infraspinatus muscle", "Left teres major", "Left teres minor"))
    chest = bone[TRUNK] | np.isin(muscle, idx("Left serratus anterior", "Left pectoralis minor"))
    d_blade, d_chest = (cKDTree(cen[w]).query(cen)[0] for w in (blade, chest))
    on_blade = d_blade < d_chest
    slide = np.maximum(d_blade, d_chest) < 25.0
    sc = trimesh.Trimesh(*parts["Left scapula"], process=False).sample(20000, seed=0)
    edge = np.array([sc[np.abs(sc[:, 2] - z) < 4][np.argmin(sc[np.abs(sc[:, 2] - z) < 4][:, 0])] for z in np.arange(1190, 1340, 4)])
    at_edge = cKDTree(edge).query(cen)[0] < 1.6 * mm
    strap = np.isin(muscle, idx("Left rhomboid major", "Left rhomboid minor", "Left levator scapulae", "Ascending part of left trapezius",
                                "Transverse part of left trapezius", "Descending part of left trapezius"))
    arm = cen[:, 0] > SIDE
    lining = (np.abs(cen[:, 0] - SIDE) < 2.1 * mm) & (cen[:, 2] < PIT + 2.1 * mm)  # skin of the armpit: no sliding cut may reach it
    pec = np.isin(muscle, idx("Sternocostal part of left pectoralis major", "Abdominal part of left pectoralis major", "Clavicular part of left pectoralis major"))
    socket = bone[SCAPULA] | np.isin(muscle, idx("Acromial part of left deltoid", "Clavicular part of left deltoid", "Spinal part of left deltoid"))

    # the cuff muscles slide over the ball's smooth cap (its inner half) and hold on beside it
    cuff = np.isin(muscle, idx("Left subscapularis", "Left supraspinatus", "Left infraspinatus muscle", "Left teres minor"))
    head = parts["Left humerus"][0]
    cap = bone[HUMERUS] & (cen[:, 2] > head[:, 2].max() - 45) & (cen[:, 0] < 170.0)

    def cut(i, j):
        pit = (arm[i] != arm[j]) & (np.maximum(cen[i, 2], cen[j, 2]) < PIT) & ~(pec[i] & pec[j])
        rib = (on_blade[i] != on_blade[j]) & (slide[i] & slide[j]) & ~(at_edge[i] | at_edge[j]) & ~(strap[i] | strap[j]) & ~(lining[i] | lining[j])
        top = np.minimum(cen[i, 2], cen[j, 2]) > 1285.0  # the ball: its bone against the socket, and the deltoid over it
        ball = top & ((bone[HUMERUS][i] & socket[j]) | (bone[HUMERUS][j] & socket[i]))
        ball |= (cap[i] & cuff[j]) | (cap[j] & cuff[i])
        return pit | rib | ball, pit

    # a corner is shared by the cells round it that hold together there: one copy of the node for each such group
    corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
    key = lambda c: (c[..., 0] * (dims[1] + 1) + c[..., 1]) * (dims[2] + 1) + c[..., 2]  # noqa: E731
    ci, cj, faces_cut = [], [], 0
    for ax in range(3):
        step = np.eye(3, dtype=int)[ax]
        j = cid[tuple((cells + 1 + step).T)]
        i = np.nonzero(j >= 0)[0]
        j = j[i]
        c, _ = cut(i, j)
        faces_cut += c.sum()
        i, j = i[~c], j[~c]
        for k, o in enumerate(corners):
            if o[ax] == 1:  # corner k of cell i is corner k - step of cell j
                ci.append(8 * i + k)
                cj.append(8 * j + int((o - step) @ [4, 2, 1]))
    g = sp.coo_matrix((np.ones(sum(map(len, ci))), (np.concatenate(ci), np.concatenate(cj))), shape=(8 * n, 8 * n))
    _, node = connected_components(g, directed=False)
    node = node.reshape(n, 8)
    grid = (cells[:, None] + corners[None])
    x = np.zeros((node.max() + 1, 3))
    x[node.ravel()] = LO + mm * grid.reshape(-1, 3)
    node_corner = np.zeros(len(x), int)
    node_corner[node.ravel()] = key(grid).ravel()
    copies_of = np.bincount(node_corner)
    print(n, "cells", len(x), "nodes", (copies_of > 1).sum(), "corners cut open", int(faces_cut), "faces cut")

    e, tets = np.eye(3, dtype=int), []
    at = lambda o: node[:, int(o @ [4, 2, 1])]  # noqa: E731
    for p in ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]):
        t = np.stack([at(e[0] * 0), at(e[p[0]]), at(e[p[0]] + e[p[1]]), at(np.ones(3, int))], 1)
        tets.append(t if np.linalg.det(np.stack([e[p[0]], e[p[0]] + e[p[1]], np.ones(3)], 1)) > 0 else t[:, [0, 2, 1, 3]])
    tet = np.concatenate(tets)
    of = np.tile(np.arange(n), 6)

    # nodes carried by bones; a node that two bones could claim, or beside both, stays free (joint space)
    hold = np.zeros(len(x), np.int32)
    claim = np.zeros((len(x), 5), bool)
    for b, k in BONES.items():
        claim[:, k] |= near_bone(parts[b], x, 0.45 * mm)
    # at a cut, the side that slides is not bolted to the bone it slides on: only the copy that has bone in it is held
    split = copies_of[node_corner] > 1
    for k in (TRUNK, CLAVICLE, SCAPULA, HUMERUS):
        has = np.zeros(len(x), bool)
        has[node[bone[k]].ravel()] = True
        claim[:, k] &= has | ~split
    inner = np.ones(len(x), bool)
    np.logical_and.at(inner, node.ravel(), np.repeat(cage, 8))
    claim[:, TRUNK] |= inner
    for k in (TRUNK, CLAVICLE, SCAPULA, HUMERUS):
        hold[claim[:, k] & (claim[:, 1:].sum(1) == 1)] = k
    side = x[:, 0] > SIDE
    hold[(x[:, 2] < LO[2] + 0.5 * mm) & side] = HUMERUS
    hold[((x[:, 2] < LO[2] + 0.5 * mm) & ~side) | (x[:, 0] < LO[0] + 0.5 * mm) | (x[:, 2] > LO[2] + mm * (dims[2] - 0.5))] = TRUNK

    # fibres: a smooth field from 0 at the origin to 1 at the insertion, inside each muscle; its slope is the direction
    fib, along = np.zeros((len(tet), 3)), np.zeros(len(tet))
    m_of = muscle[of]
    D = np.stack([x[tet[:, k]] - x[tet[:, 0]] for k in (1, 2, 3)], 1)
    G = np.linalg.inv(D)  # grad u = G @ (u1-u0, u2-u0, u3-u0)
    trees = {k: cKDTree(np.concatenate([trimesh.Trimesh(*parts[b], process=False).sample(20000, seed=0) for b, kk in BONES.items() if kk == k])) for k in (1, 2, 3, 4)}
    for i, (name, (a, b)) in enumerate(MUSCLES.items()):
        w = np.nonzero(m_of == i)[0]
        if not len(w):
            continue
        nn, loc = np.unique(tet[w], return_inverse=True)
        loc = loc.reshape(-1, 4)
        d = [np.min([x[nn][:, 2] - LO[2] if k == END else trees[k].query(x[nn])[0] for k in s], 0) for s in (a, b)]
        ends = [dd <= max(1.3 * mm, np.quantile(dd, 0.03)) for dd in d]
        both = ends[0] & ends[1]
        ends[0] &= ~both | (d[0] <= d[1])
        ends[1] &= ~both | (d[1] < d[0])
        Ge = np.concatenate([-G[w].sum(2)[:, :, None], G[w]], 2)  # (tet, 3, 4)
        K = np.einsum("tka,tkb->tab", Ge, Ge)
        A = sp.coo_matrix((K.ravel(), (np.repeat(loc, 4, 1).ravel(), np.tile(loc, (1, 4)).ravel())), shape=(len(nn), len(nn))).tocsr()
        fixed = ends[0] | ends[1]
        u = np.where(ends[1], 1.0, 0.0)
        fr = np.nonzero(~fixed)[0]
        u[fr] = spl.spsolve((A[fr][:, fr] + 1e-9 * sp.eye(len(fr))).tocsc(), -A[fr] @ u) if len(fr) else 0
        gu = np.einsum("tka,ta->tk", Ge, u[loc])
        ln = np.linalg.norm(gu, axis=1)
        mean = gu.sum(0) / max(np.linalg.norm(gu.sum(0)), 1e-9)
        fib[w] = np.where(ln[:, None] > 1e-6, gu / np.maximum(ln, 1e-12)[:, None], mean)
        along[w] = np.clip(u[loc].mean(1), 0, 1)
        print(f"{name}: {len(w)} tets, {ends[0].sum()} / {ends[1].sum()} end nodes, spread {np.linalg.norm(fib[w].mean(0)):.2f}")

    hum = parts["Left humerus"][0]
    top = trimesh.Trimesh(*parts["Left humerus"], process=False).sample(60000, seed=0)
    top = top[(top[:, 2] > hum[:, 2].max() - 28) & (top[:, 0] < 178)]  # the ball: a sphere fitted to its inner cap
    sol = np.linalg.lstsq(np.c_[2 * top, np.ones(len(top))], (top**2).sum(1), rcond=None)[0]
    cl = parts["Left clavicle"][0]
    data = dict(x=x * 1e-3, tet=tet.astype(np.int32), muscle=m_of.astype(np.int16), fill=fill[of], fibre=fib, along=along, hold=hold,
                ball=sol[:3] * 1e-3, sterno=cl[cl[:, 0] < cl[:, 0].min() + 12].mean(0) * 1e-3, acromio=cl[cl[:, 0] > cl[:, 0].max() - 12].mean(0) * 1e-3,
                names=np.array(NAMES), cell=mm * 1e-3, pit=PIT * 1e-3, side=SIDE * 1e-3)
    print("ball centre", sol[:3].round(1), "radius", round(float(np.sqrt(sol[3] + (sol[:3] ** 2).sum())), 1))
    for name, k, faces in [*[(m, f"m{i}", 2500) for i, m in enumerate(NAMES)], *[(b, f"b{i}", 2500) for i, b in enumerate(BONES)]]:
        t = trimesh.Trimesh(*parts[name], process=True)
        if len(t.faces) > faces:
            t = t.simplify_quadric_decimation(face_count=faces)
        data[k + "_v"], data[k + "_f"] = (np.asarray(t.vertices) * 1e-3).astype(np.float32), np.asarray(t.faces, np.int32)
    data["bone_of"] = np.array(list(BONES.values()))
    np.savez_compressed(out, **{k: (v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v) for k, v in data.items()})
    print(len(x), "nodes", len(tet), "tets, held", np.bincount(hold), "muscle tets", (m_of >= 0).sum())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
