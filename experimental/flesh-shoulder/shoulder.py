# SPDX-License-Identifier: GPL-3.0-or-later
"""The shoulder test's model, bone rule and measurements (docs/plans/flesh-sim.md)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "flesh-arm"))
from arm import BELLY, FAT, MUSCLE, PASSIVE, PULL, SHORTEST, Arm, boundary, rot, smooth  # noqa: E402

from orrunfx.solid.model import SolidModel  # noqa: E402

TRUNK, CLAVICLE, SCAPULA, HUMERUS = 1, 2, 3, 4
GAP = 0.004  # [m]
SKIN = 200.0  # [N/m], ten times the arm's: a raise stretches the armpit skin far more than a bent elbow
RAISERS = ("Acromial part of left deltoid", "Clavicular part of left deltoid", "Left supraspinatus")


class Shoulder(Arm):  # reuses J, report and carry
    def __init__(self, path, contact=True, bulk=5.0e5, fat=FAT, skin=SKIN):
        self.d = d = dict(np.load(path))
        self.x = x = d["x"].astype(np.float64)
        # the armpit's two walls are cut from one sheet: open them by up to GAP, and tell contact how far apart they are
        # along the skin (down one wall and up the other), or it takes them for neighbours and lets them through
        cell, deep = float(d["cell"]), np.maximum(float(d["pit"]) - x[:, 2], 0.0)
        n = np.bincount(d["tet"].ravel(), minlength=len(x))
        mid = np.bincount(d["tet"].ravel(), np.repeat(x[d["tet"]].mean(1)[:, 0], 4), len(x)) / np.maximum(n, 1)
        wall = np.abs(x[:, 0] - float(d["side"])) < 0.5 * cell
        arm = np.where(wall, mid, x[:, 0]) > float(d["side"])
        x[wall, 0] += (np.where(arm, 0.5, -0.5) * np.minimum(GAP, 0.2 * deep))[wall]
        self.hold = hold = d["hold"]
        self.names = [str(n) for n in d["names"]]
        h = hold[d["tet"]]
        live = (h == 0).any(1)
        tri = self.outside(boundary(d["tet"]))
        # joint space: a piece held by two bones slides in life, so it is left out instead of being crushed between them
        live &= np.where(h > 0, h, 9).min(1) >= h.max(1)
        self.tet, self.muscle, fill = d["tet"][live], d["muscle"][live], d["fill"][live].astype(np.float64)
        m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.add_tets(x, self.tet, 1050.0, fat + fill * (MUSCLE - fat), bulk)
        w = np.nonzero(self.muscle >= 0)[0]
        s = d["along"][live][w].astype(np.float64)
        belly = smooth((np.minimum(s, 1 - s) - BELLY[0]) / (BELLY[1] - BELLY[0]))
        m.set_fibres(w, d["fibre"][live][w], self.muscle[w], PULL * belly * fill[w], SHORTEST, PASSIVE * fill[w])
        m.tet_f = m.tet_f.astype(np.float32)
        m.mass[hold > 0] = 0.0
        m.gravity = (0.0, 0.0, 0.0)
        m.self_contact, m.radius = contact, 0.001
        m.contact_rest = x + np.where(arm, np.minimum(2 * deep, 0.05), 0.0)[:, None] * [1.0, 0.0, 0.0]
        self.tri = tri
        if contact:
            z = x[self.tri]
            e1, e2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
            n = np.cross(e1, e2)
            ln = np.linalg.norm(n, axis=1)
            u = e1 / np.linalg.norm(e1, axis=1)[:, None]
            v = np.cross(n / ln[:, None], u)
            Dm = np.stack([(e1 * u).sum(1), (e2 * u).sum(1), (e1 * v).sum(1), (e2 * v).sum(1)], 1).reshape(-1, 2, 2)
            m.tri = self.tri.astype(np.int32)
            m.tri_p = np.concatenate([np.linalg.inv(Dm).reshape(-1, 4), 0.5 * ln[:, None], np.tile([skin, skin, 0.0], (len(z), 1))], 1).astype(np.float32)
        self.m = m
        # the upper arm bone, 4 mm in: the shoulder muscles slide over its ball instead of sinking into it
        v, f = d["b2_v"].astype(np.float64), d["b2_f"]
        n, vn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, f[:, k], n)
        self.bone_pts, self.bone_tris = v - 0.004 * vn / np.linalg.norm(vn, axis=1, keepdims=True), f
        self.groups = int(self.muscle.max()) + 1
        self.weights = self._weights(d["tet"])

    def outside(self, tri):
        """The skin: the boundary without the inner sliding cuts (two sheets in one place), but with the armpit's."""
        c = self.d["x"].astype(np.float64)[tri].mean(1)
        key = np.round(c / float(self.d["cell"]) * 6).astype(int)
        _, inv, k = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        twice = k[inv.ravel()] > 1
        pit = (np.abs(c[:, 0] - self.d["side"]) < 1.01 * self.d["cell"]) & (c[:, 2] < self.d["pit"])
        keep = (~twice | pit) & (self.hold[tri] == 0).any(1)
        self.pit = (twice & pit)[keep]
        return tri[keep]

    def _weights(self, tet):
        """How much each bone carries each node: 1 on the bone, smooth in between (Laplace)."""
        e = np.concatenate([tet[:, p] for p in ([0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3])])
        n = len(self.x)
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(float)
        L = sp.diags(np.asarray(A.sum(1)).ravel() + 1e-6) - A
        fr = np.nonzero(self.hold == 0)[0]
        W = np.stack([self.hold == k for k in (1, 2, 3, 4)], 1).astype(float)
        solve = spl.factorized(L[fr][:, fr].tocsc())
        W[fr] = np.stack([solve(-(L[fr] @ W[:, k])) for k in range(4)], 1)
        return W / W.sum(1, keepdims=True)

    def bones(self, raise_=0.0, axis=(0.0, 1.0, 0.0), roll=0.0):
        """Rotation and shift of trunk, clavicle, scapula, humerus with the arm raised by ``raise_`` [rad]."""
        d, a = self.d, np.asarray(axis, float)
        # whichever way the arm goes up, the blade turns in its own plane (its tip swings out round the ribs) and the
        # collarbone lifts; turning the blade about the arm's axis drives its tip into the ribs in a forward raise
        Rc = rot(np.array([0.0, 1.0, 0.0]), -0.2 * raise_)
        blade = d["b1_v"][d["b1_v"][:, 2] < d["b1_v"][:, 2].min() + 0.09].astype(float)
        flat = np.linalg.svd(blade - blade.mean(0), full_matrices=False)[2][2]
        Rs = rot(flat * np.sign(flat[1]), -raise_ / 3)
        long = np.array([0.35, 0.0, -0.94])
        Rh = rot(a, -raise_) @ rot(long / np.linalg.norm(long), roll)
        sc, ac, ball = (d[k].astype(float) for k in ("sterno", "acromio", "ball"))
        ac2 = sc + Rc @ (ac - sc)
        ball2 = ac2 + Rs @ (ball - ac)
        return [(np.eye(3), np.zeros(3)), (Rc, sc - Rc @ sc), (Rs, ac2 - Rs @ ac), (Rh, ball2 - Rh @ ball)]

    def posed(self, *a, **k):
        B = self.bones(*a, **k)
        out = sum(self.weights[:, i, None] * (self.x @ R.T + t) for i, (R, t) in enumerate(B))
        for i, (R, t) in enumerate(B):
            w = self.hold == i + 1
            out[w] = self.x[w] @ R.T + t
        return out

    def bone(self, *a, **k):
        R, t = self.bones(*a, **k)[HUMERUS - 1]
        return self.bone_pts @ R.T + t

    def activation(self, a):
        act = np.zeros(self.groups, np.float32)
        act[[self.names.index(n) for n in RAISERS]] = a
        return act

    def skin_stretch(self, x):
        ar = lambda p: np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)  # noqa: E731
        return ar(x[self.tri]) / ar(self.x[self.tri])
