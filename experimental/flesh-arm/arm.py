# SPDX-License-Identifier: GPL-3.0-or-later
"""The upper-arm test's model, motions and measurements (docs/plans/flesh-arm-test.md); needs numpy only."""
from pathlib import Path

import numpy as np

from orrunfx.solid.model import SolidModel

HERE = Path(__file__).parent
FAT, MUSCLE = 2.0e3, 8.0e3  # shear stiffness [Pa]
BULK = 5.0e5  # Lame lambda [Pa]: how strongly volume is kept
PULL = 1.5e5  # active stiffness [Pa]; full activation at rest length pulls 0.4 x this = 60 kPa
SHORTEST = 0.6
BELLY = (0.12, 0.35)  # along a muscle, from each end: no pull before the first, full pull after the second (tendon ends)
PASSIVE = 3.0e4
FLEXORS = (0, 1, 2, 6)  # biceps x2, brachialis, brachioradialis
JOINT = 0.012  # bone nodes this close to the hinge line are let go: the joint space is soft
SKIN = 20.0  # skin as a thin sheet round the outside [N/m]
SHRINK = 0.002  # [m] the solid bones sit this far inside the real ones
FPS = 24


class Arm:
    def __init__(self, path, contact=True, bulk=BULK, pull=PULL, slide=0.0, skin=SKIN):
        """``slide``: within this far of the elbow [m], fat and skin slide over the bones instead of being fixed to them."""
        self.d = d = dict(np.load(path))
        self.x = x = d["x"].astype(np.float64)
        self.axis = d["axis"] / np.linalg.norm(d["axis"])
        self.centre = d["centre"].astype(np.float64)
        hold = d["hold"].copy()
        r = x - self.centre
        near = np.linalg.norm(r - (r @ self.axis)[:, None] * self.axis, axis=1) < JOINT
        ends = (x[:, 2] > x[:, 2].max() - 0.015) | (x[:, 2] < x[:, 2].min() + 0.015)
        hold[near & ~ends] = 0
        self.hold = hold
        self.bone_pts = self.bone_tris = None
        outside = boundary(d["tet"][(hold[d["tet"]] == 0).any(1)])  # before any sliding cut: the cut's walls are not skin
        if slide:
            self._slide(slide)
            x, hold = self.x, self.hold
        live = (hold[d["tet"]] == 0).any(1)  # tets inside bone never change
        self.tet, self.muscle, fill = d["tet"][live], d["muscle"][live], d["fill"][live].astype(np.float64)
        self.names = [str(n) for n in d["names"]]
        m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.add_tets(x, self.tet, 1050.0, FAT + fill * (MUSCLE - FAT), bulk)
        w = np.nonzero(self.muscle >= 0)[0]
        s = d["along"][live][w].astype(np.float64)
        belly = smooth((np.minimum(s, 1 - s) - BELLY[0]) / (BELLY[1] - BELLY[0]))
        m.set_fibres(w, d["fibre"][live][w], self.muscle[w], pull * belly * fill[w], SHORTEST, PASSIVE * fill[w])
        m.tet_f = m.tet_f.astype(np.float32)
        m.mass[hold > 0] = 0.0
        m.gravity = (0.0, 0.0, 0.0)  # the scanned shape already hangs under gravity
        m.self_contact = contact
        m.radius = 0.001
        if contact:  # the grid's outside: a thin skin sheet, and skin on skin in the elbow crease
            tri = boundary(self.tet)
            tri = tri[(hold[tri] == 0).any(1)]
            if slide:
                key = lambda f: np.sort(f, 1) @ np.array([len(x) ** 2, len(x), 1])  # noqa: E731
                tri = tri[np.isin(key(tri.astype(np.int64)), key(outside.astype(np.int64)))]
            z = m.x[tri].astype(np.float64)
            e1, e2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
            n = np.cross(e1, e2)
            ln = np.linalg.norm(n, axis=1)
            u = e1 / np.linalg.norm(e1, axis=1)[:, None]
            v = np.cross(n / ln[:, None], u)
            Dm = np.stack([(e1 * u).sum(1), (e2 * u).sum(1), (e1 * v).sum(1), (e2 * v).sum(1)], 1).reshape(-1, 2, 2)
            m.tri = tri.astype(np.int32)
            m.tri_p = np.concatenate([np.linalg.inv(Dm).reshape(-1, 4), 0.5 * ln[:, None], np.tile([skin, skin, 0.0], (len(tri), 1))], 1).astype(np.float32)
        self.m = m
        self.groups = int(self.muscle.max()) + 1

    def _slide(self, reach):
        """Fat round the elbow gets its own free copy of every bone node it touches, moved out to the bone's surface;
        the bones (SHRINK in from their surface) are solid to it (``bone``). Muscles keep their hold."""
        import trimesh
        from scipy.spatial import cKDTree

        d, x, hold, tet = self.d, self.x, self.hold, self.d["tet"].copy()
        live = (hold[tet] == 0).any(1)
        near = np.linalg.norm(x - self.centre, axis=1) < reach
        ends = (x[:, 2] > x[:, 2].max() - 0.015) | (x[:, 2] < x[:, 2].min() + 0.015)
        fat = live & (d["muscle"] < 0)
        pick = fat[:, None] & ((hold > 0) & near & ~ends)[tet]
        old = np.unique(tet[pick])
        new = np.full(len(x), -1)
        new[old] = len(x) + np.arange(len(old))
        tet[pick] = new[tet[pick]]
        pts, tris, of, n = [], [], [], 0
        for i in range(3):
            v, f = d[f"b{i}_v"].astype(np.float64), d[f"b{i}_f"]
            m, vn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), np.zeros_like(v)
            for k in range(3):
                np.add.at(vn, f[:, k], m)
            vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
            pts.append(v - SHRINK * vn)
            tris.append(f + n)
            of.append(np.full(len(v), 1 if i == 0 else 2))
            n += len(v)
        self.bone_pts, self.bone_tris, self.bone_of = np.concatenate(pts), np.concatenate(tris).astype(np.int32), np.concatenate(of)
        surf = np.concatenate([trimesh.Trimesh(d[f"b{i}_v"], d[f"b{i}_f"], process=False).sample(60000, seed=0) for i in range(3)])
        to = surf[cKDTree(surf).query(x[old])[1]] - x[old]
        y, k = np.concatenate([x, x[old] + to]), np.ones(len(old))
        t = tet[fat]
        vol = lambda p: np.linalg.det(np.stack([p[t[:, c]] - p[t[:, 0]] for c in (1, 2, 3)], 2))  # noqa: E731
        full = vol(np.concatenate([x, x[old]]))
        for _ in range(12):  # back off where that would flatten a piece
            bad = np.unique(t[vol(y) < 0.25 * full])
            bad = bad[bad >= len(x)] - len(x)
            if not len(bad):
                break
            k[bad] *= 0.6
            y[len(x) :] = x[old] + k[:, None] * to
        self.x, self.hold = y, np.concatenate([hold, np.zeros(len(old), hold.dtype)])
        d["tet"] = tet
        self.copies = len(old)

    def bone(self, bend=0.0):
        """The solid bones' points with the forearm bent."""
        r, R = self.bone_pts - self.centre, rot(self.axis, -bend)
        return np.where((self.bone_of == 2)[:, None], r @ R.T, r) + self.centre

    def posed(self, bend=0.0, swing=0.0):
        """Every node as the bones carry it: forearm bent by ``bend`` about the elbow, then the whole arm swung by
        ``swing`` about a sideways line at the shoulder [rad]. Held nodes follow their bone; free ones near the elbow
        turn part of the way (that is only where contact is looked for, the solver decides where they go)."""
        w = smooth((self.centre[2] + 0.04 - self.x[:, 2]) / 0.08)
        w = np.where(self.hold == 2, 1.0, np.where(self.hold == 1, 0.0, w))[:, None]
        r = self.x - self.centre
        k = -bend * w
        along = (r @ self.axis)[:, None] * self.axis
        out = self.centre + along + np.cos(k) * (r - along) + np.sin(k) * np.cross(self.axis, r)
        top = np.array([0.17, -0.08, 1.30])
        return top + (out - top) @ rot(self.axis, -swing).T

    def activation(self, a):
        act = np.zeros(self.groups, np.float32)
        act[[k for k in FLEXORS if k < self.groups]] = a
        return act

    # -- measurements --------------------------------------------------------------------------------------------------
    def J(self, x):
        t = x[self.tet]
        return np.linalg.det(np.stack([t[:, c] - t[:, 0] for c in (1, 2, 3)], 2)) / 6.0 / self.m.tet_p[:, 9]

    def report(self, x):
        J, vol = self.J(x), self.m.tet_p[:, 9].astype(np.float64)
        mus = {self.names[k]: round(100 * (np.average(J[self.muscle == k], weights=vol[self.muscle == k]) - 1), 2)
               for k in range(10) if (self.muscle == k).sum() > 100}
        return {"volume_pct": round(100 * (np.average(J, weights=vol) - 1), 3), "inside_out_pct": round(100 * float((J <= 0).mean()), 3),
                "muscle_volume_pct": mus}

    def girth(self, x, z=1.14):
        """Length of tape round the upper arm at height ``z`` [m] of the unbent upper arm (convex hull of the skin
        cut there)."""
        from scipy.spatial import ConvexHull

        s, f = self.carry("skin", x), self.d["skin_f"]
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        keep = self.d["skin_v"][:, 2] > self.centre[2]  # not the forearm folded up beside it
        e = e[keep[e].all(1)]
        a, b = s[e[:, 0]], s[e[:, 1]]
        w = (a[:, 2] - z) * (b[:, 2] - z) < 0
        a, b = a[w], b[w]
        p = a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        return float(ConvexHull(p[:, :2]).area)

    def carry(self, name, x):
        """A real surface moved with the grid (barycentric in its rest tet)."""
        if not hasattr(self, "_emb"):
            self._emb = {}
        if name not in self._emb:
            from scipy.spatial import cKDTree

            v, t = self.d[name + "_v"].astype(np.float64), self.d["tet"]
            tree = cKDTree(self.x[t].mean(1))
            _, near = tree.query(v, 24)
            best, wt = np.full(len(v), -1e9), np.zeros((len(v), 4))
            idx = np.zeros(len(v), int)
            for c in range(near.shape[1]):
                q = self.x[t[near[:, c]]]
                Dm = np.stack([q[:, k] - q[:, 0] for k in (1, 2, 3)], 2)
                b = np.linalg.solve(Dm, (v - q[:, 0])[..., None])[..., 0]
                b = np.concatenate([1 - b.sum(1, keepdims=True), b], 1)
                w = b.min(1) > best
                best[w], wt[w], idx[w] = b.min(1)[w], b[w], near[w, c]
            self._emb[name] = (t[idx], wt)
        t, w = self._emb[name]
        return np.einsum("vk,vkd->vd", w, x[t])


def rot(axis, a):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def boundary(tet):
    f = np.concatenate([tet[:, [0, 2, 1]], tet[:, [0, 1, 3]], tet[:, [1, 2, 3]], tet[:, [0, 3, 2]]])
    key = np.sort(f, 1)
    _, first, n = np.unique(key, axis=0, return_index=True, return_counts=True)
    return f[first[n == 1]]


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)
