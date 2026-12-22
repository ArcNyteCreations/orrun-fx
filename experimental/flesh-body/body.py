# SPDX-License-Identifier: GPL-3.0-or-later
"""The solver model of a fitted body's tissue (build_body.py) and test poses for it."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "flesh-arm"), str(HERE.parents[1] / "src")]
from arm import BELLY, FAT, MUSCLE, PASSIVE, PULL, SHORTEST, rot, smooth  # noqa: E402

from orrunfx.solid.model import SolidModel  # noqa: E402

GAP, INSET = 0.002, 0.004  # [m] two touching skins open this much each; the solid bones sit this far inside the real ones
EDGE = 99


def rest_sheet(z, skin):
    """tri_p rows of a skin sheet at rest."""
    e1, e2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    u = e1 / np.linalg.norm(e1, axis=1)[:, None]
    v = np.cross(n / ln[:, None], u)
    D = np.stack([(e1 * u).sum(1), (e2 * u).sum(1), (e1 * v).sum(1), (e2 * v).sum(1)], 1).reshape(-1, 2, 2)
    return np.concatenate([np.linalg.inv(D).reshape(-1, 4), 0.5 * ln[:, None], np.tile([skin, skin, 0.0], (len(z), 1))], 1).astype(np.float32)


class Body:
    def __init__(self, path, bulk=1.0e6, skin=300.0, contact=True):
        self.d = d = dict(np.load(path))
        self.groups_ = [str(g) for g in d["groups"]]
        self.names = [str(n) for n in d["names"]]
        self.x = x = d["x"].astype(np.float64) + GAP * d["apart"]
        self.carry, self.hold = d["carry"].astype(np.float64), d["hold"].astype(int)
        h = np.where(self.hold == EDGE, 0, self.hold)[d["tet"]]
        held = (self.hold > 0)[d["tet"]].all(1)
        # joint space: a piece held by two bones slides in life, so it is left out instead of being crushed between them
        live = ~held & (np.where(h > 0, h, 999).min(1) >= h.max(1))
        self.tet, self.muscle, fill = d["tet"][live], d["muscle"][live].astype(int), d["fill"][live].astype(np.float64)
        m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.add_tets(x, self.tet, 1050.0, FAT + fill * (MUSCLE - FAT), bulk)
        w = np.nonzero((self.muscle >= 0) & (np.linalg.norm(d["fibre"][live], axis=1) > 0.5))[0]
        s = d["along"][live][w].astype(np.float64)
        belly = smooth((np.minimum(s, 1 - s) - BELLY[0]) / (BELLY[1] - BELLY[0]))
        m.set_fibres(w, d["fibre"][live][w], self.muscle[w], PULL * belly * fill[w], SHORTEST, PASSIVE * fill[w])
        m.tet_f = m.tet_f.astype(np.float32)
        m.mass[self.hold > 0] = 0.0
        m.gravity = (0.0, 0.0, 0.0)
        m.self_contact, m.radius = contact, 0.001
        m.contact_rest = x + 0.03 * d["apart"]
        used = np.zeros(len(x), bool)
        used[self.tet] = True
        self.used = used
        tri = d["tri"]
        self.tri = tri[(self.hold[tri] == 0).any(1) & used[tri].all(1)]
        if contact:
            m.tri, m.tri_p = self.tri.astype(np.int32), rest_sheet(x[self.tri], skin)
        self.m, self.groups = m, int(self.muscle[w].max()) + 1
        self.parts = {}
        for k in self.names:
            self.parts[k] = d[k + "|v"].astype(np.float64)
        # long bones whose round end lies among the tissue: solid to it, so muscles slide over them instead of sinking in
        pts, tris, of, n = [], [], [], 0
        lo, hi = x.min(0), x.max(0)
        for side in ("left", "right"):
            for part, name in (("humerus", "humerus"), ("thigh", "femur")):
                c = d[f"ball {side} {part}"][:3]
                if (c > lo).all() and (c < hi).all():
                    v, f = d[f"{side.title()} {name}|v"].astype(np.float64), d[f"{side.title()} {name}|f"]
                    nf, vn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), np.zeros_like(v)
                    for k in range(3):
                        np.add.at(vn, f[:, k], nf)
                    pts.append(v - INSET * vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None])
                    tris.append(f + n)
                    of.append(np.full(len(v), self.groups_.index(f"{side} {part}")))
                    n += len(v)
        self.bone_pts, self.bone_tris, self.bone_of = (np.concatenate(k) for k in (pts, tris, of)) if n else (None, None, None)

    def posed(self, B):
        """Every node as the bones carry it; B: part -> (turn, shift), parts left out stand still."""
        out = np.zeros_like(self.x)
        for i, g in enumerate(self.groups_):
            w = self.carry[:, i, None]
            if w.any():
                R, t = B.get(g, (np.eye(3), np.zeros(3)))
                out += w * (self.x @ R.T + t)
        return out

    def bone(self, B):
        out = self.bone_pts.copy()
        for i in np.unique(self.bone_of):
            R, t = B.get(self.groups_[i], (np.eye(3), np.zeros(3)))
            out[self.bone_of == i] = self.bone_pts[self.bone_of == i] @ R.T + t
        return out

    def raised(self, side, turn, axis, roll=0.0):
        """The arm lifted by ``turn`` [rad] about ``axis``: a third by the blade in its own plane, the rest in the socket."""
        d, S = self.d, side.title()
        sign = 1.0 if side == "left" else -1.0
        cl, sc = d[f"{S} clavicle|v"].astype(float), d[f"{S} scapula|v"].astype(float)
        o = sign * cl[:, 0]
        inner, outer = cl[o < o.min() + 0.012].mean(0), cl[o > o.max() - 0.012].mean(0)
        blade = sc[sc[:, 2] < sc[:, 2].min() + 0.09]
        flat = np.linalg.svd(blade - blade.mean(0), full_matrices=False)[2][2]
        Rc = rot(np.array([0.0, 1.0, 0.0]), -0.2 * sign * turn)
        Rs = rot(flat * np.sign(flat[1]), -sign * turn / 3)
        ball = d[f"ball {side} humerus"][:3].astype(float)
        long = d[f"joint {side} forearm"].astype(float) - ball
        Rh = rot(np.asarray(axis, float), -sign * turn) @ rot(long / np.linalg.norm(long), sign * roll)
        outer2 = inner + Rc @ (outer - inner)
        ball2 = outer2 + Rs @ (ball - outer)
        arm = (Rh, ball2 - Rh @ ball)
        return {f"{side} clavicle": (Rc, inner - Rc @ inner), f"{side} scapula": (Rs, outer2 - Rs @ outer),
                f"{side} humerus": arm, f"{side} forearm": arm, f"{side} hand": arm}

    def hang(self, side):
        """How far the arm already stands out from the body [rad]."""
        a = self.d[f"joint {side} forearm"].astype(float) - self.d[f"ball {side} humerus"][:3]
        return float(np.arctan2(abs(a[0]), -a[2]))

    def activation(self, a):
        """a: muscle name part -> 0..1"""
        return np.array([max([v for k, v in a.items() if k in n], default=0.0) for n in self.names[: self.groups]], np.float32)

    def J(self, x):
        e = lambda p: np.stack([p[self.tet[:, k]] - p[self.tet[:, 0]] for k in (1, 2, 3)], 2)  # noqa: E731
        return np.linalg.det(e(x)) / np.linalg.det(e(self.x))

    def skin_stretch(self, x):
        ar = lambda p: np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)  # noqa: E731
        return ar(x[self.tri]) / ar(self.x[self.tri])
