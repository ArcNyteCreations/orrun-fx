# SPDX-License-Identifier: GPL-3.0-or-later
"""Atlas shapes fitted inside another body (docs/plans/flesh-sim.md, step 3).

    python fit_atlas.py isa.zip atlas_skin.npz woman|heavy out.npz

The import rig lays one template on both bodies: its joints and skin points pair them up. Shapes are first posed joint by
joint, then warped smoothly until the skins agree; bones keep their shape (turned, moved and scaled as a whole)."""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experimental" / "flesh-arm"), str(ROOT / "experimental" / "flesh-shoulder"), str(ROOT / "packages/splatchar/src"), str(ROOT / "src")]
import splatchar.bodyrig as rig  # noqa: E402
import splatchar.bodyrig.fit as rig_fit  # noqa: E402
from build_arm import inside, load  # noqa: E402
from build_shoulder import BONES, NAMES  # noqa: E402
from splatchar.bodyrig.template import template  # noqa: E402

# the atlas' arms hang against its sides, so what belongs to the trunk must not follow the arm's skin, or the other way
ARM = ("brachialis", "biceps", "triceps", "humerus")
BOTH = ("deltoid", "pectoralis major", "supraspinatus", "infraspinatus", "subscapularis", "teres", "coracobrachialis")
HANDS = ("wrist", "thumb", "index", "middle", "ring", "pinky")


def measure(v, f, hands=True):
    """The template on a body. The atlas' fingers touch, so its hands are let off (they are out of scope)."""
    if hands:
        return rig.rig_mesh(v, f)
    own, gaps = rig_fit.fit, rig._hand_gaps

    def fit(*a, **k):
        r = own(*a, **k)
        r.notes.clear()
        return r

    try:
        rig_fit.fit, rig._hand_gaps = fit, lambda *a: {"left": 0.0}
        return rig.rig_mesh(v, f)
    finally:
        rig_fit.fit, rig._hand_gaps = own, gaps


class Spline:
    """A smooth 3D field through given shifts (biharmonic, with a little give for points that disagree)."""

    def __init__(self, c, shift, give=1e-3):
        n, self.c = len(c), c
        K = np.linalg.norm(c[:, None] - c[None], axis=2) - give * np.eye(n)
        P = np.c_[np.ones(n), c]
        self.w = np.linalg.solve(np.block([[K, P], [P.T, np.zeros((4, 4))]]), np.r_[shift, np.zeros((4, 3))])

    def __call__(self, p):
        return np.concatenate([np.linalg.norm(q[:, None] - self.c[None], axis=2) @ self.w[:-4] + np.c_[np.ones(len(q)), q] @ self.w[-4:]
                               for q in np.array_split(p, len(p) // 4000 + 1)])


class Warp:
    def __init__(self, a, b, centres=2500):
        t = template()
        self.W = t.dense_weights()
        hand = np.array([any(k in n for k in HANDS) for n in t.names])
        self.use = self.W[:, hand].sum(1) < 0.05
        scale = np.cbrt(np.maximum(b.sizes, 1e-3) / np.maximum(a.sizes, 1e-3))[:, None, None]
        R = b.bind[:, :3, :3] @ np.linalg.inv(a.bind[:, :3, :3])
        self.A = R * scale**3
        self.t = b.bind[:, :3, 3] - np.einsum("jab,jb->ja", self.A, a.bind[:, :3, 3])
        arm = self.W[:, np.array([n.startswith("l_") and ("uparm" in n or "lowarm" in n) for n in t.names])].sum(1)
        self.near = {}
        for part, w in (("both", self.use), ("arm", self.use & (arm > 0.5)), ("trunk", self.use & (arm < 0.3))):
            self.near[part] = cKDTree(a.skin[w]), np.nonzero(w)[0]
        posed = self.pose(a.skin[self.use])
        pick = trimesh.points.remove_close(posed, 0.012)[1]
        pick = np.random.default_rng(0).permutation(np.nonzero(pick)[0])[:centres] if pick.dtype == bool else pick[:centres]
        self.shift = Spline(posed[pick], b.skin[self.use][pick] - posed[pick])
        self.skin = b.skin[self.use][pick]
        self.gap = np.linalg.norm(b.skin[self.use] - posed, axis=1)
        self.left = np.linalg.norm(b.skin[self.use] - self(a.skin[self.use]), axis=1)

    def pose(self, p, part="both"):
        tree, idx = self.near[part]
        d, i = tree.query(p, 80)
        k = 1 / np.maximum(d, 1e-3) ** 2
        W = np.einsum("pk,pkj->pj", k / k.sum(1, keepdims=True), self.W[idx[i]])
        return np.einsum("pj,jab,pb->pa", W, self.A, p) + W @ self.t

    def __call__(self, p, part="both"):
        q = self.pose(p, part)
        return q + self.shift(q)


def whole(p, q):
    """The similarity that takes p nearest to q, and how far the rest is off."""
    a, b = p - p.mean(0), q - q.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * np.diag(D)).sum() / (a**2).sum()
    r = s * a @ (U @ D @ Vt).T + q.mean(0)
    return r, s, np.linalg.norm(r - q, axis=1)


def main(zip_, atlas, who, out):
    d = np.load(atlas)
    a = measure(d["v"].astype(float), d["f"], hands=False)
    m = np.load(ROOT / "tests/data/bodies/makehuman.npz")
    body, faces = m[f"{who}_points"].astype(float), m["faces"]
    b = measure(body, faces)
    w = Warp(a, b)
    print("skin gap mm after posing (median, 95 %%) %.1f %.1f, after the warp %.2f %.2f" % (*np.quantile(1e3 * w.gap, [0.5, 0.95]), *np.quantile(1e3 * w.left, [0.5, 0.95])))
    parts = load(zip_, [*BONES, *NAMES])
    skin, data = (body * 1e3, faces), {"skin": body, "faces": faces}
    pairs = []  # where the warp put a bone's points, and where the whole bone has them
    for name in [*BONES, *NAMES]:
        t = trimesh.Trimesh(*parts[name], process=True)
        if len(t.faces) > 6000:
            t = t.simplify_quadric_decimation(face_count=6000)
        p = np.asarray(t.vertices) * 1e-3 - [0, 0, float(d["floor"])]
        q = w(p, "arm" if any(k in name for k in ARM) else "both" if any(k in name for k in BOTH) else "trunk")
        if name in BONES:
            r, s, off = whole(p, q)
            pick = trimesh.points.remove_close(q, 0.008)[1]
            pairs.append((q[pick], r[pick] - q[pick]))
            q = r
            line = f"scale {s:.2f}, off the warp {1e3 * np.quantile(off, 0.95):.1f} mm"
        else:
            if isinstance(pairs, list):  # the muscles follow the whole bones; the skin stays where it is
                pairs = Spline(np.concatenate([w.skin, *[k for k, _ in pairs]]), np.concatenate([0 * w.skin, *[k for _, k in pairs]]))
            q = q + pairs(q)
            va, vb = (abs(trimesh.Trimesh(k, t.faces, process=False).volume) for k in (p, q))
            line = f"volume x{vb / va:.2f}"
        print(f"{name}: {100 * inside(skin, q * 1e3).mean():.1f} % inside, {line}")
        data[name + "|v"], data[name + "|f"] = q.astype(np.float32), np.asarray(t.faces, np.int32)
    np.savez_compressed(out, **data)


if __name__ == "__main__":
    main(*sys.argv[1:5])
