# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the atlas' forearms fit the rig's template.

The atlas stands with its palms forward and its fingers touching; the template, and the bodies we import, with the thumbs forward.
So the forearm is first turned as a real one turns: the radius around the ulna, the muscles and the skin between them along. And
because the template's hands cannot be laid on fingers that touch (build.py), they had slid 40 mm down: the wrists landed among the
knuckles and every body got forearm bones that much too short. The wrists are put on the atlas' own and the forearms laid again.

    python scripts/flesh_atlas/forearm.py <isa_BP3D_4.0_obj_99.zip> <atlas_bp3d.npz as build.py measured it>"""

import sys

import numpy as np
import warp as wp
from atlas_skin import closed_skin
from bp3d import load
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from orrunfx.character.core.bodyrig.register import bone_sizes
from orrunfx.character.core.bodyrig.template import template

from orrunfx.flesh.geom import inside, sample
from orrunfx.flesh.shapes import ARM

HAND = ("wrist", "thumb", "index", "middle", "ring", "pinky")
TURN = np.radians(95.0)  # palms forward to thumbs forward
STEP = 0.005  # [m] of the lattice the flesh is turned with
BULK = 20.0  # how much harder flesh is to squeeze than to shear


class Forearm:
    def __init__(self, zip_, side: str, floor: float, shapes: dict):
        S = side.title()
        self.side, self.S = side, S
        arm, ulna, radius = (sample(shapes[f"{S} {b}"], 20000) for b in ("humerus", "ulna", "radius"))
        middle = lambda q: 0.5 * (q.min(0) + q.max(0))  # noqa: E731
        r, u = shapes[f"{S} radius"][0], shapes[f"{S} ulna"][0]
        self.head = middle(r[r[:, 2] > r[:, 2].max() - 0.008])  # the radius turns on the ulna about the line from here ...
        self.foot = middle(u[u[:, 2] < u[:, 2].min() + 0.012])  # ... to here
        self.still, self.turning = KDTree(np.concatenate([arm, ulna])), KDTree(radius)
        names = [f"{S} {n}" for n in ("capitate", "third metacarpal bone", "second metacarpal bone", "fifth metacarpal bone")]
        got = load(zip_, names)
        cap, mid, index, little = (got[n][0] * 1e-3 - [0, 0, floor] for n in names)
        way = np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]
        t = cap @ (way * np.sign(way @ (mid.mean(0) - cap.mean(0))))
        self.wrist = self.spun(cap[t < t.min() + 0.006].mean(0)[None])[0]  # the head of the capitate: a hand turns about it
        across = self.spun(np.stack([index.mean(0), little.mean(0)]))
        self.across = across[0] - across[1]  # to the thumb's side

    def _first(self, p) -> np.ndarray:
        """A first guess of where points go: each turns by its share, between the still bones and the turning one."""
        t = self.along(p)
        a, b = self.still.query(p)[0] ** 2, self.turning.query(p)[0] ** 2
        share = np.maximum(a / (a + b + 1e-12), _ease((t - 0.85) / 0.15)) * _ease((t + 0.08) / 0.16)
        return self.spun(p, share)

    def along(self, p) -> np.ndarray:
        d = self.foot - self.head
        return (p - self.head) @ d / (d @ d)

    def spun(self, p, share=1.0) -> np.ndarray:
        """Points turned about the forearm's line, by all of TURN or a share of it each."""
        d = (self.foot - self.head) / np.linalg.norm(self.foot - self.head)
        angle = np.broadcast_to(share, len(p)) * TURN * (1 if self.side == "left" else -1)
        return Rotation.from_rotvec(angle[:, None] * d).apply(p - self.head) + self.head

    def settle(self, shapes: dict, body) -> None:
        """Flesh keeps its volume: a lattice through the forearm is relaxed as soft rubber round its bones (stable neo-Hookean),
        with air as next to nothing, so that the turned muscles bulge instead of shrinking."""
        bones = [shapes[f"{self.S} {b}"] for b in ("humerus", "ulna", "radius")]
        meat = np.concatenate([shapes[n][0] for n in ARM if self.side in n.lower()] + [v for v, _ in bones])
        meat = meat[(self.along(meat) > -0.35) & (self.along(meat) < 1.2)]
        lo = meat.min(0) - 0.024
        n = np.ceil((meat.max(0) + 0.024 - lo) / STEP).astype(int) + 1
        x = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * STEP + lo
        at = lambda i, j, k: (i * n[1] + j) * n[2] + k  # noqa: E731
        c = np.stack(np.meshgrid(*[np.arange(k - 1) for k in n], indexing="ij"), -1).reshape(-1, 3)
        corner = lambda d: at(*(c + d).T)  # noqa: E731
        tets = np.concatenate([np.stack([corner((0, 0, 0)), corner(np.eye(3, dtype=int)[p]), corner(np.eye(3, dtype=int)[p] + np.eye(3, dtype=int)[q]), corner((1, 1, 1))], 1)
                               for p in range(3) for q in range(3) if p != q])
        mid = x[tets].mean(1)
        flesh = (KDTree(meat).query(mid)[0] < 0.012) & inside((body[0], body[1][:, ::-1]), mid)  # the closed skin faces inward
        t = self.along(x)
        spin = inside(bones[2], x) | (t > 1.02)
        hold = spin | inside(bones[0], x) | inside(bones[1], x) | (t < -0.3)
        y = self._first(x)
        y[hold] = np.where(spin[:, None], self.spun(x), x)[hold]
        inv = np.linalg.inv(np.swapaxes(x[tets[:, 1:]] - x[tets[:, :1]], 1, 2))
        shape, volume = np.where(flesh, 1.0, 0.02), np.where(flesh, BULK, 0.02)
        free, at_ = np.nonzero(~hold)[0], y.copy()

        fixed = [wp.array(q, dtype=d, device="cpu") for q, d in ((tets.astype(np.int32), wp.vec4i), (inv, wp.mat33d), (shape, wp.float64), (volume, wp.float64))]

        def energy(k):
            at_[free] = k.reshape(-1, 3)
            e, g = wp.zeros(1, wp.float64, device="cpu"), wp.zeros(len(x), wp.vec3d, device="cpu")
            wp.launch(_rubber, len(tets), [wp.array(at_, dtype=wp.vec3d, device="cpu"), *fixed], [e, g], device="cpu")
            return float(e.numpy()[0]) * 1e-3, g.numpy()[free].ravel() * 1e-3

        r = minimize(energy, y[free].ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 600, "maxfun": 700, "maxcor": 12})
        at_[free] = r.x.reshape(-1, 3)
        F = np.swapaxes(at_[tets[:, 1:]] - at_[tets[:, :1]], 1, 2) @ inv
        print(self.side, "relaxed in", r.nit, "steps; volume of the flesh, 1st to 99th percentile:", np.quantile(np.linalg.det(F)[flesh], [0.01, 0.5, 0.99]).round(2))
        self.map = RegularGridInterpolator([lo[a] + STEP * np.arange(n[a]) for a in range(3)], (at_ - x).reshape(*n, 3), bounds_error=False, fill_value=0.0)

    def turned(self, p) -> np.ndarray:
        """Points of the arm where they are with the thumb forward."""
        p = np.asarray(p, float)
        return np.where((self.along(p) > 1.02)[:, None], self.spun(p), p + self.map(p))


@wp.kernel
def _rubber(x: wp.array(dtype=wp.vec3d), tets: wp.array(dtype=wp.vec4i), inv: wp.array(dtype=wp.mat33d), shape: wp.array(dtype=wp.float64),
            volume: wp.array(dtype=wp.float64), energy: wp.array(dtype=wp.float64), slope: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    t, m, k = tets[i], shape[i], volume[i]
    F = wp.matrix_from_cols(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]) @ inv[i]
    a, b, c = wp.vec3d(F[0, 0], F[1, 0], F[2, 0]), wp.vec3d(F[0, 1], F[1, 1], F[2, 1]), wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    off = wp.determinant(F) - wp.float64(1.0) - m / k
    energy[0] += wp.float64(0.5) * (m * (wp.ddot(F, F) - wp.float64(3.0)) + k * off * off)
    g = (F * m + wp.matrix_from_cols(wp.cross(b, c), wp.cross(c, a), wp.cross(a, b)) * (k * off)) @ wp.transpose(inv[i])
    for j in range(3):
        col = wp.vec3d(g[0, j], g[1, j], g[2, j])
        slope[t[j + 1]] += col
        slope[t[0]] -= col


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def turn(zip_, floor: float, shapes: dict, body):
    """(the shapes with their forearms turned, the two forearms)"""
    arms, out = [Forearm(zip_, s, floor, shapes) for s in ("left", "right")], dict(shapes)
    for a in arms:
        a.settle(shapes, body)
        out[f"{a.S} radius"] = (a.spun(shapes[f"{a.S} radius"][0]), shapes[f"{a.S} radius"][1])
        for n in (n for n in ARM if a.side in n.lower()):
            out[n] = (a.turned(shapes[n][0]), shapes[n][1])
    return out, arms


def _round(p, elbow, wrist, across):
    """Points about the line from elbow to wrist: (how far along it, 1 at the wrist; angle from the thumb's side; distance)."""
    d = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    u = across - (across @ d) * d
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    q = p - elbow
    return q @ d / np.linalg.norm(wrist - elbow), np.arctan2(q @ v, q @ u), np.hypot(q @ u, q @ v), (d, u, v)


def lay(skin, bind, arms, body):
    """(skin, bind, sizes) of the template with its forearms laid again on ``body`` (the atlas skin's points), between the elbow
    as measured and the atlas' own wrist: by the measured place near the elbow, by the template's own from the middle on."""
    t, skin, bind = template(), skin.copy(), bind.copy()
    names, W = list(t.names), t.dense_weights()
    for arm in arms:
        s = arm.side[0] + "_"
        own = lambda keys, s=s: np.array([n.startswith(tuple(s + k for k in keys)) for n in names])  # noqa: E731
        at = lambda b, n, s=s: b[names.index(s + n), :3, 3].copy()  # noqa: E731
        elbow, old, first = at(bind, "lowarm"), at(bind, "wrist"), at(t.bind, "lowarm")
        limb = W[:, own(("lowarm", *HAND))].sum(1) > 0.5
        t0, a0, r0, f0 = _round(t.points[limb], first, at(t.bind, "wrist"), at(t.bind, "index1") - at(t.bind, "pinky1"))
        t1, a1, _r, _f = _round(skin[limb], elbow, old, arm.across)
        tb, ab, rb, f1 = _round(arm.turned(body[np.linalg.norm(body - elbow, axis=1) < 0.4]), elbow, arm.wrist, arm.across)
        near = (rb < 0.075) & (tb > -0.1) & (tb < 1.3)
        k = _ease((t0 - 0.4) / 0.3)
        go = t1 + k * (t0 - t1)
        turn_ = a1 + k * ((a0 - a1 + np.pi) % (2 * np.pi) - np.pi)
        key = lambda x, a: np.c_[x * np.linalg.norm(arm.wrist - elbow), 0.03 * np.cos(a), 0.03 * np.sin(a)]  # noqa: E731, B023
        gap, i = KDTree(key(tb, ab)[near]).query(key(go, turn_), 6)
        w = 1 / np.maximum(gap, 1e-4)
        r = (w * rb[near][i]).sum(1) / w.sum(1)
        d, u, v = f1
        new = elbow + (go * np.linalg.norm(arm.wrist - elbow))[:, None] * d + r[:, None] * (np.cos(turn_)[:, None] * u + np.sin(turn_)[:, None] * v)
        blend = _ease(t1 / 0.15)[:, None]
        skin[limb] = skin[limb] * (1 - blend) + new * blend
        # the hand goes along as the template has it: nothing is fitted to it
        R = np.stack(f1, 1) @ np.stack(f0, 1).T
        for j in np.nonzero(own(HAND))[0]:
            bind[j, :3, :3] = R @ t.bind[j, :3, :3]
            bind[j, :3, 3] = arm.wrist + R @ (t.bind[j, :3, 3] - at(t.bind, "wrist"))
        for j in np.nonzero(own(("lowarm",)))[0]:
            bind[j, :3, 3] += np.clip((bind[j, :3, 3] - elbow) @ (old - elbow) / ((old - elbow) @ (old - elbow)), 0, 1) * (arm.wrist - old)
    return skin, bind, bone_sizes(t, bind[:, :3, 3], skin)


def main(zip_, measured) -> None:
    from orrunfx.flesh.atlas import DATA, _unpack, pack

    with np.load(measured) as z:
        d = {k: z[k] for k in z.files}
    shapes = _unpack(d, [k[:-2] for k in d if k.endswith("|v")])
    v, f, floor = closed_skin(zip_)
    shapes, arms = turn(zip_, floor, shapes, (v, f))
    skin, bind, sizes = lay(d["skin"].astype(float), d["bind"], arms, v)
    np.savez_compressed(DATA / "atlas_bp3d.npz", **pack(shapes, d["lo"], float(d["span"])), skin=skin.astype(np.float32), bind=bind, sizes=sizes)


if __name__ == "__main__":
    main(*sys.argv[1:3])
