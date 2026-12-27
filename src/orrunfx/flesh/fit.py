# SPDX-License-Identifier: GPL-3.0-or-later
"""Real bones and muscles fitted inside a character's body (docs/plans/flesh-sim.md, step 3).

The import rig lays one template on the atlas body and on the character: a point of the template names the same spot on
both. Shapes are posed joint by joint, then warped smoothly until the skins agree. Bones keep their shape (turned, moved and
scaled as a whole), and the muscles follow them there. Nobody places a point by hand."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.spatial import KDTree

from .atlas import Atlas, atlas
from .breast import Chest
from .elbow import fit_arm, sits
from .geom import inside, sample, thin, volume
from .shapes import ARM_BONES, ARM_END, BONES, MUSCLES, WHOLE, follows

HANDS = ("wrist", "thumb", "index", "middle", "ring", "pinky")
LEGS = ("upleg", "lowleg", "foot", "talocrural", "subtalar", "transversetarsal", "ball")
CENTRES = 2500  # skin points that guide the warp
NEAR = 1200  # points that guide one muscle


@dataclass
class Fitted:
    shapes: dict  # name -> (vertices [m], faces) inside the body
    skin: np.ndarray  # the template's points laid on the body
    bind: np.ndarray  # the template's joints there
    report: dict = field(default_factory=dict)  # name -> (share inside the skin, volume or size against the atlas)
    gap_mm: float = 0.0  # median distance between the two skins after the warp


class Spline:
    """A smooth 3D field through given shifts (biharmonic, with a little give for points that disagree)."""

    def __init__(self, c, shift, give=1e-3):
        n, self.c = len(c), c
        K = _dist(c, c) - give * np.eye(n)
        P = np.c_[np.ones(n), c]
        self.w = np.linalg.solve(np.block([[K, P], [P.T, np.zeros((4, 4))]]), np.r_[shift, np.zeros((4, 3))])

    def __call__(self, p):
        return np.concatenate([_dist(q, self.c) @ self.w[:-4] + np.c_[np.ones(len(q)), q] @ self.w[-4:]
                               for q in np.array_split(p, len(p) // 4000 + 1)])


def _dist(a, b):
    from scipy.spatial.distance import cdist

    return cdist(a, b)


class Warp:
    """Atlas points taken into the body."""

    def __init__(self, a: Atlas, skin, bind, sizes):
        from ..character.core.bodyrig.template import template

        t = template()
        self.W = t.dense_weights()
        hand = np.array([any(k in n for k in HANDS) and "twist" not in n for n in t.names])  # the twist joint is the forearm's
        use = self.W[:, hand].sum(1) < 0.1
        R = bind[:, :3, :3] @ np.linalg.inv(a.bind[:, :3, :3])
        self.A = R * (np.maximum(sizes, 1e-3) / np.maximum(a.sizes, 1e-3))[:, None, None]
        self.t = bind[:, :3, 3] - np.einsum("jab,jb->ja", self.A, a.bind[:, :3, 3])
        # the atlas' arms hang against its sides and its thighs touch: what belongs to one part must not follow another's skin
        arm, leg = ({k: self.W[:, np.array([n.startswith(k[0] + "_") and any(q in n for q in names) for n in t.names])].sum(1) for k in ("left", "right")}
                    for names in (("uparm", "lowarm"), LEGS))
        off = (arm["left"] < 0.3) & (arm["right"] < 0.3)
        masks = {"all": use, "trunk": use & off}
        for k, other in (("left", "right"), ("right", "left")):
            masks |= {f"{k} arm": use & (arm[k] > 0.5), f"{k} leg": use & (leg[k] > 0.5), f"{k} hip": use & off & (leg[other] < 0.3),
                      f"{k} shoulder": use & (arm[other] < 0.3) & (leg[k] + leg[other] < 0.3)}
        self.near = {part: (KDTree(a.skin[w]), np.nonzero(w)[0]) for part, w in masks.items()}
        posed, goal = self.pose(a.skin[use]), skin[use]
        pick = np.random.default_rng(0).permutation(thin(posed, 0.012))[:CENTRES]
        self.shift = Spline(posed[pick], goal[pick] - posed[pick])
        self.skin = goal[pick]
        self.left = np.linalg.norm(goal - (posed + self.shift(posed)), axis=1)

    def pose(self, p, part="all"):
        tree, idx = self.near[part]
        d, i = tree.query(p, 80)
        k = 1 / np.maximum(d, 1e-3) ** 2
        near = sp.csr_matrix(((k / k.sum(1, keepdims=True)).ravel(), idx[i].ravel(), np.arange(0, i.size + 1, 80)), shape=(len(p), len(self.W)))
        W = near @ self.W
        return np.einsum("pab,pb->pa", (W @ self.A.reshape(-1, 9)).reshape(-1, 3, 3), p) + W @ self.t

    def __call__(self, p, part="all"):
        q = self.pose(p, part)
        return q + self.shift(q)


def whole(p, q):
    """The turn, move and scale that take p nearest to q, applied to p; and the scale."""
    a, b = p - p.mean(0), q - q.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * np.diag(D)).sum() / (a**2).sum()
    return s * a @ (U @ D @ Vt).T + q.mean(0), s


def arm_joints(rigged) -> tuple[dict, dict]:
    """Where the shoulders and elbows of a body the import rig measured really are: joint -> the point its fitted bones turn
    about. The rig's own are guessed from the skin, about 30 mm off. And how its forearms lie in the skin (``elbow.sits``)."""
    from .elbow import middle
    from .tissue import ball_of

    a, out, bones = atlas(), {}, {}
    w = Warp(a, rigged.skin, rigged.bind, rigged.sizes)
    for side in ("left", "right"):
        S = side.title()
        blade = whole(a.shapes[f"{S} scapula"][0], w(a.shapes[f"{S} scapula"][0], follows(f"{S} scapula")))[0]
        laid = fit_arm(side, {n: w(a.shapes[n][0], follows(n)) for n in ARM_BONES if n.startswith(S)})
        bones |= {n: v for n, (v, _size) in laid.items()}
        arm = bones[f"{S} humerus"]
        out[f"{side[0]}_uparm"] = ball_of((arm, a.shapes[f"{S} humerus"][1]), sample((blade, a.shapes[f"{S} scapula"][1]), 12000))[0]
        out[f"{side[0]}_lowarm"] = middle(side, arm)
    return out, sits(bones, rigged.skin, rigged.skin_faces, rigged.joints, rigged.bind)


def leg_joints(rigged) -> dict:
    """Where the hips and knees of a body the import rig measured really are: joint -> the middle of its thigh bone's ball, and of the
    round its shin rolls on. The rig's own knee lies under the kneecap, 35 mm too far forward, and its hip 20 mm too far in: a shin that
    turns there leaves the thigh behind in a squat, and the kneecap comes out of the skin."""
    from .pose import knee_of
    from .tissue import ball_of

    a, out = atlas(), {}
    w = Warp(a, rigged.skin, rigged.bind, rigged.sizes)
    girdle = next(g for g in WHOLE.values() if "Left hip bone" in g)
    laid = whole(np.concatenate([a.shapes[n][0] for n in girdle]), np.concatenate([w(a.shapes[n][0], follows(n)) for n in girdle]))[0]
    hips = dict(zip(girdle, np.split(laid, np.cumsum([len(a.shapes[n][0]) for n in girdle])[:-1]), strict=True))
    for side in ("left", "right"):
        S = side.title()
        thigh, f = a.shapes[f"{S} femur"]
        thigh = whole(thigh, w(thigh, follows(f"{S} femur")))[0]
        hip = ball_of((thigh, f), sample((hips[f"{S} hip bone"], a.shapes[f"{S} hip bone"][1]), 12000))[0]
        out |= {f"{side[0]}_upleg": hip, f"{side[0]}_lowleg": knee_of(thigh, hip)}
    return out


def fit(points, faces, rigged=None, log=None) -> Fitted:
    """Bones and muscles inside a body: ``points`` (n, 3) metres, Z up, facing -Y, feet on the ground; ``faces`` (m, 3).
    ``rigged``: the import rig's result for this body, when the caller has it. Raises ``NotABody`` for anything else."""
    from ..character.core.bodyrig import rig_mesh

    say = log or (lambda s: None)
    points, faces = np.asarray(points, float), np.asarray(faces)
    a = atlas()
    if rigged is None:
        say("Measuring the body")
        rigged = rig_mesh(points, faces)
    say("Laying the bones and muscles in the body")
    w = Warp(a, rigged.skin, rigged.bind, rigged.sizes)
    new, report = {}, {}
    for name in [*BONES, *MUSCLES]:
        rest = a.shapes[name][0]
        new[name] = w(rest, follows(name))
        if name in ARM_END:
            bone, part, reach = ARM_END[name]
            k = np.clip(1 - KDTree(a.shapes[bone][0]).query(rest)[0] / reach, 0, 1)
            new[name] += (k * k * (3 - 2 * k))[:, None] * (w(rest, part) - new[name])

    # bones stay whole, and the muscles follow them there; the skin stays where it is
    say("Keeping the bones in shape")
    grouped = {n for g in WHOLE.values() for n in g}
    at, by, scale = [w.skin], [0 * w.skin], {}
    arms = {}
    for side in ("left", "right"):
        arms |= fit_arm(side, {n: new[n] for n in ARM_BONES if n.startswith(side.title())})
    for g in [*WHOLE.values(), *([n] for n in BONES if n not in grouped)]:
        q = np.concatenate([new[n] for n in g])
        if g[0] in arms:  # bones of one joint: each alone, they would go into each other
            r, s = arms[g[0]]
        else:
            r, s = whole(np.concatenate([a.shapes[n][0] for n in g]), q)
        pick = thin(q, 0.008)
        at.append(q[pick])
        by.append(r[pick] - q[pick])
        for n, k in zip(g, np.split(r, np.cumsum([len(new[n]) for n in g])[:-1]), strict=True):
            new[n], scale[n] = k, float(s)
    at, by = np.concatenate(at), np.concatenate(by)
    say("Fitting the muscles to the bones")
    for n in MUSCLES:
        near = np.argpartition(KDTree(new[n]).query(at)[0], NEAR)[:NEAR]
        new[n] = new[n] + Spline(at[near], by[near])(new[n])
        f = a.shapes[n][1]
        scale[n] = float(volume(new[n], f) / volume(a.shapes[n][0], f))
    for n, q in Chest({n: (q, a.shapes[n][1]) for n, q in new.items()}, points, faces).flatten().items():
        new[n] = q
        scale[n] = float(volume(q, a.shapes[n][1]) / volume(a.shapes[n][0], a.shapes[n][1]))
    for n, q in new.items():
        report[n] = (float(inside((points, faces), q).mean()), scale[n])
    return Fitted({n: (q, a.shapes[n][1]) for n, q in new.items()}, rigged.skin, rigged.bind, report, 1e3 * float(np.median(w.left)))
