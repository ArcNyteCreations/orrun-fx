# SPDX-License-Identifier: GPL-3.0-or-later
"""The anatomy under a character's skin, for the FLESH screen's layers: real bones where the rig puts them, and the
muscles and fat between them and the simulated skin: muscles go with the bones deep down and with the skin near it, and never
show through the fat. How muscles bulge shows in the skin, not here."""

from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree

from . import setup
from .breast import Chest
from .bust import GROIN
from .groin import Groin
from .model import skinned
from .pose import BonePose, carried
from .shapes import BONES, MUSCLES, PARTS, PASSIVE, of_bone
from .tissue import ball_of

UNDER = 0.003  # [m] fat starts this far under the skin
COVER = 0.003  # [m] fat over a muscle or bone that lies right under the skin
NEAR = 3  # skin points a muscle point goes with
SLID = 0.08  # [m] a skin point this far off at rest is another part of the body
SINK = 0.03  # [m] a breast's edge dives this deep, so it ends in the chest and not in the air
BARE = ("head", "jaw", "eye", "neck", "wrist", "thumb", "index", "middle", "ring", "pinky", "foot", "talocrural", "subtalar", "transverse", "ball")


def _join(shapes: dict, names) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shapes as one mesh: points, triangles, and which name each point is of."""
    v, f, of, n = [], [], [], 0
    for i, k in enumerate(names):
        p, t = shapes[k]
        v.append(p)
        f.append(t + n)
        of.append(np.full(len(p), i))
        n += len(p)
    return np.concatenate(v), np.concatenate(f).astype(np.int32), np.concatenate(of)


class Anatomy:
    """``at(world)`` gives {"bones" | "muscles" | "fat" | "breasts": points}; ``tris`` the triangles, ``names`` and ``of``
    what was picked."""

    def __init__(self, ch, package: str):
        shapes = setup.shapes_of(setup.fitted(ch, package))
        self.names = {"bones": list(BONES), "muscles": [m for m in MUSCLES if not any(p in m.lower() for p in PASSIVE)]}
        self.rest, self.tris, self.of = {}, {}, {}
        for k, names in self.names.items():
            self.rest[k], self.tris[k], self.of[k] = _join(shapes, names)
        balls = {}
        for s in ("left", "right"):
            S = s.title()
            balls[f"{s} humerus"] = np.r_[ball_of(shapes[f"{S} humerus"], shapes[f"{S} scapula"][0])]
            balls[f"{s} thigh"] = np.r_[ball_of(shapes[f"{S} femur"], shapes[f"{S} hip bone"][0])]
        self.pose = BonePose(shapes, ch.skeleton.joints, ch.skeleton.bind, balls)
        part = np.array([PARTS.index(of_bone(b)) for b in BONES])
        self.carry = {"bones": np.eye(len(PARTS))[part[self.of["bones"]]]}
        d, i = KDTree(self.rest["bones"]).query(self.rest["muscles"], 24)
        w = 1 / np.maximum(d, 2e-3) ** 2
        W = np.einsum("pk,pkg->pg", w, self.carry["bones"][i])
        self.carry["muscles"] = W / W.sum(1, keepdims=True)
        self._fat(ch, shapes)
        ends = self.ends = np.unique(self.faces)
        self.under, n, fat = {}, self._normals(self.skin), np.isin(np.arange(len(self.skin)), self.tris["fat"])
        for k in ("bones", "muscles"):
            far, j = KDTree(self.skin[ends]).query(self.rest[k], NEAR)
            j = ends[j]
            other = np.einsum("pkc,pc->pk", n[j], n[j[:, 0]]) < 0.5  # deep in the body: skin on the far side of it
            w = np.where(other, 0, 1 / np.maximum(far, 1e-3) ** 2)
            j = np.where(other, j[:, :1], j)
            deep = d[:, 0] / np.maximum(d[:, 0] + far[:, 0], 1e-6) if k == "muscles" else np.zeros(len(far))
            self.under[k] = j, w / w.sum(1, keepdims=True), deep, fat[j[:, 0]]  # deep: 0 at the bone .. 1 at the skin; no fat on head, hands and feet

    def _fat(self, ch, shapes) -> None:
        import scipy.sparse as sp

        b = ch.body
        self.skin, self.faces = np.asarray(b.points, float), setup.triangles(ch)
        n = len(self.skin)
        self.W = np.zeros((n, len(ch.skeleton.joints)))
        for c in range(np.shape(b.joint_indices)[1]):
            np.add.at(self.W, (np.arange(n), np.asarray(b.joint_indices)[:, c]), np.asarray(b.joint_weights, float)[:, c])
        self.W /= np.maximum(self.W.sum(1, keepdims=True), 1e-12)
        self.inv = np.linalg.inv(np.asarray(ch.skeleton.bind, float))
        f = self.faces
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.smooth = 0.5 * sp.eye(n) + sp.diags(0.5 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        bare = np.array([any(k in j.lower() for k in BARE) for j in ch.skeleton.joints])
        on = self.W[:, bare].sum(1) < 0.5
        self.tris["fat"] = f[on[f].all(1)]
        self.breasts = Chest(shapes, self.skin, f).breasts
        front = -self._normals(self.skin)[:, 1] > -0.2
        near = [q.near(self.skin) * front for q in self.breasts]
        low = Groin(shapes, self.skin, f).near(self.skin, e)
        if low.any():
            near.append(low)
        near = np.array(near).reshape(-1, n)
        self.over = near.max(0) if len(near) else np.zeros(n)
        self.tris["breasts"] = f[(self.over[f] > 0).any(1)]
        self.names |= {"fat": ["Body fat"], "breasts": [f"{q.side.title()} breast" for q in self.breasts] + [GROIN] * bool(low.any())}
        self.of |= {"fat": np.zeros(n, int), "breasts": near.argmax(0) if len(near) else np.zeros(n, int)}

    def grow(self, parts: dict) -> None:
        """Muscles drawn as thick as their own size makes them."""
        self.thick = np.array([parts.get(n, {}).get("size", 1.0) for n in self.names["muscles"]])
        if not hasattr(self, "across"):
            p, of = self.rest["muscles"], self.of["muscles"]
            self.usual, self.across = p, np.zeros_like(p)
            for i in range(len(self.names["muscles"])):  # from its long axis outwards
                w = of == i
                v = p[w] - p[w].mean(0)
                a = np.linalg.eigh(v.T @ v)[1][:, 2]
                self.across[w] = v - np.outer(v @ a, a)
        self.rest["muscles"] = self.usual + (self.thick[self.of["muscles"]] - 1)[:, None] * self.across

    def part_at(self, layer: str, tri: int) -> str | None:
        """The muscle, bone or soft part a layer's triangle is of; None for body fat."""
        return self.names[layer][self.of[layer][self.tris[layer][tri][0]]] if layer in ("muscles", "bones", "breasts") else None

    def part_tris(self, name: str) -> tuple[str, np.ndarray, np.ndarray] | None:
        """(its layer, its triangles, the layer's others)."""
        for k in ("muscles", "bones", "breasts"):
            if name in self.names[k]:
                own = self.of[k][self.tris[k][:, 0]] == self.names[k].index(name)
                return (k, self.tris[k][own], self.tris[k][~own]) if own.any() else None
        return None

    def _normals(self, p) -> np.ndarray:
        f = self.faces
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]

    def at(self, world, offset=(0.0, 0.0, 0.0), skin=None, want=("bones", "muscles", "fat", "breasts")) -> dict[str, np.ndarray]:
        """``skin``: the simulated skin's points as shown, when there are any; else everything follows the rig."""
        B, o = self.pose(world), np.asarray(offset, float)
        out = {k: carried(p, self.carry[k], B) + o for k, p in self.rest.items() if k in want}
        if set(want) - {"bones"}:
            rig = skinned(self.skin, self.W, np.asarray(world, float) @ self.inv) + o
            p = np.asarray(skin, float) if skin is not None and len(skin) == len(self.skin) else rig
            gone = p - rig  # what the simulation did to the skin
            for _ in range(6):  # fat has none of the skin's fine detail
                p = self.smooth @ p
            n = self._normals(p)
            for k in {"muscles"} | ({"bones"} if "fat" in want else set()):
                if k in want:
                    out[k] = self._below(k, out[k], p, n, gone)
            for k, deep in (("fat", 0.0), ("breasts", SINK * (1 - self.over))):
                if k in want:
                    out[k] = p - np.reshape(UNDER + deep, (-1, 1)) * n
        return {k: v.astype(np.float32) for k, v in out.items()}

    def _below(self, k: str, q, p, n, gone) -> np.ndarray:
        """Points ``q`` moved along with the skin ``p`` above them, and kept under the fat."""
        i, w, deep, fat = self.under[k]
        over = lambda a: np.einsum("pk,pkc->pc", w, a[i])  # noqa: E731
        q = q + deep[:, None] * over(gone)
        up = over(n)
        up /= np.maximum(np.linalg.norm(up, axis=1), 1e-9)[:, None]
        depth = np.einsum("pkc,pc->pk", p[i] - q[:, None], up).min(1)
        q = q - (np.maximum(UNDER + COVER - depth, 0) * fat)[:, None] * up
        # at a bent joint a muscle slides along under the skin: once more, against the skin it now lies under
        w = np.nonzero((depth < 0.02) & fat)[0]
        j = self.ends[KDTree(p[self.ends]).query(q[w], 4, workers=-1)[1]]
        same = np.linalg.norm(self.skin[j] - self.rest[k][w][:, None], axis=2) < SLID
        w, j = w[same.any(1)], j[same.any(1), same.argmax(1)[same.any(1)]]
        short = UNDER + COVER - np.einsum("pc,pc->p", p[j] - q[w], n[j])
        q[w] -= np.maximum(short, 0)[:, None] * n[j]
        return q


def anatomy_at(engine_scene, name: str, t: float, held: dict, skin=None, want=("bones", "muscles", "fat", "breasts")) -> tuple[Anatomy, dict] | None:
    """The anatomy of character ``name`` at time ``t``; None while it is not fitted. ``held`` keeps built ones between calls;
    ``skin`` and ``want`` as in ``Anatomy.at``."""
    from ..character.core.flesh.pose import world_from_spec

    from ..solvers.character import load_character, root_at, root_matrix, worn_pose_at

    c = next((c for c in engine_scene.characters if c.name == name), None)
    if c is None:
        return None
    ch = load_character(c)
    key = setup._key(ch)
    a = held.get(key)
    if a is None:
        if setup.refusal(ch, c.package) or not (setup.folder(c.package) / f"fit-{key}.npz").exists():
            return None
        held.clear()
        a = held[key] = Anatomy(ch, c.package)
    a.grow(c.flesh.get("parts", {}) if c.tier == "tissue" else {})
    world = world_from_spec(ch, worn_pose_at(c, t))
    root = root_at(c, t)
    if root is not None:
        world = np.einsum("ab,jbc->jac", root_matrix(root), world)
    return a, a.at(world, c.position, skin, want)
