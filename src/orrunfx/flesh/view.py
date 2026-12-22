# SPDX-License-Identifier: GPL-3.0-or-later
"""The anatomy under a character's skin, for the FLESH screen's layers: real bones where the rig puts them, and muscles as
the bones carry them. How muscles bulge shows in the simulated skin, not here."""

from __future__ import annotations

import numpy as np

from . import setup
from .pose import BonePose, carried
from .shapes import BONES, MUSCLES, PARTS, PASSIVE, of_bone
from .tissue import ball_of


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
    """``at(world)`` gives {"bones" | "muscles": points}; ``tris`` the triangles, ``names`` and ``of`` what was picked."""

    def __init__(self, ch, package: str):
        from scipy.spatial import cKDTree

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
        d, i = cKDTree(self.rest["bones"]).query(self.rest["muscles"], 24)
        w = 1 / np.maximum(d, 2e-3) ** 2
        W = np.einsum("pk,pkg->pg", w, self.carry["bones"][i])
        self.carry["muscles"] = W / W.sum(1, keepdims=True)

    def at(self, world, offset=(0.0, 0.0, 0.0)) -> dict[str, np.ndarray]:
        B = self.pose(world)
        return {k: (carried(p, self.carry[k], B) + np.asarray(offset, float)).astype(np.float32) for k, p in self.rest.items()}


def anatomy_at(engine_scene, name: str, t: float, held: dict) -> tuple[Anatomy, dict] | None:
    """The anatomy of character ``name`` at time ``t``; None while it is not fitted. ``held`` keeps built ones between calls."""
    from splatchar.flesh.pose import world_from_spec

    from ..solvers.character import load_character, pose_at, root_at, root_matrix

    c = next((c for c in engine_scene.characters if c.name == name), None)
    if c is None:
        return None
    ch = load_character(c)
    key = setup._key(ch)
    a = held.get(key)
    if a is None:
        if setup.refusal(ch) or not (setup.folder(c.package) / f"fit-{key}.npz").exists():
            return None
        held.clear()
        a = held[key] = Anatomy(ch, c.package)
    world = world_from_spec(ch, pose_at(c, t))
    root = root_at(c, t)
    if root is not None:
        world = np.einsum("ab,jbc->jac", root_matrix(root), world)
    return a, a.at(world, c.position)
