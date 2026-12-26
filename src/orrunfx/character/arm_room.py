# SPDX-License-Identifier: GPL-3.0-or-later
"""Arm room: a dressed person's arms held as far out as their clothes need (Mixamo calls it "arm space").

A recorded or drawn motion knows nothing of the body it plays on: a walk can swing a hand centimetres deep through a hip. Bare, that is a
flaw one may miss; dressed, the sleeve and the cloth on the hip have nowhere to go and the skin shows through both. So each arm swings
out from the shoulder, sideways and no further than it must, until ``gap`` metres are between it and the body's flanks and legs.
A pose that is clear already is left exactly as it is."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

MOST = 25.0  # [degrees] an arm is turned by this much at most
FLANK = (0.15, 0.45)  # how much a spot of the body has to face sideways to turn an arm out: a hand on the belly or the back stays there
UP = np.array([0.0, 0.0, 1.0])
NEAR = 0.12  # [m] deeper than this a hand is taken to be on the other side
DONE = 0.0005  # [m] as close to the gap as is worth another step
TURNS = 24


class Arms:
    """One body's arms and what they can run into: points of the skin that each go with one joint."""

    def __init__(self, ch):
        from ..solvers.skin_folds import _normals, outermost

        sk, b = ch.skeleton, ch.body
        self.joints = list(sk.joints)
        x, tris = np.asarray(b.points, float), np.asarray(b.face_indices, int).reshape(-1, 3)
        most = np.asarray(b.joint_weights).argmax(1)
        self.owner = np.asarray(b.joint_indices)[np.arange(len(x)), most].astype(int)
        self.back = np.linalg.inv(sk.bind)
        n = _normals(x, tris)
        seen = np.zeros(len(x), bool)
        seen[np.unique(outermost(x, tris))] = True
        self.arms: dict[str, tuple[int, list[int], np.ndarray]] = {}
        self.chest = self.joints.index("c_spine3")
        self.out = {}
        every: set[int] = set()
        for side in "lr":
            first = self.joints.index(f"{side}_uparm")
            of = [first]
            for i in range(first + 1, len(self.joints)):
                if sk.parents[i] in of:
                    of.append(i)
            every.update(of)
            low = [i for i in of if i != first and self.joints[i].split("_")[1] not in ("uparm", "uparmtwist", "clavicle")]
            shoulder, elbow = sk.bind[first, :3, 3], sk.bind[low[0], :3, 3]
            self.out[side] = np.array([np.sign(shoulder[0] - sk.bind[self.chest, 0, 3]), 0.0, 0.0])
            along = (x - shoulder) @ (elbow - shoulder) / max(float((elbow - shoulder) @ (elbow - shoulder)), 1e-9)
            mine = np.isin(self.owner, of) & seen & (along > 0.5)  # the armpit is always closed
            self.arms[side] = (first, of, _thin(x, np.flatnonzero(mine), 0.008))
        away = {i for i, j in enumerate(self.joints) if any(w in j for w in ("clavicle", "head", "neck", "eye", "jaw", "foot", "ball", "toe"))}
        trunk = seen & ~np.isin(self.owner, list(every | away))
        self.trunk = _thin(x, np.flatnonzero(trunk), 0.008)
        self.x, self.n = x, n

    def _at(self, ids: np.ndarray, world: np.ndarray, turn: bool = False) -> np.ndarray:
        """The skin points ``ids`` (``turn``: their normals) as the joints ``world`` carry them."""
        m = (world @ self.back)[self.owner[ids]]
        x = np.einsum("nij,nj->ni", m[:, :3, :3], (self.n if turn else self.x)[ids])
        return x if turn else x + m[:, :3, 3]

    def clear(self, world: np.ndarray, gap: float) -> np.ndarray:
        """The joints with each arm turned out until it is ``gap`` metres clear; ``world`` itself when both are."""
        from scipy.spatial import KDTree

        body, facing = self._at(self.trunk, world), self._at(self.trunk, world, turn=True)
        tree, out = KDTree(body), world
        # an arm swings out about the chest's own front-to-back line, by one angle: so it never twists, and from frame to frame it does not jump
        chest = world[self.chest, :3, :3] @ self.back[self.chest, :3, :3]
        for side, (first, of, ids) in self.arms.items():
            shoulder, arm, outward = world[first, :3, 3], self._at(ids, world), chest @ self.out[side]
            axis, by = np.cross(chest @ UP, outward) * -1.0, 0.0
            for _ in range(TURNS):
                x = (arm - shoulder) @ _turn(axis * by).T + shoulder
                far, i = tree.query(x, k=4, distance_upper_bound=NEAR + gap)
                near = np.isfinite(far[:, 0])
                if not near.any():
                    break
                x, i = x[near], np.where(np.isfinite(far[near]), i[near], i[near][:, :1])
                n = facing[i].mean(1)
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                need = gap - ((x - body[i].mean(1)) * n).sum(1)
                need[np.linalg.norm(x - body[i[:, 0]], axis=1) > np.maximum(need, gap) + 0.02] = 0.0  # beside it, not in its way
                need *= np.clip((n @ outward - FLANK[0]) / (FLANK[1] - FLANK[0]), 0.0, 1.0)
                gain = np.cross(axis, x - shoulder) @ outward
                able = (need > DONE) & (need < np.radians(MOST) * gain)
                if not able.any():
                    break
                by = min(by + float((need[able] / gain[able]).max()), np.radians(MOST))
                if by >= np.radians(MOST):
                    break
            if by < 1e-5:
                continue
            R = _turn(axis * by)
            out = world.copy() if out is world else out
            out[of, :3, :3] = R @ world[of, :3, :3]
            out[of, :3, 3] = (world[of, :3, 3] - shoulder) @ R.T + shoulder
        return out


def _thin(x: np.ndarray, ids: np.ndarray, cell: float) -> np.ndarray:
    """One point in each ``cell`` metres."""
    return ids[np.unique(np.floor(x[ids] / cell).astype(int), axis=0, return_index=True)[1]]


def _turn(v: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(v).as_matrix()


def _axis(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


@lru_cache(maxsize=4)
def _arms(package: str) -> Arms | None:
    from ..scene.scene import Character
    from ..solvers.character import load_character

    try:
        return Arms(load_character(Character("arms", package=package)))
    except (ValueError, IndexError):  # a body without arms by these names
        return None


_LAST: dict[tuple, dict] = {}  # the poses asked for last: views and panels ask again and again


def with_room(package: str, ch, euler: dict, gap: float) -> dict:
    """A pose ``{joint: [x, y, z] degrees}`` with the arms ``gap`` metres clear of the body; the same pose when they are."""
    if gap <= 0.0:
        return euler
    from splatchar.flesh.pose import world_from_spec
    from splatchar.model.gesture import _euler_xyz
    from splatchar.skinning import euler_xyz

    arms = _arms(package)
    if arms is None:
        return euler
    key = (package, float(gap), tuple(sorted((j, tuple(map(float, v))) for j, v in euler.items())))
    if key in _LAST:
        return dict(_LAST[key])
    world = np.asarray(world_from_spec(ch, euler), float)
    now, out = arms.clear(world, float(gap)), dict(euler)
    for first, _of, _ids in arms.arms.values():
        R = world[first, :3, :3].T @ now[first, :3, :3]
        if now is not world and np.abs(R - np.eye(3)).max() > 1e-7:
            j = arms.joints[first]
            out[j] = [float(v) for v in _euler_xyz(euler_xyz(np.asarray(euler.get(j, (0.0, 0.0, 0.0)), float)) @ R)]
    if len(_LAST) > 400:
        _LAST.clear()
    _LAST[key] = out
    return dict(out)


def needed(garments) -> float:
    """The room [m] a person's garments need between arm and body: every layer twice, once on each, and a little air."""
    from ..cloth import materials

    thick = [max(2.0 * float(g.contact_offset), float(g.solid_thickness), *(materials.sheet(p.material).thickness for p in g.panels)) for g in garments]
    return round(min(2.0 * sum(thick) + 0.004, 0.08), 4)
