# SPDX-License-Identifier: GPL-3.0-or-later
"""One character's tissue, stepped a frame at a time: the character solver's "tissue" tier (docs/plans/flesh-sim.md).

It answers like ``orrunfx.character.core.skinning.PlainSkin``: ``set_pose`` says where the rig is at the end of the frame,
``step_frame`` gets there, ``points`` is the character's own skin. Skin the tissue does not reach (head, hands, feet)
follows the rig as usual."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..coupling.body import PRESSURE_CAP, vertex_areas_normals
from ..solid.model import S_BOX, S_PLANE, SHAPE, shape_record
from .model import GRAVITY, TissueModel, skinned
from .muscles import effort_map, efforts
from .setup import triangles
from .skin import Bind, Over, Relax

PARTS = 4  # calls per frame: bones move in a straight line within a call, so a frame is cut into smooth pieces
CONTACT_K = 4000.0  # [N/m]
PART = 3  # rounds of keeping facing skins apart as the bones carry them (thighs in a run)
LISTS = 96  # contacts kept per triangle, point and edge: a collarbone's fold needs up to 43 at 8 mm
REST_MIN = 0.012  # [m] skin closer than this at rest does not push on itself
FLOOR_MU = 0.5  # friction of skin on a floor or a box
SWELL = 0.15  # the most a squeezed muscle pushes back, as a share of its volume
LEANS = (0.3, 0.9)  # how much of the body's weight pulls from a new side, as a share: from here on more substeps, and here twice as many
RAMP = 12  # frames to reach a first pose that is not the rest pose


class TissueSolver:
    def __init__(self, model: TissueModel, ch, fps: float = 24.0, floor: float | None = None, boxes=None, gravity=GRAVITY):
        """``ch``: the character the tissue was made for. ``floor``: how high the ground lies in its world [m].
        ``boxes`` (n, 10): centre, turn (xyzw) and half size of the solid boxes that may touch it, where the shot starts."""
        self.gravity = tuple(float(g) for g in gravity)
        self.floor, self.first_boxes = floor, np.zeros((0, 10)) if boxes is None else np.asarray(boxes, float).reshape(-1, 10)
        self.model, self.fps, self.character = model, float(fps), ch
        body = ch.body
        self.rest = np.asarray(body.points, float)
        J = len(ch.skeleton.joints)
        self.W = np.zeros((len(self.rest), J))
        for c in range(np.shape(body.joint_indices)[1]):
            np.add.at(self.W, (np.arange(len(self.rest)), np.asarray(body.joint_indices)[:, c]), np.asarray(body.joint_weights, float)[:, c])
        self.W /= np.maximum(self.W.sum(1, keepdims=True), 1e-12)
        self.inv = np.linalg.inv(np.asarray(ch.skeleton.bind, float))
        self.faces = triangles(ch)
        self.relax = Relax(self.rest, self.faces, reach=0.015)
        self.over = Over(self.rest, self.faces, self.relax.weld, model.points)
        area, n = vertex_areas_normals(self.rest, self.faces)
        self.bind = Bind(self.rest, model.born, model.tet, -self.relax.together(n * area[:, None]))
        self.rig_names = [m.name for m in ch.muscles]
        self.rows = effort_map(model.names, self.rig_names)
        self.core = None
        self.reset()

    # -- stepping ------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.close()
        self.world = np.asarray(self.character.skeleton.bind, float).copy()
        self.goal, self.effort = self.world.copy(), np.zeros(len(self.rows), np.float32)
        self.goal_effort = self.effort.copy()
        self.air, self.goal_air = np.zeros(2), np.zeros(2)  # litres breathed into the chest and the belly
        self._air_set = None  # what the solver's rest shapes were made for
        self.x = self.rest.copy()
        self.v = np.zeros_like(self.rest)
        self.pushed = np.zeros_like(self.rest)  # what cloth presses on the skin [N]
        self.nodes = self.model.x.copy()
        self.swell = np.zeros(self.model.groups)  # per muscle: how much larger it wants to be, to keep its volume
        self.frame, self._started = 0, False
        self.boxes, self.boxes_was, self._size = self.first_boxes.copy(), self.first_boxes.copy(), 1.0
        self._deep, self.which = 0.0, np.zeros(0, int)
        self.chest_v = np.zeros((0, 3))  # the breasts' hold's speed at the last checkpoint

    def _open(self):
        from ..solid.core import SolidCore

        s = self.model.settings
        self.model.m.shapes = self._shapes(1.0, 0.0)
        c = self.core = SolidCore(self.model.m, lists=LISTS)
        c.newton_steps, c.cg_iterations = s.newton, s.cg
        c.carry, c.cmesh_mu = True, 0.0
        c.rest_min, c.contact_k, c.part = REST_MIN, CONTACT_K, PART
        self.placed = self.model.pose(self.world, self.air)
        self._solid_set = False
        if self.model.bust:
            self.model.bust.start()
        return c

    # -- checkpoints (core/checkpoint.py): what lies deeper than the walk goes --------------------------------------------
    def before_checkpoint(self) -> None:
        v = self.model.bust.v if self.model.bust else None
        self.chest_v = np.zeros((0, 3)) if v is None else np.asarray(v, float).copy()

    def after_restore(self) -> None:
        self._air_set = None
        if self.model.bust:
            self.model.bust.v = self.chest_v.copy() if len(self.chest_v) else None

    # -- solid things that dent the flesh ------------------------------------------------------------------------------
    def set_boxes(self, boxes, which=None) -> None:
        """Where the boxes are at the end of the next frame (as in ``__init__``, the same number of them). ``which``: an id
        for each; one that takes another's place starts where it is, instead of sweeping there through the body."""
        self.boxes = np.asarray(boxes, float).reshape(self.first_boxes.shape)
        if which is not None:
            which = np.asarray(which, int)
            new = which != self.which if len(self.which) == len(which) else np.ones(len(which), bool)
            self.boxes_was[new], self.which = self.boxes[new], which

    def _shapes(self, w: float, size: float = 1.0) -> np.ndarray:
        """The floor and the boxes ``w`` of the way through the frame, in the body's own frame. ``size`` 0..1 brings them in
        when the shot starts in touch with them: the floor from the body's lowest point, boxes from nothing. At 0 they are away."""
        R, t = self._root[:3, :3], self._root[:3, 3]
        back, out = Rotation.from_matrix(R.T), []
        if self.floor is not None:
            out.append(shape_record(S_PLANE, R.T @ (np.array([0.0, 0.0, self.floor - (1 - size) * self._deep - (10.0 if size == 0 else 0.0)]) - t), back.as_quat(), mu=FLOOR_MU))
        for a, b in zip(self.boxes_was, self.boxes, strict=True):
            qa = a[3:7] if a[3:7] @ b[3:7] >= 0 else -a[3:7]
            q = Rotation.from_quat((1 - w) * qa + w * b[3:7])
            v = R.T @ (b[:3] - a[:3]) * self.fps
            out.append(shape_record(S_BOX, R.T @ ((1 - w) * a[:3] + w * b[:3] - t), _after(back, q).as_quat(), size * b[7:], v, mu=FLOOR_MU))
        return np.array(out, np.float32).reshape(-1, SHAPE)

    def _touched(self, x) -> bool:
        """Do the nodes ``x`` (body's own frame) reach into the floor or a box? Keeps how deep the floor is reached."""
        p = x @ self._root[:3, :3].T + self._root[:3, 3]
        self._deep = 0.0 if self.floor is None else max(0.0, self.floor - float(p[:, 2].min()))
        return self._deep > 0 or any((np.abs(Rotation.from_quat(b[3:7]).inv().apply(p - b[:3])) < b[7:]).all(1).any() for b in self.boxes)

    def close(self) -> None:
        core = getattr(self, "core", None)
        if core is not None:
            core.close()
        self.core = None

    def set_pose(self, world, activation: dict | None = None, prims=None) -> None:
        self.goal = np.asarray(world, float).copy()
        self.goal_effort = self.model.settings.flex * efforts(self.rows, self.rig_names, activation)

    def set_breath(self, air) -> None:
        """The air in the chest and in the belly [litres] at the end of the next frame (``breath.amounts``); None: no breathing."""
        self.goal_air = np.zeros(2) if air is None else np.asarray(air, float)
        if self.model.swell is None and self.goal_air.any():
            from ..character.breath import swell_of

            swell = swell_of(self.character)
            if not swell.ok:
                self.goal_air = np.zeros(2)
                return
            self.model.breathes(swell)
            self.swell = swell.skin

    def step_frame(self) -> None:
        if not self._started:
            self._root = self._follow(self.goal)
        c = self.core or self._open()
        if not self._started:  # the body starts at rest: walk it to the shot's first pose before the shot begins
            self._started = True
            leans = np.abs(self._root[:3, :3].T @ self.gravity - GRAVITY).max() > 0.2  # it lies or leans as a whole: gravity finds it another shape
            touched = self._touched(self.model.pose(np.linalg.inv(self._root) @ self.goal)[0])
            goal = np.linalg.inv(self._root) @ self.goal
            far = np.abs(goal - self.world).max() > 1e-6 or self.goal_effort.any()
            a, e, air = self.world, self.effort, self.goal_air
            far = far or air.any()
            self._size = 0.0
            for k in range(RAMP if far else 0):
                w = smoothstep((k + 1) / RAMP)
                self._advance(c, bend(a, goal, w, self.character.skeleton.parents), (1 - w) * e + w * self.goal_effort, w * air)
            for k in range(RAMP if touched else 0):  # once it is there: on its way an arm may cross the floor it lies on
                self._size = smoothstep((k + 1) / RAMP)
                self._advance(c, self.world, self.effort)
            self._size = 1.0
            if far or leans or touched or self.model.grown:  # let the body take its new shape
                for _ in range(RAMP // 2):
                    self._advance(c, self.world, self.effort)
            old = self.x
        else:
            old = self.x
            self._advance(c, np.linalg.inv(self._root) @ self.goal, self.goal_effort, self.goal_air)
        self.boxes_was = self.boxes.copy()
        self._read(c)
        self.v = (self.x - old) * self.fps if self.frame else np.zeros_like(self.x)
        self.frame += 1

    def press(self, contact) -> None:
        """What cloth pressed on the skin (coupling.body.BodyContact), felt until the next call. Held to the pressure cap, and
        half of the last push is kept, so skin and cloth answering each other a frame apart don't start to shake."""
        f = np.asarray(contact.f, float)
        area, n = vertex_areas_normals(self.x, self.faces)
        full = np.maximum(-(f * n).sum(1), 0.0) / np.maximum(area, 1e-12)
        f = f * np.minimum(1.0, PRESSURE_CAP / np.maximum(full, 1e-9))[:, None]
        self.pushed = 0.5 * (self.pushed + f)

    def _push_nodes(self):
        """The cloth's push on the tissue's nodes, in the body's own frame."""
        return np.asarray(self.bind.back @ (self.pushed @ self._root[:3, :3]))

    def _steps(self, weight) -> int:
        """Substeps for a part of a frame. ``weight``: what ``lean`` gives. Weight from another side than the body was made in moves
        much flesh at once, and steps that do for a standing body left thighs and belly swinging without end when it lay down: that
        takes twice as many, and there is no jump between the two."""
        share = np.linalg.norm(weight, axis=1).sum() / (self.model.m.mass.sum() * np.linalg.norm(GRAVITY))
        return max(1, round(self.model.settings.substeps * (1 + smoothstep(np.clip((share - LEANS[0]) / (LEANS[1] - LEANS[0]), 0, 1))) / PARTS))

    def _follow(self, world):
        """The body's own frame: where its root stood when the shot began. Tissue is solved near the origin, so a character
        far away loses no precision; travel within the shot is real motion."""
        return np.asarray(world, float)[self.model.bones.of["pelvis"]] @ self.model.bones.inv[self.model.bones.of["pelvis"]]

    def _advance(self, c, world, effort, air=None) -> None:
        air0, air = self.air, self.air if air is None else air
        if self.model.swell is not None and (self._air_set is None or np.abs(self._air_set - air).max() > 1e-5):
            self.model.breathe(0.5 * (air0 + air) if self._air_set is not None else air)
            c.set_rest()
            self._air_set = np.array(air)
        old, e0 = self.world, self.effort
        c.set_swell(self.swell)
        bust, push = self.model.bust, self._push_nodes() if self.pushed.any() else 0.0
        for k in range(PARTS):
            nxt = self.model.pose(world if k == PARTS - 1 else blend(old, world, (k + 1) / PARTS), air0 + (air - air0) * (k + 1) / PARTS)
            w = (k + 0.5) / PARTS
            if len(c.shapes):
                c.set_shapes(self._shapes((k + 1) / PARTS, self._size))
            c.set_activation(((1 - w) * e0 + w * effort)[: self.model.groups].astype(np.float32))
            c.set_kinematic(self.placed[0], nxt[0])
            f = self.model.lean(self._root[:3, :3], self.gravity)
            steps, f = self._steps(f), f + push
            if bust:
                f = f + bust.carry(c, self.nodes, self.placed[0], nxt[0], 1 / self.fps / PARTS)
            c.set_external_forces(f)
            if len(nxt[1]):
                rate = self.fps * PARTS
                c.set_collider_mesh(0.5 * (self.placed[1] + nxt[1]), None if self._solid_set else self.model.bone_tris, (nxt[1] - self.placed[1]) * rate)
                self._solid_set = True
            c.step(1 / self.fps / PARTS, steps)
            self.placed = nxt
        self.air = np.array(air)
        self.world, self.effort = np.asarray(world, float).copy(), np.asarray(effort, np.float32).copy()
        # every piece gives a little, and in a thin muscle by a joint that adds up: what it lost is asked back in the next frame
        lost = 1.0 - self.model.muscle_volumes(c.positions().astype(float))
        self.swell = np.clip(self.swell + lost, -SWELL, SWELL)

    def _read(self, c) -> None:
        x = c.positions().astype(np.float64)
        if not np.isfinite(x).all():
            raise RuntimeError("the flesh simulation broke down (values out of range); try more substeps")
        self.nodes = x
        rest = self.rest if self.model.swell is None else self.rest + self.swell @ self.air
        p = skinned(rest, self.W, self.world @ self.inv)
        p = self.relax.settle(self.bind(x, p), p, self.model.settings.smooth)
        p = self.over(p, self.model.bones(self.world))
        R = self._root
        self.x = p @ R[:3, :3].T + R[:3, 3]

    # -- results -------------------------------------------------------------------------------------------------------
    def points(self) -> np.ndarray:
        return self.x.copy()

    def normals(self) -> np.ndarray:
        f, p = self.faces, self.x
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]

    def velocities(self) -> np.ndarray:
        return self.v

    def anchors(self) -> np.ndarray:
        return skinned(self.rest, self.W, self._root @ self.world @ self.inv)

    def stats(self) -> dict:
        J = self.model.J(self.nodes)
        return {"frame": self.frame, "particles": len(self.nodes), "pieces": len(self.model.tet), "inside_out": int((J <= 0).sum()),
                "max_slide_m": 0.0, "kinetic_energy": 0.5 * float(self.model.m.mass @ (self.core.velocities().astype(float) ** 2).sum(1)) if self.core else 0.0}


def smoothstep(w: float) -> float:
    return w * w * (3 - 2 * w)


def bend(a, b, w: float, parents) -> np.ndarray:
    """Joint matrices on the way from one pose to another a long way off: every joint turns on its parent, so a hand swings
    round the shoulder as in life. ``blend`` would take it straight through the chest."""
    out = np.empty_like(np.asarray(b, float))
    local = []
    for world in (np.asarray(a, float), np.asarray(b, float)):
        local.append(np.array([m if p < 0 else np.linalg.inv(world[p]) @ m for m, p in zip(world, parents, strict=True)]))
    mix = blend(*local, w)
    for k, p in enumerate(parents):
        out[k] = mix[k] if p < 0 else out[p] @ mix[k]
    return out


def _after(a: Rotation, b: Rotation) -> Rotation:
    """Turn ``b`` first, then ``a``."""
    both: Any = a * b
    return both


def blend(a, b, w: float) -> np.ndarray:
    """Joint matrices between two poses: turns on the shortest arc, places in a straight line."""
    R0, R1 = Rotation.from_matrix(a[:, :3, :3]), Rotation.from_matrix(b[:, :3, :3])
    out = np.asarray(b, float).copy()
    out[:, :3, :3] = _after(R0, Rotation.from_rotvec(w * _after(R0.inv(), R1).as_rotvec())).as_matrix()
    out[:, :3, 3] = (1 - w) * a[:, :3, 3] + w * b[:, :3, 3]
    return out
