# SPDX-License-Identifier: GPL-3.0-or-later
"""Control rig on the body (A6): pose a character by dragging its joints, inside its anatomical limits.

With the Pose tool on and a character selected, every joint that turns gets a control in the viewport,
drawn through the handle layer (the same path as the node handles, both viewports): a ring on a joint,
a box on a limb end (hand, foot, paw, tail tip), and the bones between them. Dragging a control moves
that point by IK (``splatchar.rig.control``): the joints above it turn, never past what ligaments,
muscles, bone and flesh allow. Releasing keys the pose at the current frame, one undo step.

Each control is tinted by how much room its joint has left: steel (``rig.room``), amber
(``rig.near``), red (``rig.limit``). Shape says it too: at the limit a ring goes thick and a box goes
solid. While dragging, the hint line names the joint, its room left and the nearest limit in plain
words, and a faint cone of reach is drawn around the joint above.
"""

from __future__ import annotations

import numpy as np

from . import handles_view as HV

RING_PX = 7.0  # ring radius on screen, logical pixels
BOX_PX = 12.0
NEAR = 0.35  # margin below which a control turns amber (splatchar.rig.control.WARN)
LIMIT = 0.05  # and red

NAMES = {
    "tool": "Pose",
    "tool_tip": "Pose the selected character: drag a joint or a hand or foot; it never bends past what the body allows",
    "key": "Key pose",
    "key_tip": "Key the character's pose at this frame (replaces a key already there)",
    "reset": "Rest pose",
    "reset_tip": "Put the character back in its rest pose at this frame",
    "mirror": "Mirror",
    "mirror_tip": "Copy the left side's pose to the right side",
    "room": "room",
}


def token_for(margin: float) -> str:
    if margin <= LIMIT:
        return "rig.limit"
    return "rig.near" if margin < NEAR else "rig.room"


def nice(joint: str) -> str:
    from splatchar.rig.control import _nice

    return _nice(joint)


class RigGizmo:
    """The character's controls, as the viewport's handle layer draws and picks them (duck-types
    handles_view.Gizmo)."""

    rig = True
    node_type = "rig"
    name = "pose"

    def __init__(self, ctl: RigControls):
        self.ctl = ctl
        self.node = ctl.name
        self.hot: str | None = None

    @property
    def desc(self) -> dict:
        p = self.ctl.positions
        o = p[self.hot] if self.hot in p else (np.mean(list(p.values()), 0) if p else np.zeros(3))
        return {"kind": "rig", "name": self.name, "origin": np.asarray(o, float).tolist()}

    @desc.setter
    def desc(self, _value) -> None:  # the handle layer may assign; the rig's state lives in RigControls
        pass

    def unit(self, camera, h: int) -> float:
        return HV.SIZE * HV.world_per_px(camera, self.desc["origin"], h)

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        ctl, out = self.ctl, []
        pos, room = ctl.positions, ctl.room
        f, _, _ = camera.basis()
        for child, parent in ctl.bones:
            if child in pos and parent in pos:
                m = room.get(parent, 1.0)
                out.append(HV.Shape("", token_for(m), lines=np.array([pos[parent], pos[child]]),
                                    width=1.5 if m > LIMIT else 3.0, alpha=0.75))  # fmt: skip
        for j in ctl.controls:
            if j not in pos:
                continue
            m = room.get(ctl.turns.get(j, j), 1.0)
            tok = token_for(m)
            px = HV.world_per_px(camera, pos[j], h)
            if j in ctl.ends:
                if m <= LIMIT:  # solid at the limit
                    out.append(HV.Shape(j, tok, dots=np.array([pos[j]]), dot=BOX_PX))
                else:
                    s = BOX_PX * 0.5 * px
                    _, u, w = camera.basis()
                    c = np.asarray(pos[j], float)
                    sq = [c + s * (a * u + b * w) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    out.append(HV.Shape(j, tok, lines=np.array([sq[0], sq[1], sq[1], sq[2], sq[2], sq[3], sq[3], sq[0]]),
                                        width=2.0))  # fmt: skip
            else:
                out.append(HV.Shape(j, tok, lines=HV.circle(np.asarray(pos[j], float), f, RING_PX * px, 24),
                                    width=4.0 if m <= LIMIT else 2.0))  # fmt: skip
        if self.hot in pos and ctl.dragging:  # the reach cone: a faint ring of how far the limb can go
            up = ctl.turns.get(self.hot)
            if up in pos:
                r = float(np.linalg.norm(np.asarray(pos[self.hot]) - np.asarray(pos[up])))
                out.append(HV.Shape("", token_for(room.get(up, 1.0)), lines=HV.circle(np.asarray(pos[up]), f, r, 48),
                                    width=1.0, alpha=0.3))  # fmt: skip
        for s in out:
            if s.part and s.part == self.hot:
                s.token, s.alpha = "handle.hot", 1.0
        return out

    pick = HV.Gizmo.pick


class RigControls:
    """The Pose tool's state for one character: its limits, pose at the current frame and controls."""

    def __init__(self, window):
        self.w = window
        self.on = False
        self.name: str | None = None
        self.package: str | None = None
        self.lim = None
        self.q = None
        self.offset = np.zeros(3)
        self.positions: dict[str, np.ndarray] = {}
        self.room: dict[str, float] = {}
        self.why: dict[str, str] = {}
        self.rest_room: dict[str, float] = {}
        self.margin: dict[str, float] = {}
        self.controls: list[str] = []
        self.ends: set[str] = set()
        self.turns: dict[str, str] = {}  # control -> the joint above it that turns for it
        self.bones: list[tuple[str, str]] = []
        self.dragging = False
        self._start: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- state
    def set_on(self, on: bool) -> None:
        self.on = bool(on)
        self.w._refresh_handles()

    def time(self) -> float:
        return float(self.w.slider.value()) / float(self.w.engine.scene.settings.fps)

    def gizmos(self) -> list:
        """The rig's controls for the selected character, or none (tool off, no character selected)."""
        sel = getattr(self.w, "selected", None)
        if not self.on or not sel:
            return []
        try:
            obj = self.w.engine.get_object(sel)
        except Exception:  # noqa: BLE001 - removed meanwhile
            return []
        if obj.get("kind") != "character":
            return []
        if not self.dragging:
            try:
                self.load(sel, obj)
            except Exception as e:  # noqa: BLE001 - a package without a rig: say so, draw nothing
                self.positions = {}
                self.w.notice(f"{sel} can't be posed: {e}", 5000)
        return [RigGizmo(self)] if self.positions else []

    def load(self, name: str, obj: dict | None = None) -> None:
        from splatchar.rig import control

        from ..character.commands import _rig_limits

        obj = obj or self.w.engine.get_object(name)
        self.name, self.package = name, obj["package"]
        self.offset = np.asarray(obj.get("position", (0.0, 0.0, 0.0)), float)
        self.lim = lim = _rig_limits(self.package)
        pose = self.w.engine.char_rig_pose(name, self.time())
        self.q = control.dofs_of(lim, pose["euler"])
        has = {int(j) for j in lim._dof_joint}
        sk = lim.sk
        self.controls, self.ends, self.turns, self.bones = [], set(), {}, []
        for j in range(lim.J):
            p = int(lim.parents[j])
            if p >= 0 and p in has:
                self.controls.append(sk.joints[j])
                self.turns[sk.joints[j]] = sk.joints[p]
                self.bones.append((sk.joints[j], sk.joints[p]))
                # a limb end: nothing below it turns
                below = [c for c in range(lim.J) if lim.parents[c] == j and c in has]
                if j not in has or not below:
                    self.ends.add(sk.joints[j])
        rest = control.reach(lim, np.zeros(lim.D))  # joints that rest at a range end (knee, jaw) are fine there
        self.rest_room = {j: v["margin"] for j, v in rest.items()}
        self._update()

    def _update(self) -> None:
        from splatchar.rig import control

        lim = self.lim
        _, t = lim.world(np.asarray(self.q, float)[None])
        self.positions = {n: t[0, i] + self.offset for i, n in enumerate(lim.sk.joints) if n in self.turns or
                          any(n == p for p in self.turns.values())}  # fmt: skip
        r = control.reach(lim, self.q)
        # room left counts only what the pose used up: a joint no tighter than at rest shows full room
        self.margin = {j: v["margin"] for j, v in r.items()}  # the true room left, for the hint line
        rest = self.rest_room
        self.room = {j: (1.0 if v["margin"] >= rest.get(j, 0.0) - 0.02 else v["margin"]) for j, v in r.items()}
        self.why = {j: v["why"] for j, v in r.items()}

    # ---------------------------------------------------------------- dragging
    def hint(self, joint: str) -> str:
        up = self.turns.get(joint, joint)
        m = self.margin.get(up, 1.0)
        why = self.why.get(up, "") if m < NEAR else ""
        text = f"{nice(joint)} · {max(0, round(100 * m))}% {NAMES['room']}"
        return f"{text} · {why}" if why else text

    def on_drag(self, gizmo, part: str, args: dict, final: bool) -> None:
        from splatchar.rig import control

        if part not in self.positions or self.lim is None:
            return
        if not self.dragging:
            self.dragging = True
            self._start = {k: np.asarray(v, float).copy() for k, v in self.positions.items()}
            self._q0 = np.asarray(self.q, float).copy()
        target = self._start[part] + np.asarray(args.get("by", (0.0, 0.0, 0.0)), float) - self.offset
        if "to" in args:
            target = np.asarray(args["to"], float) - self.offset
        chain = 2 if part in self.ends else 1
        r = control.solve(self.lim, [control.Goal(part, tuple(target), chain=chain)], self.q, iters=20, starts=0)
        self.q = r.q
        self._update()
        self.w.notice(self.hint(part), 4000)
        if final:
            self.dragging = False
            self.w._graph_edit("char_rig_key", name=self.name, time=self.time(), pose=self.lim.as_pose(self.q))
        self.w.viewport.update()

    def cancel(self) -> None:
        if self.dragging and getattr(self, "_q0", None) is not None:
            self.q = self._q0
            self._update()
        self.dragging = False

    # ---------------------------------------------------------------- Pose panel actions
    def key(self) -> None:
        if self.name and self.lim is not None:
            self.w._graph_edit("char_rig_key", name=self.name, time=self.time(), pose=self.lim.as_pose(self.q))

    def reset(self) -> None:
        if self.name and self.lim is not None:
            self.q = np.zeros(self.lim.D)
            self._update()
            self.key()

    def mirror(self) -> None:
        """The left side's pose onto the right (joint names ending .L / .R, or l_ / r_)."""
        if not self.name or self.lim is None:
            return
        lim, q = self.lim, np.asarray(self.q, float).copy()
        for k, (joint, dof) in enumerate(lim.dofs):
            other = _other_side(joint)
            if other and (other, dof) in lim._index and _is_left(joint):
                q[lim._index[(other, dof)]] = q[k]
        if not lim.allowed(q):
            q = np.asarray(lim.project(q)).reshape(-1)
        self.q = q
        self._update()
        self.key()

    def limits_list(self, n: int = 5) -> list[tuple[str, float, str]]:
        """The joints nearest their limits: (joint, margin, why)."""
        rows = sorted(self.room.items(), key=lambda kv: kv[1])[:n]
        return [(nice(j), m, self.why.get(j, "")) for j, m in rows if m < NEAR]


def _is_left(joint: str) -> bool:
    return joint.endswith(".L") or joint.startswith("l_")


def _other_side(joint: str) -> str | None:
    if joint.endswith(".L"):
        return joint[:-2] + ".R"
    if joint.startswith("l_"):
        return "r_" + joint[2:]
    return None


__all__ = ["NAMES", "RigControls", "RigGizmo"]
