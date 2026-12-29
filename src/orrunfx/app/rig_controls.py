# SPDX-License-Identifier: GPL-3.0-or-later
"""Control rig on the body (A6): pose a character by dragging its joints, inside its anatomical limits.

With the Pose tool on and a character selected, every joint that turns gets a control in the viewport,
drawn through the handle layer (the same path as the node handles, both viewports): a ring that goes round the
arm, leg, back or finger, an outline under the foot, a halo over the head, and the bones between them. Dragging a control moves
that point by IK (``orrunfx.character.core.rig.control``): the joints above it turn, never past what ligaments,
muscles, bone and flesh allow. Releasing keys the pose at the current frame, one undo step.

A control's colour says its side: blue on the body's left, orange on its right, green down the middle, until its joint nears
the end of what it can do: then yellow (``rig.near``), and at the end red and thick (``rig.limit``). While dragging, the hint line names the joint, its room left and the nearest limit in plain
words, and a faint cone of reach is drawn around the joint above.

With Whole body on (docs/plans/animation-tools.md) a drag moves the hips, back and legs too, balanced over the feet;
a click on a joint pins it where it is or lets it go, and the pinned ones are filled green. Keying a pose fills the
frames to its neighbours (Fill in-betweens), the In-between slider shows a breakdown before keying it, and the Physics
ghost draws in violet where the weight would really go. Every one of them is one command of character/anim_tools.py.
"""

from __future__ import annotations

from typing import Any
from pathlib import Path

import numpy as np

from ..core import character_view as CV
from . import handles_view as HV
from .names import (
    RIG as NAMES,  # the words live in names.py (one list for every surface)
)

RING_PX = 7.0  # ring radius on screen, logical pixels
BOX_PX = 12.0
DOT_PX = 7.0
ROUND_PX = 62.0  # the turn rings of the picked joint
TURN = "turn:"  # parts of the turn rings: "turn:joint:degree of freedom"
FREE = "turn:free"
GRIP, AIM = "ik:", "aim:"  # a limb's box round its hand or foot, which leads it, and what its elbow or knee points at
MASTER, MASTER_TURN, MASTER_LIFT = "master", "master:turn", "master:lift"  # the ring on the ground that carries the whole person
POINT = "curve:"  # a point that bends a run of bones
NEAR = 0.35  # margin below which a control turns amber (orrunfx.character.core.rig.control.WARN)
LIMIT = 0.05  # and red

ONION_ALPHA = 0.55
SKIN_TRIES = 2  # live skin failures in a row before it gives up on a body
GHOST_CACHE = 32  # onion-skin meshes kept per body
ONION_MAX = 3  # keys each side the onion skins can show
GHOST_FRAMES = 480  # the physics ghost looks at this many frames round the playhead of a longer motion
PATH_PX = 2.0
FOLLOW_DEFAULT = 0.5  # follow-through of tails and wings on Import (the Lens slider starts here)


def token_for(margin: float) -> str:
    if margin <= LIMIT:
        return "rig.limit"
    return "rig.near" if margin < NEAR else "rig.room"


def side_token(joint: str) -> str:
    """Blue on the body's left, orange on its right, green down the middle."""
    from ..character.controls import bare

    return {"l": "rig.left", "r": "rig.right"}.get(bare(joint)[0], "rig.middle")


def nice(joint: str) -> str:
    from ..character.controls import label

    return label(joint)


DRAG_ITERS = 6  # IK steps per mouse move while dragging
RELEASE_ITERS = 20  # and on release, before the key is set


class RigGizmo:
    """The character's controls, as the viewport's handle layer draws and picks them (duck-types
    handles_view.Gizmo)."""

    rig = True
    clicks = True  # a press that does not travel is a click: it pins the joint or lets it go
    node_type = "rig"
    name = "pose"

    def __init__(self, ctl: RigControls):
        self.ctl = ctl
        self.node = ctl.name
        self.hot: str | None = None

    @property
    def desc(self) -> dict:
        p = self.ctl.positions
        o = p[self.hot] if self.hot in p else self.ctl.extra[self.hot] if self.hot in self.ctl.extra else (np.mean(list(p.values()), 0) if p else np.zeros(3))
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
        for token, ghost in ctl.ghosts:  # onion skins: the neighbouring keys' poses, faint, under the controls
            segs = [p for c, par in ctl.bones if c in ghost and par in ghost for p in (ghost[par], ghost[c])]
            if segs:
                out.append(HV.Shape("", token, lines=np.array(segs), width=1.5, alpha=ONION_ALPHA))
        out += ctl.ghost_shapes()
        held = ctl.held()
        bones: dict[tuple[str, float], list] = {}  # one shape per look: the viewport draws each shape in one call
        for child, parent in ctl.bones:
            if child in pos and parent in pos:
                m = room.get(parent, 1.0)
                bones.setdefault((token_for(m), 1.5 if m > LIMIT else 3.0), []).extend((pos[parent], pos[child]))
        for (tok, width), segs in bones.items():
            out.append(HV.Shape("", tok, lines=np.array(segs), width=width, alpha=0.4 if tok == "rig.room" else 0.75))
        for j in ctl.controls:
            if j in pos:
                out += self._control(j, held, camera, h)
        out += self._leading(camera, h)
        for j in held - set(ctl.controls):  # what holds without a control of its own: the sole of a foot
            if j in pos:
                out.append(HV.Shape("", "rig.pin", dots=np.array([pos[j]]), dot=BOX_PX * 0.55))
        out += self._rings(camera, h)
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

    def _control(self, j: str, held, camera, h: int) -> list[HV.Shape]:
        """One control: its outline fits this body (character/control_shapes.py), its colour says which side it is on, or is the one
        the animator gave it; near the end of what the joint can do it turns yellow, at the end red and thick. What runs behind
        the body is faint, so a ring reads as going round it."""
        ctl, c = self.ctl, np.asarray(self.ctl.positions[j], float)
        m = ctl.room.get(ctl.turns.get(j, j), 1.0)
        tok = ctl.look.get(j, {}).get("colour") or side_token(j)
        tok = tok if m >= NEAR else token_for(m)
        px = HV.world_per_px(camera, c, h)
        f, _, _ = camera.basis()
        out = []
        if j in held:  # pinned: filled, inside its outline
            out.append(HV.Shape("", "rig.pin", dots=np.array([c]), dot=BOX_PX * 0.55))
        o, R = ctl.outlines.get(j), ctl.facing.get(j)
        fine = j in ctl.fine
        width = 4.0 if m <= LIMIT else 1.6 if fine else 2.6
        there = 1.0
        if (limb := ctl.limb_of(j)) is not None:  # led by its hand, its rings step back
            there = 1.0 - 0.75 * ctl.led[limb]
            width *= 1.0 - 0.45 * ctl.led[limb]
        if o is None or R is None:
            return [*out, HV.Shape(j, tok, lines=HV.circle(c, f, RING_PX * px, 32), width=width, alpha=there)]
        grow = max(1.0, (DOT_PX * 0.6 if fine else RING_PX) * px / max(o.size, 1e-6))  # from far away still big enough to hit
        mid = o.centre @ R.T
        lines = c + mid + (o.lines @ R.T - mid) * grow
        behind = (lines.mean(1) - c - mid) @ f > 0.02 * o.size
        for part, alpha in ((lines[~behind], there), (lines[behind], 0.35 * there)):
            if len(part):
                out.append(HV.Shape(j, tok, lines=part.reshape(-1, 3), width=width, alpha=alpha))
        return out

    def _leading(self, camera, h: int) -> list[HV.Shape]:
        """What leads a limb by its hand or foot: a box round it, bold when it does and faint when the joints do, and the diamond its
        elbow or knee points at. And the ring on the ground that carries the whole person."""
        ctl, out = self.ctl, []
        for limb, o in ctl.grips.items():
            if GRIP + limb not in ctl.extra:
                continue
            led, js = ctl.led[limb], ctl.limbs[limb]
            c, R = ctl.extra[GRIP + limb], ctl.facing[ctl.faces[limb]]
            m = ctl.room.get(js[1], 1.0)
            tok = side_token(js[-1]) if m >= NEAR else token_for(m)
            grow = max(1.0, BOX_PX * HV.world_per_px(camera, c, h) / o.size)
            out.append(HV.Shape(GRIP + limb, tok, lines=(c + ((o.lines - o.centre) * grow) @ R.T).reshape(-1, 3),
                                width=1.2 + 2.0 * led, alpha=0.3 + 0.7 * led))  # fmt: skip
            if AIM + limb in ctl.extra:
                p, elbow = ctl.extra[AIM + limb], ctl.positions[js[1]]
                size = max(0.022 * ctl.tall, 6.0 * HV.world_per_px(camera, p, h))
                tips = p + size * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1.3], [0, 0, -1.3]], float)
                edges = [(0, 1), (1, 2), (2, 3), (3, 0), *((a, b) for a in range(4) for b in (4, 5))]
                out.append(HV.Shape("", tok, lines=np.array([elbow, p]), width=1.0, alpha=0.4 * led))
                out.append(HV.Shape(AIM + limb, tok, lines=np.array([tips[i] for e in edges for i in e]), width=2.2, alpha=0.3 + 0.7 * led))
        for parts in ctl.curves.values():
            at = np.array([ctl.extra[p] for p in parts])
            out.append(HV.Shape("", "handle.center", lines=np.repeat(at, 2, axis=0)[1:-1], width=1.0, alpha=0.5))
            out += [HV.Shape(p, "handle.center", dots=x[None], dot=11.0) for p, x in zip(parts, at, strict=True)]
        if MASTER in ctl.extra:
            c, z = ctl.extra[MASTER], np.array([0.0, 0.0, 1.0])
            r = 0.3 * ctl.tall
            Y = ctl.root[:3, :3]
            ways = [Y @ np.array(w, float) for w in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
            heads = []
            for i, w in enumerate(ways):
                side, tip = np.cross(z, w), c + w * r * 1.32
                heads += [c + w * r * 1.12, tip, tip - 0.1 * r * (w - side), tip, tip, tip - 0.1 * r * (w + side)] if i != 3 else [
                    c + w * r * 1.12 + side * 0.12 * r, c + w * r * 1.42, c + w * r * 1.42, c + w * r * 1.12 - side * 0.12 * r]  # fmt: skip
            out.append(HV.Shape(MASTER, "rig.middle", lines=np.array(heads), width=2.6))
            out.append(HV.Shape(MASTER_TURN, "rig.middle", lines=HV.circle(c, z, r), width=2.2, alpha=0.8))
            up = c + ways[1] * r * 0.9
            tip = up + z * 0.35 * r
            out.append(HV.Shape(MASTER_LIFT, "rig.middle", width=2.2, alpha=0.8, lines=np.array(
                [up, tip, tip, tip + 0.1 * r * (ways[2] - z), tip, tip - 0.1 * r * (ways[2] + z)])))  # fmt: skip
        return out

    # -- turn rings -----------------------------------------------------------------------------------------------
    def _rings(self, camera, h: int) -> list[HV.Shape]:
        """A ring for each way the picked joint turns: strong as far as it can go, faint past that, with a tick where it is; and
        one more round them all that turns it freely, as the mouse goes round it on the screen."""
        ctl, out = self.ctl, []
        rings = ctl.rings()
        if not rings:
            return out
        o = ctl.positions[ctl.part]
        r = ROUND_PX * HV.world_per_px(camera, o, h)
        for i, g in enumerate(rings):
            tok = HV.AXIS_TOKENS[i % 3]
            if g["locked"]:
                tok = "rig.room"
            arc = lambda a, b, n: _arc(o, g["axis"], g["zero"], r * (1.0 + 0.06 * i), np.radians(a), np.radians(b), n)  # noqa: B023, E731
            lo, hi = np.clip([g["low"] - g["angle"], g["high"] - g["angle"]], -180.0, 180.0)
            part = "" if g["locked"] else g["part"]
            out.append(HV.Shape(part, tok, lines=arc(-180.0, 180.0, 64), width=1.0, alpha=0.3))
            if hi > lo:
                out.append(HV.Shape(part, tok, lines=arc(lo, hi, 48), width=3.0, alpha=0.45 if g["locked"] else 1.0))
            tick = arc(0.0, 0.1, 1)[:1]
            out.append(HV.Shape(part, tok, dots=tick, dot=8.0))
        if len(rings) > 1 and not any(g["locked"] for g in rings):
            f, _, _ = camera.basis()
            out.append(HV.Shape(FREE, "handle.center", lines=HV.circle(o, f, r * 1.32), width=1.0, alpha=0.6))
        return out

    def part_desc(self, part: str) -> dict:
        """What the mouse holds on to when ``part`` is dragged."""
        ctl = self.ctl
        if part in (MASTER, MASTER_TURN, MASTER_LIFT):
            o = ctl.extra[MASTER].tolist()
            if part == MASTER_TURN:
                return {"kind": "rotate", "name": self.name, "origin": o, "axes": {part: [0.0, 0.0, 1.0]}, "angles": {part: float(ctl.root4[3])}}
            if part == MASTER:
                return {"kind": "rig", "name": self.name, "origin": o, "normal": [0.0, 0.0, 1.0]}
            return {"kind": "length", "name": self.name, "origin": o, "tip": o, "axis": [0.0, 0.0, 1.0]}
        if part in ctl.extra:
            return {"kind": "rig", "name": self.name, "origin": ctl.extra[part].tolist()}
        if not part.startswith(TURN):
            return self.desc
        o = np.asarray(ctl.positions[ctl.part], float).tolist()
        if part == FREE:
            f, _, _ = self.camera.basis()
            return {"kind": "rotate", "name": self.name, "origin": o, "axes": {part: f.tolist()}, "angles": {part: 0.0}}
        g = next(g for g in ctl.rings() if g["part"] == part)
        return {"kind": "rotate", "name": self.name, "origin": o, "axes": {part: g["axis"].tolist()}, "angles": {part: g["angle"]}}

    @property
    def camera(self):
        return self.ctl.w.viewport.camera

    pick = HV.Gizmo.pick


def _arc(o, axis, zero, r: float, a: float, b: float, n: int) -> np.ndarray:
    """A piece of a circle round ``axis`` as line segments, from ``a`` to ``b`` radians on from the direction ``zero``."""
    t = np.linspace(a, b, n + 1)[:, None]
    p = o + r * (np.cos(t) * zero + np.sin(t) * np.cross(axis, zero))
    return np.stack([p[:-1], p[1:]], 1).reshape(-1, 3)


class RigControls:
    """The Pose tool's state for one character: its limits, pose at the current frame and controls."""

    def __init__(self, window):
        self.w = window
        self.on = False
        self.name: str | None = None
        self.package: Any = None
        self.lim: Any = None
        self.q = None
        self.offset = np.zeros(3)
        self.root = np.eye(4)  # where the keys' root track has the body at the current frame (an imported walk)
        self.positions: dict[str, np.ndarray] = {}
        self.room: dict[str, float] = {}
        self.why: dict[str, str] = {}
        self.rest_room: dict[str, float] = {}
        self.margin: dict[str, float] = {}
        self.controls: list[str] = []
        self.ends: set[str] = set()
        self.info: dict = {}  # control -> controls.Control: its name, group, shape and size
        self.look: dict[str, dict] = {}  # how the animator dressed some of them
        self.outlines: dict = {}  # how each control is drawn, in its joint's space (character/control_shapes.py)
        self.facing: dict[str, np.ndarray] = {}  # how each joint stands turned in the scene
        self.fine: set[str] = set()  # small controls: fingers, toes, collarbones
        self.along: dict[str, np.ndarray] = {}  # which way the bone of each control runs, for the rings round limbs
        self.limbs: dict[str, tuple[str, str, str]] = {}  # the arms and legs that a hand or foot can lead (character/travel.py)
        self.led: dict[str, float] = {}  # how much it does at this frame: 0 their joints (FK), 1 the hand (IK)
        self.follows: dict[str, str] = {}  # and what it goes along with then
        self.grips: dict = {}  # the box round each hand and foot
        self.faces: dict[str, str] = {}  # the joint that says how it is turned
        self.curves: dict[str, list[str]] = {}  # the points of each run of bones that bends by points
        self.extra: dict[str, np.ndarray] = {}  # where those boxes, the aims and the ring on the ground are
        self.far: dict[str, float] = {}  # how many forearms out each aim sits
        self._by_grip = False  # the drag under way began on a box
        self.tall = 1.75
        self.locks: list[int] = []  # degrees of freedom no control turns
        self.quiet: set[str] = set()  # groups whose controls are hidden
        self.turns: dict[str, str] = {}  # control -> the joint above it that turns for it
        self.bones: list[tuple[str, str]] = []
        self.bones_all: list[tuple[str, str]] = []  # those of hidden groups too
        self.dragging = False
        self._start: dict[str, np.ndarray] = {}
        self._rings_now: tuple[str, list[dict]] | None = None
        self.onion = False
        self.onion_count = 1  # keys each side
        self.ghosts: list[tuple[str, dict[str, np.ndarray]]] = []  # (token, joint positions) per neighbour key
        self.ghost_poses: list[tuple[str, dict, float]] = []  # (token, euler, key time) for the skin ghosts
        self.part: Any = None  # the control picked last
        self.joint: str | None = None  # and the joint that turns for it (the Muscles section lists its muscles)
        self._ring0: dict[str, Any] = {}  # where each turn ring stood when the drag began
        self.face_try: dict[str, float] = {}  # face shapes the head window is trying, not keyed yet
        self.flesh_on = True
        self.flesh: LiveSkin | None = None
        self._coloured: tuple | None = None  # (package, the colours its file came with)
        self.whole = True  # a drag moves the whole body
        self.live = True  # keying a pose fills the frames to its neighbours
        self.hips: str | None = None  # the joint that carries the whole body
        self.pins: dict[str, bool] = {}  # clicked: True holds, False lets go of a foot that would hold
        self._standing: list[str] = []  # what holds without a click (planted feet, pose_pin)
        self._pull = None  # the whole-body drag under way (orrunfx.character.core.rig.fullbody.Drag)
        self.root4 = np.zeros(4)  # the body's x, y, z, yaw at the current frame (what ``root`` is made of)
        self.tween_mode = "tween"
        self.tweening = False  # the In-between slider is held: the controls show its pose, nothing is keyed yet
        self.ghost_on = False
        self._ghost_posed: dict[int, tuple] = {}
        self.ghost_weight = 1.0
        self.ghost_data = None  # character.motion.Ghost, or None while it is worked out
        self.ghost_note = ""  # why there is none
        self._ghost_sig = None
        self.show_ghost_state = None  # the Lens's words about the ghost, while they are on show
        self.on_ghost = lambda: None  # the Lens and the Dope Sheet follow a new ghost (the window sets it)
        self.blend = 1.0  # how far Apply goes toward a library pose (the Lens slider)
        self.closed = False  # the window is closing: the live skin is gone for good
        from PySide6.QtCore import QObject

        from .ui_results import UiResults

        # RigControls is not a QObject: this child of the window carries the live skin's results, so Qt drops
        # them with the window (issue 388), and each new LiveSkin supersedes the last one's queued meshes
        self.results = UiResults(window if isinstance(window, QObject) else None, name="pose-results")
        gone = getattr(window, "destroyed", None)
        if gone is not None:  # a window deleted without closeEvent (test teardown) stops the flesh too (issue 388)
            gone.connect(lambda *_: self.shutdown())

    def shutdown(self) -> None:
        """The window is closing: stop the live skin so nothing reaches a torn-down window."""
        self.closed = True
        self.flesh_on = False
        results = getattr(self, "results", None)
        if results is not None and _alive(results):
            results.close()
        if self.flesh is not None:
            self.flesh.close()
            self.flesh = None

    # ---------------------------------------------------------------- state
    def set_on(self, on: bool) -> None:
        self.on = bool(on)
        self.tweening = False
        if not self.on and self.painting():
            self.w.weights.set_on(False)
        if not self.on:
            self._clear_flesh()
        self.w._refresh_handles()
        if self.on:
            self._show_flesh()

    def set_onion(self, on: bool) -> None:
        self.onion = bool(on)
        if not self.onion:
            self._set_ghost_meshes([])
        self.w._refresh_handles()
        self._show_flesh()
        self.w.viewport.update()

    def set_onion_count(self, n: int) -> None:
        self.onion_count = max(1, min(ONION_MAX, int(n)))
        self.set_onion(self.onion)

    def set_flesh(self, on: bool) -> None:
        self.flesh_on = bool(on)
        if self.flesh_on:
            self._show_flesh()
        else:
            self._clear_flesh()

    def time(self) -> float:
        return float(self.w.slider.value()) / float(self.w.engine.scene.settings.fps)

    def gizmos(self) -> list:
        """The rig's controls for the selected character, or none (tool off, no character selected)."""
        sel = getattr(self.w, "selected", None)
        if not self.on or not sel:
            self._clear_flesh()
            return []
        try:
            obj = self.w.engine.get_object(sel)
        except Exception:  # noqa: BLE001 - removed meanwhile
            return []
        if obj.get("kind") != "character":
            self._clear_flesh()
            return []
        if self.tweening and sel != self.name:  # another body was picked with the slider still held
            self.tweening = False
        if not (self.dragging or self.tweening):
            if not self.w.limits_ready(obj["package"]):
                self.positions = {}
                if sel != self.name:  # Key, Reset and the rest must never reach the body posed before
                    self.name, self.lim, self.q = None, None, None
                return []
            try:
                self.load(sel, obj)
            except Exception as e:  # noqa: BLE001 - a package without a rig: say so, draw nothing
                self.positions = {}
                self.w.notice(f"{sel} can't be posed: {e}", 5000)
        if self.painting():
            return []  # the brush has the body
        return [RigGizmo(self)] if self.positions else []

    def painting(self) -> bool:
        """The skin weights of the body being posed are painted (weight_paint.py)."""
        w = getattr(self.w, "weights", None)
        return w is not None and w.on and w.win.selected == self.name

    def load(self, name: str, obj: dict | None = None) -> None:
        from ..character.core.rig import control

        from ..character.commands import _rig_limits

        obj = obj or self.w.engine.get_object(name)
        if name != self.name:
            self.pins, self.ghost_data, self._ghost_sig = {}, None, None
        self.name, self.package = name, obj["package"]
        self.offset = np.asarray(obj.get("position", (0.0, 0.0, 0.0)), float)
        self._set_root(self._root4_at(self.time()))
        self.lim = lim = _rig_limits(self.package, obj["limits"])
        pose = self.w.engine.char_rig_pose(name, self.time())
        self.q = control.dofs_of(lim, pose["euler"])
        from ..character import control_shapes as CS
        from ..character import controls as CT
        from ..character.rig_settings import locked_at

        rig = obj.get("rig") or {}
        self.look, self.locks, self.quiet = rig.get("look", {}), locked_at(rig, lim), set(rig.get("hidden", ()))
        every = CT.controls(lim)
        own = {j: g for g, js in rig.get("groups", {}).items() for j in js if g in self.quiet}  # a group of the animator's own
        self.info = {c.joint: c for c in every}
        self.controls = [c.joint for c in every if c.group not in self.quiet and c.joint not in own]
        if rig.get("solo"):
            self.quiet = {c.group for c in every}
            self.controls = [c.joint for c in every if c.joint in rig["groups"][rig["solo"]]]
        self.ends = {c.joint for c in every if c.shape == "box"}
        self.fine = {c.joint for c in every if c.shape == "dot"}
        self.outlines = CS.outlines(lim, self.look)
        self.turns = {c.joint: self._turner(lim, c.joint, c.turns) for c in every}
        self.bones, self.bones_all = [], []
        for c in every:  # from each control to the nearest one above it
            up = int(lim.parents[lim.sk.index(c.joint)])
            while up >= 0 and lim.sk.joints[up] not in self.info:
                up = int(lim.parents[up])
            if up >= 0:
                self.bones_all.append((c.joint, lim.sk.joints[up]))
            if up >= 0 and c.group not in self.quiet:
                self.bones.append((c.joint, lim.sk.joints[up]))
        self.hips = _hips(lim) if self.whole else None
        if self.hips and self.hips not in self.controls and "Body" not in self.quiet:
            self.controls.insert(0, self.hips)
        if self.hips:
            self.turns[self.hips] = self.hips
        from ..character import rig_settings as RS
        from ..character import travel as T
        from ..character.anim_tools import held_joints

        c = self.w.engine.scene.find(name)
        self.limbs, self.tall = RS.limbs(lim), max(float(np.ptp(lim.bind[:, 2, 3])), 1e-3)
        self.grips = CS.grips(lim)
        self.faces = {limb: lim.sk.joints[T._limb_of(lim, js).face] for limb, js in self.limbs.items()}
        f = self.time() * float(c.fps) if c is not None else 0.0
        self.led = {limb: T.led_at(c, limb, f) if c is not None else 0.0 for limb in self.limbs}
        self.follows = {limb: RS.follow_at(rig, limb, f) for limb in self.limbs}
        self.far = {limb: RS.aim_of(rig, limb) for limb in self.limbs}
        self._standing = held_joints(c, lim, self.time() * float(c.fps), self.q, self._root4_at(self.time())) if c is not None else []
        rest = control.reach(lim, np.zeros(lim.D))  # joints that rest at a range end (knee, jaw) are fine there
        self.rest_room = {j: v["margin"] for j, v in rest.items()}
        self.ghosts = self._ghosts(obj) if self.onion else []
        self._update()
        self._ask_ghost()

    @staticmethod
    def _turner(lim, joint: str, own: str) -> str:
        """The joint that turns when ``joint`` is dragged: the nearest one above it that can."""
        has = {int(j) for j in lim._dof_joint}
        up = int(lim.parents[lim.sk.index(joint)])
        while up >= 0 and up not in has:
            up = int(lim.parents[up])
        return lim.sk.joints[up] if up >= 0 else own

    def _root4_at(self, t: float) -> np.ndarray:
        from ..solvers.character import root_at

        c = self._character()
        return np.array((root_at(c, t) if c is not None else None) or (0.0,) * 4, float)

    def _root_at(self, t: float) -> np.ndarray:
        from ..solvers.character import root_matrix

        return root_matrix(self._root4_at(t))

    def _set_root(self, root4) -> None:
        from ..solvers.character import root_matrix

        self.root4 = np.array(root4, float)
        self.root = root_matrix(self.root4)

    def _place(self, t: np.ndarray, root: np.ndarray | None = None) -> np.ndarray:
        """Skeleton-frame points (..., 3) where the scene shows them: the root track, then the position."""
        m = self.root if root is None else root
        return np.asarray(t, float) @ m[:3, :3].T + m[:3, 3] + self.offset

    def _unplace(self, p: np.ndarray) -> np.ndarray:
        m = self.root
        return (np.asarray(p, float) - self.offset - m[:3, 3]) @ m[:3, :3]

    def _ghosts(self, obj: dict) -> list[tuple[str, dict[str, np.ndarray]]]:
        """The poses of the nearest keys before and after the playhead (none on that side: nothing)."""
        from ..character.core.rig import control

        from ..solvers.character import pose_at

        t = self.time()
        n = self.onion_count
        times = sorted({round(float(k["time"]), 6) for k in obj.get("keys", [])})
        before = [x for x in times if x < t - 1e-6][-n:]
        after = [x for x in times if x > t + 1e-6][:n]
        c = self.w.engine.scene.find(self.name)
        out, self.ghost_poses = [], []
        for token, ks in (("rig.onion.before", before), ("rig.onion.after", after)):
            for x in ks:
                # the pose as it plays at that key (per-joint keys: other joints between their own keys)
                euler = {j: list(v) for j, v in pose_at(c, x, self.lim).items()}
                q = control.dofs_of(self.lim, euler)
                _, tr = self.lim.world(q[None])
                tr = self._place(tr[0], self._root_at(x))
                out.append((token, {n: tr[i] for i, n in enumerate(self.lim.sk.joints)}))
                self.ghost_poses.append((token, control.euler_of(self.lim, q), x))
        return out

    def _update(self) -> None:
        from ..character.core.rig import control

        lim = self.lim
        R, t = lim.world(np.stack([np.asarray(self.q, float), np.zeros(lim.D)]))
        R, t = self._constrained(R, t)
        t = self._place(t[0])
        self.positions = {n: t[i] for i, n in enumerate(lim.sk.joints)}
        self.facing = {n: self.root[:3, :3] @ R[0, i] for i, n in enumerate(lim.sk.joints)}
        up = {c: p for c, p in self.bones}
        below: dict[str, str] = {}
        for c, p in self.bones:
            below.setdefault(p, c)
        self.along = {}
        for j in self.info:  # a ring stands square to the bone below it; at a limb's end, to the one above
            a, b = (j, below[j]) if j in below else (up.get(j), j)
            if a in self.positions and b in self.positions:
                d = self.positions[b] - self.positions[a]
                if np.linalg.norm(d) > 1e-6:
                    self.along[j] = d / np.linalg.norm(d)
        for j, c in self.info.items():
            if c.shape == "body":  # flat round the body as it stands at rest, and carried along by its joint
                i = lim.sk.index(j)
                self.along[j] = self.root[:3, :3] @ R[0, i] @ R[1, i].T @ np.array([0.0, 0.0, 1.0])
        self._rings_now = None
        self._place_leads()
        r = control.reach(lim, self.q)
        # room left counts only what the pose used up: a joint no tighter than at rest shows full room
        self.margin = {j: v["margin"] for j, v in r.items()}  # the true room left, for the hint line
        rest = self.rest_room
        self.room = {j: (1.0 if v["margin"] >= rest.get(j, 0.0) - 0.02 else v["margin"]) for j, v in r.items()}
        self.why = {j: v["why"] for j, v in r.items()}
        page = getattr(self.w, "pose_page", None)
        if page is not None and page.isVisible():
            page.follow()
        hand = getattr(self.w, "hand_window", None)
        if hand is not None and hand.isVisible():
            hand.reload()
        self._show_flesh()

    def _constrained(self, R: np.ndarray, t: np.ndarray):
        """The joints as the bone constraints leave them, so that the controls sit on the body."""
        from ..character import constraints as CO
        from ..character import drivers as DR
        from ..solvers.character import pose_dofs

        c = self.w.engine.scene.find(self.name) if self.name else None
        if c is not None and DR.moves(c, DR.TURN):
            euler = control_euler(self.lim, self.q)
            if (now := DR.turned(c, euler, self.time(), tuple(self.root4))) is not euler:
                R, t = R.copy(), t.copy()
                R[:1], t[:1] = self.lim.world(np.asarray(pose_dofs(self.lim, now), float).reshape(1, -1))
        if c is None or not CO.works(c):
            return R, t
        M = np.tile(np.eye(4), (R.shape[1], 1, 1))
        M[:, :3, :3], M[:, :3, 3] = R[0], t[0]
        try:
            M = CO.constrained(c, self.lim, M, self.time(), self.root4)
        except ValueError:
            return R, t
        R, t = R.copy(), t.copy()
        R[0], t[0] = M[:, :3, :3] / np.maximum(np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True), 1e-9), M[:, :3, 3]
        return R, t

    def limb_of(self, joint: str | None) -> str | None:
        """The arm or leg that ``joint`` is one of the three joints of."""
        return next((limb for limb, js in self.limbs.items() if joint in js), None)

    def joint_of(self, part: str) -> str | None:
        """The joint a control stands for: a box its hand or foot, an aim its elbow or knee."""
        if part.startswith((GRIP, AIM)):
            return self.limbs[part.partition(":")[2]][2 if part.startswith(GRIP) else 1]
        if part.startswith("turn:"):
            return self.part if self.part in self.positions else None
        return part if part in self.positions else None

    def _place_leads(self) -> None:
        from ..character import controls as CT
        from ..character import travel as T

        self.extra = {}
        for limb, js in self.limbs.items():
            if CT.group(js[-1]) in self.quiet and js[-1] not in self.controls:
                continue
            face = self.faces[limb]
            self.extra[GRIP + limb] = self.positions[face] + self.grips[limb].centre @ self.facing[face].T
            if self.led[limb] > 0.01:
                self.extra[AIM + limb] = self._place(T.aim_point(self.lim, self.q, js, self.far[limb]))
        if "Body" not in self.quiet:
            self.extra[MASTER] = np.array([*(self.root4[:2] + self.offset[:2]), self.offset[2] + max(self.root4[2], 0.0)])
        self._place_curves()

    def _place_curves(self) -> None:
        """The points that bend a tail, a tentacle or a back."""
        c = self._character()
        self.curves = {}
        if c is None or not c.rig.get("curves"):
            return
        for one in self.w.engine.list_bone_curves(self.name, float(self.w.slider.value()))["curves"]:
            self.curves[one["id"]] = [f"{POINT}{one['id']}.{k + 1}" for k in range(len(one["points"]))]
            self.extra |= dict(zip(self.curves[one["id"]], np.asarray(one["points"], float), strict=True))

    # ---------------------------------------------------------------- live skin
    def _show_flesh(self) -> None:
        """Pose the body's skin to the controls (no cook), on a thread: a slow body is redrawn at most every few frames
        while dragging."""
        if not self.closed and self.on and self.lim is not None and self.painting():
            return self.w.weights.show()
        if self.closed or not (self.on and self.flesh_on and self.name and self.lim is not None):
            return
        sel = getattr(self.w, "selected", None)
        if sel != self.name:
            return
        try:
            obj = self.w.engine.get_object(self.name)
        except Exception:  # noqa: BLE001 - removed meanwhile
            return
        if self.flesh is None or not self.flesh.serves(self.name, obj):
            if self.flesh is not None:
                self.flesh.close()
            self.flesh = LiveSkin(self.name, obj, self._flesh_ready, self.results)
        import dataclasses

        c = self.w.engine.scene.find(self.name)
        snap = dataclasses.replace(c) if c is not None else None  # the thread reads a copy, never the scene
        if snap is not None and self.face_try:  # the head window holds a dot: the body shows the face before it is keyed
            from ..anim import keys as K
            from ..character.face import CHANNEL

            snap.channels = {**c.channels, **{CHANNEL + n: [K.make(0.0, float(v), "constant")] for n, v in self.face_try.items()}}
        if snap is not None:  # what its drivers read
            object.__setattr__(snap, "pose_now", (self.time(), control_euler(self.lim, self.q), tuple(self.root4)))
        self.flesh.request(control_euler(self.lim, self.q), snap, self.time(), tuple(self.root4))
        if self.onion:  # no neighbouring keys: an empty request clears the last ghosts
            self.flesh.request_ghosts(self.ghost_poses, snap)

    def _flesh_ready(self) -> None:
        """Called on the UI thread when the live skin has a new mesh."""
        if self.flesh is None or self.closed or not _alive(self.w):
            return
        if not (self.on and self.flesh_on) or getattr(self.w, "selected", None) != self.name:
            return  # a pose that finished after the tool was turned off or the selection moved on
        mesh = self.flesh.mesh
        vp = self.w.viewport
        if mesh is not None:
            vp.live_characters = {self.name: {"mesh": mesh, "source": "pose", "hair": mesh.get("hair"),
                                              "outfit": mesh.get("outfit"), "look": self._file_look(mesh["triangles"])}}
        self._set_ghost_meshes(self.flesh.ghosts if self.onion else [])
        vp.update()

    def _file_look(self, tris):
        """The colours the body's file came with (kept: every tick asks)."""
        if self._coloured is None or self._coloured[0] != self.package:
            self._coloured = (self.package, CV.file_look(self.package, tris))
        return self._coloured[1]

    def _set_ghost_meshes(self, ghosts: list) -> None:
        vp = getattr(self.w, "viewport", None)
        if vp is not None:
            vp.live_ghosts = list(ghosts)

    def _clear_flesh(self) -> None:
        """Stop the live skin (its thread goes) and give the viewport back the cooked frame."""
        if self.flesh is not None:
            self.flesh.close()
            self.flesh = None
        vp = getattr(self.w, "viewport", None)
        if vp is not None and (getattr(vp, "live_characters", None) or getattr(vp, "live_ghosts", None)):
            vp.live_characters = {}
            vp.live_ghosts = []
            vp.update()

    # ---------------------------------------------------------------- dragging
    def hint(self, joint: str) -> str:
        up = self.turns.get(joint, joint)
        m = self.margin.get(up, 1.0)
        why = self.why.get(up, "") if m < NEAR else ""
        text = f"{nice(joint)} · {max(0, round(100 * m))}% {NAMES['room']}"
        return f"{text} · {why}" if why else text

    def held(self) -> set[str]:
        """The joints a drag keeps where they are: what stands or is pinned, and the hands and feet that lead their limb."""
        led = {js[-1] for js in self.limbs.values() if self._leads(js[-1]) and self.pins.get(js[-1], True)}
        if not self.whole:
            return led
        return led | {j for j in self._standing if self.pins.get(j, True)} | {j for j, on in self.pins.items() if on}

    def _leads(self, joint: str) -> bool:
        """Whether this hand or foot leads its limb and stays put in the world."""
        return any(joint == js[-1] and self.led[limb] >= 0.5 and self.follows[limb] == "world" for limb, js in self.limbs.items())

    def click(self, joint: str) -> None:
        """A click on a joint picks it: its turn rings and its card show. A click on the picked one pins it where it is, or lets
        it go (a toe stands for its foot)."""
        from ..character.motion import feet

        if self.lim is None:
            return
        if joint != self.part:
            self.pick(joint)
            return
        ids = self.lim.sk.joints
        joint = next((f.joint for f in feet(self.lim) if joint in [ids[i] for i in f.ids]), joint)
        if self.whole and joint in self.positions:
            on = joint not in self.held()
            if on == (joint in self._standing or self._leads(joint)):
                self.pins.pop(joint, None)
            else:
                self.pins[joint] = on
            self.w.notice(f"{nice(joint)} {'pinned' if on else 'let go'}", 3000)
        self._card()
        self.w.viewport.update()

    def pick(self, joint: str) -> None:
        """Have this joint's control in hand, without turning or pinning anything."""
        if self.lim is None or joint not in self.lim.sk.joints:
            return
        self.part, self.joint = joint, self.turns.get(joint, joint)
        self._card()
        self.w._refresh_handles()
        self.w.viewport.update()

    def _card(self) -> None:
        """The Pose page shows the picked joint."""
        page = getattr(self.w, "pose_page", None)
        if page is not None:
            page.reload()

    def clear_pins(self) -> None:
        self.pins = {}
        self.w.viewport.update()

    # ---------------------------------------------------------------- turning
    def rings(self) -> list[dict]:
        """A row per way the picked joint turns: its ``part``, ``axis`` and ``zero`` (where the bone points across it) in the scene,
        ``angle``, how far it goes (``low``, ``high``) and whether it is ``locked``."""
        from ..character import controls as CT

        j = self.part
        if self.lim is None or j not in self.controls or j not in self.positions or self.tweening:
            return []
        if self._rings_now is not None and self._rings_now[0] == j:
            return self._rings_now[1]
        lim, out = self.lim, []
        turns = self.info[j].turns if j in self.info else j
        card = CT.on_card(lim, turns)
        if card:
            ways = CT.axes(lim, self.q, [k for k, _j, _d in card]) @ self.root[:3, :3].T
            bone = self.along.get(turns, np.array([0.0, 0.0, -1.0]))
            for (k, joint, d), a in zip(card, ways, strict=True):
                z = bone - a * (bone @ a)
                if np.linalg.norm(z) < 0.3:  # the turn is about the bone itself: any side will do
                    z = HV.H.ring_basis(a)[0]
                out.append({"part": f"{TURN}{joint}:{d}", "k": k, "joint": joint, "dof": d, "axis": a, "zero": z / np.linalg.norm(z),
                            "angle": float(self.q[k]), "low": float(lim.range_lo[k]), "high": float(lim.range_hi[k]), "locked": k in self.locks})  # fmt: skip
        self._rings_now = (j, out)
        return out

    def _turn(self, part: str, args: dict, final: bool) -> None:
        """A turn ring is dragged: the picked joint turns by itself; hands and feet that hold stay where they are."""
        from ..character import controls as CT

        lim = self.lim
        assert lim is not None and self.part is not None
        if not self.dragging or (part != FREE and part not in self._ring0):  # (a drag that was dropped half way starts anew)
            self.dragging = True
            self._q0, self._r0 = np.asarray(self.q, float).copy(), self.root4.copy()
            self._ring0 = {g["part"]: g for g in self.rings()}
            self._round = 0.0
            f, _, _ = self.w.viewport.camera.basis()
            self._ring_view = f
            self._pull = None
        by = float(args.get("by", 0.0))
        self._round += (by - self._round + 180.0) % 360.0 - 180.0  # past half a turn it goes on, not back
        q = self._q0.copy()
        if part == FREE:
            R = CT.about(self.root[:3, :3].T @ self._ring_view, self._round)
            q = CT.turn_free(lim, q, next(iter(self._ring0.values()))["joint"], R)
        else:
            q[self._ring0[part]["k"]] += self._round
        joint = self.info[self.part].turns if self.part in self.info else self.part
        q = self._keep_held(q, joint)
        if not lim.allowed(q):
            q = np.asarray(lim.project(q), float).reshape(-1)
        self.q = q
        self._update()
        rows = " · ".join(f"{CT.turn_words(g['joint'], g['dof'])[0]} {self.q[g['k']]:.0f}°" for g in self.rings())
        self.w.notice(f"{CT.label(joint)} · {rows}", 4000)
        if final:
            self.dragging = False
            self.key()
        self.w.viewport.update()

    def turn_keys(self) -> None:
        """R: the picked joint turns with the mouse or by typed degrees."""
        from ..character import controls as CT
        from .turn_keys import TurnKeys

        rings = self.rings()
        if not rings or self.part is None:
            self.w.notice("Pick a joint of the body first", 4000)
            return
        view = -np.asarray(self.w.viewport.camera.basis()[0], float)

        def show(axis: np.ndarray, deg: float) -> None:
            if abs(float(axis @ view)) > 1 - 1e-9:
                part = FREE if len(rings) > 1 else rings[0]["part"]
            else:  # the way it turns that is nearest to that axis
                part = max(rings, key=lambda g: abs(float(g["axis"] @ axis)))["part"]
            g = next((g for g in rings if g["part"] == part), None)
            if self.dragging:  # each step counts from where it began
                self.q, self._round = self._q0.copy(), 0.0
            self._turn(part, {"by": deg if g is None or float(g["axis"] @ axis) >= 0 else -deg}, False)

        def keep() -> None:
            self.dragging = False
            self.key()

        def drop() -> None:
            self.cancel()
            self.w.viewport.update()

        joint = self.info[self.part].turns if self.part in self.info else self.part
        self.turning = TurnKeys(self.w, CT.label(joint), self.positions[self.part], show, keep, drop)

    # the Pose page's sliders: show while held, key when let go
    def edit(self, change, joint: str | None = None) -> None:
        """Show the pose ``change(q)`` makes of the one the edit began with; ``joint``: the one turned, so what holds stays put."""
        if self.lim is None:
            return
        if not self.dragging:
            self.dragging, self._pull = True, None
            self._q0, self._r0 = np.asarray(self.q, float).copy(), self.root4.copy()
        q = np.asarray(change(self._q0.copy()), float)
        if joint is not None:
            q = self._keep_held(q, joint)
        if not self.lim.allowed(q):
            q = np.asarray(self.lim.project(q), float).reshape(-1)
        self.q = q
        self._update()
        self.w.viewport.update()

    def end_edit(self) -> None:
        if self.dragging:
            self.dragging = False
            self.key()

    def _keep_held(self, q, joint: str) -> np.ndarray:
        """``q`` with the hands and feet that hold put back where they were and facing as they did, when what turned is the body
        they hang from. A turned knee or elbow moves its own foot or hand: that is what was asked for."""
        from ..character.travel import hand_at, reach

        lim, held = self.lim, self.held()
        for j in held:  # what is no hand or foot of an arm or leg with three joints: a paw, a pinned toe
            if any(j == js[-1] or _below(lim, j, js[-1]) for js in self.limbs.values()):
                continue
            has = {int(k) for k in lim._dof_joint}
            limb = (*reversed([lim.sk.joints[i] for i in _ups(lim, lim.sk.index(j)) if i in has][:2]), j)
            if len(limb) == 3 and joint not in limb and _below(lim, limb[0], joint):
                E = hand_at(lim, self._q0, limb)
                q = reach(lim, q, limb, E[:3, 3], E[:3, :3])
        also = {limb for limb, js in self.limbs.items() if any(j == js[-1] or _below(lim, j, js[-1]) for j in held)}
        return self._led(q, joint=joint, also=also)

    def _led(self, q, **how) -> np.ndarray:
        """``q`` with the hands and feet that lead their limb where they were when the drag began, or along with what they follow."""
        from ..character.travel import kept

        c = self._character()
        if c is None:
            return q
        but = {*how.pop("but", ()), *(limb for limb, js in self.limbs.items() if not self.pins.get(js[-1], True))}
        return kept(c, self.lim, self.time() * float(c.fps), self._q0, q, self._r0, self.root4, but=but, **how)

    def on_drag(self, gizmo, part: str, args: dict, final: bool) -> None:
        from ..character.core.rig import control
        from ..character.core.rig.freedom import locked

        if part.startswith(TURN):
            if self.lim is None or self.part is None:
                return
            if args.get("click"):  # its rings lie over the joint in hand: a click there is a click on it
                self.click(self.part)
            else:
                self._turn(part, args, final)
            return

        if self.lim is None:
            return
        if part.startswith(POINT):
            return self._bend(part, args, final)
        limb = part.partition(":")[2] if part.startswith((GRIP, AIM)) else self.limb_of(part)
        aims = part.startswith(AIM) or (limb is not None and self.led[limb] >= 0.5 and part == self.limbs[limb][1])
        if part in self.extra or part in (MASTER_TURN, MASTER_LIFT):
            if part.startswith(MASTER):
                return self._carry(part, args, final)
            if args.get("click"):
                return self.pick(self.limbs[limb][1 if aims else 2])
            if not aims:  # its box is dragged: that is its hand
                if not self.dragging:
                    self._grip0 = np.asarray(self.extra[part], float).copy()
                    self._by_grip = True
                args = {**args, "by": np.asarray(args["to"], float) - self._grip0} if "to" in args else args
                args.pop("to", None)
                part = self.limbs[limb][2]
        if args.get("click"):
            self.click(part)
            return
        if aims:
            return self._aim(limb, part, args, final)
        if part not in self.positions:
            return
        leads = limb is not None and part == self.limbs[limb][2] and (self.led[limb] >= 0.5 or self._by_grip)
        self.part, self.joint = part, self.turns.get(part, part)
        if not self.dragging:
            self.dragging = True
            self._start = {k: np.asarray(v, float).copy() for k, v in self.positions.items()}
            self._q0, self._r0 = np.asarray(self.q, float).copy(), self.root4.copy()
            self._free = locked(self.lim, self.q, self.locks)
            self._pull = self._begin_pull(part) if self.whole else None
        to = np.asarray(args["to"], float) if "to" in args else self._start[part] + np.asarray(args.get("by", (0.0,) * 3), float)
        # mid-drag a few warm-started steps per mouse move keep the redraw quick (each move starts where the
        # last ended, so the hand keeps up); the release solves fully before it keys
        iters = RELEASE_ITERS if final else DRAG_ITERS
        if leads and not self.whole:  # the hand goes there, the body stays
            self.q = self._lead(limb, self._q0, self._unplace(to))
        elif self._pull is not None:
            from ..character.motion import turn

            back = turn(self._r0[3])
            r = self._pull.move((to - self.offset - self._r0[:3]) @ back, iters)
            self.q = r.q
            self._set_root(self._r0 + [*(back @ r.shift), 0.0])
            self.q = self._led(self.q, but={limb} - {None})
            if leads:
                self.q = self._lead(limb, self.q)
        else:
            chain = 2 if part in self.ends else 1
            goal = control.Goal(part, tuple(self._unplace(to)), chain=chain)
            self.q = control.solve(self._free, [goal], self.q, iters=iters, starts=0).q
        self._update()
        self.w.notice(self.hint(part), 4000)
        if final:
            self.dragging, self._pull, self._by_grip = False, None, False
            self.key()
        self.w.viewport.update()

    def _lead(self, limb: str, q, to=None) -> np.ndarray:
        """``q`` with the hand of ``limb`` at ``to`` (skeleton space; None: where it is), facing as when the drag began and with its elbow
        still pointing at its aim."""
        from ..character import travel as T
        from ..solvers.character import root_matrix

        js = self.limbs[limb]
        M = np.linalg.inv(self.root) @ root_matrix(self._r0)
        facing = M[:3, :3] @ T.hand_at(self.lim, self._q0, js)[:3, :3]
        aim = M[:3, :3] @ T.aim_point(self.lim, self._q0, js, self.far[limb]) + M[:3, 3]
        return T.reach(self.lim, q, js, T.hand_at(self.lim, q, js)[:3, 3] if to is None else to, facing, aim)

    def _begin(self) -> None:
        self.dragging, self._pull = True, None
        self._start = {k: np.asarray(v, float).copy() for k, v in (*self.positions.items(), *self.extra.items())}
        self._q0, self._r0 = np.asarray(self.q, float).copy(), self.root4.copy()

    def _aim(self, limb: str, part: str, args: dict, final: bool) -> None:
        """The elbow or knee is pointed somewhere else; the hand or foot stays where it is."""
        from ..character import travel as T

        js = self.limbs[limb]
        self.part, self.joint = js[1], js[0]
        if not self.dragging:
            self._begin()
        to = np.asarray(args["to"], float) if "to" in args else self._start[part] + np.asarray(args.get("by", (0.0,) * 3), float)
        self.q, far = T.aimed(self.lim, self._q0, js, self._unplace(to))
        if part.startswith(AIM):
            self.far[limb] = far
        self._update()
        self.w.notice(f"{nice(js[1])} aim", 4000)
        if final:
            self.dragging = False
            if part.startswith(AIM):
                self.w._graph_edit("limb_aim", name=self.name, limb=limb, to=[float(x) for x in to], frame=float(self.w.slider.value()), live=self.live)
            else:
                self.key()
        self.w.viewport.update()

    def _bend(self, part: str, args: dict, final: bool) -> None:
        """A point of a curve is pulled: the bones follow when it is let go."""
        curve, _, point = part[len(POINT) :].rpartition(".")
        if args.get("click"):
            self.w.notice(f"{curve}, point {point}: drag it to bend the bones", 4000)
            return
        if not self.dragging:
            self._begin()
        to = np.asarray(args["to"], float) if "to" in args else self._start[part] + np.asarray(args.get("by", (0.0,) * 3), float)
        self.extra[part] = to
        if final:
            self.dragging = False
            self.w._graph_edit("pull_bone_curve", name=self.name, curve=curve, point=int(point), to=[float(x) for x in to], frame=float(self.w.slider.value()))
        self.w.viewport.update()

    def _carry(self, part: str, args: dict, final: bool) -> None:
        """The ring on the ground: the whole person goes along as it stands."""
        if args.get("click"):
            self.part = MASTER
            self._card()
            return
        self.part = MASTER
        if not self.dragging:
            self._begin()
        r = self._r0.copy()
        if part == MASTER_TURN:
            r[3] += float(args.get("by", 0.0))
        else:
            by = np.asarray(args["to"], float) - self._start[MASTER] if "to" in args else np.asarray(args.get("by", (0.0,) * 3), float)
            r[:3] += by * ([0, 0, 1] if part == MASTER_LIFT else [1, 1, 0])
        self._set_root(r)
        self._update()
        self.w.notice(f"{self.name} · {r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f} m · {r[3]:.0f}°", 4000)
        if final:
            self.dragging = False
            self.key()
        self.w.viewport.update()

    def carry_to(self, **to: float) -> None:
        """Typed numbers for the whole person: x, y, z in metres, turn in degrees."""
        r = self.root4.copy()
        for k, v in to.items():
            r[("x", "y", "z", "turn").index(k)] = v
        self._set_root(r)
        self._update()
        self.key()

    def lead(self, limb: str, led: float | None = None, follows: str | None = None, ease: bool = False) -> None:
        """Say what leads an arm or leg from this frame on, and what its hand goes along with."""
        self.w._graph_edit("limb_ik", name=self.name, limb=limb, led=led, follows=follows, frame=float(self.w.slider.value()), ease=ease)

    def _begin_pull(self, part: str):
        from ..character.core.rig import fullbody as FB

        assert self.lim is not None
        pins = [FB.pin_here(self.lim, self.q, j) for j in sorted(self.held() - {part}, key=self.lim.sk.index)]
        return FB.Drag(self._free, self.q, part, pins, firm=set(self.pins))

    def cancel(self) -> None:
        if self.dragging and getattr(self, "_q0", None) is not None:
            self.q = self._q0
            self._set_root(self._r0)
            self._update()
        self.dragging, self.tweening, self._pull, self._by_grip = False, False, None, False

    # ---------------------------------------------------------------- Pose panel actions
    def key(self) -> None:
        if self.name and self.lim is not None:
            self.w._graph_edit("pose_key", name=self.name, frame=float(self.w.slider.value()),
                               pose=self.lim.as_pose(self.q), root=[float(x) for x in self.root4], live=self.live)

    def set_whole(self, on: bool) -> None:
        self.whole = bool(on)
        self.w._refresh_handles()

    def set_live(self, on: bool) -> None:
        self.live = bool(on)

    def reset(self) -> None:
        if self.name and self.lim is not None:
            self.q = np.zeros(self.lim.D)
            self._set_root([*self.root4[:2], 0.0, self.root4[3]])  # standing, wherever it has walked to
            self._update()
            self.key()

    def mirror(self) -> None:
        """The left side's pose onto the right, mirrored (any skeleton: sides by name, signs found by probing)."""
        self._mirrored("left")

    def flip(self) -> None:
        """Swap the two sides of the pose."""
        self._mirrored("flip")

    def _mirrored(self, side: str) -> None:
        from ..character.core.rig import control

        if not self.name or self.lim is None:
            return
        lim = self.lim
        q = control.mirror(lim, self.q, side)
        if not lim.allowed(q):
            q = np.asarray(lim.project(q)).reshape(-1)
        self.q = q
        self._update()
        self.key()

    # ---------------------------------------------------------------- in-betweens
    def show_tween(self, amount: float) -> str:
        """The In-between slider moves: show the pose it would key at this frame. Answers why it can't, or ""."""
        from ..character.anim_tools import tween_pose

        if not self.name or self.lim is None:
            return NAMES["tween_no"]
        c = self.w.engine.scene.find(self.name)
        try:
            q, root = tween_pose(c, self.lim, self.time() * float(c.fps), float(amount), self.tween_mode)
        except ValueError:
            self.w.notice(NAMES["tween_no"], 4000)
            return NAMES["tween_no"]
        self.tweening = True
        self.q = q
        self._set_root(root)
        self._update()
        self.w.viewport.update()
        return ""

    def key_tween(self, amount: float) -> None:
        """The slider is let go: key the pose as a breakdown."""
        if self.tweening and self.name:
            self.tweening = False
            self.w._graph_edit("anim_tween", name=self.name, frame=float(self.w.slider.value()), amount=float(amount),
                               mode=self.tween_mode)

    def fill_all(self, on: bool) -> None:
        if self.name:
            self.w._graph_edit("anim_inbetween", name=self.name, on=bool(on))

    def bake(self) -> None:
        if self.name:
            self.w._graph_edit("anim_bake", name=self.name)

    def _character(self):
        """The rigged character; None with none, or when it has just been deleted and Rig mode hasn't been left yet."""
        return next((o for o in self.w.engine.scene.objects() if o.name == self.name), None) if self.name else None

    def hold_state(self) -> str:
        """What the animator said about the joint picked last at this frame ("auto": nothing)."""
        c = self._character()
        f = self.time() * float(c.fps) if c is not None else 0.0
        return next((x["state"] for x in (c.contacts if c is not None else [])
                     if x["joint"] == self.picked() and x["start"] - 1e-3 <= f <= x["end"] + 1e-3), "auto")  # fmt: skip

    def picked(self) -> str | None:
        """The control picked last, if this body has it."""
        return self.part if self.part in self.positions else None

    def set_hold(self, state: str) -> None:
        """Say what the picked joint does from the key before this frame to the key after."""
        j = self.picked()
        c = self._character()
        if j is None or c is None:
            return
        s = float(self.w.engine.scene.settings.fps)
        f, frames = float(self.w.slider.value()), sorted(k.time * s for k in c.keys)
        a = max((x for x in frames if x <= f + 1e-3), default=0.0)
        b = min((x for x in frames if x > f + 1e-3), default=max(f, a) + 1.0)
        self.w._graph_edit("pose_pin", name=self.name, joint=j, start=a, end=b, state=state)

    # ---------------------------------------------------------------- the physics ghost
    def set_ghost(self, on: bool) -> None:
        self.ghost_on = bool(on)
        self._ghost_sig = None
        self.ghost_data = None
        self._ask_ghost()
        self.on_ghost()
        self.w.viewport.update()

    def _ghost_range(self, c) -> tuple[float, float] | None:
        """The character frames it looks at: all of them, or a stretch round the playhead of a long motion."""
        frames = [k.time * c.fps for k in c.keys]
        if len(frames) < 2 or max(frames) - min(frames) < 3.0:
            return None
        a, b = min(frames), max(frames)
        if b - a > GHOST_FRAMES:
            half = GHOST_FRAMES / 2
            at = round(self.time() * c.fps / half) * half  # moves on in steps, so a scrub does not ask every frame
            a, b = max(a, at - half), min(b, at + half)
        return (a, b) if b - a >= 3.0 else None

    def _ask_ghost(self) -> None:
        """Work the ghost out again on a thread if the motion changed since the last one."""
        c = self._character() if self.ghost_on else None
        if c is None or self.closed:
            return
        import copy
        import threading

        from ..solvers.character import motion_signature

        span = self._ghost_range(c)
        sig = (self.name, span, motion_signature(c, float(c.fps)))
        if sig == self._ghost_sig:
            return
        self._ghost_sig = sig
        job = self.results.job("ghost")
        if span is None:
            self.ghost_data, self.ghost_note = None, NAMES["ghost_none"]
            self.on_ghost()
            return
        self.ghost_note = NAMES["ghost_wait"]  # what is drawn meanwhile is the last one, marked as such
        lim, snap = self.lim, copy.deepcopy(c)

        def work():
            from ..character.motion import ghost

            try:
                g, note = ghost(snap, span[0], span[1], lim, poses=False), ""
            except Exception as e:  # noqa: BLE001 - a motion it cannot read shows why, never stops the tool
                g, note = None, f"{NAMES['ghost']}: {e}"
            self.results.post(self._ghost_ready, g, note, kind="ghost", job=job)

        threading.Thread(target=work, name="physics-ghost", daemon=True).start()
        self.on_ghost()

    def _ghost_ready(self, g, note: str) -> None:
        if self.closed or not self.ghost_on:
            return
        self.ghost_data, self.ghost_note, self._ghost_posed = g, note, {}
        self.on_ghost()
        self.w.viewport.update()

    def ghost_spans(self) -> list[dict]:
        """The ghost's spans in scene frames, each with its state in words ("working" while a newer one is made)."""
        g = self.ghost_data
        c = self._character()
        if not self.ghost_on or g is None or c is None:
            return []
        s = float(c.fps) / float(self.w.engine.scene.settings.fps)
        return [{**x, "start": x["start"] / s, "end": x["end"] / s, "state": "stale" if self.ghost_note else x["state"],
                 "label": NAMES["ghost_state"]["stale" if self.ghost_note else x["state"]]} for x in g.spans]  # fmt: skip

    def ghost_text(self) -> str:
        """What the ghost says about the playhead, in words."""
        if not self.ghost_on:
            return ""
        if self.ghost_note:
            return self.ghost_note
        f = float(self.w.slider.value())
        x = next((x for x in self.ghost_spans() if x["start"] - 1.0 < f < x["end"] + 1.0), None)
        if x is None:
            return ""
        return NAMES[f"ghost_{x['kind'] if x['kind'] == 'air' else 'ground'}_{x['state']}"].format(
            a=round(x["start"]), b=round(x["end"]), cm=round(100 * x["off"]))  # fmt: skip

    def ghost_layer(self) -> dict | None:
        from ..character.motion import PHYSICS

        c = self._character()
        return next((x for x in (c.layers if c is not None else []) if x["name"] == PHYSICS), None)

    def accept_ghost(self) -> None:
        c = self._character()
        span = self._ghost_range(c) if c is not None else None
        if c is not None and span is not None:
            s = float(c.fps) / float(self.w.engine.scene.settings.fps)
            self.w._graph_edit("physics_accept", name=self.name, start=span[0] / s, end=span[1] / s, weight=self.ghost_weight)

    def drop_ghost(self) -> None:
        from ..character.motion import PHYSICS

        if self.ghost_layer() is not None:
            self.w._graph_edit("anim_layer", name=self.name, layer=PHYSICS, remove=True)

    def ghost_shapes(self) -> list:
        """The path of the body's weight, the ghost's path, and the ghost's bones at this frame."""
        from ..character.motion import TOUCH, ghost_pose, turn

        g = self.ghost_data
        if not self.ghost_on or g is None or self.lim is None or len(g.q) == 0:
            return []
        out = []

        def path(points, token, width, alpha):
            if len(points) > 1:
                line = np.stack([points[:-1], points[1:]], 1).reshape(-1, 3)
                out.append(HV.Shape("", token, lines=line, width=width, alpha=alpha))

        com, mine, fr = g.com + self.offset, g.track.com + self.offset, g.track.frames
        path(mine, "rig.room", 1.0, 0.6)
        for x in g.spans:
            i = np.flatnonzero((fr >= x["start"] - 1.0) & (fr <= x["end"] + 1e-6))  # joined to the span before
            path(com[i], f"ghost.{'open' if self.ghost_note else x['state']}", PATH_PX, 0.9)
        c = self.w.engine.scene.find(self.name)
        f = self.time() * float(c.fps) if c is not None else 0.0
        n = int(np.argmin(np.abs(fr - f)))
        if abs(fr[n] - f) > 1.0 or self.ghost_note:
            return out
        if g.off[n] > TOUCH:
            if n not in self._ghost_posed:  # its pose is worked out for the frame on show only (about 10 ms)
                self._ghost_posed[n] = ghost_pose(g, n, self.lim)
            q, root = self._ghost_posed[n]
            _, t = self.lim.world(np.asarray(q, float)[None])
            t = t[0] @ turn(root[3]).T + root[:3] + self.offset
            at = {j: t[i] for i, j in enumerate(self.lim.sk.joints)}
            segs = [p for a, b in self.bones for p in (at[b], at[a])]
            out.append(HV.Shape("", "rig.ghost", lines=np.array(segs), width=2.5, alpha=0.85))
            out.append(HV.Shape("", "rig.ghost", lines=np.array([mine[n], com[n]]), width=1.5, alpha=0.9))
        out.append(HV.Shape("", "rig.ghost", dots=np.array([com[n]]), dot=BOX_PX * 0.7))
        return out

    # ---------------------------------------------------------------- pose library
    def poses(self) -> list[str]:
        if not self.name:
            return []
        try:
            return self.w.engine.char_rig_poses(self.name)["poses"]
        except Exception:  # noqa: BLE001 - a package folder that cannot be read: an empty library
            return []

    def other_poses(self) -> list[tuple[str, str]]:
        """(pose, character) for the libraries of the scene's other bodies (a pose crosses to this one)."""
        if not self.name:
            return []
        eng, out, seen = self.w.engine, [], set()
        try:
            mine = eng.get_object(self.name).get("package")
        except Exception:  # noqa: BLE001 - removed meanwhile
            return []
        for n in eng.scene.object_names():
            try:
                obj = eng.get_object(n)
            except Exception:  # noqa: BLE001, S112 - removed meanwhile
                continue
            if obj.get("kind") != "character" or n == self.name or obj.get("package") in (mine, *seen):
                continue
            seen.add(obj.get("package"))
            try:
                out += [(p, n) for p in eng.char_rig_poses(n)["poses"]]
            except Exception:  # noqa: BLE001, S112 - a library that cannot be read: none from that body
                continue
        return out

    def save_pose(self, label: str) -> None:
        """Save the pose the controls show (a file beside the package: not a scene edit, not undo)."""
        if not self.name or self.lim is None or not label.strip():
            return
        try:
            self.w.engine.char_rig_save_pose(self.name, label.strip(), self.time(), self.lim.as_pose(self.q))
        except Exception as e:  # noqa: BLE001 - a folder that cannot be written: say so
            self.w.notice(f"Pose not saved: {e}", 5000)
            return
        self.w.notice(f"Saved pose {label.strip()!r}", 3000)
        self.w._fill_props()

    def apply_pose(self, label: str, amount: float = 1.0, source: str | None = None) -> None:
        if self.name and label:
            args: dict[str, Any] = {"amount": float(amount)} if amount < 1.0 else {}
            if source and source != self.name:
                args["source"] = source
            self.w._graph_edit("char_rig_apply_pose", name=self.name, pose_name=label, time=self.time(), **args)

    def delete_pose(self, label: str) -> None:
        if self.name and label:
            try:
                self.w.engine.char_rig_delete_pose(self.name, label)
            except Exception as e:  # noqa: BLE001
                self.w.notice(f"Pose not removed: {e}", 5000)
            self.w._fill_props()

    # ---------------------------------------------------------------- motion capture (A8)
    def pick_motion(self, character: str, path: str | None = None, prim: str = "") -> None:
        """Read a motion file (BVH, or the skeletal animation of an FBX, glTF or USD file; ``prim``: which skeleton) for ``character``
        (asks for it when ``path`` is None): its limbs and the automatic mapping go to the Lens's Motion rows,
        ready to edit before Import."""
        if not path:
            from PySide6.QtWidgets import QFileDialog

            path, _ = QFileDialog.getOpenFileName(self.w, "Import Motion: pick a motion file", "",
                                                  "Motion (*.bvh *.fbx *.gltf *.glb *.usd *.usda *.usdc *.usdz);;"
                                                  "BVH motion capture (*.bvh);;"
                                                  "USD skeletal animation (*.usd *.usda *.usdc *.usdz);;All files (*)")  # fmt: skip
            if not path:
                return
        self.w.notice(f"Reading {Path(path).name}…", 3000)
        # on the worker: a long file reads there
        self.w.send("char_rig_motion_limbs", name=character, path=str(path), prim=str(prim or ""))

    def motion_read(self, info: dict) -> None:
        """The worker's answer to char_rig_motion_limbs: show the file's limbs and the automatic mapping."""
        if not isinstance(info, dict) or "mapping" not in info:
            return
        old = getattr(self, "motion", None) or {}
        info = dict(info, auto={k: list(v) for k, v in info["mapping"].items()},
                    mapping={k: list(v) for k, v in info["mapping"].items()},
                    follow=float(old.get("follow", FOLLOW_DEFAULT)))  # fmt: skip
        self.motion = info
        self.w.notice(f"{Path(info['path']).name}: {info['seconds']:.2f} s, {len(info['source'])} limbs; check the "
                      "mapping, then Import", 5000)  # fmt: skip
        self.w._fill_props()

    def motion_for(self, character: str) -> dict | None:
        m = getattr(self, "motion", None)
        return m if m and m.get("name") == character else None

    def map_limb(self, target: str, source: str | None, phase: float | None = None) -> None:
        """Point a target limb at a source limb (None: it follows nothing), optionally with a gait phase (0..1)."""
        m = getattr(self, "motion", None)
        if not m:
            return
        if not source:
            m["mapping"].pop(target, None)
            return
        old = m["mapping"].get(target, [source, 0.0])
        m["mapping"][target] = [source, float(old[1] if phase is None else phase)]

    def set_follow(self, amount: float) -> None:
        """How loosely tails and follow-through limbs swing after the body on Import (0..1)."""
        m = getattr(self, "motion", None)
        if m:
            m["follow"] = min(max(float(amount), 0.0), 1.0)

    def auto_map(self) -> None:
        m = getattr(self, "motion", None)
        if m:
            m["mapping"] = {k: list(v) for k, v in m["auto"].items()}
            self.w._fill_props()

    def import_motion(self, every: int = 1) -> None:
        """Key the motion onto its character from the playhead (on the worker: one undo step)."""
        m = getattr(self, "motion", None)
        if not m:
            return
        targets = {t["key"] for t in m["target"]}
        mapping = {k: (m["mapping"].get(k)) for k in sorted(targets)}  # a limb left out follows nothing
        self.w.notice(f"Importing {Path(m['path']).name} onto {m['name']}…", 4000)
        self.w._graph_edit("char_rig_import_motion", name=m["name"], path=m["path"], start=self.time(), mapping=mapping,
                           every=max(1, int(every)), prim=m.get("skeleton") or "",
                           follow=float(m.get("follow", FOLLOW_DEFAULT)))  # fmt: skip

    # ---------------------------------------------------------------- muscle channels
    def muscles(self) -> list[str]:
        """The muscles of the joint picked last (all of them when none is), keyed ones first."""
        if not self.name:
            return []
        try:
            info = self.w.engine.char_rig_muscles(self.name, self.joint)
            if not info["muscles"] and self.joint:
                info = self.w.engine.char_rig_muscles(self.name)
        except Exception:  # noqa: BLE001 - a package without muscles: nothing to key
            return []
        keyed = [m for m in info["keyed"] if m in info["muscles"]]
        return keyed + [m for m in info["muscles"] if m not in keyed]

    def muscle_value(self, muscle: str) -> float:
        from ..solvers.character import activation_at

        c = self._character()
        if c is None or not muscle:
            return 0.0
        try:
            fps = float(self.w.engine.scene.settings.fps)
            return float(activation_at(c, self.time(), fps, wait=False).get(muscle, 0.0))  # never solves here
        except Exception:  # noqa: BLE001 - A3 could not work this body out: show relaxed
            return 0.0

    def key_muscle(self, muscle: str, value: float) -> None:
        if self.name and muscle:
            self.w._graph_edit("char_rig_muscle_key", name=self.name, muscle=muscle, time=self.time(),
                               value=max(0.0, min(1.0, float(value))))

    def set_from_motion(self, on: bool) -> None:
        if self.name:
            self.w._graph_edit("set_param", name=self.name, param="activation", value="motion" if on else "keys")

    def from_motion(self) -> bool:
        c = self._character()
        return c is not None and c.activation == "motion"

    def limits_list(self, n: int = 5) -> list[tuple[str, float, str]]:
        """The joints nearest their limits: (joint, margin, why)."""
        rows = sorted(self.room.items(), key=lambda kv: kv[1])[:n]
        return [(nice(j), m, self.why.get(j, "")) for j, m in rows if m < NEAR]


def _below(lim, joint: str, above: str) -> bool:
    i, top = int(lim.parents[lim.sk.index(joint)]), lim.sk.index(above)
    while i >= 0 and i != top:
        i = int(lim.parents[i])
    return i == top


def _hips(lim) -> str | None:
    """The joint that carries the whole body: the lowest one every turning joint hangs from."""
    chains = [{j, *_ups(lim, j)} for j in {int(j) for j in lim._dof_joint}]
    shared = set.intersection(*chains) if chains else set()
    return lim.sk.joints[max(shared, key=lambda j: len(_ups(lim, j)))] if shared else None


def _ups(lim, j: int) -> list[int]:
    out = []
    while (j := int(lim.parents[j])) >= 0:
        out.append(j)
    return out


def control_euler(lim, q) -> dict:
    from ..character.core.rig import control

    return control.euler_of(lim, np.asarray(q, float))


class LiveSkin:
    """One character's skin, posed straight from the Pose tool's controls: the skeleton carries it, with nothing
    simulated on top (``solvers.character.posed_skin``).

    A thread here poses it, so a dense body never makes the window wait. ``request`` keeps only the newest pose; when
    its mesh is ready ``ready`` is called on the UI thread. ``ghosts`` asks for the onion skins' posed skins too (after
    the live pose, each kept by its pose so scrubbing does not pose it again). It works on a copy of the scene
    character; nothing here touches the scene or undo."""

    def __init__(self, name: str, obj: dict, ready, results=None):
        import threading

        from ..scene.scene import Character
        from .ui_results import UiResults

        self.name = name
        self.package = obj["package"]
        self.position = tuple(obj.get("position", (0.0, 0.0, 0.0)))
        self.body = Character(name, self.package, position=self.position)
        self.mesh: dict | None = None
        self.error: str | None = None
        self.asked = 0  # poses asked for so far
        self.done = 0  # the newest of them the mesh shows
        # meshes reach the UI thread through the window's UiResults (queued, dropped once the window or a newer
        # LiveSkin took over); a LiveSkin made without one (tests) gets its own
        self._results = results if results is not None else UiResults(name=f"live-skin-{name}")
        self._job = self._results.job("live-skin")
        self._ready = ready
        self._want = None
        self._ghost_want: list | None = None
        self.ghosts: list[tuple[str, dict]] = []  # (token, mesh) of the onion skins asked for last
        self._ghost_cache: dict = {}
        self._cv = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name=f"live-skin-{name}", daemon=True)
        self._thread.start()

    def serves(self, name: str, obj: dict) -> bool:
        return (name, obj["package"], tuple(obj.get("position", (0.0, 0.0, 0.0)))) == (self.name, self.package, self.position)

    def request(self, euler: dict, character=None, time: float = 0.0, root=None) -> None:
        """Pose to ``euler``; ``character`` (a copy of the scene Character) and ``time`` give the face, hair and clothes of
        that time, ``root`` (x, y, z, yaw) where a drag has the body (default: where its keys do)."""
        with self._cv:
            self.asked += 1
            self._want = (self.asked, dict(euler), character, float(time), root)
            self._cv.notify()

    def request_ghosts(self, ghosts: list[tuple[str, dict, float]], character=None) -> None:
        """Onion skins: (token, euler, time) each; posed after the live pose."""
        with self._cv:
            self._ghost_want = [(tok, dict(e), character, float(t)) for tok, e, t in ghosts]
            self._cv.notify()

    def close(self) -> None:
        """Stop: no mesh is delivered after this returns, not even one already queued for the UI thread (issue 388:
        a pose that finished during teardown ran ``ready`` on a closed window and crashed the process)."""
        with self._cv:
            self._stop = True
            self._ready = None
            self._cv.notify()

    def _deliver(self) -> None:
        """On the UI thread: hand a finished mesh to ``ready`` unless closed meanwhile."""
        ready = self._ready
        if ready is not None and not self._stop:
            ready()

    def _emit(self) -> bool:
        """Post a finished mesh to the UI thread, unless closed (checked under the lock ``close`` takes, so
        nothing is posted after ``close`` returns). False when closed or the window's results are closed."""
        with self._cv:
            if self._stop:
                return False
            return self._results.post(self._deliver, kind="live-skin", job=self._job)

    def _pose_ghosts(self, ghosts) -> None:
        from ..character.weights import stamp
        from ..solvers.character import posed_skin

        out = []
        for token, euler, character, t in ghosts:
            who = character or self.body
            sig = (stamp(who.rig), *sorted((j, tuple(round(float(x), 6) for x in v)) for j, v in euler.items()))
            mesh = self._ghost_cache.get(sig)
            if mesh is None:  # kept unplaced: two keys with one pose share it wherever the walk has them
                pts, tris = posed_skin(who, euler)
                mesh = {"points": pts, "triangles": tris}
                if len(self._ghost_cache) >= GHOST_CACHE:
                    self._ghost_cache.pop(next(iter(self._ghost_cache)))
                self._ghost_cache[sig] = mesh
            out.append((token, {**mesh, "points": _placed(mesh["points"], self.position, character, t)}))
        self.ghosts = out

    def _pose(self, euler, character, t, root) -> dict:
        from ..solvers.character import live_head, live_outfit, posed_skin, worn_pose

        if character is not None:
            euler = worn_pose(character, euler, t, root=root)
        pts, tris = posed_skin(character or self.body, euler)  # with the weights painted on it
        mesh = {"points": _placed(pts, self.position, character, t, root), "triangles": tris}
        if character is not None:
            mesh["points"], mesh["hair"] = live_head(character, t, euler, mesh["points"], root)
            mesh["outfit"] = live_outfit(character, t, euler, root)
        return mesh

    def _run(self) -> None:
        failures = 0
        while True:
            with self._cv:
                while self._want is None and self._ghost_want is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                if self._want is None:
                    ghosts, self._ghost_want = self._ghost_want, None
                    want = None
                else:
                    want, self._want = self._want, None
            try:
                if want is None:
                    self._pose_ghosts(ghosts)
                else:
                    self.mesh = self._pose(*want[1:])
                    self.done, self.error, failures = want[0], None, 0
            except Exception as e:  # noqa: BLE001 - a body that can't be read or posed: the cooked frame stays
                self.error = f"{type(e).__name__}: {e}"
                failures += want is not None
                if failures >= SKIN_TRIES:  # this body keeps failing: stop until it changes
                    return
                continue
            if not self._emit():
                return


def _alive(w) -> bool:
    """Is the window's Qt object still there (not deleted under its Python wrapper)?"""
    try:
        import shiboken6

        return shiboken6.isValid(w)
    except (ImportError, TypeError):
        return True


def _placed(points, position, character, t, root=None):
    """The posed skin moved to ``root``, or by the keys' root track at that time (an imported walk); unchanged without
    either."""
    from ..solvers.character import place_points, root_at

    if root is not None:
        return place_points(points, position, root) if any(root) else points
    return points if character is None else place_points(points, position, root_at(character, t))


__all__ = ["NAMES", "RigControls", "RigGizmo"]
