# SPDX-License-Identifier: GPL-3.0-or-later
"""Things in characters' hands: ``hold_object`` and ``let_go`` (guide: docs/ARMOR.md "Sword and shield").

What is held is attached to the wrist (docs/ATTACH.md) and the fingers are closed by an animation layer of their own, "hold left" or "hold
right", so both can be changed or taken off with the tools that are there for them."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

HOLD_EDITS = ("hold_object", "let_go")
SIDES = {"left": "l", "right": "r"}
PARTS = ("rx", "ry", "rz")
MOVE = 6.0  # scene frames a hand takes to close or open
GLOVE = {"glove": 0.0015, "plates": 0.0035}  # [m] what a gauntlet adds inside the hand


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _three(what: str, v) -> tuple:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in v):
        raise _err(f"{what} is three numbers")
    return tuple(float(x) for x in v)


def held_by(scene, c, hand: str, frame: float | None = None) -> list[str]:
    """The objects that hang on a character's hand: at any time of the shot, or at ``frame``."""
    return list(dict.fromkeys(k for k, a, b in spans(scene, c.name, hand) if frame is None or a <= frame + 1e-6 < b))


def spans(scene, name: str, hand: str) -> list[tuple[str, float, float]]:
    """When a hand holds what: (object, from which frame, up to which), in the order of time."""
    from ..core import attach as AT

    out = []
    for k, st in AT.attached(scene.graph).items():
        ends = [*(s.frame for s in st[1:]), math.inf]
        out += [(k, s.frame, e) for s, e in zip(st, ends, strict=True) if s.parent == name and s.part == f"{SIDES[hand]}_wrist"]
    return sorted(out, key=lambda x: x[1])


class HoldCommands:
    """Mixed into the Engine (through ``DressCommands``)."""

    if TYPE_CHECKING:
        scene: Any
        _as_one: Any
        add_shape: Any
        list_objects: Any
        _shape: Any
        _several: Any
        _places: Any
        _can_hang: Any
        _staged: Any
        _put_stages: Any
        _name: Any
        _tools_on: Any
        anim_layer: Any
        set_node_param: Any
        detach_object: Any

        def _wearer(self, name: str): ...

    def _own_frame(self, key: str, frame: float) -> tuple[dict | None, np.ndarray]:
        """What an object is made by, when that is a sword, a shield or a Library model, and its own coordinates as a matrix (turned, moved and
        scaled) at a frame, before anything carries it."""
        from ..core import attach as AT
        from ..core import geo_nodes as GN
        from ..core.commands import CommandError
        from ..core.nodegraph import Graph

        g, fps = self.scene.graph, float(self.scene.settings.fps)
        try:
            node = self._shape(key)[1]
        except CommandError:  # a simulated thing, a camera or a lamp
            own = self._places(frame).own(key)
            return None, AT.EYE if own is None else own
        base = AT.base_of(g, node)
        t = g["nodes"][base]["type"]
        if t not in ("sword", "shield", "library_model"):
            return None, AT.own_place(g, node, frame, fps)
        p = Graph(g).params_at(base, frame, fps)
        M = AT.moved_after(g, base, node, frame, fps) @ AT.rigid(p["position"], GN._rotation(p["rotation"]))
        if t == "library_model":
            M = M @ np.diag([float(p["scale"])] * 3 + [1.0])
        return {"id": base, "type": t, "params": p}, M

    @staticmethod
    def _grip_of(made: dict | None):
        """The handle of what ``_own_frame`` found, in its own coordinates, and the arm it is made for or ""."""
        from .holding import LIBRARY, Grip

        if made is None:
            return None, ""
        if made["type"] == "library_model":
            return LIBRARY.get(str(made["params"]["item"]).strip()), ""
        if made["type"] == "sword":
            return Grip(radius=0.44 * float(made["params"]["grip_width"])), ""
        return Grip(front=(0.0, -1.0, 0.0), faces="back", radius=0.008, lean=0.0), str(made["params"]["arm"])

    def hold_object(self, name: str, object: str, hand: str = "right", at: list | None = None, along: list | None = None, front: list | None = None,
                    radius: float | None = None, lean: float | None = None, turn: list | None = None, close: bool = True, frame: float = 0.0,
                    from_here: bool = False) -> dict[str, Any]:  # fmt: skip
        """Put ``object`` in character ``name``'s ``hand`` ("left" or "right") the right way round, and close the fingers on it. It
        moves with the hand for the whole shot, or with ``from_here`` from ``frame`` on (taken up; ``let_go`` puts it down). What the hand
        held is let go, and a hand that gives the object away opens. "sword" or "shield" makes a new one. The handles of those two
        and of the Library's swords, mace, hammer and kite shield are known. For anything else, or to hold it elsewhere, in the object's own
        coordinates [m]: ``at`` the middle of the handle, ``along`` which way it leaves the hand on the thumb's side, ``front`` what
        points ahead over the knuckles, ``radius`` half the handle's thickness. ``lean``: degrees it leans over the knuckles (a
        sword 12); ``turn`` [x, y, z] degrees turns it in the hand after that. ``close`` false leaves the fingers alone. A shield
        takes the arm its straps are for. Hold it again after the person's body or armor changes. Returns {object, hand,
        slack_mm: how far the fingers stay from it}. One undo step."""
        from ..core import validate as V
        from ..core.commands import _check

        c = self._wearer(name)
        if hand not in SIDES:
            raise _err("hand is left or right")
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        with self._as_one(f"{name} holds"):
            if object in ("sword", "shield") and object not in {o["id"] for o in self.list_objects()["objects"]}:
                object = self.add_shape(object, params={"arm": hand} if object == "shield" else {})["id"]
            return self._hold(c, self._several(object)[0], hand, {"at": at, "along": along, "front": front, "radius": radius, "lean": lean}, turn,
                              close, float(frame) if from_here and frame > 0 else None)  # fmt: skip

    def _hold(self, c, key: str, hand: str, say: dict, turn, close: bool, start: float | None) -> dict[str, Any]:
        """``start``: the frame it is taken up; None: held for the whole shot."""
        from ..core import geo_nodes as GN
        from ..core import validate as V
        from ..core.commands import _check
        from . import holding as H

        name, frame = c.name, start or 0.0
        made, own = self._own_frame(key, frame)
        grip, arm = self._grip_of(made)
        said: dict[str, Any] = {k: _three(k, v) for k in ("at", "along", "front") if (v := say[k]) is not None}
        for k, lo, hi in (("radius", 0.001, 0.2), ("lean", -90.0, 90.0)):
            if (v := say[k]) is not None:
                _check(V.check_number, v, k, lo, hi)
                said[k] = float(v)
        if "at" in said and grip is not None:  # by its rim or its blade, not by the straps or the handle
            grip, arm = H.Grip(), ""
        if arm and arm != hand:
            raise _err(f"{self._name(key)}'s straps are for the {arm} arm; set its Arm to {hand}, or hold it in the {arm} hand")
        if grip is None and "at" not in said:
            raise _err(f"where {self._name(key)} is held is not known; say at (the middle of its handle) and along (which way it leaves the hand by the thumb)")
        grip = replace(grip or H.Grip(), **said)
        later = [k for k, a, _b in spans(self.scene, name, hand) if start is not None and a > start and k != key]
        if later:
            raise _err(f"{name}'s {hand} hand takes up {self._name(later[0])} later in the shot; let go of that first")
        size = float(np.cbrt(abs(np.linalg.det(own[:3, :3]))))
        side = SIDES[hand]
        try:
            G = own @ H.frame(grip) @ np.diag([1.0 / size] * 3 + [1.0])
            got = H.grasp(c.package, side, size * grip.radius, grip.lean, grip.faces, self._glove(c, hand))
            room = self._room(c, side, made, H.frame(grip) @ np.linalg.inv(got.place), size) if arm and made is not None else None
        except (OSError, ValueError, KeyError) as e:
            raise _err(f"{name} can't hold that: {e}") from None
        T = np.eye(4)
        if turn is not None:
            T[:3, :3] = GN._rotation(_three("turn", turn))
        stage = {"parent": name, "parent_type": "BONE", "parent_part": f"{side}_wrist", "parent_takes": [True] * 3,
                 "parent_inverse": [float(x) for x in (got.place @ T @ np.linalg.inv(G)).ravel()]}  # fmt: skip
        self._can_hang(key, name, stage, frame, start is not None)
        was = self._hands_now()
        others = [k for k in held_by(self.scene, c, hand, start) if k != key]
        if others:
            self._drop(others, name, hand, start)
        if made is not None and room is not None:
            self.set_node_param(made["id"], "room", room)
        self._put_stages("hold", {key: self._staged(key, stage, frame, start is not None)}, name)
        self._move_fingers(was, (name, hand, key, -math.inf if start is None else start, got.bends if close else None))
        return {"object": key, "hand": hand, "slack_mm": round(1000.0 * got.slack, 1)}

    def _room(self, c, side: str, made: dict, to_shield: np.ndarray, size: float) -> float | None:
        """The room a shield's straps need, when the arm would touch the board as it is. ``to_shield``: the wrist's frame as the shield has it."""
        from . import weapons as W
        from .holding import arm_points

        p = made["params"]
        x = arm_points(c, side) @ to_shield[:3, :3].T + to_shield[:3, 3]
        need = W.room_for(W.Shield(**{f: p[f] for f in ("shape", "width", "height", "curve", "bulge", "thickness", "arm")}), x / size)
        return round(min(need, 0.4), 4) if need > p["room"] else None

    def let_go(self, name: str, hand: str = "", frame: float = 0.0, from_here: bool = False) -> dict[str, Any]:
        """Character ``name`` lets go of what ``hand`` ("left", "right", or both by default) holds, and the fingers move as animated again.
        With ``from_here`` from ``frame`` on: what was held stays where it is then. Else for the whole shot, as if it had never been
        taken up; what was held from the start stays where it is at ``frame``. One undo step."""
        from ..core import validate as V
        from ..core.commands import _check

        c = self._wearer(name)
        if hand and hand not in SIDES:
            raise _err("hand is left or right")
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        start = float(frame) if from_here and frame > 0 else None
        hands = [hand] if hand else list(SIDES)
        held = {h: held_by(self.scene, c, h, start) for h in hands}
        shut = [h for h in hands if any(ly["name"] == f"hold {h}" for ly in c.layers)]
        if not any(held.values()) and (start is not None or not shut):
            raise _err(f"{name} holds nothing" + (f" in the {hand} hand" if hand else "") + (f" at frame {frame:g}" if start is not None else ""))
        with self._as_one(f"{name} lets go"):
            was = self._hands_now()
            for h in hands:
                if held[h]:
                    self._drop(held[h], name, h, start, frame)
            self._move_fingers(was)
        return {"name": name, "let_go": [k for h in hands for k in held[h]]}

    def _drop(self, keys: list[str], name: str, hand: str, start: float | None, frame: float = 0.0) -> None:
        """Take objects out of a hand from frame ``start`` on; None: out of the whole shot, leaving what else they hang on."""
        from ..core import attach as AT

        if start is not None:
            self.detach_object(keys, frame=start, from_here=True)
            return
        where = self._places(frame)
        props = self.scene.graph.get("props") or {}
        new, free = {}, []
        for k in keys:
            rows, gone = [], False
            for st in AT.stages(props.get(k)):
                mine = st.parent == name and st.part == f"{SIDES[hand]}_wrist"
                if mine or gone and not st.parent:  # (and the putting down after it)
                    gone = True
                    if math.isinf(st.frame):
                        rows.append(AT.Stage(st.frame, "", offset=tuple(float(x) for x in np.asarray(where.hung(k)).ravel())))
                    continue
                gone = False
                rows.append(st)
            if len(rows) == 1 and not rows[0].parent:
                free.append(k)
                continue
            as_data = lambda st: {"parent": st.parent, "parent_type": st.type, "parent_part": st.part, "parent_takes": list(st.takes),
                                  "parent_inverse": list(st.offset)} if st.parent else {"parent_inverse": list(st.offset)}  # fmt: skip  # noqa: E731
            new[k] = {**{q: None for q in AT.KEYS}, **as_data(rows[0]), "parent_later": [{"frame": st.frame, **as_data(st)} for st in rows[1:]]}
        if new:
            self._put_stages("let go", new)
        if free:
            self.detach_object(free, frame=frame)

    def _glove(self, c, hand: str) -> float:
        """How much what is worn on the hand adds between it and a handle [m]."""
        from . import armor as A

        s = A.settings_of(c.armor)["pieces"].get(f"{hand} gauntlet") if c.armor else None
        return 0.0 if s is None else GLOVE["plates" if s["fingers"] else "glove"]

    # -- the fingers ---------------------------------------------------------------------------------------------------
    def _hands_now(self) -> dict:
        """{(character, hand): {(object, from which frame): the turns of its joints while it holds that}} of every hand that is closed."""
        out = {}
        for c in self.scene.characters:
            for hand in SIDES:
                ly = next((ly for ly in c.layers if ly["name"] == f"hold {hand}"), None)
                if ly is None:
                    continue
                s = float(c.fps) / float(self.scene.settings.fps)
                shapes = {}
                for k, a, _b in spans(self.scene, c.name, hand):
                    shape = {j: [_value(ly["channels"].get(f"{j}.{p}"), max(a, 0.0) * s) for p in PARTS] for j in dict.fromkeys(p.rpartition(".")[0] for p in ly["channels"])}
                    wrist = f"{SIDES[hand]}_wrist"
                    if any(shape.get(wrist, ())):  # as animated then, not kept straight
                        del shape[wrist]
                    shapes[k, a] = shape
                out[c.name, hand] = shapes
        return out

    def _move_fingers(self, was: dict, now: tuple | None = None) -> None:
        """Close and open the hands again for what they hold by now. ``was``: ``_hands_now`` before it changed; ``now``: (character, hand,
        object, from which frame, {(joint, movement): degrees} or None for a hand left as it is)."""
        from .core.rig import control

        hands = dict(was)
        if now is not None:
            name, hand, key, start, bends = now
            shapes = dict(hands.get((name, hand), {}))
            shapes.pop((key, start), None)
            if bends is not None:
                lim = self._tools_on(name)[1]
                e = control.euler_of(lim, np.array([bends.get(tuple(d), 0.0) for d in lim.dofs]))
                shapes[key, start] = {j: [float(x) for x in e.get(j, (0.0, 0.0, 0.0))] for j in dict.fromkeys(j for j, _m in bends)}
            if shapes or (name, hand) in was:
                hands[name, hand] = shapes
        for (name, hand), shapes in hands.items():
            holds = [(a, b, shapes[k, a]) for k, a, b in spans(self.scene, name, hand) if (k, a) in shapes]
            if holds:
                self.anim_layer(name, f"hold {hand}", mode="replace", channels=self._closing(name, f"hold {hand}", holds))
            elif (name, hand) in was:
                self.anim_layer(name, f"hold {hand}", remove=True)

    def _closing(self, name: str, label: str, holds: list[tuple[float, float, dict]]) -> dict[str, list]:
        """The channels of a hand that is closed from frame to frame and otherwise moves as the character's animation has it."""
        from ..anim import keys as K
        from ..solvers.character import pose_at

        c, lim, s = self._tools_on(name)
        joints = list(dict.fromkeys(j for *_ab, shape in holds for j in shape))
        a, b, shape = holds[0]
        if len(holds) == 1 and a <= 0 and math.isinf(b):
            return {f"{j}.{p}": [[0.0, shape[j][i], "constant"]] for j in joints for i, p in enumerate(PARTS)}
        free = replace(c, layers=[ly for ly in c.layers if ly["name"] != label])
        ends = [k.time * float(c.fps) for k in free.keys]
        for ly in free.layers:
            for ch in ly["channels"].values():
                ends += [K.frame(k) for k in (ch["keys"] if isinstance(ch, dict) else ch)]
        last = max([x / s for x in ends] + [x + 2 * MOVE for a, b, _s in holds for x in (a, b) if math.isfinite(x)])
        poses: dict[float, dict] = {}

        def animated(j: str, f: float) -> list[float]:
            if f not in poses:
                poses[f] = pose_at(free, f / float(self.scene.settings.fps), lim)
            return [float(x) for x in np.asarray(poses[f].get(j, (0.0, 0.0, 0.0)))]

        out: dict[str, list] = {}
        for j in joints:
            mine = [(max(a, 0.0), b, shape[j]) for a, b, shape in holds if j in shape]
            rows: list[tuple[float, list[float]]] = []
            for f in np.arange(0.0, math.ceil(last) + 1.0):
                if all(f <= a - MOVE or f >= b + MOVE for a, b, _v in mine):
                    rows.append((float(f), animated(j, float(f))))
            for a, b, v in mine:
                goes_on = any(abs(a2 - b) < 1e-6 for a2, _b, _v in mine)
                rows += [(a, v), *([(b - 1.0 if goes_on else b, v)] if math.isfinite(b) and b - 1.0 > a else [])]
            rows.sort(key=lambda r: r[0])
            for i, p in enumerate(PARTS):
                keep = [r for n, r in enumerate(rows) if n in (0, len(rows) - 1) or abs(r[1][i] - rows[n - 1][1][i]) > 1e-6 or abs(r[1][i] - rows[n + 1][1][i]) > 1e-6]
                out[f"{j}.{p}"] = [[f, v[i], "linear"] for f, v in keep]
        return out


def _value(channel, frame: float) -> float:
    """What a channel of a hand's own layer holds at a frame, from its keys."""
    from ..anim import keys as K

    ks = channel["keys"] if isinstance(channel, dict) else channel or ()
    if not ks:
        return 0.0
    return float(np.interp(frame, [K.frame(k) for k in ks], [K.value(k) for k in ks]))


__all__ = ["HOLD_EDITS", "HoldCommands", "held_by"]
