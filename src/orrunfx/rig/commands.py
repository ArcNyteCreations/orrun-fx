# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode commands (R1, MCP group ``rig``): put a Rig and a Pose node on a field, group parts into bodies, add
joints (snapped from a clicked feature), pose and key them, clear poses, switch Kinematic and Physical, drop rocks,
read the rig's state and export its skeleton. Stage's Rig mode calls the same commands; each change is one undo
step.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import solve as K
from . import spec as S

RIG_COMMANDS = ("rig_add", "rig_body", "rig_joint", "rig_joint_set", "rig_joint_remove", "rig_snap", "rig_pose_set",
                "rig_key", "rig_clear", "rig_mode", "rig_rocks", "rig_report", "rig_export")  # fmt: skip
RIG_READS = ("rig_snap", "rig_report", "rig_export")
CLEAR = ("rotation", "location", "all")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def story(rig: dict, rows: list[dict] | None = None) -> str:
    """The Rig node's sentence: what joints it has and how many are in trouble ("6 hinges, 3 pistons, 1 gear pair")."""
    c = S.counts(rig)
    if not c:
        return "No joints yet: pick parts in Rig mode and add a hinge, slider or piston"
    order = [k for k in S.KINDS if k in c]
    parts = []
    for k in order:
        w = S.WORDS[k]
        n = c[k]
        parts.append(f"{n} {w}{'' if n == 1 else ('es' if w.endswith('h') else 's')}")
    text = ", ".join(parts[:5]) + (" and more" if len(parts) > 5 else "")
    trouble = [r for r in (rows or []) if r.get("state") in ("at limit", "open", "stalled", "broken", "out of reach")]
    if trouble:
        text += f" ({len(trouble)} {'needs' if len(trouble) == 1 else 'need'} a look)"
    return text[0].upper() + text[1:]


class RigCommands:
    """Rig mode's commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _ray(self, origin: Any, direction: Any) -> tuple: ...

    # -- finding the nodes -------------------------------------------------------------------------------------
    def _rig_nodes(self, node: str) -> tuple[str, str | None]:
        """(the Rig node, the Pose node after it or None) for a Rig or Pose node."""
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        t = g["nodes"][node]["type"]
        if t == "rig":
            pose = next((lk["to"] for lk in g["links"] if lk["from"] == node and g["nodes"][lk["to"]]["type"] == "rig_pose"),
                        None)  # fmt: skip
            return node, pose
        if t == "rig_pose":
            src = next((lk["from"] for lk in g["links"] if lk["to"] == node and lk["in"] == "field"), None)
            if src is None or g["nodes"][src]["type"] != "rig":
                raise _err(f"{node!r} has no Rig node wired into it")
            return src, node
        raise _err(f"{node!r} is a {t} node: name a Rig or Pose node (rig_add puts them on a field)")

    def _rig(self, rig_node: str) -> dict:
        try:
            return S.parse(self.scene.graph["nodes"][rig_node]["params"]["rig"])
        except S.RigError as e:
            raise _err(str(e)) from None

    def _set_rig(self, rig_node: str, rig: dict, label: str) -> None:
        try:
            S.check(rig)
        except S.RigError as e:
            raise _err(str(e)) from None
        self._edit(label, lambda g: g.set_param(rig_node, "rig", S.dumps(rig)))

    def _channels(self, pose: str) -> dict:
        from .nodes import channels

        try:
            return channels(self.scene.graph["nodes"][pose]["params"].get("channels", "{}"))
        except S.RigError as e:
            raise _err(str(e)) from None

    def _need_pose(self, node: str) -> tuple[str, str]:
        r, p = self._rig_nodes(node)
        if p is None:
            raise _err(f"{r!r} has no Pose node after it (rig_add makes both)")
        return r, p

    def _solver(self, rig_node: str, frame: float = 0.0):
        from .nodes import solver_of

        f = self.field(rig_node, frame=float(frame))
        if f is None:
            raise _err(f"node {rig_node!r} does not cook: check its rig with rig_report")
        try:
            return solver_of(f)
        except S.RigError as e:
            raise _err(str(e)) from None

    # -- building ---------------------------------------------------------------------------------------------
    def rig_add(self, node: str) -> dict:
        """Put a Rig node and a Pose node after field node ``node`` (or answer the ones already there). The Pose
        node is shown; Rig mode works on it."""
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] not in ("rig", "rig_pose"):
            # a field already rigged downstream: answer that rig instead of stacking an empty one before it
            down = next((lk["to"] for lk in g["links"] if lk["from"] == node and g["nodes"][lk["to"]]["type"] == "rig"),
                        None)  # fmt: skip
            node = down or node
        if g["nodes"][node]["type"] in ("rig", "rig_pose"):
            r, p = self._rig_nodes(node)
            made = p is None

            def show(gr):
                nonlocal p
                if p is None:
                    from ..fields.commands import _insert_after

                    p = gr.add_node("rig_pose", gr.unique_id(f"{r}_pose", numbered=False), {})
                    _insert_after(gr, r, p, "field")
                gr.data["display"] = p

            if made or g.get("display") != p:
                self._edit(f"rig {r}", show)
            return {"rig": r, "pose": p, "made": made}
        if self.field(node) is None:
            raise _err(f"node {node!r} does not output a field: a rig goes on a field model")
        out: dict = {}

        def change(gr):
            from ..fields.commands import _insert_after

            r = gr.add_node("rig", gr.unique_id(f"{node}_rig", numbered=False), {})
            _insert_after(gr, node, r, "field")
            p = gr.add_node("rig_pose", gr.unique_id(f"{node}_pose", numbered=False), {})
            _insert_after(gr, r, p, "field")
            gr.data["display"] = p
            out.update(rig=r, pose=p, made=True)

        self._edit(f"rig {node}", change)
        return out

    def rig_body(self, node: str, body: str, parts: list, density: float | None = None) -> dict:
        """Make ``body`` the group of owner shapes ``parts`` (Edit mode Part names): they move together. A part
        in another body leaves it; an empty list removes the body (and the joints that use it)."""
        if not isinstance(parts, list) or not all(isinstance(p, str) for p in parts):
            raise _err("parts must be a list of part names such as ['boom', 'boom_pin']")
        r, p = self._rig_nodes(node)
        rig = self._rig(r)
        gone: set[str] = set()
        for b in list(rig["bodies"]):
            if b != body:
                left = [p for p in rig["bodies"][b]["parts"] if p not in parts]
                rig["bodies"][b]["parts"] = left
        if not parts:
            rig["bodies"].pop(body, None)
            gone = _cascade(rig, {j["id"] for j in rig["joints"] if body in _bodies_of(j)})
            rig["joints"] = [j for j in rig["joints"] if j["id"] not in gone]
        else:
            spec = rig["bodies"].setdefault(body, {"parts": []})
            spec["parts"] = list(dict.fromkeys(parts))
            if density is not None:
                spec["density"] = float(density)
        if not gone or p is None:
            self._set_rig(r, rig, f"body {body}")
        else:
            try:
                S.check(rig)
            except S.RigError as e:
                raise _err(str(e)) from None
            ch = {k: v for k, v in self._channels(p).items() if k not in gone}

            def change(g):
                g.set_param(r, "rig", S.dumps(rig))
                g.set_param(p, "channels", json.dumps(ch))

            self._edit(f"body {body}", change)
        return {"rig": r, "body": body, "bodies": rig["bodies"], "removed": sorted(gone)}

    def rig_snap(self, node: str, feature: str, frame: float = 0.0) -> dict:
        """Where a joint on feature ``feature`` goes (click a pin, get a hinge): kind, anchor and axis read off
        the field's exact shape, at rest."""
        from ..fields.features import FeatureError
        from .snap import suggest

        r, _ = self._rig_nodes(node)
        f = self.field(r, frame=float(frame))
        if f is None:
            raise _err(f"node {r!r} does not cook")
        try:
            return suggest(f.recipe(), feature)
        except FeatureError as e:
            raise _err(str(e)) from None

    def rig_joint(
        self,
        node: str,
        kind: str,
        id: str = "",
        parent: str = "world",
        child: str = "",
        at: str = "",
        anchor: list | None = None,
        axis: list | None = None,
        limits: list | None = None,
        **fields,
    ) -> dict:
        """Add a joint. Tree joints (fixed, hinge, ball, slider, spring, screw) hang ``child`` on ``parent``; give
        ``at`` (a feature name: a pin's wall, a seam, a face) to snap the anchor and axis, or ``anchor`` and
        ``axis`` by hand. Pistons and pins take ``a`` and ``b`` ({body, point}) and ``solves``; gears, belts and
        racks ``driver`` and ``driven`` (with ``ratio``, the gears' shapes, or a rack's ``radius``); aim ``body``,
        ``axis``, ``target``; IK ``end`` and ``chain``; driver ``driven`` and ``expr``. Limits are degrees or
        metres. ``motor`` {limit} and ``break`` {force, torque} set Physical mode's strength."""
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        if kind not in S.KINDS:
            raise _err(f"kind must be one of {', '.join(S.KINDS)}")
        j: dict = {"kind": kind}
        if kind in S.TREE:
            if at:
                snap = self.rig_snap(r, at)
                j["anchor"], j["axis"] = snap["anchor"], snap["axis"]
            if anchor is not None:
                j["anchor"] = anchor
            if axis is not None:
                j["axis"] = axis
            if "anchor" not in j:
                raise _err(f"a {kind} needs an anchor: give at (a feature to snap to) or anchor [x, y, z]")
            if kind not in ("fixed", "ball") and "axis" not in j:
                j["axis"] = [0.0, 0.0, 1.0]
            j.update(parent=parent, child=child)
        if limits is not None:
            j["limits"] = limits
        j.update(fields)
        base = id or (child if kind in S.TREE and child else kind)
        taken = {x["id"] for x in rig["joints"]}
        jid, k = base, 2
        while jid in taken:
            jid, k = f"{base}{k}", k + 1
        j["id"] = jid
        rig["joints"].append(j)
        self._set_rig(r, rig, f"add {kind} {jid}")
        return {"rig": r, "joint": j}

    def rig_joint_set(self, node: str, id: str, changes: dict) -> dict:
        """Change joint ``id``: any of its fields (limits, axis, anchor, motor, break, ratio, solves...). A key
        set to null removes it. One undo step; refused if the rig would not hold together."""
        if not isinstance(changes, dict) or not changes:
            raise _err('changes must be an object such as {"limits": [-30, 60]}')
        if "id" in changes or "kind" in changes:
            raise _err("a joint's id and kind stay: remove it and add another")
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        try:
            j = S.joint(rig, id)
        except S.RigError as e:
            raise _err(str(e)) from None
        for k, v in changes.items():
            if v is None:
                j.pop(k, None)
            else:
                j[k] = v
        self._set_rig(r, rig, f"set {id}")
        return {"rig": r, "joint": j}

    def rig_joint_remove(self, node: str, id: str) -> dict:
        """Remove joint ``id`` (and the couplings and loops that name it). Its child hangs free."""
        r, p = self._rig_nodes(node)
        rig = self._rig(r)
        gone = _cascade(rig, {id})
        rig["joints"] = [j for j in rig["joints"] if j["id"] not in gone]
        try:
            S.check(rig)
        except S.RigError as e:
            raise _err(str(e)) from None

        def change(g):
            g.set_param(r, "rig", S.dumps(rig))
            if p is not None:
                ch = self._channels(p)
                g.set_param(p, "channels", json.dumps({k: v for k, v in ch.items() if k not in gone}))

        self._edit(f"remove {id}", change)
        return {"rig": r, "removed": sorted(gone)}

    # -- posing -----------------------------------------------------------------------------------------------
    def rig_pose_set(self, node: str, joint: str, value, frame: float = 0.0, key: bool | None = None) -> dict:
        """Set joint ``joint``'s channel (degrees, metres, [x, y, z] for a ball or an IK target). A keyed channel
        (or ``key`` true) is keyed at ``frame``; otherwise the plain value changes. Values past a limit are held
        at it. Answers the pose's rows (each joint's value, room left and state)."""
        r, p = self._need_pose(node)
        sv = self._solver(r, frame)
        if joint not in sv.by_id or not S.has_channel(sv.by_id[joint]):
            raise _err(f"{joint!r} is not a joint with a value; joints that move: {sv.free}")
        if joint not in sv.free:
            raise _err(f"{joint} is set by {sv.driven.get(joint) or 'the bodies it joins'}: pose that one instead")
        try:
            v = sv.clamp(joint, value)
        except (TypeError, ValueError):
            raise _err(f"{joint}: value must be a number (or [x, y, z] for a ball or an IK target)") from None
        ch = self._channels(p)
        c = dict(ch.get(joint) or {})
        if key or (key is None and c.get("keys")):
            from ..core import animation as A

            keys = c.get("keys") or []
            if isinstance(v, list):
                keys = [k for k in keys if k[0] != float(frame)] + [[float(frame), v, "smooth"]]
                keys.sort(key=lambda k: k[0])
            else:
                keys = A.set_key([[k[0], k[1], k[2] if len(k) > 2 else "smooth"] for k in keys], float(frame), v)
            c["keys"] = keys
        else:
            c["value"] = v
        ch[joint] = c
        self._edit(f"pose {joint}", lambda g: g.set_param(p, "channels", json.dumps(ch)))
        return self.rig_report(p, frame)

    def rig_key(self, node: str, joints: list | None = None, frame: float = 0.0) -> dict:
        """Key the joints (all that move, by default) at their values at ``frame`` (Blender's I)."""
        r, p = self._need_pose(node)
        f = self.field(p, frame=float(frame))
        from .nodes import pose_of

        info = pose_of(f)
        if info is None:
            raise _err(f"{p!r} does not cook at frame {frame:g}")
        sv = self._solver(r, frame)
        names = sv.free if joints is None else joints
        bad = [j for j in names if j not in sv.free]
        if bad:
            raise _err(f"{bad} can't be keyed here (set by another joint, or not a joint that moves)")
        ch = self._channels(p)
        from ..core import animation as A

        for jid in names:
            v = info["values"].get(jid)
            if v is None:
                continue
            c = dict(ch.get(jid) or {})
            keys = c.get("keys") or []
            if isinstance(v, list):
                keys = sorted(
                    [k for k in keys if k[0] != float(frame)] + [[float(frame), v, "smooth"]], key=lambda k: k[0]
                )
            else:
                keys = A.set_key([[k[0], k[1], k[2] if len(k) > 2 else "smooth"] for k in keys], float(frame), float(v))
            c["keys"] = keys
            c.pop("value", None)
            ch[jid] = c
        self._edit(f"key {len(names)} joints at {frame:g}", lambda g: g.set_param(p, "channels", json.dumps(ch)))
        return {"pose": p, "keyed": list(names), "frame": float(frame)}

    def rig_clear(self, node: str, what: str = "all", joints: list | None = None) -> dict:
        """Put joints back at rest (their keys go too): ``rotation`` (hinges, balls, screws: Blender's Alt R),
        ``location`` (sliders, springs, pistons: Alt G) or ``all``."""
        if what not in CLEAR:
            raise _err(f"what must be one of {', '.join(CLEAR)}")
        r, p = self._need_pose(node)
        rig = self._rig(r)
        kinds = {"rotation": ("hinge", "ball", "screw"), "location": ("slider", "spring", "piston", "ik"),
                 "all": tuple(S.KINDS)}[what]  # fmt: skip
        ch = self._channels(p)
        gone = [j["id"] for j in rig["joints"] if j["kind"] in kinds and j["id"] in ch
                and (joints is None or j["id"] in joints)]  # fmt: skip
        self._edit(f"clear {what}", lambda g: g.set_param(p, "channels", json.dumps({k: v for k, v in ch.items()
                                                                                       if k not in gone})))  # fmt: skip
        return {"pose": p, "cleared": gone}

    def rig_mode(self, node: str, mode: str) -> dict:
        """Kinematic (the rig goes exactly where it is keyed) or physical (the same joints as a sim: motors pull
        to the keys and can stall, joints can break, rocks fall)."""
        from .nodes import MODES

        if mode not in MODES:
            raise _err(f"mode must be {' or '.join(MODES)}")
        _, p = self._need_pose(node)
        self._edit(f"{mode} mode", lambda g: g.set_param(p, "mode", mode))
        return {"pose": p, "mode": mode}

    def rig_rocks(
        self,
        node: str,
        count: int = 12,
        over: str = "",
        radius: float = 0.08,
        height: float = 1.5,
        spread: float = 0.3,
        seed: int = 0,
        at: float = 0.0,
    ) -> dict:
        """Drop ``count`` rocks of about ``radius`` m from ``height`` m above body ``over`` (or the model's
        middle) in Physical mode, scattered ``spread`` m, starting at frame ``at``. 0 rocks clears them."""
        if not 0 <= int(count) <= 500:
            raise _err("count must be 0 to 500")
        r, p = self._need_pose(node)
        f = self.field(p, frame=float(at))
        if f is None:
            raise _err(f"{p!r} does not cook")
        from .nodes import pose_of

        if over:
            rig = self._rig(r)
            if over not in rig["bodies"]:
                raise _err(f"no body {over!r}")
            info = pose_of(f) or {}
            from .deform import Bodies

            geo = Bodies(self.field(r), rig, cells=10)
            R, t = (info.get("T") or {}).get(over, K.IDENT)
            c = R @ geo.com[over] + t
        else:
            lo, hi = f.bounds()
            c = 0.5 * (lo + hi)
        lo, hi = f.bounds()
        rng = np.random.default_rng(int(seed))
        rocks = []
        for i in range(int(count)):
            xy = c[:2] + rng.uniform(-spread, spread, 2)
            z = float(hi[2]) + float(height) + i * 2.5 * float(radius)
            rocks.append(
                {
                    "centre": [round(float(xy[0]), 6), round(float(xy[1]), 6), round(z, 6)],
                    "radius": round(float(radius) * float(rng.uniform(0.7, 1.3)), 6),
                    "at": float(at),
                }
            )
        phys = json.loads(self.scene.graph["nodes"][p]["params"].get("physics") or "{}")
        phys["rocks"] = rocks
        self._edit(f"{len(rocks)} rocks", lambda g: g.set_param(p, "physics", json.dumps(phys)))
        return {"pose": p, "rocks": len(rocks)}

    # -- reading ----------------------------------------------------------------------------------------------
    def rig_report(self, node: str, frame: float = 0.0) -> dict:
        """The rig at ``frame``: its bodies, joints, each joint's value, limits, room left and state (ok, near
        limit, at limit, open loop, stalled, broken), the mode and the node's sentence."""
        r, p = self._rig_nodes(node)
        rig = self._rig(r)
        out = {"rig": r, "pose": p, "bodies": {b: s["parts"] for b, s in rig["bodies"].items()},
               "joints": rig["joints"], "story": story(rig), "free": S.free_channels(rig)}  # fmt: skip
        if p is not None:
            from ..core.nodegraph import GraphError
            from .nodes import pose_of

            try:
                f = self.field(p, frame=float(frame))
            except GraphError as e:
                raise _err(str(e)) from None
            info = pose_of(f)
            if info is not None:
                out.update(mode=info["mode"], rows=info["rows"], values=info["values"],
                           story=story(rig, info["rows"]))  # fmt: skip
            else:
                out["error"] = f"{p} does not cook at frame {frame:g}"
        return out

    def rig_export(self, node: str, path: str, start: float = 1.0, end: float = 1.0) -> dict:
        """Write the rig's skeleton and its motion from ``start`` to ``end`` to ``path``: .bvh (a joint per body,
        for Blender's motion import) or .json (the hierarchy, the joints and each body's transform per frame)."""
        from .export import write
        from .nodes import pose_of

        r, p = self._need_pose(node)
        if end < start or end - start > 100_000:
            raise _err("end must be at or after start (at most 100 000 frames)")
        rig = self._rig(r)
        frames = []
        for fr in np.arange(float(start), float(end) + 1e-9):
            info = pose_of(self.field(p, frame=float(fr)))
            if info is None:
                raise _err(f"{p} does not cook at frame {fr:g}")
            frames.append({**info["T"], **(info.get("extra") or {})})
        from ..core.commands import _path

        try:
            out = write(_path(path), rig, frames, float(self.scene.settings.fps), float(start))
        except S.RigError as e:
            raise _err(str(e)) from None
        return {"path": str(out), "frames": len(frames), "bodies": len(rig["bodies"])}


def _cascade(rig: dict, gone: set[str]) -> set[str]:
    """``gone`` plus every loop, coupling and driver that names a joint in it, repeated until nothing changes."""
    gone = set(gone)
    while True:
        more = {
            j["id"]
            for j in rig["joints"]
            if j["id"] not in gone
            and gone & (set(j.get("solves") or []) | set(j.get("chain") or []) | {j.get("driver"), j.get("driven")})
        }
        if not more:
            return gone
        gone |= more


def _bodies_of(j: dict) -> set[str]:
    out = {j.get("parent"), j.get("child"), j.get("body"), j.get("barrel"), j.get("rod")}
    for k in ("a", "b", "end", "target"):
        if isinstance(j.get(k), dict):
            out.add(j[k].get("body"))
    return {b for b in out if isinstance(b, str)} - {S.WORLD}
