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

from ..anim import keys as _K
from . import solve as K
from . import spec as S

RIG_COMMANDS = ("rig_add", "rig_body", "rig_parent", "rig_joint", "rig_joint_set", "rig_joint_remove", "rig_snap", "rig_pose_set",
                "rig_key", "rig_set_keys", "rig_clear", "rig_mode", "rig_rocks", "rig_report", "rig_export",
                # R2a: bones and hard bind
                "rig_medial", "rig_bone", "rig_chain", "rig_bone_remove", "rig_bone_mirror", "rig_bind",
                "rig_bind_auto", "rig_ik", "rig_ik_fk",
                # R2b: soft weights
                "rig_soft", "rig_weights", "rig_weight_paint", "rig_weight_transfer", "rig_weight_probe")  # fmt: skip
RIG_READS = ("rig_snap", "rig_report", "rig_export", "rig_medial", "rig_weight_probe")
CLEAR = ("rotation", "location", "all")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def story(rig: dict, rows: list[dict] | None = None) -> str:
    """The Rig node's sentence: what joints it has and how many are in trouble ("6 hinges, 3 pistons, 1 gear pair")."""
    bones = S.bones(rig)
    c: dict[str, int] = {}
    for j in rig["joints"]:  # a bone's own joint is counted as the bone
        if j["kind"] in S.TREE and j.get("child") in bones:
            continue
        c[j["kind"]] = c.get(j["kind"], 0) + 1
    if not c and not bones:
        return "Not rigged yet: pick parts in Rig mode and add a hinge, slider or piston"
    order = [k for k in S.KINDS if k in c]
    parts = [f"{len(bones)} bone{'' if len(bones) == 1 else 's'}"] if bones else []
    for k in order:
        w = S.WORDS[k]
        n = c[k]
        parts.append(f"{n} {w}{'' if n == 1 else ('es' if w.endswith('h') else 's')}")
    text = ", ".join(parts[:5]) + (" and more" if len(parts) > 5 else "")
    trouble = [r for r in (rows or []) if r.get("state") in ("at limit", "open", "stalled", "broken", "out of reach")]
    if trouble:
        text += f" ({len(trouble)} {'needs' if len(trouble) == 1 else 'need'} a look)"
    return text[0].upper() + text[1:]



def _set_rig_key(keys: list, frame: float, value, interp: str) -> list:
    """A rig channel's keys with one set, through the one key helper (orrunfx.anim.keys): scalar or vector values,
    an older key without interpolation reads as "smooth", and a key's handles and easing survive the edit."""
    from ..anim import keys as K

    keys = K.check(keys)
    return K.set_key(keys, frame, value, K.legacy_interp(keys, frame, interp))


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
        """Put a Rig node and a Pose node after field node ``node`` (or answer the ones already there). They go before the steps that say
        where the object is, so its bones go where it goes. What is shown is the posed object, in its place."""
        from ..core.object_commands import is_place

        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        end = node
        while is_place(g["nodes"][node]) and (up := next((lk["from"] for lk in g["links"] if lk["to"] == node), None)):
            node = up
        placed = end if end != node else None  # the object's last step, when it is moved after what is rigged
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
                gr.data["display"] = placed or p

            if made or g.get("display") != (placed or p):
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
            gr.data["display"] = placed or p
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

    def rig_parent(self, node: str, parts: list, to: str) -> dict:
        """Parent ``parts`` to ``to`` (a part, body or bone): they go where it goes, and stay where they are now. A body
        that already has a joint keeps it and turns on ``to`` instead; one with none is fixed to it. ``to`` "world" lets go:
        what was only fixed is free again. One undo step."""
        from ..fields import features as F
        from . import bones as BN

        if not isinstance(parts, list) or not parts or not all(isinstance(x, str) for x in parts):
            raise _err("parts must be a list of part names such as ['lamp']")
        r, _ = self._rig_nodes(node)
        rig, f = self._rig(r), self._rest_field(r)
        there = f.shapes()

        def body_of(name: str) -> str | None:
            return name if name in rig["bodies"] else S.owner_of(rig).get(name)

        for x in (*parts, *([] if to == S.WORLD else [to])):
            if x not in there and x not in rig["bodies"]:
                raise _err(f"no part or body {x!r}: there are {', '.join([*there, *rig['bodies']][:12])}")
        loose = [x for x in dict.fromkeys(parts) if body_of(x) is None]
        kids = list(dict.fromkeys(b for b in map(body_of, parts) if b))
        up = body_of(to) if to != S.WORLD else S.WORLD
        if up is None and to in loose or up in kids:
            raise _err(f"{to!r} already moves with {', '.join(parts)}: pick another part to hang them on")
        if to != S.WORLD:
            if up is None:
                up = _free_name(rig, to)
                rig["bodies"][up] = {"parts": [to]}
            if loose:  # parts of no body yet move as one
                name = _free_name(rig, loose[0])
                rig["bodies"][name] = {"parts": loose}
                kids.append(name)
        made = []
        for kid in kids:
            j = next((j for j in rig["joints"] if j["kind"] in S.TREE and j["child"] == kid), None)
            if to != S.WORLD and up is not None and kid in BN.above(rig, up):
                raise _err(f"{to!r} hangs on {kid!r} already: they can't hang on each other")
            if j is None:
                if to == S.WORLD:
                    continue
                p = rig["bodies"][kid].get("parts") or []
                box = [np.asarray(f.recipe()._node_bounds(x), np.float64) + F.placement(f.recipe(), x)[1] for x in p]
                mid = np.mean([np.min([b[0] for b in box], 0), np.max([b[1] for b in box], 0)], 0) if box else np.zeros(3)
                taken, jid, k = {x["id"] for x in rig["joints"]}, kid, 2
                while jid in taken:
                    jid, k = f"{kid}{k}", k + 1
                rig["joints"].append({"id": jid, "kind": "fixed", "anchor": mid.tolist(), "parent": up, "child": kid})
                made.append(jid)
            elif to == S.WORLD and j["kind"] == "fixed" and kid not in S.bones(rig):
                gone = _cascade(rig, {j["id"]})
                rig["joints"] = [x for x in rig["joints"] if x["id"] not in gone]
            else:
                j["parent"] = up
                made.append(j["id"])
        self._set_rig(r, rig, f"parent {', '.join(parts[:3])}")
        return {"rig": r, "parent": up, "children": kids, "joints": made}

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
        ``axis`` by hand. ``parent`` "auto" is the body right at the anchor, and joints made before it that hang on the
        world there hang on ``child`` from now on (``rehung``). Pistons and pins take ``a`` and ``b`` ({body, point}) and ``solves``; gears, belts and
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
        rehung = []
        if kind in S.TREE and parent == "auto":
            from . import bones as BN

            f = self._rest_field(r)
            j["parent"] = BN.touching(f, rig, S._vec(j["anchor"], "anchor"), child)
            if j["parent"] in rig["bodies"] and child in BN.above(rig, j["parent"]):
                j["parent"] = S.WORLD
            up = BN.above(rig, j["parent"])
            for o in rig["joints"]:
                if (o["kind"] in S.TREE and o.get("parent") == S.WORLD and o["child"] not in up
                        and o["child"] != child and BN.touching(f, rig, o["anchor"], o["child"]) == child):  # fmt: skip
                    o["parent"] = child
                    rehung.append(o["child"])
        rig["joints"].append(j)
        self._set_rig(r, rig, f"add {kind} {jid}")
        return {"rig": r, "joint": j, **({"rehung": rehung} if rehung else {})}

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
        sv = self._solver(r, frame).at(K.values_at(self._channels(p), float(frame)))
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
            keys = c.get("keys") or []
            keys = _set_rig_key(keys, float(frame), v, "smooth")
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
        sv = self._solver(r, frame).at(K.values_at(self._channels(p), float(frame)))
        names = sv.free if joints is None else joints
        bad = [j for j in names if j not in sv.free]
        if bad:
            raise _err(f"{bad} can't be keyed here (set by another joint, or not a joint that moves)")
        ch = self._channels(p)

        for jid in names:
            v = info["values"].get(jid)
            if v is None:
                continue
            c = dict(ch.get(jid) or {})
            keys = c.get("keys") or []
            keys = _set_rig_key(keys, float(frame), v if isinstance(v, list) else float(v), "smooth")
            c["keys"] = keys
            c.pop("value", None)
            ch[jid] = c
        self._edit(f"key {len(names)} joints at {frame:g}", lambda g: g.set_param(p, "channels", json.dumps(ch)))
        return {"pose": p, "keyed": list(names), "frame": float(frame)}

    def rig_set_keys(self, node: str, keys: dict) -> dict:
        """Replace the keys of joints, as the Timeline does when they are moved, copied or deleted: ``{joint: [[frame, value,
        interpolation], ...]}``. An empty list leaves the joint at the value it had at its first key."""
        from ..anim import keys as AK

        _r, p = self._need_pose(node)
        ch = self._channels(p)
        if not isinstance(keys, dict) or not keys:
            raise _err("keys is {joint: [[frame, value, interpolation], ...]}")
        for jid, new in keys.items():
            if not (ch.get(jid) or {}).get("keys"):
                raise _err(f"{jid} has no keys")
            c = dict(ch[jid])
            if new:
                try:
                    c["keys"] = AK.check(new)
                except ValueError as e:
                    raise _err(f"{jid}: {e}") from None
            else:
                c["value"] = AK.value(c.pop("keys")[0])
            ch[jid] = c
        self._edit(f"keys of {len(keys)} joints", lambda g: g.set_param(p, "channels", json.dumps(ch)))
        return {"pose": p, "joints": sorted(keys)}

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

    # -- bones (R2a) ------------------------------------------------------------------------------------------
    def _rest_field(self, rig_node: str):
        f = self.field(rig_node)
        if f is None:
            raise _err(f"node {rig_node!r} does not cook")
        return f

    def _mirror_default(self, f, mirror, name: str) -> bool:
        from . import bones as BN

        if mirror is not None:
            return bool(mirror)
        return BN.side_of(name) is not None and f.cached("rig_symmetric", lambda: BN.symmetric(f))

    def rig_medial(self, node: str, origin: list, direction: list) -> dict:
        """The point in the middle of the volume behind a click (a ray ``origin`` + t ``direction`` in the rest
        model): through the thickness, then onto the limb's medial line. Answers point, depth (m from the
        surface), entry and exit; refused when the ray misses."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        try:
            o, d = S._vec(origin, "origin"), S._vec(direction, "direction", unit=True)
        except S.RigError as e:
            raise _err(str(e)) from None
        m = BN.medial(self._rest_field(r), o, d)
        if m is None:
            raise _err("the ray misses the model: click on its surface")
        return m

    def _bind_through(self, rig_node: str, rig: dict, bones: list[str]) -> dict:
        from . import bones as BN

        f = self._rest_field(rig_node)
        parts = BN.parts_through(f, rig, bones)
        return BN.auto_bind(f, rig, parts, bones) if parts else {}

    def rig_bone(self, node: str, name: str, head: list, tail: list, parent: str = "world", kind: str = "ball",
                 limits: list | None = None, mirror: bool | None = None, bind: bool = False) -> dict:  # fmt: skip
        """Add bone ``name`` from ``head`` (where it turns) to ``tail``, hanging on bone ``parent`` (or the
        world); ``kind`` ball (default), hinge (axis across the bone) or fixed. A side in the name (``arm.L``)
        on a symmetric model also makes the other side's bone (``mirror`` false stops it). Parts bind with
        rig_bind or rig_bind_auto, or with ``bind`` at once: those the bone runs through that nothing holds yet."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        if not isinstance(name, str) or not name or name == S.WORLD or "|" in name:
            raise _err("a bone needs a name, such as 'upper_arm.L'")
        try:
            h, t = S._vec(head, "head"), S._vec(tail, "tail")
            j = BN.add_bone(rig, name, h, t, parent, kind, limits)
            made = [name]
            if self._mirror_default(self._rest_field(r), mirror, name):
                made += BN.mirror_bones(rig, [name], set(BN.bindable_parts(self._rest_field(r))))
            bound = self._bind_through(r, rig, made) if bind else {}
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"bone {name}")
        return {"rig": r, "bones": made, "joint": j, "bound": bound}

    def rig_chain(self, node: str, name: str, points: list | None = None, rays: list | None = None,
                  count: int | None = None, parent: str = "world", kind: str = "ball", ik: bool = False,
                  pole: list | None = None, mirror: bool | None = None, bind: bool = False) -> dict:  # fmt: skip
        """A chain of bones down a limb: ``name.1 .. name.n``. Give ``points`` (the joints, n + 1 of them) or
        ``rays`` (a stroke along the limb: [[origin, direction], ...] cast into the view; each lands in the middle
        of the volume and the run is cut into ``count`` even bones, default one per about three limb widths).
        ``ik`` adds an IK chain on it (``pole``: the point its middle joint bends towards). Mirrors and binds like
        rig_bone; with ``bind`` a stroke through several free parts gives each its own bone, jointed where they meet."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        f = self._rest_field(r)
        if count is not None and not (isinstance(count, int) and 1 <= count <= 64):
            raise _err("count must be 1 to 64 bones")
        try:
            if points is not None:
                pts = [S._vec(p, "a chain point") for p in points]
                if count is not None:
                    pts = BN.resample(pts, int(count))
            elif rays is not None:
                if not isinstance(rays, list) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in rays):
                    raise S.RigError("rays must be [[origin, direction], ...]")
                pts = BN.stroke(f, [(S._vec(o, "origin"), S._vec(d, "direction", unit=True)) for o, d in rays],
                                None if count is None else int(count), parts=BN.free_parts(f, rig) if bind else None)  # fmt: skip
            else:
                raise S.RigError("give the chain's points or a stroke's rays")
            lo, hi = f.bounds()
            xs = [p[0] for p in pts]  # a side only when the whole chain is on it: a mast drawn a little askew is no limb
            base = BN.side_name(name, 0.0 if min(xs) < 0 < max(xs) else min(xs, key=abs), 0.015 * float(np.max(np.subtract(hi, lo))))
            names = BN.add_chain(rig, base, pts, parent, kind)
            out_ik = None
            if ik:
                pl = {"body": S.WORLD, "point": S._vec(pole, "pole")} if pole is not None else None
                out_ik = BN.add_ik(rig, names, pl)["id"]
            made = list(names)
            if self._mirror_default(f, mirror, base):
                made += BN.mirror_bones(rig, names, set(BN.bindable_parts(f)))
            bound = self._bind_through(r, rig, made) if bind else {}
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"chain {base}")
        return {"rig": r, "bones": made, "chain": names, "points": pts, "ik": out_ik, "bound": bound}

    def rig_bone_remove(self, node: str, name: str) -> dict:
        """Remove bone ``name``: its children hang on its parent, its parts stay where they are (the world holds
        them), and the IK chains through it go."""
        from . import bones as BN

        r, p = self._rig_nodes(node)
        rig = self._rig(r)
        try:
            gone = BN.remove_bone(rig, name)
            S.check(rig)
        except S.RigError as e:
            raise _err(str(e)) from None

        def change(g):
            g.set_param(r, "rig", S.dumps(rig))
            if p is not None:
                ch = self._channels(p)
                drop = gone | {S.fk_channel(x) for x in gone}
                g.set_param(p, "channels", json.dumps({k: v for k, v in ch.items() if k not in drop}))

        self._edit(f"remove bone {name}", change)
        return {"rig": r, "removed": sorted(gone)}

    def rig_bone_mirror(self, node: str, bones: list) -> dict:
        """Copy ``bones`` (named with a side: ``arm.L``) to the other side of x = 0, with their joints, limits,
        IK chains and parts (each part's mirror by name). Bones already there are replaced."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        if not isinstance(bones, list) or not bones:
            raise _err("bones must list the bones to mirror, such as ['upper_arm.L']")
        try:
            made = BN.mirror_bones(rig, bones, set(BN.bindable_parts(self._rest_field(r))))
        except S.RigError as e:
            raise _err(str(e)) from None
        if not made:
            raise _err("none of those bones has a side in its name (.L, .R, _L, _R)")
        self._set_rig(r, rig, f"mirror {len(made)} bones")
        return {"rig": r, "bones": made}

    def rig_bind(self, node: str, bone: str, parts: list) -> dict:
        """Bind ``parts`` to ``bone`` rigidly (hard bind: they ride it whole). ``bone`` "world" unbinds them."""
        if not isinstance(parts, list) or not parts or not all(isinstance(x, str) for x in parts):
            raise _err("parts must list part names")
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        if bone != S.WORLD and bone not in rig["bodies"]:
            raise _err(f"no bone {bone!r}")
        for b in rig["bodies"].values():
            b["parts"] = [x for x in b["parts"] if x not in parts]
        if bone != S.WORLD:
            rig["bodies"][bone]["parts"] = list(dict.fromkeys([*rig["bodies"][bone]["parts"], *parts]))
        from .deform import check_parts

        try:
            check_parts(self._rest_field(r), rig)
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"bind {len(parts)} to {bone}")
        return {"rig": r, "bone": bone, "parts": parts}

    def rig_bind_auto(self, node: str, parts: list | None = None, bones: list | None = None,
                      replace: bool = False) -> dict:  # fmt: skip
        """Bind each part to the bone nearest most of its volume (hard bind). Default: the parts no bone holds
        yet (``replace``: every part). Answers each part's bone and share; ``spans`` lists parts with under 80 %
        of their volume by one bone: they ride it rigidly and need soft weights (R2b) to bend."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        try:
            got = BN.auto_bind(self._rest_field(r), rig, parts, bones, replace)
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"bind {len(got)} parts")
        return {"rig": r, "bound": got, "spans": sorted(p for p, v in got.items() if v["share"] < BN.SPLIT)}

    def rig_ik(self, node: str, bone: str = "", bones: list | None = None, pole: list | None = None,
               name: str = "") -> dict:  # fmt: skip
        """An IK chain ending at ``bone`` (up to where its line branches; Blender's Shift I) or over ``bones``
        (root first). ``pole``: the point the middle joint bends towards. Its target channel starts at the end."""
        from . import bones as BN

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        try:
            run = bones or (BN.chain_up(rig, bone) if bone else None)
            if not run:
                raise S.RigError("name the end bone (bone) or the chain's bones (bones)")
            pl = {"body": S.WORLD, "point": S._vec(pole, "pole")} if pole is not None else None
            j = BN.add_ik(rig, run, pl, name or None)
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"IK {j['id']}")
        return {"rig": r, "ik": j}

    def rig_ik_fk(self, node: str, chain: str, mode: str, frame: float = 0.0, snap: bool = True) -> dict:
        """Switch IK chain ``chain`` to ``fk`` (its joints posed one by one) or ``ik`` (its end follows the target)
        at ``frame``. ``snap`` (default) keeps the pose: FK takes the angles IK had solved, IK puts the target
        where the end is. Keyed when the chain's channels are keyed."""
        if mode not in ("ik", "fk"):
            raise _err("mode must be ik or fk")
        r, p = self._need_pose(node)
        rig = self._rig(r)
        try:
            j = S.joint(rig, chain)
        except S.RigError as e:
            raise _err(str(e)) from None
        if j["kind"] != "ik":
            raise _err(f"{chain} is a {j['kind']}: name an IK chain")
        from .nodes import pose_of

        info = pose_of(self.field(p, frame=float(frame))) or {}
        values = info.get("values") or {}
        ch = self._channels(p)
        keyed = any((ch.get(x) or {}).get("keys") for x in [chain, *j["chain"]])

        def put(jid: str, v) -> None:
            c = dict(ch.get(jid) or {})
            if keyed:
                keys = [k for k in (c.get("keys") or []) if _K.frame(k) != float(frame)]
                if not keys and jid.endswith(".fk"):  # hold the old state up to here: key it at the chain's first key
                    first = min((_K.frame(k) for x in [chain, *j["chain"]] for k in (ch.get(x) or {}).get("keys") or []),
                                default=float(frame))  # fmt: skip
                    if first < float(frame):
                        keys = [[float(first), float(c.get("value", 1.0 if j.get("fk") else 0.0)), "constant"]]
                keys = _set_rig_key(keys, float(frame), v, "constant" if jid.endswith(".fk") else "smooth")
                c["keys"] = keys
                c.pop("value", None)
            else:
                c["value"] = v
            ch[jid] = c

        if snap and values:
            if mode == "fk":
                for x in j["chain"]:
                    if x in values:
                        put(x, values[x])
            else:
                T = info.get("T") or {}
                Rb, tb = T.get(j["end"]["body"], K.IDENT)
                put(chain, [float(v) for v in K.apply((np.asarray(Rb), np.asarray(tb)), j["end"]["point"])])
        put(S.fk_channel(chain), 1.0 if mode == "fk" else 0.0)
        self._edit(f"{chain} {mode.upper()}", lambda g: g.set_param(p, "channels", json.dumps(ch)))
        return self.rig_report(p, frame)

    # -- soft weights (R2b) -------------------------------------------------------------------------------------
    def _skin_edit(self, r: str, rig: dict, label: str) -> dict:
        """Check the new weights compute (a bad stroke or an empty soft part is refused here), then save."""
        from . import weights as W

        try:
            S.check(rig)
            from .deform import check_parts

            f = self._rest_field(r)
            check_parts(f, rig)
            wt = W.weights(f, rig) if W.soft_parts(rig) else None
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, label)
        return {"rig": r, "soft": W.soft_parts(rig), "settings": {k: v for k, v in W.settings(rig).items()
                                                                if k not in ("strokes", "transfer")},
                "strokes": len(W.settings(rig)["strokes"]),
                "unweighted": wt.unweighted if wt is not None else 0}  # fmt: skip

    def rig_soft(self, node: str, parts: list, soft: bool = True) -> dict:
        """Make ``parts`` soft (they bend with weights instead of riding one bone whole) or, with ``soft`` false,
        hard again (they stay put until bound). A soft part leaves the bone it rode."""
        if not isinstance(parts, list) or not parts or not all(isinstance(x, str) for x in parts):
            raise _err("parts must list part names")
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        sk = rig.setdefault("skin", {})
        cur = list(sk.get("parts", []))
        if soft:
            for b in rig["bodies"].values():
                b["parts"] = [x for x in b["parts"] if x not in parts]
            cur = list(dict.fromkeys([*cur, *parts]))
        else:
            cur = [x for x in cur if x not in parts]
        sk["parts"] = cur
        return self._skin_edit(r, rig, f"{'soften' if soft else 'harden'} {len(parts)} part{'s' * (len(parts) > 1)}")

    def rig_weights(self, node: str, deform: str | None = None, cells: int | None = None, limit: int | None = None,
                    locks: list | None = None, clear: bool = False) -> dict:  # fmt: skip
        """Soft weight settings: ``deform`` "lbs" (linear blend) or "dq" (dual quaternion: no candy-wrap at a twist),
        ``cells`` (grid cells along the soft parts' longest side), ``limit`` (influences per point, 1-4),
        ``locks`` (bones no stroke or normalising changes). ``clear`` drops every stroke (back to volume weights)."""
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        sk = rig.setdefault("skin", {})
        for k, v in (("deform", deform), ("cells", cells), ("limit", limit), ("locks", locks)):
            if v is not None:
                sk[k] = v
        if clear:
            sk.pop("strokes", None)
            sk.pop("transfer", None)
        return self._skin_edit(r, rig, "weights: clear strokes" if clear else "weight settings")

    def rig_weight_paint(self, node: str, strokes: list) -> dict:
        """Add weight strokes (one undo step): each ``{"op", ...}``. Dabs ``add``, ``subtract``, ``replace``
        (``bone``, ``at`` [x,y,z] rest point, ``radius`` m, ``strength`` 0-1, ``hardness``, ``value`` for replace);
        ``blur`` (``at``, ``radius``, ``strength``); ``smooth`` (whole map, ``passes``, ``strength``); ``gradient``
        (``bone``, ``from``, ``to``, ``radius``, ``value_from``, ``value_to``); ``mirror`` (``from`` "+x" or "-x");
        ``normalize``. Weights are normalised after each stroke; locked bones never change."""
        if not isinstance(strokes, list) or not strokes:
            raise _err("strokes must be a list of {op, ...}")
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        sk = rig.setdefault("skin", {})
        if not sk.get("parts"):
            raise _err("no soft parts to paint: make parts soft first (rig_soft)")
        sk["strokes"] = [*sk.get("strokes", []), *strokes]
        ops = sorted({str(x.get("op")) for x in strokes if isinstance(x, dict)})
        return self._skin_edit(r, rig, f"weight paint ({', '.join(ops)})")

    def rig_weight_transfer(self, node: str, points: list | None = None, weights: dict | None = None,
                            path: str = "") -> dict:  # fmt: skip
        """Start the soft weights from a base mesh's instead of the volume guess: ``points`` (rest positions) and
        ``weights`` ``{bone: [one per point]}``, or ``path`` to a .json with both. Bones the volume doesn't reach
        from a point still get nothing there. Strokes apply on top."""
        if path:
            from pathlib import Path

            try:
                data = json.loads(Path(path).read_text())
            except (OSError, ValueError) as e:
                raise _err(f"can't read {path}: {e}") from None
            points, weights = data.get("points"), data.get("weights")
        if not isinstance(points, list) or not isinstance(weights, dict):
            raise _err("give points and weights, or a path to a .json with both")
        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        sk = rig.setdefault("skin", {})
        try:
            sk["transfer"] = {"points": [[float(x) for x in p] for p in points],
                              "weights": {b: [float(x) for x in v] for b, v in weights.items()}}  # fmt: skip
        except (TypeError, ValueError):
            raise _err("transfer points are [x, y, z] lists and weights {bone: [numbers]}") from None
        return self._skin_edit(r, rig, f"transfer weights ({len(points)} points)")

    def rig_weight_probe(self, node: str, point: list) -> dict:
        """The soft weights at a rest point: ``{bone: weight}`` strongest first (summing to 1), and the bones the
        volume reaches there."""
        from . import weights as W

        r, _ = self._rig_nodes(node)
        rig = self._rig(r)
        if not W.soft_parts(rig):
            raise _err("the rig has no soft parts")
        try:
            wt = W.weights(self._rest_field(r), rig)
            got = wt.probe(S._vec(point, "point"))
        except S.RigError as e:
            raise _err(str(e)) from None
        return {"rig": r, "point": point, "weights": got}

    # -- reading ----------------------------------------------------------------------------------------------
    def rig_report(self, node: str, frame: float = 0.0) -> dict:
        """The rig at ``frame``: its bodies, joints, each joint's value, limits, room left and state (ok, near
        limit, at limit, open loop, stalled, broken), the mode and the node's sentence."""
        r, p = self._rig_nodes(node)
        rig = self._rig(r)
        out = {"rig": r, "pose": p, "bodies": {b: s["parts"] for b, s in rig["bodies"].items()},
               "joints": rig["joints"], "story": story(rig), "free": S.free_channels(rig),
               "bones": {b: {**v, "parent": next((j.get("parent", S.WORLD) for j in rig["joints"]
                                                  if j["kind"] in S.TREE and j.get("child") == b), S.WORLD)}
                         for b, v in S.bones(rig).items()}}  # fmt: skip
        if rig.get("skin"):
            from . import weights as W

            out["skin"] = {k: v for k, v in W.settings(rig).items() if k != "transfer"} | {
                "strokes": len(W.settings(rig)["strokes"])}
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
                if info.get("soft"):
                    out["soft"] = info["soft"]
                if rig["bodies"] and S.iks(rig):
                    vals = K.values_at(self._channels(p), float(frame))
                    sv = self._solver(r, frame)
                    fk = sv.fk_of(vals)
                    out["free"] = sv.at(vals).free
                    out["chains"] = {
                        j["id"]: {
                            "mode": "fk" if j["id"] in fk else "ik",
                            "bones": [sv.by_id[c]["child"] for c in j["chain"]],
                            "end": j["end"]["body"],
                        }
                        for j in S.iks(rig)
                    }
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


def _free_name(rig: dict, name: str) -> str:
    out, k = name, 2
    while out in rig["bodies"]:
        out, k = f"{name}{k}", k + 1
    return out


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
