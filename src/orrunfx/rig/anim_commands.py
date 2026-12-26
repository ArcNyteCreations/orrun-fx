# SPDX-License-Identifier: GPL-3.0-or-later
"""``anim_*`` and ``skel_*`` commands: the one animation core and the one skeleton schema for agents and scripts
(docs/plans/rig-foundation.md D8, D10). Mixed into the Engine (core/commands.py).

A channel path is ``<owner>/<target>``: ``Hero/l_lowarm.rx`` (a character joint's Euler angle, degrees),
``Hero/root.x``, ``Hero/muscle:biceps_brachii.L`` (activation), ``pose1/boom`` (a Rig Pose node's joint),
``box1/position.z`` (a node parameter). Frames everywhere; fractional frames are fine. Every edit is one undo step
and answers the frames it can change (``dirty``: the shared sim cache re-runs from the first).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..anim import curve as C
from ..anim import keys as K
from ..anim import modifiers as M
from ..anim import store as AS
from ..core import attach, constraints, render_camera

ANIM_COMMANDS = ("anim_channels", "anim_evaluate", "anim_set_key", "anim_delete_key", "anim_set_channel")
SKEL_COMMANDS = ("skel_info", "skel_export")
ANIM_READS = ("anim_channels", "anim_evaluate", "skel_info", "skel_export")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _range(r, scale: float = 1.0) -> list | None:
    """A dirty range for the caller, in scene frames (``scale``: owner frames per scene frame); None = open end."""
    if r is None:
        return None
    return [None if math.isinf(r[0]) else r[0] / scale, None if math.isinf(r[1]) else r[1] / scale]


class AnimCommands:
    """The animation core and skeleton schema as commands."""

    if TYPE_CHECKING:
        scene: Any

        def _find(self, name: str) -> Any: ...
        def _checkpoint(self, label: str) -> None: ...
        def _invalidate(self) -> None: ...
        def _edit(self, label: str, change: Callable, verify: Any = None) -> Any: ...

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _anim_store(self, owner: str | None = None) -> dict:
        from ..scene.anim_store import scene_store

        return scene_store(self.scene, None if owner is None else {owner})

    def _anim_owner(self, path: str) -> tuple[str, str, str, Any]:
        """(kind, owner, target, object): kind is "character", "rig_pose", "node" or "scene"."""
        try:
            owner, target = AS.split_path(path)
        except AS.StoreError as e:
            raise _err(str(e)) from None
        for c in self.scene.characters:
            if c.name == owner:
                return "character", owner, target, c
        nodes = (self.scene.graph or {}).get("nodes") or {}
        if owner in nodes:
            return ("rig_pose" if nodes[owner].get("type") == "rig_pose" else "node"), owner, target, nodes[owner]
        return "scene", owner, target, None

    def _fps_scale(self, kind, obj) -> float:
        """Owner frames per scene frame: a character keeps frames at its own fps; everything else at the scene's."""
        if kind != "character":
            return 1.0
        return float(obj.fps) / float(self.scene.settings.fps)

    def _whole_pose_key(self, obj, target: str, frame_c: float) -> None:
        """Under whole-pose blending (limits, euler) a joint a pose key leaves out sits at rest. Before one Euler or
        root channel gets a key at a time no pose key has yet, key the whole pose as it plays there, so only the
        keyed angle changes (what the char_rig_* commands do)."""
        from ..anim import character as AC

        if getattr(obj, "blend", "limits") not in ("limits", "euler") or target.startswith(AC.MUSCLE):
            return
        t = frame_c / float(obj.fps)
        if any(abs(k.time - t) < 1e-9 for k in obj.keys):
            return
        from ..scene.scene import PoseKey
        from ..character.motion import without_layers
        from ..solvers.character import pose_at, root_at

        bare = without_layers(obj)  # layers play on top of the key again
        pose = {j: (float(v[0]), float(v[1]), float(v[2])) for j, v in pose_at(bare, t).items()}
        obj.keys = sorted([*obj.keys, PoseKey(t, pose, root_at(bare, t))], key=lambda k: k.time)

    def _check_character_value(self, path: str, target: str, value: Any) -> None:
        from ..anim import character as AC

        if not AC.view_path(target):
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise _err(f"{path}: a character's joint angle, root or muscle channel keys one number")
        if target.startswith(AC.MUSCLE) and not 0.0 <= float(value) <= 1.0:
            raise _err(f"{path}: a muscle activation is between 0 and 1; got {value}")

    def _channel_now(self, kind, target, obj, path) -> Any:
        if kind == "character":
            return obj.channels.get(target)
        if kind == "rig_pose":
            from ..scene.anim_store import rig_channels

            return rig_channels(obj).get(target)
        if kind == "node":
            from ..scene.anim_store import node_channel

            return node_channel(obj, target)
        return ((self.scene.anim or {}).get("channels") or {}).get(path)

    def _write_channel(self, label: str, kind, owner, target, obj, path, ch) -> None:
        """Write one channel (None: remove it) where its owner keeps it, as one undo step."""
        if kind == "character":
            self._checkpoint(label)
            chans = dict(obj.channels)
            if ch is None or not C.channel_parts(ch)[0]:
                chans.pop(target, None)
            else:
                chans[target] = ch
            obj.channels = chans
            self._invalidate()
            return
        if kind == "scene":
            self._checkpoint(label)
            st = dict(self.scene.anim or AS.empty())
            st["channels"] = dict(st.get("channels") or {})
            if ch is None:
                st["channels"].pop(path, None)
            else:
                st["channels"][path] = ch
            self.scene.anim = st
            if path not in render_camera.PATHS and not (path.startswith(constraints.OWNER) and attach.for_sim(self.scene) is self.scene):
                # (the render camera never changes a simulation, nor does a constraint of what is not in one)
                self._invalidate()
            return
        keys = None if ch is None else C.channel_parts(ch)[0]
        more = {"extrapolation": ch.get("extrapolation", "hold"), "modifiers": ch.get("modifiers") or []} if isinstance(ch, dict) else {}
        if kind == "node":
            def change(g):
                g.set_keys(owner, target, keys or [])
                if more and keys:
                    g.set_curve(owner, target, **more)

            self._edit(label, change)
            return
        # a Rig Pose node's joint channel: its channels JSON text

        def change_rig(g):
            p = g.nodes[owner]["params"]
            chans = json.loads(p.get("channels") or "{}")
            c = dict(chans.get(target) or {})
            if keys:
                c["keys"] = keys
                c.pop("value", None)
            else:
                c.pop("keys", None)
            for k, v in more.items():
                c.pop(k, None)
                if keys and v and v != "hold":
                    c[k] = v
            chans[target] = c
            g.set_param(owner, "channels", json.dumps(chans))

        self._edit(label, change_rig)

    # -- reads ------------------------------------------------------------------------------------------------------
    def anim_channels(self, owner: str | None = None) -> dict:
        """Every animated channel of the scene (or of ``owner``) as one store would hold it: path, key count, first
        and last key frame, interpolations used, and whether it has handles, extrapolation or modifiers. Frames at
        the scene's fps."""
        st = self._anim_store(owner)
        out = []
        for p in AS.channel_paths(st, owner):
            ch = st["channels"].get(p)
            if ch is None:
                continue
            ks, ex, mods = C.channel_parts(ch)
            out.append({"path": p, "keys": len(ks), "first": K.frame(ks[0]) if ks else None,
                        "last": K.frame(ks[-1]) if ks else None, "interps": sorted({K.interp(k) for k in ks}),
                        "handles": any(K.extras(k) for k in ks), "extrapolation": ex,
                        "modifiers": [m["type"] for m in mods]})  # fmt: skip
        layers = [{"name": ly["name"], "mode": ly["mode"], "weight": ly["weight"], "mute": ly["mute"],
                   "channels": sorted(ly["channels"])} for ly in st["layers"]]  # fmt: skip
        return {"fps": float(self.scene.settings.fps), "channels": out, "layers": layers, "span": AS.frame_span(st, owner)}

    def anim_evaluate(self, frame: float, owner: str | None = None, paths: list[str] | None = None,
                      velocity: bool = False) -> dict:  # fmt: skip
        """Every channel's value at ``frame`` (sub-frame allowed), the scene's or ``owner``'s or the named ``paths``;
        with ``velocity`` also each channel's rate per frame (analytic from the curves). Pure: the same scene and
        frame always give the same numbers."""
        if not (isinstance(frame, (int, float)) and math.isfinite(frame)):
            raise _err("frame must be a finite number")
        st = self._anim_store(owner)
        vals = AS.evaluate(st, float(frame), owner, paths)
        out: dict[str, Any] = {"frame": float(frame), "values": {p: _plain(v) for p, v in vals.items()}}
        if velocity:
            out["velocity"] = {p: _plain(v) for p, v in AS.velocity(st, float(frame), owner, paths).items()}
        return out

    # -- edits ------------------------------------------------------------------------------------------------------
    def anim_set_key(self, path: str, frame: float, value: Any, interpolation: str | None = None,
                     handle_left: list | None = None, handle_right: list | None = None,
                     handle_type: str | None = None, easing: str | None = None) -> dict:  # fmt: skip
        """Set a key on channel ``path`` at ``frame`` (one undo step). A key already there keeps its interpolation,
        handles and easing unless new ones are given. ``interpolation``: constant, linear, smooth, ease, bezier or an
        easing family (sine, quad, cubic, quart, quint, expo, circ, back, elastic, bounce) with ``easing`` in, out or
        in_out. Handles are ``[frames, value]`` offsets from the key (left points back); ``handle_type`` auto,
        auto_clamped, vector, aligned or free. Answers the channel's keys and the frames the edit can change."""
        kind, owner, target, obj = self._anim_owner(path)
        if not (isinstance(frame, (int, float)) and math.isfinite(frame)):
            raise _err("frame must be a finite number")
        if kind == "node" and not isinstance(value, (int, float)):
            raise _err(f"{path}: a node parameter channel keys one number")
        if kind == "character":
            self._check_character_value(path, target, value)
        s = self._fps_scale(kind, obj)
        fc = float(frame) * s  # the frame in the owner's own frames
        label = f"key {path} @ {float(frame):g}"
        old = self._channel_now(kind, target, obj, path)
        ks = C.channel_parts(old)[0] if old is not None else []
        try:
            new_keys = K.set_key(K.check(ks), fc, value, interpolation, hl=handle_left, hr=handle_right,
                                 ht=handle_type, e=easing)  # fmt: skip
        except (K.KeyError_, TypeError, ValueError) as e:
            raise _err(f"{path}: {e}") from None
        if kind == "character" and getattr(obj, "blend", "limits") in ("limits", "euler"):
            self._checkpoint(label)  # one undo step: the whole-pose key and the channel key together
            before_st = {"channels": dict(obj.channels)}
            self._whole_pose_key(obj, target, fc)
            old = self._channel_now(kind, target, obj, path)
            ks = C.channel_parts(old)[0] if old is not None else []
            new_keys = K.set_key(K.check(ks), fc, value, interpolation, hl=handle_left, hr=handle_right,
                                 ht=handle_type, e=easing)  # fmt: skip
            new = dict(old, keys=new_keys) if isinstance(old, dict) else new_keys
            chans = dict(obj.channels)
            chans[target] = new
            obj.channels = chans
            self._invalidate()
            dirty = AS.dirty_range(before_st, {"channels": dict(obj.channels)})
        else:
            new = dict(old, keys=new_keys) if isinstance(old, dict) else new_keys
            before = {"channels": {path: old} if old is not None else {}}
            self._write_channel(label, kind, owner, target, obj, path, new)
            dirty = AS.dirty_range(before, {"channels": {path: new}})
        return {"path": path, "keys": [_plain_key(k) for k in K.scale_time(new_keys, 1.0 / s)],
                "dirty": _range(dirty, s)}

    def anim_delete_key(self, path: str, frame: float) -> dict:
        """Remove the key at ``frame`` from channel ``path`` (one undo step); the channel goes with its last key."""
        kind, owner, target, obj = self._anim_owner(path)
        s = self._fps_scale(kind, obj)
        fc = float(frame) * s
        old = self._channel_now(kind, target, obj, path)
        ks = C.channel_parts(old)[0] if old is not None else []
        if not any(abs(K.frame(k) - fc) < 1e-6 for k in ks):
            raise _err(f"{path} has no key at frame {float(frame):g}; keys at {[K.frame(k) / s for k in ks]}")
        left = [k for k in ks if abs(K.frame(k) - fc) >= 1e-6]
        new = (dict(old, keys=left) if isinstance(old, dict) else left) if left else None
        self._write_channel(f"delete key {path} @ {float(frame):g}", kind, owner, target, obj, path, new)
        dirty = AS.dirty_range({"channels": {path: old}}, {"channels": {path: new} if new is not None else {}})
        return {"path": path, "keys": [_plain_key(k) for k in K.scale_time(left, 1.0 / s)], "dirty": _range(dirty, s)}

    def anim_set_channel(self, path: str, extrapolation: str | None = None, modifiers: list | None = None) -> dict:
        """How channel ``path`` goes on past its keys (``extrapolation``: hold, linear, cycle, cycle_offset, bounce) and its
        ``modifiers``, a list worked from first to last ([] removes them); the keys stay as they are. {"type": "smooth", "sigma",
        "width"} evens out shake; {"type": "lag", "frames"} trails behind; {"type": "spring", "frames" (one swing), "damping"
        (0.01 to 1)} wobbles as it settles; {"type": "noise", "strength", "scale", "phase", "seed", "offset", "depth", "lacunarity",
        "roughness", "blend"}; {"type": "stepped", "step", "offset"}; {"type": "limits", "min", "max", "min_frame", "max_frame"};
        {"type": "cycles", "before", "after", "before_cycles", "after_cycles"}; {"type": "generator", "mode", "coefficients",
        "additive"}; {"type": "function", "function", "amplitude", "multiplier", "offset", "value_offset", "additive"};
        {"type": "envelope", "reference", "min", "max", "points"}. Each may have "mute", "influence", "start", "end", "blend_in" and
        "blend_out". Lengths are frames. On a node they come after an expression. A character plays its curves as drawn from then on
        (blend "curves"). One undo step."""
        kind, owner, target, obj = self._anim_owner(path)
        old = self._channel_now(kind, target, obj, path)
        if old is None and kind == "node" and target in (obj.get("expr") or {}):
            return self._expression_curve(path, owner, target, extrapolation, modifiers)
        if old is None:
            raise _err(f"{path} has no keys yet; key it first (anim_set_key)")
        s = self._fps_scale(kind, obj)
        ch = dict(old) if isinstance(old, dict) else {"keys": old}
        if extrapolation is not None:
            ch["extrapolation"] = extrapolation
        if modifiers is not None:
            ch["modifiers"] = modifiers
        try:
            if modifiers is not None:
                ch["modifiers"] = [M.scaled(M.check(m), s) if s != 1.0 else M.check(m) for m in modifiers]
            ch = C.check_channel(ch)
            C.sample(ch, 0.0)
        except (C.CurveError, K.KeyError_, TypeError, ValueError) as e:
            raise _err(f"{path}: {e}") from None
        self._write_channel(f"channel {path}", kind, owner, target, obj, path, ch)
        if kind == "character" and isinstance(ch, dict) and obj.blend != "curves" and not target.startswith("muscle:"):
            self._as_curves(obj)
        dirty = AS.dirty_range({"channels": {path: old}}, {"channels": {path: ch}})
        dirty = _range(dirty, self._fps_scale(kind, obj))
        return {"path": path, "extrapolation": ch.get("extrapolation", "hold") if isinstance(ch, dict) else "hold",
                "modifiers": [M.scaled(m, 1.0 / s) if s != 1.0 else m for m in ch.get("modifiers", [])] if isinstance(ch, dict) else [],
                "dirty": dirty}

    def _expression_curve(self, path: str, node: str, chan: str, extrapolation, modifiers) -> dict:
        """Modifiers on a channel that an expression alone drives."""
        if extrapolation not in (None, "hold"):
            raise _err(f"{path} has no keys to go on from; an expression says its value at every frame")
        self._edit(f"channel {path}", lambda g: g.set_curve(node, chan, None, modifiers))
        now = ((self.scene.graph["nodes"][node].get("curves") or {}).get(chan) or {}).get("modifiers", [])
        return {"path": path, "extrapolation": "hold", "modifiers": now, "dirty": [None, None]}

    def _as_curves(self, c) -> None:
        """The character plays each channel as its curve is drawn; every joint is keyed on every pose it had, so nothing jumps."""
        from ..character.commands import _per_joint, _rig_limits

        if c.blend == "limits":
            lim = _rig_limits(c.package, c.limits)
            if lim is not None:
                keys = [{"time": k.time, "pose": {j: list(v) for j, v in k.pose.items()}, **({} if k.root is None else {"root": list(k.root)})} for k in c.keys]
                c.keys = [type(c.keys[0])(k["time"], {j: tuple(v) for j, v in k["pose"].items()}, tuple(k["root"]) if "root" in k else None)
                          for k in _per_joint(lim, keys)]  # fmt: skip
        c.blend = "curves"
        self._invalidate()

    # -- skeleton ---------------------------------------------------------------------------------------------------
    def _skeleton_of(self, name: str, anatomy: bool = True):
        from .. import skeleton as S

        for c in self.scene.characters:
            if c.name == name:
                from ..solvers.character import load_character

                try:
                    ch = load_character(c)
                except Exception as e:  # noqa: BLE001 - a package that can't be read: say why
                    raise _err(f"{name}: cannot read its character package: {e}") from None
                return S.from_character(ch, with_anatomy=anatomy)
        nodes = (self.scene.graph or {}).get("nodes") or {}
        if name in nodes and nodes[name].get("type") in ("rig", "rig_pose"):
            from . import spec as SP

            rig_node = name
            if nodes[name]["type"] == "rig_pose":
                rig_node = self._rig_nodes(name)[0]  # ty: ignore[missing-attribute]
            return S.from_rig_spec(SP.parse(nodes[rig_node]["params"]["rig"]), name=rig_node)
        raise _err(f"no character or rig named {name!r}")

    def skel_info(self, name: str) -> dict:
        """The one skeleton schema of a character or a rig: joints (parent, side, DOFs with limits), what rides them
        (bones, muscles, ligaments, organs: counts per kind), constraints and the animation channels it takes."""
        sk = self._skeleton_of(name)
        kinds: dict[str, int] = {}
        for a in sk.attachments:
            kinds[a.kind] = kinds.get(a.kind, 0) + 1
        joints = [{"name": j.name, "parent": sk.joints[j.parent].name if j.parent >= 0 else None, "side": j.side,
                   "dofs": [{"name": d.name, "kind": d.kind, "min": d.min, "max": d.max, "rest": d.rest}
                            for d in j.dofs]} for j in sk.joints]  # fmt: skip
        return {"name": name, "source": sk.source, "joints": joints, "attachments": kinds,
                "constraints": [{"name": c.name, "kind": c.kind, "joints": c.joints} for c in sk.constraints],
                "channels": self._owner_channels(name, sk)}  # fmt: skip

    def _owner_channels(self, name: str, sk) -> list[str]:
        """The channel paths the anim_* commands take for this owner: a character's joints on XYZ Euler
        (``<joint>.rx|ry|rz``), its root and muscles; a rig's joints under each Rig Pose node that drives it."""
        if any(c.name == name for c in self.scene.characters):
            out = [f"{name}/{j.name}.{c}" for j in sk.joints if j.dofs for c in ("rx", "ry", "rz")]
            out += [f"{name}/root.{c}" for c in ("x", "y", "z", "yaw")]
            out += [f"{name}/{a.name}" for a in sk.attachments if a.kind == "muscle"]
            return out
        from . import spec as SP

        nodes = (self.scene.graph or {}).get("nodes") or {}
        rig, pose = self._rig_nodes(name)  # ty: ignore[missing-attribute]
        if nodes[name]["type"] == "rig_pose":
            pose = name
        if pose is None:
            return []
        ids = [str(j.get("id")) for j in SP.parse(nodes[rig]["params"]["rig"]).get("joints", [])]
        return [f"{pose}/{i}" for i in ids]

    def skel_export(self, name: str, path: str) -> dict:
        """Write the skeleton schema of a character or rig (joints, limits, bones, muscles, organs) as JSON."""
        from pathlib import Path

        from ..scene.scene import atomic_write_text

        sk = self._skeleton_of(name)
        p = Path(path)
        if p.suffix.lower() != ".json":
            raise _err("skel_export writes a .json file")
        atomic_write_text(p, json.dumps(sk.to_dict()))
        return {"name": name, "path": str(p), "joints": len(sk), "attachments": len(sk.attachments)}


def _plain(v):
    import numpy as np

    if isinstance(v, np.ndarray):
        return [float(x) for x in v]
    return float(v)


def _plain_key(k):
    return dict(k) if isinstance(k, dict) else list(k)
