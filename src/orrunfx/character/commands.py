# SPDX-License-Identifier: GPL-3.0-or-later
"""Character commands of the command API (MCP groups ``char_body``, ``char_look`` and ``char_model``).

Every command of splatchar's own API (``splatchar.commands.COMMANDS``: build bodies, fit them, check
anatomy, paint, field modeling, ...) becomes an Engine command named ``char_<name>`` with the same
arguments and documentation, so an agent drives the body, its look, cloth and the rest of the
simulation through one MCP connection. They work on character package files, not on the scene, so
they are not part of undo. ``char_skin`` reads a character's simulated skin out of the running scene.

To put a character in the scene: make or pick a package (e.g. ``char_create_mhr_character``), then
``create_object("character", name, params={"package": ..., "keys": [...]})``, ``build`` and ``step``.
"""

from __future__ import annotations

import functools
import inspect
import itertools
from typing import Any

import numpy as np

from . import available

# splatchar raises these for mistakes an agent can fix; the message goes back to it
AGENT_ERRORS = (ValueError, KeyError, TypeError, FileNotFoundError, NotImplementedError)
GROUP_OF_MODULE = {"appearance": "char_look", "paint": "char_look", "model": "char_model"}
SCENE_COMMANDS = ("char_skin", "char_rig_pose", "char_rig_key", "char_rig_keys", "char_rig_move_key", "char_rig_delete_key",
                  "char_rig_copy_key", "char_rig_move_keys", "char_rig_scale_keys", "char_rig_delete_keys", "char_rig_poses", "char_rig_save_pose", "char_rig_apply_pose", "char_rig_delete_pose",
                  "char_rig_muscles", "char_rig_muscle_key", "char_rig_muscle_keys", "char_rig_muscle_delete_key",
                  "char_rig_activation", "char_rig_bvh_limbs", "char_rig_import_bvh")


def _splat_commands() -> dict:
    if not available():
        return {}
    from splatchar.commands import COMMANDS

    return dict(COMMANDS)


def _group(fn) -> str:
    parts = fn.__module__.split(".")
    return GROUP_OF_MODULE.get(parts[1] if len(parts) > 2 else "", "char_body")


def _method(name: str, fn):
    """An Engine method that runs splatchar command ``fn`` (same signature, documentation and type hints)."""

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        from ..core.commands import CommandError

        try:
            return fn(*args, **kwargs)
        except ImportError as e:
            raise CommandError(
                f"char_{name} needs a tool this install does not have ({e.name or e}); the character look "
                "tools that use torch and gsplat run on the GPU pods or in the character tools component"
            ) from None
        except AGENT_ERRORS as e:
            raise CommandError(f"{type(e).__name__}: {e}") from None
        except OSError as e:  # a folder that cannot be written, a file that cannot be read
            raise CommandError(f"char_{name}: {e}") from None
        except Exception as e:
            if type(e).__module__.startswith("pxr"):  # USD could not open or read the file it was given
                raise CommandError(f"char_{name}: USD could not read it: {str(e).strip()[:300]}") from None
            raise

    sig = inspect.signature(fn)
    self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    run.__signature__ = sig.replace(parameters=[self_param, *sig.parameters.values()])
    run.__name__ = run.__qualname__ = f"char_{name}"
    return run


_SPLAT = _splat_commands()
from ..anim import keys as _K
from .creator_commands import CREATE_COMMANDS  # noqa: E402 - the Create area's commands (grown characters)

CHAR_GROUPS: dict[str, tuple[str, ...]] = {"char_body": SCENE_COMMANDS + CREATE_COMMANDS, "char_look": (), "char_model": ()}
for _name, _fn in _SPLAT.items():
    _g = _group(_fn)
    CHAR_GROUPS[_g] = (*CHAR_GROUPS[_g], f"char_{_name}")
CHAR_COMMANDS: tuple[str, ...] = tuple(n for names in CHAR_GROUPS.values() for n in names)


class CharacterCommands:
    """Mixed into the Engine: the char_* commands."""

    def char_skin(self, name: str, points: bool = False) -> dict[str, Any]:
        """The simulated skin of character ``name`` in the built scene, at the current frame: particle
        count, bounds and how far it slid; ``points`` true adds every skin mesh point [[x, y, z], ...] in metres."""
        from ..core.commands import CommandError

        sim = getattr(self, "sim", None)
        if sim is None or "character" not in sim.solvers:
            raise CommandError("build a scene with a character first (create_object kind character, then build)")
        solver = sim.solvers["character"]
        try:
            pts = solver.skin_mesh(name)[0]
        except KeyError:
            raise CommandError(f"no character named {name!r} in the built scene") from None
        st = solver.stats()["characters"][name]
        out = {"name": name, "frame": st["frame"], "time": st["frame"] / solver.fps, "points": len(pts), "particles": st["particles"],
               "bounds": [pts.min(0).tolist(), pts.max(0).tolist()], "max_slide_m": st["max_slide_m"],
               "triangles": st["triangles"], "surfels": st["surfels"]}  # fmt: skip
        if points:
            out["points"] = pts.round(6).tolist()
        return out

    # ------------------------------------------------------------------ control rig (A6)
    def _rig_character(self, name: str):
        from ..core.commands import CommandError

        obj = self.get_object(name)
        if obj.get("kind") != "character":
            raise CommandError(f"{name!r} is not a character")
        return obj

    def char_rig_pose(self, name: str, time: float = 0.0) -> dict[str, Any]:
        """The pose character ``name`` holds at ``time`` (s), exactly as it plays: the keys blended smoothly,
        held before the first key and after the last (none: rest). Answers it per joint degree of freedom
        ({joint: {dof: degrees}}), as the keys' XYZ Euler, and whether a key sits exactly at ``time``."""
        from splatchar.rig import control

        from ..solvers.character import pose_at

        obj = self._rig_character(name)
        c = self._find(name)
        lim = _rig_limits(obj["package"])
        euler = {j: [float(x) for x in v] for j, v in pose_at(c, float(time), lim).items()}
        q = control.dofs_of(lim, euler)
        keyed = any(abs(k.time - float(time)) < 1e-6 for k in c.keys)
        return {"name": name, "time": float(time), "keyed": keyed, "pose": lim.as_pose(q), "euler": euler}

    def char_rig_key(self, name: str, time: float, pose: dict) -> dict[str, Any]:
        """Key character ``name`` at ``time`` (s) with ``pose`` ({joint: {dof: degrees}}, as char_rig_ik answers):
        it replaces a key already at that time. The pose is first brought inside the body's anatomical limits.
        One undo step."""
        from ..core.commands import CommandError

        obj = self._rig_character(name)
        lim = _rig_limits(obj["package"])
        try:
            q = lim.vector(pose)
        except (KeyError, TypeError, ValueError) as e:
            raise CommandError(f"pose: {e}") from None
        if not lim.allowed(q):
            q = lim.project(q).reshape(-1)
        euler = _key_pose(lim, q, self._find(name).blend == "channels")
        there = next((k for k in obj.get("keys", []) if abs(k["time"] - float(time)) <= KEY_SNAP), None)
        root = self._rig_root_at(name, time, there)
        keys = [k for k in obj.get("keys", []) if abs(k["time"] - float(time)) > KEY_SNAP]
        keys = sorted([*keys, {"time": float(time), "pose": euler, **root}], key=lambda k: k["time"])
        self.set_param(name, "keys", keys)
        return {"name": name, "time": float(time), "keys": len(keys), "pose": lim.as_pose(q)}


    # ------------------------------------------------------------------ motion capture (A8)
    def char_rig_motion_limbs(self, name: str, path: str, unit: float | str = "auto", up: str = "auto",
                              prim: str = "") -> dict[str, Any]:  # fmt: skip
        """Read the motion file at ``path`` (BVH, or USD skeletal animation: a UsdSkel Skeleton with its
        SkelAnimation; ``prim`` picks the skeleton, default the file's first animated one) and answer its limbs
        (``source``) and character ``name``'s (``target``), each with its joints, the character's ``tails`` (they
        swing after the body), and the automatic ``mapping`` that char_rig_import_motion uses unless told
        otherwise: {target limb: [source limb, gait phase 0..1]} (legs to legs and arms to arms by side; extra leg
        pairs follow a source pair a quarter or half a step later; extra arm pairs, such as wings, "follow").
        Also the clip's frames, fps, seconds, the ``unit`` (metres per file unit) and ``up`` axis settled on, and
        for USD the ``skeletons`` in the file and the ``skeleton`` read."""
        from ..core.commands import CommandError
        from .motion_import import motion_limbs

        lim = _rig_limits(self._rig_character(name)["package"])
        try:
            return {"name": name, "path": str(path), **motion_limbs(lim, path, unit, up, prim=str(prim or ""))}
        except (ValueError, FileNotFoundError, OSError, KeyError, IndexError, TypeError) as e:
            raise CommandError(f"{type(e).__name__}: {e}") from None

    def char_rig_import_motion(self, name: str, path: str, start: float = 0.0, mapping: dict | None = None,
                               unit: float | str = "auto", up: str = "auto", every: int = 1, place: bool = True,
                               replace: bool = True, prim: str = "", follow: float = 0.5) -> dict[str, Any]:  # fmt: skip
        """Put the motion in the BVH, FBX, glTF or USD file at ``path`` (USD: the animated skeleton ``prim``, default the
        first) onto character ``name`` as pose keys from ``start`` (s): retargeted limb by limb onto the
        character's own skeleton (any body plan: a human walk drives a quadruped's four legs), planted feet kept
        planted, every pose inside the body's anatomical limits. One key every ``every`` scene frames, each with
        the body's ``root`` (where it has walked to and its heading). ``mapping`` overrides the automatic limb
        mapping (see char_rig_motion_limbs): {target limb: [source limb, phase]}, a limb mapped to null stays as
        the rig leaves it, an arm mapped to "follow" swings after the body. ``follow`` 0..1: how loosely tails
        and "follow" limbs swing after the body (follow-through; 0 = they ride along stiffly, 1 = loose and heavy).
        ``place``: start where the character stands, facing its way (false: the file's own place and heading).
        ``replace``: keys already inside the clip's span go (false: refuse if any is there). ``unit`` metres per
        file unit and ``up`` axis ("auto": the USD stage's own, else guessed). One undo step. Answers the keys
        made, foot slide per planted limb (mm), each swung chain's largest tip swing (m), limit violations and
        timings."""
        from ..core.commands import CommandError
        from .motion_import import motion_keys

        obj = self._rig_character(name)
        c = self._find(name)
        if float(start) < 0 or not np.isfinite(float(start)):
            raise CommandError("start: seconds, 0 or more")
        if not 0.0 <= float(follow) <= 1.0:
            raise CommandError(f"follow: 0 (stiff) to 1 (loose), got {follow}")
        lim = _rig_limits(obj["package"])
        fps = float(self.scene.settings.fps)
        try:
            out = motion_keys(lim, obj["package"], path, fps, unit=unit, up=up, mapping=mapping, start=float(start),
                              every=int(every), place=bool(place), whole=c.blend == "channels", prim=str(prim or ""),
                              follow=float(follow))  # fmt: skip
        except (ValueError, FileNotFoundError, OSError, KeyError, IndexError, TypeError) as e:
            raise CommandError(f"{type(e).__name__}: {e}") from None
        new = out["keys"]
        if not new:
            raise CommandError("the file has no frames")
        a, b = new[0]["time"] - KEY_SNAP, new[-1]["time"] + KEY_SNAP
        keys = list(obj.get("keys", []))
        inside = [k for k in keys if a <= k["time"] <= b]
        if inside and not replace:
            raise CommandError(f"{len(inside)} keys already sit between {new[0]['time']:g} and {new[-1]['time']:g} s; "
                               "pass replace true or another start")  # fmt: skip
        kept = [k for k in keys if not (a <= k["time"] <= b)]
        blend = None
        if c.blend == "euler":  # an older shot: its other keys would play differently in the limits blend
            if kept:
                raise CommandError(f"{name!r} blends Euler angles (an older shot): set its blend to 'limits' first")
            blend = "limits"  # nothing else to change: imported motion plays inside the limits
        n = self._rig_keys_edit(name, [*kept, *[dict(k) for k in new]], blend=blend)
        # here, on the worker: the Dope Sheet's room per key and the solver's pose per key are then ready
        _warm_key_reach(lim, [k["pose"] for k in new])
        return {"name": name, "start": float(start), "end": new[-1]["time"], "keys": n, "imported": len(new),
                **{k: v for k, v in out["info"].items() if k != "keys"}}  # fmt: skip


    def char_rig_bvh_limbs(self, name: str, path: str, unit: float | str = "auto", up: str = "auto") -> dict[str, Any]:
        """char_rig_motion_limbs (the A8 part 2 name; BVH or USD)."""
        return self.char_rig_motion_limbs(name, path, unit=unit, up=up)

    def char_rig_import_bvh(self, name: str, path: str, start: float = 0.0, mapping: dict | None = None,
                            unit: float | str = "auto", up: str = "auto", every: int = 1, place: bool = True,
                            replace: bool = True) -> dict[str, Any]:  # fmt: skip
        """char_rig_import_motion without follow-through (the A8 part 2 command, as it was)."""
        return self.char_rig_import_motion(name, path, start=start, mapping=mapping, unit=unit, up=up, every=every,
                                           place=place, replace=replace, follow=0.0)  # fmt: skip

    # ------------------------------------------------------------------ animating (A7)
    def char_rig_keys(self, name: str) -> dict[str, Any]:
        """Character ``name``'s pose keys for a Dope Sheet: per key its time (s), the joints it turns and the
        room left at its tightest joint (0 = at a limit, 1 = plenty), with that joint's name and cause in plain
        words; and ``joints``, every joint any key turns, in skeleton order."""
        from splatchar.rig import control

        obj = self._rig_character(name)
        c = self._find(name)
        lim = _rig_limits(obj["package"])
        rest = {j: v["margin"] for j, v in control.reach(lim, np.zeros(lim.D)).items()}
        out, turned = [], set()
        ordered = sorted(obj.get("keys", []), key=lambda k: k["time"])
        for k in ordered:
            turned |= {j for j, v in k["pose"].items() if any(abs(float(x)) > 1e-6 for x in v)}
        channels = c.blend == "channels"
        for k in ordered:
            # per-joint keys: a key holds every joint it names (a joint keyed back to rest too)
            pose = {j: v for j, v in k["pose"].items() if (j in turned if channels else any(abs(float(x)) > 1e-6 for x in v))}
            r = _key_reach(lim, k["pose"])
            # room the pose used up beyond rest (a knee resting at its range end is fine there)
            room = {j: (1.0 if v["margin"] >= rest.get(j, 0.0) - 0.02 else v["margin"]) for j, v in r.items()}
            tight = min(room, key=room.get) if room else None
            tight = tight if tight and room[tight] < 1.0 else None
            out.append({"time": float(k["time"]), "joints": sorted(pose), "room": round(room[tight], 4) if tight else 1.0,
                        "tightest": tight, "why": r[tight]["why"] if tight else "",
                        "joint_room": {j: round(room.get(j, 1.0), 4) for j in pose}})  # fmt: skip
        order = [j for j in lim.sk.joints if j in turned]
        limbs = [{"name": n, "joints": [j for j in js if j in turned]} for n, js in rig_limbs(lim)]
        return {"name": name, "keys": out, "joints": order, "limbs": [g for g in limbs if g["joints"]],
                "blend": c.blend, "muscles": {m: [list(x) for x in v] for m, v in c.muscles.items()},
                "activation": c.activation}

    def _rig_keys_edit(self, name: str, keys: list[dict], blend: str | None = None) -> int:
        """Set the keys (and the blend, in the same undo step)."""
        from ..scene.scene import character_from_dict

        keys = sorted(keys, key=lambda k: k["time"])
        if blend is None:
            self.set_param(name, "keys", keys)
            return len(keys)
        from ..core.commands import CommandError

        obj = self._find(name)
        try:
            fresh = character_from_dict({"name": name, "package": obj.package, "keys": keys, "blend": blend})
        except (TypeError, KeyError, ValueError) as e:
            raise CommandError(f"keys: {e}") from None
        self._checkpoint(f"set {name}.keys (per joint)")
        obj.keys, obj.blend = fresh.keys, fresh.blend
        self._invalidate()
        return len(keys)

    def _rig_root_at(self, name: str, time: float, replaced: dict | None = None) -> dict:
        """``{"root": ...}`` for a key made at ``time`` by a pose edit, so pose edits never bend the walk's root
        track: the root of the key it replaces, else where the track has the body then; ``{}`` without a track."""
        if replaced is not None and replaced.get("root") is not None:
            return {"root": list(replaced["root"])}
        from ..solvers.character import root_at

        from .motion import without_layers

        root = root_at(without_layers(self._find(name)), float(time))
        return {} if root is None else {"root": [round(float(x), 6) for x in root]}

    def _rig_key_at(self, name: str, time: float) -> tuple[list[dict], dict]:
        from ..core.commands import CommandError

        keys = list(self._rig_character(name).get("keys", []))
        hit = [k for k in keys if abs(k["time"] - float(time)) < KEY_SNAP]
        if not hit:
            raise CommandError(f"{name!r} has no key at {float(time):g} s; keys: {[k['time'] for k in keys]}")
        return keys, min(hit, key=lambda k: abs(k["time"] - float(time)))

    def char_rig_move_key(self, name: str, time: float, to: float, joints: list[str] | None = None) -> dict[str, Any]:
        """Move character ``name``'s key at ``time`` (s) to ``to`` (s), replacing a key already there. ``joints``
        moves only those joints' part of the key (a limb retimed on its own; per-joint keys, blend "channels"),
        merged into a key already at ``to``. One undo step."""
        from ..core.commands import CommandError

        if float(to) < 0:
            raise CommandError("to: a key cannot go before 0 s")
        if joints is not None:
            return self._rig_joint_edit(name, [time], joints, lambda t: float(to))
        keys, key = self._rig_key_at(name, time)
        keys = [k for k in keys if k is not key and abs(k["time"] - float(to)) > KEY_SNAP]
        n = self._rig_keys_edit(name, [*keys, {**key, "time": float(to)}])
        return {"name": name, "time": float(to), "keys": n}

    def char_rig_copy_key(self, name: str, time: float, to: float, mirror: bool = False,
                          joints: list[str] | None = None) -> dict[str, Any]:
        """Copy character ``name``'s key at ``time`` (s) to ``to`` (s), replacing a key already there; ``mirror``
        pastes it mirrored (left and right swapped, a lean or twist of the spine turned the other way), kept
        inside the body's limits. ``joints`` copies only those joints' part (blend "channels"). One undo step."""
        from splatchar.rig import control

        from ..core.commands import CommandError

        if float(to) < 0:
            raise CommandError("to: a key cannot go before 0 s")
        if joints is not None:
            if mirror:
                raise CommandError("mirror pastes whole keys: leave joints out")
            return self._rig_joint_edit(name, [time], joints, lambda t: float(to), copy=True)
        keys, key = self._rig_key_at(name, time)
        pose = dict(key["pose"])
        if mirror:
            lim = _rig_limits(self._rig_character(name)["package"])
            q = control.mirror(lim, control.dofs_of(lim, pose))
            if not lim.allowed(q):
                q = lim.project(q).reshape(-1)
            channels = self._find(name).blend == "channels"
            pose = _key_pose(lim, q, channels)
            if channels:  # per-joint keys: the mirror images of the joints the key named, no others
                names = set(lim.sk.joints)
                keep = {o if (o := control.other_side(j)) in names else j for j in key["pose"]}
                pose = {j: v for j, v in pose.items() if j in keep}
        root = self._rig_root_at(name, to, next((k for k in keys if abs(k["time"] - float(to)) <= KEY_SNAP), None))
        keys = [k for k in keys if abs(k["time"] - float(to)) > KEY_SNAP]
        n = self._rig_keys_edit(name, [*keys, {"time": float(to), "pose": pose, **root}])
        return {"name": name, "time": float(to), "keys": n}

    def _rig_retime(self, name: str, times: list[float], when, snap: float = 0.0) -> dict[str, Any]:
        """Move the keys at ``times`` to ``when(t)``; refuses keys that land before 0 s or on top of each other.
        A key that lands on an unmoved key replaces it (as moving one key does)."""
        from ..core.commands import CommandError

        keys = list(self._rig_character(name).get("keys", []))
        picked, rest = [], []
        for k in keys:
            (picked if any(abs(k["time"] - float(t)) < KEY_SNAP for t in times) else rest).append(k)
        if len(picked) != len({round(float(t) / KEY_SNAP) for t in times}) or not picked:
            have = [k["time"] for k in keys]
            raise CommandError(f"times: every time must be one of {name!r}'s keys; keys: {have}")
        moved = [{**k, "time": float(when(float(k["time"])))} for k in picked]
        if snap > 0:  # whole frames
            moved = [{**k, "time": round(k["time"] / snap) * snap} for k in moved]
        if not all(np.isfinite(k["time"]) for k in moved):
            raise CommandError("the keys' new times must be numbers")
        if any(k["time"] < -KEY_SNAP for k in moved):
            raise CommandError("a key cannot go before 0 s")
        new = sorted(k["time"] for k in moved)
        if any(b - a < KEY_SNAP for a, b in itertools.pairwise(new)):
            raise CommandError("two keys would land on the same frame; move or scale less")
        moved = [{**k, "time": max(0.0, k["time"])} for k in moved]
        rest = [k for k in rest if all(abs(k["time"] - m["time"]) > KEY_SNAP for m in moved)]
        n = self._rig_keys_edit(name, [*rest, *moved])
        return {"name": name, "times": [k["time"] for k in sorted(moved, key=lambda k: k["time"])], "keys": n}

    def char_rig_move_keys(self, name: str, times: list[float], by: float,
                           joints: list[str] | None = None) -> dict[str, Any]:
        """Move character ``name``'s keys at ``times`` (s) together by ``by`` seconds (negative: earlier); a key
        they land on is replaced. ``joints``: only those joints' part of the keys (blend "channels"). One undo step."""
        from ..core.commands import CommandError

        if not np.isfinite(float(by)):
            raise CommandError("by: a number of seconds")
        if joints is not None:
            return self._rig_joint_edit(name, list(times), joints, lambda t: t + float(by))
        return self._rig_retime(name, list(times), lambda t: t + float(by))

    def char_rig_scale_keys(self, name: str, times: list[float], factor: float, pivot: float = 0.0,
                            fps: float = 0.0, joints: list[str] | None = None) -> dict[str, Any]:
        """Stretch (``factor`` > 1) or squeeze (< 1) the timing of character ``name``'s keys at ``times`` (s) around
        ``pivot`` (s; a key there stays put): each key goes to pivot + factor * (time - pivot), rounded to a
        whole frame when ``fps`` is given. A key they land on is replaced. One undo step."""
        from ..core.commands import CommandError

        f = float(factor)
        if not (np.isfinite(f) and f > 0):
            raise CommandError("factor: a number above 0 (2 = twice as slow, 0.5 = twice as fast)")
        if not (np.isfinite(float(pivot)) and np.isfinite(float(fps)) and float(fps) >= 0):
            raise CommandError("pivot and fps: numbers (fps 0: no rounding to frames)")
        if joints is not None:
            return self._rig_joint_edit(name, list(times), joints, lambda t: float(pivot) + f * (t - float(pivot)),
                                        snap=1.0 / float(fps) if float(fps) > 0 else 0.0)
        return self._rig_retime(name, list(times), lambda t: float(pivot) + f * (t - float(pivot)),
                                1.0 / float(fps) if float(fps) > 0 else 0.0)

    def char_rig_delete_key(self, name: str, time: float, joints: list[str] | None = None) -> dict[str, Any]:
        """Delete character ``name``'s key at ``time`` (s); ``joints``: only those joints' part of it (blend
        "channels"). One undo step."""
        if joints is not None:
            return self._rig_joint_edit(name, [time], joints, None)
        keys, key = self._rig_key_at(name, time)
        n = self._rig_keys_edit(name, [k for k in keys if k is not key])
        return {"name": name, "time": float(time), "keys": n}

    def char_rig_delete_keys(self, name: str, times: list[float], joints: list[str] | None = None) -> dict[str, Any]:
        """Delete character ``name``'s keys at ``times`` (s), all in one undo step; ``joints``: only those joints'
        part of them (blend "channels")."""
        from ..core.commands import CommandError

        if joints is not None:
            return self._rig_joint_edit(name, list(times), joints, None)

        keys = list(self._rig_character(name).get("keys", []))
        gone = [k for k in keys if any(abs(k["time"] - float(t)) < KEY_SNAP for t in times)]
        if not gone or len(gone) != len({round(float(t) / KEY_SNAP) for t in times}):
            raise CommandError(f"times: every time must be one of {name!r}'s keys; keys: {[k['time'] for k in keys]}")
        n = self._rig_keys_edit(name, [k for k in keys if k not in gone])
        return {"name": name, "keys": n}

    def _rig_joint_edit(self, name: str, times: list[float], joints: list[str], when, copy: bool = False,
                        snap: float = 0.0) -> dict[str, Any]:
        """Per-joint key edit (blend "channels"): the ``joints`` part of the keys at ``times`` goes to ``when(t)``
        (None: deleted), merged into a key already there (its values for those joints replaced); the rest of
        each key stays. ``copy`` leaves the originals. One undo step."""
        from ..core.commands import CommandError

        blend = self._find(name).blend
        if blend == "euler":
            raise CommandError(f"{name!r} blends Euler angles (an older shot): set its blend to 'limits' first")
        js = {str(j) for j in joints}
        if not js:
            raise CommandError("joints: name at least one joint")
        keys = [dict(k, pose=dict(k["pose"])) for k in self._rig_character(name).get("keys", [])]
        if blend == "limits":  # whole-pose keys become per-joint keys with the same playback: each names every joint
            keys = _per_joint(_rig_limits(self._find(name).package), keys)
        picked = [k for k in keys if any(abs(k["time"] - float(t)) < KEY_SNAP for t in times)]
        if not picked or len(picked) != len({round(float(t) / KEY_SNAP) for t in times}):
            raise CommandError(f"times: every time must be one of {name!r}'s keys; keys: {[k['time'] for k in keys]}")
        pieces = []
        for k in picked:
            part = {j: v for j, v in k["pose"].items() if j in js}
            if part:
                pieces.append((k["time"], part))
            if not copy:
                k["pose"] = {j: v for j, v in k["pose"].items() if j not in js}
        if not pieces:
            raise CommandError(f"no key at those times names {sorted(js)}")
        keys = [k for k in keys if k["pose"] or k.get("root") is not None]  # an emptied key keeps the walk's root
        landed = []
        if when is not None:
            for t, part in pieces:
                to = float(when(float(t)))
                if snap > 0:
                    to = round(to / snap) * snap
                if not np.isfinite(to) or to < -KEY_SNAP:
                    raise CommandError("a key cannot go before 0 s")
                to = max(0.0, to)
                if any(abs(to - x) < KEY_SNAP for x in landed):
                    raise CommandError("two keys would land on the same frame; move or scale less")
                landed.append(to)
            for (_t, part), to in zip(pieces, landed, strict=True):
                there = next((k for k in keys if abs(k["time"] - to) < KEY_SNAP), None)
                if there is None:
                    keys.append({"time": to, "pose": dict(part), **self._rig_root_at(name, to)})
                else:
                    there["pose"] = {**{j: v for j, v in there["pose"].items() if j not in js}, **part}
        if blend == "limits":
            n = self._rig_keys_edit(name, keys, blend="channels")
        else:
            n = self._rig_keys_edit(name, keys)
        return {"name": name, "times": sorted(landed), "keys": n, "blend": "channels"}

    # muscle channels (A7): hand-keyed activations, and the effort the motion asks for (A3)
    def char_rig_muscles(self, name: str, joint: str | None = None) -> dict[str, Any]:
        """Character ``name``'s muscles (``joint``: only those that cross or hold on to it), its keyed muscle
        channels ({muscle: [[time s, activation, interpolation], ...]}) and where activation comes from
        ("keys" or "motion")."""
        from ..solvers.character import load_character

        c = self._find(name)
        self._rig_character(name)
        ch = load_character(c)
        out = []
        for m in ch.muscles:
            if joint is None or joint in (m.origin_joint, m.insertion_joint, *(v[0] for v in m.via)):
                out.append(m.name)
        return {"name": name, "muscles": out, "keyed": {m: [_K.copy(k) for k in v] for m, v in c.muscles.items()},
                "activation": c.activation}

    def _muscle_channel(self, name: str, muscle: str) -> list:
        from ..core.commands import CommandError
        from ..solvers.character import load_character

        c = self._find(name)
        self._rig_character(name)
        if muscle not in {m.name for m in load_character(c).muscles}:
            raise CommandError(f"{name!r} has no muscle {muscle!r}; char_rig_muscles lists them")
        return [_K.copy(k) for k in c.muscles.get(muscle, [])]

    def _set_muscles(self, name: str, muscle: str, keys: list) -> None:
        chans = {m: [_K.copy(k) for k in v] for m, v in self._find(name).muscles.items()}
        if keys:
            chans[muscle] = keys
        else:
            chans.pop(muscle, None)
        self.set_param(name, "muscles", chans)

    def char_rig_muscle_key(self, name: str, muscle: str, time: float, value: float,
                            interpolation: str = "smooth") -> dict[str, Any]:
        """Key muscle ``muscle`` of character ``name`` at ``time`` (s) to activation ``value`` (0 relaxed .. 1
        fully on; a clench by hand), replacing a key there. With activation "motion" the keyed value holds and
        the other muscles make up the difference. One undo step."""
        from ..core import animation as A
        from ..core.commands import CommandError

        v = float(value)
        if not (np.isfinite(v) and 0.0 <= v <= 1.0) or float(time) < 0:
            raise CommandError("value: an activation from 0 to 1; time: 0 s or later")
        keys = [k for k in self._muscle_channel(name, muscle) if abs(k[0] - float(time)) > KEY_SNAP]
        try:
            keys = A.check_keys([*keys, [float(time), v, interpolation]])
        except A.AnimationError as e:
            raise CommandError(str(e)) from None
        self._set_muscles(name, muscle, keys)
        return {"name": name, "muscle": muscle, "keys": len(keys)}

    def char_rig_muscle_keys(self, name: str, muscle: str, keys: list) -> dict[str, Any]:
        """Replace muscle ``muscle``'s whole channel with ``keys`` ([[time s, activation 0..1, interpolation]];
        empty: the channel goes). One undo step."""
        from ..core import animation as A
        from ..core.commands import CommandError

        self._muscle_channel(name, muscle)
        try:
            keys = A.check_keys([_K.make(float(_K.frame(k)), float(_K.value(k)), _K.interp(k), **_K.extras(k)) for k in keys])
        except (A.AnimationError, TypeError, IndexError, ValueError) as e:
            raise CommandError(f"keys: {e}") from None
        if any(not 0.0 <= k[1] <= 1.0 or k[0] < 0 for k in keys):
            raise CommandError("keys: activations from 0 to 1, times 0 s or later")
        self._set_muscles(name, muscle, keys)
        return {"name": name, "muscle": muscle, "keys": len(keys)}

    def char_rig_muscle_delete_key(self, name: str, muscle: str, time: float) -> dict[str, Any]:
        """Delete muscle ``muscle``'s key at ``time`` (s). One undo step."""
        from ..core.commands import CommandError

        keys = self._muscle_channel(name, muscle)
        left = [k for k in keys if abs(k[0] - float(time)) > KEY_SNAP]
        if len(left) == len(keys):
            raise CommandError(f"{muscle!r} has no key at {float(time):g} s; keys: {[k[0] for k in keys]}")
        self._set_muscles(name, muscle, left)
        return {"name": name, "muscle": muscle, "keys": len(left)}

    def char_rig_activation(self, name: str, start: int = 0, end: int = 48,
                            muscles: list[str] | None = None) -> dict[str, Any]:
        """Activation of character ``name``'s muscles per frame from ``start`` to ``end`` (as it plays: keyed
        channels, plus the motion's effort with activation "motion"): ``{"frames": [...], "values": {muscle:
        [...]}}``; ``muscles`` picks which (default: the keyed ones, or with "motion" the 12 that work hardest)."""
        from ..core.commands import CommandError
        from ..solvers.character import activation_at

        a, b = int(start), int(end)
        if b < a or b - a > 100_000:
            raise CommandError("start..end: up to 100000 frames, end not before start")
        c = self._find(name)
        self._rig_character(name)
        fps = float(self.scene.settings.fps)
        rows = [activation_at(c, f / fps, fps) for f in range(a, b + 1)]
        if muscles is None:
            if c.activation == "motion":
                peak: dict[str, float] = {}
                for r in rows:
                    for m, v in r.items():
                        peak[m] = max(peak.get(m, 0.0), v)
                muscles = [*c.muscles, *[m for m in sorted(peak, key=peak.get, reverse=True) if m not in c.muscles][:12]]
            else:
                muscles = list(c.muscles)
        values = {m: [round(float(r.get(m, 0.0)), 5) for r in rows] for m in muscles}
        return {"name": name, "fps": fps, "frames": list(range(a, b + 1)), "values": values,
                "activation": c.activation}

    # pose library: poses kept beside the character package (poses.json), so every shot with that body has them
    def char_rig_poses(self, name: str) -> dict[str, Any]:
        """The pose library of character ``name``'s body: the names of the poses saved for it."""
        obj = self._rig_character(name)
        return {"name": name, "poses": sorted(_read_library(obj["package"]))}

    def char_rig_save_pose(self, name: str, pose_name: str, time: float = 0.0, pose: dict | None = None) -> dict[str, Any]:
        """Save the pose character ``name`` holds at ``time`` (s) in its body's pose library as ``pose_name``
        (replaces a pose of that name); ``pose`` ({joint: {dof: degrees}}, as char_rig_ik answers) saves that
        pose instead. The library is a file beside the package, so every shot with that body has it; not undo."""
        from splatchar.rig import control

        from ..core.commands import CommandError

        label = str(pose_name).strip()
        if not label or len(label) > 64:
            raise CommandError("pose_name: give a name of 1 to 64 characters")
        obj = self._rig_character(name)
        if pose is not None:
            lim = _rig_limits(obj["package"])
            try:
                q = lim.vector(pose)
            except (KeyError, TypeError, ValueError) as e:
                raise CommandError(f"pose: {e}") from None
            euler = control.euler_of(lim, q if lim.allowed(q) else lim.project(q).reshape(-1))
        else:
            euler = self.char_rig_pose(name, time)["euler"]
        lib = _read_library(obj["package"], strict=True)
        lib[label] = {j: [round(float(x), 7) for x in v] for j, v in euler.items() if any(abs(float(x)) > 1e-6 for x in v)}
        _write_library(obj["package"], lib)
        return {"name": name, "pose_name": label, "joints": len(lib[label]), "poses": sorted(lib)}

    def char_rig_apply_pose(self, name: str, pose_name: str, time: float, amount: float = 1.0,
                            source: str | None = None) -> dict[str, Any]:
        """Key character ``name`` at ``time`` (s) with pose ``pose_name`` from its body's pose library (inside the
        body's limits, as char_rig_key). ``amount`` (0 to 1) blends from the pose ``name`` holds at ``time``
        toward the library pose (1: the pose itself). ``source``: another character whose body's library to
        read (a pose made on one body, put on another: joints of the same name take its angles, the rest keep
        theirs, and the result is kept inside this body's limits). One undo step."""
        from splatchar.rig import control

        from ..core.commands import CommandError

        obj = self._rig_character(name)
        a = float(amount)
        if not (0.0 <= a <= 1.0):
            raise CommandError("amount: from 0 (keep the current pose) to 1 (the library pose)")
        pose_name = str(pose_name).strip()
        lib_owner = self._rig_character(source) if source not in (None, "", name) else obj
        lib = _read_library(lib_owner["package"])
        if pose_name not in lib:
            raise CommandError(f"no pose {pose_name!r} in {source or name}'s library; poses: {sorted(lib)}")
        lim = _rig_limits(obj["package"])
        try:
            q1 = control.dofs_of(lim, lib[pose_name])
        except (KeyError, ValueError) as e:
            raise CommandError(f"pose {pose_name!r} does not fit this body: {e}") from None
        cross = lib_owner is not obj
        if a < 1.0 or cross:
            from ..solvers.character import pose_at
            from .motion import without_layers

            # the pose under the layers: they play on top of the key this makes
            under = pose_at(without_layers(self._find(name)), float(time), lim)
            q0 = control.dofs_of(lim, {j: [float(x) for x in v] for j, v in under.items()})
            if cross:  # joints the other body does not have (or never turned) keep this body's angles
                have = {lim.sk.index(j) for j in lib[pose_name] if j in lim.sk.joints}
                keep = np.array([int(j) not in have for j in lim._dof_joint])
                q1 = np.where(keep, q0, q1)
            q1 = q0 + a * (q1 - q0)
        return self.char_rig_key(name, time, lim.as_pose(q1))

    def char_rig_delete_pose(self, name: str, pose_name: str) -> dict[str, Any]:
        """Remove pose ``pose_name`` from character ``name``'s body's pose library."""
        from ..core.commands import CommandError

        obj = self._rig_character(name)
        pose_name = str(pose_name).strip()
        lib = _read_library(obj["package"], strict=True)
        if lib.pop(pose_name, None) is None:
            raise CommandError(f"no pose {pose_name!r} in {name}'s library; poses: {sorted(lib)}")
        _write_library(obj["package"], lib)
        return {"name": name, "poses": sorted(lib)}


KEY_SNAP = 1e-4  # s: two keys closer than this are the same key


def _per_joint(lim, keys: list[dict]) -> list[dict]:
    """Whole-pose keys (blend "limits") as per-joint keys (blend "channels") that play the same: each names every joint
    that turns, and every joint any key names (one without degrees of freedom left out of a key was at rest there)."""
    from ..solvers.character import _dof_joint_names

    every = sorted({*_dof_joint_names(lim), *(j for k in keys for j in k["pose"])})
    return [dict(k, pose={**{j: [0.0, 0.0, 0.0] for j in every}, **k["pose"]}) for k in keys]


def _key_pose(lim, q, whole: bool) -> dict[str, list[float]]:
    """A key's pose from a DOF vector: the turned joints' Euler; ``whole`` (per-joint keys, blend "channels")
    names every joint that turns, at rest too, so the key is a whole pose as with whole-pose keys."""
    return _key_poses(lim, np.asarray(q)[None], whole)[0]


def _key_poses(lim, Q, whole: bool) -> list[dict[str, list[float]]]:
    """``_key_pose`` of many DOF vectors (N, D) at once."""
    from splatchar.rig import control

    from ..solvers.character import _dof_joint_names

    names = _dof_joint_names(lim)
    out = []
    for e in control.euler_of_many(lim, Q):
        k = {j: [round(v, 7) for v in x] for j, x in e.items()}
        out.append({j: k.get(j, [0.0, 0.0, 0.0]) for j in names} if whole else k)
    return out


KEY_REACH_MEMO = 32768  # keys' reach kept per rig (least used go first): a Dope Sheet refresh of an imported clip is quick


def _key_reach(lim, pose: dict) -> dict:
    """control.reach of a key's pose, kept on ``lim`` by the pose's values (Euler to degrees of freedom is the slow
    part, and a refresh asks again for every key that did not change)."""
    from collections import OrderedDict

    from splatchar.rig import control

    from ..solvers.character import pose_dofs

    memo = lim.__dict__.setdefault("_orrun_key_reach", OrderedDict())
    sig = tuple(sorted((j, tuple(float(x) for x in v)) for j, v in pose.items()))
    hit = memo.get(sig)
    if hit is None:
        hit = control.reach(lim, pose_dofs(lim, pose))
        memo[sig] = hit
        while len(memo) > KEY_REACH_MEMO:
            memo.popitem(last=False)
    else:
        try:
            memo.move_to_end(sig)
        except KeyError:  # another thread dropped it meanwhile
            pass
    return hit


def _warm_key_reach(lim, poses: list[dict]) -> None:
    """``_key_reach`` of many key poses (an import's), the missing ones in one batch: their degrees of freedom
    (one Gauss-Newton per joint for all keys) and their limits (one batched check)."""
    from collections import OrderedDict

    from splatchar.rig import control

    from ..solvers.character import warm_pose_dofs

    memo = lim.__dict__.setdefault("_orrun_key_reach", OrderedDict())
    todo: dict = {}
    for p in poses:
        sig = tuple(sorted((j, tuple(float(x) for x in v)) for j, v in p.items()))
        if sig not in memo and sig not in todo:
            todo[sig] = p
    if not todo:
        return
    Q = warm_pose_dofs(lim, list(todo.values()))
    for sig, r in zip(todo, control.reach_many(lim, Q), strict=True):
        memo[sig] = r
    while len(memo) > KEY_REACH_MEMO:
        memo.popitem(last=False)


def rig_limbs(lim) -> list[tuple[str, list[str]]]:
    """The skeleton's controls as limbs, for Dope Sheet rows: (name, joints top to end) per chain of turning
    joints that does not branch (a branch point such as the chest ends the chain below it: arm, leg, neck,
    each finger). Any skeleton; named after the chain's top and end joints. Kept on ``lim``."""
    memo = lim.__dict__.get("_orrun_limbs")
    if memo is not None:
        return memo
    sk, par = lim.sk, [int(p) for p in lim.parents]
    has = {int(j) for j in lim._dof_joint}
    J = len(sk.joints)
    kids: dict[int, list[int]] = {j: [] for j in range(J)}
    for j in range(J):
        if par[j] >= 0:
            kids[par[j]].append(j)
    turns_below: dict[int, bool] = {}

    def below(j: int) -> bool:  # this joint or one under it turns
        if j not in turns_below:
            turns_below[j] = j in has or any(below(c) for c in kids[j])
        return turns_below[j]

    def top(j: int) -> int:
        while par[j] >= 0 and par[j] in has and sum(below(c) for c in kids[par[j]]) == 1:
            j = par[j]
        return j

    groups: dict[int, list[int]] = {}
    for j in range(J):  # skeleton order: parents first
        if j in has:
            groups.setdefault(top(j), []).append(j)
    from splatchar.rig.control import _nice

    out = []
    for js in groups.values():
        a, b = _nice(sk.joints[js[0]]), _nice(sk.joints[js[-1]])
        out.append((a if len(js) == 1 else f"{a} to {b}", [sk.joints[j] for j in js]))
    lim._orrun_limbs = out
    return out

LIBRARY_FILE = "poses.json"


def _library_path(package: str):
    """``<package file>.poses.json`` beside the package: one library per body, even when packages share a folder."""
    from pathlib import Path

    p = Path(package).resolve()
    return p.parent / f"{p.name}.{LIBRARY_FILE}"


def _read_library(package: str, strict: bool = False) -> dict:
    """The saved poses ({name: {joint: [x, y, z] degrees}}). A damaged file reads as empty, except when about to
    write it back (``strict``): then it is refused, so a save never wipes the poses in a file it could not read."""
    import json

    from ..core.commands import CommandError

    p = _library_path(package)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        poses = data["poses"]
        if not isinstance(poses, dict) or not all(isinstance(v, dict) for v in poses.values()):
            raise ValueError("poses is not a table of poses")
    except (OSError, ValueError, KeyError, TypeError) as e:
        if strict:
            raise CommandError(f"the pose library {p} cannot be read ({e}); fix or move it, then try again") from None
        return {}
    return {str(k): v for k, v in poses.items()}


def _write_library(package: str, lib: dict) -> None:
    """Written whole to a temporary file and renamed over the old one, so a crash never leaves half a library."""
    import json
    import os

    p = _library_path(package)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"version": 1, "poses": lib}, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def _rig_limits(package: str):
    """The joint limits of a character package (built once per package file version and kept)."""
    from ..core.commands import CommandError
    from ..solvers.character import rig_limits

    lim = rig_limits(package)
    if lim is None:
        raise CommandError(f"no character package at {package!r}")
    return lim


for _name, _fn in _SPLAT.items():
    setattr(CharacterCommands, f"char_{_name}", _method(_name, _fn))
