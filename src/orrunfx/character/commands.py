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
from typing import Any

from . import available

# splatchar raises these for mistakes an agent can fix; the message goes back to it
AGENT_ERRORS = (ValueError, KeyError, TypeError, FileNotFoundError, NotImplementedError)
GROUP_OF_MODULE = {"appearance": "char_look", "paint": "char_look", "model": "char_model"}
SCENE_COMMANDS = ("char_skin", "char_rig_pose", "char_rig_key")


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
CHAR_GROUPS: dict[str, tuple[str, ...]] = {"char_body": SCENE_COMMANDS, "char_look": (), "char_model": ()}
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
        """The pose character ``name`` holds at ``time`` (s) as the control rig edits it: the key at that time,
        else the last key before it (none: rest). Answers it per joint degree of freedom ({joint: {dof:
        degrees}}), as the keys' XYZ Euler, and whether a key sits exactly at ``time``."""
        obj = self._rig_character(name)
        keys = sorted(obj.get("keys", []), key=lambda k: k["time"])
        at = [k for k in keys if k["time"] <= float(time) + 1e-9]
        euler = dict(at[-1]["pose"]) if at else {}
        lim = _rig_limits(obj["package"])
        from splatchar.rig import control

        q = control.dofs_of(lim, euler)
        return {"name": name, "time": float(time), "keyed": bool(at) and abs(at[-1]["time"] - float(time)) < 1e-6,
                "pose": lim.as_pose(q), "euler": {j: list(v) for j, v in euler.items()}}  # fmt: skip

    def char_rig_key(self, name: str, time: float, pose: dict) -> dict[str, Any]:
        """Key character ``name`` at ``time`` (s) with ``pose`` ({joint: {dof: degrees}}, as char_rig_ik answers):
        it replaces a key already at that time. The pose is first brought inside the body's anatomical limits.
        One undo step."""
        from ..core.commands import CommandError
        from splatchar.rig import control

        obj = self._rig_character(name)
        lim = _rig_limits(obj["package"])
        try:
            q = lim.vector(pose)
        except (KeyError, TypeError, ValueError) as e:
            raise CommandError(f"pose: {e}") from None
        if not lim.allowed(q):
            q = lim.project(q).reshape(-1)
        euler = {j: [round(v, 4) for v in e] for j, e in control.euler_of(lim, q).items()}
        keys = [k for k in obj.get("keys", []) if abs(k["time"] - float(time)) > 1e-6]
        keys = sorted([*keys, {"time": float(time), "pose": euler}], key=lambda k: k["time"])
        self.set_param(name, "keys", keys)
        return {"name": name, "time": float(time), "keys": len(keys), "pose": lim.as_pose(q)}


@functools.lru_cache(maxsize=4)
def _rig_limits(package: str):
    """The joint limits of a character package (built once per package and kept: a full human takes seconds)."""
    from splatchar.package import read_character
    from splatchar.rig.limits import JointLimits

    return JointLimits(read_character(package))


for _name, _fn in _SPLAT.items():
    setattr(CharacterCommands, f"char_{_name}", _method(_name, _fn))
