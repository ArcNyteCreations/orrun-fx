# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for the skin weights of a character: which bones carry which skin (docs/POSING.md, "Skin weights")."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import weights as W

WEIGHT_COMMANDS = ("weight_paint", "weight_tool", "skin_weights")
WEIGHT_READS = ("skin_weights",)
MOST_POINTS = 4096
WORDS = {"smooth": "smooth", "mirror": "mirror", "clean": "clean", "limit": "limit", "levels": "adjust", "invert": "invert",
         "envelope": "set by reach", "gradient": "blend along a line", "release": "hand over", "restore": "restore"}  # fmt: skip


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _num(what: str, v, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise _err(f"{what} is a number, got {v!r}") from None
    if not (math.isfinite(x) and lo <= x <= hi):
        raise _err(f"{what} is {lo:g} to {hi:g}, got {v!r}")
    return x


def _points(what: str, v, least: int = 1) -> np.ndarray:
    try:
        x = np.asarray(v, float)
    except (TypeError, ValueError):
        raise _err(f"{what} is a list of [x, y, z]") from None
    if x.ndim != 2 or x.shape[1] != 3 or not least <= len(x) <= MOST_POINTS or not np.isfinite(x).all():
        raise _err(f"{what} is a list of {least} to {MOST_POINTS} points [x, y, z]")
    return x


class WeightCommands:
    """Mixed into Engine with ControlCommands."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_on(self, name: str) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...

    def _weights_on(self, name: str, joint: str = ""):
        """(character, its net, its shares now, the shares it came with)."""
        from ..solvers.character import load_character

        c, _lim, _s = self._tools_on(name)
        ch = load_character(c)
        if ch.body.joint_indices is None:
            raise _err(f"{name} has no skin that follows bones")
        if joint and joint not in ch.skeleton.joints:
            raise _err(f"no joint {joint!r}; there is {', '.join(ch.skeleton.joints)}")
        J = len(ch.skeleton.joints)
        made = getattr(ch, "as_made", ch)
        now = W.painted(made, {W.KEY: c.rig[W.KEY]} if c.rig.get(W.KEY) else {})  # a bone that moves no skin for now keeps its shares
        return c, W.net_of(ch), W.dense(now.body, J), W.dense(made.body, J)

    def _weights_keep(self, label: str, c, net, new: np.ndarray, was: np.ndarray, base: np.ndarray) -> dict[str, Any]:
        new = W.fitting(new, [net.bone(j) for j in c.rig.get(W.LOCKS, ()) if j in net.joints])
        moved = np.abs(new - was).max(1) > W.SMALL
        if moved.any():
            kept = W.packed(new, base)
            rig = {k: v for k, v in c.rig.items() if k != W.KEY} | ({W.KEY: kept} if kept else {})
            self._tools_write(label, c, rig=rig)
        return {"name": c.name, "changed": int(moved.sum()), "painted": int((np.abs(new - base).max(1) > W.SMALL).sum()), "points": len(new)}

    def _weights_free(self, c, *joints: str) -> tuple[str, ...]:
        locked = tuple(c.rig.get(W.LOCKS, ()))
        if held := [j for j in joints if j in locked]:
            raise _err(f"{held[0]}'s skin weights are locked (rig_setup weight_locks)")
        return locked

    def skin_weights(self, name: str, joint: str = "", at: list | None = None) -> dict[str, Any]:
        """Which bones carry the skin of character ``name``: per bone how many ``points`` follow it, their ``weight`` (all shares added
        up), and where they lie at rest (``low``, ``high``). With ``joint`` only that bone and the twist bones along it, as one, plus its ``strongest`` points (rest
        positions). ``at`` [x, y, z] (at rest): the shares of the skin nearest there. Also ``painted``, how many points differ from how
        the body came, and ``locked`` bones."""
        c, net, w, base = self._weights_on(name, joint)
        bones = []
        for k, j in enumerate(net.joints):
            one = w[:, net.section(j) if joint else k]
            share = one if one.ndim == 1 else one.sum(1)
            on = share > W.SMALL
            if joint in ("", j) and (on.any() or joint):
                x = net.x[on]
                bones.append({"joint": j, "points": int(on.sum()), "weight": round(float(share.sum()), 3)}
                             | ({"low": np.round(x.min(0), 4).tolist(), "high": np.round(x.max(0), 4).tolist()} if len(x) else {}))  # fmt: skip
        out = {"name": name, "points": len(w), "bones": bones, "painted": int((np.abs(w - base).max(1) > W.SMALL).sum()),
               "locked": c.rig.get(W.LOCKS, [])}  # fmt: skip
        if joint:
            share = w[:, net.section(joint)].sum(1)
            top = np.argsort(-share, kind="stable")[:8]
            out["strongest"] = [[*np.round(net.x[i], 4).tolist(), round(float(share[i]), 4)] for i in top if share[i] > 0]
        if at is not None:
            off, i = net.tree.query(_points("at", [at])[0])
            i = int(net.first[i])
            k = np.argsort(-w[i], kind="stable")[: W.MOST]
            out["at"] = {"point": np.round(net.x[i], 4).tolist(), "off": round(float(off), 4),
                         "shares": {net.joints[j]: round(float(w[i, j]), 4) for j in k if w[i, j] > W.SMALL}}  # fmt: skip
        return out

    def weight_paint(self, name: str, joint: str, path: list, radius: float = 0.03, value: float = 1.0, strength: float = 1.0,
                     how: str = "add", falloff: str = "smooth", mirror: bool = False, through: bool = False) -> dict[str, Any]:  # fmt: skip
        """Paint how much of the skin of character ``name`` follows the bone ``joint``: one brush stroke along ``path`` [[x, y, z], ...] on the
        skin of the rest pose (skin_weights tells where that is), ``radius`` metres wide. ``how``: "add" or "subtract" ``value`` (0 to 1), "set"
        to it, or "smooth" (evens out every bone's shares there). A limb's joint stands for all the twist bones along it. ``strength`` 0 to 1 is how much of that happens in the middle of the brush,
        ``falloff`` how it fades: smooth, linear, sharp or flat. ``mirror`` does the same on the other side. The stroke stays on the skin it
        is connected to, so it does not jump to the next finger, unless ``through``. Every point's shares go on adding up to one; locked bones
        keep theirs. One undo step."""
        c, net, was, base = self._weights_on(name, joint)
        if how not in W.HOWS:
            raise _err(f"how is one of {', '.join(W.HOWS)}, got {how!r}")
        if falloff not in W.FALLOFFS:
            raise _err(f"falloff is one of {', '.join(W.FALLOFFS)}, got {falloff!r}")
        locks = self._weights_free(c, *(() if how == "smooth" else (joint, W.other(joint)) if mirror else (joint,)))
        new = W.stroke(net, was, joint, _points("path", path), _num("radius", radius, 1e-4, 10.0), _num("value", value, 0.0, 1.0),
                       _num("strength", strength, 0.0, 1.0), how, falloff, bool(mirror), bool(through), locks)  # fmt: skip
        return self._weights_keep(f"paint skin weights of {name}", c, net, new, was, base)

    def weight_tool(self, name: str, tool: str, joint: str = "", amount: float | None = None, side: str = "l", low: float = 0.0,
                    high: float = 1.0, radius: float = 0.05, start: list | None = None, end: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Change the skin weights of character ``name`` everywhere at once. ``tool``:
        "smooth" evens them out (``amount`` 0 to 1; where ``joint`` has skin, or all over); "mirror" copies ``side`` ("l" or "r") onto the
        other; "clean" drops shares below ``amount`` (default 0.01); "limit" leaves every point its ``amount`` strongest bones (default 4);
        "levels" stretches ``joint``'s shares so that ``low`` becomes 0 and ``high`` 1, with ``amount`` as gamma; "invert" turns ``joint``'s round;
        "envelope" gives ``joint`` the skin within ``radius`` metres of its bone, fading out at twice that; "gradient" blends ``joint``'s skin
        from ``high`` at ``start`` to ``low`` at ``end`` (rest positions); "release" stops ``joint`` from carrying skin (Blender's Deform off) and
        hands it to its parent; "restore" brings back how the body came (``joint``, or everything). Locked bones keep theirs. One undo step."""
        if tool not in W.TOOLS:
            raise _err(f"tool is one of {', '.join(W.TOOLS)}, got {tool!r}")
        c, net, was, base = self._weights_on(name, joint)
        if tool in ("levels", "invert", "envelope", "gradient", "release") and not joint:
            raise _err(f"{tool} needs the joint whose skin it changes")
        if side not in ("l", "r"):
            raise _err(f"side is 'l' or 'r', got {side!r}")
        lo, hi, usual = {"clean": (0.0, 0.5, 0.01), "limit": (1, W.MOST, 4), "levels": (0.01, 10.0, 1.0)}.get(tool, (0.0, 1.0, 1.0))
        amount = usual if amount is None else _num("amount", amount, lo, hi)
        low, high = _num("low", low, 0.0, 1.0), _num("high", high, 0.0, 1.0)
        if tool == "levels" and high <= low:
            raise _err("levels: high is above low")
        ends = {}
        if tool == "gradient":
            if start is None or end is None:
                raise _err("gradient needs start and end [x, y, z]")
            a, b = _points("start and end", [start, end], 2)
            if np.linalg.norm(b - a) < 1e-6:
                raise _err("gradient: start and end are one place")
            ends = {"start": a, "end": b}
        locks = self._weights_free(c, *([joint] if joint and tool != "smooth" else []))
        try:
            new = W.tool(net, was, base, tool, joint, amount, side, low, high, _num("radius", radius, 1e-4, 10.0), locks=locks, **ends)
        except ValueError as e:
            raise _err(f"{name}: {e}") from None
        return self._weights_keep(f"{WORDS[tool]} skin weights of {name}", c, net, new, was, base)
