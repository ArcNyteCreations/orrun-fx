# SPDX-License-Identifier: GPL-3.0-or-later
"""What the animator set up on a character's rig, kept in the scene as ``Character.rig`` (scene format 56, docs/RIG_MODE.md):

``locks``   {joint: [degree of freedom, ...]}: no control turns these
``order``   {joint: "XYZ"}: the order its typed X, Y, Z angles are applied in
``limbs``   {limb: [[frame, "drag" | "turn"], ...]}: from that frame on, how the limb goes from key to key: "turn" (each joint turns, so
            the hand swings in an arc) or "drag" (the hand or foot goes straight there and stays put when the body moves)
``groups``  {name: [joint, ...]}: the animator's own groups of controls, besides the body's
``hidden``  [group, ...]: groups whose controls are not shown
``look``    {joint: {"shape", "size", "colour"}}: how a control is drawn

Only what differs from the usual is kept: {} is a rig as it comes."""

from __future__ import annotations

import re
from typing import Any

LIMB = {"arm": ("uparm", "lowarm", "wrist"), "leg": ("upleg", "lowleg", "talocrural")}
WAYS = ("turn", "drag")
SHAPES = ("body", "ring", "box", "dot", "diamond", "cross", "arrow")
KEYS = ("locks", "order", "limbs", "groups", "hidden", "look")
MOST = 256


def limbs(lim) -> dict[str, tuple[str, str, str]]:
    """{limb: its three joints} a body has: "l_arm", "r_arm", "l_leg", "r_leg"."""
    have = set(lim.sk.joints)
    out = {f"{s}_{k}": tuple(f"{s}_{j}" for j in js) for s in "lr" for k, js in LIMB.items()}
    return {k: js for k, js in out.items() if set(js) <= have}


def way_at(rig: dict, limb: str, frame: float) -> str:
    """How ``limb`` travels at ``frame``."""
    now = "turn"
    for f, way in (rig.get("limbs") or {}).get(limb, ()):
        if f <= frame + 1e-6:
            now = way
    return now


def locked_at(rig: dict, lim) -> list[int]:
    """The places in a pose's degrees of freedom that are locked."""
    locks = rig.get("locks") or {}
    return [k for k, (j, d) in enumerate(lim.dofs) if d in locks.get(j, ())]


def checked(v: Any) -> dict:
    """A checked copy; ValueError says what is wrong."""
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise ValueError(f"rig is a dict, got {type(v).__name__}")
    if set(v) - set(KEYS):
        raise ValueError(f"rig has no {sorted(set(v) - set(KEYS))[0]!r}; it has {', '.join(KEYS)}")
    out: dict[str, Any] = {}
    names = lambda what, x: _names(f"rig {what}", x)  # noqa: E731
    if v.get("locks"):
        out["locks"] = {str(j): sorted(set(names(f"locks {j}", d))) for j, d in _dict("rig locks", v["locks"]).items() if d}
    if v.get("order"):
        for j, o in _dict("rig order", v["order"]).items():
            if sorted(str(o)) != ["X", "Y", "Z"]:
                raise ValueError(f"rig order of {j} is X, Y and Z in some order, got {o!r}")
        out["order"] = {str(j): str(o) for j, o in v["order"].items() if o != "XYZ"}
    if v.get("limbs"):
        out["limbs"] = {}
        for k, rows in _dict("rig limbs", v["limbs"]).items():
            if not re.fullmatch(r"[lr]_(arm|leg)", str(k)):
                raise ValueError(f"rig limbs: l_arm, r_arm, l_leg or r_leg, got {k!r}")
            keep: list[list] = []
            for f, way in sorted(([float(r[0]), str(r[1])] for r in rows), key=lambda r: r[0]):
                if way not in WAYS:
                    raise ValueError(f"rig limbs {k}: 'turn' or 'drag', got {way!r}")
                if keep and keep[-1][0] == f:
                    keep.pop()
                if way != (keep[-1][1] if keep else "turn"):
                    keep.append([f, way])
            out["limbs"][k] = keep
    if v.get("groups"):
        out["groups"] = {str(g): names(f"group {g}", js) for g, js in _dict("rig groups", v["groups"]).items()}
    if v.get("hidden"):
        out["hidden"] = sorted(set(names("hidden", v["hidden"])))
    if v.get("look"):
        out["look"] = {}
        for j, x in _dict("rig look", v["look"]).items():
            x = _dict(f"rig look of {j}", x)
            if set(x) - {"shape", "size", "colour"}:
                raise ValueError(f"rig look of {j}: shape, size and colour, got {sorted(x)}")
            if x.get("shape", "ring") not in SHAPES:
                raise ValueError(f"rig look of {j}: a shape is one of {', '.join(SHAPES)}, got {x['shape']!r}")
            if not 0.05 <= float(x.get("size", 1.0)) <= 20:
                raise ValueError(f"rig look of {j}: size is 0.05 to 20 times the usual, got {x['size']!r}")
            if x.get("colour") and not re.fullmatch(r"#[0-9a-fA-F]{6}", str(x["colour"])):
                raise ValueError(f"rig look of {j}: a colour is #rrggbb, got {x['colour']!r}")
            out["look"][str(j)] = {k: float(y) if k == "size" else str(y) for k, y in x.items() if y}
    return {k: x for k, x in out.items() if x and (k != "limbs" or any(x.values()))}


def _dict(what: str, v) -> dict:
    if not isinstance(v, dict) or len(v) > MOST:
        raise ValueError(f"{what} is a dict of at most {MOST}, got {v!r}")
    return v


def _names(what: str, v) -> list[str]:
    if not isinstance(v, list | tuple) or len(v) > MOST or not all(isinstance(x, str) and 0 < len(x) <= 128 for x in v):
        raise ValueError(f"{what} is a list of names, got {v!r}")
    return list(dict.fromkeys(v))


def rescaled(rig: dict, f: float) -> dict:
    """The same with its frames ``f`` times as far along."""
    if not rig.get("limbs"):
        return rig
    return {**rig, "limbs": {k: [[x * f, way] for x, way in rows] for k, rows in rig["limbs"].items()}}
