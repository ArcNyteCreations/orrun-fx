# SPDX-License-Identifier: GPL-3.0-or-later
"""What the animator set up on a character's rig, kept in the scene as ``Character.rig`` (scene format 56, docs/POSING.md):

``locks``   {joint: [degree of freedom, ...]}: no control turns these
``order``   {joint: "XYZ"}: the order its typed X, Y, Z angles are applied in
``limbs``   {limb: {"follow": [[frame, what], ...], "aim": forearms}}: what a hand or foot that leads its limb (IK, travel.py) goes
            along with from that frame on ("world", a joint, "object:<name>"), how far out the aim of its elbow or knee sits, and
            "stretch", how many times its length it may become to get there (left out: 1, a body doesn't)
``constraints`` {joint: [constraint, ...]}, on the pose that plays (constraints.py)
``ik``      {joint: {"stiffness", "stretch", "limits"}}: how the bones of an Inverse Kinematics constraint's chain give way
``tracks``  {object or "character|joint": [[x, y, z, qx, qy, qz, qw(, sizes)], ...]}: where the things it looks at are at each of the
            character's frames; ``shapes`` {object: a name for its curve or surface}; the engine keeps both up to date (follow.py)
``groups``  {name: [joint, ...]}: the animator's own groups of controls, besides the body's
``hidden``  [group, ...]: groups whose controls are not shown
``solo``    one of the animator's own groups: only its controls are shown
``look``    {joint: {"shape", "size", "colour"}}: how a control is drawn
``weights`` the skin shares painted over the body's own, and ``weight_locks`` [joint, ...] the bones no tool changes (weights.py)
``drivers`` what moves what (drivers.py) and ``skin_shapes`` the shapes added to the skin (skin_shapes.py)
``creature`` {joint: [x, y, z]}: joints of a creature moved since its skin was worked out (creature_commands.py)
``breath``  how it breathes on top of any pose (character/breath.py)

Only what differs from the usual is kept: {} is a rig as it comes."""

from __future__ import annotations

import re
from typing import Any

LIMB = {"arm": ("uparm", "lowarm", "wrist"), "leg": ("upleg", "lowleg", "talocrural")}
OBJECT = "object:"
AIM = 1.0  # forearms (shins) from the elbow (knee) to its aim
SHAPES = ("body", "ring", "box", "dot", "diamond", "cross", "arrow")
KEYS = ("locks", "order", "limbs", "groups", "hidden", "solo", "look", "breath", "constraints", "ik", "tracks", "shapes",
        "weights", "weight_locks", "drivers", "skin_shapes", "creature")
MOST = 256


def limbs(lim) -> dict[str, tuple[str, str, str]]:
    """{limb: its three joints} a body has: "l_arm", "r_arm", "l_leg", "r_leg"."""
    have = set(lim.sk.joints)
    out = {f"{s}_{k}": tuple(f"{s}_{j}" for j in js) for s in "lr" for k, js in LIMB.items()}
    return {k: js for k, js in out.items() if set(js) <= have}


def follow_at(rig: dict, limb: str, frame: float) -> str:
    """What the hand or foot of ``limb`` goes along with at ``frame`` when it leads: "world", a joint, or "object:<name>"."""
    now = "world"
    for f, what in (rig.get("limbs") or {}).get(limb, {}).get("follow", ()):
        if f <= frame + 1e-6:
            now = what
    return now


def aim_of(rig: dict, limb: str) -> float:
    return float((rig.get("limbs") or {}).get(limb, {}).get("aim", AIM))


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
        for k, one in _dict("rig limbs", v["limbs"]).items():
            if not re.fullmatch(r"[lr]_(arm|leg)", str(k)):
                raise ValueError(f"rig limbs: l_arm, r_arm, l_leg or r_leg, got {k!r}")
            one = _dict(f"rig limbs {k}", one)
            if set(one) - {"follow", "aim", "stretch"}:
                raise ValueError(f"rig limbs {k}: follow, aim and stretch, got {sorted(one)}")
            keep: list[list] = []
            for f, what in sorted(([float(r[0]), str(r[1])] for r in one.get("follow", ())), key=lambda r: r[0]):
                if keep and keep[-1][0] == f:
                    keep.pop()
                if what != (keep[-1][1] if keep else "world"):
                    keep.append([f, what])
            far = float(one.get("aim", AIM))
            if not 0.05 <= far <= 20:
                raise ValueError(f"rig limbs {k}: the aim sits 0.05 to 20 forearms out, got {far:g}")
            most = float(one.get("stretch", 1.0))
            if not 1.0 <= most <= 10.0:
                raise ValueError(f"rig limbs {k}: it stretches to 1 to 10 times its length, got {most:g}")
            row = ({"follow": keep} if keep else {}) | ({"aim": far} if abs(far - AIM) > 1e-6 else {}) | ({"stretch": most} if most > 1.0 else {})
            if row:
                out["limbs"][str(k)] = row
    if v.get("groups"):
        out["groups"] = {str(g): names(f"group {g}", js) for g, js in _dict("rig groups", v["groups"]).items()}
    if v.get("hidden"):
        out["hidden"] = sorted(set(names("hidden", v["hidden"])))
    if v.get("solo") and v["solo"] in out.get("groups", {}):  # one that was taken apart shows everything again
        out["solo"] = str(v["solo"])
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
    if v.get("breath"):
        from .breath import checked as breathing

        out["breath"] = breathing(v["breath"])
    if v.get("constraints"):
        from .constraints import checked as constraints

        out["constraints"] = constraints(_dict("rig constraints", v["constraints"]))
    if v.get("ik"):
        out["ik"] = {}
        for j, x in _dict("rig ik", v["ik"]).items():
            x = _dict(f"rig ik of {j}", x)
            if set(x) - {"stiffness", "stretch", "limits"}:
                raise ValueError(f"rig ik of {j}: stiffness, stretch and limits, got {sorted(x)}")
            for k, most in (("stiffness", 0.99), ("stretch", 1.0)):
                if not 0.0 <= float(x.get(k, 0.0)) <= most:
                    raise ValueError(f"rig ik of {j}: {k} is 0 to {most:g}, got {x[k]!r}")
            row = {k: float(x[k]) for k in ("stiffness", "stretch") if x.get(k)} | ({} if x.get("limits", True) else {"limits": False})
            if row:
                out["ik"][str(j)] = row
    if v.get("weights"):
        from .weights import checked as painted

        out["weights"] = painted(v["weights"])
    if v.get("weight_locks"):
        out["weight_locks"] = sorted(names("weight_locks", v["weight_locks"]))
    if v.get("drivers"):
        from .drivers import checked as driven

        out["drivers"] = driven(v["drivers"])
    if v.get("skin_shapes"):
        from .skin_shapes import checked as shaped

        out["skin_shapes"] = shaped(v["skin_shapes"])
    if v.get("creature"):
        out["creature"] = {str(j): [float(x) for x in p] for j, p in _dict("rig creature", v["creature"]).items()}
        if any(len(p) != 3 for p in out["creature"].values()):
            raise ValueError("rig creature: each joint has a place, [x, y, z]")
    if v.get("shapes"):
        out["shapes"] = {str(k): str(x) for k, x in _dict("rig shapes", v["shapes"]).items()}
    if v.get("tracks"):
        out["tracks"] = {str(o): [[float(x) for x in row] for row in rows] for o, rows in _dict("rig tracks", v["tracks"]).items()}
        if any(len(row) not in (7, 10) for rows in out["tracks"].values() for row in rows):
            raise ValueError("rig tracks: rows of x, y, z, qx, qy, qz, qw and maybe three sizes")
    return {k: x for k, x in out.items() if x}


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
    out = dict(rig)
    if rig.get("limbs"):
        out["limbs"] = {k: dict(one, follow=[[x * f, what] for x, what in one.get("follow", ())]) for k, one in rig["limbs"].items()}
    if rig.get("breath"):
        from .breath import rescaled as breathing

        out["breath"] = breathing(rig["breath"], f)
    return out
