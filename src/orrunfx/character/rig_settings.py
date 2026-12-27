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
``bones``   {joint: {...}}: what a bone takes from the one it hangs on, whether it moves skin, and bendy bones (bone_settings.py)
``curves``  {name: {...}}: tails, tentacles and backs bent by a few points (bone_curves.py)
``creature`` {joint: [x, y, z]}: joints of a creature moved since its skin was worked out (creature_commands.py)
``breath``  how it breathes on top of any pose (character/breath.py)

Only what differs from the usual is kept: {} is a rig as it comes."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

LIMB = {  # what each limb's root, elbow or knee, and end are called: an app-made or imported person's, then the ready skeletons' ({l}, {L}: the side)
    "arm": (("{l}_uparm", "{l}_lowarm", "{l}_wrist"), ("upperarm.{L}", "lowerarm.{L}", "hand.{L}")),
    "leg": (("{l}_upleg", "{l}_lowleg", "{l}_talocrural"), ("thigh.{L}", "shin.{L}", "foot.{L}"), ("hip.{L}", "stifle.{L}", "hindpaw.{L}"),
            ("femur_hind.{L}", "tibia_hind.{L}", "tarsus_hind.{L}")),
    "midleg": (("femur_mid.{L}", "tibia_mid.{L}", "tarsus_mid.{L}"),),
    "foreleg": (("shoulder.{L}", "elbow.{L}", "forepaw.{L}"), ("femur_front.{L}", "tibia_front.{L}", "tarsus_front.{L}")),
}  # fmt: skip
LIMB_WORDS = {"arm": "arm", "leg": "leg", "midleg": "middle leg", "foreleg": "front leg"}
OBJECT = "object:"
AIM = 1.0  # forearms (shins) from the elbow (knee) to its aim
SHAPES = ("body", "ring", "box", "dot", "diamond", "cross", "arrow")
KEYS = ("locks", "order", "limbs", "groups", "hidden", "solo", "look", "breath", "constraints", "ik", "tracks", "shapes",
        "weights", "weight_locks", "drivers", "skin_shapes", "creature", "bones", "curves")
MOST = 256


def limbs(lim) -> dict[str, tuple[str, str, str]]:
    """{limb: its three joints} a body has: "l_arm", "r_arm", "l_leg", "r_leg"; an animal's front legs are "l_foreleg", "r_foreleg", an
    insect's in between "l_midleg", "r_midleg"."""
    got = lim.__dict__.get("_ik_limbs")
    if got is None:
        have, got = set(lim.sk.joints), {}
        for s in "lr":
            for k, ways in LIMB.items():
                for js in (tuple(j.format(l=s, L=s.upper()) for j in way) for way in ways):
                    if set(js) <= have:
                        got.setdefault(f"{s}_{k}", js)
        lim.__dict__["_ik_limbs"] = got = got or _found(lim)
    return got


def _found(lim) -> dict[str, tuple[str, str, str]]:
    """The legs of a rigged file, by where its bones are: names are the maker's own, but for the ".L" and ".R" they were given."""
    names, at = list(lim.sk.joints), np.asarray(lim.bind, float)[:, :3, 3]
    turns = {int(j) for j in lim._dof_joint}
    parents, tall = [int(p) for p in lim.parents], max(float(np.ptp(at[:, 2])), 1e-6)
    low, legs = float(at[:, 2].min()), {}
    for tip, name in enumerate(names):
        below = [j for j, p in enumerate(parents) if p == tip and names[j].endswith(name[-2:])]
        if name[-2:] not in (".L", ".R") or below or at[tip, 2] > low + 0.12 * tall:
            continue
        way = [tip]
        while parents[way[-1]] >= 0 and names[parents[way[-1]]].endswith(name[-2:]):
            way.append(parents[way[-1]])
        way = [j for j in way[::-1] if j in turns]
        long = np.linalg.norm(np.diff(at[way], axis=0), axis=1)
        if len(way) > 3 and long[0] < 0.7 * long[1]:  # a shoulder blade
            way = way[1:]
        foot = next((k for k, j in enumerate(way) if at[j, 2] - low < 0.15 * tall), 0)
        if foot >= 2:  # what is between the knee and there (a raised heel) bends along
            legs.setdefault(name[-1].lower(), {}).setdefault(tuple(names[way[j]] for j in (0, 1, foot)), float(at[way[0], 1]))
    out = {}
    for s, mine in sorted(legs.items()):
        rows = sorted(mine, key=lambda js: -mine[js])  # they face -Y: the back legs first
        kinds = ("leg", "foreleg") if len(rows) == 2 else ("leg", "midleg", "foreleg")
        if len(rows) <= 3:
            out |= {f"{s}_{k}": js for k, js in zip(kinds, rows, strict=False)}
    return out


def limb_word(limb: str, have) -> str:
    """"left front leg": what to call one of the limbs ``have`` (a body's)."""
    back = "back " if limb[2:] == "leg" and f"{limb[0]}_foreleg" in have else ""
    return f"{'left' if limb[0] == 'l' else 'right'} {back}{LIMB_WORDS[limb[2:]]}"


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
            if not re.fullmatch(r"[lr]_(arm|leg|midleg|foreleg)", str(k)):
                raise ValueError(f"rig limbs: l_arm, r_arm, l_leg, r_leg, l_foreleg, r_foreleg, l_midleg or r_midleg, got {k!r}")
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
    if v.get("bones"):
        from .bone_settings import checked as bones

        out["bones"] = bones(_dict("rig bones", v["bones"]))
    if v.get("curves"):
        from .bone_curves import checked as curves

        out["curves"] = curves(_dict("rig curves", v["curves"]))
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


def kept_for(rig: dict, channels: dict, joints, limbs_) -> tuple[dict, dict]:
    """(the settings, the channels) that still mean something on a skeleton with ``joints`` and ``limbs_``, after another one took its place."""
    has = set(joints)
    rig, out = dict(rig), {}
    for k in ("locks", "order", "look", "ik", "bones"):
        out[k] = {j: x for j, x in rig.pop(k, {}).items() if j in has}
    out["limbs"] = {k: {**x, "follow": [r for r in x.get("follow", ()) if r[1] in has or r[1] == "world" or r[1].startswith("object:")]}
                    for k, x in rig.pop("limbs", {}).items() if k in limbs_}  # fmt: skip
    out["groups"] = {g: left for g, js in rig.pop("groups", {}).items() if (left := [j for j in js if j in has])}
    if rig.get("solo") not in out["groups"]:
        rig.pop("solo", None)

    def there(c: dict) -> bool:  # what it looks at on this same body
        mine = [(c.get(t, ""), c.get(b, "")) for t, b in (("target", "bone"), ("pole", "pole_bone"), ("space_target", "space_bone"))]
        mine += [(t.get("target", ""), t["bone"]) for t in c.get("targets") or ()]
        return all(on or not bone or bone in has for on, bone in mine)

    was = {c["id"] for cs in rig.get("constraints", {}).values() for c in cs}
    out["constraints"] = {j: left for j, cs in rig.pop("constraints", {}).items() if j in has and (left := [c for c in cs if there(c)])}
    lost = was - {c["id"] for cs in out["constraints"].values() for c in cs}
    curves = rig.pop("curves", {})
    out["curves"] = {k: x for k, x in curves.items() if x["first"] in has and x["last"] in has}

    def lives(channel: str) -> bool:
        kind, _, what = channel.partition(":")
        if kind in ("turn", "bendy"):
            return what.rsplit(".", 1)[0] in has
        if kind in ("ik", "stretch"):
            return what in limbs_
        if kind == "constraint":
            return what.rsplit(".", 1)[0] not in lost
        return kind != "curve" or what.rsplit(".", 2)[0] in out["curves"]

    def read(r: dict) -> bool:
        if r["kind"] == "channel":
            return lives(r["channel"])
        return all(j in has or j.startswith("object:") for j in (r.get("joint"), r.get("of"), r.get("to")) if j)

    out["drivers"] = [d for d in rig.pop("drivers", []) if lives(d["to"]) and all(read(r) for r in d["reads"])]
    return {k: x for k, x in {**rig, **out}.items() if x}, {p: x for p, x in channels.items() if lives(p)}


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
