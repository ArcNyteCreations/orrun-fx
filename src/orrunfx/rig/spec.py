# SPDX-License-Identifier: GPL-3.0-or-later
"""A rig as data: what a Rig node holds (``{"bodies": {...}, "joints": [...]}``), its defaults and its checks.

Every place and direction is in the field's rest frame (the model as modelled), in metres. Angles are degrees.

Bodies: ``{"boom": {"parts": ["boom_plate", "boom_web"], "density": 7850}}``. A part is an owner shape of the
field (an Edit mode Part, named by the node that made it). A shape rides one body; a shape in no body stays where
it is (it belongs to the world).

Bones (R2a) are bodies with a ``bone``: ``{"forearm.L": {"parts": [...], "bone": {"head": [x, y, z],
"tail": [x, y, z]}}}``. The head is where the bone turns (its parent joint's anchor), the tail where its child
starts. A bone may hold no parts yet; its parts ride it rigidly (hard bind: no weights).

Joints (``id`` and ``kind`` on every one):

==========  =======================================================================================  =============
kind        fields                                                                                   channel
==========  =======================================================================================  =============
fixed       parent, child, anchor                                                                    none
hinge       parent, child, anchor, axis, limits [deg]                                                angle (deg)
ball        parent, child, anchor, limits [deg, per axis]                                            [x, y, z] deg
slider      parent, child, anchor, axis, limits [m]                                                  travel (m)
spring      like slider, plus stiffness (N/m), damping (N s/m), rest (m: travel with no pull;       travel (m)
            default the keyed value) and preload (N: pull at rest; needs stiffness). Physical reads
            its live tension = preload + stiffness (travel - rest) + damping speed
screw       like hinge, plus lead (m per turn): turning moves the child along the axis               angle (deg)
piston      a {body, point}, b {body, point}, limits [m] (length), solves [joint ids], barrel, rod     length (m)
pin         a {body, point}, b {body, point}, solves [joint ids]: closes a loop (a link's far end)   none
gear, belt  driver, driven (joint ids), ratio (or driver_shape and driven_shape: read from radii)    none
rack        driver (a hinge), driven (a slider), radius (m, or shape)                                none
aim         body, axis, target {body?, point}, solves [joint ids]                                    none
ik          end {body, point}, chain [joint ids], pole {body?, point} (the knee points at it),     target [x,y,z]
            fk (true: the chain's joints are posed one by one; a Pose channel "<id>.fk" keys it)
driver      driven (joint id), expr (``ch("boom") * 0.5``, F, T)                                      none
==========  =======================================================================================  =============

Soft parts (R2b) bend with weights instead of riding one body: ``"skin": {"parts": [...], "deform": "lbs" | "dq",
"cells": 48, "limit": 4, "locks": [bones], "strokes": [...], "transfer": {"points", "weights"}}`` (rig/weights.py).
A soft part is in no body.

Physics settings on any joint: ``motor`` ``{"limit": N m or N, 0 = no limit}``, ``break`` ``{"force": N,
"torque": N m}`` (0 = never). Tree joints are each a body's one parent; pistons, pins, aims and IKs close loops
or reach targets by solving the joints they name.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np

TREE = ("fixed", "hinge", "ball", "slider", "spring", "screw")
LOOPS = ("piston", "pin", "aim", "ik")
COUPLINGS = ("gear", "belt", "rack", "driver")
KINDS = TREE + LOOPS + COUPLINGS
WORLD = "world"
ANGULAR = ("hinge", "screw", "ball")  # channels in degrees
DENSITY = 7850.0  # steel, kg/m^3
MAX_JOINTS = 512
SKIN_OPS = ("add", "subtract", "replace", "blur", "smooth", "gradient", "mirror", "normalize")
SKIN_DEFORMS = ("lbs", "dq")
MAX_STROKES = 20_000
MAX_PASSES = 50  # smooth passes in one stroke
MAX_BODIES = 512
WORDS = {"fixed": "fixed joint", "hinge": "hinge", "ball": "ball joint", "slider": "slider", "spring": "spring",
         "screw": "screw", "piston": "piston", "pin": "pin", "gear": "gear pair", "belt": "belt", "rack": "rack",
         "aim": "aim", "ik": "IK chain", "driver": "driver"}  # fmt: skip


class RigError(ValueError):
    """A rig that can't be used as it is: the message says which joint or body and why."""


def fk_channel(ik_id: str) -> str:
    """The Pose channel that switches IK chain ``ik_id`` to FK (>= 0.5) or IK (< 0.5), held between keys
    (``rig_ik_fk`` sets and keys it, snapping the pose across the switch)."""
    return f"{ik_id}.fk"


def empty() -> dict:
    return {"bodies": {}, "joints": []}


def parse(text) -> dict:
    """The rig in a Rig node's text, checked (RigError says what is wrong)."""
    if isinstance(text, dict):
        rig = copy.deepcopy(text)
    else:
        try:
            rig = json.loads(text or "{}")
        except ValueError as e:
            raise RigError(f"the rig is not valid JSON: {e}") from None
    if not isinstance(rig, dict):
        raise RigError("a rig is an object with bodies and joints")
    rig.setdefault("bodies", {})
    rig.setdefault("joints", [])
    check(rig)
    return rig


def dumps(rig: dict) -> str:
    return json.dumps(rig, sort_keys=True)


def _vec(v, what: str, unit: bool = False) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_num(x) for x in v):
        raise RigError(f"{what} must be three numbers [x, y, z]")
    a = np.asarray(v, np.float64)
    if not np.all(np.isfinite(a)):
        raise RigError(f"{what} must be finite")
    if unit:
        n = float(np.linalg.norm(a))
        if n < 1e-9:
            raise RigError(f"{what} must not be zero")
        a = a / n
    return [float(x) for x in a]


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _end(e, what: str, bodies) -> None:
    if not isinstance(e, dict) or "point" not in e:
        raise RigError(f'{what} must be {{"body": name, "point": [x, y, z]}}')
    _vec(e["point"], f"{what}.point")
    b = e.get("body", WORLD)
    if b != WORLD and b not in bodies:
        raise RigError(f"{what}: no body {b!r}")


def _limits(j: dict, what: str) -> None:
    lim = j.get("limits")
    if lim is None:
        return
    if not isinstance(lim, (list, tuple)) or len(lim) != 2 or not all(_num(x) for x in lim) or lim[0] > lim[1]:
        raise RigError(f"{what}: limits must be [low, high] with low <= high")


def check(rig: dict) -> None:
    bodies = rig["bodies"]
    joints = rig["joints"]
    if not isinstance(bodies, dict) or not isinstance(joints, list):
        raise RigError("bodies must be an object and joints a list")
    if len(bodies) > MAX_BODIES or len(joints) > MAX_JOINTS:
        raise RigError(f"a rig holds at most {MAX_BODIES} bodies and {MAX_JOINTS} joints")
    owner: dict[str, str] = {}
    for b, spec in bodies.items():
        if not isinstance(b, str) or not b or b == WORLD or "|" in b:
            raise RigError(f"{b!r} can't name a body")
        if not isinstance(spec, dict) or not isinstance(spec.get("parts"), list):
            raise RigError(f"body {b}: needs a list of parts")
        for s in spec["parts"]:
            if not isinstance(s, str):
                raise RigError(f"body {b}: parts are shape names")
            if s in owner:
                raise RigError(f"{s} rides two bodies ({owner[s]} and {b}): a part rides one")
            owner[s] = b
        if "density" in spec and (not _num(spec["density"]) or spec["density"] <= 0):
            raise RigError(f"body {b}: density must be above 0 kg/m³")
        if "bone" in spec:
            bone = spec["bone"]
            if not isinstance(bone, dict):
                raise RigError(f"bone {b}: needs a head and a tail")
            h = _vec(bone.get("head"), f"bone {b}: head")
            t = _vec(bone.get("tail"), f"bone {b}: tail")
            if float(np.linalg.norm(np.subtract(t, h))) < 1e-6:
                raise RigError(f"bone {b}: head and tail are the same point")
    if "skin" in rig:
        _check_skin(rig["skin"], bodies, owner)
    ids: dict[str, dict] = {}
    parent_of: dict[str, str] = {}
    for i, j in enumerate(joints):
        if not isinstance(j, dict):
            raise RigError(f"joint {i + 1} must be an object")
        jid, kind = j.get("id"), j.get("kind")
        if not isinstance(jid, str) or not jid or jid in ids:
            raise RigError(f"joint {i + 1}: needs an id of its own (text)")
        if kind not in KINDS:
            raise RigError(f"joint {jid}: kind must be one of {', '.join(KINDS)}")
        ids[jid] = j
        what = f"{kind} {jid}"
        if kind in TREE:
            p, c = j.get("parent", WORLD), j.get("child")
            if c not in bodies:
                raise RigError(f"{what}: no child body {c!r}")
            if p != WORLD and p not in bodies:
                raise RigError(f"{what}: no parent body {p!r}")
            if c in parent_of:
                raise RigError(
                    f"{what}: {c} already hangs on {parent_of[c]} (a body has one parent joint; "
                    "close a loop with a pin or a piston)"
                )
            parent_of[c] = jid
            _vec(j.get("anchor"), f"{what}: anchor")
            if kind not in ("fixed", "ball"):
                _vec(j.get("axis"), f"{what}: axis", unit=True)
            _limits(j, what)
            if kind == "screw" and not _num(j.get("lead", 0.0)):
                raise RigError(f"{what}: lead must be a number (m per turn)")
            if kind == "spring":
                for k in ("stiffness", "damping"):
                    if not _num(j.get(k, 0.0)) or j.get(k, 0.0) < 0:
                        raise RigError(f"{what}: {k} must be 0 or more")
                for k in ("rest", "preload"):
                    if k in j and not _num(j[k]):
                        raise RigError(f"{what}: {k} must be a number")
                if j.get("preload", 0.0) and not j.get("stiffness", 0.0):
                    raise RigError(f"{what}: a preload needs a stiffness (the preload is the pull at rest)")
        elif kind in ("piston", "pin"):
            _end(j.get("a"), f"{what}: a", bodies)
            _end(j.get("b"), f"{what}: b", bodies)
            _limits(j, what)
            for k in ("barrel", "rod"):
                if j.get(k) and j[k] not in bodies:
                    raise RigError(f"{what}: no {k} body {j[k]!r}")
        elif kind == "aim":
            if j.get("body") not in bodies:
                raise RigError(f"{what}: no body {j.get('body')!r}")
            _vec(j.get("axis"), f"{what}: axis", unit=True)
            _end(j.get("target"), f"{what}: target", bodies)
        elif kind == "ik":
            _end(j.get("end"), f"{what}: end", bodies)
            if not isinstance(j.get("chain"), list) or not j["chain"]:
                raise RigError(f"{what}: chain must list the joints it turns")
            if j.get("pole") is not None:
                _end(j["pole"], f"{what}: pole", bodies)
            if "fk" in j and not isinstance(j["fk"], bool):
                raise RigError(f"{what}: fk is true or false")
        elif kind in ("gear", "belt", "rack"):
            if not isinstance(j.get("driver"), str) or not isinstance(j.get("driven"), str):
                raise RigError(f"{what}: needs a driver and a driven joint")
            if kind == "rack":
                if not (_num(j.get("radius", 0)) and j.get("radius", 0) > 0) and not j.get("shape"):
                    raise RigError(f"{what}: needs the pinion's radius (m) or its shape")
            elif "ratio" in j and j["ratio"] is not None and not _num(j["ratio"]):
                raise RigError(f"{what}: ratio must be a number")
            elif j.get("ratio") is None and not (j.get("driver_shape") and j.get("driven_shape")):
                raise RigError(f"{what}: give a ratio, or the two gears' shapes to read it from their radii")
        elif kind == "driver":
            if not isinstance(j.get("driven"), str) or not isinstance(j.get("expr"), str) or not j["expr"].strip():
                raise RigError(f"{what}: needs a driven joint and an expression")
        for k in ("motor", "break"):
            if k in j and not isinstance(j[k], dict):
                raise RigError(f"{what}: {k} must be an object")
    # references between joints
    tree = {k for k, j in ids.items() if j["kind"] in TREE}
    solved: dict[str, str] = {}
    for jid, j in ids.items():
        names = []
        if j["kind"] in ("piston", "pin", "aim"):
            names = j.get("solves") or []
        elif j["kind"] == "ik":
            names = j["chain"]
        if not isinstance(names, list):
            raise RigError(f"{j['kind']} {jid}: solves must be a list of joint ids")
        for s in names:
            if s not in tree or ids[s]["kind"] == "fixed":
                raise RigError(f"{j['kind']} {jid}: {s!r} is not a joint that moves")
            if s in solved:
                raise RigError(f"{s} is solved by both {solved[s]} and {jid}")
            solved[s] = jid
        if j["kind"] in COUPLINGS:
            d = j["driven"]
            if d not in tree:
                raise RigError(f"{j['kind']} {jid}: {d!r} is not a joint that moves")
            if d in solved:
                raise RigError(f"{d} is driven by both {solved[d]} and {jid}")
            solved[d] = jid
            if j["kind"] != "driver" and j["driver"] not in ids:
                raise RigError(f"{j['kind']} {jid}: no driver joint {j['driver']!r}")
    # no cycles in the tree
    for b in bodies:
        seen = set()
        cur = b
        while cur in parent_of:
            if cur in seen:
                raise RigError(f"bodies hang on each other in a loop at {cur}")
            seen.add(cur)
            cur = ids[parent_of[cur]].get("parent", WORLD)

    # -- reading a rig -----------------------------------------------------------------------------------
    # a ram's barrel and rod are placed along the ram line only: no other joint may hold or move them
    shown = {j.get(k): j["id"] for j in joints if j.get("kind") == "piston" for k in ("barrel", "rod") if j.get(k)}
    for j in joints:
        used = {j.get("parent"), j.get("child"), j.get("body")} | {
            (j.get(k) or {}).get("body") for k in ("a", "b", "target", "end") if isinstance(j.get(k), dict)
        }
        for name in used & set(shown):
            if shown[name] != j["id"] or j.get("kind") != "piston":
                raise RigError(
                    f"{j['kind']} {j['id']}: {name!r} is piston {shown[name]}'s barrel or rod, which follows the ram "
                    "line; bind the part to another body to joint it"
                )


def _check_skin(sk, bodies: dict, owner: dict) -> None:
    if not isinstance(sk, dict):
        raise RigError("skin must be an object (parts, deform, strokes, ...)")
    unknown = set(sk) - {"parts", "deform", "cells", "limit", "locks", "strokes", "transfer"}
    if unknown:
        raise RigError(f"skin: unknown setting {sorted(unknown)[0]!r}")
    parts = sk.get("parts", [])
    if not isinstance(parts, list) or not all(isinstance(x, str) and x for x in parts):
        raise RigError("skin parts must list part names")
    for x in parts:
        if x in owner:
            raise RigError(f"{x} is soft and also rides {owner[x]}: a part is soft or bound to one bone")
    if len(set(parts)) != len(parts):
        raise RigError("skin parts name a part twice")
    if sk.get("deform", "lbs") not in SKIN_DEFORMS:
        raise RigError(f"skin deform must be one of {', '.join(SKIN_DEFORMS)}")
    cells = sk.get("cells", 48)
    if not isinstance(cells, int) or isinstance(cells, bool) or not 8 <= cells <= 256:
        raise RigError("skin cells must be a whole number from 8 to 256")
    limit = sk.get("limit", 4)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 4:
        raise RigError("skin limit must be 1 to 4 influences")
    bones = {b for b, v in bodies.items() if "bone" in v}
    locks = sk.get("locks", [])
    if not isinstance(locks, list) or any(b not in bones for b in locks):
        raise RigError("skin locks must name bones")
    strokes = sk.get("strokes", [])
    if not isinstance(strokes, list) or len(strokes) > MAX_STROKES:
        raise RigError(f"skin strokes must be a list of at most {MAX_STROKES}")
    for i, st in enumerate(strokes):
        what = f"weight stroke {i + 1}"
        if not isinstance(st, dict) or st.get("op") not in SKIN_OPS:
            raise RigError(f"{what}: op must be one of {', '.join(SKIN_OPS)}")
        op = st["op"]
        if op in ("add", "subtract", "replace", "gradient") and st.get("bone") not in bones:
            raise RigError(f"{what}: {op} needs a bone (no bone {st.get('bone')!r})")
        if op in ("add", "subtract", "replace", "blur"):
            _vec(st.get("at"), f"{what}: at")
            if not _num(st.get("radius")) or st["radius"] <= 0:
                raise RigError(f"{what}: radius must be above 0")
        if op == "gradient":
            _vec(st.get("from"), f"{what}: from")
            _vec(st.get("to"), f"{what}: to")
        if op == "mirror" and st.get("from", "+x") not in ("+x", "-x"):
            raise RigError(f"{what}: mirror from +x or -x")
        for k in ("strength", "hardness", "value", "value_from", "value_to"):
            if k in st and (not _num(st[k]) or not 0 <= st[k] <= 1):
                raise RigError(f"{what}: {k} must be 0 to 1")
        if "passes" in st and (not _num(st["passes"]) or not 1 <= st["passes"] <= MAX_PASSES):
            raise RigError(f"{what}: passes must be 1 to {MAX_PASSES}")
    tr = sk.get("transfer")
    if tr is not None:
        if not isinstance(tr, dict) or not isinstance(tr.get("points"), list) or not isinstance(tr.get("weights"), dict):
            raise RigError("skin transfer needs points and weights {bone: [one per point]}")
        n = len(tr["points"])
        if n == 0 or any(not isinstance(v, list) or len(v) != n for v in tr["weights"].values()):
            raise RigError("skin transfer: every bone needs one weight per point")
        for p in tr["points"]:
            _vec(p, "skin transfer: a point")
        for b, v in tr["weights"].items():
            if b not in bones:
                raise RigError(f"skin transfer: no bone {b!r}")
            if not all(_num(x) for x in v):
                raise RigError(f"skin transfer: {b}'s weights must be numbers")


def joint(rig: dict, jid: str) -> dict:
    for j in rig["joints"]:
        if j["id"] == jid:
            return j
    raise RigError(f"no joint {jid!r}; joints are {[j['id'] for j in rig['joints']]}")


def owner_of(rig: dict) -> dict[str, str]:
    """shape -> body."""
    return {s: b for b, spec in rig["bodies"].items() for s in spec["parts"]}


def driven_by(rig: dict) -> dict[str, str]:
    """joint id -> the piston, pin, aim, IK, gear, belt, rack or driver that sets it."""
    out = {}
    for j in rig["joints"]:
        if j["kind"] in ("piston", "pin", "aim"):
            out.update({s: j["id"] for s in j.get("solves") or []})
        elif j["kind"] == "ik":
            if not j.get("fk"):
                out.update({s: j["id"] for s in j["chain"]})
        elif j["kind"] in COUPLINGS:
            out[j["driven"]] = j["id"]
    return out


def has_channel(j: dict) -> bool:
    return j["kind"] in ("hinge", "ball", "slider", "spring", "screw", "piston", "ik")


def free_channels(rig: dict) -> list[str]:
    """Joints whose channel a pose sets (the rest are solved or driven)."""
    d = driven_by(rig)
    out = []
    for j in rig["joints"]:
        if not has_channel(j) or j["id"] in d:
            continue
        if j["kind"] == "piston" and not j.get("solves"):
            continue  # a passive piston follows the bodies it joins
        if j["kind"] == "ik" and j.get("fk"):
            continue  # an IK chain switched to FK: its joints are posed one by one
        out.append(j["id"])
    return out


def rest_value(j: dict, rest_length: float | None = None):
    if j["kind"] == "ball":
        return [0.0, 0.0, 0.0]
    if j["kind"] == "piston":
        return float(rest_length or 0.0)
    if j["kind"] == "ik":
        return [float(v) for v in j["end"]["point"]]
    return 0.0


def default_limits(j: dict, rest_length: float | None = None) -> tuple[float, float]:
    if j.get("limits") is not None:
        return float(j["limits"][0]), float(j["limits"][1])
    k = j["kind"]
    if k in ("hinge", "screw"):
        return -180.0, 180.0
    if k == "ball":
        return -90.0, 90.0
    if k in ("slider", "spring"):
        return -1.0e9, 1.0e9
    if k == "piston":
        L = float(rest_length or 0.0)
        return 0.7 * L, 1.4 * L
    return -1.0e9, 1.0e9


def bones(rig: dict) -> dict[str, dict]:
    """bone name -> its ``{"head", "tail"}`` (bodies that are bones)."""
    return {b: spec["bone"] for b, spec in rig["bodies"].items() if "bone" in spec}


def iks(rig: dict) -> list[dict]:
    return [j for j in rig["joints"] if j["kind"] == "ik"]


def counts(rig: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for j in rig["joints"]:
        out[j["kind"]] = out.get(j["kind"], 0) + 1
    return out
