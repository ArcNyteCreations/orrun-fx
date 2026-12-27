# SPDX-License-Identifier: GPL-3.0-or-later
"""Body plans: a skeleton, its joints' degrees of freedom and its bones for any body.

A plan is plain data (JSON-able): a list of joints, each with a parent, a rest position, a
role, a kind of motion (``dofs``), a girth (how thick the flesh around its bone is) and
whether it is the left half of a mirrored pair. Templates (``biped``, ``quadruped``,
``hexapod``, ``winged``, ``serpent``, ``centaur``) are functions that return such a plan,
so a custom creature is the same thing written by hand or edited from a template.

``build_plan`` turns a plan into a ``Character``: skeleton, joint specs, bones (round
cones), muscles grown by :mod:`orrunfx.character.core.rig.automuscle`, and a skin extracted from the
field body with smooth bone weights. Everything is in the package conventions: metres,
Z up, the character faces -Y, its left is +X. Joint bind frames are the identity rotation,
so degree-of-freedom axes are world axes at rest.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..anatomy import Dof, FatLayer, JointSpec, Organ
from ..package import Body, Character
from ..skeleton import Skeleton, mirror_name

FRONT = np.array([0.0, -1.0, 0.0])
X = np.array([1.0, 0.0, 0.0])

# Degrees of freedom by kind: (name, axis, min, max). Axes: "h" = hinge axis, "s" = side axis
# (bone direction x hinge), "d" = along the bone (twist). Degrees from the rest pose.
KINDS: dict[str, list[tuple[str, str, float, float]]] = {
    "none": [],
    "ball": [("flex", "h", -40.0, 110.0), ("abduct", "s", -30.0, 45.0), ("twist", "d", -35.0, 35.0)],
    "hinge": [("flex", "h", 0.0, 130.0)],
    "wrist": [("flex", "h", -50.0, 50.0), ("deviate", "s", -20.0, 25.0)],
    "girdle": [("elevate", "h", -10.0, 25.0), ("protract", "s", -15.0, 15.0)],
    "spine": [("flex", "h", -15.0, 15.0), ("bend", "s", -12.0, 12.0), ("twist", "d", -10.0, 10.0)],
    "neck": [("flex", "h", -35.0, 35.0), ("bend", "s", -30.0, 30.0), ("twist", "d", -40.0, 40.0)],
    "tail": [("lift", "h", -25.0, 25.0), ("swing", "s", -30.0, 30.0)],
    "serpent": [("lift", "h", -10.0, 10.0), ("swing", "s", -25.0, 25.0), ("twist", "d", -5.0, 5.0)],
    "digit": [("flex", "h", -20.0, 80.0)],
    "jaw": [("open", "h", 0.0, 35.0)],
    "wing": [("fold", "h", -30.0, 100.0), ("flap", "s", -50.0, 50.0), ("twist", "d", -30.0, 30.0)],
}


@dataclass
class Plan:
    """A body plan as data, and what ``build_plan`` made of it."""

    name: str
    joints: list[dict]  # {name, parent, pos, role, dofs, girth, mirror?, hinge?, ranges?, bone_radius?}
    character: Character | None = None
    girth: dict[str, float] = field(default_factory=dict)  # joint -> flesh radius around its bone, metres
    main_child: dict[str, str] = field(default_factory=dict)  # joint -> the child its bone points to

    def to_json(self) -> dict:
        return {"name": self.name, "joints": copy.deepcopy(self.joints)}


# ---------------------------------------------------------------- templates
def _j(name, parent, pos, role="other", dofs="none", girth=0.03, **kw) -> dict:
    return {
        "name": name,
        "parent": parent,
        "pos": [float(v) for v in pos],
        "role": role,
        "dofs": dofs,
        "girth": float(girth),
        **kw,
    }


def _chain(names, parent, points, role, dofs, girths, **kw) -> list[dict]:
    out = []
    for i, (n, p) in enumerate(zip(names, points, strict=True)):
        g = girths[i] if isinstance(girths, (list, tuple)) else girths
        d = dofs[i] if isinstance(dofs, (list, tuple)) else dofs
        out.append(_j(n, parent if i == 0 else names[i - 1], p, role if isinstance(role, str) else role[i], d, g, **kw))
    return out


def _spine(prefix, start, end, count, role, dofs, girth, parent) -> list[dict]:
    pts = np.linspace(start, end, count)
    names = [f"{prefix}{i + 1:02d}" for i in range(count)]
    return _chain(names, parent, pts, role, dofs, girth)


def _scaled(joints: list[dict], s: float) -> list[dict]:
    for j in joints:
        j["pos"] = [v * s for v in j["pos"]]
        j["girth"] *= s
        if "bone_radius" in j:
            j["bone_radius"] *= s
    return joints


def _biped_upper(chest: str, z: float, y: float = 0.0, s_arm: float = 1.0) -> list[dict]:
    """Neck, head, jaw and left arm on a chest at height ``z``."""
    out = [
        _j("neck01", chest, (0, y, z + 0.16), "neck", "neck", 0.05),
        _j("head", "neck01", (0, y, z + 0.27), "neck", "neck", 0.06, bone_radius=0.07),
        _j("head_end", "head", (0, y - 0.02, z + 0.45)),
        _j("jaw", "head", (0, y - 0.03, z + 0.26), "jaw", "jaw", 0.025, hinge=[1, 0, 0]),
        _j("jaw_end", "jaw", (0, y - 0.11, z + 0.22)),
    ]
    sh = np.array([0.17, y, z + 0.1])
    down = np.array([np.sin(np.radians(45)), 0.0, -np.cos(np.radians(45))])
    elbow = sh + 0.29 * s_arm * down
    wrist = elbow + 0.26 * s_arm * down
    out += [
        _j("clavicle.L", chest, (0.05, y, z + 0.1), "girdle", "girdle", 0.03, mirror=True, hinge=[0, 1, 0]),
        _j("upperarm.L", "clavicle.L", sh, "shoulder", "ball", 0.05, mirror=True),
        _j("lowerarm.L", "upperarm.L", elbow, "elbow", "hinge", 0.04, mirror=True),
        _j("hand.L", "lowerarm.L", wrist, "wrist", "wrist", 0.03, mirror=True),
        _j("hand_end.L", "hand.L", wrist + 0.1 * s_arm * down, mirror=True),
    ]
    return out


def biped(scale: float = 1.0, spine: int = 3, arm: float = 1.0) -> Plan:
    """Two legs, two arms, upright (a generic biped; not the MHR human)."""
    js = [_j("root", None, (0, 0, 0)), _j("pelvis", "root", (0, 0, 0.95), "spine", "spine", 0.10)]
    js += _spine("spine", (0, 0, 1.06), (0, 0, 1.22), spine, "spine", "spine", 0.10, "pelvis")
    js.append(_j("chest", js[-1]["name"], (0, 0, 1.34), "spine", "spine", 0.11))
    js += _biped_upper("chest", 1.34, 0.0, arm)
    js += [
        _j("thigh.L", "pelvis", (0.09, 0, 0.92), "hip", "ball", 0.07, mirror=True),
        # the knee bends backward (+X hinge), the opposite way to the hip and elbow
        _j("shin.L", "thigh.L", (0.09, 0, 0.50), "knee", "hinge", 0.055, mirror=True, hinge=(1.0, 0.0, 0.0)),
        _j("foot.L", "shin.L", (0.09, 0, 0.08), "ankle", "wrist", 0.035, mirror=True),
        _j("toe.L", "foot.L", (0.09, -0.13, 0.025), "toe", "digit", 0.02, mirror=True),
        _j("toe_end.L", "toe.L", (0.09, -0.20, 0.02), mirror=True),
    ]
    return Plan("Biped", _scaled(js, scale))


def _quad_legs(rear_y, front_y, height, parent_rear, parent_front, girth=1.0) -> list[dict]:
    h = height
    return [
        # hind leg: hip, stifle (knee), hock, paw
        _j("hip.L", parent_rear, (0.10, rear_y, h * 0.92), "hip", "ball", 0.075 * girth, mirror=True),
        _j(
            "stifle.L",
            "hip.L",
            (0.11, rear_y - 0.10, h * 0.55),
            "knee",
            "hinge",
            0.05 * girth,
            mirror=True,
            ranges={"flex": [-60, 60]},
        ),
        _j(
            "hock.L",
            "stifle.L",
            (0.11, rear_y + 0.06, h * 0.26),
            "ankle",
            "hinge",
            0.035 * girth,
            mirror=True,
            ranges={"flex": [-60, 60]},
        ),
        _j("hindpaw.L", "hock.L", (0.11, rear_y + 0.03, h * 0.05), "toe", "wrist", 0.025 * girth, mirror=True),
        _j("hindpaw_end.L", "hindpaw.L", (0.11, rear_y - 0.06, 0.01), mirror=True),
        # foreleg: scapula, shoulder, elbow, carpus, paw
        _j(
            "scapula.L",
            parent_front,
            (0.07, front_y + 0.02, h * 1.02),
            "girdle",
            "girdle",
            0.05 * girth,
            mirror=True,
            hinge=[1, 0, 0],
        ),
        _j("shoulder.L", "scapula.L", (0.10, front_y - 0.06, h * 0.80), "shoulder", "ball", 0.065 * girth, mirror=True),
        _j(
            "elbow.L",
            "shoulder.L",
            (0.10, front_y + 0.02, h * 0.52),
            "elbow",
            "hinge",
            0.045 * girth,
            mirror=True,
            ranges={"flex": [-60, 60]},
        ),
        _j(
            "carpus.L",
            "elbow.L",
            (0.10, front_y, h * 0.16),
            "wrist",
            "hinge",
            0.03 * girth,
            mirror=True,
            ranges={"flex": [-60, 60]},
        ),
        _j("forepaw.L", "carpus.L", (0.10, front_y - 0.01, h * 0.04), "toe", "wrist", 0.025 * girth, mirror=True),
        _j("forepaw_end.L", "forepaw.L", (0.10, front_y - 0.09, 0.01), mirror=True),
    ]


def quadruped(scale: float = 1.0, tail: int = 5, neck: int = 2, length: float = 1.0) -> Plan:
    """Four legs, horizontal spine, neck, head, jaw and a tail (dog to horse, by proportions)."""
    L = length
    h = 0.66
    js = [_j("root", None, (0, 0, 0)), _j("pelvis", "root", (0, 0.40 * L, h), "spine", "spine", 0.10)]
    js += _spine("spine", (0, 0.22 * L, h + 0.01), (0, 0.0, h + 0.02), 2, "spine", "spine", 0.10, "pelvis")
    js.append(_j("chest", "spine02", (0, -0.20 * L, h + 0.02), "spine", "spine", 0.11))
    ny = -0.20 * L
    neck_pts = [(0, ny - 0.10 * (i + 1), h + 0.12 * (i + 1)) for i in range(neck)]
    js += _chain([f"neck{i + 1:02d}" for i in range(neck)], "chest", neck_pts, "neck", "neck", 0.05)
    hy, hz = neck_pts[-1][1] - 0.08, neck_pts[-1][2] + 0.06
    js += [
        _j("head", f"neck{neck:02d}", (0, hy, hz), "neck", "neck", 0.06, bone_radius=0.05),
        _j("head_end", "head", (0, hy - 0.22, hz - 0.03)),
        _j("jaw", "head", (0, hy - 0.02, hz - 0.05), "jaw", "jaw", 0.025, hinge=[1, 0, 0]),
        _j("jaw_end", "jaw", (0, hy - 0.20, hz - 0.08)),
    ]
    if tail:
        tail_pts = [(0, 0.40 * L + 0.10 * (i + 1), h - 0.04 * (i + 1)) for i in range(tail)]
        js += _chain(
            [f"tail{i + 1:02d}" for i in range(tail)],
            "pelvis",
            tail_pts,
            "tail",
            "tail",
            list(np.linspace(0.035, 0.015, tail)),
        )
        js.append(_j("tail_end", f"tail{tail:02d}", (0, tail_pts[-1][1] + 0.08, tail_pts[-1][2] - 0.02)))
    js += _quad_legs(0.40 * L, -0.20 * L, h, "pelvis", "chest")
    return Plan("Quadruped", _scaled(js, scale))


def hexapod(scale: float = 1.0) -> Plan:
    """Six splayed legs on a three-part body with a head (an insect-like walker)."""
    h = 0.35
    js = [
        _j("root", None, (0, 0, 0)),
        _j("abdomen", "root", (0, 0.35, h), "spine", "spine", 0.09),
        _j("thorax", "abdomen", (0, 0.05, h + 0.01), "spine", "spine", 0.08),
        _j("prothorax", "thorax", (0, -0.20, h + 0.02), "spine", "spine", 0.07),
        _j("head", "prothorax", (0, -0.36, h + 0.04), "neck", "neck", 0.05, bone_radius=0.045),
        _j("head_end", "head", (0, -0.50, h + 0.03)),
        _j("abdomen_end", "abdomen", (0, 0.62, h - 0.04)),
    ]
    for tag, y, par in (("front", -0.20, "prothorax"), ("mid", 0.05, "thorax"), ("hind", 0.30, "abdomen")):
        js += [
            _j(
                f"coxa_{tag}.L",
                par,
                (0.08, y, h - 0.02),
                "hip",
                "ball",
                0.035,
                mirror=True,
                ranges={"flex": [-35, 35], "abduct": [-25, 25], "twist": [-20, 20]},
            ),
            _j(
                f"femur_{tag}.L",
                f"coxa_{tag}.L",
                (0.30, y, h + 0.15),
                "knee",
                "hinge",
                0.03,
                mirror=True,
                ranges={"flex": [-50, 50]},
            ),
            _j(
                f"tibia_{tag}.L",
                f"femur_{tag}.L",
                (0.48, y, 0.04),
                "ankle",
                "hinge",
                0.022,
                mirror=True,
                ranges={"flex": [-50, 50]},
            ),
            _j(
                f"tarsus_{tag}.L",
                f"tibia_{tag}.L",
                (0.56, y, 0.01),
                "toe",
                "digit",
                0.015,
                mirror=True,
                ranges={"flex": [-30, 30]},
            ),
            _j(f"tarsus_{tag}_end.L", f"tarsus_{tag}.L", (0.62, y, 0.0), mirror=True),
        ]
    return Plan("Hexapod", _scaled(js, scale))


def winged(scale: float = 1.0, fingers: int = 3) -> Plan:
    """A biped with a pair of wing arms on its upper back (fingers carry the membrane, phase A4)."""
    p = biped(1.0)
    js = p.joints
    root = np.array([0.06, 0.10, 1.40])
    sh = np.array([0.16, 0.13, 1.46])
    el = np.array([0.52, 0.17, 1.52])
    wr = np.array([0.92, 0.17, 1.46])
    js += [
        _j("wingroot.L", "chest", root, "girdle", "girdle", 0.035, mirror=True, hinge=[0, 1, 0]),
        _j("wing.L", "wingroot.L", sh, "wing", "wing", 0.05, mirror=True, hinge=[0, 0, 1]),
        _j("wingfore.L", "wing.L", el, "wing", "hinge", 0.035, mirror=True, hinge=[0, 0, 1], ranges={"flex": [0, 140]}),
        _j("winghand.L", "wingfore.L", wr, "wing", "wrist", 0.025, mirror=True, hinge=[0, 0, 1]),
    ]
    for f in range(fingers):
        ang = np.radians(-15 - 30 * f)
        d = np.array([np.cos(ang), -0.25 * np.sin(ang), np.sin(ang)])
        d /= np.linalg.norm(d)
        a = wr + 0.04 * d
        b = a + 0.45 * d
        js += [
            _j(
                f"wingfinger{f + 1}.L",
                "winghand.L",
                a,
                "digit",
                "digit",
                0.015,
                mirror=True,
                hinge=[0, 0, 1],
                ranges={"flex": [-10, 60]},
            ),
            _j(f"wingfinger{f + 1}_end.L", f"wingfinger{f + 1}.L", b, mirror=True),
        ]
    return Plan("Winged", _scaled(js, scale))


def serpent(scale: float = 1.0, segments: int = 20, length: float = 3.0) -> Plan:
    """A legless body of many spine segments, lying along -Y, with a head and jaw."""
    z = 0.08
    step = length / (segments + 1)
    js = [_j("root", None, (0, 0, 0))]
    pts = [(0, length / 2 - step * i, z) for i in range(segments)]
    girth = list(np.interp(np.arange(segments), [0, segments * 0.3, segments - 1], [0.025, 0.06, 0.05]))
    js += _chain([f"body{i + 1:02d}" for i in range(segments)], "root", pts, "spine", "serpent", girth, hinge=[1, 0, 0])
    hy = pts[-1][1] - step
    js += [
        _j("head", f"body{segments:02d}", (0, hy, z + 0.01), "neck", "neck", 0.045, bone_radius=0.035),
        _j("head_end", "head", (0, hy - 0.12, z + 0.01)),
        _j("jaw", "head", (0, hy - 0.01, z - 0.02), "jaw", "jaw", 0.02, hinge=[1, 0, 0]),
        _j("jaw_end", "jaw", (0, hy - 0.11, z - 0.03)),
    ]
    js[1]["parent"] = "root"
    js[1]["dofs"] = "none"  # the tail tip is the start of the chain; the root places it
    return Plan("Serpent", _scaled(js, scale))


def centaur(scale: float = 1.0, tail: int = 4) -> Plan:
    """A quadruped body with an upright torso, arms and head where its neck would be (six limbs)."""
    q = quadruped(1.0, tail=tail, neck=1)
    drop = {"neck01", "head", "head_end", "jaw", "jaw_end"}
    js = [j for j in q.joints if j["name"] not in drop]
    h = 0.66
    js += [
        _j("waist", "chest", (0, -0.32, h + 0.18), "spine", "spine", 0.10),
        _j("torso", "waist", (0, -0.34, h + 0.36), "spine", "spine", 0.10),
        _j("upperchest", "torso", (0, -0.35, h + 0.52), "spine", "spine", 0.11),
    ]
    js += _biped_upper("upperchest", h + 0.52, -0.35)
    return Plan("Centaur", _scaled(js, scale))


TEMPLATES = {
    "biped": biped,
    "quadruped": quadruped,
    "hexapod": hexapod,
    "winged": winged,
    "serpent": serpent,
    "centaur": centaur,
}


def templates() -> dict:
    """Every ready plan: the general ones here and the animals (:mod:`.animals`)."""
    from .animals import TEMPLATES as animals

    return TEMPLATES | animals


def template(name: str, **kw) -> Plan:
    have = templates()
    if name not in have:
        raise KeyError(f"unknown body plan {name!r}; templates: {', '.join(have)}")
    return have[name](**kw)


# ---------------------------------------------------------------- building
def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _mirror_pos(p) -> list[float]:
    return [-p[0], p[1], p[2]]


def _mirror_axis(a) -> np.ndarray:  # a rotation axis is a pseudovector: mirroring in X flips the other two
    return np.array([a[0], -a[1], -a[2]])


def expand_mirrors(joints: list[dict]) -> list[dict]:
    """Add the right half (``.R``) of every joint marked ``mirror``, parents first."""
    out = [dict(j) for j in joints]
    for j in joints:
        if j.get("mirror"):
            r = dict(j)
            r["name"] = mirror_name(j["name"])
            r["parent"] = mirror_name(j["parent"]) if j["parent"] else None
            r["pos"] = [float(v) for v in j["right"]] if j.get("right") else _mirror_pos(j["pos"])
            if "hinge" in j:
                r["hinge"] = _mirror_axis(j["hinge"]).tolist()
            r["mirror_of"] = j["name"]
            out.append(r)
    # order parents before children
    by = {j["name"]: j for j in out}
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        p = by[n]["parent"]
        if p is not None:
            if p not in by:
                raise ValueError(f"joint {n!r} names a parent {p!r} the plan does not have")
            visit(p)
        seen.add(n)
        order.append(by[n])

    for j in out:
        visit(j["name"])
    return order


def joint_frame(plan_joints: list[dict], i: int, main_child: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """(bone direction d, hinge axis h) of joint ``i``: d toward its main child (or away from its
    parent at a leaf), h from the plan or bone x front (x for a bone that points forward)."""
    j = plan_joints[i]
    by = {x["name"]: x for x in plan_joints}
    pos = np.asarray(j["pos"], np.float64)
    c = main_child.get(j["name"])
    if c is not None:
        d = _unit(np.asarray(by[c]["pos"]) - pos)
    elif j["parent"]:
        d = _unit(pos - np.asarray(by[j["parent"]]["pos"]))
    else:
        d = np.array([0.0, 0.0, 1.0])
    if "hinge" in j:
        h = _unit(j["hinge"])
        h = _unit(h - (h @ d) * d) if abs(h @ d) < 0.99 else h
    else:
        h = np.cross(d, FRONT)
        if np.linalg.norm(h) < 0.3:
            h = X.copy()
        h = _unit(h - (h @ d) * d)
    return d, h


def joint_dofs(kind: str, d: np.ndarray, h: np.ndarray, ranges: dict | None = None) -> list[Dof]:
    s = _unit(np.cross(d, h))
    axes = {"h": h, "s": s, "d": d}
    out = []
    for name, ax, lo, hi in KINDS[kind]:
        if ranges and name in ranges:
            lo, hi = ranges[name]
        out.append(Dof(name, tuple(axes[ax].tolist()), float(lo), float(hi)))
    return out


def skeleton_of(plan: Plan) -> tuple[Skeleton, list[JointSpec], dict[str, str], list[dict]]:
    joints = expand_mirrors(plan.joints)
    names = [j["name"] for j in joints]
    if len(set(names)) != len(names):
        raise ValueError("joint names repeat in the plan")
    parents = [names.index(j["parent"]) if j["parent"] else -1 for j in joints]
    main_child: dict[str, str] = {}
    by = {j["name"]: j for j in joints}
    for j in joints:  # the bone points to the first child listed; a centre joint's to its first centre child
        p = j["parent"]
        if not p:
            continue
        centre_parent = abs(by[p]["pos"][0]) < 1e-9
        centre_child = abs(j["pos"][0]) < 1e-9
        cur = main_child.get(p)
        if cur is None or (centre_parent and centre_child and abs(by[cur]["pos"][0]) >= 1e-9):
            main_child[p] = j["name"]
    for j in joints:  # the plan can name it
        if "main_child" in j:
            main_child[j["name"]] = j["main_child"]
    bind = np.stack([np.eye(4)] * len(joints))
    bind[:, :3, 3] = [j["pos"] for j in joints]
    sk = Skeleton(names, parents, bind)
    specs = []
    left_axes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    apart = any(j.get("right") for j in joints)
    turned_round = {j["name"]: j.get("mirror_of") or mirror_name(j["name"]) if j["name"].endswith((".L", ".R")) else j["name"] for j in joints}
    other = [{**j, "name": turned_round[j["name"]], "parent": turned_round.get(j["parent"]), "pos": _mirror_pos(j["pos"]),
              **({"hinge": _mirror_axis(j["hinge"]).tolist()} if "hinge" in j else {})} for j in joints] if apart else []  # fmt: skip
    for i, j in enumerate(joints):
        if j.get("mirror_of") and j["mirror_of"] in left_axes:
            # mirrored dofs: the axis of every degree of freedom is mirrored as a pseudovector
            src = next(s for s in specs if s.joint == j["mirror_of"]).dofs
            if apart:  # the right side was moved by itself: measured as if it were the left, then mirrored
                src = joint_dofs(j.get("dofs", "none"), *joint_frame(other, [x["name"] for x in other].index(j["mirror_of"]), main_child), j.get("ranges"))
            dofs = [Dof(x.name, tuple(_mirror_axis(x.axis).tolist()), x.min_deg, x.max_deg) for x in src]
        else:
            d, h = joint_frame(joints, i, main_child)
            left_axes[j["name"]] = (d, h)
            kind = j.get("dofs", "none")
            if parents[i] < 0 or parents[parents[i]] < 0:
                kind = "none"  # the root places the body; its first bone has nothing to pull from
            dofs = joint_dofs(kind, d, h, j.get("ranges"))
        specs.append(JointSpec(j["name"], j.get("role", "other"), dofs, bone_radius=j.get("bone_radius")))
    return sk, specs, main_child, joints


def default_bone_radius(girth: float, length: float) -> float:
    return float(np.clip(min(0.28 * girth, 0.09 * length + 0.004), 0.003, 0.05))


def build_plan(
    plan: Plan | dict | str,
    muscles: bool = True,
    skin: bool = True,
    voxel: float | None = None,
    ligaments: bool = True,
    **template_kw,
) -> Plan:
    """Make the character of a plan (a ``Plan``, its JSON, or a template name)."""
    if isinstance(plan, str):
        plan = template(plan, **template_kw)
    elif isinstance(plan, dict):
        plan = Plan(plan.get("name", "Creature"), plan["joints"])
    sk, specs, main_child, joints = skeleton_of(plan)
    pos = sk.bind[:, :3, 3]
    girth = {j["name"]: float(j.get("girth", 0.03)) for j in joints}
    # bones: a stick to each child, radius from the girth unless the plan sets it
    for i, spec in enumerate(specs):
        kids = [c for c, p in enumerate(sk.parents) if p == i]
        if spec.bone_radius is None and kids and sk.parents[i] >= 0:  # the root is a placement node
            L = max(float(np.linalg.norm(pos[c] - pos[i])) for c in kids)
            spec.bone_radius = default_bone_radius(girth[sk.joints[i]], L)
    ch = Character(
        plan.name,
        Body(np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.int64)),
        sk,
        [],
        body_model="custom",
        source=f"splatchar body plan {plan.name}",
        joint_specs=specs,
        body_plan="creature",
        fat_layer=FatLayer(default=0.004, skin_blend=0.015),
    )
    ch.organs = trunk_cavities(sk, specs, joints, girth, main_child)
    plan.character, plan.girth, plan.main_child = ch, girth, main_child
    if muscles:
        from .automuscle import grow_muscles

        ch.muscles = grow_muscles(plan)
        from .biarticular import grow_biarticular

        ch.muscles = ch.muscles + grow_biarticular(plan)
    if ligaments:
        from .autoligament import grow_ligaments

        ch.ligaments = grow_ligaments(plan)
    if skin:
        ch.body = skin_from_field(ch, voxel or _voxel_for(girth))
    return plan


CAVITY = 0.62  # body-cavity radius as a share of the trunk's girth


def trunk_cavities(sk, specs, joints, girth, main_child) -> list[Organ]:
    """Soft body-cavity volumes (ribcage, belly, neck, tail core) along the centre line, sized from
    the girth: they give the trunk its bulk under the skin, so a creature is not a bundle of sticks.
    Limbs get their bulk from muscles; the head keeps its skull."""
    pos = sk.bind[:, :3, 3]
    out = []
    spec = {s.joint: s for s in specs}
    for i, name in enumerate(sk.joints):
        c = main_child.get(name)
        if sk.parents[i] < 0 or c is None or abs(pos[i, 0]) > 1e-9:
            continue
        role = spec[name].role
        if role not in ("spine", "neck", "tail") or name == "head" or abs(pos[sk.index(c), 0]) > 1e-9:
            continue
        share = CAVITY if role == "spine" else 0.5
        r0, r1 = share * girth[name], share * girth.get(c, girth[name])
        rb = float(spec[name].bone_radius or 0.0)
        if max(r0, r1) <= rb * 1.2:
            continue
        out.append(
            Organ(
                f"cavity_{name}",
                name,
                np.array([[0.0, 0.0, 0.0], pos[sk.index(c)] - pos[i]]),
                np.array([max(r0, rb * 1.2), max(r1, rb * 1.2)]),
                kind="cavity",
                softness=0.45,
                density=1000.0,
                blend_radius=0.02,
            )
        )
    return out


def _voxel_for(girth: dict[str, float]) -> float:
    g = sorted(v for v in girth.values() if v > 0)
    small = g[len(g) // 5] if g else 0.03
    return float(np.clip(small / 2.5, 0.006, 0.02))


def outer_shell(pts: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The largest connected piece of a quad mesh: the skin, without the little inner shells that
    surface nets makes around pockets between muscles (they would read as holes in the body)."""
    n = len(pts)
    label = np.arange(n)
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    while True:
        m = np.minimum(label[e[:, 0]], label[e[:, 1]])
        new = label.copy()
        np.minimum.at(new, e[:, 0], m)
        np.minimum.at(new, e[:, 1], m)
        new = new[new]  # pointer jumping
        if np.array_equal(new, label):
            break
        label = new
    big = np.bincount(label).argmax()
    keep_v = label == big
    remap = -np.ones(n, np.int64)
    remap[keep_v] = np.arange(keep_v.sum())
    q = remap[quads]
    return pts[keep_v], q[(q >= 0).all(1)]


def skin_from_field(ch: Character, voxel: float, max_joints: int = 4) -> Body:
    """The outer surface of the field body as a quad mesh, weighted to the nearest bones."""
    from ..body import BodyField, surface_nets
    from ..muscles import bone_segments, round_cone_rows
    from .field_eval import RowField

    posed = BodyField(ch).at_pose()
    rf = RowField.outer(posed)
    lo, hi = posed.bounds()
    pts, quads = surface_nets(rf.sdf, lo, hi, voxel, project_fn=rf)
    pts, quads = outer_shell(pts, quads)
    segs = bone_segments(ch)
    if not segs:
        raise ValueError("the plan has no bones")
    a = np.array([s[2] for s in segs])
    b = np.array([s[3] for s in segs])
    ra = np.array([s[4] for s in segs])
    rb = np.array([s[5] for s in segs])
    owner = np.array([s[1] for s in segs])
    D = np.concatenate([round_cone_rows(pts[i : i + 4096], a, b, ra, rb) for i in range(0, len(pts), 4096)])
    J = len(ch.skeleton.joints)
    per_joint = np.full((len(pts), J), np.inf)
    for r in range(len(segs)):
        per_joint[:, owner[r]] = np.minimum(per_joint[:, owner[r]], D[:, r])
    k = min(max_joints, J)
    idx = np.argsort(per_joint, axis=1)[:, :k]
    d = np.take_along_axis(per_joint, idx, 1)
    d0 = d[:, :1]
    falloff = np.maximum(voxel * 2.0, 0.25 * np.maximum(d0, 1e-3) + 0.01)
    w = np.exp(-(((d - d0) / falloff) ** 2))
    w[~np.isfinite(d)] = 0.0
    w /= w.sum(1, keepdims=True)
    return Body(
        pts,
        np.full(len(quads), 4, np.int64),
        quads.reshape(-1).astype(np.int64),
        idx.astype(np.int64),
        w,
        fat_thickness=np.full(len(pts), ch.fat_layer.default if ch.fat_layer else 0.004),
    )
