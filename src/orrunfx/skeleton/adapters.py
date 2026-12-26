# SPDX-License-Identifier: GPL-3.0-or-later
"""Adapters: every skeleton source onto the one schema, with nothing regenerated or reshaped.

Sources are duck-typed (no character core import): anything with ``joints``, ``parents`` and ``bind`` is a skeleton;
anything with ``skeleton`` and ``joint_specs`` is a character (the character core's ``Character``: Z-Anatomy bone chains,
muscles with via points, ligaments, organs, joint DOFs with limits). Side comes from the source's own naming
convention, decided here once and stored as the joint's ``side``:

* MHR: ``l_`` / ``r_`` prefix (``l_uparm``);
* Anny / MakeHuman / Blender: ``.L`` / ``.R`` suffix (``upperarm01.L``), also ``_L`` / ``_R``;
* BVH / Mixamo: ``Left`` / ``Right`` in the name (``LeftArm``, ``mixamorig:RightHand``).
"""

from __future__ import annotations

import re
from functools import partial

import numpy as np

from .schema import Anchor, Attachment, Constraint, Dof, Joint, Skeleton, SkeletonError

CONVENTIONS = ("mhr", "anny", "bvh", "auto")
_SUFFIX = re.compile(r"[._](L|R|l|r)$")


def side_of(name: str, convention: str = "auto") -> tuple[str, str | None]:
    """(side, mirror name) of a joint name under a naming convention."""
    if convention in ("mhr", "auto") and len(name) > 2 and name[:2] in ("l_", "r_"):
        s = name[0].upper()
        return s, ("r_" if s == "L" else "l_") + name[2:]
    if convention in ("anny", "auto"):
        m = _SUFFIX.search(name)
        if m:
            s = m.group(1).upper()
            o = "R" if s == "L" else "L"
            o = o if m.group(1).isupper() else o.lower()
            return s, name[: m.start(1)] + o
    if convention in ("bvh", "auto"):
        for a, b in (("Left", "Right"), ("Right", "Left")):
            if a in name:
                return a[0], name.replace(a, b, 1)
    return "C", None


def _sides(names: list[str], convention: str) -> dict[str, tuple[str, str | None]]:
    out = {}
    have = set(names)
    for n in names:
        s, m = side_of(n, convention)
        out[n] = (s, m if m in have else None) if s != "C" else ("C", None)
    return out


def from_arrays(joints, parents, bind, convention: str = "auto", name: str = "skeleton", source: str = "",
                dofs: dict[str, list[Dof]] | None = None, roles: dict[str, str] | None = None) -> Skeleton:  # fmt: skip
    """A schema skeleton from joint names, parent indices and (J, 4, 4) world bind matrices."""
    if convention not in CONVENTIONS:
        raise SkeletonError(f"convention must be one of {CONVENTIONS}")
    joints = list(joints)
    bind = np.asarray(bind, np.float64)
    sides = _sides(joints, convention)
    out = []
    for i, n in enumerate(joints):
        s, m = sides[n]
        props = {"mirror": m} if m else {}
        out.append(Joint(n, int(parents[i]), bind[i], list((dofs or {}).get(n, [])), side=s,
                         role=(roles or {}).get(n, "other"), props=props))  # fmt: skip
    return Skeleton(out, name=name, source=source)


def from_skeleton(sk, convention: str = "auto", name: str = "skeleton", source: str = "") -> Skeleton:
    """From any object with ``joints``, ``parents`` and ``bind`` (the character core's ``Skeleton``, MHR, Anny, USD)."""
    return from_arrays(sk.joints, sk.parents, sk.bind, convention, name, source)


def dof_of_spec(d) -> Dof:
    """a character core ``Dof`` (name, axis, min_deg, max_deg, rest_deg) as a schema Dof (same numbers)."""
    return Dof(d.name, tuple(d.axis), float(d.min_deg), float(d.max_deg), float(getattr(d, "rest_deg", 0.0)))


def _collarbones(own: type, share: float, skel: Skeleton, R: np.ndarray) -> np.ndarray:
    """Turns with the collarbones raised by the character's own kind of skeleton."""
    js = skel.joints
    return own([j.name for j in js], [j.parent for j in js], np.array([j.bind for j in js]), share).settle(R)


def from_character(ch, convention: str = "auto", with_anatomy: bool = True) -> Skeleton:
    """a character core ``Character`` (e.g. ``zanatomy_body()``): its skeleton, joint DOFs and limits, and, with
    ``with_anatomy``, its bone chains, extra bone segments, muscles (origin, via, insertion), ligaments and organs
    as attachments, every offset copied as stored (bind frame of its joint)."""
    sk = ch.skeleton
    specs = {s.joint: s for s in getattr(ch, "joint_specs", []) or []}
    dofs = {j: [dof_of_spec(d) for d in s.dofs] for j, s in specs.items()}
    roles = {j: s.role for j, s in specs.items()}
    out = from_arrays(sk.joints, sk.parents, sk.bind, convention, getattr(ch, "name", "character"),
                      getattr(ch, "source", ""), dofs, roles)  # fmt: skip
    if getattr(sk, "collar", 0.0):
        out.settle = partial(_collarbones, type(sk), sk.collar)
    for j, s in specs.items():
        if getattr(s, "bone_radius", None) is not None:
            out.joint(j).props["bone_radius"] = float(s.bone_radius)
    if not with_anatomy:
        return out
    atts: list[Attachment] = []
    for j, s in specs.items():
        for k, (pts, rad) in enumerate(getattr(s, "bone_chains", []) or []):
            atts.append(Attachment(f"bone:{j}:{k}", "bone", [Anchor(j, np.asarray(pts))], np.asarray(rad),
                                   {"chain": k}))  # fmt: skip
        for k, (a, b) in enumerate(getattr(s, "extra_segments", []) or []):
            atts.append(Attachment(f"bone_segment:{j}:{k}", "bone", [Anchor(j, np.array([a, b]))], None,
                                   {"segment": k}))  # fmt: skip
    for m in getattr(ch, "muscles", []) or []:
        anchors = [Anchor(m.origin_joint, np.asarray(m.origin_offset))]
        anchors += [Anchor(jn, np.asarray(off)) for jn, off in m.via]
        anchors.append(Anchor(m.insertion_joint, np.asarray(m.insertion_offset)))
        data = {"profile": m.profile, "radii": np.asarray(m.radii).tolist(), "blend_radius": float(m.blend_radius),
                "group": m.group, "tendon_fraction": float(m.tendon_fraction),
                "fibre_fraction": m.fibre_fraction, "rest_volume": m.rest_volume, "via": len(m.via)}  # fmt: skip
        atts.append(Attachment(f"muscle:{m.name}", "muscle", anchors, None, data))
    for lg in getattr(ch, "ligaments", []) or []:
        anchors = [Anchor(lg.joint_a, np.asarray(lg.offset_a))]
        anchors += [Anchor(jn, np.asarray(off)) for jn, off in lg.via]
        anchors.append(Anchor(lg.joint_b, np.asarray(lg.offset_b)))
        data = {"slack": float(lg.slack), "give": float(lg.give), "stiffness": float(lg.stiffness),
                "ligament_kind": lg.kind, "via": len(lg.via)}  # fmt: skip
        atts.append(Attachment(f"ligament:{lg.name}", "ligament", anchors, None, data))
    for o in getattr(ch, "organs", []) or []:
        data = {"organ_kind": o.kind, "density": float(o.density), "softness": float(o.softness),
                "blend_radius": float(o.blend_radius)}  # fmt: skip
        atts.append(Attachment(f"organ:{o.name}", "organ", [Anchor(o.joint, np.asarray(o.points))],
                               np.asarray(o.radii), data))  # fmt: skip
    out.attachments = atts
    out.validate()
    return out


def from_rig_spec(spec: dict, name: str = "rig") -> Skeleton:
    """A mechanical rig spec (``orrunfx.rig.spec``: ``{"bodies": {...}, "joints": [...]}``) with an explicit
    body-to-joint mapping: every body is a schema joint ``<body>`` whose bind sits at the anchor of the tree joint
    that holds it (a bone's head; the origin for a body held by the world), axes as the rig's rest frame. The tree
    joint's channel becomes that schema joint's DOF (hinge/screw: one turn; ball: x, y, z; slider/spring: one
    slide; fixed: none) with its limits; ``props`` keeps ``{"body": id, "rig_joint": id, "kind": kind}``. Loop
    joints (piston, pin, aim, ik) and couplings (gear, belt, rack, driver) stay constraints naming bodies."""
    bodies = spec.get("bodies", {}) or {}
    jdefs = list(spec.get("joints", []) or [])
    tree = ("fixed", "hinge", "ball", "slider", "spring", "screw")
    holder: dict[str, dict] = {}
    for jd in jdefs:
        if jd.get("kind") in tree and jd.get("child") in bodies:
            holder.setdefault(jd["child"], jd)
    order: list[str] = []
    seen: set[str] = set()

    def visit(b: str, stack=()):
        if b in seen:
            return
        if b in stack:
            raise SkeletonError(f"rig bodies form a loop through tree joints at {b!r}")
        jd = holder.get(b)
        if jd is not None and jd.get("parent") in bodies:
            visit(jd["parent"], (*stack, b))
        seen.add(b)
        order.append(b)

    for b in bodies:
        visit(b)
    index = {b: i for i, b in enumerate(order)}
    joints = []
    for b in order:
        bd = bodies[b] or {}
        jd = holder.get(b)
        props: dict = {"body": b}
        if "bone" in bd:
            props["bone"] = {k: [float(x) for x in v] for k, v in bd["bone"].items() if k in ("head", "tail")}
        at = np.zeros(3)
        dofs: list[Dof] = []
        par = -1
        if jd is not None:
            par = index.get(jd.get("parent"), -1)
            props.update(rig_joint=jd.get("id"), kind=jd.get("kind"))
            at = np.asarray(jd.get("anchor", props.get("bone", {}).get("head", (0.0, 0.0, 0.0))), np.float64)
            kind, jid = jd["kind"], str(jd.get("id"))
            lim = jd.get("limits")
            axis = tuple(jd.get("axis", (0.0, 0.0, 1.0)))
            if kind in ("hinge", "screw"):
                lo, hi = (lim[0], lim[1]) if lim else (-180.0, 180.0)
                dofs = [Dof(jid, axis, float(lo), float(hi))]
            elif kind in ("slider", "spring"):
                lo, hi = (lim[0], lim[1]) if lim else (-1e9, 1e9)
                dofs = [Dof(jid, axis, float(lo), float(hi), kind="trans")]
            elif kind == "ball":
                per = lim if lim and isinstance(lim[0], (list, tuple)) else [lim or (-180.0, 180.0)] * 3
                dofs = [Dof(f"{jid}.{a}", (ax[0], ax[1], ax[2]), float(per[k][0]), float(per[k][1]))
                        for k, (a, ax) in enumerate(zip("xyz", np.eye(3).tolist(), strict=True))]  # fmt: skip
        elif "bone" in props:
            at = np.asarray(props["bone"].get("head", (0.0, 0.0, 0.0)), np.float64)
        M = np.eye(4)
        M[:3, 3] = at
        joints.append(Joint(b, par, M, dofs, props=props))
    cons = []
    for jd in jdefs:
        if jd.get("kind") in tree and holder.get(jd.get("child")) is jd:
            continue
        names = []
        for k in ("parent", "child", "body"):
            if jd.get(k) in bodies:
                names.append(jd[k])
        for k in ("a", "b", "end", "target", "pole"):
            v = jd.get(k)
            if isinstance(v, dict) and v.get("body") in bodies:
                names.append(v["body"])
        kind = jd.get("kind")
        ck = kind if kind in ("piston", "pin", "aim", "ik", "gear", "driver") else "other"
        cons.append(Constraint(str(jd.get("id")), ck, list(dict.fromkeys(names)), {"rig": dict(jd)}))
    return Skeleton(joints, constraints=cons, name=name, source="rig spec")


def from_bvh(clip, convention: str = "bvh") -> Skeleton:
    """A BVH clip's hierarchy (the character core's ``rig.bvh.Clip``-like: ``names`` (or ``joints``), ``parents``, ``offsets``):
    bind is the offsets accumulated with no rotation (BVH's rest)."""
    names = list(getattr(clip, "names", None) or clip.joints)
    parents = list(clip.parents)
    offs = np.asarray(clip.offsets, np.float64)
    bind = np.tile(np.eye(4), (len(parents), 1, 1))
    for i, p in enumerate(parents):
        bind[i, :3, 3] = offs[i] if p < 0 else bind[p, :3, 3] + offs[i]
    return from_arrays(names, parents, bind, convention, "bvh", "bvh")
