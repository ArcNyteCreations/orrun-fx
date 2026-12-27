# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's own answers for every bone constraint, written to tests/data/bone_constraints.json.gz (needs ``bpy``). The test
tests/core/test_bone_constraints.py compares ours with them, so it runs where Blender isn't.

    python scripts/blender_bone_constraints.py [cases per kind]"""

import gzip
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

OUT = Path(__file__).parents[1] / "tests" / "data" / "bone_constraints.json.gz"
SPACE = {
    "world": "WORLD",
    "custom": "CUSTOM",
    "pose": "POSE",
    "local_with_parent": "LOCAL_WITH_PARENT",
    "local": "LOCAL",
    "local_owner": "LOCAL_OWNER_ORIENT",
}
MIXES = ("replace", "before_full", "before", "before_split", "after_full", "after", "after_split")
SIDES = ("x", "y", "z", "-x", "-y", "-z")
ORDERS = ("auto", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
BONES = (("root", None, (0, 0, 0), (0.1, 0.05, 0.6), 0.3), ("b", "root", (0.1, 0.05, 0.6), (0.3, -0.1, 1.2), -0.5),
         ("c", "b", (0.3, -0.1, 1.2), (0.25, 0.2, 1.7), 0.9), ("d", "c", (0.25, 0.2, 1.7), (0.3, 0.1, 2.0), 0.0),
         ("t", "root", (-0.5, 0.2, 0.7), (-0.7, 0.3, 1.1), 1.2), ("u", None, (0.8, 0.3, 0.2), (0.9, 0.6, 0.5), 0.4))  # fmt: skip


def rows(M):
    return [[float(x) for x in r] for r in M]


def turned(r, most=1.2):
    return Euler([r.uniform(-most, most) for _ in range(3)])


def scene(r):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    C = bpy.context
    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    C.collection.objects.link(arm)
    C.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n, p, h, t, roll in BONES:
        e = arm.data.edit_bones.new(n)
        e.head, e.tail, e.roll = h, t, roll
        if p:
            e.parent = arm.data.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.matrix_world = Matrix.LocRotScale(
        Vector([r.uniform(-0.5, 0.5) for _ in range(3)]), turned(r), Vector((1, 1, 1))
    )
    E = bpy.data.objects.new("empty", None)
    C.collection.objects.link(E)
    E.matrix_world = Matrix.LocRotScale(
        Vector([r.uniform(-1.5, 1.5) for _ in range(3)]), turned(r), Vector([r.uniform(0.6, 1.6) for _ in range(3)])
    )
    P = bpy.data.objects.new("other", None)
    C.collection.objects.link(P)
    P.matrix_world = Matrix.LocRotScale(Vector([r.uniform(-1.5, 1.5) for _ in range(3)]), turned(r), Vector((1, 1, 1)))
    cu = bpy.data.curves.new("curve", "CURVE")
    cu.dimensions = "3D"
    cu.use_path = True
    cu.twist_mode = "Z_UP"  # as our curves are; Blender's other two depend on where the curve starts
    sp = cu.splines.new("POLY")
    a, b, d = (r.uniform(-0.3, 0.3) for _ in range(3))
    pts = [
        [2.8 * k, 0.5 * math.sin(6.4 * k + a) + b * k, 0.8 * k + d * math.sin(3 * k)]
        for k in (n / 64 for n in range(65))
    ]
    sp.points.add(len(pts) - 1)
    for a, b in zip(sp.points, pts, strict=True):
        a.co = (*b, 1.0)
    crv = bpy.data.objects.new("curve", cu)
    C.collection.objects.link(crv)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=7, radius=0.7, location=(0.2, 0.1, 0.6))
    ball = C.object
    ball.name = "ball"
    bpy.ops.object.modifier_add(type="TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier="Triangulate")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.matrix_basis = Matrix.LocRotScale(
            Vector([r.uniform(-0.15, 0.15) for _ in range(3)]),
            turned(r, 0.9),
            Vector([r.uniform(0.8, 1.25) for _ in range(3)]) if pb.name in ("t", "u") else Vector((1, 1, 1)),
        )
    C.view_layer.update()
    return arm, E, P, crv, ball


def three(r, lo, hi, miss=0.35):
    return [None if r.random() < miss else round(r.uniform(lo, hi), 4) for _ in range(3)]


def some(r):
    s = "".join(a for a in "xyz" if r.random() < 0.7)
    return s or "x"


def settings(kind, r):
    aim = r.choice(({"target": "empty"}, {"bone": "t"}, {"bone": "u"}))
    into, out = r.choice([*SPACE][:5]), r.choice([*SPACE][:5])
    if "bone" in aim and r.random() < 0.3:
        into = "local_owner"
    if "target" in aim and into not in ("custom", "world"):
        into = "world"
    sp = {"target_space": into, "owner_space": out}
    if "custom" in (into, out):
        sp["space_target"] = "other"
    tail = {"head_tail": round(r.random(), 3)} if "bone" in aim else {}
    ow = {k: v for k, v in sp.items() if k != "target_space"}
    if out != "custom":
        ow.pop("space_target", None)
    if kind == "copy_location":
        return {
            **aim,
            **tail,
            **sp,
            "axes": some(r),
            "invert": some(r) if r.random() < 0.4 else "",
            "offset": r.random() < 0.4,
        }
    if kind == "copy_rotation":
        return {
            **aim,
            **sp,
            "axes": some(r),
            "invert": some(r) if r.random() < 0.4 else "",
            "order": r.choice(ORDERS),
            "mix": r.choice(("replace", "add", "before", "after")),
        }
    if kind == "copy_scale":
        return {
            **aim,
            **sp,
            "axes": some(r),
            "power": round(r.uniform(0.3, 2), 3),
            "uniform": r.random() < 0.4,
            "offset": (o := r.random() < 0.5),
            "add": o and r.random() < 0.5,
        }
    if kind == "copy_transforms":
        return {**aim, **tail, **sp, "mix": r.choice(MIXES), "remove_shear": r.random() < 0.5}
    if kind == "limit_distance":
        return {
            **aim,
            **tail,
            **sp,
            "distance": round(r.uniform(0.3, 1.5), 3),
            "limit": r.choice(("inside", "outside", "on_surface")),
        }
    if kind == "limit_location":
        lo = three(r, -0.3, 0.1)
        return {**ow, "min": lo, "max": three(r, 0.1, 0.4)}
    if kind == "limit_rotation":
        lim = [
            None if r.random() < 0.3 else (round(r.uniform(-60, 0), 2), round(r.uniform(0, 60), 2)) for _ in range(3)
        ]
        return {**ow, "min": [x and x[0] for x in lim], "max": [x and x[1] for x in lim], "order": r.choice(ORDERS)}
    if kind == "limit_scale":
        return {**ow, "min": three(r, 0.5, 1.0), "max": three(r, 1.0, 1.1)}
    if kind == "maintain_volume":
        return {
            **ow,
            "free_axis": r.choice("xyz"),
            "mode": r.choice(("strict", "uniform", "single_axis")),
            "volume": round(r.uniform(0.5, 2), 3),
        }
    if kind == "transformation":
        a, b = (r.choice(("location", "rotation", "scale")) for _ in range(2))
        span = {"location": 1.0, "rotation": 70.0, "scale": 1.5}
        v = lambda w, s=1.0: [
            round(r.uniform(-1, 1) * span[w] if w != "scale" else r.uniform(0.5, 1.5), 3) for _ in range(3)
        ]  # noqa: E731
        return {**aim, **sp, "map_from": a, "map_to": b, "extrapolate": r.random() < 0.4, "from_mode": r.choice((*ORDERS, "quaternion", "swing_twist_x", "swing_twist_y", "swing_twist_z")),
                "order": r.choice(ORDERS) if b == "rotation" else "auto", "source": "".join(r.choice("xyz") for _ in range(3)), "from_min": (lo := v(a)), "from_max": [round(x + r.uniform(0.2, 1) * (span[a] if a != "scale" else 1), 3) for x in lo], "to_min": v(b), "to_max": v(b),
                "mix": r.choice({"location": ("add", "replace"), "rotation": ("add", "replace", "before", "after"), "scale": ("replace", "multiply")}[b])}  # fmt: skip
    if kind == "clamp_to":
        return {"target": "curve", "main_axis": r.choice(("auto", "x", "y", "z")), "cyclic": r.random() < 0.4}
    if kind == "damped_track":
        return {**aim, **tail, "track_axis": r.choice(SIDES)}
    if kind == "locked_track":
        k = r.choice(SIDES)
        return {**aim, **tail, "track_axis": k, "lock_axis": r.choice([a for a in "xyz" if a != k[-1]])}
    if kind == "track_to":
        k = r.choice(SIDES)
        return {
            **aim,
            **tail,
            **sp,
            "track_axis": k,
            "up_axis": r.choice([a for a in "xyz" if a != k[-1]]),
            "target_z": r.random() < 0.5,
        }
    if kind == "stretch_to":
        return {**aim, **tail, "rest_length": r.choice((0.3, 0.5, 1.1)), "volume": r.choice(("xz", "x", "z", "none")), "keep_axis": r.choice(("swing", "x", "z")),
                "bulge": round(r.uniform(0.3, 2), 2), "bulge_min": r.choice((None, 0.6, 0.9)), "bulge_max": r.choice((None, 1.2, 2.0)), "bulge_smooth": r.choice((0.0, 0.5, 1.0))}  # fmt: skip
    if kind == "ik":
        return {**aim, "chain": 2, "pole": "other", "pole_angle": 0.0, "stretch": False}
    if kind == "spline_ik":
        return {"target": "curve", "chain": r.choice((2, 3)), "even": r.random() < 0.3, "chain_offset": r.random() < 0.3, "curve_radius": r.random() < 0.5,
                "length_mode": r.choice(("fit_curve", "original", "none")), "thickness": r.choice(("none", "original", "inverse", "volume")),
                "original_scale": r.random() < 0.5, "bulge": round(r.uniform(0.5, 1.5), 2)}  # fmt: skip
    if kind == "armature":
        return {
            "targets": [
                {"bone": "t", "weight": round(r.uniform(0.2, 1), 2)},
                {"bone": "u", "weight": round(r.uniform(0.2, 1), 2)},
            ],
            "keep_volume": r.random() < 0.5,
        }
    if kind == "child_of":
        full = r.random() < 0.3
        inv = Matrix.LocRotScale(Vector([r.uniform(-1, 1) for _ in range(3)]), turned(r), Vector((1, 1, 1)))
        return {
            **aim,
            "location": "xyz" if full else some(r),
            "rotation": "xyz" if full else some(r),
            "scale": "xyz" if full else some(r),
            "inverse": rows(inv),
        }
    if kind == "floor":
        return {
            **aim,
            **sp,
            "side": r.choice(SIDES),
            "gap": round(r.uniform(-0.3, 0.3), 3),
            "use_rotation": r.random() < 0.5,
        }
    if kind == "follow_path":
        k = r.choice(SIDES)
        return {
            "target": "curve",
            "offset_factor": round(r.random(), 3),
            "follow_curve": r.random() < 0.6,
            "forward_axis": k,
            "up_axis": r.choice([a for a in "xyz" if a != k[-1]]),
            "curve_radius": r.random() < 0.5,
        }
    if kind == "pivot":
        return {
            **(aim if r.random() < 0.6 else {}),
            "offset": [round(r.uniform(-0.3, 0.3), 3) for _ in range(3)],
            "relative": r.random() < 0.5,
            "when": r.choice(("always", *SIDES)),
        }
    if kind == "shrinkwrap":
        return {"target": "ball", "how": r.choice(("nearest", "project", "vertex", "smooth")), "side": r.choice(("on", "inside", "outside", "outside_surface", "above")),
                "distance": r.choice((0.0, 0.1, 0.25)), "axis": r.choice(SIDES), "axis_space": "local",  # in the others Blender turns a bone's axis by the pose twice, so it is not the axis they name
                "both_ways": r.random() < 0.6, "cull": r.choice(("off", "off", "front", "back")), "align": r.random() < 0.4, "track_axis": r.choice(SIDES)}  # fmt: skip
    raise KeyError(kind)


def put(arm, pb, kind, s, things):
    ty = {"transformation": "TRANSFORM"}.get(kind, kind.upper())
    c = pb.constraints.new(ty)

    def aim(name, bone, a="target", b="subtarget"):
        if bone:
            setattr(c, a, arm)
            setattr(c, b, bone)
        elif name:
            setattr(c, a, things[name])

    if kind != "armature":
        aim(s.get("target"), s.get("bone"))
    for k, a in (("target_space", "target_space"), ("owner_space", "owner_space")):
        if k in s:
            setattr(c, a, SPACE[s[k]])
    if s.get("space_target"):
        c.space_object = things[s["space_target"]]
    for k, v in s.items():
        up = v.upper() if isinstance(v, str) else v
        if k in ("target", "bone", "target_space", "owner_space", "space_target"):
            continue
        track = lambda x: f"TRACK_{'NEGATIVE_' if x[0] == '-' else ''}{x[-1].upper()}"  # noqa: E731
        if k == "axes":
            for a in "xyz":
                setattr(c, f"use_{a}", a in v)
        elif k == "invert":
            for a in "xyz":
                setattr(c, f"invert_{a}", a in v)
        elif k == "head_tail":
            c.head_tail = v
        elif k == "offset" and kind != "pivot":
            c.use_offset = v
        elif k == "order":
            setattr(c, "to_euler_order" if kind == "transformation" else "euler_order", up)
        elif k == "mix" and kind == "transformation":
            setattr(c, {"location": "mix_mode", "rotation": "mix_mode_rot", "scale": "mix_mode_scale"}[s["map_to"]], up)
        elif k == "mix":
            c.mix_mode = up
        elif k == "power":
            c.power = v
        elif k == "uniform":
            c.use_make_uniform = v
        elif k == "add":
            c.use_add = v
        elif k == "remove_shear":
            c.remove_target_shear = v
        elif k == "distance":
            c.distance = v
        elif k == "limit" and kind == "limit_distance":
            c.limit_mode = {
                "inside": "LIMITDIST_INSIDE",
                "outside": "LIMITDIST_OUTSIDE",
                "on_surface": "LIMITDIST_ONSURFACE",
            }[v]
        elif k in ("min", "max"):
            for a, x in zip("xyz", v, strict=True):
                if x is not None:
                    if kind == "limit_rotation":
                        setattr(c, f"use_limit_{a}", True)
                    else:
                        setattr(c, f"use_{k}_{a}", True)
                    setattr(c, f"{k}_{a}", math.radians(x) if kind == "limit_rotation" else x)
        elif k == "free_axis":
            c.free_axis = f"SAMEVOL_{up}"
        elif k == "mode":
            c.mode = up
        elif k == "volume":
            c.volume = (
                {"xz": "VOLUME_XZX", "x": "VOLUME_X", "z": "VOLUME_Z", "none": "NO_VOLUME"}[v]
                if kind == "stretch_to"
                else v
            )
        elif k in ("map_from", "map_to"):
            setattr(c, k, up)
        elif k == "extrapolate":
            c.use_motion_extrapolate = v
        elif k == "from_mode":
            c.from_rotation_mode = up
        elif k == "source":
            for a, x in zip("xyz", v, strict=True):
                setattr(c, f"map_to_{a}_from", x.upper())
        elif k in ("from_min", "from_max", "to_min", "to_max"):
            w = s["map_from" if k.startswith("from") else "map_to"]
            for a, x in zip("xyz", v, strict=True):
                setattr(
                    c,
                    f"{k}_{a}" + {"location": "", "rotation": "_rot", "scale": "_scale"}[w],
                    math.radians(x) if w == "rotation" else x,
                )
        elif k == "main_axis":
            c.main_axis = f"CLAMPTO_{up}"
        elif k == "cyclic":
            c.use_cyclic = v
        elif k == "track_axis":
            c.track_axis = track(v)
        elif k == "lock_axis":
            c.lock_axis = f"LOCK_{up}"
        elif k == "up_axis":
            c.up_axis = f"UP_{up}"
        elif k == "target_z":
            c.use_target_z = v
        elif k == "rest_length":
            c.rest_length = v
        elif k == "keep_axis":
            c.keep_axis = {"swing": "SWING_Y", "x": "PLANE_X", "z": "PLANE_Z"}[v]
        elif k in ("bulge", "bulge_smooth"):
            setattr(c, k, v)
        elif k in ("bulge_min", "bulge_max"):
            if v is not None:
                setattr(c, k, v)
                setattr(c, f"use_{k}", True)
        elif k == "chain":
            c.chain_count = v
        elif k == "pole":
            c.pole_target = things[v]
        elif k == "stretch":
            c.use_stretch = v
        elif k == "even":
            c.use_even_divisions = v
        elif k == "chain_offset":
            c.use_chain_offset = v
        elif k == "curve_radius":
            c.use_curve_radius = v
        elif k == "length_mode":
            c.y_scale_mode = {"fit_curve": "FIT_CURVE", "original": "BONE_ORIGINAL", "none": "NONE"}[v]
        elif k == "thickness":
            c.xz_scale_mode = {
                "none": "NONE",
                "original": "BONE_ORIGINAL",
                "inverse": "INVERSE_PRESERVE",
                "volume": "VOLUME_PRESERVE",
            }[v]
        elif k == "original_scale":
            c.use_original_scale = v
        elif k == "targets":
            for t in v:
                x = c.targets.new()
                x.target, x.subtarget, x.weight = arm, t["bone"], t["weight"]
        elif k == "keep_volume":
            c.use_deform_preserve_volume = v
        elif k in ("location", "rotation", "scale"):
            for a in "xyz":
                setattr(c, f"use_{k}_{a}", a in v)
        elif k == "inverse":
            c.inverse_matrix = Matrix(v)
        elif k == "side" and kind == "floor":
            c.floor_location = track(v).replace("TRACK", "FLOOR")
        elif k == "gap":
            c.offset = v
        elif k == "use_rotation":
            c.use_rotation = v
        elif k == "offset_factor":
            c.use_fixed_location = True
            c.offset_factor = v
        elif k == "follow_curve":
            c.use_curve_follow = v
        elif k == "forward_axis":
            c.forward_axis = f"TRACK_NEGATIVE_{v[-1].upper()}" if v[0] == "-" else f"FORWARD_{v.upper()}"
        elif k == "offset":
            c.offset = v
        elif k == "relative":
            c.use_relative_location = v
        elif k == "when":
            c.rotation_range = "ALWAYS_ACTIVE" if v == "always" else ("N" if v[0] == "-" else "") + v[-1].upper()
        elif k == "how":
            c.shrinkwrap_type = {
                "nearest": "NEAREST_SURFACE",
                "project": "PROJECT",
                "vertex": "NEAREST_VERTEX",
                "smooth": "TARGET_PROJECT",
            }[v]
        elif k == "side":
            c.wrap_mode = {
                "on": "ON_SURFACE",
                "inside": "INSIDE",
                "outside": "OUTSIDE",
                "outside_surface": "OUTSIDE_SURFACE",
                "above": "ABOVE_SURFACE",
            }[v]
        elif k == "axis":
            c.project_axis = ("NEG_" if v[0] == "-" else "POS_") + v[-1].upper()
        elif k == "axis_space":
            c.project_axis_space = SPACE[v]
        elif k == "both_ways":
            c.use_project_opposite = v
        elif k == "cull":
            c.cull_face = up
        elif k == "align":
            c.use_track_normal = v
        elif k == "pole_angle":
            pass
        else:
            raise KeyError((kind, k))
    return c


def case(kind, seed):
    r = random.Random(seed)
    arm, E, P, crv, ball = scene(r)
    s = settings(kind, r)
    pb = arm.pose.bones["c"]
    if s.get("target") == "curve" and not s.get(
        "curve_radius"
    ):  # Blender counts the points' radius as part of the curve's length
        for p in crv.data.splines[0].points:
            p.radius = 0.0
    if kind == "shrinkwrap":  # near enough that most rays meet it
        ball.location = arm.matrix_world @ pb.head + Vector([r.uniform(-0.5, 0.5) for _ in range(3)])
        bpy.context.view_layer.update()
    if kind == "ik":  # the elbow toward the pole, whatever the bones' own X is: Blender's angle is counted from there
        s.pop("pole_angle")
    c = put(arm, pb, kind, s, {"empty": E, "other": P, "curve": crv, "ball": ball})
    w = 1.0 if r.random() < 0.6 or kind in ("ik", "spline_ik") else round(r.uniform(0.2, 0.9), 2)
    c.influence = w
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    if kind == "ik":
        c.iterations = 2000
        for _ in range(10):
            e = arm.evaluated_get(dg).pose.bones
            q = [arm.matrix_world @ x for x in (e["b"].head, e["c"].head, e["c"].tail)]
            n = (q[2] - q[0]).normalized()
            f, g = ((x - q[0]) - n * (x - q[0]).dot(n) for x in (q[1], P.matrix_world.translation))
            c.pole_angle = (c.pole_angle + math.atan2(f.cross(g).dot(n), f.dot(g)) + math.pi) % (2 * math.pi) - math.pi
            bpy.context.view_layer.update()
    ev = arm.evaluated_get(dg)
    out = {"kind": kind, "settings": s, "influence": w, "space": rows(arm.matrix_world), "local": {p.name: rows(p.matrix_basis) for p in arm.pose.bones},
           "empty": rows(E.matrix_world), "other": rows(P.matrix_world), "result": {p.name: rows(p.matrix) for p in ev.pose.bones}}  # fmt: skip
    if s.get("target") == "curve":
        out["curve"] = [list(p.co)[:3] for p in crv.data.splines[0].points]
    if s.get("target") == "ball":
        out["points"] = [list(ball.matrix_world @ v.co) for v in ball.data.vertices]
        out["tris"] = [list(p.vertices) for p in ball.data.polygons]
    return out


def main():
    from orrunfx.rig.bone_constraints import TYPES

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    bones = None
    cases = []
    for kind in TYPES:
        if kind == "action":  # its motion is one of ours; its mixing is copy_transforms'
            continue
        for k in range(n):
            cases.append(case(kind, 1000 * TYPES.index(kind) + k))
            if bones is None:
                arm = bpy.data.objects["rig"]
                bones = {"names": [b.name for b in arm.data.bones], "parents": [b.parent.name if b.parent else None for b in arm.data.bones],
                         "rest": [rows(b.matrix_local) for b in arm.data.bones], "lengths": [b.length for b in arm.data.bones]}  # fmt: skip
    text = json.dumps({"blender": bpy.app.version_string, "bones": bones, "cases": cases}, separators=(",", ":"))
    text = json.dumps(json.loads(text, parse_float=lambda x: round(float(x), 7)), separators=(",", ":"))
    OUT.write_bytes(gzip.compress(text.encode(), 9, mtime=0))
    print(len(cases), "cases,", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
