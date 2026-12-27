# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's own answers for bendy bones and for what a bone takes from its parent, written to tests/data/bone_settings.json.gz (needs
``bpy``). tests/core/test_bone_settings.py compares ours with them, so it runs where Blender isn't.

    python scripts/blender_bones.py [cases of each]"""

import gzip
import json
import random
import sys
from pathlib import Path

import bpy
from blender_bone_constraints import rows, turned
from mathutils import Matrix, Vector

OUT = Path(__file__).parents[1] / "tests" / "data" / "bone_settings.json.gz"
CHAIN = (("root", None, (0, 0, 0), (0.1, 0.05, 0.6), 0.3), ("b", "root", (0.1, 0.05, 0.6), (0.3, -0.1, 1.2), -0.5),
         ("c", "b", (0.3, -0.1, 1.2), (0.25, 0.2, 1.7), 0.9), ("loose", "b", (0.6, 0.1, 1.0), (0.7, 0.2, 1.3), 0.2))  # fmt: skip
SIZES = ("FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE")


def rig(bendy=(), values=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    C = bpy.context
    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    C.collection.objects.link(arm)
    C.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n, p, h, t, roll in CHAIN:
        e = arm.data.edit_bones.new(n)
        e.head, e.tail, e.roll = h, t, roll
        if p:
            e.parent, e.use_connect = arm.data.edit_bones[p], n != "loose"
    bpy.ops.object.mode_set(mode="POSE")
    arm.data.display_type = "BBONE"
    for n, k in bendy:
        arm.data.bones[n].bbone_segments = k
    for n, v in (values or {}).items():
        P = arm.pose.bones[n]
        P.bbone_easein, P.bbone_easeout = v["ease_in"] - 1, v["ease_out"] - 1  # on top of the bone's own, which is 1
        P.bbone_rollin, P.bbone_rollout = (v[k] * 3.141592653589793 / 180 for k in ("roll_in", "roll_out"))
        P.bbone_curveinx, P.bbone_curveinz = v["curve_in_x"], v["curve_in_z"]
        P.bbone_curveoutx, P.bbone_curveoutz = v["curve_out_x"], v["curve_out_z"]
    return arm


def main(count: int):
    r, out = random.Random(3), {"bendy": [], "inherit": []}
    for i in range(count):
        both = i % 3 == 0
        n = r.choice((2, 3, 5, 8, 32))
        some = lambda most: r.uniform(-most, most) if i % 2 else 0.0  # noqa: B023, E731
        values = {b: {"ease_in": 1 + some(0.8), "ease_out": 1 + some(0.8), "roll_in": some(60), "roll_out": some(60),
                      **{k: some(0.15) for k in ("curve_in_x", "curve_in_z", "curve_out_x", "curve_out_z")}} for b in ("b", "c")}  # fmt: skip
        arm = rig([("b", n), ("c", 4)] if both else [("b", n)], values)
        for P in arm.pose.bones:
            P.matrix_basis = turned(r, 1.0).to_matrix().to_4x4()
        bpy.context.view_layer.update()
        got = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones
        for b, m in (("b", n), ("c", 4)) if both else (("b", n),):
            out["bendy"].append({"bone": b, "segments": m, "both": both, "values": values[b], "pose": {q.name: rows(q.matrix) for q in got},
                                 "at": [rows(got[b].bbone_segment_matrix(k)) for k in range(m + 1)],
                                 "rest": [rows(got[b].bbone_segment_matrix(k, rest=True)) for k in range(m + 1)]})  # fmt: skip
    for i in range(count):
        arm = rig()
        local = {}
        turn, size = {}, {}
        for P in arm.pose.bones:
            B = arm.data.bones[P.name]
            turn[P.name], size[P.name] = r.random() < 0.5, SIZES[(i + len(turn)) % 5]
            B.use_inherit_rotation, B.inherit_scale = turn[P.name], size[P.name]
            P.matrix_basis = Matrix.LocRotScale(None, turned(r, 1.0), Vector([r.uniform(0.6, 1.6) for _ in range(3)]))
            local[P.name] = rows(P.matrix_basis)
        bpy.context.view_layer.update()
        out["inherit"].append({"rotation": turn, "scale": size, "local": local, "pose": {P.name: rows(P.matrix) for P in arm.pose.bones}})
    arm = rig()
    out["bones"] = {"names": [b.name for b in arm.data.bones], "parents": [b.parent.name if b.parent else None for b in arm.data.bones],
                    "rest": [rows(b.matrix_local) for b in arm.data.bones], "lengths": [b.length for b in arm.data.bones]}  # fmt: skip
    OUT.write_bytes(gzip.compress(json.dumps(out).encode(), 9, mtime=0))
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
