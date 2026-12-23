# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Blender's answers for text laid out as curves: python make_text.py <font.ttf or .woff> text.npz"""
import sys, os, bpy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blender_geometry import T, mesh
font = bpy.data.fonts.load(os.path.abspath(sys.argv[1])); keep = {}
def go(name, text, **kw):
    t = T(mesh("o", [(0, 0, 0)], [])); x = t.n("GeometryNodeStringToCurves", {"String": text, "Font": font, **{k.replace("_", " "): v for k, v in kw.items()}})
    t.geo = x.outputs["Curve Instances"]
    for n in ("Line", "Word"): t.store(n.lower(), x.outputs[n], "INT", "INSTANCE")
    t.store("pivot", x.outputs["Pivot Point"], "FLOAT_VECTOR", "INSTANCE")
    g = t.run(); p = g.instances_pointcloud()
    r = lambda k, f, m, d=np.float32: (lambda z: (p.attributes[k].data.foreach_get(f, z), z.reshape(-1, m) if m > 1 else z)[1])(np.empty(len(p.attributes[k].data) * m, d))
    M = r("instance_transform", "value", 16)
    keep[name + ".at"] = M.reshape(-1, 4, 4)[:, 3, :3]; keep[name + ".scale"] = M.reshape(-1, 4, 4)[:, 0, 0]
    keep[name + ".line"] = r("line", "value", 1, np.int32); keep[name + ".word"] = r("word", "value", 1, np.int32); keep[name + ".pivot"] = r("pivot", "vector", 3)
    boxes = []
    refs = g.instance_references(); which = r(".reference_index", "value", 1, np.int32)
    for i in which:
        q = refs[i].curves.position_data if hasattr(refs[i], "curves") and refs[i].curves else []
        a = np.array([v.vector[:] for v in q]).reshape(-1, 3); boxes.append(np.r_[a.min(0), a.max(0)] if len(a) else np.zeros(6))
    keep[name + ".box"] = np.array(boxes)
base = "Hello wide\nAVA to"
go("plain", base); go("big", base, Size=2.5)
go("spaced", base, Character_Spacing=1.5, Word_Spacing=2.0, Line_Spacing=1.5)
for a in ("Center", "Right", "Justify", "Flush"): go("x" + a, base, Align_X=a)
for a in ("Top", "Middle", "Bottom Baseline", "Bottom"): go("y" + a, base, Align_Y=a)
long = "one two three four five six seven"
for o in ("Overflow", "Scale To Fit", "Truncate"): go("box" + o, long, Overflow=o, Text_Box_Width=3.0, Text_Box_Height=2.0)
for a in ("Center", "Right", "Justify", "Flush"): go("box" + a, long, Align_X=a, Text_Box_Width=4.0)
for a in ("Top", "Middle", "Bottom Baseline", "Bottom"): go("boxy" + a, long, Align_Y=a, Text_Box_Width=4.0, Text_Box_Height=5.0)
for a in ("Top Left", "Bottom Right", "Bottom Center"): go("pivot" + a, base, Pivot_Point=a)
np.savez_compressed(sys.argv[2], **keep); print(len(keep), "kept")
