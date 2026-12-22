# SPDX-License-Identifier: GPL-3.0-or-later
"""Z-Anatomy shapes the BodyParts3D set lacks, and the bones that place them (Startup.blend from Z-Anatomy.zip of
github.com/Z-Anatomy/models-of-human-anatomy, CC BY-SA 4.0). Needs Blender's Python: pip install bpy.

    python -I zanatomy_export.py Startup.blend out.npz"""
import re
import sys

import bpy
import numpy as np

WANT = re.compile(r"(Latissimus dorsi|Rectus abdominis|Internal abdominal oblique|Transversus abdominis|Quadratus lumborum|Multifidus lumborum) muscle\.[lr]$"
                  r"|(Humerus|Scapula|Hip bone|Femur|Clavicle|\w+ rib)\.[lr]$|Sacrum$|Vertebra [TL]\d+$|Body of sternum$")
bpy.ops.wm.open_mainfile(filepath=sys.argv[1], use_scripts=False, load_ui=False)
bpy.context.view_layer.update()
out = {}
for o in bpy.data.objects:
    if o.type == "MESH" and WANT.match(o.name) and len(o.data.vertices) > 100:
        v, M = np.empty(3 * len(o.data.vertices)), np.array(o.matrix_world)
        o.data.vertices.foreach_get("co", v)
        o.data.calc_loop_triangles()
        f = np.empty(3 * len(o.data.loop_triangles), np.int32)
        o.data.loop_triangles.foreach_get("vertices", f)
        out[o.name + "|v"], out[o.name + "|f"] = (v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32), f.reshape(-1, 3)
np.savez_compressed(sys.argv[2], **out)
print(len(out) // 2, "shapes")
