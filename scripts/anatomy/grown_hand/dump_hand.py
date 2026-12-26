# SPDX-License-Identifier: GPL-3.0-or-later
"""Dump the Z-Anatomy left hand and wrist bones to one .npz (run inside Blender's Python module).

    pip install bpy==5.0.1   # Python 3.11
    python -I scripts/anatomy/grown_hand/dump_hand.py Z-Anatomy/Startup.blend zhand.npz

Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy) is CC BY-SA 4.0, based on BodyParts3D
(c) The Database Center for Life Science, CC BY-SA 2.1 JP. Only skeletal meshes are read.
"""

import sys

import bpy
import numpy as np

KEYS = (
    "metacarpal bone.",
    "finger of hand.",
    "capitate bone.",
    "hamate bone.",
    "lunate bone.",
    "pisiform bone.",
    "scaphoid bone.",
    "trapezium bone.",
    "trapezoid bone.",
    "triquetrum bone.",
    "radius.",
    "ulna.",
)


def main(blend: str, out: str) -> None:
    bpy.ops.wm.open_mainfile(filepath=blend)
    data, meta = {}, []
    for o in bpy.data.collections["1: Skeletal system"].all_objects:
        n = o.name.lower()
        if o.type != "MESH" or not n.endswith(".l") or not any(k in n for k in KEYS):
            continue
        m = o.data
        co = np.empty(len(m.vertices) * 3)
        m.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        m.calc_loop_triangles()
        t = np.empty(len(m.loop_triangles) * 3, np.int32)
        m.loop_triangles.foreach_get("vertices", t)
        k = len(meta)
        data[f"v{k}"] = co.astype(np.float32)
        data[f"t{k}"] = t.reshape(-1, 3)
        meta.append(o.name)
    np.savez_compressed(out, meta=np.array(meta), **data)
    print(f"{len(meta)} bones -> {out}")


if __name__ == "__main__":
    main(sys.argv[-2], sys.argv[-1])
