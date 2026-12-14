# SPDX-License-Identifier: GPL-3.0-or-later
"""F6 reference runs: Instant Meshes (pynanoinstantmeshes, BSD-3) and Blender's QuadriFlow (bpy, GPL) on the gate
set, from the same 400-cell brick store's dense mesh as Orrun FX's remesher, measured by the same ``quality``.

Not part of Orrun FX and not installed with it: a developer runs it by hand after
``pip install pynanoinstantmeshes bpy``. Writes docs/unified/f6/references.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from orrunfx.unified import bricks as B
from orrunfx.unified import quadmesh as QM


def _as_quadmesh(V: np.ndarray, polys: list, edge: float) -> tuple[QM.QuadMesh, float]:
    """Quads and triangles as they are; larger polygons fanned into triangles for the geometric checks (and
    counted as non-quads). Returns the mesh and the true quad share."""
    out = []
    nq = 0
    for f in polys:
        f = list(f)
        if len(f) == 4:
            nq += 1
            out.append(f)
        elif len(f) == 3:
            out.append(f + [-1])
        else:
            out += [[f[0], f[k], f[k + 1], -1] for k in range(1, len(f) - 1)]
    F = np.asarray(out, np.int64)
    return QM.QuadMesh(
        np.asarray(V, np.float64), F, np.zeros((len(V), 3), np.float32), np.zeros((0, 2), np.int64), edge
    ), nq / max(len(polys), 1)


def instant_meshes(V, T, faces):
    import pynanoinstantmeshes as nim

    v, f = nim.remesh(
        V.astype(np.float32),
        T.astype(np.uint32),
        vertex_count=faces // 4,
        creaseAngle=35.0,
        align_to_boundaries=True,
        deterministic=True,
    )
    return v, [list(x[x != np.uint32(0xFFFFFFFF)]) if x.ndim else [x] for x in f]


def quadriflow(V, T, faces):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("part")
    me.from_pydata(V.tolist(), [], T.tolist())
    me.update()
    ob = bpy.data.objects.new("part", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    # mark sharp edges at the same angle as the remesher's creases, so QuadriFlow may keep them
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(me)
    # QuadriFlow in Blender refuses any edge shorter than 1e-4 (object_remesh.cc mesh_is_manifold_consistent);
    # dual contouring puts some vertices closer than that, so merge them first (Merge by Distance)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1.5e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1.5e-4, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > np.radians(35):
            e.smooth = False
    bm.to_mesh(me)
    bm.free()
    bpy.ops.object.quadriflow_remesh(
        target_faces=faces, use_preserve_sharp=True, use_mesh_symmetry=False, use_preserve_boundary=True, seed=0
    )
    m = bpy.context.view_layer.objects.active.data
    v = np.array([x.co[:] for x in m.vertices])
    return v, [list(p.vertices) for p in m.polygons]


def main() -> int:
    out = []
    for name, model in QM.gate_parts().items():
        lo, hi = model.bounds()
        st = B.BrickStore.from_field(model, float(np.max(hi - lo)) / 400)
        d = QM.dense(st, model)
        T = np.concatenate([d.Q[:, [0, 1, 2]], d.Q[:, [0, 2, 3]]])
        edge = float(np.sqrt(d.area.sum() / 5000))
        for tool, fn in (("instant_meshes", instant_meshes), ("quadriflow", quadriflow)):
            try:
                t = time.perf_counter()
                v, polys = fn(d.V, T, 5000)
                dt = time.perf_counter() - t
            except Exception as e:  # noqa: BLE001 - a reference that fails is reported, not fatal
                out.append({"part": name, "tool": tool, "error": repr(e)})
                print(name, tool, "failed:", e, file=sys.stderr)
                continue
            qm, quads = _as_quadmesh(v, polys, edge)
            q = QM.quality(qm, model, st)
            q.update(part=name, tool=tool, seconds=dt, quads=quads, faces=len(polys))
            q["pass"]["quads"] = quads >= QM.GATE["quads"]
            out.append(q)
            print(
                f"{name} {tool}: {len(polys)} faces, quads {quads:.3f}, valence 4 {q['valence4']:.3f}, sharp "
                f"{q['sharp_on_edges']:.3f}, distance p95 {q['distance_p95']:.5f}, angles {q['angles_ok']:.3f}, "
                f"flipped {q['flipped']}, degenerate {q['degenerate']}, {dt:.1f} s",
                file=sys.stderr,
            )
    Path(__file__).with_name("references.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
