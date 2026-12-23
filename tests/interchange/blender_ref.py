# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs inside Blender's Python, not ours: the second opinion on every file format.

    dump FILE OUT.npz    import FILE and save what Blender sees at each frame
    make OUT_FOLDER      build a scene, save what it holds as truth.npz and export it in every format
"""

import sys
from pathlib import Path

import bpy
import numpy as np


def look(first, last, only=None):
    """Every mesh's points in the scene, its polygon sizes and area, and each camera, over the frames."""
    s = bpy.context.scene
    got = {}
    for f in range(first, last + 1):
        s.frame_set(f)
        g = bpy.context.evaluated_depsgraph_get()
        for o in s.objects:
            if o.hide_get() or (only and o.name not in only):
                continue
            e = o.evaluated_get(g)
            w = np.array(e.matrix_world)
            if o.type == "MESH":
                m = e.to_mesh()
                p = np.empty(len(m.vertices) * 3)
                m.vertices.foreach_get("co", p)
                got.setdefault(f"points/{o.name}", []).append(p.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3])
                if f == first:
                    got[f"faces/{o.name}"] = len(m.polygons)
                    got[f"materials/{o.name}"] = [x.material.name if x.material else "" for x in o.material_slots]
                    if m.uv_layers:
                        uv = np.empty(len(m.loops) * 2)
                        m.uv_layers[0].data.foreach_get("uv", uv)
                        got[f"uv/{o.name}"] = uv.reshape(-1, 2)
                e.to_mesh_clear()
            elif o.type == "CAMERA":
                t, q, _ = e.matrix_world.decompose()
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = np.array(q.to_matrix()), t
                got.setdefault(f"camera/{o.name}", []).append(m)
                c = e.data
                wide = s.render.resolution_x / s.render.resolution_y
                got.setdefault(f"fov_x/{o.name}", []).append(c.angle_x if c.sensor_fit != "VERTICAL"
                                                            else 2 * np.arctan(np.tan(c.angle_y / 2) * wide))
    return {k: np.array(v) for k, v in got.items()}


def dump(path, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps = 24
    s.render.resolution_x, s.render.resolution_y = 1920, 1080
    ext = Path(path).suffix.lower()
    if ext == ".fbx":
        bpy.ops.wm.fbx_import(filepath=path)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".abc":
        bpy.ops.wm.alembic_import(filepath=path)
    else:
        bpy.ops.wm.usd_import(filepath=path)
    first = {".fbx": 2, ".glb": 0, ".gltf": 0}.get(ext, 1)  # where Blender puts our frame 1 (FBX: its time + 1)
    np.savez(out, **look(first, first + 4))


def make(folder):
    from math import radians

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps, s.frame_start, s.frame_end = 24, 1, 5
    s.render.resolution_x, s.render.resolution_y = 1920, 1080

    def mesh(name, pts, faces):
        m = bpy.data.meshes.new(name)
        m.from_pydata(pts, [], faces)
        o = bpy.data.objects.new(name, m)
        s.collection.objects.link(o)
        return o

    def key(o, what, f, v):
        setattr(o, what, v)
        o.keyframe_insert(what, frame=f)

    paint = bpy.data.materials.new("paint")
    paint.use_nodes = True
    b = paint.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.7, 0.2, 0.1, 1)
    b.inputs["Roughness"].default_value = 0.35
    b.inputs["Metallic"].default_value = 1.0

    top = bpy.data.objects.new("carrier", None)
    s.collection.objects.link(top)
    key(top, "location", 1, (0, 0, 1))
    key(top, "location", 5, (1, 0.5, 1))
    key(top, "rotation_euler", 1, (0, 0, 0))
    key(top, "rotation_euler", 5, (0.3, 0, radians(80)))
    p = [((x - 0.5) * 0.4, (y - 0.5) * 0.3, (z - 0.5) * 0.2) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    crate = mesh("crate", p, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
    crate.data.materials.append(paint)
    crate.parent, crate.location, crate.scale = top, (0.5, 0.2, 0), (1, 2, 0.5)
    uv = crate.data.uv_layers.new(name="UVMap")
    for i, u in enumerate(uv.data):
        u.uv = ((i % 5) / 5, (i % 7) / 7)

    flag = mesh("flag", [(i / 3, j / 4, 0) for i in range(4) for j in range(5)],
                [(5 * i + j, 5 * i + 5 + j, 5 * i + 6 + j, 5 * i + 1 + j) for i in range(3) for j in range(4)])
    flag.location = (-2, 0, 0.5)
    flag.shape_key_add(name="Basis")
    k = flag.shape_key_add(name="wave")
    for i, q in enumerate(k.data):
        q.co.z = 0.2 * np.sin(i)
    k.value = 0
    k.keyframe_insert("value", frame=1)
    k.value = 1
    k.keyframe_insert("value", frame=5)

    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    s.collection.objects.link(arm)
    arm.location = (3, 1, 0)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    up = None
    for i, n in enumerate(("lower", "upper")):
        e = arm.data.edit_bones.new(n)
        e.head, e.tail, e.parent = (0, 0, i * 0.5), (0, 0.1 * i, i * 0.5 + 0.5), up
        up = e
    bpy.ops.object.mode_set(mode="POSE")
    for n, a in (("lower", 0.4), ("upper", -0.9)):
        q = arm.pose.bones[n]
        q.rotation_mode = "XYZ"
        for f, v in ((1, 0), (5, a)):
            q.rotation_euler = (v, v / 2, 0)
            q.keyframe_insert("rotation_euler", frame=f)
    bpy.ops.object.mode_set(mode="OBJECT")
    ring = [(0.1 * np.cos(a), 0.1 * np.sin(a), z) for z in np.linspace(0, 1, 6) for a in np.arange(6) * np.pi / 3]
    limb = mesh("limb", ring, [(6 * r + j, 6 * r + (j + 1) % 6, 6 * r + 6 + (j + 1) % 6, 6 * r + 6 + j)
                               for r in range(5) for j in range(6)])
    limb.parent = arm
    for n in ("lower", "upper"):
        g = limb.vertex_groups.new(name=n)
        for i, q in enumerate(ring):
            u = float(np.clip(q[2] * 2 - 0.5, 0, 1))
            g.add([i], u if n == "upper" else 1 - u, "REPLACE")
    limb.modifiers.new("rig", "ARMATURE").object = arm

    cam = bpy.data.objects.new("shot_cam", bpy.data.cameras.new("shot_cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    key(cam, "location", 1, (0, -6, 1.5))
    key(cam, "location", 5, (1, -5, 2))
    cam.rotation_euler = (radians(80), 0, 0.1)
    cam.data.lens, cam.data.sensor_width = 40, 36

    out = Path(folder)
    np.savez(out / "truth.npz", **look(1, 5))
    bpy.ops.export_scene.fbx(filepath=str(out / "b.fbx"), bake_anim_simplify_factor=0, add_leaf_bones=False,
                             bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False)
    bpy.ops.export_scene.gltf(filepath=str(out / "b.glb"), export_cameras=True, export_optimize_animation_size=False)
    bpy.ops.wm.alembic_export(filepath=str(out / "b.abc"), start=1, end=5)
    bpy.ops.wm.usd_export(filepath=str(out / "b.usdc"), export_animation=True, export_armatures=True,
                          export_shapekeys=True)
    bpy.ops.wm.usd_export(filepath=str(out / "y_up.usda"), export_animation=True, export_armatures=True,
                          export_shapekeys=True, convert_orientation=True, convert_scene_units="CENTIMETERS")


a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
{"dump": dump, "make": make}[a[0]](*a[1:])
