# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Blender's answers for the camera, sound and file nodes: python make_scene.py <dir of the small files> scene.npz"""
import sys, os, bpy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blender_geometry import T, get, mesh
here, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sc = bpy.context.scene; keep = {}
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
import mathutils
eye, target = mathutils.Vector((4, -6, 3)), mathutils.Vector((0, 0.5, 1))
cam.location = eye; cam.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
cam.data.sensor_fit = "VERTICAL"; cam.data.sensor_height = 24.0; cam.data.angle_y = np.radians(35.0)
bpy.context.view_layer.update()
one = lambda: mesh("one", [(0.3, 0.2, 0.1)], [])
t = T(one()); c = t.n("GeometryNodeInputActiveCamera"); i = t.n("GeometryNodeCameraInfo"); t.t.links.new(c.outputs[0], i.inputs[0])
o = t.n("GeometryNodeObjectInfo"); t.t.links.new(c.outputs[0], o.inputs[0])
t.store("proj", i.outputs["Projection Matrix"], "FLOAT4X4"); t.store("focal", i.outputs["Focal Length"]); t.store("sensor", i.outputs["Sensor"], "FLOAT_VECTOR")
t.store("near", i.outputs["Clip Start"]); t.store("far", i.outputs["Clip End"]); t.store("cam", o.outputs["Transform"], "FLOAT4X4")
g = t.run().mesh
for k in ("proj", "focal", "sensor", "near", "far", "cam"): keep["camera_" + k] = get(g, k)
snd = bpy.data.sounds.load(os.path.join(here, "tones.wav"))
rows, vals = [], []
for at in (0.1, 0.25, 0.5, 0.77, 1.4):
    for lo, hi in ((0, 10000), (200, 300), (900, 1100), (0, 60)):
        for ch in (-1, 0, 1):
            for size, win in (("4096", "Hann"), ("1024", "Hamming"), ("2048", "Blackman"), ("8192", "Rectangular")):
                t = T(one()); x = t.n("GeometryNodeSampleSoundFrequencies", {"Time": at, "Low": float(lo), "High": float(hi), "All Channels": ch < 0, "Channel": max(ch, 0)})
                x.inputs["Sound"].default_value = snd; x.inputs["FFT Size"].default_value = size; x.inputs["Window Function"].default_value = win
                t.store("a", x.outputs[0]); v = get(t.run().mesh, "a")[0]
                rows.append((at, lo, hi, ch, int(size), ("Hann", "Hamming", "Blackman", "Rectangular").index(win))); vals.append(v)
keep["sound_in"], keep["sound"] = np.array(rows, float), np.array(vals)
for kind, name in (("CSV", "table.csv"), ("PLY", "shape.ply"), ("PLY", "points.ply"), ("STL", "ascii.stl"), ("STL", "binary.stl"), ("OBJ", "two.obj")):
    t = T(one()); x = t.n("GeometryNodeImport" + kind, {"Path": os.path.join(here, name)}); t.geo = x.outputs[0]
    if kind == "OBJ": t.geo = t.n("GeometryNodeRealizeInstances", {"Geometry": t.geo}).outputs[0]
    g = t.run(); d = g.mesh if g.mesh and len(g.mesh.vertices) else g.pointcloud; n = name.replace(".", "_")
    print(name, type(d).__name__, [(a.name, a.data_type, a.domain, len(a.data)) for a in d.attributes])
    for a in d.attributes:
        if a.data_type in ("FLOAT", "INT", "BOOLEAN", "FLOAT_VECTOR", "FLOAT_COLOR", "FLOAT2"): keep[f"{n}.{a.name}"] = get(d, a.name)
    if hasattr(d, "polygons"): keep[n + ".sizes"] = np.array([p.loop_total for p in d.polygons]); keep[n + ".loops"] = np.array([l.vertex_index for l in d.loops])
np.savez_compressed(dst, **keep); print(len(keep), "kept")
