"""Run by Blender's own Python (test_film_cycles.py): small scenes in Cycles, one linear picture each, into an .npz."""
import math
import os
import sys
import tempfile

import bpy
import numpy as np

SIZE = 48


def reset(w=SIZE, h=SIZE, spp=64):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device, c.samples, c.use_denoising, c.use_adaptive_sampling = "CPU", spp, False, False
    c.pixel_filter_type, c.filter_width = "BOX", 1.0
    c.sample_clamp_indirect, c.blur_glossy, c.light_sampling_threshold = 0.0, 0.0, 0.0
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGBA"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_euler = (math.pi / 2, 0, 0)  # looks along +Y, Z up
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sky(sc, (0, 0, 0))
    return sc, cam


def sky(sc, rgb):
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (*rgb, 1)


def compass(sc):
    t = sc.world.node_tree
    g, m, a = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeVectorMath"), t.nodes.new("ShaderNodeVectorMath")
    m.operation, a.operation = "SCALE", "ADD"
    m.inputs["Scale"].default_value = 0.5
    a.inputs[1].default_value = (0.5, 0.5, 0.5)
    t.links.new(g.outputs["Generated"], m.inputs[0])
    t.links.new(m.outputs[0], a.inputs[0])
    t.links.new(a.outputs[0], t.nodes["Background"].inputs[0])


def quad(sc, name, pts, rgb=None, emit=None, metal=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    out = t.nodes.new("ShaderNodeOutputMaterial")
    if emit is not None:
        n = t.nodes.new("ShaderNodeEmission")
        n.inputs[0].default_value = (*emit, 1)
    elif metal:
        n = t.nodes.new("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (*rgb, 1)
        n.inputs["Metallic"].default_value, n.inputs["Roughness"].default_value = 1.0, 0.2
    else:
        n = t.nodes.new("ShaderNodeBsdfDiffuse")
        n.inputs[0].default_value = (*rgb, 1)
    t.links.new(n.outputs[0], out.inputs[0])
    me.materials.append(mat)
    return ob


def render(sc):
    with tempfile.TemporaryDirectory() as d:
        sc.render.filepath = os.path.join(d, "a.exr")
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(sc.render.filepath)
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size
        return np.array(im.pixels[:], np.float32).reshape(h, w, 4)[::-1]


out = {}
for kind, props in {"equirectangular": {}, "cube_face": {}, "mirror_ball": {}, "fisheye": {"fisheye_fov": math.radians(170)},
                    "fisheye_equisolid": {"fisheye_lens": 10.5, "fisheye_fov": math.pi}, "fisheye_polynomial": {},
                    "cylindrical": {}}.items():
    sc, cam = reset(spp=1)
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 0.01
    compass(sc)
    cam.data.type = "PANO"
    d = cam.data if hasattr(cam.data, "panorama_type") else cam.data.cycles
    d.panorama_type = {"equirectangular": "EQUIRECTANGULAR", "cube_face": "EQUIANGULAR_CUBEMAP_FACE", "mirror_ball": "MIRRORBALL",
                       "fisheye": "FISHEYE_EQUIDISTANT", "fisheye_equisolid": "FISHEYE_EQUISOLID",
                       "fisheye_polynomial": "FISHEYE_LENS_POLYNOMIAL", "cylindrical": "CENTRAL_CYLINDRICAL"}[kind]
    for k, v in props.items():
        setattr(d, k, v)
    out["pano_" + kind] = render(sc)

for name, flt, width in (("box", "BOX", 1.0), ("gaussian", "GAUSSIAN", 1.5), ("blackman_harris", "BLACKMAN_HARRIS", 1.5)):
    sc, cam = reset(8, 8, 1024)
    sc.cycles.pixel_filter_type, sc.cycles.filter_width = flt, width
    cam.data.angle = math.pi / 2
    quad(sc, "half", [(0, 1, -9), (9, 1, -9), (9, 1, 9), (0, 1, 9)], emit=(1, 1, 1))
    out["filter_" + name] = render(sc)

for pos in ("START", "CENTER", "END", "ROLL"):
    sc, cam = reset(64, 32, 256)
    cam.data.angle = math.radians(53.13)
    ob = quad(sc, "bar", [(-0.1, 4, -9), (0.1, 4, -9), (0.1, 4, 9), (-0.1, 4, 9)], emit=(1, 1, 1))
    for f, x in ((0, -1), (1, 0), (2, 1)):
        ob.location.x = x
        ob.keyframe_insert("location", frame=f)
    act = ob.animation_data.action
    curves = act.fcurves if hasattr(act, "fcurves") else act.layers[0].strips[0].channelbags[0].fcurves
    for c in curves:
        for k in c.keyframe_points:
            k.interpolation = "LINEAR"
    sc.frame_set(1)
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 1.0
    if pos == "ROLL":
        sc.cycles.rolling_shutter_type, sc.cycles.rolling_shutter_duration = "TOP", 0.1
    else:
        sc.render.motion_blur_position = pos
    out["shutter_" + pos] = render(sc)

for blades, turn, ratio in ((0, 0.0, 1.0), (5, 0.3, 1.0), (3, 0.0, 2.0)):
    sc, cam = reset(spp=1024)
    cam.data.angle = math.radians(20)
    cam.data.dof.use_dof, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = True, 4.0, 0.1
    cam.data.dof.aperture_blades, cam.data.dof.aperture_rotation, cam.data.dof.aperture_ratio = blades, turn, ratio
    quad(sc, "dot", [(-0.05, 8, -0.05), (0.05, 8, -0.05), (0.05, 8, 0.05), (-0.05, 8, 0.05)], emit=(100, 100, 100))
    out[f"bokeh_{blades}"] = render(sc)

for name in ("plain", "no_diffuse", "no_shadow", "holdout", "catcher", "catcher_sky", "one_bounce"):
    sc, cam = reset(spp=512)
    sky(sc, (0.3, 0.35, 0.4))
    cam.location, cam.rotation_euler = (0, -5, 4), (math.radians(52), 0, 0)
    cam.data.angle = math.radians(45)
    floor = quad(sc, "floor", [(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], rgb=(0.6, 0.6, 0.6))
    card = quad(sc, "card", [(-0.8, 0.5, 0), (0.8, 0.5, 0), (0.8, 0.5, 1.6), (-0.8, 0.5, 1.6)], rgb=(0.9, 0.2, 0.1))
    quad(sc, "metal", [(-2, 1.5, 0), (-1, 0.5, 0), (-1, 0.5, 1.5), (-2, 1.5, 1.5)], rgb=(0.9, 0.9, 0.9), metal=True)
    la = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    la.data.energy, la.data.angle = 2.0, 0.05
    la.rotation_euler = (math.radians(-40), math.radians(20), 0)
    sc.collection.objects.link(la)
    if name == "no_diffuse":
        card.visible_diffuse = False
    if name == "no_shadow":
        card.visible_shadow = False
    if name == "holdout":
        card.is_holdout = True
        sc.render.film_transparent = True
    if name.startswith("catcher"):
        floor.is_shadow_catcher = True
        sc.render.film_transparent = name == "catcher"
    if name == "one_bounce":
        sc.cycles.diffuse_bounces = 0
    sc.cycles.max_bounces = 8
    out["scene_" + name] = render(sc)

np.savez(sys.argv[-1], **out)
