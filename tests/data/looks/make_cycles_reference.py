# SPDX-License-Identifier: GPL-3.0-or-later
"""What Cycles makes of single material nodes on a ball: ``cycles_looks.json``, read by tests/render/test_looks_cycles.py.

    python tests/data/looks/make_cycles_reference.py     (needs bpy 5.3.1 from PyPI, Python 3.13)

The scene: a ball of radius 1 (smooth 96 x 48 sphere) on nothing, a grey world of 0.3 and a sun of 3 from the upper left,
seen from 4 m with a 35 degree lens. Kept are the mean colours of the ball's disc and of its left half."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SIZE, SPP = 64, 2048

CASES = {
    "matt": ("BsdfDiffuse", {"Color": (0.8, 0.4, 0.2, 1), "Roughness": 0.0}),
    "matt_rough": ("BsdfDiffuse", {"Color": (0.8, 0.4, 0.2, 1), "Roughness": 0.7}),
    "glossy": ("BsdfAnisotropic", {"Color": (0.8, 0.6, 0.4, 1), "Roughness": 0.4}),
    "metal": ("BsdfMetallic", {"Base Color": (0.9, 0.6, 0.3, 1), "Edge Tint": (0.6, 0.8, 1.0, 1), "Roughness": 0.4}),
    "glass": ("BsdfGlass", {"Color": (0.8, 0.9, 1.0, 1), "Roughness": 0.3, "IOR": 1.45}),
    "refraction": ("BsdfRefraction", {"Color": (0.8, 0.9, 1.0, 1), "Roughness": 0.3, "IOR": 1.45}),
    "translucent": ("BsdfTranslucent", {"Color": (0.8, 0.4, 0.2, 1)}),
    "transparent": ("BsdfTransparent", {"Color": (0.8, 0.4, 0.2, 1)}),
    "sheen": ("BsdfSheen", {"Color": (0.8, 0.4, 0.2, 1), "Roughness": 0.5}),
    "toon": ("BsdfToon", {"Color": (0.8, 0.4, 0.2, 1), "Size": 0.5, "Smooth": 0.2}),
    "toon_glossy": ("BsdfToon", {"Color": (0.8, 0.4, 0.2, 1), "Size": 0.3, "Smooth": 0.1}),
    "subsurface": ("SubsurfaceScattering", {"Color": (0.8, 0.4, 0.2, 1), "Scale": 0.1, "Radius": (1.0, 0.5, 0.25), "IOR": 1.4}),
    "glow": ("Emission", {"Color": (0.8, 0.4, 0.2, 1), "Strength": 2.0}),
    "surface": ("BsdfPrincipled", {"Base Color": (0.8, 0.4, 0.2, 1), "Roughness": 0.4, "Coat Weight": 0.5, "Sheen Weight": 0.3}),
    "mix": None, "add": None, "bump": None, "fresnel": None, "facing": None, "noise": None, "bevel": None, "ao": None,
}  # fmt: skip


def build(t, name: str):
    """The case's node tree in Blender; gives the shader socket."""
    new = lambda k: t.nodes.new("ShaderNode" + k)  # noqa: E731

    def simple(kind, sets):
        n = new(kind)
        for k, v in sets.items():
            n.inputs[k].default_value = v
        return n

    if CASES[name]:
        n = simple(*CASES[name])
        if name == "toon_glossy":
            n.component = "GLOSSY"
        if name == "refraction":
            n.distribution = "GGX"  # (a new node has Beckmann)
        return n.outputs[0]
    red, blue = simple("BsdfDiffuse", {"Color": (0.8, 0.1, 0.1, 1)}), simple("BsdfAnisotropic", {"Color": (0.2, 0.4, 0.9, 1), "Roughness": 0.3})
    if name == "add":
        m = new("AddShader")
        t.links.new(red.outputs[0], m.inputs[0])
        t.links.new(blue.outputs[0], m.inputs[1])
        return m.outputs[0]
    if name == "bump":
        noise = simple("TexNoise", {"Scale": 4.0, "Detail": 0.0})
        geo, b = new("NewGeometry"), simple("Bump", {"Strength": 1.0, "Distance": 0.2})
        t.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        t.links.new(noise.outputs[0], b.inputs["Height"])
        t.links.new(b.outputs[0], red.inputs["Normal"])
        return red.outputs[0]
    if name in ("bevel", "ao"):
        n = new("Bevel" if name == "bevel" else "AmbientOcclusion")
        if name == "bevel":
            n.inputs["Radius"].default_value = 0.3
            t.links.new(n.outputs[0], red.inputs["Normal"])
            return red.outputs[0]
        n.inputs["Distance"].default_value = 1.0
        n.inside = True
        t.links.new(n.outputs["Color"], red.inputs["Color"])
        return red.outputs[0]
    m = new("MixShader")
    m.inputs[0].default_value = 0.3
    t.links.new(red.outputs[0], m.inputs[1])
    t.links.new(blue.outputs[0], m.inputs[2])
    if name == "fresnel":
        t.links.new(simple("Fresnel", {"IOR": 1.8}).outputs[0], m.inputs[0])
    if name == "facing":
        t.links.new(simple("LayerWeight", {"Blend": 0.3}).outputs["Facing"], m.inputs[0])
    if name == "noise":
        noise, geo = simple("TexNoise", {"Scale": 3.0, "Detail": 2.0}), new("NewGeometry")
        t.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        t.links.new(noise.outputs[0], m.inputs[0])
    return m.outputs[0]


def disc() -> np.ndarray:
    """The pixels well inside the ball."""
    y, x = np.mgrid[:SIZE, :SIZE] + 0.5
    edge = math.tan(math.asin(1.0 / 4.0)) / math.tan(math.radians(35.0) / 2.0) * SIZE / 2.0
    return np.hypot(x - SIZE / 2, y - SIZE / 2) < 0.97 * edge


def summary(img: np.ndarray) -> list:
    d = disc()
    left = d & (np.mgrid[:SIZE, :SIZE][1] < SIZE // 2)
    return [img[d].mean(0).tolist(), img[left].mean(0).tolist()]


def main() -> None:
    import bpy

    out = {}
    for name in CASES:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling = SPP, False, False
        sc.cycles.sample_clamp_indirect, sc.cycles.pixel_filter_type = 0.0, "BOX"
        sc.cycles.blur_glossy = 0.0
        sc.render.resolution_x = sc.render.resolution_y = SIZE
        sc.render.image_settings.file_format = "OPEN_EXR"
        w = sc.world = bpy.data.worlds.new("w")
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.3, 0.3, 0.3, 1)
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy, sun.data.angle = 3.0, math.radians(2.0)
        sun.rotation_euler = (math.radians(40), math.radians(-35), 0)
        sc.collection.objects.link(sun)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.location, cam.rotation_euler, cam.data.angle = (0, -4, 0), (math.pi / 2, 0, 0), math.radians(35.0)
        sc.collection.objects.link(cam)
        sc.camera = cam
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0)
        ball = bpy.context.object
        bpy.ops.object.shade_smooth()
        m = bpy.data.materials.new("m")
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        t.links.new(build(t, name), t.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        ball.data.materials.append(m)
        path = f"/tmp/cycles_look_{name}.exr"
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(path)
        im.colorspace_settings.name = "Non-Color"
        px = np.array(im.pixels[:], np.float32).reshape(SIZE, SIZE, 4)[::-1, :, :3]
        out[name] = summary(px)
        print(name, np.round(out[name], 4).tolist(), flush=True)
    (HERE / "cycles_looks.json").write_text(json.dumps({"blender": bpy.app.version_string, "size": SIZE, "cases": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
