# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes cycles_values.json: what the colour nodes that only Cycles has (they are not in Geometry Nodes) give at fixed
inputs. Run it with a Python that has ``bpy`` (``pip install bpy==5.3.1``, Python 3.13). Each case is a row of glowing
squares, one a pixel, whose glow is the node's colour."""

import json
import tempfile
from pathlib import Path

import bpy
import numpy as np

N = 48
rng = np.random.default_rng(5)
IN = np.round(rng.uniform(0.0, 1.0, (N, 3)), 4)
IN[0], IN[1], IN[2] = (0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5)
# name: (node, {input: number, "colour" or (factor, offset) of the first number})
CASES = {
    "blackbody": ("Blackbody", {"Temperature": (13000.0, 500.0)}),
    "wavelength": ("Wavelength", {"Wavelength": (440.0, 360.0)}),
    "hue": ("HueSaturation", {"Color": "colour", "Hue": 0.8, "Saturation": 1.4, "Value": 0.7, 3: 0.6}),
    "bright": ("BrightContrast", {"Color": "colour", 1: 0.15, "Contrast": 0.6}),
    "gamma": ("Gamma", {"Color": "colour", "Gamma": 2.3}),
    "invert": ("Invert", {"Color": "colour", 0: 0.7}),
}


def material(kind, inputs):
    m = bpy.data.materials.new(kind)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    new = lambda k: t.nodes.new("ShaderNode" + k)  # noqa: E731
    at, parts, n, glow, out = new("Attribute"), new("SeparateXYZ"), new(kind), new("Emission"), new("OutputMaterial")
    at.attribute_name = "in_a"
    t.links.new(at.outputs["Vector"], parts.inputs[0])
    for k, v in inputs.items():
        if v == "colour":
            t.links.new(at.outputs["Vector"], n.inputs[k])
        elif isinstance(v, tuple):
            x = new("Math")
            x.operation = "MULTIPLY_ADD"
            x.inputs[1].default_value, x.inputs[2].default_value = v
            t.links.new(parts.outputs[0], x.inputs[0])
            t.links.new(x.outputs[0], n.inputs[k])
        else:
            n.inputs[k].default_value = v
    t.links.new(n.outputs[0], glow.inputs[0])
    t.links.new(glow.outputs[0], out.inputs[0])
    return m


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    rows = len(CASES)
    for j, case in enumerate(CASES.values()):
        me = bpy.data.meshes.new("row")
        P = [(i + dx, j + dy, 0.0) for i in range(N) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        me.from_pydata(P, [], [tuple(range(4 * i, 4 * i + 4)) for i in range(N)])
        me.attributes.new("in_a", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.repeat(IN, 4, 0).astype(np.float32).ravel())
        me.materials.append(material(*case))
        s.collection.objects.link(bpy.data.objects.new("row", me))
    cam = bpy.data.cameras.new("c")
    cam.type, cam.ortho_scale = "ORTHO", max(N, rows)
    ob = bpy.data.objects.new("c", cam)
    ob.location = (N / 2, rows / 2, 10)
    s.collection.objects.link(ob)
    s.camera = ob
    s.render.engine, s.cycles.samples, s.cycles.use_denoising = "CYCLES", 1, False
    s.cycles.pixel_filter_type, s.cycles.max_bounces = "BOX", 0
    s.render.filter_size = 0.01
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = N, rows, 100
    s.view_settings.view_transform = "Raw"
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "OPEN_EXR", "32"
    with tempfile.TemporaryDirectory() as d:
        s.render.filepath = d + "/v.exr"
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(d + "/v.exr")
        got = np.zeros(N * rows * 4, np.float32)
        im.pixels.foreach_get(got)
    got = got.reshape(rows, N, 4)[..., :3].astype(float)
    data = {"blender": bpy.app.version_string, "in": IN.ravel().tolist(),
            "results": {k: [float(f"{x:.7g}") for x in got[j].ravel()] for j, k in enumerate(CASES)}}
    Path(__file__).with_name("cycles_values.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


main()
