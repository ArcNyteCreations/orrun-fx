# SPDX-License-Identifier: GPL-3.0-or-later
"""Apply an Orrastra Look (orrunfx.look, saved as JSON) to a Blender scene. Runs inside Blender.

Uses only bpy, mathutils and the standard library, like blender_scene.py next door, so Blender's own Python
can run it. The JSON is what ``Look.to_json()`` writes: lights, world, exposure, view transform and
materials, all in Blender's names and units, so this file only copies numbers across.
"""

from __future__ import annotations

import json
import math

import bpy
from mathutils import Matrix, Vector

# our field -> Principled BSDF v2 socket (kept in step with orrunfx.look.BLENDER_INPUTS by a test)
BLENDER_INPUTS = {
    "base_color": "Base Color",
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "subsurface_weight": "Subsurface Weight",
    "subsurface_radius": "Subsurface Radius",
    "subsurface_scale": "Subsurface Scale",
    "specular_ior_level": "Specular IOR Level",
    "transmission_weight": "Transmission Weight",
    "coat_weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen_weight": "Sheen Weight",
    "sheen_roughness": "Sheen Roughness",
    "emission_color": "Emission Color",
    "emission_strength": "Emission Strength",
}
RGBA = ("base_color", "emission_color")
LAMP = {"sun": "SUN", "point": "POINT", "spot": "SPOT", "area": "AREA"}


def read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def material(d: dict, name: str | None = None) -> bpy.types.Material:
    """A Blender material from one Look material dict."""
    m = bpy.data.materials.new(name or d.get("name", "look"))
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    for ours, socket in BLENDER_INPUTS.items():
        if ours in d and socket in b.inputs:
            v = d[ours]
            b.inputs[socket].default_value = (*v, 1.0) if ours in RGBA else v
    if d.get("subsurface_weight", 0.0) > 0.0:
        b.subsurface_method = "RANDOM_WALK"
    return m


def _aim(obj, direction) -> None:
    obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def lights(look: dict) -> list:
    """Replace the scene's lamps with the look's."""
    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o)
    made = []
    for d in look.get("lights", []):
        kind = d.get("kind", "point")
        lamp = bpy.data.lights.new(d["name"], LAMP[kind])
        lamp.color = d.get("color", (1.0, 1.0, 1.0))
        lamp.energy = d.get("power", 1000.0)  # watts, or W/m^2 for a sun
        size = d.get("size", 0.25)
        if kind == "sun":
            lamp.angle = math.radians(size)
        elif kind == "area":
            lamp.size = size
        else:
            lamp.shadow_soft_size = size
        if kind == "spot":
            lamp.spot_size = math.radians(d.get("spot_angle", 45.0))
            lamp.spot_blend = d.get("spot_blend", 0.15)
        o = bpy.data.objects.new(d["name"], lamp)
        o.location = d.get("position", (0.0, 0.0, 3.0))
        _aim(o, d.get("direction", (0.0, 0.0, -1.0)))
        _on_lamp(lamp, o, d)
        bpy.context.scene.collection.objects.link(o)
        made.append(o)
    return made


def _on_lamp(lamp, o, d: dict) -> None:
    """The settings a lamp only has in the file when they were changed (orrunfx.look.LIGHT_LATER)."""
    if d.get("gel"):
        lamp.color = [a * b for a, b in zip(lamp.color, d["gel"], strict=True)]
    for ours, theirs in (("diffuse", "diffuse_factor"), ("glossy", "specular_factor"), ("transmission", "transmission_factor")):
        if ours in d:
            setattr(lamp, theirs, d[ours])
    if d.get("cast_shadow") is False:
        lamp.use_shadow = False
    if d.get("roll"):
        o.rotation_euler = (o.rotation_euler.to_matrix() @ Matrix.Rotation(math.radians(d["roll"]), 3, "Z")).to_euler()
    if d.get("visible_camera"):
        o.visible_camera = True
    if d.get("portal") and d.get("kind") == "area":
        lamp.shape, lamp.size_y = "RECTANGLE", d.get("size_y") or lamp.size
        lamp.cycles.is_portal = True
    if d.get("ies"):
        lamp.use_nodes = True
        nt = lamp.node_tree
        ies = nt.nodes.new("ShaderNodeTexIES")
        ies.mode, ies.filepath = "EXTERNAL", d["ies"]
        nt.links.new(ies.outputs["Fac"], next(n for n in nt.nodes if n.type == "EMISSION").inputs["Strength"])
    if d.get("pattern") or d.get("flap_length"):
        print(f"blender_look: the pattern and flaps of {d['name']!r} are Orrastra Render's own; Blender's lamp shines without them")


def world(look: dict) -> bpy.types.World:
    """The look's world: a constant colour, the viewport's ground/horizon/zenith gradient, or an HDRI."""
    d = look.get("world", {})
    w = bpy.data.worlds.new("Look")
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = d.get("strength", 1.0)
    kind = d.get("kind", "gradient")
    if kind == "const":
        bg.inputs["Color"].default_value = (*d.get("color", (0.05, 0.05, 0.05)), 1.0)
    elif kind == "hdri":
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(d["hdri"])
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value[2] = math.radians(d.get("rotation", 0.0))
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        _gradient(nt, bg, d)
    if look.get("night_picture"):
        _night(nt, bg, look["night_picture"])
    bpy.context.scene.world = w
    return w


def _night(nt, bg, d: dict) -> None:
    """The night sky (render/blender.py with_night) on top of the world, seen by the camera and in reflections; what
    the moons throw on the scene comes from their sun lamps, so it is not counted twice."""
    import array

    w, h = int(d["width"]), int(d["height"])
    px = array.array("f")
    with open(d["path"], "rb") as f:
        px.frombytes(f.read())
    image = bpy.data.images.new("night", w, h, float_buffer=True, alpha=False)
    image.colorspace_settings.name = "Linear Rec.709"
    out = array.array("f", [1.0]) * (w * h * 4)
    for y in range(h):  # Blender's rows start at the bottom
        row, to = px[(h - 1 - y) * w * 3 : (h - y) * w * 3], y * w * 4
        for c in range(3):
            out[to + c : to + w * 4 : 4] = row[c::3]
    image.pixels.foreach_set(out)
    image.pack()
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = image
    sky = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(env.outputs["Color"], sky.inputs["Color"])
    path = nt.nodes.new("ShaderNodeLightPath")
    seen = nt.nodes.new("ShaderNodeMath")
    seen.operation = "MAXIMUM"
    nt.links.new(path.outputs["Is Camera Ray"], seen.inputs[0])
    nt.links.new(path.outputs["Is Glossy Ray"], seen.inputs[1])
    nt.links.new(seen.outputs[0], sky.inputs["Strength"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(bg.outputs[0], add.inputs[0])
    nt.links.new(sky.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_WORLD").inputs["Surface"])


def _gradient(nt, bg, d) -> None:
    """horizon + (zenith - horizon) * max(z, 0)^0.6 + (ground - horizon) * max(-z, 0)^0.35, z = view dir Z:
    the same curve as the Lit viewport's sky()."""
    zen, hor, gnd = (Vector(d.get(k, (0.2, 0.2, 0.2))) for k in ("zenith", "horizon", "ground"))
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])

    def weight(sign: float, power: float):
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = sign
        nt.links.new(sep.outputs["Z"], mul.inputs[0])
        clamp = nt.nodes.new("ShaderNodeMath")
        clamp.operation = "MAXIMUM"
        clamp.inputs[1].default_value = 0.0
        nt.links.new(mul.outputs[0], clamp.inputs[0])
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = power
        nt.links.new(clamp.outputs[0], pw.inputs[0])
        return pw.outputs[0]

    def scaled(colour: Vector, w):
        node = nt.nodes.new("ShaderNodeVectorMath")
        node.operation = "SCALE"
        node.inputs[0].default_value = colour
        nt.links.new(w, node.inputs["Scale"])
        return node.outputs[0]

    up = scaled(zen - hor, weight(1.0, 0.6))
    down = scaled(gnd - hor, weight(-1.0, 0.35))
    add1 = nt.nodes.new("ShaderNodeVectorMath")
    add1.operation = "ADD"
    nt.links.new(up, add1.inputs[0])
    nt.links.new(down, add1.inputs[1])
    add2 = nt.nodes.new("ShaderNodeVectorMath")
    add2.operation = "ADD"
    add2.inputs[1].default_value = hor
    nt.links.new(add1.outputs[0], add2.inputs[0])
    nt.links.new(add2.outputs[0], bg.inputs["Color"])


def colour(look: dict) -> None:
    """View transform, exposure and working space (Blender 5 keeps a working space per blend file)."""
    scn = bpy.context.scene
    scn.view_settings.view_transform = look.get("view", "AgX")
    scn.view_settings.exposure = look.get("exposure", 0.0)
    if look.get("working_space", "Rec709") != "ACEScg":
        return
    cs = getattr(bpy.data, "colorspace", None)  # bpy.types.BlendFileColorspace, Blender 5.0+
    for name in ("ACEScg", "ACES AP1"):
        try:
            cs.working_space = name
            return
        except (AttributeError, TypeError, ValueError):
            continue
    print("blender_look: this Blender cannot render in ACEScg; colours stay in Rec.709")


def apply(look: dict) -> dict:
    """Lights, world and colour settings from the look. Returns what it made, for logging."""
    made = lights(look)
    if look.get("blockers"):
        print(f"blender_look: {len(look['blockers'])} blockers are Orrastra Render's own; Blender's lamps shine past them")
    world(look)
    colour(look)
    return {"lights": len(made), "world": look.get("world", {}).get("kind", "gradient")}
