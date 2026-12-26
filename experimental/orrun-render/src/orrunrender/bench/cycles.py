"""Render an Orrastra Render Scene in Blender Cycles, through the ``bpy`` module (``pip install bpy``).

The scene is rebuilt one to one: the same triangles, Lambertian albedo, two-sided emission (an Emission
shader with strength 1 gives the same radiance as our ``emission``), constant world colour, pinhole
camera with the same horizontal field of view, box pixel filter one pixel wide, no clamping, no
denoising, no adaptive sampling and the same "Max Bounces".

2D surfels become one disc mesh each, cut at 3 sigma like ours. The disc's UVs hold the local
coordinates in units of sigma, and its shader mixes a Transparent BSDF with a Diffuse BSDF by
``opacity * exp(-0.5 * (u^2 + v^2))``: in expectation that is exactly our stochastic surfel.
Round 3D Gaussians have no Cycles equivalent, so scenes that hold them are refused.

Subsurface (R3) uses Cycles' "Subsurface Scattering" node with the Random Walk method: Color = albedo,
Scale 1, Radius = ``subsurface_radius``, the same IOR and roughness, anisotropy 0, mixed with the
Diffuse BSDF by the ``subsurface`` weight. On surfel discs Cycles' walk stops at every disc face
whatever its alpha (it does not run the shader inside the walk), which is one way it differs from ours.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from .. import spectral as sp
from ..scene import CUTOFF_SIGMA, Scene

DISC_SEGMENTS = 32


@dataclass
class CyclesResult:
    image: np.ndarray  # (h, w, 3) float32, row 0 at the top
    seconds: float  # render time only (scene build excluded)
    samples: int
    device: str


def _bpy():
    try:
        import bpy  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - depends on the machine
        raise RuntimeError("Cycles benchmarks need Blender's Python module: pip install bpy") from e
    return bpy


def _set_device(bpy, scene, device: str) -> str:
    if device.upper() == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return kind
    scene.cycles.device = "CPU"
    return "CPU"


def _subsurface(nt, diff, weight: float, radius, ior: float, rough: float, albedo):
    """Mix a Random Walk subsurface node into ``diff``; returns the shader output to use."""
    if weight <= 0.0:
        return diff.outputs[0]
    sss = nt.nodes.new("ShaderNodeSubsurfaceScattering")
    sss.falloff = "RANDOM_WALK"
    sss.inputs["Color"].default_value = (*albedo, 1.0)
    sss.inputs["Scale"].default_value = 1.0
    sss.inputs["Radius"].default_value = tuple(radius)
    sss.inputs["IOR"].default_value = ior
    sss.inputs["Roughness"].default_value = rough
    if "Anisotropy" in sss.inputs:
        sss.inputs["Anisotropy"].default_value = 0.0
    if weight >= 1.0:
        return sss.outputs[0]
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = weight
    nt.links.new(diff.outputs[0], mix.inputs[1])
    nt.links.new(sss.outputs[0], mix.inputs[2])
    return mix.outputs[0]


def _principled(nt, b, albedo, subsurface: float, radius):
    """A Principled BSDF node with the same inputs as ``orrunrender.principled.Principled`` (multiscatter
    GGX, random-walk subsurface, as Blender's defaults)."""
    node = nt.nodes.new("ShaderNodeBsdfPrincipled")
    node.distribution = "MULTI_GGX"
    node.subsurface_method = "RANDOM_WALK"
    vals = {
        "Base Color": (*albedo, 1.0), "Metallic": b.metallic, "Roughness": b.roughness, "IOR": b.ior,
        "Specular IOR Level": b.specular_ior_level, "Specular Tint": (*b.specular_tint, 1.0),
        "Transmission Weight": b.transmission_weight, "Coat Weight": b.coat_weight,
        "Coat Roughness": b.coat_roughness, "Coat IOR": b.coat_ior, "Coat Tint": (*b.coat_tint, 1.0),
        "Sheen Weight": b.sheen_weight, "Sheen Roughness": b.sheen_roughness, "Sheen Tint": (*b.sheen_tint, 1.0),
        "Subsurface Weight": subsurface, "Subsurface Radius": tuple(radius), "Subsurface Scale": 1.0,
        "Emission Strength": 0.0,
    }
    for k, v in vals.items():
        node.inputs[k].default_value = v
    return node


def _material(bpy, name: str, m):
    albedo, emission = m.albedo, tuple(sp.emission_rgb(m))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if getattr(m, "bsdf", None) is not None:
        surf = _principled(nt, m.bsdf, albedo, m.subsurface, m.subsurface_radius).outputs[0]
    else:
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (*albedo, 1.0)
        diff.inputs["Roughness"].default_value = 0.0
        surf = _subsurface(nt, diff, m.subsurface, m.subsurface_radius, m.subsurface_ior, m.subsurface_roughness,
                           albedo)
    if max(emission) > 0:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*emission, 1.0)
        em.inputs["Strength"].default_value = 1.0
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(surf, add.inputs[0])
        nt.links.new(em.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Surface"])
        for owner in (mat, getattr(mat, "cycles", None)):
            if owner is not None and hasattr(owner, "emission_sampling"):
                owner.emission_sampling = "FRONT_BACK"
    else:
        nt.links.new(surf, out.inputs["Surface"])
    return mat


def _surfel_material(bpy, g):
    mat = bpy.data.materials.new("orrun_surfels")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "gs_local"
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(uv.outputs[0], dot.inputs[0])
    nt.links.new(uv.outputs[0], dot.inputs[1])
    m2 = dot.outputs["Value"]
    half = nt.nodes.new("ShaderNodeMath")
    half.operation = "MULTIPLY"
    half.inputs[1].default_value = -0.5
    nt.links.new(m2, half.inputs[0])
    ex = nt.nodes.new("ShaderNodeMath")
    ex.operation = "EXPONENT"
    nt.links.new(half.outputs[0], ex.inputs[0])
    inside = nt.nodes.new("ShaderNodeMath")
    inside.operation = "LESS_THAN"
    inside.inputs[1].default_value = CUTOFF_SIGMA**2
    nt.links.new(m2, inside.inputs[0])
    op = nt.nodes.new("ShaderNodeAttribute")
    op.attribute_type = "GEOMETRY"
    op.attribute_name = "gs_opacity"
    a1 = nt.nodes.new("ShaderNodeMath")
    a1.operation = "MULTIPLY"
    nt.links.new(ex.outputs[0], a1.inputs[0])
    nt.links.new(inside.outputs[0], a1.inputs[1])
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    nt.links.new(a1.outputs[0], alpha.inputs[0])
    nt.links.new(op.outputs["Fac"], alpha.inputs[1])
    alb = nt.nodes.new("ShaderNodeAttribute")
    alb.attribute_type = "GEOMETRY"
    alb.attribute_name = "gs_albedo"
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Roughness"].default_value = 0.0
    nt.links.new(alb.outputs["Color"], diff.inputs["Color"])
    surf = diff.outputs[0]
    if np.any(g.subsurface > 0):
        w = nt.nodes.new("ShaderNodeAttribute")
        w.attribute_type = "GEOMETRY"
        w.attribute_name = "gs_sss"
        rad = nt.nodes.new("ShaderNodeAttribute")
        rad.attribute_type = "GEOMETRY"
        rad.attribute_name = "gs_sss_r"
        sss = nt.nodes.new("ShaderNodeSubsurfaceScattering")
        sss.falloff = "RANDOM_WALK"
        nt.links.new(alb.outputs["Color"], sss.inputs["Color"])
        sss.inputs["Scale"].default_value = 1.0
        nt.links.new(rad.outputs["Vector"], sss.inputs["Radius"])
        sss.inputs["IOR"].default_value = g.subsurface_ior
        sss.inputs["Roughness"].default_value = g.subsurface_roughness
        if "Anisotropy" in sss.inputs:
            sss.inputs["Anisotropy"].default_value = 0.0
        smix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(w.outputs["Fac"], smix.inputs["Fac"])
        nt.links.new(diff.outputs[0], smix.inputs[1])
        nt.links.new(sss.outputs[0], smix.inputs[2])
        surf = smix.outputs[0]
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha.outputs[0], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(surf, mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _hair_curves(bpy, st):
    """FR8 strands as Cycles curves: the same control points and radii (Catmull-Rom curves, as Cycles' own
    hair curves; linear strands as one straight two-point curve per segment), shaded by Principled Hair with the
    Huang model and the same melanin, redness, roughness and tilt."""
    off = st.offsets
    if st.basis == "linear":  # one straight curve per segment
        a = np.concatenate([np.arange(off[s], off[s + 1] - 1) for s in range(len(st))])
        pts = np.stack([st.points[a], st.points[a + 1]], axis=1).reshape(-1, 3)
        rad = 0.5 * np.stack([st.widths[a], st.widths[a + 1]], axis=1).ravel()
        rows = np.repeat(st.hair, st.counts - 1, axis=0)
        sizes = [2] * len(a)
    else:
        pts, rad, rows, sizes = st.points, 0.5 * st.widths, st.hair, [int(c) for c in st.counts]
    cv = bpy.data.hair_curves.new("orrun_hair")
    cv.add_curves(sizes)  # Blender's hair curves are Catmull-Rom (a two-point one is straight)
    cv.position_data.foreach_set("vector", np.asarray(pts, np.float32).ravel())
    ra = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.asarray(rad, np.float32))
    for i, key in enumerate(("orrun_melanin", "orrun_redness", "orrun_rough")):
        a = cv.attributes.new(key, "FLOAT", "CURVE")
        a.data.foreach_set("value", rows[:, i].astype(np.float32))
    a = cv.attributes.new("orrun_tilt", "FLOAT", "CURVE")
    a.data.foreach_set("value", np.radians(rows[:, 4]).astype(np.float32))

    mat = bpy.data.materials.new("orrun_hair")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hb = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hb.model = "HUANG"
    hb.parametrization = "MELANIN"
    hb.inputs["IOR"].default_value = 1.55
    hb.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    for name, val in (("Random Color", 0.0), ("Random Roughness", 0.0), ("Aspect Ratio", 1.0),
                      ("Reflection", 1.0), ("Transmission", 1.0), ("Secondary Reflection", 1.0)):
        if name in hb.inputs:
            hb.inputs[name].default_value = val
    for key, inp in (("orrun_melanin", "Melanin"), ("orrun_redness", "Melanin Redness"),
                     ("orrun_rough", "Roughness"), ("orrun_tilt", "Offset")):
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_type = "GEOMETRY"
        at.attribute_name = key
        nt.links.new(at.outputs["Fac"], hb.inputs[inp])
    nt.links.new(hb.outputs[0], out.inputs["Surface"])
    cv.materials.append(mat)
    return cv


def _surfel_mesh(bpy, g):
    if not np.all(g.is_surfel):
        raise ValueError("Cycles benchmark scenes can hold only 2D surfels (round 3D Gaussians have no Cycles equivalent)")
    if not np.any(g.is_surfel):
        return None
    keep = g.is_surfel
    from ..scene import Gaussians  # noqa: PLC0415

    g = Gaussians(g.positions[keep], g.scales[keep], g.rotations[keep], g.opacities[keep], g.albedos[keep],
                  g.subsurface[keep], g.subsurface_radius[keep], g.subsurface_ior, g.subsurface_roughness)
    rot = g.rotation_matrices()
    n = len(g)
    k = DISC_SEGMENTS
    ang = 2 * math.pi * np.arange(k) / k
    # local disc coordinates in units of sigma, centre first, then the rim at 3 sigma
    local = np.concatenate([[[0.0, 0.0]], CUTOFF_SIGMA * np.column_stack([np.cos(ang), np.sin(ang)])])
    verts = (g.positions[:, None, :]
             + local[None, :, 0:1] * (g.scales[:, None, 0:1] * rot[:, None, :, 0])
             + local[None, :, 1:2] * (g.scales[:, None, 1:2] * rot[:, None, :, 1]))
    verts = verts.reshape(-1, 3)
    base = (np.arange(n) * (k + 1))[:, None]
    j = np.arange(k)
    tris = np.stack([np.zeros(k, int), 1 + j, 1 + (j + 1) % k], axis=1)[None] + base[:, :, None]
    tris = tris.reshape(-1, 3)
    me = bpy.data.meshes.new("orrun_surfels")
    me.from_pydata(verts.tolist(), [], tris.tolist())
    me.update()
    uvl = me.uv_layers.new(name="gs_local")
    corner_local = local[tris.reshape(-1) % (k + 1)]
    uvl.data.foreach_set("uv", corner_local.astype(np.float32).ravel())
    face_owner = np.repeat(np.arange(n), k)
    opa = me.attributes.new("gs_opacity", "FLOAT", "FACE")
    opa.data.foreach_set("value", g.opacities[face_owner].astype(np.float32))
    col = me.attributes.new("gs_albedo", "FLOAT_COLOR", "FACE")
    rgba = np.column_stack([g.albedos[face_owner], np.ones(len(face_owner))]).astype(np.float32)
    col.data.foreach_set("color", rgba.ravel())
    if np.any(g.subsurface > 0):
        ws = me.attributes.new("gs_sss", "FLOAT", "FACE")
        ws.data.foreach_set("value", g.subsurface[face_owner].astype(np.float32))
        rs = me.attributes.new("gs_sss_r", "FLOAT_VECTOR", "FACE")
        rs.data.foreach_set("vector", g.subsurface_radius[face_owner].astype(np.float32).ravel())
    return me


def _lamp(bpy, la, name: str):
    """A Blender light object matching an orrunrender Lamp (same units, rotation and conventions)."""
    ld = bpy.data.lights.new(name, la.kind.upper())
    ld.color = tuple(la.color)
    ld.energy = float(la.power)
    if la.kind in ("point", "spot"):
        ld.shadow_soft_size = max(float(la.radius), 1e-3)
        ld.use_soft_falloff = False  # a true sphere light, as ours
    if la.kind == "spot":
        ld.spot_size = float(la.spot_size)
        ld.spot_blend = float(la.spot_blend)
    if la.kind == "area":
        ld.shape = "ELLIPSE" if la.shape == "ellipse" else "RECTANGLE"
        ld.size, ld.size_y = map(float, la.size)
        ld.spread = float(getattr(la, "spread", math.pi))
    if la.kind == "sun":
        ld.angle = float(la.angle)
    ob = bpy.data.objects.new(name, ld)
    ob.location = tuple(la.position)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = tuple(la.rotation)
    return ob


def _fog(bpy, sc, vol) -> None:
    """The lighting system's fog (``orrunrender.fog``, from ``vol.meta["fog"]``) as a box with a Principled Volume:
    Color = the albedo, Absorption Color black (absorption = (1 - color) density, as ours), Anisotropy g and
    Density = sigma_t (height fog: sigma_t min(1, 2^(-(z - base) / height)) from Object coordinates = world)."""
    f = vol.meta["fog"]
    if f.get("noise", 0.0) > 0.0:
        raise NotImplementedError("patchy fog (noise) has no Cycles node equivalent here; check even or height fog")
    lo, hi = np.asarray(f["lo"], float), np.asarray(f["hi"], float)
    c = 0.5 * (lo + hi)
    hs = 0.5 * (hi - lo)
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    v = [tuple(c + hs * np.array(k)) for k in corners]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new("orrun_fog")
    me.from_pydata(v, [], faces)
    me.update()
    mat = bpy.data.materials.new("orrun_fog")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*f["color"], 1.0)
    pv.inputs["Absorption Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    pv.inputs["Anisotropy"].default_value = float(f["anisotropy"])
    sigma = float(f["sigma"])
    if f.get("height", 0.0) > 0.0:
        coord = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(coord.outputs["Object"], sep.inputs[0])

        def op(kind, a, b):
            n = nt.nodes.new("ShaderNodeMath")
            n.operation = kind
            for i, x in enumerate((a, b)):
                if isinstance(x, (int, float)):
                    n.inputs[i].default_value = float(x)
                else:
                    nt.links.new(x, n.inputs[i])
            return n.outputs[0]

        e = op("MULTIPLY", op("SUBTRACT", sep.outputs["Z"], float(f["base"])), -1.0 / float(f["height"]))
        nt.links.new(op("MULTIPLY", op("MINIMUM", op("POWER", 2.0, e), 1.0), sigma), pv.inputs["Density"])
    else:
        pv.inputs["Density"].default_value = sigma
    nt.links.new(pv.outputs[0], out.inputs["Volume"])
    me.materials.append(mat)
    sc.collection.objects.link(bpy.data.objects.new("orrun_fog", me))
    sc.cycles.volume_bounces = sc.cycles.max_bounces


def write_hdr(path: str, img: np.ndarray) -> None:
    """A Radiance RGBE .hdr (flat scanlines, row 0 at the top) of a linear float image (h, w, 3)."""
    a = np.maximum(np.asarray(img, np.float64)[..., :3], 0.0)
    m = a.max(-1)
    e = np.where(m > 1e-32, np.floor(np.log2(np.maximum(m, 1e-32))) + 1.0, -128.0)
    scale = np.where(m > 1e-32, 256.0 / np.exp2(e), 0.0)
    rgbe = np.zeros(a.shape[:2] + (4,), np.uint8)
    rgbe[..., :3] = np.clip(np.floor(a * scale[..., None]), 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, np.clip(e + 128.0, 0, 255), 0).astype(np.uint8)
    h, w = a.shape[:2]
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode() + rgbe.tobytes())


def _world(bpy, world, bg, scene: Scene) -> None:
    """The gradient sky (render/blender_look.py's node set: the same formula as ``Sky.radiance``) or the HDRI
    (Environment Texture, equirectangular, a Mapping node's Z rotation; the image goes to Cycles as a Radiance .hdr)."""
    nt = world.node_tree
    env = getattr(scene, "env_map", None)
    if env is not None:
        img = np.ascontiguousarray(env.image, np.float32)
        h, w = img.shape[:2]
        # an image made in memory goes out as a Radiance .hdr (Blender's own save encodes generated float images
        # with the display transform, and an unsaved generated image renders blank)
        path = os.path.join(tempfile.mkdtemp(prefix="orrun_env"), "env.hdr")
        write_hdr(path, img)
        im = bpy.data.images.load(path)
        im.colorspace_settings.name = "Linear Rec.709"
        tex = nt.nodes.new("ShaderNodeTexEnvironment")
        tex.image = im
        tex.interpolation = "Linear"
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(env.rotation_deg))
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = float(env.strength)
        return
    sky = getattr(scene, "sky", None)
    if sky is None:
        return
    # radiance = hor + (zen - hor) max(z, 0)^0.6 + (gnd - hor) max(-z, 0)^0.35 (scene.Sky)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])

    def math_node(op, a, b=None):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = float(v)
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    z = sep.outputs["Z"]
    up = math_node("POWER", math_node("MAXIMUM", z, 0.0), 0.6)
    dn = math_node("POWER", math_node("MAXIMUM", math_node("MULTIPLY", z, -1.0), 0.0), 0.35)

    def mix(t, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = "MIX"
        nt.links.new(t, n.inputs["Factor"])
        if isinstance(a, tuple):
            n.inputs[6].default_value = (*a, 1.0)
        else:
            nt.links.new(a, n.inputs[6])
        n.inputs[7].default_value = (*b, 1.0)
        return n.outputs[2]

    c = mix(up, tuple(sky.horizon), tuple(sky.zenith))
    c = mix(dn, c, tuple(sky.ground))
    nt.links.new(c, bg.inputs["Color"])


def build(scene: Scene, spp: int, device: str = "GPU", seed: int = 0, time_limit: float = 0.0, extra=None):
    """The Cycles scene. ``extra(bpy, scene)`` adds objects of its own (the field reference imports the prop's
    original glTF mesh and textures there)."""
    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    used = _set_device(bpy, sc, device)
    cy = sc.cycles
    cy.samples = int(spp)
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.seed = int(seed)
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    cy.blur_glossy = 0.0  # Filter Glossy blurs sharp lobes after a diffuse bounce (biased); off for a fair reference
    cy.caustics_reflective = True
    cy.caustics_refractive = True
    cy.max_bounces = scene.max_bounces
    cy.diffuse_bounces = scene.max_bounces
    cy.glossy_bounces = scene.max_bounces
    cy.transmission_bounces = scene.max_bounces
    cy.transparent_max_bounces = 256
    cy.pixel_filter_type = "BOX"
    cy.filter_width = 1.0
    cy.time_limit = float(time_limit)
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    cam = scene.camera
    sc.render.resolution_x = cam.width
    sc.render.resolution_y = cam.height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGB"

    world = bpy.data.worlds.new("orrun_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background") or world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*scene.environment, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    sc.world = world
    _world(bpy, world, bg, scene)

    mats = [_material(bpy, f"m{i}", m) for i, m in enumerate(scene.materials)]
    if scene.fields:
        raise NotImplementedError("field objects don't export yet: give the reference their mesh view")
    for mesh in scene.meshes:
        me = bpy.data.meshes.new(mesh.name)
        me.from_pydata(mesh.vertices.tolist(), [], mesh.triangles.tolist())
        me.update()
        me.materials.append(mats[mesh.material])
        sc.collection.objects.link(bpy.data.objects.new(mesh.name, me))
    if scene.gaussians is not None and len(scene.gaussians):
        if (scene.gaussians.material >= 0).any():
            raise NotImplementedError("the Cycles reference does not shade Principled splats yet (Gaussians.material)")
        me = _surfel_mesh(bpy, scene.gaussians)
        if me is not None:
            me.materials.append(_surfel_material(bpy, scene.gaussians))
            sc.collection.objects.link(bpy.data.objects.new("orrun_surfels", me))
    for i, st in enumerate(scene.strands):  # FR8
        sc.collection.objects.link(bpy.data.objects.new(f"orrun_hair{i}", _hair_curves(bpy, st)))
        sc.cycles_curves.shape = "THICK"
        sc.cycles_curves.subdivisions = 0

    for i, la in enumerate(scene.lamps):
        sc.collection.objects.link(_lamp(bpy, la, la.name or f"lamp{i}"))
    for vol in getattr(scene, "volumes", []) or []:
        if "fog" not in getattr(vol, "meta", {}):
            raise NotImplementedError("the Cycles reference rebuilds fog volumes only (orrunrender.fog)")
        _fog(bpy, sc, vol)

    import mathutils  # noqa: PLC0415

    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.angle = math.radians(cam.fov_deg)
    cd.clip_start = 1e-3
    cd.clip_end = 1e4
    co = bpy.data.objects.new("cam", cd)
    co.location = cam.position
    direction = mathutils.Vector(cam.target) - mathutils.Vector(cam.position)
    co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(co)
    sc.camera = co
    if extra is not None:
        extra(bpy, sc)
    return bpy, sc, used


def render(scene: Scene, spp: int = 256, device: str = "GPU", seed: int = 0, time_limit: float = 0.0,
           extra=None) -> CyclesResult:
    """Render in Cycles. With ``time_limit`` > 0, Cycles stops after that many seconds (equal-time runs)
    and ``spp`` is only the upper limit."""
    bpy, sc, used = build(scene, spp, device, seed, time_limit, extra)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cycles.exr")
        sc.render.filepath = path
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        seconds = time.perf_counter() - t0
        img = bpy.data.images.load(path)
        w, h = img.size
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, img.channels)[::-1, :, :3].copy()
        bpy.data.images.remove(img)
    return CyclesResult(px, seconds, int(spp), used)


def render_cached(scene: Scene, spp: int = 256, device: str = "GPU", seed: int = 0, extra=None,
                  extra_key=None, log=print) -> CyclesResult:
    """``render`` through the reference cache (``bench.ref_cache``, on when ``ORRUN_REF_CACHE`` is set): keyed on
    the scene, spp, device, seed, Blender's version and this adapter's source. ``extra`` hooks are code the key
    can't see, so they need ``extra_key`` (whatever decides what the hook adds, e.g. the glTF's file digest)."""
    import sys  # noqa: PLC0415

    from . import ref_cache as RC  # noqa: PLC0415

    if extra is not None and extra_key is None:
        return render(scene, spp, device, seed, extra=extra)
    k = RC.key("cycles", scene, int(spp), device, int(seed), extra_key, RC.version("bpy"),
               RC.source(sys.modules[__name__], sp))
    return RC.cached("cycles", k, lambda: render(scene, spp, device, seed, extra=extra), log)


# Blender's pass names (multilayer EXR) and the Render Layers node's socket for each
PASSES = {"DiffDir": ("diffuse_direct", "Diffuse Direct"), "DiffInd": ("diffuse_indirect", "Diffuse Indirect"),
          "DiffCol": ("diffuse_color", "Diffuse Color"), "GlossDir": ("glossy_direct", "Glossy Direct"),
          "GlossInd": ("glossy_indirect", "Glossy Indirect"), "GlossCol": ("glossy_color", "Glossy Color"),
          "TransDir": ("transmission_direct", "Transmission Direct"),
          "TransInd": ("transmission_indirect", "Transmission Indirect"),
          "TransCol": ("transmission_color", "Transmission Color"), "Emit": ("emit", "Emission"),
          "Env": ("environment", "Environment"), "Combined": (None, "Image")}
PASS_NAMES = tuple(k for k in PASSES if k != "Combined")


def render_passes(scene: Scene, spp: int = 256, device: str = "GPU", seed: int = 0, extra=None) -> dict[str, np.ndarray]:
    """Cycles' light and colour passes (Blender's names: ``PASS_NAMES`` and ``Combined``), each (h, w, 3)
    float32 with row 0 at the top: the reference for ``orrunrender.aov``. Blender 5's headless render
    writes only Combined into its own EXR, so each pass goes out through a compositor File Output node
    (one plain EXR each, read back with OpenEXR)."""
    import OpenEXR  # noqa: PLC0415

    bpy, sc, _used = build(scene, spp, device, seed, extra=extra)
    vl = sc.view_layers[0]
    for prop, _sock in PASSES.values():
        if prop:
            setattr(vl, f"use_pass_{prop}", True)
    sc.render.compositor_device = "CPU"
    tree = bpy.data.node_groups.new("orrun_passes", "CompositorNodeTree")
    sc.compositing_node_group = tree
    rl = tree.nodes.new("CompositorNodeRLayers")
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (_prop, sock) in PASSES.items():
            fo = tree.nodes.new("CompositorNodeOutputFile")
            fo.format.media_type = "IMAGE"
            fo.format.file_format = "OPEN_EXR"
            fo.format.color_depth = "32"
            fo.format.color_mode = "RGB"
            fo.directory = tmp + os.sep
            fo.file_name = name
            fo.file_output_items.new("RGBA", "_")
            tree.links.new(rl.outputs[sock], fo.inputs[0])
        bpy.ops.render.render(write_still=False)
        for name in PASSES:
            path = next(os.path.join(tmp, f) for f in os.listdir(tmp) if f.startswith(name + "_"))
            with OpenEXR.File(path, separate_channels=True) as f:
                ch = f.channels()
                out[name] = np.stack([ch[c].pixels for c in "RGB"], axis=-1).astype(np.float32)  # EXR rows: top first
    return out
