# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenPBR Surface 1.1 (Academy Software Foundation): Orrastra's material schema (owner's choice, 2026-12-17).

OpenPBR is the industry's shared surface model (MaterialX ``open_pbr_surface``, Substance 3D, Houdini, Arnold,
Blender's exporters). This module holds its inputs with the specification's names and defaults (``OpenPBR``) and
reads and writes MaterialX documents (``read_mtlx``, ``write_mtlx``) with constant inputs or image textures. Orrastra
Render maps it onto its material (``orrunrender.openpbr.to_material``); texture export writes it
(``unified.texture_export``).

Source: OpenPBR Surface specification v1.1.2 (2026-10-28), https://academysoftwarefoundation.github.io/OpenPBR, and
its reference node definition and example materials (Apache-2.0; ``experimental/orrun-render/tests/data/openpbr``).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

VERSION = "1.1.2"
# OpenPBR emission is a luminance in nits (cd/m^2); the renderer's emission is radiance with the sun and sky in the
# same units. 683 lm/W at 555 nm (Lagarde and de Rousiers 2014, the conversion the specification points to).
NITS_PER_UNIT = 683.0

Color = tuple[float, float, float]


@dataclass(frozen=True)
class OpenPBR:
    """``open_pbr_surface`` inputs, names and defaults as the specification's node definition."""

    base_weight: float = 1.0
    base_color: Color = (0.8, 0.8, 0.8)
    base_diffuse_roughness: float = 0.0
    base_metalness: float = 0.0
    specular_weight: float = 1.0
    specular_color: Color = (1.0, 1.0, 1.0)
    specular_roughness: float = 0.3
    specular_ior: float = 1.5
    specular_roughness_anisotropy: float = 0.0
    transmission_weight: float = 0.0
    transmission_color: Color = (1.0, 1.0, 1.0)
    transmission_depth: float = 0.0
    transmission_scatter: Color = (0.0, 0.0, 0.0)
    transmission_scatter_anisotropy: float = 0.0
    transmission_dispersion_scale: float = 0.0
    transmission_dispersion_abbe_number: float = 20.0
    subsurface_weight: float = 0.0
    subsurface_color: Color = (0.8, 0.8, 0.8)
    subsurface_radius: float = 1.0
    subsurface_radius_scale: Color = (1.0, 0.5, 0.25)
    subsurface_scatter_anisotropy: float = 0.0
    fuzz_weight: float = 0.0
    fuzz_color: Color = (1.0, 1.0, 1.0)
    fuzz_roughness: float = 0.5
    coat_weight: float = 0.0
    coat_color: Color = (1.0, 1.0, 1.0)
    coat_roughness: float = 0.0
    coat_roughness_anisotropy: float = 0.0
    coat_ior: float = 1.6
    coat_darkening: float = 1.0
    thin_film_weight: float = 0.0
    thin_film_thickness: float = 0.5
    thin_film_ior: float = 1.4
    emission_luminance: float = 0.0
    emission_color: Color = (1.0, 1.0, 1.0)
    geometry_opacity: float = 1.0
    geometry_thin_walled: bool = False
    # not an OpenPBR input: the renderer's tangent for anisotropy (world axis projected on the surface), standing in
    # for geometry_tangent where a surface has no UVs
    tangent_axis: Color = (1.0, 0.0, 0.0)
    name: str = field(default="", compare=False)


INPUTS = tuple(f.name for f in fields(OpenPBR) if f.name not in ("tangent_axis", "name"))
_TYPES = {f.name: f.type for f in fields(OpenPBR)}


def _parse(t: str, v: str):
    if t == "boolean":
        return v.strip().lower() == "true"
    if t in ("color3", "vector3"):
        x = [float(s) for s in v.split(",")]
        return (x[0], x[1], x[2])
    return float(v)


def _fmt(v) -> tuple[str, str]:
    if isinstance(v, bool):
        return "boolean", "true" if v else "false"
    if isinstance(v, tuple):
        return "color3", ", ".join(f"{float(x):.6g}" for x in v)
    return "float", f"{float(v):.6g}"


@dataclass
class MtlxMaterial:
    """One ``surfacematerial`` of a MaterialX document: its OpenPBR constants and the image file bound to each input
    that a texture drives (path as written, relative to the document)."""

    surface: OpenPBR
    textures: dict[str, str] = field(default_factory=dict)
    colorspace: str = "acescg"
    # written only (texture export): a tangent-space normal map (glTF convention, +y up) and a height map
    # (displacement along the normal: file, scene units at 1.0, value at the surface)
    normal_map: str = ""
    displacement: tuple[str, float, float] | None = None


def read_mtlx(path: str | Path) -> list[MtlxMaterial]:
    """Every ``open_pbr_surface`` material in a MaterialX file: constant inputs, and ``image``/``tiledimage`` nodes
    on inputs (their file names). Inputs a node graph computes otherwise keep the default."""
    root = ET.parse(path).getroot()
    cs = root.get("colorspace", "lin_rec709")
    nodes = {n.get("name"): n for n in root.iter() if n.get("name")}
    out = []
    for sh in root.iter("open_pbr_surface"):
        kw: dict = {"name": sh.get("name", "")}
        tex = {}
        for i in sh.findall("input"):
            name = i.get("name")
            if name not in _TYPES:
                continue
            value = i.get("value")
            if value is not None:
                kw[name] = _parse(i.get("type", "float"), value)
            src = nodes.get(i.get("nodename") or "")
            if src is not None and src.tag in ("image", "tiledimage"):
                f = next((x.get("value") for x in src.findall("input") if x.get("name") == "file"), None)
                if f:
                    tex[name] = f
        for m in root.iter("surfacematerial"):
            for i in m.findall("input"):
                if i.get("nodename") == sh.get("name"):
                    kw["name"] = m.get("name", kw["name"])
        out.append(MtlxMaterial(OpenPBR(**kw), tex, cs))
    return out


def write_mtlx(path: str | Path, materials: list[MtlxMaterial], colorspace: str = "lin_rec709") -> Path:
    """A MaterialX 1.39 document with one ``surfacematerial`` + ``open_pbr_surface`` per material. Inputs that differ
    from the default are written; inputs with a texture get an ``image`` node (colour inputs read in
    ``colorspace``, others raw)."""
    path = Path(path)
    root = ET.Element("materialx", version="1.39", colorspace=colorspace)
    default = OpenPBR()
    for k, mm in enumerate(materials):
        o = mm.surface
        base = (o.name or f"material{k}").replace(" ", "_")
        sh_name = f"{base}_open_pbr_surface"
        for inp, f in mm.textures.items():
            t, _ = _fmt(getattr(o, inp))
            img = ET.SubElement(root, "image", name=f"{base}_{inp}_image", type=t)
            fi = ET.SubElement(img, "input", name="file", type="filename", value=f)
            if t == "color3":  # 8-bit images hold sRGB-encoded colour
                fi.set("colorspace", "srgb_texture" if f.lower().endswith((".png", ".jpg", ".jpeg")) else colorspace)
        if mm.normal_map:
            img = ET.SubElement(root, "image", name=f"{base}_normal_image", type="vector3")
            ET.SubElement(img, "input", name="file", type="filename", value=mm.normal_map)
            nm = ET.SubElement(root, "normalmap", name=f"{base}_normalmap", type="vector3")
            ET.SubElement(nm, "input", name="in", type="vector3", nodename=f"{base}_normal_image")
        sh = ET.SubElement(root, "open_pbr_surface", name=sh_name, type="surfaceshader")
        for inp in INPUTS:
            v = getattr(o, inp)
            t, s = _fmt(v)
            if inp in mm.textures:
                ET.SubElement(sh, "input", name=inp, type=t, nodename=f"{base}_{inp}_image")
            elif v != getattr(default, inp):
                ET.SubElement(sh, "input", name=inp, type=t, value=s)
        if mm.normal_map:
            ET.SubElement(sh, "input", name="geometry_normal", type="vector3", nodename=f"{base}_normalmap")
        mat = ET.SubElement(root, "surfacematerial", name=base, type="material")
        ET.SubElement(mat, "input", name="surfaceshader", type="surfaceshader", nodename=sh_name)
        if mm.displacement is not None:
            f, scale, mid = mm.displacement
            img = ET.SubElement(root, "image", name=f"{base}_height_image", type="float")
            ET.SubElement(img, "input", name="file", type="filename", value=f)
            sub = ET.SubElement(root, "subtract", name=f"{base}_height_centred", type="float")
            ET.SubElement(sub, "input", name="in1", type="float", nodename=f"{base}_height_image")
            ET.SubElement(sub, "input", name="in2", type="float", value=f"{float(mid):.6g}")
            dsp = ET.SubElement(root, "displacement", name=f"{base}_displacement", type="displacementshader")
            ET.SubElement(dsp, "input", name="displacement", type="float", nodename=f"{base}_height_centred")
            ET.SubElement(dsp, "input", name="scale", type="float", value=f"{float(scale):.6g}")
            ET.SubElement(mat, "input", name="displacementshader", type="displacementshader",
                          nodename=f"{base}_displacement")
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, xml_declaration=True, encoding="utf-8")
    return path


def with_inputs(o: OpenPBR, **kw) -> OpenPBR:
    """A copy with some inputs changed (names checked)."""
    bad = set(kw) - set(_TYPES)
    if bad:
        raise KeyError(f"not OpenPBR inputs: {sorted(bad)}")
    return replace(o, **kw)

