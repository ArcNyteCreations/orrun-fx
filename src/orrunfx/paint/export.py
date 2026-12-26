# SPDX-License-Identifier: GPL-3.0-or-later
"""Export presets for painted fields (``paint_export``): the UV bake of ``unified.texture_export`` (clean quads
with UVs, every tile channel read at the covered texels) written the way each target app wants its maps.

| preset | maps | normal | mesh |
|---|---|---|---|
| gltf | base colour + alpha, ORM (occlusion, roughness, metal), normal, emission, coat, height | OpenGL (+Y) | glTF 2.0 |
| usd | as gltf, plus separate roughness, metalness, opacity | OpenGL | OpenUSD + MaterialX |
| unreal | ``T_<name>_BC`` (+alpha), ``_ORM``, ``_N``, ``_E``, ``_H`` | DirectX (-Y) | OBJ (+ USD for UDIM) |
| unity | ``<name>_Albedo`` (+alpha), ``_MetallicSmoothness`` (R metal, A 1 - roughness), ``_Normal``, ``_Emission``, ``_Height`` | OpenGL | OBJ |
| blender | ``<name>_BaseColor``, ``_Roughness``, ``_Metallic``, ``_Normal``, ``_Alpha``, ``_Emission``, ``_Height``, ``_Coat`` (Cycles' Principled inputs) | OpenGL | OBJ + USD |

``exr``: the linear maps (roughness, metal, height in mm, emission, coat; base colour as linear Rec.709) are written
as half-float EXR (splatchar's writer, no outside library); 8-bit PNG otherwise (colour sRGB). ``udim`` k: the atlas
is baked k x k times larger and cut into tiles ``<map>.1001.png`` ... (u across, v up: 1001 + i + 10 j), the
mesh's UVs scaled by k (OBJ and USD carry them; glTF has no UDIM). A PNG height map is 16-bit, 0..1 standing for
the range in ``<name>.scales.json`` (also the result's ``scales``), as is the largest emission a PNG was divided by.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PRESETS = {
    "gltf": {"about": "glTF 2.0 with KHR_materials (ORM packed), for the web, Godot, Three.js, Blender", "dx": False},
    "usd": {"about": "OpenUSD + MaterialX OpenPBR, for film pipelines (Houdini, Maya, Omniverse)", "dx": False},
    "unreal": {"about": "Unreal Engine: BaseColor, ORM packed, DirectX normal (T_ names)", "dx": True},
    "unity": {"about": "Unity (URP/HDRP Lit): Albedo + alpha, MetallicSmoothness, OpenGL normal", "dx": False},
    "blender": {"about": "Blender Cycles / EEVEE: one map per Principled BSDF input, OpenGL normal", "dx": False},
}
MAX_ATLAS = 16384  # udim x size


def whole_picture(graph: dict) -> dict:
    """``graph`` with no Field Paint showing one layer or a mask alone (paint_show is for looking)."""
    solo = {k: {**n, "params": {**n["params"], "show": "picture"}} for k, n in graph["nodes"].items()
            if n["type"] == "field_paint" and n["params"].get("show", "picture") != "picture"}
    return {**graph, "nodes": {**graph["nodes"], **solo}} if solo else graph


def prepare(engine, node: str, faces: int):
    """(tile source, quad mesh with UVs, name) of node's field, as field_export makes them."""
    from ..core import import_nodes as IN
    from ..core.brick_nodes import field_store
    from ..unified import quadmesh as QM

    f = engine.field(node, graph=whole_picture(engine.scene.graph))
    if f is None:
        raise ValueError("no field to export")
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    ext3 = hi - lo
    area = 2.0 * float(ext3[0] * ext3[1] + ext3[1] * ext3[2] + ext3[0] * ext3[2])
    if not (np.isfinite(area) and area > 0):
        raise ValueError("no extent to export (an empty, flat or endless field?)")
    res = int(np.clip(np.ceil(4 * float(np.max(ext3)) / np.sqrt(0.6 * area / faces)), 32, 1024))
    shape = field_store(f, res, node)
    qm = QM.remesh(shape, f, faces=faces)
    placed = IN.textured_parts(f)
    return (placed if placed else shape), qm, node


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _write(folder: Path, stem: str, arr, exr: bool, linear: bool, udim: int, size: int, written: list) -> str:
    """One map (h, w, c) or (h, w): PNG (uint8, or uint16 for a grey float) or EXR (half), as one image or UDIM
    tiles. Returns the file name (with ``<UDIM>`` for tiles)."""
    from splatchar.paint.exr import write_exr

    from ..unified.texture_export import save_png

    a = np.asarray(arr)
    tiles = [(1001, a)]
    if udim > 1:
        tiles = []
        for j in range(udim):  # v tile j (up) = rows from the bottom of the atlas (image row 0 is v = 1)
            for i in range(udim):
                r0 = (udim - 1 - j) * size
                tiles.append((1001 + i + 10 * j, a[r0:r0 + size, i * size:(i + 1) * size]))
    name = None
    for tile, img in tiles:
        suffix = f".{tile}" if udim > 1 else ""
        if exr:
            f = f"{stem}{suffix}.exr"
            x = np.asarray(img, np.float32)
            if np.asarray(img).dtype == np.uint8 and float(np.max(x, initial=0.0)) > 1.5:
                x = x / 255.0
            x = x[..., None] if x.ndim == 2 else x
            write_exr(folder / f, np.ascontiguousarray(x))
        else:
            f = f"{stem}{suffix}.png"
            x = np.asarray(img)
            if x.dtype not in (np.uint8, np.uint16):  # uint16: the height map, kept at 16 bits
                x = np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
            save_png(folder / f, np.ascontiguousarray(x))
        written.append(f)
        name = f"{stem}.<UDIM>.{'exr' if exr else 'png'}" if udim > 1 else f
    return str(name)


def _obj(path: Path, em, udim: int, mtl: str | None = None) -> None:
    """The quads as OBJ: v, vt (v up; scaled by udim), vn, faces."""
    uv = np.stack([em.UV[:, 0], 1.0 - em.UV[:, 1]], 1) * udim
    lines = ["# Orrastra paint export"]
    if mtl:
        lines += [f"mtllib {mtl}", "usemtl painted"]
    lines += [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in em.P]
    lines += [f"vt {t[0]:.6f} {t[1]:.6f}" for t in uv]
    lines += [f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}" for n in em.N]
    for f in em.faces:
        lines.append("f " + " ".join(f"{i + 1}/{i + 1}/{i + 1}" for i in f))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(tiles, qm, folder, name: str, preset: str = "gltf", size: int = 2048, exr: bool = False,
           udim: int = 1) -> dict:
    """Bake and write with a preset: ``{"preset", "folder", "maps": [files], "mesh": [files], "udim", ...}``."""
    from ..unified import texture_export as TE

    if preset not in PRESETS:
        raise ValueError(f"preset is one of {', '.join(PRESETS)}")
    if udim * size > MAX_ATLAS:
        raise ValueError(f"udim x size is at most {MAX_ATLAS} texels (bake fewer or smaller tiles)")
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if preset in ("gltf", "usd") and udim == 1 and not exr:
        out = TE.export(tiles, qm, folder, name, size=size, formats=("gltf",) if preset == "gltf" else ("usd", "mtlx"))
        return {"preset": preset, "folder": str(folder), "maps": out["maps"],
                "mesh": [str(Path(out[k]).name) for k in ("gltf", "usd", "mtlx") if k in out], "udim": 1,
                "stats": out["stats"]}
    em = TE.export_mesh(qm)
    atlas = size * udim
    m = TE.bake(tiles, qm, atlas, em=em)
    w: list[str] = []
    dx = PRESETS[preset]["dx"]
    rgb = m.base_color[..., :3].astype(np.float64) / 255.0
    alpha = m.base_color[..., 3].astype(np.float64) / 255.0
    rough = m.orm[..., 1] / 255.0 if m.orm is not None and m.has_roughmetal else None
    metal = m.orm[..., 2] / 255.0 if m.orm is not None and m.has_roughmetal else None
    occ = m.orm[..., 0] / 255.0 if m.orm is not None and m.has_occlusion else np.ones(rgb.shape[:2])
    nrm = None
    if m.normal is not None:
        nrm = m.normal.astype(np.float64) / 255.0
        if dx:
            nrm[..., 1] = 1.0 - nrm[..., 1]  # DirectX: green down
    col = _srgb_to_linear(rgb) if exr else m.base_color[..., :3]
    names: dict[str, str] = {}
    scales: dict = {}  # what a PNG map's 0..1 stands for (EXR maps hold the real numbers)

    def put(role, stem, arr, linear=True):
        names[role] = _write(folder, stem, arr, exr and linear, linear, udim, size, w)

    if preset == "unreal":
        p = f"T_{name}"
        put("base_color", f"{p}_BC", np.concatenate([col, (alpha if exr else m.base_color[..., 3:4].squeeze(-1))[..., None]], -1)
            if m.has_opacity else col, linear=bool(exr))
        if rough is not None:
            put("orm", f"{p}_ORM", np.stack([occ, rough, metal], -1))
        if nrm is not None:
            put("normal", f"{p}_N", nrm, linear=False)
    elif preset == "unity":
        p = name
        a = alpha if exr else m.base_color[..., 3]
        put("base_color", f"{p}_Albedo", np.concatenate([col, a[..., None]], -1), linear=bool(exr))
        if rough is not None:
            put("metal_smooth", f"{p}_MetallicSmoothness",
                np.stack([metal, np.zeros_like(metal), np.zeros_like(metal), 1.0 - rough], -1))
        if nrm is not None:
            put("normal", f"{p}_Normal", nrm, linear=False)
    else:  # blender, and gltf / usd with exr or udim: one map per input
        p = name
        put("base_color", f"{p}_BaseColor", col, linear=bool(exr))
        if m.has_opacity:
            put("opacity", f"{p}_Alpha", alpha)
        if rough is not None:
            put("roughness", f"{p}_Roughness", rough)
            put("metalness", f"{p}_Metallic", metal)
        if nrm is not None:
            put("normal", f"{p}_Normal", nrm, linear=False)
        if m.coat is not None and (m.coat < 0.999).any():
            put("coat", f"{p}_Coat", m.coat)
    if m.emission is not None:
        e = m.emission
        k = float(e.max()) if e.size else 0.0
        if not exr and k > 0:
            scales["emission_max"] = k
        put("emission", f"{name}_Emission", e if exr else (e / k if k > 0 else e) ** (1 / 2.2), linear=True)
    if m.height_mm is not None and np.abs(m.height_mm).max() > 0:
        if exr:
            put("height", f"{name}_Height", m.height_mm)
        else:
            lo, hi = float(m.height_mm.min()), float(m.height_mm.max())
            h16 = np.round((m.height_mm - lo) / max(hi - lo, 1e-9) * 65535).astype(np.uint16)
            scales["height_mm"] = [lo, hi]
            names["height"] = _write(folder, f"{name}_Height", h16, False, True, udim, size, w)
    if scales:
        (folder / f"{name}.scales.json").write_text(json.dumps(scales), encoding="utf-8")
    mesh: list[str] = []
    _obj(folder / f"{name}.obj", em, udim)
    mesh.append(f"{name}.obj")
    if preset in ("usd", "blender") or udim > 1:
        try:
            p = _usd(folder / f"{name}.usda", em, names, udim, exr)
            mesh.append(p.name)
        except ImportError:  # OpenUSD is optional for the OBJ presets
            pass
    return {"preset": preset, "folder": str(folder), "maps": sorted(w), "mesh": mesh, "udim": int(udim),
            "normal": "directx" if dx else "opengl", "exr": bool(exr), "scales": scales,
            "stats": {"texels": int(m.covered.sum()), "size": int(size), "atlas": int(atlas)}}


def _usd(path: Path, em, names: dict, udim: int, exr: bool):
    """A small .usda: the quads with st scaled by udim and a UsdPreviewSurface reading the maps (``<UDIM>`` file
    names for tiles, which USD resolves)."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/root/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(em.P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in em.faces])
    mesh.CreateFaceVertexIndicesAttr(np.concatenate(em.faces).astype(np.int32).tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((np.stack([em.UV[:, 0], 1.0 - em.UV[:, 1]], 1) * udim).astype(np.float32)))
    mat = UsdShade.Material.Define(stage, "/root/material")
    reader = UsdShade.Shader.Define(stage, "/root/material/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    ps = UsdShade.Shader.Define(stage, "/root/material/preview")
    ps.CreateIdAttr("UsdPreviewSurface")

    def tex(role, out, cs):
        from pxr import Gf

        t = UsdShade.Shader.Define(stage, f"/root/material/{role}_tex")
        if role == "normal":
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(names[role])
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(cs)
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        return t.CreateOutput(out, Sdf.ValueTypeNames.Float3 if out == "rgb" else Sdf.ValueTypeNames.Float)

    if "base_color" in names:
        ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex("base_color", "rgb", "raw" if exr else "sRGB"))
    for role, inp in (("roughness", "roughness"), ("metalness", "metallic"), ("opacity", "opacity"),
                      ("coat", "clearcoat")):
        if role in names:
            ps.CreateInput(inp, Sdf.ValueTypeNames.Float).ConnectToSource(tex(role, "r", "raw"))
    if "normal" in names:
        ps.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex("normal", "rgb", "raw"))
    mat.CreateSurfaceOutput().ConnectToSource(ps.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return path
