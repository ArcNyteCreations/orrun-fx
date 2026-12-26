# SPDX-License-Identifier: GPL-3.0-or-later
"""A free body (MakeHuman's, CC0) in made-up clothes for the look tests: a skin whose colour is a known function of the
rest position, cut into two materials, a shiny textured part and a see-through one, written as OBJ, glTF and USD."""

from __future__ import annotations

import base64
import json
from functools import cache
from pathlib import Path

import numpy as np

CELL = 12  # texels a triangle's square has


def colour_at(p: np.ndarray, kind: str) -> np.ndarray:
    """(n, 3) sRGB 0..255 of a rest point (metres, Z up): skin tones that drift over the body, or a loud part."""
    if kind != "skin":
        return np.stack([60 + 40 * np.sin(60 * p[:, 2]), 90 + 0 * p[:, 0], 170 + 40 * np.sin(60 * p[:, 0])], 1)
    k = 0.5 + 0.5 * np.sin(9 * p[:, 2] + 6 * p[:, 0])
    tones = _tones()
    at = k * (len(tones) - 1)
    return np.stack([np.interp(at, np.arange(len(tones)), tones[:, j]) for j in range(3)], 1)


@cache
def _tones() -> np.ndarray:
    """Real skin colours by our own skin model, from pale to tanned."""
    from orrunfx.character import scan_skin as SS
    from orrunfx.character import skin_optics as SO

    b = SO.Skin()
    m = np.linspace(0.03, 0.14, 24)
    row = np.array([0.0, b.eumelanin, b.blood, b.oxygenation, b.epidermis_mm, b.scatter])
    return SS.skin_colour(np.where(np.arange(6) == 0, m[:, None], row))


def dress(v: np.ndarray, f: np.ndarray):
    """(material of each triangle, names) : "Head", "Torso_Skin", "Buttons", "Tearline"."""
    from orrunfx.character.core.bodyrig.mesh import components

    c = components(f, len(v))[f[:, 0]]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    main = c == int(np.argmax(np.bincount(c, area)))
    mid = v[f].mean(1)
    m = np.where(mid[:, 2] > 0.86 * v[:, 2].max(), 0, 1)
    chest = main & (mid[:, 1] < 0) & (np.abs(mid[:, 0]) < 0.03) & (np.abs(mid[:, 2] - 0.7 * v[:, 2].max()) < 0.03)
    belly = main & (mid[:, 1] < 0) & (np.abs(mid[:, 0]) < 0.03) & (np.abs(mid[:, 2] - 0.6 * v[:, 2].max()) < 0.03)
    m[chest] = 2
    m[belly] = 3
    return m, ["Head", "Torso_Skin", "Buttons", "Tearline"]


def atlas(v, f):
    """(corner coordinates (T, 3, 2) v down, size, the rest point under each texel (S, S, 3), its triangle)."""
    n = int(np.ceil(np.sqrt(len(f))))
    size = CELL * n
    cell = np.stack(np.divmod(np.arange(len(f)), n)[::-1], 1)
    corner = np.array([[1.5, 1.5], [CELL - 1.5, 1.5], [1.5, CELL - 1.5]])
    uv = (cell[:, None] * CELL + corner[None]) / size
    y, x = np.mgrid[0:size, 0:size]
    t = (y // CELL) * n + x // CELL
    t = np.where(t < len(f), t, 0)
    a, b = (x % CELL + 0.5 - 1.5) / (CELL - 3), (y % CELL + 0.5 - 1.5) / (CELL - 3)
    p = v[f[t, 0]] + a[..., None] * (v[f[t, 1]] - v[f[t, 0]]) + b[..., None] * (v[f[t, 2]] - v[f[t, 0]])
    return uv, size, p, t


def write_png(path: Path, img: np.ndarray) -> None:
    from PySide6.QtGui import QImage

    h, w = img.shape[:2]
    img = np.ascontiguousarray(img)
    kind = QImage.Format.Format_RGBA8888 if img.shape[2] == 4 else QImage.Format.Format_RGB888
    assert QImage(img.tobytes(), w, h, w * img.shape[2], kind).save(str(path))


def write(folder: Path, v: np.ndarray, f: np.ndarray) -> dict[str, Path]:
    """The dressed body as {"obj", "gltf", "usd"} files in ``folder`` (Y up, metres; the USD Z up)."""
    m, names = dress(v, f)
    uv, _size, at, t = atlas(v, f)
    kind = np.array(["skin", "skin", "part", "part"])[m[t]]
    img = np.zeros((*t.shape, 3))
    for k in ("skin", "part"):
        img[kind == k] = colour_at(at[kind == k], k)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    write_png(folder / "all colours.png", img)
    glass = np.concatenate([img, np.full((*t.shape, 1), 40, np.uint8)], -1)
    write_png(folder / "glass.png", glass)
    maps = ["all colours.png"] * 3 + ["glass.png"]
    y_up = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    out = {}
    # OBJ + MTL, with an artist's own absolute path on one map
    mtl = []
    for i, n in enumerate(names):
        mtl += [f"newmtl {n}", "Kd 0.8 0.8 0.8", f"Pr {0.2 if i == 2 else 0.6}"]
        mtl += [f"map_Kd {'C:/Users/someone/maps/' if i == 1 else ''}{maps[i]}"]
        mtl += ["d 0.15"] if i == 3 else []
    (folder / "body.mtl").write_text("\n".join(mtl))
    rows = ["mtllib body.mtl", *("v %.9g %.9g %.9g" % tuple(p) for p in y_up)]
    rows += ["vt %.9g %.9g" % (a, 1.0 - b) for a, b in uv.reshape(-1, 2)]
    cur = -1
    for j, tri in enumerate(f):
        if m[j] != cur:
            cur = m[j]
            rows.append(f"usemtl {names[cur]}")
        rows.append("f " + " ".join(f"{a + 1}/{3 * j + k + 1}" for k, a in enumerate(tri)))
    out["obj"] = folder / "body.obj"
    out["obj"].write_text("\n".join(rows))
    # glTF: one primitive a material, points split per corner
    blob, views, acc, prims = b"", [], [], []

    def put(a, kind_, comp):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        acc.append({"bufferView": len(views) - 1, "componentType": comp, "count": len(a), "type": kind_,
                    "min": a.min(0).tolist() if a.ndim > 1 else [int(a.min())],
                    "max": a.max(0).tolist() if a.ndim > 1 else [int(a.max())]})  # fmt: skip
        blob += a.tobytes() + b"\0" * (-a.nbytes % 4)
        return len(acc) - 1

    for i in range(4):
        s = m == i
        p, c = y_up[f[s]].reshape(-1, 3).astype("<f4"), uv[s].reshape(-1, 2).astype("<f4")
        prims.append({"attributes": {"POSITION": put(p, "VEC3", 5126), "TEXCOORD_0": put(c, "VEC2", 5126)},
                      "indices": put(np.arange(len(p), dtype="<u4"), "SCALAR", 5125), "material": i})  # fmt: skip
    mats = [{"name": n, "pbrMetallicRoughness": {"baseColorTexture": {"index": int(i == 3)}, "metallicFactor": 0.0,
                                                "roughnessFactor": 0.2 if i == 2 else 0.6},
             **({"alphaMode": "BLEND"} if i == 3 else {})} for i, n in enumerate(names)]  # fmt: skip
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": prims}], "accessors": acc, "bufferViews": views, "materials": mats,
           "textures": [{"source": 0}, {"source": 1}], "images": [{"uri": "all%20colours.png"}, {"uri": "glass.png"}],
           "buffers": [{"byteLength": len(blob),
                        "uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode()}]}  # fmt: skip
    out["gltf"] = folder / "body.gltf"
    out["gltf"].write_text(json.dumps(doc))
    # USD: one mesh, a subset a material, coordinates per corner
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    out["usd"] = folder / "body.usda"
    stage = Usd.Stage.CreateNew(str(out["usd"]))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/body")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(f))
    mesh.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("map1", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray.FromNumpy(np.stack([uv[..., 0].ravel(), 1.0 - uv[..., 1].ravel()], 1).astype(np.float32)))
    types = Sdf.ValueTypeNames
    for i, n in enumerate(names):
        mat = UsdShade.Material.Define(stage, f"/looks/{n}")
        rd = UsdShade.Shader.Define(stage, f"/looks/{n}/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", types.String).Set("map1")
        tx = UsdShade.Shader.Define(stage, f"/looks/{n}/tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", types.Asset).Set(maps[i])
        tx.CreateInput("st", types.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        ps = UsdShade.Shader.Define(stage, f"/looks/{n}/surface")
        ps.CreateIdAttr("UsdPreviewSurface")
        ps.CreateInput("diffuseColor", types.Color3f).ConnectToSource(tx.CreateOutput("rgb", types.Float3))
        ps.CreateInput("roughness", types.Float).Set(0.2 if i == 2 else 0.6)
        if i == 3:
            ps.CreateInput("opacity", types.Float).ConnectToSource(tx.CreateOutput("a", types.Float))
        mat.CreateSurfaceOutput().ConnectToSource(ps.ConnectableAPI(), "surface")
        sub = UsdGeom.Subset.CreateGeomSubset(mesh, n, "face", Vt.IntArray(np.nonzero(m == i)[0].tolist()), "materialBind")
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return out
