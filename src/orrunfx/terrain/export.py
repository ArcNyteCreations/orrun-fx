# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain export for other tools and renderers (docs/plans/terrain.md, decision 7).

- ``write_exr`` / ``read_exr``: our own small OpenEXR writer (single part, scanline, uncompressed, float32
  channels), so height and layer maps need no outside library; files open in Houdini, Nuke, Blender, Gaea.
- ``write_png16``: a 16-bit greyscale height PNG plus its min/max in the metadata.
- ``write_obj``: the terrain as a grid mesh (polygons are for export only).
- ``write_usd``: a USD stage with the mesh, the six splat weights as primvars and the scatter as a
  ``PointInstancer`` (positions, orientations, scales, prototype per point).
- ``export_tiles``: a region cut into tiles that **share their edge samples** (tile k's last column is tile k+1's
  first), with an optional overlap, each with a metadata JSON (bounds = displacement min/max, cell, origin,
  seed, content key) and an index file.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .core import MATERIALS, Terrain
from .scatter import scatter as _scatter

EXR_MAGIC = 20000630


# -- EXR ------------------------------------------------------------------------------------------
def _attr(name: str, typ: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data


def write_exr(path, channels: dict[str, np.ndarray]) -> Path:
    """Write float32 channels ``{name: (h, w) array}`` (row 0 = top of the image) to an EXR file."""
    path = Path(path)
    names = sorted(channels)
    if not names:
        raise ValueError("an EXR needs at least one channel")
    arrs = {n: np.ascontiguousarray(np.asarray(channels[n], np.float32)) for n in names}
    hgt, wid = arrs[names[0]].shape
    if any(a.shape != (hgt, wid) for a in arrs.values()):
        raise ValueError("every EXR channel must have the same size")
    chl = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<iiii", 0, 0, wid - 1, hgt - 1)
    header = (struct.pack("<ii", EXR_MAGIC, 2)
              + _attr("channels", "chlist", chl)
              + _attr("compression", "compression", b"\0")
              + _attr("dataWindow", "box2i", box)
              + _attr("displayWindow", "box2i", box)
              + _attr("lineOrder", "lineOrder", b"\0")
              + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
              + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"\0")
    line = 8 + 4 * wid * len(names)
    start = len(header) + 8 * hgt
    table = struct.pack(f"<{hgt}Q", *[start + y * line for y in range(hgt)])
    body = bytearray()
    for y in range(hgt):
        body += struct.pack("<ii", y, 4 * wid * len(names))
        for n in names:
            body += arrs[n][y].astype("<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + table + bytes(body))
    return path


def read_exr(path) -> dict[str, np.ndarray]:
    """Read an EXR this module wrote (uncompressed scanline float32)."""
    b = Path(path).read_bytes()
    magic, _ver = struct.unpack_from("<ii", b, 0)
    if magic != EXR_MAGIC:
        raise ValueError(f"{path} is not an EXR file")
    pos = 8
    attrs = {}
    while b[pos] != 0:
        e = b.index(b"\0", pos)
        name = b[pos:e].decode()
        e2 = b.index(b"\0", e + 1)
        typ = b[e + 1:e2].decode()
        (size,) = struct.unpack_from("<i", b, e2 + 1)
        attrs[name] = (typ, b[e2 + 5:e2 + 5 + size])
        pos = e2 + 5 + size
    pos += 1
    if attrs["compression"][1] != b"\0":
        raise ValueError("only uncompressed EXR files can be read here")
    chl = attrs["channels"][1]
    names, p = [], 0
    while chl[p] != 0:
        e = chl.index(b"\0", p)
        names.append(chl[p:e].decode())
        (ptype,) = struct.unpack_from("<i", chl, e + 1)
        if ptype != 2:
            raise ValueError("only float32 EXR channels can be read here")
        p = e + 1 + 16
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    wid, hgt = x1 - x0 + 1, y1 - y0 + 1
    offs = struct.unpack_from(f"<{hgt}Q", b, pos)
    out = {n: np.zeros((hgt, wid), np.float32) for n in names}
    for o in offs:
        y, _size = struct.unpack_from("<ii", b, o)
        q = o + 8
        for n in names:
            out[n][y - y0] = np.frombuffer(b, "<f4", wid, q)
            q += 4 * wid
    return out


def write_png16(path, h: np.ndarray, lo: float | None = None, hi: float | None = None) -> tuple[float, float]:
    """A 16-bit greyscale PNG of heights (row 0 = top). Returns the (lo, hi) metres that 0 and 65535 stand for."""
    from .images import write_png

    lo = float(h.min()) if lo is None else lo
    hi = float(h.max()) if hi is None else hi
    q = np.clip(np.round((h - lo) / max(hi - lo, 1e-9) * 65535.0), 0, 65535).astype(np.uint16)
    write_png(path, q)
    return lo, hi


# -- mesh -----------------------------------------------------------------------------------------
def grid_mesh(R: dict) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 3) and quads (m, 4) of a raster (counter-clockwise seen from above)."""
    ny, nx = R["height"].shape
    P = np.stack([R["x"], R["y"], R["height"]], -1).reshape(-1, 3)
    i = np.arange(ny * nx).reshape(ny, nx)
    Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return P, Q


def write_obj(path, R: dict) -> Path:
    P, Q = grid_mesh(R)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = R["height"].shape
    uv = np.stack(np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)), -1).reshape(-1, 2)
    with path.open("w") as f:
        f.write("# Orrastra terrain (Z up, metres)\n")
        np.savetxt(f, P, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, uv, fmt="vt %.6f %.6f")
        np.savetxt(f, np.repeat(Q + 1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d %d/%d")
    return path


def write_usd(path, R: dict, points: dict | None = None, up: str = "Z") -> Path:
    """A USD stage: ``/Terrain/Ground`` (mesh, ``st``, ``splat_<material>`` primvars, displacement bounds in
    customData) and ``/Terrain/Scatter`` (a PointInstancer with one placeholder prototype per asset)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up == "Z" else UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Terrain")
    stage.SetDefaultPrim(root.GetPrim())
    P, Q = grid_mesh(R)
    mesh = UsdGeom.Mesh.Define(stage, "/Terrain/Ground")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(Q), 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(Q.astype(np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    ny, nx = R["height"].shape
    pv = UsdGeom.PrimvarsAPI(mesh)
    st = np.stack(np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)), -1).reshape(-1, 2)
    pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))
    if "materials" in R:
        W = R["materials"].reshape(-1, len(MATERIALS))
        for k, name in enumerate(MATERIALS):
            pv.CreatePrimvar(f"splat_{name}", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
                Vt.FloatArray.FromNumpy(W[:, k].astype(np.float32)))
    lo, hi = float(R["height"].min()), float(R["height"].max())
    mesh.GetPrim().SetCustomDataByKey("orrunfx:height_min", lo)
    mesh.GetPrim().SetCustomDataByKey("orrunfx:height_max", hi)
    mesh.CreateExtentAttr([Gf.Vec3f(*P.min(0).astype(float)), Gf.Vec3f(*P.max(0).astype(float))])
    if points is not None and len(points["position"]):
        inst = UsdGeom.PointInstancer.Define(stage, "/Terrain/Scatter")
        protos = sorted(set(int(a) for a in points["asset"]))
        rel = inst.CreatePrototypesRel()
        for a in range(max(protos) + 1):
            proto = UsdGeom.Cube.Define(stage, f"/Terrain/Scatter/Prototypes/asset_{a}")
            proto.CreateSizeAttr(1.0)
            rel.AddTarget(proto.GetPath())
        inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(points["asset"].astype(np.int32)))
        inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(points["position"].astype(np.float32)))
        q = points["orient"].astype(np.float32)  # (w, x, y, z)
        inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                                                   for r in q]))
        s = points["pscale"].astype(np.float32)
        inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.stack([s, s, s], -1)))
        inst.CreateIdsAttr(Vt.Int64Array.FromNumpy(points["id"].astype(np.int64)))
    stage.GetRootLayer().Save()
    return path


# -- tiles ----------------------------------------------------------------------------------------
LAYER_CHANNELS = ("height", "area", "water", "slope", "snow", "eroded", "debris")


def layer_channels(R: dict) -> dict[str, np.ndarray]:
    """The raster's layers as EXR channels (rows flipped so row 0 is north), materials as ``splat.<name>``."""
    ch = {}
    for k in LAYER_CHANNELS:
        if k in R:
            v = R[k]
            if k == "water":
                v = np.where(np.isfinite(v), v, 0.0)
            ch[k] = v[::-1]
    if "materials" in R:
        for i, name in enumerate(MATERIALS):
            ch[f"splat.{name}"] = R["materials"][::-1, :, i]
    return ch


def export_tiles(t: Terrain, box, tile: int, step: float, out_dir, formats=("exr",), overlap: int = 0,
                 scatter: bool = True) -> dict:
    """Cut ``box`` (x0, y0, x1, y1) into tiles of ``tile`` cells at ``step`` metres and write each in
    ``formats`` (exr, png, obj, usd) with a metadata JSON. Tiles share their edge samples (each has
    ``tile + 1`` samples a side) plus ``overlap`` extra samples on every side. Returns the index."""
    from .bricks import region_indices

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i0, j0, nx, ny = region_indices(box, step)
    tiles = []
    for tj in range(max(1, int(np.ceil((ny - 1) / tile)))):
        for ti in range(max(1, int(np.ceil((nx - 1) / tile)))):
            a0 = i0 + ti * tile - overlap
            b0 = j0 + tj * tile - overlap
            n = tile + 1 + 2 * overlap
            R = t.raster(a0, b0, n, n, step)
            stem = f"tile_{ti:03d}_{tj:03d}"
            files = []
            if "exr" in formats:
                files.append(write_exr(out / f"{stem}.exr", layer_channels(R)).name)
            if "png" in formats:
                write_png16(out / f"{stem}.png", R["height"][::-1])
                files.append(f"{stem}.png")
            if "obj" in formats:
                files.append(write_obj(out / f"{stem}.obj", R).name)
            if "usd" in formats:
                pts = None
                if scatter and any(s["kind"] == "scatter" for s in t.stages):
                    x = R["x"]
                    y = R["y"]
                    pts = _scatter(t, (float(x.min()), float(y.min()), float(x.max()), float(y.max())))
                files.append(write_usd(out / f"{stem}.usda", R, pts).name)
            h32 = R["height"].astype(np.float32)  # as the files hold it: rounding may put the top just above the raster's
            meta = {"tile": [ti, tj], "i0": a0, "j0": b0, "samples": n, "step": step, "overlap": overlap,
                    "origin": [a0 * step, b0 * step], "size_m": (n - 1) * step,
                    "height_min": float(h32.min()), "height_max": float(h32.max()),
                    "seed": t.seed, "key": t.key(), "files": files, "rows": "north first (EXR/PNG)",
                    "layers": sorted(layer_channels(R))}
            (out / f"{stem}.json").write_text(json.dumps(meta, indent=1))
            tiles.append(meta)
    index = {"terrain": t.recipe(), "key": t.key(), "step": step, "tile": tile, "overlap": overlap,
             "shared_edges": True, "tiles": tiles}
    (out / "terrain_tiles.json").write_text(json.dumps(index, indent=1, default=float))
    return index
