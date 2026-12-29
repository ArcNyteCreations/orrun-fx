# SPDX-License-Identifier: GPL-3.0-or-later
"""The materials of a body file, triangle by triangle (docs/plans/import-body-textures.md).

``read_look`` reads an OBJ + MTL, a glTF/GLB or a USD file and gives each triangle its material and its three texture
coordinates, **in the order** ``import_body.read_body`` **gives the triangles**, so the look and the rig can't disagree
about which triangle is which. Maps come out as plain images with the file's factors already applied."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core import progress

IMAGE_MB = 2048  # Qt refuses images over 256 MB by default (a 16K map is 1 GB)
MTL_OPTIONS = {"-bm": 1, "-clamp": 1, "-blendu": 1, "-blendv": 1, "-imfchan": 1, "-boost": 1, "-texres": 1, "-type": 1,
               "-cc": 1, "-mm": 2}  # fmt: skip


@dataclass
class Material:
    """One material: images (h, w, 3) or (h, w) uint8, 4 x 4 where the file has only a number. ``colour`` is sRGB,
    ``orm`` is occlusion, roughness, metal; ``normal`` is None without a normal map; ``alpha`` 255 is solid."""

    name: str
    colour: np.ndarray
    orm: np.ndarray
    alpha: np.ndarray
    normal: np.ndarray | None = None
    mapped: bool = False  # the colour comes from an image
    rough_mapped: bool = False  # ... and the roughness
    normal_scaled: bool = False  # ``normal`` has a strength of the file's applied
    tinted: bool = False  # ``colour`` has a tint of the file's applied
    shade: bool = False  # only takes light away: ``colour`` is what passes each time light crosses it, ``alpha`` where it is
    shine: np.ndarray | None = None  # (h, w) uint8, skin and hair cards: how much of its specular reflection is left
    creases: Any = None  # ``wrinkles.Creases``: more skins that come in as the face moves


@dataclass
class FileLook:
    material: np.ndarray  # (T,) index into ``materials``
    uv: np.ndarray  # (T, 3, 2) corner coordinates, v down (glTF's way)
    materials: list[Material]
    notes: list[str] = field(default_factory=list)
    skin_roughness: float = 0.0  # added to the skin's own


# -- images ---------------------------------------------------------------------------------------------------------
def _decode(im) -> np.ndarray:
    from PySide6.QtGui import QImage

    im = im.convertToFormat(QImage.Format.Format_RGBA8888)
    h, w = im.height(), im.width()
    rows = np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * h).reshape(h, im.bytesPerLine())
    return rows[:, : w * 4].reshape(h, w, 4).copy()


def read_rgba(source: Path | bytes) -> np.ndarray:
    """An image file, or its bytes, as (h, w, 4) uint8."""
    from PySide6.QtGui import QImage, QImageReader

    if QImageReader.allocationLimit() < IMAGE_MB:
        QImageReader.setAllocationLimit(IMAGE_MB)
    if not isinstance(source, bytes) and source.suffix.lower() == ".tga":  # Qt takes Character Creator's for icons
        return read_tga(source)
    im = QImage.fromData(source) if isinstance(source, bytes) else QImage(str(source))
    if im.isNull():
        raise ValueError(f"{'an embedded image' if isinstance(source, bytes) else source.name} can't be read")
    return _decode(im)


def read_tga(path: Path) -> np.ndarray:
    """A Targa picture as (h, w, 4) uint8: grey, 24 or 32 bit, plain or run-length packed, with or without a footer."""
    b = path.read_bytes()
    bad = ValueError(f"{path.name} can't be read")
    if len(b) < 18:
        raise bad
    kind, bits, flags = b[2], b[16], b[17]
    w, h = int.from_bytes(b[12:14], "little"), int.from_bytes(b[14:16], "little")
    if b[1] or kind not in (2, 3, 10, 11) or bits not in ((8,) if kind in (3, 11) else (24, 32)) or not w * h:
        raise bad
    n, size, at = bits // 8, w * h * (bits // 8), 18 + b[0]
    if kind > 8:
        out = bytearray()
        while len(out) < size and at < len(b):
            count, packed = (b[at] & 127) + 1, b[at] & 128
            step = n if packed else n * count
            out += b[at + 1:at + 1 + step] * (count if packed else 1)
            at += 1 + step
        body = bytes(out[:size])
    else:
        body = b[at:at + size]
    if len(body) < size:
        raise bad
    a = np.frombuffer(body, np.uint8).reshape(h, w, n)
    a = a[:: 1 if flags & 32 else -1, :: -1 if flags & 16 else 1]  # rows run up from the bottom unless bit 5 says down
    out = np.full((h, w, 4), 255, np.uint8)
    out[..., :3] = a if n == 1 else a[..., 2::-1]
    if n == 4:
        out[..., 3] = a[..., 3]
    return out


def _to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _flat(*v) -> np.ndarray:
    """A 4 x 4 image of one 0..1 value a channel."""
    a = np.full((4, 4, len(v)), np.round(np.clip(v, 0.0, 1.0) * np.float64(255)), np.uint8)
    return a if len(v) > 1 else a[..., 0]


def solid_of(img: np.ndarray) -> np.ndarray:
    """(h, w) how solid an opacity picture (RGBA) says a card is: its alpha, or its grey where it has none. A colour picture
    named as opacity means its own alpha; its red says nothing."""
    grey = np.percentile(np.ptp(img[..., :3].astype(np.int16), axis=-1), 99.9) <= 8  # (a JPEG's grey has a few tinted pixels)
    return img[..., 3] if (img[..., 3] < 255).any() or not grey else img[..., 0]


def _scaled(img: np.ndarray, k: float) -> np.ndarray:
    if k == 1.0:
        return img
    return np.clip(np.round(np.arange(256) * k), 0, 255).astype(np.uint8)[img]


def _tinted(rgb: np.ndarray, factor) -> np.ndarray:
    """sRGB ``rgb`` times a linear colour factor."""
    if np.allclose(factor, 1.0):
        return rgb
    lut = np.stack([np.round(_to_srgb(_to_linear(np.arange(256) / 255.0) * f) * 255.0) for f in factor], 1)
    return np.stack([lut[:, k].astype(np.uint8)[rgb[..., k]] for k in range(3)], -1)


def _orm(rough, metal, occ=None) -> np.ndarray:
    """One image from three (images or 0..1 numbers), at the biggest one's size."""
    parts = [_flat(1.0) if occ is None else occ, rough, metal]
    parts = [p if isinstance(p, np.ndarray) else _flat(p) for p in parts]
    h, w = max(p.shape[0] for p in parts), max(p.shape[1] for p in parts)
    return np.stack([p[(np.arange(h) * p.shape[0] // h)[:, None], (np.arange(w) * p.shape[1] // w)[None]]
                     for p in parts], -1)  # fmt: skip


def _normal_map(img: np.ndarray, scale: float = 1.0) -> np.ndarray | None:
    """The image as a normal map, or None when it is a height map (grey: no blue lean)."""
    m = img[:: max(1, img.shape[0] // 256), :: max(1, img.shape[1] // 256), :3].reshape(-1, 3).mean(0)
    if m[2] < 1.2 * m[0]:
        return None
    if scale == 1.0:
        return img[..., :3]
    out = img[..., :3].copy()
    out[..., :2] = np.clip(np.round((np.arange(256) - 127.5) * scale + 127.5), 0, 255).astype(np.uint8)[out[..., :2]]
    return out


class _Images:
    """Images by name, each read once; one that is missing or unreadable is noted and left out."""

    def __init__(self, folder: Path):
        self.folder, self.notes, self._got = folder, [], {}

    def _find(self, name: str) -> Path | None:
        """The file beside the model: as named, else by its bare name there or in a textures folder (exporters often
        write the artist's own absolute path). Never a path outside what the user picked by drive or server."""
        name = name.replace("\\", "/")
        bare = name.rsplit("/", 1)[-1]
        tries = [] if name.startswith("/") or ":" in name else [self.folder / name]
        tries += [self.folder / bare, self.folder / "textures" / bare, self.folder / "Textures" / bare]
        return next((p for p in tries if p.is_file()), None)

    def file(self, name: str) -> np.ndarray | None:
        def load():
            p = self._find(name)
            if p is None:
                raise ValueError(f"{name.replace(chr(92), '/').rsplit('/', 1)[-1]} is not beside the file")
            return read_rgba(p)

        return self.get(name, load)

    def get(self, key, load) -> np.ndarray | None:
        if key not in self._got:
            progress.check()
            try:
                self._got[key] = load()
            except (OSError, ValueError, KeyError, IndexError) as e:
                self.notes.append(f"map left out: {e}")
                self._got[key] = None
        return self._got[key]


# -- OBJ + MTL ------------------------------------------------------------------------------------------------------
def _map_name(text: str) -> tuple[str, float]:
    """(file name, bump scale) of an MTL map line without its options; names may hold spaces."""
    w, bm = text.split(), 1.0
    while w and (w[0] in MTL_OPTIONS or w[0] in ("-s", "-o", "-t")):
        opt = w.pop(0)
        if opt in MTL_OPTIONS:
            args, w = w[: MTL_OPTIONS[opt]], w[MTL_OPTIONS[opt] :]
            if opt == "-bm" and args:
                bm = float(args[0])
        else:
            for _ in range(3):  # one to three numbers
                if len(w) > 1 and re.fullmatch(r"[-+]?[\d.]+(e[-+]?\d+)?", w[0], re.I):
                    w.pop(0)
    return " ".join(w), bm


def read_mtl(path: Path) -> dict[str, dict[str, str]]:
    """Each material's lines as {keyword in lower case: the rest of the line}."""
    out: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        w = line.strip().split(None, 1)
        if len(w) < 2 or w[0].startswith("#"):
            continue
        if w[0].lower() == "newmtl":
            cur = out.setdefault(w[1].strip(), {})
        elif cur is not None:
            cur[w[0].lower()] = w[1].strip()
    return out


def _mtl_material(name: str, m: dict[str, str], images: _Images) -> Material:
    def num(key, default):
        try:
            return float(m[key].split()[0])
        except (KeyError, ValueError, IndexError):
            return default

    def image(*keys):
        for k in keys:
            if k in m:
                f, bm = _map_name(m[k])
                got = images.file(f)
                if got is not None:
                    return got, bm
        return None, 1.0

    try:
        kd = tuple(float(x) for x in m.get("kd", "").split()[:3])
    except ValueError:
        kd = ()
    kd = kd if len(kd) == 3 else (0.8, 0.8, 0.8)
    col, _ = image("map_kd")
    solid = num("d", 1.0 - num("tr", 0.0))
    am, _ = image("map_d")
    if am is not None:
        # exporters often write d 0 beside a map that says everything
        alpha = _scaled(solid_of(am), solid if solid > 0 else 1.0)
    else:
        alpha = _flat(solid)
    ns = num("ns", -1.0)
    rough = num("pr", float(np.sqrt(2.0 / (ns + 2.0))) if ns >= 0 else 0.5)
    rm, _ = image("map_pr")
    mm, _ = image("map_pm")
    nm, bm = image("norm", "map_kn", "map_bump", "bump")
    normal = None if nm is None else _normal_map(nm, bm)
    if nm is not None and normal is None:
        images.notes.append(f"{name}: its bump map is a height map, which is not read")
    # Kd beside a colour map: exporters write 0.8 or 1 there and mean the map alone; only a real tint counts
    tint = kd if max(kd) - min(kd) > 0.02 else (1.0, 1.0, 1.0)
    return Material(name, _tinted(col[..., :3], tint) if col is not None else _flat(*_to_srgb(kd)),
                    _orm(rough if rm is None else rm[..., 0], num("pm", 0.0) if mm is None else mm[..., 0]),
                    alpha, normal, col is not None, rm is not None, normal is not None and bm != 1.0,
                    col is not None and tint is kd)  # fmt: skip


def _read_obj(path: Path) -> FileLook:
    images = _Images(path.parent)
    vt: list[tuple[float, float]] = []
    names, corner, mats, libs = [], [], [], []
    cur = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            w = line.split()
            if not w:
                continue
            if w[0] == "vt":
                vt.append((float(w[1]), float(w[2]) if len(w) > 2 else 0.0))
            elif w[0] == "usemtl":
                n = line.split(None, 1)[1].strip() if len(w) > 1 else ""
                if n not in names:
                    names.append(n)
                cur = names.index(n)
            elif w[0] == "mtllib" and len(w) > 1:
                libs.append(line.split(None, 1)[1].strip())
            elif w[0] == "f":
                if not names:
                    names.append("")
                c = []
                for tok in w[1:]:
                    a = tok.split("/")
                    i = int(a[1]) if len(a) > 1 and a[1] else 0
                    c.append(i - 1 if i > 0 else len(vt) + i if i < 0 else -1)
                for k in range(1, len(c) - 1):  # the shape reader's fan
                    corner.append((c[0], c[k], c[k + 1]))
                    mats.append(cur)
    table: dict[str, dict[str, str]] = {}
    for lib in libs:
        p = images._find(lib)
        if p is None:
            images.notes.append(f"its material file {lib} is not beside it")
        else:
            table.update(read_mtl(p))
    idx = np.asarray(corner, np.int64).reshape(-1, 3)
    grid = np.concatenate([np.asarray(vt, np.float64).reshape(-1, 2), np.zeros((1, 2))])  # the last: no coordinate
    idx = np.where((idx >= 0) & (idx < len(vt)), idx, len(vt))
    uv = grid[idx]
    uv[..., 1] = 1.0 - uv[..., 1]
    return FileLook(np.asarray(mats, np.int64), uv, [_mtl_material(n, table.get(n, {}), images) for n in names],
                    images.notes)  # fmt: skip


# -- glTF -----------------------------------------------------------------------------------------------------------
def _gltf_material(g: dict, buffers: list[bytes], i: int | None, images: _Images) -> Material:
    m = g["materials"][i] if i is not None else {}
    name = m.get("name") or ("" if i is None else f"material {i}")
    pbr = m.get("pbrMetallicRoughness", {})
    old = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")

    where = _gltf_coords(m)

    def image(ref: dict | None):
        if not ref or "index" not in ref:
            return None
        if _gltf_place(ref) != where:
            images.notes.append(f"{name}: a map with other texture coordinates than its color map is not read")
            return None

        def load():
            t = g["textures"][ref["index"]]
            src = t.get("source", next((e["source"] for e in t.get("extensions", {}).values() if "source" in e), None))
            if src is None:
                raise ValueError("a texture without an image")
            im = g["images"][src]
            if "bufferView" in im:
                bv = g["bufferViews"][im["bufferView"]]
                a = int(bv.get("byteOffset", 0))
                return read_rgba(bytes(buffers[bv["buffer"]][a : a + int(bv["byteLength"])]))
            uri = im["uri"]
            if uri.startswith("data:"):
                import base64

                return read_rgba(base64.b64decode(uri.split(",", 1)[1]))
            from urllib.parse import unquote

            p = images._find(unquote(uri))
            if p is None:
                raise ValueError(f"{uri} is not beside the file")
            return read_rgba(p)

        return images.get(("tex", ref["index"]), load)

    base = old.get("diffuseTexture") if old else pbr.get("baseColorTexture")
    factor = list((old.get("diffuseFactor") if old else pbr.get("baseColorFactor")) or (1.0, 1.0, 1.0, 1.0))
    col = image(base)
    mode = m.get("alphaMode", "OPAQUE")
    alpha = _flat(1.0) if mode == "OPAQUE" else _scaled(col[..., 3], factor[3]) if col is not None else _flat(factor[3])
    if mode == "MASK":
        alpha = np.where(alpha >= 255.0 * m.get("alphaCutoff", 0.5), 255, 0).astype(np.uint8)
    if old:
        rough, metal = 1.0 - float(old.get("glossinessFactor", 1.0)), 0.0
    else:
        rough, metal = float(pbr.get("roughnessFactor", 1.0)), float(pbr.get("metallicFactor", 1.0))
        mr = image(pbr.get("metallicRoughnessTexture"))
        if mr is not None:
            rough, metal = _scaled(mr[..., 1], rough), _scaled(mr[..., 2], metal)
        elif "metallicFactor" not in pbr:
            metal = 0.0  # the format's default is bare metal; a file that says nothing about it means none
    occ = image(m.get("occlusionTexture"))
    nref = m.get("normalTexture", {})
    nm = image(nref)
    return Material(name, _tinted(col[..., :3], factor[:3]) if col is not None else _flat(*_to_srgb(factor[:3])),
                    _orm(rough, metal, None if occ is None else occ[..., 0]), alpha,
                    None if nm is None else _normal_map(nm, float(nref.get("scale", 1.0))), col is not None, isinstance(rough, np.ndarray))  # fmt: skip


def _gltf_place(ref: dict) -> tuple:
    """(coordinate set, rotation, scale, offset) a texture is read with."""
    x = ref.get("extensions", {}).get("KHR_texture_transform", {})
    return (int(x.get("texCoord", ref.get("texCoord", 0))), float(x.get("rotation", 0.0)),
            tuple(map(float, x.get("scale", (1, 1)))), tuple(map(float, x.get("offset", (0, 0)))))  # fmt: skip


def _gltf_coords(m: dict) -> tuple:
    """The coordinates a material is baked with: its colour map's, or its first other map's when it has none."""
    pbr = m.get("pbrMetallicRoughness", {})
    old = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
    refs = [old.get("diffuseTexture") if old else pbr.get("baseColorTexture"), m.get("normalTexture"),
            None if old else pbr.get("metallicRoughnessTexture"), m.get("occlusionTexture")]  # fmt: skip
    return _gltf_place(next((r for r in refs if r and "index" in r), {}))


def _read_gltf(path: Path) -> FileLook:
    from ..cloth.hardware import _gltf_accessor, _gltf_parts

    g, buffers = _gltf_parts(str(path))
    images = _Images(path.parent)
    ids: dict[int | None, int] = {}
    mats, uvs = [], []

    def visit(i: int) -> None:
        node = g["nodes"][i]
        for p in g["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if p.get("mode", 4) != 4:
                continue
            att = p["attributes"]
            n = g["accessors"][att["POSITION"]]["count"]
            idx = (_gltf_accessor(g, buffers, p["indices"]).ravel().astype(np.int64)
                   if "indices" in p else np.arange(n)).reshape(-1, 3)  # fmt: skip
            mi = p.get("material")
            mats.append(np.full(len(idx), ids.setdefault(mi, len(ids))))
            coord, a, (sx, sy), (ox, oy) = _gltf_coords(g["materials"][mi] if mi is not None else {})
            key = f"TEXCOORD_{coord}"
            if key not in att:
                uvs.append(np.zeros((len(idx), 3, 2)))
                continue
            acc = g["accessors"][att[key]]
            uv = _gltf_accessor(g, buffers, att[key]).astype(np.float64)
            if acc["componentType"] in (5121, 5123) and uv.size and float(np.max(uv)) > 1.0:  # stored as whole numbers
                uv = uv / (255.0 if acc["componentType"] == 5121 else 65535.0)
            c, s = np.cos(a), np.sin(a)
            u, v = uv[:, 0] * sx, uv[:, 1] * sy
            uv = np.stack([c * u + s * v + ox, -s * u + c * v + oy], 1)
            uvs.append(uv[idx])
        for c in node.get("children", []):
            visit(c)

    scenes = g.get("scenes", [])
    for r in scenes[g.get("scene", 0)]["nodes"] if scenes else range(len(g.get("nodes", []))):
        visit(r)
    return FileLook(np.concatenate(mats), np.concatenate(uvs), [_gltf_material(g, buffers, i, images) for i in ids],
                    images.notes)  # fmt: skip


# -- USD ------------------------------------------------------------------------------------------------------------
def _usd_material(mat, images: _Images) -> tuple[Material, str]:
    """(material, the name of its texture coordinates) of a UsdPreviewSurface."""
    from pxr import Ar, UsdShade

    if not mat:
        return Material("", _flat(*_to_srgb((0.8, 0.8, 0.8))), _orm(0.5, 0.0), _flat(1.0)), "st"
    name = mat.GetPrim().GetName()
    sh = mat.ComputeSurfaceSource()[0]
    coords: list[str] = []

    def source(inp):
        """What gives an input its value, through node graphs and the material's own inputs, or None."""
        got = inp.GetValueProducingAttributes() if inp else []
        return got[0] if got else None

    def shader(attr):
        """The shader whose output this is, or None (a plain value)."""
        out = attr is not None and UsdShade.Output.IsOutput(attr)
        return UsdShade.Shader(attr.GetPrim()) if out else None

    def places(t) -> str:
        """The name of the texture coordinates an image is read with."""
        at = shader(source(t.GetInput("st")))
        for _ in range(3):  # the reader, maybe behind a UsdTransform2d
            if not at:
                break
            if at.GetInput("varname"):
                v = source(at.GetInput("varname"))
                return str((v.Get() if v else None) or "st")
            if at.GetIdAttr().Get() == "UsdTransform2d":
                images.notes.append(f"{name}: a texture transform is not read")
            at = shader(source(at.GetInput("in")))
        return "st"

    def read(inp: str, default):
        """(value, None) or (None, (image, channel, scale)) of one input."""
        attr = source(sh.GetInput(inp)) if sh else None
        t = shader(attr)
        if attr is None:
            return default, None
        if t is None:
            v = attr.Get()
            return default if v is None else v, None
        file = source(t.GetInput("file")) if t.GetIdAttr().Get() == "UsdUVTexture" else None
        f = file.Get() if file else None
        if f is None:
            return default, None
        where = f.resolvedPath or f.path

        def load():
            got = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(where)) if f.resolvedPath else None
            if got:
                return read_rgba(bytes(got.GetBuffer()))
            p = images._find(f.path)
            if p is None:
                raise ValueError(f"{f.path} is not beside the file")
            return read_rgba(p)

        img = images.get(where, load)
        if img is None:
            return default, None
        st = places(t)
        if coords and st != coords[0]:
            images.notes.append(f"{name}: a map with other texture coordinates than its color map is not read")
            return default, None
        coords[:] = [st]
        k = source(t.GetInput("scale"))
        k = k.Get() if k else None
        return None, (img, attr.GetBaseName(), 1.0 if k is None else np.asarray(k, float))

    def grey(inp: str, default: float):
        v, t = read(inp, default)
        if t is None:
            return float(v)
        img, ch, k = t
        c = {"r": 0, "g": 1, "b": 2, "a": 3}.get(ch, 0)
        return _scaled(img[..., c], float(np.broadcast_to(k, 4)[c]))

    v, t = read("diffuseColor", (0.18, 0.18, 0.18))
    col = _flat(*_to_srgb(tuple(v))) if t is None else _tinted(t[0][..., :3], np.broadcast_to(t[2], 4)[:3])
    a = grey("opacity", 1.0)
    cut = grey("opacityThreshold", 0.0)
    a = a if isinstance(a, np.ndarray) else _flat(a)
    if isinstance(cut, float) and cut > 0:
        a = np.where(a >= 255.0 * cut, 255, 0).astype(np.uint8)
    occ = grey("occlusion", 1.0)
    _v, nt = read("normal", None)
    rough = grey("roughness", 0.5)
    return Material(name, col, _orm(rough, grey("metallic", 0.0), occ if isinstance(occ, np.ndarray) else None),
                    a, None if nt is None else _normal_map(nt[0]), t is not None, isinstance(rough, np.ndarray),
                    tinted=t is not None and not np.allclose(np.broadcast_to(t[2], 4)[:3], 1.0)), (coords or ["st"])[0]  # fmt: skip


def _read_usd(path: Path) -> FileLook:
    from pxr import Usd, UsdGeom, UsdShade

    from .import_body import visible_meshes

    stage = Usd.Stage.Open(str(path))
    images = _Images(path.parent)
    ids: dict[str, tuple[int, str]] = {}
    mats: list[Material] = []
    out_m, out_uv = [], []

    def material(prim) -> tuple[int, str]:
        m = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        key = str(m.GetPath()) if m else ""
        if key not in ids:
            got, coords = _usd_material(m if m else None, images)
            ids[key] = (len(mats), coords)
            mats.append(got)
        return ids[key]

    for p in visible_meshes(stage):
        mesh = UsdGeom.Mesh(p)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), np.int64)
        index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
        first = np.cumsum(counts) - counts
        nt = np.maximum(counts - 2, 0)
        face = np.repeat(np.arange(len(counts)), nt)
        k = np.arange(len(face)) - np.repeat(np.cumsum(nt) - nt, nt) + 1
        c = np.stack([first[face], first[face] + k, first[face] + k + 1], 1)  # the shape reader's fan, as corners
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            c = c[:, [0, 2, 1]]
        mi, coords = material(p)
        fm = np.full(len(counts), mi)
        names = {mi: coords}
        for s in UsdShade.MaterialBindingAPI(p).GetMaterialBindSubsets():
            si, names_ = material(s.GetPrim())
            names[si] = names_
            fm[np.asarray(s.GetIndicesAttr().Get(), np.int64)] = si
        uv = np.zeros((len(c), 3, 2))
        api = UsdGeom.PrimvarsAPI(p)
        for si, nm in names.items():
            sel = fm[face] == si
            pv = api.FindPrimvarWithInheritance(nm)
            flat = pv.ComputeFlattened() if pv and pv.HasValue() else None
            if flat is None or not sel.any():
                continue
            a = np.asarray(flat, np.float64).reshape(len(flat), -1)[:, :2]
            how = pv.GetInterpolation()
            if how == UsdGeom.Tokens.faceVarying and len(a) == len(index):
                uv[sel] = a[c[sel]]
            elif how in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(a) > index.max(initial=-1):
                uv[sel] = a[index[c[sel]]]
        uv[..., 1] = 1.0 - uv[..., 1]
        out_m.append(fm[face])
        out_uv.append(uv)
    return FileLook(np.concatenate(out_m), np.concatenate(out_uv), mats, images.notes)


def read_look(path: str | Path) -> FileLook:
    """The materials and texture coordinates of a body file, per triangle in ``read_body``'s order."""
    path = Path(path)
    ext = path.suffix.lower()
    got = (_read_obj if ext == ".obj" else _read_gltf if ext in (".gltf", ".glb") else _read_usd)(path)
    got.notes = list(dict.fromkeys(got.notes))
    return got
