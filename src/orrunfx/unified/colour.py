# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour without UVs: how a brick store can hold a textured prop's colour (docs/UNIFIED_FIELD.md "Colour test").

Two ways a field can keep surface colour, both measured against the prop's own UV texture:

* **per voxel**: an RGB value in every voxel of each 8x8x8 brick the surface passes through. Colour detail is the
  voxel size, so matching a texture means bricks at the texel size.
* **flat layer**: each brick the surface crosses holds small square colour tiles (r x r texels), one per facing
  direction the surface takes inside it (+x, -x, +y, -y, +z, -z); a surface point reads the tile of its own facing,
  projected flat. Like Ptex or a per-brick triplanar map, with no UVs. At r = 8 a brick at the texel's cell keeps
  8x8 colours per facing instead of 8x8x8.

Both are also set against the texture itself at lower resolutions (``texture``), which says what a given accuracy
means: "as good as the texture at half its resolution".

``measure(parts)`` samples the textured surface (area-weighted points, colour = the texture at their UVs), builds
each store from one set of points and scores it on another: PSNR and the 99th percentile error in 8-bit sRGB
steps, plus the bytes each store needs (RGB8, the same unit as the texture's). ``render`` draws the points so the
stores can be compared by eye. ``load_gltf`` reads a .gltf with its base-colour textures (our own small reader:
positions, UVs, indices, node transforms; no extensions).

Nothing in the app uses this; it is the U1 colour gate's measurement (``python -m orrunfx.unified.colour``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core import native

BRICK = 8
DIRS = 6  # +x, -x, +y, -y, +z, -z
_COMP = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Part:
    """One textured triangle mesh: world points (n, 3), triangles (m, 3), UVs (n, 2) with glTF's top-left origin,
    and its base-colour texture (h, w, 3) uint8 sRGB."""

    points: np.ndarray
    tris: np.ndarray
    uv: np.ndarray
    texture: np.ndarray
    name: str = ""
    normals: np.ndarray | None = None  # (n, 3) world vertex normals, when the file has them
    tangents: np.ndarray | None = None  # (n, 4) world vertex tangents + bitangent sign (glTF TANGENT)


# -- reading a .gltf ---------------------------------------------------------------------------------------------
def _accessor(g: dict, buffers: list[bytes], i: int) -> np.ndarray:
    a = g["accessors"][i]
    view = g["bufferViews"][a["bufferView"]]
    dtype = np.dtype(_COMP[a["componentType"]])
    width = _WIDTH[a["type"]]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or dtype.itemsize * width
    raw = np.frombuffer(buffers[view["buffer"]], np.uint8, count=stride * (a["count"] - 1) + dtype.itemsize * width,
                        offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dtype.itemsize * width), (stride, 1))
    out = np.ascontiguousarray(rows).view(dtype).reshape(a["count"], width)
    if a.get("normalized"):  # e.g. UVs stored as unsigned 8 or 16 bit: 0..max means 0..1
        return out.astype(np.float64) / float(2 ** (8 * dtype.itemsize) - 1)  # glTF normalizes unsigned types
    return out


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T  # glTF stores column-major
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(node.get("scale", (1.0, 1.0, 1.0)))[None, :]
    m[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return m


def read_image(path: str | Path) -> np.ndarray:
    """An image file as (h, w, 3) uint8 RGB, read with Qt (a core dependency)."""
    from PySide6.QtGui import QImage

    im = QImage(str(path))
    if im.isNull():
        raise ValueError(f"{path}: not an image Qt can read")
    return _rgb888(im)


def read_image_bytes(data: bytes) -> np.ndarray:
    """An encoded image (PNG, JPEG: a GLB's embedded textures) as (h, w, 3) uint8 RGB."""
    from PySide6.QtGui import QImage

    im = QImage.fromData(bytes(data))
    if im.isNull():
        raise ValueError("an embedded image Qt can't read")
    return _rgb888(im)


def _rgb888(im) -> np.ndarray:
    from PySide6.QtGui import QImage

    im = im.convertToFormat(QImage.Format.Format_RGB888)
    h, w = im.height(), im.width()
    rows = np.frombuffer(im.constBits(), np.uint8, count=im.bytesPerLine() * h).reshape(h, im.bytesPerLine())
    return rows[:, : w * 3].reshape(h, w, 3).copy()


def write_image(path: str | Path, img: np.ndarray) -> None:
    """(h, w, 3) uint8 RGB to an image file (format from the suffix), with Qt."""
    from PySide6.QtGui import QImage

    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape[:2]
    if not QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).save(str(path)):
        raise OSError(f"could not write {path}")


def load_gltf(path: str | Path) -> list[Part]:
    """Every triangle primitive of the default scene that has a base-colour texture, in world space."""
    path = Path(path)
    g = json.loads(path.read_text())
    buffers = [(path.parent / b["uri"]).read_bytes() for b in g["buffers"]]
    images: dict[int, np.ndarray] = {}

    def texture(mi: int) -> np.ndarray | None:
        info = g["materials"][mi].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if info is None:
            return None
        src = g["textures"][info["index"]]["source"]
        if src not in images:
            images[src] = read_image(path.parent / g["images"][src]["uri"])
        return images[src]

    parts: list[Part] = []

    def walk(ni: int, parent: np.ndarray) -> None:
        node = g["nodes"][ni]
        m = parent @ _node_matrix(node)
        for prim in g["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if prim.get("mode", 4) != 4 or "TEXCOORD_0" not in prim["attributes"] or "material" not in prim:
                continue
            tex = texture(prim["material"])
            if tex is None:
                continue
            p = _accessor(g, buffers, prim["attributes"]["POSITION"]).astype(np.float64)
            uv = _accessor(g, buffers, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            n = len(p)
            idx = _accessor(g, buffers, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim \
                else np.arange(n).reshape(-1, 3)
            p = p @ m[:3, :3].T + m[:3, 3]
            parts.append(Part(p, idx, uv, tex, g["meshes"][node["mesh"]].get("name", "")))
        for c in node.get("children", []):
            walk(c, m)

    for ni in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(ni, np.eye(4))
    if not parts:
        raise ValueError(f"{path}: no textured triangles")
    return parts


# -- sampling the textured surface ----------------------------------------------------------------------------------
def bilinear(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Texture colours (n, 3) float32 at UVs (glTF: u right, v down, repeat wrap), sampled bilinearly."""
    h, w = tex.shape[:2]
    x = np.mod(uv[:, 0], 1.0) * w - 0.5
    y = np.mod(uv[:, 1], 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, x1, y0, y1 = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
    t = tex.astype(np.float32)
    return ((t[y0, x0] * (1 - fx) + t[y0, x1] * fx) * (1 - fy) + (t[y1, x0] * (1 - fx) + t[y1, x1] * fx) * fy)


@dataclass
class Samples:
    p: np.ndarray  # (n, 3) float64
    n: np.ndarray  # (n, 3) float32 unit face normals
    c: np.ndarray  # (n, 3) float32, 0..255 sRGB
    uv: np.ndarray  # (n, 2) the texture coordinates they were read at
    part: np.ndarray  # (n,) int32, which part (texture)
    tri: np.ndarray | None = None  # (n,) int64 triangle within the part
    bary: np.ndarray | None = None  # (n, 3) barycentric weights


def _tri_geometry(part: Part):
    a, b, c = (part.points[part.tris[:, k]] for k in range(3))
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return a, b, c, cr, area


def sample(parts: list[Part], count: int, rng) -> Samples:
    """``count`` points spread over the surface by area, with face normals and texture colour."""
    geo = [_tri_geometry(pt) for pt in parts]
    areas = np.array([g[4].sum() for g in geo])
    per = rng.multinomial(count, areas / areas.sum())
    P, N, C, UV, I, T, W = [], [], [], [], [], [], []
    for j, (pt, (a, b, c, cr, area), k) in enumerate(zip(parts, geo, per, strict=True)):
        if k == 0:
            continue
        t = rng.choice(len(area), size=k, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random(k)), rng.random(k)
        w = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
        P.append(w[:, :1] * a[t] + w[:, 1:2] * b[t] + w[:, 2:] * c[t])
        N.append((cr[t] / np.maximum(np.linalg.norm(cr[t], axis=1), 1e-30)[:, None]).astype(np.float32))
        uv = sum(w[:, i:i + 1] * pt.uv[pt.tris[t, i]] for i in range(3))
        C.append(bilinear(pt.texture, uv))
        UV.append(uv)
        I.append(np.full(k, j, np.int32))
        T.append(t)
        W.append(w)
    return Samples(*(np.concatenate(x) for x in (P, N, C, UV, I, T, W)))


def texel_size(parts: list[Part]) -> float:
    """World size of one texel: area-weighted mean texel density of the triangles, as a length."""
    world = texels = 0.0
    for pt in parts:
        _a, _b, _c, _cr, area = _tri_geometry(pt)
        u = pt.uv[pt.tris]
        uv_area = 0.5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1])
                               - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]))
        world += float(area.sum())
        texels += float((uv_area * pt.texture.shape[0] * pt.texture.shape[1]).sum())
    return math.sqrt(world / texels)


def surface_area(parts: list[Part]) -> float:
    return float(sum(_tri_geometry(pt)[4].sum() for pt in parts))


def texture_bytes(parts: list[Part]) -> int:
    """RGB8 bytes of the distinct base-colour textures (no mips)."""
    seen = {id(pt.texture): pt.texture for pt in parts}
    return int(sum(t.shape[0] * t.shape[1] * 3 for t in seen.values()))


# -- the two stores -------------------------------------------------------------------------------------------------
def _key(ijk: np.ndarray) -> np.ndarray:
    ijk = ijk.astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def _average(keys: np.ndarray, colours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique keys and the mean colour of each."""
    uk, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    mean = np.stack([np.bincount(inv, colours[:, i], minlength=len(uk)) for i in range(3)], 1) / cnt[:, None]
    return uk, mean.astype(np.float32)


def _find(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    i = np.searchsorted(sorted_keys, keys)
    i = np.minimum(i, len(sorted_keys) - 1)
    return np.where(sorted_keys[i] == keys, i, -1)


class TextureColour:
    """The UV texture itself, box-filtered down by ``factor`` (1 = as shipped). ``rebaked`` moves its texel grid
    by half a texel first (resampled bilinearly): what any re-bake at the same resolution costs, the fair
    reference for a store built from the texture."""

    def __init__(self, parts: list[Part], factor: int, rebaked: bool = False):
        self.factor, self.shift = int(factor), 0.5 if rebaked else 0.0
        self.tex = {}
        for pt in parts:
            t = pt.texture
            if id(t) not in self.tex:
                f = self.factor
                h, w = (t.shape[0] // f) * f, (t.shape[1] // f) * f
                small = t[:h, :w].reshape(h // f, f, w // f, f, 3).mean((1, 3)).astype(np.float32)
                if self.shift:
                    hh, ww = small.shape[:2]
                    yy, xx = np.meshgrid((np.arange(hh) + 0.5 + self.shift) / hh, (np.arange(ww) + 0.5 + self.shift)
                                         / ww, indexing="ij")
                    small = bilinear(small, np.column_stack([xx.ravel(), yy.ravel()])).reshape(hh, ww, 3)
                self.tex[id(t)] = small
        self.parts = parts

    @property
    def nbytes(self) -> int:
        return int(sum(t.shape[0] * t.shape[1] * 3 for t in self.tex.values()))

    def score_on(self, s: Samples) -> np.ndarray:
        out = np.zeros_like(s.c)
        for j, pt in enumerate(self.parts):
            m = s.part == j
            tex = self.tex[id(pt.texture)]
            back = self.shift * np.array([1.0 / tex.shape[1], 1.0 / tex.shape[0]])
            out[m] = bilinear(tex, s.uv[m] - back)
        return out


class VoxelColour:
    """RGB per voxel of cell ``h`` in dense 8^3 bricks; read back trilinearly from the voxels that hold colour."""

    def __init__(self, s: Samples, h: float, origin: np.ndarray):
        self.h, self.origin = float(h), origin
        vox = np.floor((s.p - origin) / h).astype(np.int64)
        self.keys, self.colour = _average(_key(vox), s.c)
        self.bricks = len(np.unique(_key(np.floor_divide(vox, BRICK))))
        self.fallback = s.c.mean(0)

    @property
    def nbytes(self) -> int:
        return self.bricks * BRICK**3 * 3

    def __call__(self, p: np.ndarray, _n=None) -> np.ndarray:
        g = (p - self.origin) / self.h - 0.5
        base = np.floor(g).astype(np.int64)
        f = g - base
        acc = np.zeros((len(p), 3), np.float64)
        wsum = np.zeros(len(p))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    i = _find(self.keys, _key(base + (dx, dy, dz)))
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * \
                        (f[:, 2] if dz else 1 - f[:, 2]) * (i >= 0)
                    acc += w[:, None] * self.colour[np.maximum(i, 0)]
                    wsum += w
        out = acc / np.maximum(wsum, 1e-12)[:, None]
        out[wsum <= 1e-12] = self.fallback
        return out.astype(np.float32)


def _facing(n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction index 0..5, and the two in-plane axes, of each normal."""
    a = np.argmax(np.abs(n), axis=1)
    d = 2 * a + (n[np.arange(len(n)), a] < 0)
    u_ax = np.where(a == 0, 1, 0)
    v_ax = np.where(a == 2, 1, 2)
    return d, u_ax, v_ax


class FlatColour:
    """Bricks of side ``r * texel``; each holds an r x r RGB tile per facing direction the surface takes in it.
    Read back bilinearly in the tile of the point's own facing."""

    def __init__(self, s: Samples, texel: float, r: int, origin: np.ndarray):
        self.r = int(r)
        self.L = self.r * float(texel)
        self.origin = origin
        tile, tx, ty = self._coords(s.p, s.n)
        tkeys, inv = np.unique(tile, return_inverse=True)
        self.tiles = tkeys
        r = self.r
        flat = inv * (r * r) + np.clip(np.floor(ty), 0, r - 1).astype(np.int64) * r + \
            np.clip(np.floor(tx), 0, r - 1).astype(np.int64)
        cnt = np.bincount(flat, minlength=len(tkeys) * r * r).astype(np.float32)
        img = np.stack([np.bincount(flat, s.c[:, i], minlength=len(tkeys) * r * r) for i in range(3)], 1)
        img = (img / np.maximum(cnt, 1)[:, None]).astype(np.float32).reshape(len(tkeys), r, r, 3)
        self.img = _dilate(img, cnt.reshape(len(tkeys), r, r) > 0)
        self.fallback = s.c.mean(0)

    def _coords(self, p, n):
        g = (p - self.origin) / self.L
        b = np.floor(g).astype(np.int64)
        d, u_ax, v_ax = _facing(n)
        rows = np.arange(len(p))
        local = g - b
        tile = _key(b) * DIRS + d
        return tile, local[rows, u_ax] * self.r, local[rows, v_ax] * self.r

    @property
    def nbytes(self) -> int:
        return len(self.tiles) * self.r * self.r * 3

    def __call__(self, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        tile, tx, ty = self._coords(p, n)
        i = _find(self.tiles, tile)
        r = self.r
        x, y = np.clip(tx - 0.5, 0, r - 1), np.clip(ty - 0.5, 0, r - 1)
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, r - 1), np.minimum(y0 + 1, r - 1)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        t = np.maximum(i, 0)
        im = self.img
        out = (im[t, y0, x0] * (1 - fx) + im[t, y0, x1] * fx) * (1 - fy) + \
            (im[t, y1, x0] * (1 - fx) + im[t, y1, x1] * fx) * fy
        out[i < 0] = self.fallback
        return out.astype(np.float32)


class FittedColour:
    """Flat layer with fitted tiles: per brick of side ``brick * texel`` and facing, a tile on the plane of the
    surface's mean normal there, rx x ry texels of size ``texel`` sized to the surface it covers (no stretch on
    slanted faces, little empty space). Each tile also keeps a 16-byte header (normal, offsets, size)."""

    HEADER = 16

    def __init__(self, s: Samples, texel: float, brick: int, origin: np.ndarray):
        self.texel, self.L, self.origin = float(texel), int(brick) * float(texel), origin
        b, d = self._brick(s.p, s.n)
        tkeys, inv = np.unique(_key(b) * DIRS + d, return_inverse=True)
        self.tiles = tkeys
        nt = len(tkeys)
        nsum = np.stack([np.bincount(inv, s.n[:, i], minlength=nt) for i in range(3)], 1)
        nrm = nsum / np.maximum(np.linalg.norm(nsum, axis=1, keepdims=True), 1e-30)
        helper = np.where(np.abs(nrm[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        U = np.cross(nrm, helper)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        self.U, self.V = U, np.cross(nrm, U)
        u, v = self._uv(s.p, b, inv)
        lo_u = np.full(nt, np.inf)
        lo_v = np.full(nt, np.inf)
        np.minimum.at(lo_u, inv, u)
        np.minimum.at(lo_v, inv, v)
        hi_u = np.full(nt, -np.inf)
        hi_v = np.full(nt, -np.inf)
        np.maximum.at(hi_u, inv, u)
        np.maximum.at(hi_v, inv, v)
        self.lo = np.stack([lo_u, lo_v], 1)
        self.rx = np.maximum(1, np.ceil((hi_u - lo_u) / texel - 1e-9)).astype(np.int64)
        self.ry = np.maximum(1, np.ceil((hi_v - lo_v) / texel - 1e-9)).astype(np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.rx * self.ry)])
        ix, iy = self._texel(u, v, inv)
        flat = self.offset[inv] + np.clip(np.floor(iy), 0, self.ry[inv] - 1).astype(np.int64) * self.rx[inv] + \
            np.clip(np.floor(ix), 0, self.rx[inv] - 1).astype(np.int64)
        n = int(self.offset[-1])
        cnt = np.bincount(flat, minlength=n)
        img = np.stack([np.bincount(flat, s.c[:, i], minlength=n) for i in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        self.img = _dilate_flat(img.astype(np.float32), cnt > 0, self.offset, self.rx, self.ry)
        self.fallback = s.c.mean(0)

    def _brick(self, p, n):
        d, _u, _v = _facing(n)
        return np.floor((p - self.origin) / self.L).astype(np.int64), d

    def _uv(self, p, b, t):
        local = p - (self.origin + b * self.L)
        return np.einsum("ij,ij->i", local, self.U[t]), np.einsum("ij,ij->i", local, self.V[t])

    def _texel(self, u, v, t):
        return (u - self.lo[t, 0]) / self.texel, (v - self.lo[t, 1]) / self.texel

    @property
    def nbytes(self) -> int:
        return int(self.offset[-1]) * 3 + len(self.tiles) * self.HEADER

    def __call__(self, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        b, d = self._brick(p, n)
        i = _find(self.tiles, _key(b) * DIRS + d)
        t = np.maximum(i, 0)
        u, v = self._uv(p, b, t)
        tx, ty = self._texel(u, v, t)
        rx, ry = self.rx[t], self.ry[t]
        x, y = np.clip(tx - 0.5, 0, rx - 1), np.clip(ty - 0.5, 0, ry - 1)
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, rx - 1), np.minimum(y0 + 1, ry - 1)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        o, im = self.offset[t], self.img
        out = (im[o + y0 * rx + x0] * (1 - fx) + im[o + y0 * rx + x1] * fx) * (1 - fy) + \
            (im[o + y1 * rx + x0] * (1 - fx) + im[o + y1 * rx + x1] * fx) * fy
        out[i < 0] = self.fallback
        return out.astype(np.float32)


def _dilate_flat(img, filled, offset, rx, ry):
    """``_dilate`` for tiles of different sizes packed one after another."""
    tile = np.repeat(np.arange(len(rx)), rx * ry)
    k = np.arange(len(img)) - offset[tile]
    x, y = k % rx[tile], k // rx[tile]
    nbr = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ok = (x + dx >= 0) & (x + dx < rx[tile]) & (y + dy >= 0) & (y + dy < ry[tile])
        nbr.append(np.where(ok, np.arange(len(img)) + dx + dy * rx[tile], -1))
    img, filled = img.copy(), filled.copy()
    for _ in range(int((rx + ry).max())):
        if filled.all():
            break
        acc = np.zeros_like(img)
        cnt = np.zeros(len(img), np.float32)
        for j in nbr:
            ok = (j >= 0) & filled[np.maximum(j, 0)]
            acc[ok] += img[j[ok]]
            cnt += ok
        new = ~filled & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        filled |= new
    return img


def _dilate(img: np.ndarray, filled: np.ndarray, use_native: bool | None = None) -> np.ndarray:
    """Fill each tile's empty texels from filled neighbours (so bilinear reads never mix in black). The compiled
    core's ``tile_dilate`` gives the same bits."""
    if native.wants("tile_dilate", use_native) and img.dtype == np.float32 and img.ndim == 4:
        core = native._core
        assert core is not None
        img, filled = core.tile_dilate(np.ascontiguousarray(img), np.ascontiguousarray(filled, bool))
    else:
        img, filled = _dilate_np(img, filled)
    if not filled.all():  # a tile with no texels at all cannot happen; keep it safe anyway
        img[~filled] = img[filled].mean(0) if filled.any() else 0.0
    return img


def _dilate_np(img: np.ndarray, filled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img, filled = img.copy(), filled.copy()
    for _ in range(img.shape[1] + img.shape[2]):
        if filled.all():
            break
        acc = np.zeros_like(img)
        cnt = np.zeros(filled.shape, np.float32)
        for ax, sh in ((1, 1), (1, -1), (2, 1), (2, -1)):
            acc += np.roll(img * filled[..., None], sh, ax)
            cnt += np.roll(filled, sh, ax).astype(np.float32)
        new = ~filled & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        filled |= new
    return img, filled


# -- scoring ------------------------------------------------------------------------------------------------------
def score(store, test: Samples) -> dict:
    got = store.score_on(test) if isinstance(store, TextureColour) else store(test.p, test.n)
    err = np.abs(got - test.c)
    mse = float(np.mean(err**2))
    return {"psnr_db": 10 * math.log10(255.0**2 / max(mse, 1e-12)), "p99_error": float(np.percentile(err.max(1), 99)),
            "mean_error": float(err.mean())}


def measure(parts: list[Part], train: int | None = None, test: int = 1_000_000, seed: int = 0,
            texel_steps=(0.75, 1.0, 1.5, 2.0, 3.0), tile_res=(4, 8), voxel_steps=(1.0, 1.5, 2.0, 3.0),
            texture_factors=(1, 2, 4, 8), fitted_brick=(8, 16)) -> dict:
    """Both stores at a sweep of resolutions (multiples of the texture's texel size; flat tiles of each
    ``tile_res``), and the texture at each ``texture_factors`` reduction, scored on ``test`` fresh points.
    ``train`` points build the stores (default 6 per texel of the texture, at most 24M)."""
    rng = np.random.default_rng(seed)
    t = texel_size(parts)
    area = surface_area(parts)
    tris = sum(len(pt.tris) for pt in parts)
    texels = area / t**2
    train = int(min(24_000_000, 6 * texels)) if train is None else int(train)
    tr, te = sample(parts, train, rng), sample(parts, test, rng)
    origin = np.minimum(tr.p.min(0), te.p.min(0)) - 2 * BRICK * t * max([*voxel_steps, *(2 * k for k in texel_steps)])
    rows = []
    for f in texture_factors:
        for rebaked in (False, True):
            st = TextureColour(parts, f, rebaked)
            rows.append({"store": "texture re-baked" if rebaked else "texture", "step": float(f), "detail_m": f * t,
                         "bytes": st.nbytes, **score(st, te)})
    for r in tile_res:
        for k in texel_steps:
            st = FlatColour(tr, k * t, r, origin)
            rows.append({"store": f"flat layer {r}x{r}", "step": k, "detail_m": k * t, "bytes": st.nbytes,
                         "tiles": len(st.tiles), "tile_res": r, **score(st, te)})
    for r in fitted_brick:
        for k in texel_steps:
            st = FittedColour(tr, k * t, r, origin)
            rows.append({"store": f"fitted layer {r}", "step": k, "detail_m": k * t, "bytes": st.nbytes,
                         "tiles": len(st.tiles), "brick_texels": r, **score(st, te)})
    for k in voxel_steps:
        st = VoxelColour(tr, k * t, origin)
        rows.append({"store": "per voxel", "step": k, "detail_m": k * t, "bytes": st.nbytes, "bricks": st.bricks,
                     **score(st, te)})
    return {"format": "orrunfx.unified-colour/1", "triangles": int(tris), "area_m2": area, "texel_m": t,
            "texture_bytes": texture_bytes(parts), "textures": len({id(pt.texture) for pt in parts}),
            "texels_on_surface": texels, "train_points": train, "test_points": test,
            "rows": rows}


def at_budget(result: dict, store: str, budget: int) -> dict | None:
    """The most accurate row of ``store`` that fits in ``budget`` bytes."""
    ok = [r for r in result["rows"] if r["store"] == store and r["bytes"] <= budget]
    return max(ok, key=lambda r: r["psnr_db"]) if ok else None


# -- pictures -----------------------------------------------------------------------------------------------------
def render(points: np.ndarray, colours: np.ndarray, normals: np.ndarray, size: int = 1024, view=(0.35, -1.0, 0.25),
           up=(0.0, 0.0, 1.0), box=None) -> np.ndarray:
    """Orthographic point picture (size, size, 3) uint8 with a z-buffer; points facing away are dropped.
    ``box`` (lo, hi) in the picture's own (right, up) units zooms in."""
    f = -np.asarray(view, np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    keep = normals @ (-f) > 0.0
    p, c = points[keep], colours[keep]
    x, y, z = p @ r, p @ u, p @ f
    if box is None:
        lo = np.array([x.min(), y.min()])
        hi = np.array([x.max(), y.max()])
    else:
        lo, hi = (np.asarray(b, np.float64) for b in box)
    s = (size - 1) / float((hi - lo).max())
    px = np.round((x - lo[0]) * s).astype(np.int64)
    py = np.round((hi[1] - y) * s).astype(np.int64)
    inside = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    px, py, z, c = px[inside], py[inside], z[inside], c[inside]
    pix = py * size + px
    order = np.lexsort((z, pix))  # nearest first within each pixel
    pix, c = pix[order], c[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    img = np.full((size * size, 3), 24, np.uint8)
    img[pix[first]] = np.clip(np.round(c[first]), 0, 255).astype(np.uint8)
    hit = np.zeros(size * size, bool)
    hit[pix[first]] = True
    return _fill_pinholes(img.reshape(size, size, 3), hit.reshape(size, size))


def _fill_pinholes(img: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """Empty pixels with at least 5 of 8 neighbours drawn take their mean (gaps between points, not edges)."""
    pad_i = np.pad(img.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
    pad_h = np.pad(hit, 1)
    acc = np.zeros(img.shape, np.float32)
    cnt = np.zeros(hit.shape, np.int32)
    h, w = hit.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                m = pad_h[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                acc += pad_i[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] * m[..., None]
                cnt += m
    fill = ~hit & (cnt >= 5)
    out = img.copy()
    out[fill] = np.round(acc[fill] / cnt[fill][:, None]).astype(np.uint8)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.colour", description=__doc__.split("\n\n")[0])
    ap.add_argument("gltf", help="a .gltf with base-colour textures")
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--test", type=int, default=1_000_000)
    a = ap.parse_args(argv)
    result = measure(load_gltf(a.gltf), test=a.test)
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
