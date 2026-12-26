"""FR2: surface material tiles of the unified field, as Orrastra Render reads them.

A field object has no UVs. Its colour and PBR inputs live in small r x r tiles per brick and *facing* (the main axis
of the surface normal and its sign: +x, -x, +y, -y, +z, -z), as the U1 brick store writes them
(``docs/UNIFIED_FIELD.md``, contract in ``docs/handoff/notes/renderer-field.md``). This module holds everything the
renderer needs on the CPU side; the GPU reads the same layout in ``slang/field.slang``.

- **Layout.** Per brick a 6-bit ``facing`` mask and ``tile_first``; a brick's tiles follow in facing order. A tile is
  r x r texels, stored as (r/4)^2 GPU blocks row-major by block, 16 texels row-major in a block. The in-tile axes of
  facing axis a are the other two in ascending order (x: (y, z), y: (x, z), z: (x, y)), not mirrored for minus
  facings. A texel's centre is at (i + 0.5) / r of the brick; reads are bilinear, clamped to [0.5, r - 0.5].
- **Channels**, read by name (anything else is kept but not shaded): ``colour`` (BC7, sRGB), ``roughmetal`` (BC5,
  linear: x = roughness as glTF / Principled, y = metallic), ``occlusion`` (BC4, linear, optional) and ``normal``
  (BC5, the facing frame below). ``raw`` stores uint8 texels uncompressed (the stand-in bake's codec).
- **Facing frame** of the normal tiles (store-local space): at a surface point with unit outward normal n and facing
  axes (a_u, a_v), T = normalize(e_au - (n . e_au) n) and B = n x T. A tile texel holds (N . T, N . B) of the
  perturbed normal N as (v + 1) * 127.5; z is rebuilt (>= 0) per texel, and texels are blended as vectors.
- **Missing tile.** If the hit's brick has no tile for the facing, the tile of the same facing in the nearest of its
  26 neighbours is read (at the point's position shifted into it, so the read clamps to that tile's edge). With none,
  the second facing's tile is read the same way (the bake chose facings by the source mesh's normal, which can
  differ from the field's near 45 degrees), and with none of those the material's own value. (The U1 store's
  reader tries the next coarser level instead of the second facing; the renderer uploads level 0 only.)
- **Seams.** Where the normal is near 45 degrees between two axes, ``seam`` < 1 blends the second facing's tile in:
  with q = |n_second| / |n_main|, its weight is 0.5 * smoothstep((q - seam) / (1 - seam)), so 0.5 at exactly 45
  degrees and 0 below q = seam. ``seam`` = 1 is a hard pick.

BC7 decoding is mode 6 only: the U1 encoder (``orrunfx.unified.blocks``) writes nothing else, and other modes are
refused rather than misread. Decoders are bit-exact to the D3D11 rules, so a CPU decode equals what a GPU sampler
reads. The stand-in :func:`bake` fits tiles to any function of the surface by least squares for a bilinear read (the
U1 method), so FR2 can be tested against exact values before the U1 reader (FR3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .field import BRICK, BrickSet

DIRS = 6
AXES = ((1, 2), (0, 2), (0, 1))  # in-tile axes (u, v) of each facing axis
NEIGHBOURS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z],
                      np.int64)
CODEC_WIDTH = {"bc7": 3, "bc5": 2, "bc4": 1, "bc6h": 3, "f16": 3, "r32f": 1}
# FR6: physical values as floats (BC6H_UF16, plain f16 in 4x4 blocks, one float32 a texel)
FLOAT_CODECS = ("bc6h", "f16", "r32f")
# the channels the renderer shades with, and their encoding
SHADED = {"colour": "srgb", "roughmetal": "linear", "occlusion": "linear", "normal": "normal",
          "skin_epi": "skin", "skin_derm": "skin"}
# FR6 biophysical skin (orrunrender.skin.SkinParams), the physical numbers, grouped by layer
SKIN = {"skin_epi": ("melanin", "eumelanin", "epidermis_mm"), "skin_derm": ("blood", "oxygenation", "scatter")}
# FR6 detail recipe (C2; orrunrender.recipe): channel -> (codec, scale, offset, what the physical values are).
# physical = stored * scale + offset (BC4/BC5 stored 0..255; r32f stored as is). Format note: docs/UNIFIED_FIELD.md.
RECIPE = {
    "ridge_phase": ("r32f", (1.0,), (0.0,), "friction-ridge phase in cycles, continuous (no wrap)"),
    "ridge_depth": ("bc4", (0.12 / 255,), (0.0,), "ridge furrow depth, mm (0-0.12)"),
    "pores": ("bc5", (600 / 255, 0.2 / 255), (0.0, 0.05), "pore density per cm^2 (0-600), pore size mm (0.05-0.25)"),
    "tension_dir": ("bc5", (2 / 255, 2 / 255), (-1.0, -1.0),
                    "Langer's lines: doubled-angle vector (cos 2a, sin 2a) x anisotropy in the facing's in-tile axes"),
    "relief": ("bc5", (0.1 / 255, 0.8 / 255), (0.0, 0.2), "microrelief furrow depth mm (0-0.1), cell size mm (0.2-1)"),
}
SHADED.update(dict.fromkeys(RECIPE, "recipe"))
# OpenPBR inputs the base tiles don't carry, as physical floats (bc6h is unsigned: a negative height needs f16).
# emission: OpenPBR emission_color * emission_luminance / 683 (openpbr.NITS_PER_UNIT), linear Rec.709, the units of
# a Material's emission. openpbr_mask: geometry_opacity 0..1, coat_weight 0..1 (the material's coat is scaled by it),
# height in mm along the normal (exported as a displacement map; shaded through the normal tiles it is baked into).
PHYSICAL = {"emission": ("emission_r", "emission_g", "emission_b"),
            "openpbr_mask": ("opacity", "coat_weight", "height_mm"),
            # paint's marks (orrunfx.paint): the highlight's tangent as a doubled angle times OpenPBR
            # specular_roughness_anisotropy, in the facing's in-tile axes (signed: f16, not bc6h)
            "aniso": ("cos2a_anisotropy", "sin2a_anisotropy", "unused")}
SHADED.update(dict.fromkeys(PHYSICAL, "physical"))
# Moving wrinkles of an imported face: three sets, each what its pictures change against the resting skin, added by how far
# the face shapes bring it in (``shell.ShellMap.wrinkle``). First the bump and roughness (the normal in the facing's
# axes, x and y in -1..1, and the roughness), then the linear colour.
WRINKLES = ("wrinkle1", "wrinkle2", "wrinkle3", "wrinkle1_colour", "wrinkle2_colour", "wrinkle3_colour")
SHADED.update(dict.fromkeys(WRINKLES, "physical"))
NORMALS = ("normal", "normal-axis")  # normal tile encodings: the facing frame (FR2), or the facing's axes (FR3)
_POP = np.array([bin(i).count("1") for i in range(64)], np.int64)


@dataclass
class TileChannel:
    """One tile channel of a store (the U1 meta's ``tile_channels`` entry). Values are 0..255."""

    name: str
    codec: str = "bc7"  # bc7, bc5, bc4, bc6h, f16, or raw (uint8 texels, ``width`` a texel)
    r: int = 8
    encoding: str = "srgb"  # srgb, linear, normal
    default: tuple = (128.0, 128.0, 128.0)
    width: int = 3  # stored values a texel (raw codec)
    scale: tuple | None = None  # FR6 recipe channels: physical = stored * scale + offset (per stored value)
    offset: tuple | None = None

    def __post_init__(self):
        if self.encoding == "recipe" and self.name in RECIPE:
            spec = RECIPE[self.name]
            self.scale = tuple(spec[1]) if self.scale is None else tuple(self.scale)
            self.offset = tuple(spec[2]) if self.offset is None else tuple(self.offset)
        if self.codec in CODEC_WIDTH:
            self.width = CODEC_WIDTH[self.codec]
        elif self.codec == "raw" and self.encoding in NORMALS:
            self.width = 2  # facing-frame x, y; z is rebuilt
        elif self.codec != "raw":
            raise ValueError(f"tile channel {self.name}: unknown codec {self.codec!r}")
        if self.encoding == "skin" and self.codec not in ("bc6h", "f16"):
            raise ValueError(f"tile channel {self.name}: skin tiles are bc6h or f16, not {self.codec}")
        if self.encoding == "physical" and self.codec not in ("bc6h", "f16"):
            raise ValueError(f"tile channel {self.name}: physical tiles are bc6h or f16, not {self.codec}")
        if self.codec in FLOAT_CODECS and self.encoding not in ("skin", "recipe", "physical"):
            raise ValueError(f"tile channel {self.name}: float codecs go with the skin, recipe or physical encoding")
        if self.encoding == "recipe" and self.name in RECIPE and RECIPE[self.name][0] == "r32f" and self.codec != "r32f":
            # a continuous phase in cycles: 8-bit raw texels would keep whole cycles only (no ridges)
            raise ValueError(f"tile channel {self.name}: recipe codec is r32f, not {self.codec}")
        if self.encoding == "recipe" and self.name in RECIPE and self.codec not in (RECIPE[self.name][0], "raw"):
            raise ValueError(f"tile channel {self.name}: recipe codec is {RECIPE[self.name][0]}, not {self.codec}")
        if self.r % 4 or self.r <= 0:
            raise ValueError(f"tile channel {self.name}: r must be a multiple of 4, not {self.r}")
        if self.name in SHADED and SHADED[self.name] != self.encoding and not (
                self.name == "normal" and self.encoding in NORMALS):
            raise ValueError(f"tile channel {self.name} must be {SHADED[self.name]}, not {self.encoding}")


def channels_to_json(ch: dict) -> str:
    return json.dumps({k: {"codec": c.codec, "r": c.r, "encoding": c.encoding, "default": list(map(float, c.default)),
                           "width": c.width, **({"scale": list(c.scale), "offset": list(c.offset)} if c.scale else {})}
                       for k, c in ch.items()})


def channels_from_json(s: str) -> dict:
    return {k: TileChannel(k, v["codec"], int(v["r"]), v["encoding"], tuple(v["default"]), int(v.get("width", 3)),
                           tuple(v["scale"]) if "scale" in v else None, tuple(v["offset"]) if "offset" in v else None)
            for k, v in json.loads(s).items()}


# -- block decoders (bit-exact, D3D11 rules) ------------------------------------------------------------------------
_BC7_W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int32)


def _bits(data: np.ndarray, nbits: int) -> np.ndarray:
    return np.unpackbits(np.asarray(data, np.uint8).reshape(len(data), -1), axis=1, bitorder="little")[:, :nbits]


def _get(bits: np.ndarray, start: int, width: int) -> np.ndarray:
    w = (1 << np.arange(width, dtype=np.int64))
    return bits[:, start:start + width].astype(np.int64) @ w


def bc7_decode(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC7 blocks (mode 6) to (n, 16, 3) uint8 RGB, texels row-major. Alpha is ignored."""
    data = np.asarray(data, np.uint8).reshape(-1, 16)
    bits = _bits(data, 128)
    if len(bits) and not ((bits[:, :6] == 0).all() and (bits[:, 6] == 1).all()):
        raise ValueError("BC7 block in a mode other than 6: the U1 encoder writes mode 6 only")
    p0, p1 = _get(bits, 63, 1), _get(bits, 64, 1)
    e0 = np.stack([(_get(bits, 7 + 14 * c, 7) << 1) | p0 for c in range(3)], 1).astype(np.int32)
    e1 = np.stack([(_get(bits, 14 + 14 * c, 7) << 1) | p1 for c in range(3)], 1).astype(np.int32)
    k = np.stack([_get(bits, 65, 3)] + [_get(bits, 68 + 4 * (t - 1), 4) for t in range(1, 16)], 1)
    w = _BC7_W4[k][..., None]
    return (((64 - w) * e0[:, None, :] + w * e1[:, None, :] + 32) >> 6).astype(np.uint8)


def bc4_decode(data: np.ndarray) -> np.ndarray:
    """(n, 8) uint8 BC4 (unsigned) blocks to (n, 16) float32 values in 0..255 (unrounded, as a GPU filters them)."""
    data = np.asarray(data, np.uint8).reshape(-1, 8)
    bits = _bits(data, 64)
    e0 = _get(bits, 0, 8).astype(np.float32)[:, None]
    e1 = _get(bits, 8, 8).astype(np.float32)[:, None]
    k = np.stack([_get(bits, 16 + 3 * t, 3) for t in range(16)], 1)
    i = np.arange(8, dtype=np.float32)[None]
    eight = np.where(i == 0, e0, np.where(i == 1, e1, ((8 - i) * e0 + (i - 1) * e1) / 7))
    six = np.where(i == 0, e0, np.where(i == 1, e1, ((6 - i) * e0 + (i - 1) * e1) / 5))
    six = np.where(i == 6, 0.0, np.where(i == 7, 255.0, six))
    pal = np.where(e0 > e1, eight, six).astype(np.float32)
    return np.take_along_axis(pal, k, 1)


def bc5_decode(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC5 blocks to (n, 16, 2) float32 in 0..255."""
    data = np.asarray(data, np.uint8).reshape(-1, 16)
    return np.stack([bc4_decode(data[:, :8]), bc4_decode(data[:, 8:])], -1)


def f16_decode(data: np.ndarray) -> np.ndarray:
    """(n, 96) uint8 f16 blocks (16 texels x 3 little-endian half floats) to (n, 16, 3) float32."""
    return np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 96)).view("<f2").reshape(-1, 16, 3).astype(
        np.float32)


def r32f_decode(data: np.ndarray) -> np.ndarray:
    """(n, 64) uint8 blocks of 16 little-endian float32 to (n, 16, 1) float32."""
    return np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 64)).view("<f4").reshape(-1, 16, 1).astype(
        np.float32)


def f16_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16, 3) floats to (n, 96) uint8 f16 blocks."""
    return np.ascontiguousarray(np.asarray(blocks, np.float32).reshape(-1, 16, 3).astype("<f2")).view(np.uint8).reshape(
        -1, 96)


def to_blocks(tex: np.ndarray, r: int) -> np.ndarray:
    """Tiles (ntiles, r*r, c) row-major -> (ntiles * (r/4)^2, 16, c) blocks, row-major by block (``decode`` undoes it)."""
    k = r // 4
    c = tex.shape[-1]
    return tex.reshape(-1, k, 4, k, 4, c).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, c)


def encode(ch: TileChannel, tex: np.ndarray) -> np.ndarray:
    """Tiles (ntiles, r*r, width) in a float codec to the stored blocks."""
    blk = to_blocks(np.asarray(tex, np.float32), ch.r)
    if ch.codec == "r32f":
        return np.ascontiguousarray(blk[..., :1].astype("<f4")).view(np.uint8).reshape(-1, 64)
    if ch.codec == "f16":
        return f16_encode(blk)
    if ch.codec == "bc6h":
        from .bc6h import bc6h_encode

        return bc6h_encode(blk)
    raise ValueError(f"tile channel {ch.name}: encode writes float codecs only, not {ch.codec}")


def decode(ch: TileChannel, data: np.ndarray, ntiles: int) -> np.ndarray:
    """A channel's stored tiles as (ntiles, r*r, width) float32 values 0..255 (float codecs: the physical values),
    texels row-major (v, then u)."""
    r2 = ch.r * ch.r
    if ntiles == 0:
        return np.zeros((0, r2, ch.width), np.float32)
    if ch.codec == "raw":
        return np.asarray(data, np.float32).reshape(ntiles, r2, ch.width)
    if ch.codec == "bc6h":
        from .bc6h import bc6h_decode

        dec = bc6h_decode(data)
    else:
        dec = {"bc7": bc7_decode, "bc5": bc5_decode, "bc4": lambda d: bc4_decode(d)[..., None],
               "f16": f16_decode, "r32f": r32f_decode}[ch.codec](data)
    k = ch.r // 4
    if len(dec) != ntiles * k * k:
        raise ValueError(f"tile channel {ch.name}: {len(dec)} blocks for {ntiles} tiles of {ch.r}x{ch.r}")
    c = dec.shape[-1]
    return dec.astype(np.float32).reshape(ntiles, k, k, 4, 4, c).transpose(0, 1, 3, 2, 4, 5).reshape(ntiles, r2, c)


# -- facings and frames --------------------------------------------------------------------------------------------
def facing_of(n: np.ndarray) -> np.ndarray:
    """Facing (0..5: +x, -x, +y, -y, +z, -z) of normals (m, 3): the main axis and its sign."""
    n = np.asarray(n, np.float64).reshape(-1, 3)
    ax = np.argmax(np.abs(n), axis=1)
    return 2 * ax + (n[np.arange(len(n)), ax] < 0)


def second_facing(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The facing of the second-largest normal axis and q = |n_second| / |n_main| (1 at 45 degrees)."""
    n = np.asarray(n, np.float64).reshape(-1, 3)
    a = np.abs(n)
    order = np.argsort(-a, axis=1, kind="stable")
    rows = np.arange(len(n))
    a0, a1 = order[:, 0], order[:, 1]
    q = a[rows, a1] / np.maximum(a[rows, a0], 1e-30)
    return 2 * a1 + (n[rows, a1] < 0), q


def seam_weight(q: np.ndarray, seam: float) -> np.ndarray:
    """Weight of the second facing's tile (see the module docstring)."""
    if seam >= 1.0:
        return np.zeros_like(np.asarray(q, np.float64))
    x = np.clip((np.asarray(q, np.float64) - seam) / (1.0 - seam), 0.0, 1.0)
    return 0.5 * x * x * (3.0 - 2.0 * x)


def facing_frame(n: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tangent T and bitangent B (m, 3) of the facing frame at unit normals n for facings f."""
    n = np.asarray(n, np.float64).reshape(-1, 3)
    au = np.array([u for u, _ in AXES])[np.asarray(f) // 2]
    e = np.zeros_like(n)
    e[np.arange(len(n)), au] = 1.0
    t = e - (n * e).sum(1, keepdims=True) * n
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    return t, np.cross(n, t)


def axis_frame(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Normal tiles encoded "normal-axis" (U1 ``facing_normals``): (x, y, z) along the facing's in-tile axes and
    its own direction -> local vectors (m, 3)."""
    f = np.asarray(f, np.int64)
    ax = np.array(AXES)[f // 2]
    rr = np.arange(len(f))
    out = np.zeros((len(f), 3))
    out[rr, ax[:, 0]] = v[:, 0]
    out[rr, ax[:, 1]] = v[:, 1]
    out[rr, f // 2] = np.where(f % 2 == 0, 1.0, -1.0) * v[:, 2]
    return out


def normal_xyz(xy: np.ndarray) -> np.ndarray:
    """Facing-frame unit vectors (..., 3) from stored (x, y) in 0..255, z rebuilt >= 0 (per texel)."""
    v = np.asarray(xy, np.float32) / 127.5 - 1.0
    z = np.sqrt(np.clip(1.0 - (v * v).sum(-1), 0.0, 1.0))
    return np.concatenate([v, z[..., None]], -1)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# -- the reference read ----------------------------------------------------------------------------------------
def bilinear(tx: np.ndarray, ty: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Texel indices (m, 4) in an r x r tile and weights of a bilinear read clamped to the tile."""
    x = np.clip(np.asarray(tx) - 0.5, 0, r - 1)
    y = np.clip(np.asarray(ty) - 0.5, 0, r - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, r - 1), np.minimum(y0 + 1, r - 1)
    fx, fy = x - x0, y - y0
    idx = np.stack([y0 * r + x0, y0 * r + x1, y1 * r + x0, y1 * r + x1], 1)
    w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
    return idx, w


def tile_index(bs: BrickSet, rows: np.ndarray, f: np.ndarray, level: int = 0) -> np.ndarray:
    """Tile number of facing ``f`` in brick rows ``rows`` (-1 where the brick has none or the row is -1)."""
    lv = bs.levels[level]
    rows = np.asarray(rows, np.int64)
    f = np.asarray(f, np.int64)
    if lv.facing is None:
        return np.full(len(rows), -1, np.int64)
    m = lv.facing[np.maximum(rows, 0)].astype(np.int64)
    has = (rows >= 0) & (((m >> f) & 1) == 1)
    below = _POP[m & ((1 << f) - 1)]
    return np.where(has, lv.tile_first[np.maximum(rows, 0)].astype(np.int64) + below, -1)


def locate(bs: BrickSet, p: np.ndarray, f: np.ndarray, level: int = 0, coords: bool = False):
    """Tile (-1 = none near) and in-brick coords (m, 3; in [0, 1] in the tile's own brick, possibly outside after
    the neighbour fallback) of local points ``p`` read for facing ``f``; with ``coords``, also the brick coords
    whose tile it is."""
    lv = bs.levels[level]
    g = (np.asarray(p, np.float64).reshape(-1, 3) - bs.origin) / (BRICK * bs.cell_at(level))
    b = np.floor(g).astype(np.int64)
    local = g - b
    ti = tile_index(bs, lv.find(b), f, level)
    home = b.copy()
    miss = np.nonzero(ti < 0)[0]
    if len(miss):
        best = np.full(len(miss), np.inf)
        lm = local[miss]
        for o in NEIGHBOURS:  # the nearest neighbour (by the gap from the point to its box) with that facing's tile
            gap = np.where(o > 0, 1 - lm, np.where(o < 0, lm, 0.0))
            d2 = (gap * gap).sum(1)
            j = tile_index(bs, lv.find(b[miss] + o), f[miss], level)
            take = (j >= 0) & (d2 < best)
            best[take] = d2[take]
            ti[miss[take]] = j[take]
            local[miss[take]] = lm[take] - o
            home[miss[take]] = b[miss[take]] + o
    return (ti, local, home) if coords else (ti, local)


def texels(bs: BrickSet, name: str, level: int = 0) -> np.ndarray:
    """A channel's decoded tiles (cached on the level until a bake changes them)."""
    lv = bs.levels[level]
    cache = lv.__dict__.setdefault("_decoded", {})
    if name not in cache:
        cache[name] = decode(bs.channels[name], lv.tiles[name], lv.ntiles)
    return cache[name]


FILTERS = ("clamped", "bilinear", "bspline", "catmull-rom")  # field_layout.FILTERS, same numbers
FILTER = "bilinear"  # the default tile filter (FR3; docs/handoff/notes/renderer-field.md "FR3")


def cubic_weights(t: np.ndarray, kind: str) -> np.ndarray:
    """(m, 4) weights of the taps at -1, 0, 1, 2 around t in [0, 1): cubic B-spline or Catmull-Rom."""
    t = np.asarray(t, np.float64)
    t2, t3 = t * t, t * t * t
    if kind == "bspline":
        return np.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], 1)
    return np.stack([0.5 * (-t3 + 2 * t2 - t), 0.5 * (3 * t3 - 5 * t2 + 2), 0.5 * (-3 * t3 + 4 * t2 + t),
                     0.5 * (t3 - t2)], 1)


def neighbour_tile(bs: BrickSet, coord: np.ndarray, f: np.ndarray, du: np.ndarray, dv: np.ndarray,
                   level: int = 0) -> np.ndarray:
    """Tile of facing ``f`` in the brick ``du``, ``dv`` along the facing's in-tile axes from ``coord`` (or one brick
    in front of or behind it, where the surface steps), -1 if none: the GPU's ``nb_tile``."""
    lv = bs.levels[level]
    f = np.asarray(f, np.int64)
    a = f // 2
    eu = np.eye(3, dtype=np.int64)[np.array([u for u, _ in AXES])[a]]
    ev = np.eye(3, dtype=np.int64)[np.array([v for _, v in AXES])[a]]
    ea = np.eye(3, dtype=np.int64)[a]
    base = np.asarray(coord, np.int64) + eu * np.asarray(du)[:, None] + ev * np.asarray(dv)[:, None]
    out = np.full(len(f), -1, np.int64)
    for dw in (0, -1, 1):
        left = out < 0
        if not left.any():
            break
        j = tile_index(bs, lv.find(base[left] + dw * ea[left]), f[left], level)
        out[np.nonzero(left)[0]] = j
    return out


def filter_taps(bs: BrickSet, ti: np.ndarray, coord: np.ndarray, f: np.ndarray, uv: np.ndarray, r: int,
                filt: str = FILTER, level: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The texels a read takes and their weights: tile (m, K), texel in it (m, K), weight (m, K), for reads at
    in-tile coords ``uv`` (m, 2) of tiles ``ti`` (of bricks ``coord``, facings ``f``). ``clamped`` = bilinear
    inside the tile, clamped at its border (FR2); ``bilinear``, ``bspline`` (cubic B-spline) and ``catmull-rom``
    read across brick borders from the neighbour's tile of the same facing (the texel grids continue from brick to
    brick), and the tile's own edge texel where there is none: the GPU's ``tile_read``."""
    if filt not in FILTERS:
        raise ValueError(f"tile filter {filt!r}: one of {', '.join(FILTERS)}")
    ti = np.asarray(ti, np.int64)
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if filt == "clamped":
        idx, w = bilinear(uv[:, 0] * r, uv[:, 1] * r, r)
        return np.repeat(ti[:, None], 4, 1), idx, w
    x = uv[:, 0] * r - 0.5
    y = uv[:, 1] * r - 0.5
    fx, fy = np.floor(x), np.floor(y)
    if filt == "bilinear":
        lo, n = 0, 2
        wx = np.stack([1 - (x - fx), x - fx], 1)
        wy = np.stack([1 - (y - fy), y - fy], 1)
    else:
        lo, n = -1, 4
        wx, wy = cubic_weights(x - fx, filt), cubic_weights(y - fy, filt)
    ix0 = fx.astype(np.int64) + lo
    iy0 = fy.astype(np.int64) + lo
    tiles, tex_i, ws = [], [], []
    for j in range(n):
        iy = iy0 + j
        dv = np.floor_divide(iy, r)
        for k in range(n):
            ix = ix0 + k
            du = np.floor_divide(ix, r)
            tt = ti.copy()
            off = np.nonzero((du != 0) | (dv != 0))[0]
            if len(off):
                tt[off] = neighbour_tile(bs, coord[off], np.asarray(f)[off], du[off], dv[off], level)
            lx, ly = ix - du * r, iy - dv * r
            miss = tt < 0
            tt[miss] = ti[miss]
            lx[miss] = np.clip(ix[miss], 0, r - 1)
            ly[miss] = np.clip(iy[miss], 0, r - 1)
            tiles.append(tt)
            tex_i.append(ly * r + lx)
            ws.append(wx[:, k] * wy[:, j])
    return np.stack(tiles, 1), np.stack(tex_i, 1), np.stack(ws, 1)


def read_facing(bs: BrickSet, name: str, p: np.ndarray, f: np.ndarray, level: int = 0,
                filt: str = FILTER) -> tuple[np.ndarray, np.ndarray]:
    """Values (m, c; 0..255; normals as facing-frame unit vectors, blended unnormalised) of channel ``name`` for
    facing ``f`` at local points ``p`` read by ``filt`` (:func:`filter_taps`), and which points found a tile."""
    ch = bs.channels[name]
    ti, local, bc = locate(bs, p, f, level, coords=True)
    got = ti >= 0
    c = 3 if ch.encoding in NORMALS else ch.width
    out = np.zeros((len(ti), c))
    if not got.any():
        return out, got
    a = np.asarray(f)[got] // 2
    rows = np.arange(int(got.sum()))
    ua = np.array([u for u, _ in AXES])[a]
    va = np.array([v for _, v in AXES])[a]
    lg = local[got]
    uv = np.stack([lg[rows, ua], lg[rows, va]], 1)
    tt, tx, w = filter_taps(bs, ti[got], bc[got], np.asarray(f)[got], uv, ch.r, filt, level)
    vals = texels(bs, name, level)[tt, tx]  # (g, K, width)
    if ch.encoding in NORMALS:
        vals = normal_xyz(vals[..., :2])
    out[got] = np.einsum("nk,nkc->nc", w, vals)[:, :c]
    return out, got


def read(bs: BrickSet, name: str, p: np.ndarray, n: np.ndarray, seam: float = 1.0, level: int = 0,
         filt: str = FILTER) -> np.ndarray:
    """The renderer's read of channel ``name`` at local points ``p`` with unit local normals ``n`` (the reference
    the GPU matches). Colour: linear RGB 0..1 (each facing read bilinearly in sRGB, as the tiles were fitted, then
    decoded; facings blend in linear light). Linear channels: 0..1. Normals: unit perturbed normals in local space.
    Points with no tile near get NaN."""
    ch = bs.channels[name]
    n = np.asarray(n, np.float64).reshape(-1, 3)
    f0 = facing_of(n)
    f1, q = second_facing(n)
    wb = seam_weight(q, seam)
    v0, g0 = read_facing(bs, name, p, f0, level, filt)
    v1, g1 = read_facing(bs, name, p, f1, level, filt)
    wb = np.where(g1, wb, 0.0)
    wa = np.where(g0, 1.0 - wb, 0.0)
    wb = np.where(g0, wb, np.where(g1, 1.0, 0.0))
    if ch.encoding == "srgb":  # (clipped: Catmull-Rom overshoots)
        v0, v1 = srgb_to_linear(np.clip(v0 / 255.0, 0, 1)), srgb_to_linear(np.clip(v1 / 255.0, 0, 1))
    elif ch.encoding == "linear":
        v0, v1 = np.clip(v0 / 255.0, 0, 1), np.clip(v1 / 255.0, 0, 1)
    elif ch.encoding == "skin":  # FR6: the physical numbers (cubic filters can overshoot below 0)
        v0, v1 = np.maximum(v0, 0.0), np.maximum(v1, 0.0)
    elif ch.encoding == "recipe":  # FR6: stored * scale + offset
        sc, of = np.asarray(ch.scale, np.float64), np.asarray(ch.offset, np.float64)
        v0, v1 = v0 * sc + of, v1 * sc + of
    elif ch.encoding == "physical":  # OpenPBR extras: the physical numbers as stored (height may be negative)
        pass
    elif ch.encoding == "normal-axis":
        v0, v1 = axis_frame(v0, f0), axis_frame(v1, f1)
    else:
        t0, b0 = facing_frame(n, f0)
        t1, b1 = facing_frame(n, f1)
        v0 = v0[:, :1] * t0 + v0[:, 1:2] * b0 + v0[:, 2:3] * n
        v1 = v1[:, :1] * t1 + v1[:, 1:2] * b1 + v1[:, 2:3] * n
    out = wa[:, None] * v0 + wb[:, None] * v1
    if ch.encoding in NORMALS:
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
    out[(wa + wb) == 0] = np.nan
    return out


# -- the stand-in bake (the U1 method on any function of the surface) ------------------------------------------
def surface_samples(bs: BrickSet, per_cell: int = 3, level: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Points on the field's zero surface (local, m x 3) and unit normals (central differences): a per_cell^3 grid
    in every cell whose corners change sign, each point moved onto the surface by two Newton steps."""
    lv = bs.levels[level]
    a = bs.apron(level)
    c = bs.cell_at(level)
    sgn = a < 0
    cell_mixed = np.zeros((len(lv), BRICK, BRICK, BRICK), bool)
    lo = np.ones_like(cell_mixed)
    hi = np.zeros_like(cell_mixed)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                s = sgn[:, dx:dx + BRICK, dy:dy + BRICK, dz:dz + BRICK]
                lo &= s
                hi |= s
    cell_mixed = hi & ~lo
    bi, cx, cy, cz = np.nonzero(cell_mixed)
    k = (np.arange(per_cell) + 0.5) / per_cell
    off = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    base = bs.origin + (lv.coord[bi].astype(np.float64) * BRICK + np.stack([cx, cy, cz], 1)) * c
    p = (base[:, None, :] + off[None] * c).reshape(-1, 3)
    for _ in range(2):
        d = bs.sample(p, level)
        g = bs.gradient(p, level)
        p = p - (d / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
    d = bs.sample(p, level)
    g = bs.gradient(p, level)
    ln = np.linalg.norm(g, axis=1)
    keep = (np.abs(d) < 0.02 * c) & (ln > 1e-9)
    return p[keep], g[keep] / ln[keep, None]


def _dilate(img: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Fill empty texels (t, r, r, c) from filled 4-neighbours, ring by ring; tiles left empty keep their value."""
    img = img.copy()
    filled = filled.copy()
    for _ in range(img.shape[1] * 2):
        if filled.all():
            break
        acc = np.zeros_like(img)
        cnt = np.zeros(filled.shape, np.float64)
        for ax, sh in ((1, 1), (1, -1), (2, 1), (2, -1)):
            v = np.roll(img * filled[..., None], sh, axis=ax)
            m = np.roll(filled, sh, axis=ax).astype(np.float64)
            edge = [slice(None)] * 3
            edge[ax] = 0 if sh == 1 else -1
            v[tuple(edge)] = 0
            m[tuple(edge)] = 0
            acc += v
            cnt += m
        new = ~filled & (cnt > 0)
        img[new] = acc[new] / cnt[new, None]
        filled |= new
    return img


def fit_tiles(keys: np.ndarray, local_uv: np.ndarray, values: np.ndarray, r: int, iters: int = 40,
              lam_rel: float = 0.02, taps: tuple | None = None, ntiles: int | None = None,
              hi: float = 255.0, lo: float = 0.0) -> np.ndarray:
    """Texels (tiles, r*r, c) whose bilinear read best fits ``values`` (m, c) at in-tile coords ``local_uv``
    (m, 2 in [0, 1]) of tile ``keys`` (m,): least squares with a small pull toward the plain texel average,
    by Jacobi-preconditioned conjugate gradients (the U1 bake, ``colour_quality.Tiles.fit``). ``taps`` (tile,
    texel, weight; each (m, K), from :func:`filter_taps`) fits for another read (FR3)."""
    nt = (int(keys.max()) + 1 if len(keys) else 0) if ntiles is None else ntiles
    r2 = r * r
    m = nt * r2
    c = values.shape[1]
    tx, ty = local_uv[:, 0] * r, local_uv[:, 1] * r
    near = keys * r2 + np.clip(np.floor(ty), 0, r - 1).astype(np.int64) * r + np.clip(np.floor(tx), 0, r - 1).astype(np.int64)
    cnt = np.bincount(near, minlength=m).astype(np.float64)
    avg = np.stack([np.bincount(near, values[:, i], minlength=m) for i in range(c)], 1) / np.maximum(cnt, 1)[:, None]
    avg = _dilate(avg.reshape(nt, r, r, c), (cnt > 0).reshape(nt, r, r)).reshape(m, c)
    if taps is None:
        idx, w = bilinear(tx, ty, r)
        idx = idx + (keys * r2)[:, None]
    else:
        idx, w = taps[0] * r2 + taps[1], taps[2]

    def A(x):
        return np.einsum("nk,nkc->nc", w, x[idx])

    def At(y):
        return np.stack([np.bincount(idx.ravel(), (w * y[:, i:i + 1]).ravel(), minlength=m) for i in range(c)], 1)

    diag = np.bincount(idx.ravel(), (w * w).ravel(), minlength=m)
    lam = lam_rel * float(np.median(diag[diag > 0])) if (diag > 0).any() else 1.0
    pre = (1.0 / (diag + lam))[:, None]
    x = avg.copy()
    res = (At(values) + lam * avg) - (At(A(x)) + lam * x)
    z = res * pre
    p = z.copy()
    rz = (res * z).sum(0)
    for _ in range(iters):
        ap = At(A(p)) + lam * p
        alpha = rz / np.maximum((p * ap).sum(0), 1e-30)
        x = x + alpha * p
        res = res - alpha * ap
        z = res * pre
        rz_new = (res * z).sum(0)
        p = z + (rz_new / np.maximum(rz, 1e-30)) * p
        rz = rz_new
    return np.clip(x, lo, hi).reshape(nt, r2, c)


def height_normals(bs: BrickSet, p: np.ndarray, n: np.ndarray, mm_unit: float, eps: float | None = None,
                   level: int = 0) -> np.ndarray:
    """Unit normals at local surface points ``p`` (unit normals ``n``) bent by the height in the store's
    ``openpbr_mask`` tiles (z, mm along the normal): n - grad h, the gradient by central differences along the
    facing frame, ``eps`` (default half a texel) apart. ``mm_unit``: millimetres a scene unit. Bake the result
    into the ``normal`` channel; the height stays in its tiles for export (a displacement map)."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    n = np.asarray(n, np.float64).reshape(-1, 3)
    if eps is None:
        eps = 0.5 * BRICK * bs.cell_at(level) / bs.channels["openpbr_mask"].r
    t, b = facing_frame(n, facing_of(n))

    def h(q):
        v = read(bs, "openpbr_mask", q, n, level=level)[:, 2] / mm_unit
        return np.nan_to_num(v)

    gt = (h(p + eps * t) - h(p - eps * t)) / (2 * eps)
    gb = (h(p + eps * b) - h(p - eps * b)) / (2 * eps)
    out = n - gt[:, None] * t - gb[:, None] * b
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def bake(bs: BrickSet, ch: TileChannel, fn, points: np.ndarray, normals: np.ndarray, overlap: float = 1.0,
         level: int = 0, fit_for: str = "clamped") -> dict:
    """Bake channel ``ch`` (codec raw; FR6 skin: f16 or bc6h) at ``level`` from ``fn(points, normals) -> values`` on
    surface samples (local points and unit normals, e.g. from :func:`surface_samples`). Colour/linear channels:
    values 0..255 as stored; skin: the physical numbers; ``normal``: unit perturbed normals in local space (encoded into each sample's facing frame here). With
    ``overlap`` < 1, a sample whose q (second axis over main) is above it is also baked into its second facing's
    tile. Every channel of a store shares one tile layout: the facing mask grows as channels add tiles.
    ``fit_for``: the read the texels are fitted for (U1 fits ``clamped``; FR3 measures the others)."""
    if ch.codec != "raw" and ch.codec not in FLOAT_CODECS:
        raise ValueError("the stand-in bake writes raw (or FR6 float: f16, bc6h) tiles; BC encoding is the U1 writer's")
    flt = ch.codec in FLOAT_CODECS
    lv = bs.levels[level]
    p = np.asarray(points, np.float64)
    n = np.asarray(normals, np.float64)
    vals = np.asarray(fn(p, n), np.float64)
    f0 = facing_of(n)
    f1, q = second_facing(n)
    extra = q > overlap
    P = np.concatenate([p, p[extra]])
    N = np.concatenate([n, n[extra]])
    F = np.concatenate([f0, f1[extra]])
    V = np.concatenate([vals, vals[extra]])
    if ch.encoding == "normal":
        t, b = facing_frame(N, F)
        V = np.stack([(V * t).sum(1), (V * b).sum(1)], 1)
        V = (np.clip(V, -1, 1) + 1.0) * 127.5
    elif ch.encoding == "normal-axis":
        ax = np.array(AXES)[F // 2]
        rr = np.arange(len(F))
        V = (np.clip(np.stack([V[rr, ax[:, 0]], V[rr, ax[:, 1]]], 1), -1, 1) + 1.0) * 127.5
    elif ch.encoding == "recipe" and not flt:  # physical values -> stored 0..255
        V = np.clip((V.reshape(len(V), -1) - np.asarray(ch.offset)) / np.asarray(ch.scale), 0, 255)
    V = V.reshape(len(V), -1)
    g = (P - bs.origin) / (BRICK * bs.cell_at(level))
    bc = np.floor(g).astype(np.int64)
    rows = lv.find(bc)
    ok = rows >= 0
    rows, F, V, local = rows[ok], F[ok], V[ok], (g - bc)[ok]
    # the store-wide facing mask: the old tiles keep their place (re-laid), new facings are added
    old_mask = lv.facing.astype(np.int64) if lv.facing is not None else np.zeros(len(lv), np.int64)
    mask = old_mask.copy()
    np.bitwise_or.at(mask, rows, 1 << F)
    if lv.facing is None or (mask != old_mask).any():
        old = {k: (decode(bs.channels[k], v, lv.ntiles), bs.channels[k]) for k, v in lv.tiles.items()}
        old_first = lv.tile_first
        lv.facing = mask.astype(np.uint8)
        pop = _POP[mask]
        lv.tile_first = (np.cumsum(pop) - pop).astype(np.uint32)
        lv.__dict__.setdefault("_decoded", {}).clear()
        for k, (tex, och) in old.items():
            new = np.empty((lv.ntiles, och.r * och.r, och.width), np.float32)
            new[:] = np.asarray(och.default, np.float32)[:och.width]
            br, bf = np.nonzero((old_mask[:, None] >> np.arange(DIRS)) & 1)
            src = old_first[br].astype(np.int64) + _POP[old_mask[br] & ((1 << bf) - 1)]
            new[tile_index(bs, br, bf, level)] = tex[src]
            if och.codec in FLOAT_CODECS:  # r32f stays; half floats re-laid losslessly as f16 (bc6h decodes to halves)
                nch = TileChannel(k, "r32f" if och.codec == "r32f" else "f16", och.r, och.encoding, och.default,
                                  och.width, scale=och.scale, offset=och.offset)
                lv.tiles[k] = encode(nch, new)
                bs.channels[k] = nch
                continue
            lv.tiles[k] = np.rint(new).astype(np.uint8)
            bs.channels[k] = TileChannel(k, "raw", och.r, och.encoding, och.default, och.width,  # re-laid decoded
                                         scale=och.scale, offset=och.offset)
    ti = tile_index(bs, rows, F, level)
    a = F // 2
    ua = np.array([u for u, _ in AXES])[a]
    va = np.array([v for _, v in AXES])[a]
    rr = np.arange(len(ti))
    uv = np.stack([local[rr, ua], local[rr, va]], 1)
    tex = np.empty((lv.ntiles, ch.r * ch.r, ch.width), np.float32)
    tex[:] = np.asarray(ch.default, np.float32)[:ch.width]
    hi = np.inf if flt else 255.0
    lo = -np.inf if ch.codec == "r32f" or (ch.encoding == "physical" and ch.codec == "f16") else 0.0
    if fit_for == "clamped":
        uniq, inv = np.unique(ti, return_inverse=True)
        img = fit_tiles(inv, uv, V, ch.r, hi=hi, lo=lo)
        tex[uniq] = img[..., :ch.width]
    else:  # the taps reach neighbour tiles: one system over every tile of the level
        taps = filter_taps(bs, ti, lv.coord[rows].astype(np.int64), F, uv, ch.r, fit_for, level)
        img = fit_tiles(ti, uv, V, ch.r, taps=taps, ntiles=lv.ntiles, hi=hi, lo=lo)
        uniq = np.unique(taps[0])
        tex[uniq] = img[uniq][..., :ch.width]
    lv.tiles[ch.name] = encode(ch, tex) if flt else np.rint(tex).astype(np.uint8)
    bs.channels[ch.name] = ch
    lv.__dict__.setdefault("_decoded", {}).clear()
    return {"samples": int(len(P)), "tiles": int(len(uniq)), "total_tiles": lv.ntiles}
