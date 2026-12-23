"""Render passes for compositing in Blender (and Nuke): the multilayer OpenEXR Cycles writes.

``orrunrender.slang.aov.render_layers(scene, spp)`` renders the beauty image together with its passes and returns
them under Blender's pass names; ``write_blender_exr`` saves them as one multilayer OpenEXR (scene-linear Rec.709
or ACEScg, chromaticities tagged) that Blender's compositor opens as a Render Layer: every pass is a
socket of the Image node and the Cryptomatte node picks mattes from it.

Passes (all averaged over the pixel's samples, like Cycles):

- ``Combined`` RGBA (A = 1, or the share of samples that hit something with ``transparent=True``,
  which also leaves the sky out, like Blender's transparent film).
- Light: ``DiffDir``, ``DiffInd``, ``DiffCol``, ``GlossDir``, ``GlossInd``, ``GlossCol``, ``TransDir``,
  ``TransInd``, ``TransCol``, ``VolumeDir``, ``VolumeInd`` (FR6: light whose path scattered first in a
  volume; no colour pass, as Cycles), ``Emit``, ``Env``. Light on the first surface is split by that surface's
  closures as Cycles does (direct light by each closure's share, later bounces by the shares of the
  sampled direction) and divided by the matching colour pass, so
  ``sum(Col * (Dir + Ind)) + VolumeDir + VolumeInd + Emit + Env = Combined``. Colours are Cycles' closure weight x albedo:
  diffuse = Lambert, sheen and subsurface (subsurface light is diffuse, as in Blender 4 and later);
  glossy = coat, metal, specular, glass reflection and hair (Principled Hair is glossy in Cycles);
  transmission = glass refraction.
- Light groups: ``Combined_<group>`` per ``Material.lightgroup`` / ``Scene.environment_lightgroup``.
- Data: ``Depth`` (Z, distance along the view axis; 1e10 for the sky, as Blender), ``Normal`` (world
  space), ``Position`` (world space), ``AO`` (share of a cosine hemisphere free within ``ao_distance``),
  ``Vector`` (Cycles' layout: XY = motion to the previous frame, ZW = from the next frame, raster pixels
  with y up; zero without ``Scene.camera_prev`` / ``camera_next``). FR4: field instances with
  ``FieldInstance.matrix_prev`` / ``matrix_next`` add their own motion (each sample's hit point is carried by its
  instance's transform to the other frame, then projected by that frame's camera).
- ``CryptoObject``, ``CryptoMaterial``, ``CryptoAsset``: Cryptomatte 1.2 (MurmurHash3_32 ids, three
  ranks layers of two ids each, manifests in the header). Mesh objects are named by ``Mesh.name``,
  splats by ``Gaussians.object_names``; an asset is a name's part before the first "/".

Blender cannot read deep EXR, so there is no deep output.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field

import numpy as np

from . import spectral as sp


from .scene import Camera, Scene

CRYPTO_RANKS = 6  # three layers (00, 01, 02) of two id/coverage pairs, Blender's default depth
SKY_DEPTH = 1.0e10


# ----------------------------------------------------------------------------------- Cryptomatte

def murmur3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3, x86 32-bit (the hash Cryptomatte names)."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & 0xFFFFFFFF
    n = len(data) // 4
    for i in range(n):
        k = struct.unpack_from("<I", data, 4 * i)[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[4 * n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def crypto_hash(name: str) -> int:
    """A name's Cryptomatte id: MurmurHash3_32 with the float exponent kept away from 0 and 255 (the
    spec's rule, so the id read as a float32 is never denormal, inf or NaN)."""
    h = murmur3_32(name.encode("utf-8"))
    exp = (h >> 23) & 0xFF
    if exp in (0, 255):
        h ^= 1 << 23
    return h


def crypto_key(layer: str) -> str:
    """Header key of a Cryptomatte layer: the first 7 hex digits of its name's hash (as Blender)."""
    return f"{murmur3_32(layer.encode('utf-8')):08x}"[:7]


class _CryptoAccum:
    """Per-pixel coverage of each id, accumulated over sample chunks as sparse (pixel, id) counts."""

    def __init__(self, npix: int):
        self.npix = npix
        self.keys = np.zeros(0, dtype=np.int64)
        self.counts = np.zeros(0, dtype=np.int64)

    def add(self, ids: np.ndarray) -> None:  # ids: (samples, npix) int, -1 = nothing
        pix = np.broadcast_to(np.arange(self.npix, dtype=np.int64), ids.shape)
        ok = ids >= 0
        k = pix[ok] * (1 << 32) + ids[ok].astype(np.int64)
        keys = np.concatenate([self.keys, k])
        counts = np.concatenate([self.counts, np.ones(len(k), dtype=np.int64)])
        self.keys, inv = np.unique(keys, return_inverse=True)
        self.counts = np.bincount(inv, weights=counts).astype(np.int64)

    def ranks(self, samples: int, id_floats: np.ndarray, ranks: int = CRYPTO_RANKS) -> np.ndarray:
        """(npix, ranks, 2) float32: per pixel the ``ranks`` largest ids (as float32 bit patterns) and
        their coverage, largest first."""
        out = np.zeros((self.npix, ranks, 2), dtype=np.float32)
        if not len(self.keys):
            return out
        pix = self.keys >> 32
        ids = self.keys & 0xFFFFFFFF
        order = np.lexsort((-self.counts, pix))
        pix, ids, cnt = pix[order], ids[order], self.counts[order]
        first = np.searchsorted(pix, pix, side="left")
        rank = np.arange(len(pix)) - first
        keep = rank < ranks
        out[pix[keep], rank[keep], 0] = id_floats[ids[keep]]
        out[pix[keep], rank[keep], 1] = cnt[keep] / max(samples, 1)
        return out


# ----------------------------------------------------------------------------------- layers

@dataclass
class Layers:
    """Passes by Blender name: each an (h, w, c) float32 array with its channel letters."""
    width: int
    height: int
    space: str
    passes: dict[str, tuple[np.ndarray, str]] = field(default_factory=dict)
    crypto: dict[str, tuple[np.ndarray, dict[str, str]]] = field(default_factory=dict)  # layer -> ranks, manifest

    def __getitem__(self, name: str) -> np.ndarray:
        return self.passes[name][0]


def _raster(cam: Camera, p: np.ndarray, width: int, height: int) -> np.ndarray:
    """World points (..., 3) to raster pixels (x right, y up from the bottom edge), as Cycles."""
    if cam.extra() is not None:
        from .lens import project

        return project(cam, np.asarray(p).reshape(-1, 3))[0].reshape(*np.shape(p)[:-1], 2)
    pos, right, up, fwd = cam.basis()
    tan_half = math.tan(math.radians(cam.fov_deg) / 2)
    aspect = height / width
    q = p - pos
    z = np.maximum(q @ fwd, 1e-9)
    sx = (q @ right) / (z * tan_half)
    sy = (q @ up) / (z * tan_half * aspect)
    return np.stack([(sx + 1) * 0.5 * width, (sy + 1) * 0.5 * height], axis=-1)


def field_motion(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Per field instance, world now -> world at the previous and at the next frame (4x4 each; identity where the
    instance has no ``matrix_prev`` / ``matrix_next``). At least one row, as the kernel needs an array."""
    def m4(a):
        m = np.eye(4)
        m[:3, :] = np.asarray(a, np.float64)[:3]
        return m

    prev, nxt = [], []
    for f in scene.fields:
        inv = np.linalg.inv(m4(f.matrix))
        prev.append(np.eye(4) if f.matrix_prev is None else m4(f.matrix_prev) @ inv)
        nxt.append(np.eye(4) if f.matrix_next is None else m4(f.matrix_next) @ inv)
    if not prev:
        prev, nxt = [np.eye(4)], [np.eye(4)]
    return np.array(prev), np.array(nxt)


def _object_names(scene: Scene) -> list[str]:
    names = [m.name for m in scene.meshes] + [f.name for f in scene.fields]
    if scene.gaussians is not None and len(scene.gaussians):
        names += list(scene.gaussians.object_names)
    return names + [st.name for st in scene.strands]


def _assemble(scene: Scene, spp: int, space: str, transparent: bool, combined, light: dict, groups: dict, w: int,
              h: int, get, crypto_obj: "_CryptoAccum", crypto_mat: "_CryptoAccum") -> Layers:
    """Layers from a render's beauty, light passes and light groups plus its first-hit accumulators (``get(name,
    channels)`` -> (h, w, channels) float64 sums) and Cryptomatte counts. Used by the Slang renderer (``slang/aov.py``)."""
    npix = w * h
    hits = get("hits")
    cov = hits / spp
    inv = np.where(hits > 0, 1.0 / np.maximum(hits, 1), 0.0)
    depth = np.where(hits > 0, get("depth") * inv, SKY_DEPTH)
    normal = get("normal", 3) * inv
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    position = get("position", 3) * inv
    cols = {}
    for key, k in (("diff", "albedo"), ("gloss", "gloss"), ("trans", "trans")):
        cc = get(k, 3) / spp  # Cycles: colour passes are means over all samples (sky = 0)
        if space != "srgb":
            cc = sp.xyz_to((cc @ sp.SRGB_TO_XYZ.T), space).astype(np.float64)
        cols[key] = cc
    ao_pass = np.where(hits > 0, get("ao") * inv, 1.0)

    # Cycles divides light passes by their colour pass; where a pixel has light but no colour (a sample
    # mismatch at a splat edge), the colour is taken as 1 so the passes still add up exactly
    split = {}
    for key in ("diff", "gloss", "trans"):
        ldir, lind = light[f"{key}_direct"], light[f"{key}_indirect"]
        col = np.where((cols[key] <= 1e-8) & (np.abs(ldir + lind) > 0), 1.0, cols[key])
        split[key] = (np.divide(ldir, col, out=np.zeros_like(col), where=col > 1e-8),
                      np.divide(lind, col, out=np.zeros_like(col), where=col > 1e-8), col)

    if transparent:
        combined = combined - light["env"]
        alpha = np.minimum(cov + get("vol_a") / spp, 1.0)  # surfaces are opaque; smoke over the sky by its opacity
    else:
        alpha = np.ones_like(cov)
    vector = np.zeros((h, w, 4))
    moving = [f for f in scene.fields if f.matrix_prev is not None or f.matrix_next is not None
              or getattr(f.shell, "prev", None) is not None or getattr(f.shell, "next", None) is not None]
    if scene.camera_prev is not None or scene.camera_next is not None or moving:
        # FR4: camera motion and the motion of field instances (FieldInstance.matrix_prev / matrix_next)
        centre = _raster(scene.camera, position, w, h)
        if scene.camera_prev is not None or any(f.matrix_prev is not None or getattr(f.shell, "prev", None) is not None
                                                for f in moving):
            vector[..., 0:2] = _raster(scene.camera_prev or scene.camera, get("pos_prev", 3) * inv, w, h) - centre
        if scene.camera_next is not None or any(f.matrix_next is not None or getattr(f.shell, "next", None) is not None
                                                for f in moving):
            vector[..., 2:4] = centre - _raster(scene.camera_next or scene.camera, get("pos_next", 3) * inv, w, h)
        vector *= (hits > 0)

    f = np.float32
    out = Layers(w, h, space)
    out.passes = {
        "Combined": (np.concatenate([combined, alpha], axis=-1).astype(f), "RGBA"),
        "Depth": (depth.astype(f), "Z"),
        "Normal": (normal.astype(f), "XYZ"),
        "Position": (position.astype(f), "XYZ"),
        "Vector": (vector.astype(f), "XYZW"),
        "AO": (np.repeat(ao_pass, 3, axis=-1).astype(f), "RGB"),
        "DiffDir": (split["diff"][0].astype(f), "RGB"),
        "DiffInd": (split["diff"][1].astype(f), "RGB"),
        "DiffCol": (split["diff"][2].astype(f), "RGB"),
        "GlossDir": (split["gloss"][0].astype(f), "RGB"),
        "GlossInd": (split["gloss"][1].astype(f), "RGB"),
        "GlossCol": (split["gloss"][2].astype(f), "RGB"),
        "TransDir": (split["trans"][0].astype(f), "RGB"),
        "TransInd": (split["trans"][1].astype(f), "RGB"),
        "TransCol": (split["trans"][2].astype(f), "RGB"),
        "VolumeDir": (light["volume_direct"].astype(f), "RGB"),
        "VolumeInd": (light["volume_indirect"].astype(f), "RGB"),
        "Emit": (light["emit"].astype(f), "RGB"),
        "Env": (light["env"].astype(f), "RGB"),
    }
    for gname, img in groups.items():
        out.passes[f"Combined_{gname}"] = (img.astype(f), "RGB")
    out.passes["SplatCoverage"] = ((get("splat") / spp).astype(f), "X")

    # Cryptomatte
    objects = _object_names(scene)
    materials = [scene.material_name(i) for i in range(len(scene.materials))] + ["splat", "hair"]
    assets = [nm.split("/", 1)[0] for nm in objects]
    asset_names = sorted(set(assets))

    def to_float(hashes: list[int]) -> np.ndarray:
        return np.array(hashes, dtype=np.uint32).view(np.float32) if hashes else np.zeros(1, dtype=np.float32)

    obj_hash = [crypto_hash(nm) for nm in objects]
    mat_hash = [crypto_hash(nm) for nm in materials]
    out.crypto["CryptoObject"] = (crypto_obj.ranks(spp, to_float(obj_hash)).reshape(h, w, -1, 2),
                                  {nm: f"{hh:08x}" for nm, hh in zip(objects, obj_hash)})
    out.crypto["CryptoMaterial"] = (crypto_mat.ranks(spp, to_float(mat_hash)).reshape(h, w, -1, 2),
                                    {nm: f"{hh:08x}" for nm, hh in zip(materials, mat_hash)})
    # assets: object coverage summed by asset
    asset_accum = _CryptoAccum(npix)
    a_index = np.array([asset_names.index(a) for a in assets], dtype=np.int64) if assets else np.zeros(0, np.int64)
    if len(crypto_obj.keys):
        pix = crypto_obj.keys >> 32
        oid = crypto_obj.keys & 0xFFFFFFFF
        keys = pix * (1 << 32) + a_index[oid]
        asset_accum.keys, inv = np.unique(keys, return_inverse=True)
        asset_accum.counts = np.bincount(inv, weights=crypto_obj.counts).astype(np.int64)
    asset_hash = [crypto_hash(nm) for nm in asset_names]
    out.crypto["CryptoAsset"] = (asset_accum.ranks(spp, to_float(asset_hash)).reshape(h, w, -1, 2),
                                 {nm: f"{hh:08x}" for nm, hh in zip(asset_names, asset_hash)})
    return out


def write_blender_exr(path, layers: Layers, view_layer: str = "ViewLayer") -> None:
    """One multilayer OpenEXR (ZIP, float32) with channels ``<view_layer>.<pass>.<channel>``, as Blender
    writes them, plus Cryptomatte layers and manifests."""
    from .exr import write_multilayer  # noqa: PLC0415

    chans: dict[str, np.ndarray] = {}
    for name, (img, letters) in layers.passes.items():
        for i, c in enumerate(letters):
            chans[f"{view_layer}.{name}.{c}"] = img[..., i]
    # the colour space by the Color Interop Forum's id (OpenEXR 3.3 colorInteropID; OCIO 2.5 configs name it too)
    header: dict[str, str] = {"colorInteropID": {"srgb": "lin_rec709_scene", "acescg": "lin_ap1_scene"}
                              .get(layers.space, "")}
    if not header["colorInteropID"]:
        del header["colorInteropID"]
    for layer, (ranks, manifest) in layers.crypto.items():
        full = f"{view_layer}.{layer}"
        for j in range(ranks.shape[2] // 2):
            for k, c in enumerate("RGBA"):
                rank, part = 2 * j + k // 2, k % 2
                chans[f"{full}{j:02d}.{c}"] = ranks[:, :, rank, part]
        key = crypto_key(full)
        header[f"cryptomatte/{key}/name"] = full
        header[f"cryptomatte/{key}/hash"] = "MurmurHash3_32"
        header[f"cryptomatte/{key}/conversion"] = "uint32_to_float32"
        header[f"cryptomatte/{key}/manifest"] = json.dumps(manifest, separators=(",", ":"))
    write_multilayer(path, chans, layers.space, header)
