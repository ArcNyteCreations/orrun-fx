"""Read Orrun FX's compact splat store file (``orrunfx.splats/1`` .npz) into Gaussians.

The app keeps posed splats in 32 bytes each (26 with 16-bit positions): ``orrunfx.core.splatstore``, saved
with ``splatstore.save`` or read out of a frame cache with ``orrunfx.core.cache.read_splats``. This module
decodes that file with numpy alone, so Orrun Render still imports nothing from Orrun FX. The layout is the
contract (docs/NATIVE_CORE.md "Compact splats" in the main repo), per block ("surface", "hair"):

- ``<block>.records`` (n, 20) uint8: rotation uint32 (smallest three: 2 bits which component is largest, then
  the other three as 10 bits each of (c * sqrt 2 + 1) * 511.5), log of the three scales as float16 (an exact
  zero scale is -inf), albedo float16 x 3, material uint16, opacity uint8 (/255), flags uint8 (shell bits 0-1,
  kind bits 2-4; kind 3 = hair).
- positions: ``<block>.positions`` (n, 3) float32, or ``<block>.q`` (n, 3) uint16 steps of the chunk box
  ``<block>.lo`` / ``<block>.hi`` (k, 3) float32, chunk = ``chunk`` rows: lo + q * (hi - lo) / 65535.
- ``<block>.hair`` (n, 5) float16: the hair contract's melanin, redness, roughness, radial roughness, tilt.

Hair rows are decoded but not rendered: hair is strands (FR8, ``orrunrender.strands``), and splats are import and
export only, so ``load_splats`` leaves the hair block out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FORMAT = "orrunfx.splats/1"
RECORD = np.dtype([("rot", "<u4"), ("log_scale", "<f2", (3,)), ("albedo", "<f2", (3,)), ("material", "<u2"),
                   ("opacity", "u1"), ("flags", "u1")])
HAIR_KIND = 3
_OTHERS = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def decode_rotations(bits: np.ndarray) -> np.ndarray:
    """(n,) smallest-three uint32 -> (n, 4) unit wxyz, float64."""
    bits = np.asarray(bits, np.uint32)
    big = (bits >> np.uint32(30)).astype(np.int64)
    c = np.stack([((bits >> np.uint32(s)) & np.uint32(0x3FF)).astype(np.float64) for s in (20, 10, 0)], axis=1)
    c = (c / 511.5 - 1.0) / np.sqrt(2.0)
    q = np.empty((len(bits), 4))
    q[np.arange(len(bits)), big] = np.sqrt(np.maximum(1.0 - (c * c).sum(axis=1), 0.0))
    np.put_along_axis(q, _OTHERS[big], c, axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def decode_block(z, name: str, chunk: int) -> dict | None:
    """One block's splats as float64 arrays (positions, scales, rotations, albedos, opacities, material,
    shell, kind, hair), or None when the file has no such block."""
    key = f"{name}.records"
    if key not in z:
        return None
    rec = np.ascontiguousarray(z[key], np.uint8).reshape(-1, RECORD.itemsize).view(RECORD).reshape(-1)
    if f"{name}.positions" in z:
        pos = np.asarray(z[f"{name}.positions"], np.float64)
    else:
        q = np.asarray(z[f"{name}.q"], np.float64)
        c = np.arange(len(q)) // chunk
        lo, hi = np.asarray(z[f"{name}.lo"], np.float64)[c], np.asarray(z[f"{name}.hi"], np.float64)[c]
        pos = lo + q * (hi - lo) / 65535.0
    with np.errstate(over="ignore"):
        scales = np.exp(rec["log_scale"].astype(np.float64))
    flags = rec["flags"].astype(np.int64)
    return {"positions": pos, "scales": scales, "rotations": decode_rotations(rec["rot"]),
            "albedos": rec["albedo"].astype(np.float64), "opacities": rec["opacity"] / 255.0,
            "material": rec["material"].astype(np.int64), "shell": flags & 0x3, "kind": flags >> 2 & 0x7,
            "hair": np.asarray(z[f"{name}.hair"], np.float64) if f"{name}.hair" in z else None}


def load_splats(path: str | Path, object_name: str = "splats", materials: bool = False):
    """Gaussians from a compact splat store file's surface splats (hair rows, kind 3, are left out: hair renders
    as strands); ``shell`` comes through as is. ``materials``: keep each splat's material index (it must index the Scene's
    materials); off, every splat uses the R1 surface (-1)."""
    from .scene import Gaussians

    with np.load(path, allow_pickle=False) as z:
        if "format" not in z.files or str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a compact splat store (format {FORMAT})")
        chunk = int(np.asarray(z["chunk"]).ravel()[0])
        b = decode_block(z, "surface", chunk)
    if b is None or not (keep := b["kind"] != HAIR_KIND).any():
        raise ValueError(f"{path}: no surface splats (hair splats are not rendered: hair renders as strands, "
                         "from the hair tool's USD curves, strands.read_hair_usda)")
    cat = {k: v[keep] for k, v in b.items() if k != "hair"}
    n = len(cat["positions"])
    return Gaussians(cat["positions"], cat["scales"], cat["rotations"], cat["opacities"], cat["albedos"],
                     object_names=[object_name], shell=cat["shell"],
                     material=cat["material"] if materials else np.full(n, -1))
