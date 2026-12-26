# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU block compression for the brick store's surface tiles (docs/UNIFIED_FIELD.md "U1: the brick store").

Real, bit-exact encoders and decoders, so a store's tile files can be uploaded to a GPU texture as they are:

* ``bc7_encode`` / ``bc7_decode``: BC7 mode 6 (16 bytes per 4x4 block: one RGB(A) colour line with 7-bit endpoints
  plus a p-bit each, 4-bit indices). It is the encoder the colour quality study measured (``colour_quality.bc7``)
  with its output packed into bits: a full BC7 encoder that also tries the multi-line modes can only do better.
  Alpha is written opaque.
* ``bc6h_encode`` / ``bc6h_decode`` (module ``bc6h``): BC6H_UF16, all 14 modes, for the FR6 biophysical skin tiles
  (physical values as half floats); ``f16_*`` stores the same texels uncompressed (96 bytes a block).
* ``bc4_encode`` / ``bc4_decode``: BC4 (8 bytes per 4x4 block of one channel: two 8-bit ends, 3-bit indices).
  ``bc5_*`` is two BC4 blocks (16 bytes), for tangent-space normals (x, y; z is rebuilt).

Blocks are (n, 16, c) float arrays in 0..255, texels row-major within the block. Encoded blocks are (n, 8) or
(n, 16) uint8. Decoders follow the D3D11 / Khronos Data Format rules (BC7 integer interpolation, BC4 ends + 6 or 8
steps), so ``decode(encode(x))`` is what the GPU reads.
"""

from __future__ import annotations

import numpy as np

from ..core import native
from .bc6h import bc6h_decode, bc6h_encode


# -- BC7 mode 6 -----------------------------------------------------------------------------------------------------
def bc7_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16, 3) RGB blocks (0..255) to (n, 16) uint8 BC7 mode 6 blocks (alpha opaque)."""
    blocks = np.asarray(blocks, np.float32)
    return native.core("bc7_encode").bc7_encode(np.ascontiguousarray(blocks.reshape(len(blocks), 16, 3)))


def bc7_decode(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC7 mode 6 blocks to (n, 16, 3) float32 RGB. Other modes are not written by Orrastra."""
    return native.core("bc7_decode").bc7_decode(np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 16)))


# -- BC4 / BC5 ------------------------------------------------------------------------------------------------------
def bc4_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16) single-channel blocks (0..255) to (n, 8) uint8 BC4 blocks."""
    b = np.asarray(blocks, np.float32).reshape(len(blocks), 16)
    return native.core("bc4_encode").bc4_encode(np.ascontiguousarray(b))


def bc4_decode(data: np.ndarray) -> np.ndarray:
    """(n, 8) uint8 BC4 blocks to (n, 16) float32 values."""
    return native.core("bc4_decode").bc4_decode(np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 8)))


def bc5_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16, 2+) blocks to (n, 16) uint8 BC5 (the first two channels; a third is dropped)."""
    b = np.asarray(blocks, np.float32)
    return np.concatenate([bc4_encode(b[..., 0]), bc4_encode(b[..., 1])], 1)


def bc5_decode(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC5 blocks to (n, 16, 2) float32."""
    data = np.asarray(data, np.uint8)
    return np.stack([bc4_decode(data[:, :8]), bc4_decode(data[:, 8:])], -1)


def normal_z(xy: np.ndarray) -> np.ndarray:
    """A tangent-space normal map's third channel (0..255) rebuilt from its first two, as a BC5 reader does."""
    v = xy.astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.clip(1 - (v * v).sum(-1), 0, 1))
    return (z + 1) * 127.5


def f16_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16, 3) floats -> (n, 96) uint8: 16 texels x 3 little-endian half floats (the BC6H gate's reference)."""
    return np.ascontiguousarray(np.asarray(blocks, np.float32).reshape(-1, 16, 3).astype("<f2")).view(np.uint8).reshape(
        -1, 96)


def f16_decode(data: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 96)).view("<f2").reshape(-1, 16, 3).astype(
        np.float32)


def r32f_encode(blocks: np.ndarray) -> np.ndarray:
    """(n, 16, c) floats -> (n, 64) uint8: the first value of 16 texels as little-endian float32 (the C2 ridge phase,
    a continuous phase in cycles that 8 bits can't hold)."""
    b = np.asarray(blocks, np.float32).reshape(len(blocks), 16, -1)[..., 0]
    return np.ascontiguousarray(b.astype("<f4")).view(np.uint8).reshape(-1, 64)


def r32f_decode(data: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 64)).view("<f4").reshape(-1, 16, 1).astype(
        np.float32)


# codec name -> (bytes per 4x4 block, channels it keeps, encode, decode). bc6h, f16 and r32f hold physical values (FR6
# skin tiles, the C2 ridge phase), not 0..255.
CODECS = {
    "bc6h": (16, 3, bc6h_encode, bc6h_decode),
    "f16": (96, 3, f16_encode, f16_decode),
    "bc7": (16, 3, bc7_encode, bc7_decode),
    "bc5": (16, 2, bc5_encode, bc5_decode),
    "bc4": (8, 1, lambda b: bc4_encode(b[..., 0]), lambda d: bc4_decode(d)[..., None]),
    "r32f": (64, 1, r32f_encode, r32f_decode),
}
FLOAT_CODECS = ("bc6h", "f16", "r32f")
