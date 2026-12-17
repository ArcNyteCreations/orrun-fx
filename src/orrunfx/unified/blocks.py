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
from .colour_quality import _dot3, _line, _ls_ends, _q7p, _seq

_BC7_W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int32)


# -- bits -----------------------------------------------------------------------------------------------------------
def _put(bits: np.ndarray, start: int, width: int, value: np.ndarray) -> None:
    """Write ``width``-bit unsigned ``value`` (n,) at bit ``start`` (LSB first) of ``bits`` (n, total)."""
    v = value.astype(np.int64)
    for i in range(width):
        bits[:, start + i] = (v >> i) & 1


def _get(bits: np.ndarray, start: int, width: int) -> np.ndarray:
    out = np.zeros(len(bits), np.int64)
    for i in range(width):
        out |= bits[:, start + i].astype(np.int64) << i
    return out


def _pack(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")


def _unpack(data: np.ndarray, nbits: int) -> np.ndarray:
    return np.unpackbits(np.asarray(data, np.uint8).reshape(len(data), -1), axis=1, bitorder="little")[:, :nbits]


# -- BC7 mode 6 -----------------------------------------------------------------------------------------------------
def _bc7_palette(e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """(n, 16, 3) palette for 8-bit ends (n, 3): ((64 - w) e0 + w e1 + 32) >> 6."""
    w = _BC7_W4[None, :, None]
    return ((64 - w) * e0[:, None, :].astype(np.int32) + w * e1[:, None, :].astype(np.int32) + 32) >> 6


def _bc7_fit(b: np.ndarray):
    """Ends (8-bit, n x 3, each 7 bits + p-bit) and 4-bit indices (n, 16) for blocks (n, 16, 3)."""
    n = len(b)
    best_err = np.full(n, np.inf, np.float32)
    best_e0 = np.zeros((n, 3), np.int32)
    best_e1 = np.zeros((n, 3), np.int32)
    best_k = np.zeros((n, 16), np.int64)
    e0, e1 = _line(b)
    for _ in range(3):
        q0, q1 = _q7p(e0).astype(np.int32), _q7p(e1).astype(np.int32)
        pal = _bc7_palette(q0, q1).astype(np.float32)
        dif = b[:, :, None, :] - pal[:, None, :, :]
        k = _dot3(dif, dif).argmin(2)
        dec = np.take_along_axis(pal, k[..., None], 1)
        err = _seq(_dot3(dec - b, dec - b), 1)
        m = err < best_err
        best_err[m], best_e0[m], best_e1[m], best_k[m] = err[m], q0[m], q1[m], k[m]
        e0, e1 = _ls_ends(b, (_BC7_W4 / 64.0).astype(np.float32)[k])
    return best_e0, best_e1, best_k


def bc7_encode(blocks: np.ndarray, chunk: int = 100_000, use_native: bool | None = None) -> np.ndarray:
    """(n, 16, 3) RGB blocks (0..255) to (n, 16) uint8 BC7 mode 6 blocks (alpha opaque). The compiled core's
    ``bc7_encode`` gives the same bits."""
    blocks = np.asarray(blocks, np.float32)
    if native.wants("bc7_encode", use_native):
        core = native._core
        assert core is not None
        return core.bc7_encode(np.ascontiguousarray(blocks.reshape(len(blocks), 16, 3)))
    out = np.zeros((len(blocks), 16), np.uint8)
    for s in range(0, len(blocks), chunk):
        b = blocks[s:s + chunk]
        e0, e1, k = _bc7_fit(b)
        flip = k[:, 0] >= 8  # the anchor texel's index has an implied 0 top bit
        e0[flip], e1[flip] = e1[flip].copy(), e0[flip].copy()
        k[flip] = 15 - k[flip]
        a0 = np.full((len(b), 1), 255, np.int32)
        a0 = a0 - (1 - (e0[:, :1] & 1))  # alpha shares each end's p-bit: 255 (p = 1) or 254 (p = 0)
        a1 = np.full((len(b), 1), 255, np.int32) - (1 - (e1[:, :1] & 1))
        c0, c1 = np.concatenate([e0, a0], 1), np.concatenate([e1, a1], 1)
        bits = np.zeros((len(b), 128), np.uint8)
        bits[:, 6] = 1  # mode 6
        pos = 7
        for ch in range(4):
            _put(bits, pos, 7, c0[:, ch] >> 1)
            _put(bits, pos + 7, 7, c1[:, ch] >> 1)
            pos += 14
        _put(bits, 63, 1, e0[:, 0] & 1)
        _put(bits, 64, 1, e1[:, 0] & 1)
        _put(bits, 65, 3, k[:, 0])
        for t in range(1, 16):
            _put(bits, 68 + 4 * (t - 1), 4, k[:, t])
        out[s:s + chunk] = _pack(bits)
    return out


def bc7_decode(data: np.ndarray, use_native: bool | None = None) -> np.ndarray:
    """(n, 16) uint8 BC7 mode 6 blocks to (n, 16, 3) float32 RGB. Other modes are not written by Orrun FX."""
    if native.wants("bc7_decode", use_native):
        core = native._core
        assert core is not None
        return core.bc7_decode(np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 16)))
    bits = _unpack(data, 128)
    if len(bits) and not ((bits[:, :6] == 0).all() and (bits[:, 6] == 1).all()):
        raise ValueError("not a BC7 mode 6 block")
    p0, p1 = _get(bits, 63, 1), _get(bits, 64, 1)
    e0 = np.stack([(_get(bits, 7 + 14 * ch, 7) << 1) | p0 for ch in range(3)], 1).astype(np.int32)
    e1 = np.stack([(_get(bits, 14 + 14 * ch, 7) << 1) | p1 for ch in range(3)], 1).astype(np.int32)
    k = np.stack([_get(bits, 65, 3)] + [_get(bits, 68 + 4 * (t - 1), 4) for t in range(1, 16)], 1)
    pal = _bc7_palette(e0, e1)
    return np.take_along_axis(pal, k[..., None], 1).astype(np.float32)


# -- BC4 / BC5 ------------------------------------------------------------------------------------------------------
def _bc4_palette(e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """(n, 8) values for ends (n,): 8 steps when e0 > e1, else 6 steps plus 0 and 255."""
    e0f, e1f = e0.astype(np.float32)[:, None], e1.astype(np.float32)[:, None]
    i = np.arange(8, dtype=np.float32)[None]
    eight = np.where(i == 0, e0f, np.where(i == 1, e1f, ((8 - i) * e0f + (i - 1) * e1f) / 7))
    six = np.where(i == 0, e0f, np.where(i == 1, e1f, ((6 - i) * e0f + (i - 1) * e1f) / 5))
    six = np.where(i == 6, 0.0, np.where(i == 7, 255.0, six))
    return np.where((e0 > e1)[:, None], eight, six).astype(np.float32)


_BC4_T = np.array([0, 1, 1 / 7, 2 / 7, 3 / 7, 4 / 7, 5 / 7, 6 / 7], np.float32)  # weight of e1 per index (8 steps)


def bc4_encode(blocks: np.ndarray, use_native: bool | None = None) -> np.ndarray:
    """(n, 16) single-channel blocks (0..255) to (n, 8) uint8 BC4 blocks. Sums run one texel after another
    (``_seq``), so the compiled core's ``bc4_encode`` gives the same bits."""
    b = np.asarray(blocks, np.float32).reshape(len(blocks), 16)
    if native.wants("bc4_encode", use_native):
        core = native._core
        assert core is not None
        return core.bc4_encode(np.ascontiguousarray(b))
    n = len(b)
    hi, lo = b.max(1), b.min(1)
    best_err = np.full(n, np.inf, np.float32)
    best_e0, best_e1 = np.zeros(n, np.int32), np.zeros(n, np.int32)
    best_k = np.zeros((n, 16), np.int64)
    for _ in range(3):
        qa = np.clip(np.round(hi), 0, 255).astype(np.int32)
        qb = np.clip(np.round(lo), 0, 255).astype(np.int32)
        e0, e1 = np.maximum(qa, qb), np.minimum(qa, qb)  # a refit can swap the ends: keep e0 > e1 (8 steps)
        same = e0 == e1
        e0 = np.where(same & (e0 < 255), e0 + 1, e0)
        e1 = np.where(same & (e1 == 255), 254, e1)
        pal = _bc4_palette(e0, e1)
        k = np.abs(b[:, :, None] - pal[:, None, :]).argmin(2)
        err = _seq((np.take_along_axis(pal, k, 1) - b) ** 2, 1)
        m = err < best_err
        best_err[m], best_e0[m], best_e1[m], best_k[m] = err[m], e0[m], e1[m], k[m]
        t = _BC4_T[k]  # refit the ends to the chosen steps (least squares)
        a = 1 - t
        m00, m01, m11 = _seq(a * a, 1), _seq(a * t, 1), _seq(t * t, 1)
        r0, r1 = _seq(a * b, 1), _seq(t * b, 1)
        det = m00 * m11 - m01 * m01
        ok = np.abs(det) > np.float32(1e-6)
        det = np.where(ok, det, np.float32(1.0))
        hi = np.where(ok, (m11 * r0 - m01 * r1) / det, hi)
        lo = np.where(ok, (m00 * r1 - m01 * r0) / det, lo)
    bits = np.zeros((n, 64), np.uint8)
    _put(bits, 0, 8, best_e0)
    _put(bits, 8, 8, best_e1)
    for t in range(16):
        _put(bits, 16 + 3 * t, 3, best_k[:, t])
    return _pack(bits)


def bc4_decode(data: np.ndarray, use_native: bool | None = None) -> np.ndarray:
    """(n, 8) uint8 BC4 blocks to (n, 16) float32 values."""
    if native.wants("bc4_decode", use_native):
        core = native._core
        assert core is not None
        return core.bc4_decode(np.ascontiguousarray(np.asarray(data, np.uint8).reshape(-1, 8)))
    bits = _unpack(data, 64)
    e0, e1 = _get(bits, 0, 8), _get(bits, 8, 8)
    k = np.stack([_get(bits, 16 + 3 * t, 3) for t in range(16)], 1)
    return np.take_along_axis(_bc4_palette(e0, e1), k, 1)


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
