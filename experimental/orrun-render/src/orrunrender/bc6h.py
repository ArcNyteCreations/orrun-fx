# SPDX-License-Identifier: GPL-3.0-or-later
"""BC6H (unsigned half floats, BC6H_UF16): encoder and bit-exact decoder, numpy only.

FR6 / C1 store the six biophysical skin values as two three-channel surface tiles (``skin_epi`` = melanin,
eumelanin share, epidermis mm; ``skin_derm`` = blood, oxygenation, scatter multiplier). BC6H keeps them as the
physical numbers in half floats at 1 byte a texel, with no scale or offset: a 4x4 block is 16 bytes.

- **Decoder**: all 14 modes, following the D3D11 / Khronos Data Format rules (endpoint unquantisation to 16 bits,
  6-bit weight interpolation, the 31/64 finish to half bits). Reserved modes decode to 0, as the spec asks. The bit
  layouts, the 32 two-region shapes and their anchor texels are the spec's tables (written out in the same order as
  DirectXTex's ``BC6HBC7.cpp``, from which they were transcribed).
- **Encoder**: every mode is tried. One region (modes 11-14) for all blocks, two regions (modes 1-10, 32 shapes)
  for blocks the one-region fit leaves above ``two_region_above`` (squared error in the interpolation domain). Each
  candidate fits a line per region (principal axis, then two least-squares rounds on the chosen weights), quantises
  the ends for the mode, checks the deltas fit, and keeps the lowest error. Errors are measured in the decoder's
  own interpolation domain (half bits x 64/31), which is close to relative error, so a blood fraction of 0.002 is
  kept as carefully as a scatter multiplier of 1.

Texels are ``(n, 16, 3)`` floats (row-major within the block); encoded blocks are ``(n, 16)`` uint8.
"""

from __future__ import annotations

import numpy as np

# mode value (first 2 or 5 bits) -> (regions, transformed, endpoint bits, delta bits r g b), modes 1..14 in order
MODES = (
    (0x00, 2, True, 10, (5, 5, 5)), (0x01, 2, True, 7, (6, 6, 6)), (0x02, 2, True, 11, (5, 4, 4)),
    (0x06, 2, True, 11, (4, 5, 4)), (0x0A, 2, True, 11, (4, 4, 5)), (0x0E, 2, True, 9, (5, 5, 5)),
    (0x12, 2, True, 8, (6, 5, 5)), (0x16, 2, True, 8, (5, 6, 5)), (0x1A, 2, True, 8, (5, 5, 6)),
    (0x1E, 2, False, 6, (6, 6, 6)), (0x03, 1, False, 10, (10, 10, 10)), (0x07, 1, True, 11, (9, 9, 9)),
    (0x0B, 1, True, 12, (8, 8, 8)), (0x0F, 1, True, 16, (4, 4, 4)),
)
# header bit layouts: field + bit (or a run of bits a-b, either direction), LSB first from bit 0.
# r/g/b + w, x = region 0 ends A, B; y, z = region 1 ends A, B; d = shape; m = mode
_LAYOUT = (
    "m0-1 gy4 by4 bz4 rw0-9 gw0-9 bw0-9 rx0-4 gz4 gy0-3 gx0-4 bz0 gz0-3 bx0-4 bz1 by0-3 ry0-4 bz2 rz0-4 bz3 d0-4",
    "m0-1 gy5 gz4-5 rw0-6 bz0-1 by4 gw0-6 by5 bz2 gy4 bw0-6 bz3 bz5-4 rx0-5 gy0-3 gx0-5 gz0-3 bx0-5 by0-3 ry0-5 "
    "rz0-5 d0-4",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-4 rw10 gy0-3 gx0-3 gw10 bz0 gz0-3 bx0-3 bw10 bz1 by0-3 ry0-4 bz2 rz0-4 bz3 d0-4",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-3 rw10 gz4 gy0-3 gx0-4 gw10 gz0-3 bx0-3 bw10 bz1 by0-3 ry0-3 bz0 bz2 rz0-3 gy4 bz3 "
    "d0-4",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-3 rw10 by4 gy0-3 gx0-3 gw10 bz0 gz0-3 bx0-4 bw10 by0-3 ry0-3 bz1-2 rz0-3 bz4-3 d0-4",
    "m0-4 rw0-8 by4 gw0-8 gy4 bw0-8 bz4 rx0-4 gz4 gy0-3 gx0-4 bz0 gz0-3 bx0-4 bz1 by0-3 ry0-4 bz2 rz0-4 bz3 d0-4",
    "m0-4 rw0-7 gz4 by4 gw0-7 bz2 gy4 bw0-7 bz3-4 rx0-5 gy0-3 gx0-4 bz0 gz0-3 bx0-4 bz1 by0-3 ry0-5 rz0-5 d0-4",
    "m0-4 rw0-7 bz0 by4 gw0-7 gy5-4 bw0-7 gz5 bz4 rx0-4 gz4 gy0-3 gx0-5 gz0-3 bx0-4 bz1 by0-3 ry0-4 bz2 rz0-4 bz3 "
    "d0-4",
    "m0-4 rw0-7 bz1 by4 gw0-7 by5 gy4 bw0-7 bz5-4 rx0-4 gz4 gy0-3 gx0-4 bz0 gz0-3 bx0-5 by0-3 ry0-4 bz2 rz0-4 bz3 "
    "d0-4",
    "m0-4 rw0-5 gz4 bz0-1 by4 gw0-5 gy5 by5 bz2 gy4 bw0-5 gz5 bz3 bz5-4 rx0-5 gy0-3 gx0-5 gz0-3 bx0-5 by0-3 ry0-5 "
    "rz0-5 d0-4",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-9 gx0-9 bx0-9",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-8 rw10 gx0-8 gw10 bx0-8 bw10",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-7 rw11-10 gx0-7 gw11-10 bx0-7 bw11-10",
    "m0-4 rw0-9 gw0-9 bw0-9 rx0-3 rw15-10 gx0-3 gw15-10 bx0-3 bw15-10",
)
# two-region shapes (texel i is in region 1 when bit i is set) and the anchor texel of region 1
SHAPES = (0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8,
          0xFF00, 0xFFF0, 0xF000, 0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE, 0x088C, 0x3110,
          0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C)
ANCHOR = (15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8,
          2, 2)
W3 = np.array([0, 9, 18, 27, 37, 46, 55, 64], np.int64)
W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int64)
_FIELDS = {f"{c}{e}": 3 * k + "rgb".index(c) for k, e in enumerate("wxyz") for c in "rgb"}  # 0..11; d = 12, m = 13
_REGION = np.array([[(m >> i) & 1 for i in range(16)] for m in SHAPES], np.int64)  # (32, 16)
# one-region error (domain units squared, summed over a block) above which two regions are tried: an RMS of 20
# domain units is about 1% of a value (a half float's mantissa step is ~2 domain units per 0.1%)
TWO_REGION_ABOVE = 48 * 20.0**2


def _parse(layout: str) -> list[tuple[int, int]]:
    out = []
    for tok in layout.split():
        name = tok.rstrip("0123456789-")
        rng = tok[len(name):]
        a, _, b = rng.partition("-")
        lo, hi = int(a), int(b or a)
        f = 12 if name == "d" else 13 if name == "m" else _FIELDS[name]
        out += [(f, i) for i in (range(lo, hi + 1) if hi >= lo else range(lo, hi - 1, -1))]
    return out


HEADER = tuple(_parse(s) for s in _LAYOUT)
assert all(len(h) == (82 if MODES[k][1] == 2 else 65) for k, h in enumerate(HEADER))


def _index_bits(regions: int, shape: int) -> list[int]:
    """Bits of each texel's index (the anchors give up their top bit)."""
    prec = 3 if regions == 2 else 4
    anchors = {0} | ({ANCHOR[shape]} if regions == 2 else set())
    return [prec - 1 if i in anchors else prec for i in range(16)]


def unquantize(comp: np.ndarray, prec: int) -> np.ndarray:
    comp = np.asarray(comp, np.int64)
    if prec >= 15:
        return comp
    out = ((comp << 16) + 0x8000) >> prec
    out = np.where(comp == 0, 0, out)
    return np.where(comp == (1 << prec) - 1, 0xFFFF, out)


def _sext(v: np.ndarray, bits: int) -> np.ndarray:
    v = v & ((1 << bits) - 1)
    return np.where(v >= 1 << (bits - 1), v - (1 << bits), v)


def _palette(ea: np.ndarray, eb: np.ndarray, prec: int, w: np.ndarray) -> np.ndarray:
    """(..., k, 3) interpolated values (pre-finish, 0..0xFFFF domain) for quantised ends ``ea``, ``eb`` (..., 3)."""
    a = unquantize(ea, prec)[..., None, :]
    b = unquantize(eb, prec)[..., None, :]
    ww = w[:, None]
    return (a * (64 - ww) + b * ww + 32) >> 6


def _finish(v: np.ndarray) -> np.ndarray:
    return ((v * 31) >> 6).astype(np.uint16)


# -- decoding -------------------------------------------------------------------------------------------------------
def _bits(data: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(data, np.uint8).reshape(len(data), 16), axis=1, bitorder="little").astype(np.int64)


def _decode_mode(bits: np.ndarray, k: int) -> np.ndarray:
    """(m, 16, 3) half bits of blocks ``bits`` (m, 128) that are all mode ``k``."""
    _, regions, transformed, prec, dprec = MODES[k]
    n = len(bits)
    f = np.zeros((n, 14), np.int64)
    for pos, (fi, bi) in enumerate(HEADER[k]):
        f[:, fi] |= bits[:, pos] << bi
    ends = f[:, :12].reshape(n, 4, 3)  # (w, x, y, z) x (r, g, b)
    if transformed:
        mask = (1 << prec) - 1
        for e in range(1, 2 * regions):
            for c in range(3):
                ends[:, e, c] = (ends[:, 0, c] + _sext(ends[:, e, c], dprec[c])) & mask
    shape = f[:, 12] if regions == 2 else np.zeros(n, np.int64)
    out = np.zeros((n, 16, 3), np.uint16)
    w = W3 if regions == 2 else W4
    for s in np.unique(shape):
        sel = np.flatnonzero(shape == s)
        bs = bits[sel]
        pos = 82 if regions == 2 else 65
        idx = np.zeros((len(bs), 16), np.int64)
        for i, nb in enumerate(_index_bits(regions, int(s))):
            for j in range(nb):
                idx[:, i] |= bs[:, pos + j] << j
            pos += nb
        reg = _REGION[s] if regions == 2 else np.zeros(16, np.int64)
        e = ends[sel]
        pal = np.stack([_palette(e[:, 2 * r], e[:, 2 * r + 1], prec, w) for r in range(regions)], 1)  # (m, R, k, 3)
        out[sel] = _finish(pal[np.arange(len(bs))[:, None], reg[None, :], idx])
    return out


def bc6h_decode_bits(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC6H_UF16 blocks -> (n, 16, 3) uint16 half-float bits, exactly as a GPU sampler reads them."""
    data = np.asarray(data, np.uint8).reshape(-1, 16)
    bits = _bits(data)
    out = np.zeros((len(data), 16, 3), np.uint16)
    m2 = bits[:, 0] | (bits[:, 1] << 1)
    m5 = m2 | (bits[:, 2] << 2) | (bits[:, 3] << 3) | (bits[:, 4] << 4)
    mode = np.where(m2 < 2, m2, m5)
    for k, (mv, *_rest) in enumerate(MODES):
        sel = np.flatnonzero(mode == mv)
        if len(sel):
            out[sel] = _decode_mode(bits[sel], k)
    return out  # reserved modes stay 0


def bc6h_decode(data: np.ndarray) -> np.ndarray:
    """(n, 16) uint8 BC6H_UF16 blocks -> (n, 16, 3) float32 texels."""
    return bc6h_decode_bits(data).view(np.float16).astype(np.float32)


# -- encoding -------------------------------------------------------------------------------------------------------
def to_domain(texels: np.ndarray) -> np.ndarray:
    """Texels (any float) -> the interpolation domain (half bits x 64/31), where the encoder measures error."""
    h = np.clip(np.nan_to_num(np.asarray(texels, np.float32), nan=0.0), 0.0, 65504.0).astype(np.float16)
    return h.view(np.uint16).astype(np.float64) * (64.0 / 31.0)


def _quantize(v: np.ndarray, prec: int) -> np.ndarray:
    """Nearest endpoint code of ``prec`` bits to domain values ``v``."""
    top = (1 << prec) - 1
    c0 = np.clip(np.floor(v * (1 << prec) / 65536.0 - 0.5), 0, top).astype(np.int64)
    best, err = c0, np.abs(unquantize(c0, prec) - v)
    for dc in (-1, 1, 2):
        c = np.clip(c0 + dc, 0, top)
        e = np.abs(unquantize(c, prec) - v)
        better = e < err
        best, err = np.where(better, c, best), np.where(better, e, err)
    return best


def _line(t: np.ndarray, wgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal-axis ends of the weighted texels ``t`` (m, 16, 3), weights (16,) 0/1."""
    ws = wgt.sum()
    mean = (t * wgt[None, :, None]).sum(1) / ws
    d = (t - mean[:, None]) * wgt[None, :, None]
    cov = np.einsum("nki,nkj->nij", d, d)
    axis = np.ones((len(t), 3)) / np.sqrt(3)
    for _ in range(8):  # power iteration
        axis = np.einsum("nij,nj->ni", cov, axis)
        nrm = np.linalg.norm(axis, axis=1, keepdims=True)
        axis = np.where(nrm > 1e-12, axis / np.maximum(nrm, 1e-30), np.ones_like(axis) / np.sqrt(3))
    proj = np.einsum("nki,ni->nk", t - mean[:, None], axis)
    big = 1e30
    lo = np.where(wgt[None] > 0, proj, big).min(1)
    hi = np.where(wgt[None] > 0, proj, -big).max(1)
    return mean + axis * lo[:, None], mean + axis * hi[:, None]


def _fit(t, reg, regions, k, iters=2):
    """Quantised ends (m, 4, 3), indices (m, 16) and squared error (m,) of mode ``k`` with region map ``reg``."""
    _, _, transformed, prec, dprec = MODES[k]
    w = W3 if regions == 2 else W4
    m = len(t)
    top = len(w) - 1
    ea = np.zeros((m, regions, 3))
    eb = np.zeros((m, regions, 3))
    for r in range(regions):
        a, b = _line(t, (reg == r).astype(np.float64))
        ea[:, r], eb[:, r] = a, b
    for it in range(iters + 1):
        qa = np.stack([_quantize(ea[:, r], prec) for r in range(regions)], 1)
        qb = np.stack([_quantize(eb[:, r], prec) for r in range(regions)], 1)
        pal = np.stack([_palette(qa[:, r], qb[:, r], prec, w) for r in range(regions)], 1).astype(np.float64)
        pr = pal[:, reg]  # (m, 16, k, 3)
        dist = ((pr - t[:, :, None, :]) ** 2).sum(-1)
        idx = dist.argmin(-1)
        if it == iters:
            break
        # least squares ends for the chosen weights, per region
        wt = (w[idx] / 64.0)
        for r in range(regions):
            sel = (reg == r)[None, :].astype(np.float64)
            a0 = ((1 - wt) ** 2 * sel).sum(1)
            a1 = ((1 - wt) * wt * sel).sum(1)
            a2 = (wt ** 2 * sel).sum(1)
            ra = (((1 - wt) * sel)[..., None] * t).sum(1)
            rb = ((wt * sel)[..., None] * t).sum(1)
            det = a0 * a2 - a1 * a1
            ok = np.abs(det) > 1e-9
            dd = np.where(ok, det, 1.0)[:, None]
            na = (a2[:, None] * ra - a1[:, None] * rb) / dd
            nb = (a0[:, None] * rb - a1[:, None] * ra) / dd
            ea[:, r] = np.where(ok[:, None], np.clip(na, 0, 65535), ea[:, r])
            eb[:, r] = np.where(ok[:, None], np.clip(nb, 0, 65535), eb[:, r])
    err = ((np.take_along_axis(pr, idx[..., None, None], 2)[:, :, 0] - t) ** 2).sum((1, 2))
    # anchors: the top index bit is implied 0, so swap a region's ends when its anchor index is in the top half
    ends = np.zeros((m, 4, 3), np.int64)
    for r in range(regions):
        anc = 0 if r == 0 else ANCHOR_OF.get(reg.tobytes(), 15)
        flip = idx[:, anc] > top // 2
        a, b = qa[:, r].copy(), qb[:, r].copy()
        a[flip], b[flip] = qb[flip, r], qa[flip, r]
        rsel = (reg == r)[None, :] & flip[:, None]
        idx = np.where(rsel, top - idx, idx)
        ends[:, 2 * r], ends[:, 2 * r + 1] = a, b
    ok = np.ones(m, bool)
    if transformed:
        for e in range(1, 2 * regions):
            for c in range(3):
                dlt = ends[:, e, c] - ends[:, 0, c]
                ok &= (dlt >= -(1 << (dprec[c] - 1))) & (dlt < (1 << (dprec[c] - 1)))
    err = np.where(ok, err, np.inf)
    return ends, idx, err


ANCHOR_OF = {_REGION[s].tobytes(): ANCHOR[s] for s in range(32)}


def _pack(k: int, shape: np.ndarray, ends: np.ndarray, idx: np.ndarray) -> np.ndarray:
    mv, regions, transformed, prec, dprec = MODES[k]
    n = len(ends)
    f = np.zeros((n, 14), np.int64)
    e = ends.copy()
    if transformed:
        for j in range(1, 2 * regions):
            for c in range(3):
                e[:, j, c] = (e[:, j, c] - e[:, 0, c]) & ((1 << dprec[c]) - 1)
    f[:, :12] = e.reshape(n, 12)
    f[:, 12] = shape
    f[:, 13] = mv
    bits = np.zeros((n, 128), np.uint8)
    for pos, (fi, bi) in enumerate(HEADER[k]):
        bits[:, pos] = (f[:, fi] >> bi) & 1
    for s in np.unique(shape):
        sel = shape == s
        pos = 82 if regions == 2 else 65
        for i, nb in enumerate(_index_bits(regions, int(s))):
            for j in range(nb):
                bits[sel, pos + j] = (idx[sel, i] >> j) & 1
            pos += nb
    return np.packbits(bits, axis=1, bitorder="little")


def bc6h_encode(texels: np.ndarray, two_region_above: float = TWO_REGION_ABOVE, chunk: int = 4096) -> np.ndarray:
    """(n, 16, 3) float texels (negative and NaN -> 0, over 65504 clamped) -> (n, 16) uint8 BC6H_UF16 blocks.
    ``two_region_above``: blocks whose best one-region error (domain units squared, summed) is at most this skip
    the two-region search (0 = always search: slowest, best; the default is about 1% RMS)."""
    tex = np.asarray(texels, np.float32).reshape(-1, 16, 3)
    out = np.zeros((len(tex), 16), np.uint8)
    for s0 in range(0, len(tex), chunk):
        t = to_domain(tex[s0:s0 + chunk])
        m = len(t)
        best_err = np.full(m, np.inf)
        best = np.zeros((m, 16), np.uint8)
        zero = np.zeros(16, np.int64)
        for k in range(10, 14):
            ends, idx, err = _fit(t, zero, 1, k)
            better = err < best_err
            if better.any():
                best[better] = _pack(k, np.zeros(better.sum(), np.int64), ends[better], idx[better])
                best_err = np.where(better, err, best_err)
        todo = np.flatnonzero(best_err > two_region_above)
        if len(todo):
            tt = t[todo]
            for s in range(32):
                for k in range(10):
                    ends, idx, err = _fit(tt, _REGION[s], 2, k)
                    better = err < best_err[todo]
                    if better.any():
                        rows = todo[better]
                        best[rows] = _pack(k, np.full(better.sum(), s, np.int64), ends[better], idx[better])
                        best_err[rows] = err[better]
        out[s0:s0 + chunk] = best
    return out
