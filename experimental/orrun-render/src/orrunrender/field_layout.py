# SPDX-License-Identifier: GPL-3.0-or-later
"""How the renderer lays a brick store out on the GPU: channel order, offsets, and the host-side helpers that
build its arrays (sharp-edge records, hero cover overlap, per-texel spectra). Plain numpy; the shaders are in
orrunrender/slang/. (These lived in field_gpu.py, the retired Warp renderer's field primitive.)"""

from __future__ import annotations

import numpy as np

from . import field as F
from . import field_tiles as FT

SEAM = 1.0  # FR2 default facing pick (field_tiles.seam_weight); chosen by the seam measurement
CHANNELS = ("colour", "roughmetal", "occlusion", "normal")  # the order of an instance's r / t0 rows
# FR6 float channels (f16 / f32 / raw tiles): skin, the detail recipe, then the OpenPBR extras (field_tiles.PHYSICAL) and
# the moving wrinkles (field_tiles.WRINKLES)
FCHANNELS = ("skin_epi", "skin_derm", "ridge_phase", "ridge_depth", "pores", "tension_dir", "relief",
             "emission", "openpbr_mask", "aniso", *FT.WRINKLES)
RECIPE_CH = FCHANNELS[2:7]
NF = 16  # float channel slots an instance (slang/film.py NF, field.slang NF)
K_EMISSION = FCHANNELS.index("emission")  # field.slang K_EMISSION
K_MASK = FCHANNELS.index("openpbr_mask")  # field.slang K_MASK
K_ANISO = FCHANNELS.index("aniso")  # field.slang K_ANISO
K_WRINKLE = FCHANNELS.index(FT.WRINKLES[0])  # field.slang K_WRINKLE
FILTERS = {name: k for k, name in enumerate(FT.FILTERS)}
FILTER = FT.FILTER
MAX_HEROES = 8
# FR8: new rays leave a field surface this many level-0 cells along its normal (0.05 cell), never more than the
# renderer's RAY_EPS (0.1 mm): at the finger macro bar a hero store's cell is 0.25 mm, so rays leave 12.5 microns up
EPS_CELLS = 0.05
EPS_MAX = 1.0e-4


def edge_arrays(lv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A level's sharp-edge records as the device reads them: per brick (first, count), per record its in-brick
    cell, header and 3 planes (unit normal, offset in cells)."""
    n = len(lv)
    ec = np.asarray(getattr(lv, "edge_cell", np.zeros(0)), np.int64)
    be = np.zeros((n, 2), np.int32)
    if not len(ec):
        return be, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3, 4), np.float32)
    rows = ec // F.BRICK**3
    be[:, 0] = np.searchsorted(rows, np.arange(n))
    be[:, 1] = np.bincount(rows, minlength=n)
    rec = np.asarray(lv.edge_planes)
    cnt, concave, nrm, off = F.edge_planes(rec, 1.0)
    head = (cnt | (concave.astype(np.int64) << 2) | (F.edge_saddle(rec).astype(np.int64) << 3)).astype(np.int32)
    pl = np.concatenate([nrm, off[..., None]], -1).astype(np.float32)
    return be, (ec % F.BRICK**3).astype(np.int32), head, pl


def _covers_overlap(inv, lo, hi, a: int, b: int) -> bool:
    """Do two heroes' cover boxes (local boxes placed by the inverses of ``inv``) overlap? Separating axis test."""
    def box(i):
        m = np.linalg.inv(np.asarray(inv[i], np.float64))
        A = m[:3, :3]
        c = A @ ((np.asarray(lo[i]) + np.asarray(hi[i])) / 2) + m[:3, 3]
        return c, A, (np.asarray(hi[i]) - np.asarray(lo[i])) / 2
    ca, Aa, ea = box(a)
    cb, Ab, eb = box(b)
    axes = [Aa[:, k] for k in range(3)] + [Ab[:, k] for k in range(3)]
    axes += [np.cross(Aa[:, i], Ab[:, j]) for i in range(3) for j in range(3)]
    for ax in axes:
        nrm = np.linalg.norm(ax)
        if nrm < 1e-12:
            continue
        ax = ax / nrm
        ra = np.abs(Aa.T @ ax) @ ea
        rb = np.abs(Ab.T @ ax) @ eb
        if abs((cb - ca) @ ax) > ra + rb:
            return False
    return True


def uplift_texels(rgb8: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Spectral coefficients (n, 3) of sRGB-encoded 8-bit texels, each distinct colour uplifted once."""
    from . import spectral as sp

    key = (rgb8[:, 0].astype(np.int64) << 16) | (rgb8[:, 1].astype(np.int64) << 8) | rgb8[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1) / 255.0
    lin = FT.srgb_to_linear(rgb)
    coef = np.concatenate([sp.uplift(lin[i:i + chunk]) for i in range(0, len(lin), chunk)])
    return coef[inv].astype(np.float32)
