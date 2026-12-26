# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibres as strand-aligned Gaussians: a size measure only, not an export.

Orrastra Render hits hair as strands (round-cone pieces of the groom's curves, renderer FR8), and splats are import
and export only, so the old "Hair as Splats" export is gone. What stays is ``fibre_gaussians``: one Gaussian per
fibre segment (local x = tangent, scales = half segment length, radius, radius) with a hair row per Gaussian
(melanin, redness, roughness, radial roughness, cuticle tilt; NaN for flat fibres). The unified-field baseline
(U0) and the scale tests use it to count what a splat groom would cost: 82 bytes per Gaussian.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinds import KINDS
from .strands import Strands

HAIR_COLUMNS = ("melanin", "redness", "roughness", "radial_roughness", "tilt_deg")
# Principled Hair's defaults, per kind where a kind's fibres differ (coarse fibres are smoother and shinier)
ROUGHNESS = {"whisker": (0.2, 0.25), "quill": (0.15, 0.2), "spine": (0.15, 0.2), "tendril": (0.4, 0.4)}
DEFAULT_ROUGHNESS = (0.3, 0.3)
TILT_DEG = 2.0


@dataclass
class HairSplats:
    positions: np.ndarray  # (n, 3) float32, segment centres
    rotations: np.ndarray  # (n, 4) float32, unit quaternions (w, x, y, z); local x = strand tangent
    scales: np.ndarray  # (n, 3) float32: half segment length, radius (or half ribbon width), radius
    opacities: np.ndarray  # (n,) float32
    albedos: np.ndarray  # (n, 3) float32, linear preview colour from the pigment
    hair: np.ndarray  # (n, 5) float32, HAIR_COLUMNS; NaN row = not a hair (flat kinds)
    fibre: np.ndarray  # (n,) int32, which fibre (index into the groom's fibres)
    segment: np.ndarray  # (n,) int16, segment along that fibre, root first
    ids: np.ndarray  # (S,) int64, stable fibre ids, indexed by ``fibre``
    kinds: list[str] = field(default_factory=list)  # (S,) kind names, indexed by ``fibre``

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.positions, self.rotations, self.scales, self.opacities,
                                          self.albedos, self.hair, self.fibre, self.segment)))


def _frames_to_quat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Unit quaternions (w, x, y, z) of rotation matrices whose columns are the orthonormal axes x, y, z."""
    m00, m11, m22 = x[:, 0], y[:, 1], z[:, 2]
    q = np.zeros((len(x), 4))
    tr = m00 + m11 + m22
    # Shepperd's method: pick the largest of w, x, y, z to divide by, per row
    c = np.argmax(np.stack([tr, m00, m11, m22], 1), axis=1)
    r = c == 0
    s = np.sqrt(np.maximum(1.0 + tr[r], 1e-12)) * 2.0
    q[r] = np.stack([0.25 * s, (y[r, 2] - z[r, 1]) / s, (z[r, 0] - x[r, 2]) / s, (x[r, 1] - y[r, 0]) / s], 1)
    r = c == 1
    s = np.sqrt(np.maximum(1.0 + m00[r] - m11[r] - m22[r], 1e-12)) * 2.0
    q[r] = np.stack([(y[r, 2] - z[r, 1]) / s, 0.25 * s, (y[r, 0] + x[r, 1]) / s, (z[r, 0] + x[r, 2]) / s], 1)
    r = c == 2
    s = np.sqrt(np.maximum(1.0 + m11[r] - m00[r] - m22[r], 1e-12)) * 2.0
    q[r] = np.stack([(z[r, 0] - x[r, 2]) / s, (y[r, 0] + x[r, 1]) / s, 0.25 * s, (z[r, 1] + y[r, 2]) / s], 1)
    r = c == 3
    s = np.sqrt(np.maximum(1.0 + m22[r] - m00[r] - m11[r], 1e-12)) * 2.0
    q[r] = np.stack([(x[r, 1] - y[r, 0]) / s, (z[r, 0] + x[r, 2]) / s, (z[r, 1] + y[r, 2]) / s, 0.25 * s], 1)
    q *= np.where(q[:, :1] < 0.0, -1.0, 1.0)  # w >= 0
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotation matrices from unit quaternions (w, x, y, z)."""
    q = np.asarray(q, np.float64)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


def _per_fibre_params(st: Strands) -> tuple[np.ndarray, np.ndarray]:
    """(hair rows (S, 5) with NaN for flat kinds, albedo (S, 3)) per fibre."""
    from .usd import _colour, _pigment

    S = len(st)
    mel, red = _pigment(st)
    rough = np.array([ROUGHNESS.get(str(k), DEFAULT_ROUGHNESS) for k in st.kind], np.float64).reshape(S, 2)
    for i, key in enumerate(("hair_roughness", "hair_radial_roughness")):
        if key in st.prim_extra:
            rough[:, i] = np.asarray(st.prim_extra[key], np.float64)
    tilt = np.asarray(st.prim_extra.get("hair_tilt", np.full(S, TILT_DEG)), np.float64)
    rows = np.column_stack([np.clip(mel, 0, 1), np.clip(red, 0, 1), np.clip(rough, 0.001, 1), tilt])
    flat = np.array([str(k) in KINDS and KINDS[str(k)].section != "round" for k in st.kind], dtype=bool)
    rows[flat] = np.nan
    return rows, _colour(st, np.arange(S))


def fibre_gaussians(st: Strands, params: tuple[np.ndarray, np.ndarray] | None = None) -> HairSplats:
    """One Gaussian per fibre segment (see the module notes). ``params`` reuses ``_per_fibre_params`` across
    frames of a simulation, whose pigment does not change."""
    from .usd import ribbon_scale, ribbon_width

    S = len(st)
    off = st.offsets
    keep = np.ones(len(st.points), dtype=bool)
    keep[off[1:] - 1] = False  # a fibre's last point starts no segment
    i0 = np.flatnonzero(keep)
    i1 = i0 + 1
    fib = np.repeat(np.arange(S, dtype=np.int32), np.asarray(st.counts) - 1)
    seg = (i0 - off[fib]).astype(np.int16)
    P = st.points.astype(np.float64)
    d = P[i1] - P[i0]
    L = np.linalg.norm(d, axis=1)
    t = d / np.maximum(L, 1e-12)[:, None]
    # side axes: the fibre's normal (which way a ribbon faces) made perpendicular to the tangent
    n = st.normal[i0].astype(np.float64)
    n -= np.sum(n * t, 1)[:, None] * t
    nl = np.linalg.norm(n, axis=1)
    bad = nl < 1e-6
    if bad.any():  # no usable normal: any perpendicular will do for a round fibre
        helper = np.where(np.abs(t[bad, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        n[bad] = np.cross(t[bad], helper)
        nl[bad] = np.linalg.norm(n[bad], axis=1)
    n /= nl[:, None]
    b = np.cross(n, t)  # x = t, y = b, z = n is right-handed: t x b = n
    radius = 0.5 * (st.width[i0].astype(np.float64) + st.width[i1].astype(np.float64))
    sy = radius.copy()
    flat = np.array([str(k) in KINDS and KINDS[str(k)].section != "round" for k in st.kind], dtype=bool)
    wscale = ribbon_scale(st)
    for s in np.flatnonzero(flat):
        a, e = off[s] - s, off[s + 1] - s - 1  # this fibre's rows among the segments
        u = (np.arange(e - a) + 0.5) / max(e - a, 1)
        sy[a:e] = np.maximum(0.5 * wscale[s] * ribbon_width(str(st.kind[s]), u), radius[a:e])
    rows, colour = params if params is not None else _per_fibre_params(st)
    return HairSplats(
        positions=(0.5 * (P[i0] + P[i1])).astype(np.float32),
        rotations=_frames_to_quat(t, b, n).astype(np.float32),
        scales=np.column_stack([0.5 * L, sy, radius]).astype(np.float32),
        opacities=np.ones(len(i0), np.float32),
        albedos=colour[fib].astype(np.float32),
        hair=rows[fib].astype(np.float32),
        fibre=fib, segment=seg,
        ids=np.asarray(st.ids, np.int64).copy(),
        kinds=[str(k) for k in st.kind],
    )
