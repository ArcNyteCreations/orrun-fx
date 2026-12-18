# SPDX-License-Identifier: GPL-3.0-or-later
"""Face skin detail fitted to the scan heads' own statistics (docs/plans/skin-detail-grown.md).

``tools/slang/head_measure.py`` fits the biophysical skin to a scan head's colour map and writes, per face zone, the
semivariogram of ln melanin, ln blood and L* by distance. This module holds the pieces both sides share (the bins,
``variogram``), the semivariogram of the generator's own noise (``noise_vario``), and ``fit_amplitudes``: the
non-negative octave amplitudes whose summed semivariogram matches the scans' at 1-7 mm. Zones' detail beyond that
(cheek to nose to lips) is region anatomy, which ``skin_maps`` already carries, not noise.
"""

from __future__ import annotations

import numpy as np

BINS_MM = np.geomspace(0.5, 40.0, 11)  # semivariogram bin edges
FINE_BINS = 6  # bins fitted: up to 6.9 mm; beyond it the scans' variance is anatomy and shading, not skin texture
SCALES_MM = (1.2, 3.0)  # the face octaves (cell size of ``value_noise``); the 4 and 15-20 mm octaves exist already


def centres() -> np.ndarray:
    return np.sqrt(BINS_MM[:-1] * BINS_MM[1:])


def variogram(pts, vals, rng, n: int = 12000, bins=BINS_MM) -> list:
    """Semivariance 0.5 E[(v_i - v_j)^2] of ``vals`` at ``pts`` (m) by distance bin; None where < 50 pairs."""
    from scipy.spatial import cKDTree

    pts, vals = np.asarray(pts, np.float64), np.asarray(vals, np.float64)
    if len(pts) > n:
        k = rng.choice(len(pts), n, replace=False)
        pts, vals = pts[k], vals[k]
    pr = cKDTree(pts).query_pairs(bins[-1] * 1e-3, output_type="ndarray")
    d = np.linalg.norm(pts[pr[:, 0]] - pts[pr[:, 1]], axis=1) * 1e3
    g = 0.5 * (vals[pr[:, 0]] - vals[pr[:, 1]]) ** 2
    out = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (d >= a) & (d < b)
        out.append(float(g[m].mean()) if m.sum() > 50 else None)
    return out


def patch(size_mm: float = 60.0, spacing_mm: float = 0.5, seed: int = 0) -> np.ndarray:
    """Jittered points on a flat square patch (m), the plane z = 0."""
    n = int(size_mm / spacing_mm)
    g = (np.indices((n, n)).reshape(2, -1).T + np.random.default_rng(seed).uniform(-0.5, 0.5, (n * n, 2))) * spacing_mm
    return np.c_[g, np.zeros(len(g))] * 1e-3


def noise_vario(scale_mm: float, seed: int = 1) -> np.ndarray:
    """Semivariogram (per bin) of ``skin_maps.value_noise`` at ``scale_mm`` and unit amplitude, on a flat patch."""
    from orrunfx.character.skin_maps import value_noise

    p = patch(seed=seed)
    v = value_noise(p, scale_mm * 1e-3, seed, 7)
    return np.array([np.nan if x is None else x for x in variogram(p, v, np.random.default_rng(0))])


def fit_amplitudes(target, scales_mm=SCALES_MM, floor: float = 0.0):
    """Octave amplitudes ``a_k >= 0`` so that ``sum a_k^2 vario_k`` matches ``target`` (semivariance per bin; NaN or
    None skipped) over the fine bins, least squares on the relative error. Returns (amplitudes, relative misfit)."""
    from scipy.optimize import nnls

    t = np.array([np.nan if x is None else x for x in target], float)[:FINE_BINS]
    B = np.stack([noise_vario(s)[:FINE_BINS] for s in scales_mm], 1)
    ok = np.isfinite(t) & np.isfinite(B).all(1) & (t > 0)
    w = 1.0 / t[ok]
    var, _ = nnls(B[ok] * w[:, None], t[ok] * w)
    fit = B[ok] @ var
    return np.sqrt(var), float(np.sqrt(np.mean(((fit - t[ok]) / t[ok]) ** 2)))


def grown_vario(zone: str = "face", seed: int = 3, sun: float = 0.0, weights: dict | None = None) -> dict:
    """Semivariograms of ln melanin and ln blood the generator makes on a flat grown-face patch (the CPU gate:
    compared with the scans' band in ``tests/character/test_face_detail.py``). ``zone`` names a region weight set to 1
    besides ``face`` (``cheek``, ``nose``, ...); ``weights`` overrides any region weight."""
    from orrunfx.character import skin_maps as SM
    from orrunfx.character.regions import REGIONS
    from splatchar.family.skin_optics import Skin

    p = patch(seed=seed)
    w = {k: np.zeros(len(p)) for k in REGIONS}
    w["face"] = np.ones(len(p))
    if zone != "face":
        w[zone] = np.ones(len(p))
    for k, v in (weights or {}).items():
        w[k] = np.full(len(p), float(v))
    v = SM.values_at(Skin(), w, p, seed, 0.0, sun)
    rng = np.random.default_rng(0)
    return {"ln_melanin": variogram(p, np.log(v.column("melanin", False)), rng),
            "ln_blood": variogram(p, np.log(v.column("blood", False)), rng)}
