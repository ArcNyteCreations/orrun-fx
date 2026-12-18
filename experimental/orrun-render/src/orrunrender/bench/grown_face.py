# SPDX-License-Identifier: GPL-3.0-or-later
"""Grown-face film look: the face's hero store and its hair (docs/plans/skin-detail-grown.md).

Skin colour detail (melanin and blood at 1-7 mm, pores) is made in ``orrunfx.character.skin_maps`` and ``recipe_maps``;
this module adds what is hair, not skin: brows and, on a grown man, stubble, grown as strands the way the scan heads'
fitted hair is (``tools/slang/head_check.scan_hair``): roots in proportion to a hair cover (the share of the skin a
hair's own length x width covers), at most ``MAX_PER_CM2``. No hair on fingers (owner rule 2026-12-18): the
stubble and brow regions are on the face only.
"""

from __future__ import annotations

import numpy as np

# cover (share of the skin hidden by hair) in the zone, from the scan heads (data/fitted/face_detail_scans.json:
# ``hair_cover_mean`` of the measured zones, the stubble of a man's chin and cheek; brows where the scan has hair)
STUBBLE_COVER = 0.03
BROW_COVER = 0.45
MAX_PER_CM2 = 150.0
STUBBLE = dict(length=(0.6e-3, 1.6e-3), radius_root=50e-6, radius_tip=30e-6, lift_deg=35.0, points=5)
BROWS = dict(length=(5e-3, 9e-3), radius_root=35e-6, radius_tip=15e-6, lift_deg=12.0, points=7)


def _landmarks(src):
    s = src.surface
    nose = s.points[s.carry(src.masks["nose_tip"]) > 0.5].mean(0)
    eye_l, eye_r = src.joint("l_eye"), src.joint("r_eye")
    return nose, eye_l, eye_r


def stubble_region(src):
    """``region(p) -> bool``: the lower face's skin below the nose tip, front half, not on the lips."""
    nose, *_ = _landmarks(src)
    head = src.joint("c_head")

    def region(p):
        p = np.asarray(p, np.float64)
        ok = (p[:, 2] < nose[2] - 0.012) & (p[:, 1] < head[1] - 0.02) & (np.abs(p[:, 0]) < 0.085) & (
            p[:, 2] > nose[2] - 0.10)
        if ok.any():
            lips = src.at_surface(src.probe(p[ok]), src.masks["lips"])
            idx = np.nonzero(ok)[0]
            ok[idx[lips > 0.15]] = False
        return ok

    return region


def brow_region(src):
    def region(p):
        return src.at_surface(src.probe(np.asarray(p, np.float64)), src.masks["brow"]) > 0.3

    return region


def region_area(src, region) -> float:
    s = src.surface
    c = s.points[s.faces].mean(1)
    v = s.points
    a = 0.5 * np.linalg.norm(np.cross(v[s.faces[:, 1]] - v[s.faces[:, 0]], v[s.faces[:, 2]] - v[s.faces[:, 0]]), axis=1)
    return float(a[region(c)].sum())


def face_hair(src, bs, xf, store_area_fraction: float = 1.0, stubble: float = 1.0, seed: int = 5, log=print):
    """Strands (rest, store frame ``xf``) for the face store ``bs``: brows and stubble. ``stubble`` 0..1 scales the
    stubble cover (0 for a shaved or female face)."""
    from ..strands import Strands, vellus

    parts = []
    for name, region, cover, kw, flow in (
        ("brows", brow_region(src), BROW_COVER, BROWS, None),
        ("stubble", stubble_region(src), STUBBLE_COVER * stubble, STUBBLE, (0.0, 0.0, -1.0)),
    ):
        if cover <= 0:
            continue
        area = region_area(src, region) * store_area_fraction
        per = float(np.mean(kw["length"])) * (kw["radius_root"] + kw["radius_tip"])
        n = int(min(cover * area / per, MAX_PER_CM2 * area * 1e4))
        if n < 10:
            continue
        if flow is None:  # brows lie outwards and up
            eye = src.joint("l_eye")
            flow = (1.0, 0.0, 0.3)
        st = vellus(bs, n, seed=seed + len(parts), matrix=xf, region=region, flow=flow, melanin=0.85, redness=0.25,
                    roughness=0.3, **kw)
        log(f"face hair {name}: {len(st):,} hairs over {area * 1e4:.1f} cm^2")
        parts.append(st)
    return Strands.concat(parts) if parts else None
