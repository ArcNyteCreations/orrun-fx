"""A colour CPU patch of skin for the photo-statistics fits (docs/plans/hand-relief-mottle.md, scope 1).

``relief_fit`` shades the shipped relief as grey Lambert; the FR7 gate also measures colour (a*/b* blotchiness), and
the photos' colour variation is partly the light (highlights whiten crests and plateaus, furrows darken) and partly
the skin (melanin and blood mottle). This patch gives both, without a render:

- **skin colour** per texel: the member's base skin through ``skin_maps.values_at`` (the same region and mottle
  layers the stores are baked from) on flat skin, its diffuse albedo from the layered skin model
  (``orrunfx.character.skin_optics``, linear sRGB under D65). Skin values are smooth over a millimetre (the stores'
  skin tiles are 0.5 mm), so they are made on a coarse grid and interpolated; the renderer's relief-to-colour
  coupling (``recipe.colour_coupling``) is applied per pixel;
- **diffuse light** through the relief's normals low-passed over ``sss_mm`` (subsurface light rounds off relief
  finer than its mean free path), Lambert from one directional key plus an ambient term;
- **sheen**: a GGX lobe (Smith masking, Schlick Fresnel from the skin's IOR) on the full-detail normals, the base
  layer plus a thin coat, as the film material's Principled skin.

The key's colour is white and the camera's white balance is D65: the gate's chroma statistics are ratios over a
crop, so a light's colour shifts the mean, not the blotchiness. ``calibrate`` compares the patch with a film render
of the same skin before the patch fits anything (plan acceptance A1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import relief_fit as RF

_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
SUN_OF = {"back_of_hand": 1.0, "skin_closeup": 0.8, "fingertip": 0.0}  # sun-facing share (skin_maps "sun" weight)
COARSE = 48  # skin-value grid side over the patch
EXPOSURE = 0.33  # mean linear green of a crop (the photos' skin crops average L* ~ 65)


@dataclass(frozen=True)
class Optics:
    """The film material's skin surface (Principled roughness 0.5, IOR 1.44, coat 0.25 at
    roughness 0.3) and the light model of the patch."""

    roughness: float = 0.5
    coat_weight: float = 0.25
    coat_roughness: float = 0.3
    ior: float = 1.44
    sss_mm: float = 0.25  # relief finer than this is rounded off in the diffuse light
    ambient: float = 0.25  # ambient share of the key's irradiance at normal incidence
    key: float = 1.0


def _founder_skin():
    from orrunfx.character import skin_maps as SM
    from orrunfx.character.core.family import Family, human_species
    from orrunfx.character.skin_surface import source_from_family

    fam = Family(human_species())
    fam.add_founder("a", melanin=0.05)
    return SM.member_base(source_from_family(fam, "a"))


def skin_values(kind: RF.Kind, size_mm: float, seed: int = 7, old: float = 0.0, look: dict | None = None,
                side: int = COARSE) -> np.ndarray:
    """Skin values (side, side, 6: melanin, eumelanin, blood, oxygenation, epidermis_mm, scatter) on a coarse grid
    over the patch, with ``skin_maps.REGION_LOOK`` overridden by ``look`` (the mottle values)."""
    from orrunfx.character import skin_maps as SM

    g = (np.arange(side) + 0.5) / side * size_mm
    x, y = np.meshgrid(g, g)
    p = np.stack([x.ravel() + 3.1, y.ravel() + 5.3, np.zeros(side * side)], 1) * 1e-3  # relief_fit's patch origin
    w = RF._weights(kind, len(p))
    w["sun"] = np.full(len(p), SUN_OF.get(kind.name, 0.0))
    old_look = dict(SM.REGION_LOOK)
    try:
        SM.REGION_LOOK.update(look or {})
        v = SM.values_at(_founder_skin(), w, p, seed, old, SM.SUN, None, 0.0, 0.0)
    finally:
        SM.REGION_LOOK.clear()
        SM.REGION_LOOK.update(old_look)
    return np.asarray(v.base, np.float64)[:, :6].reshape(side, side, 6)


def albedo(values: np.ndarray, px: int, h: np.ndarray | None = None) -> np.ndarray:
    """Linear sRGB diffuse albedo (px, px, 3) of coarse skin values (s, s, 6), bilinear up to ``px``. With the
    relief ``h`` (px, px; mm) the renderer's relief-to-colour coupling (``recipe.colour_coupling``: furrows hold
    more melanin over less visible blood) is applied, interpolated between its no-relief and full-coupling ends."""
    from scipy.ndimage import zoom
    from orrunfx.character import skin_optics as so

    from .. import recipe as R

    s = values.shape[0]

    def rgb_of(v):
        out = (so.xyz(so.reflectance(v.reshape(-1, 6))) @ _XYZ_TO_RGB.T).reshape(s, s, 3)
        return np.clip(zoom(out, (px / s, px / s, 1), order=1, mode="nearest"), 0.0, 1.0)

    flat = rgb_of(values)
    if h is None:
        return flat
    mel, bl = R.colour_coupling(np.full(1, -R.COUPLE_MM))
    full = values.copy()
    full[..., 0] *= mel[0]
    full[..., 2] *= bl[0]
    t = np.clip(-np.asarray(h, np.float64) / R.COUPLE_MM, 0.0, 1.0)[..., None]
    return flat + (rgb_of(full) - flat) * t


def _normals(h: np.ndarray, size_mm: float, blur_mm: float = 0.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    d = size_mm / h.shape[0]
    if blur_mm > 0:
        h = gaussian_filter(h, blur_mm / d, mode="nearest")
    gy, gx = np.gradient(h, d)
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _ggx(n: np.ndarray, lv: np.ndarray, vv: np.ndarray, rough: float, f0: float) -> np.ndarray:
    a = max(rough, 0.02) ** 2
    hv = (lv + vv) / np.linalg.norm(lv + vv)
    nh = np.clip(n @ hv, 0.0, 1.0)
    nl = np.clip(n @ lv, 1e-4, 1.0)
    nv = np.clip(n @ vv, 1e-4, 1.0)
    dd = a * a / (np.pi * (nh * nh * (a * a - 1) + 1) ** 2)

    def g1(c):
        return 2 * c / (c + np.sqrt(a * a + (1 - a * a) * c * c))

    f = f0 + (1 - f0) * (1 - float(np.clip(lv @ hv, 0, 1))) ** 5
    return dd * g1(nl) * g1(nv) * f / (4 * nv)  # x n.l x E gives radiance


def shade(h: np.ndarray, alb: np.ndarray, size_mm: float, azimuth: float, elevation: float = RF.LIGHT_ELEVATION,
          optics: Optics = Optics()) -> np.ndarray:
    """sRGB-encoded colour (px, px, 3) of relief ``h`` (mm) with albedo ``alb`` lit by one key at ``azimuth`` /
    ``elevation`` (degrees), seen from straight above."""
    az, el = np.radians(azimuth), np.radians(elevation)
    lv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    vv = np.array([0.0, 0.0, 1.0])
    n_full = _normals(h, size_mm)
    n_soft = _normals(h, size_mm, optics.sss_mm)
    e = optics.key * np.clip(n_soft @ lv, 0.0, None)
    diffuse = alb * (optics.ambient * optics.key + e)[..., None]
    f0 = ((optics.ior - 1) / (optics.ior + 1)) ** 2
    nl = np.clip(n_full @ lv, 0.0, None)
    spec = (_ggx(n_full, lv, vv, optics.roughness, f0) + optics.coat_weight * _ggx(
        n_full, lv, vv, optics.coat_roughness, f0)) * nl * optics.key
    lin = np.clip(diffuse * (1.0 - optics.coat_weight * f0) + spec[..., None] * 0.6, 0.0, None)
    lin = lin * (EXPOSURE / max(float(lin[..., 1].mean()), 1e-6))  # exposure: the crop's mean green
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def patch(kind: RF.Kind, size_mm: float, px: int = RF.PX, seed: int = 7, azimuth: float = 0.0,
          optics: Optics = Optics(), look: dict | None = None, ridge_look: dict | None = None,
          skin_look: dict | None = None) -> np.ndarray:
    """One colour patch: relief (``relief_fit.height``) + skin colour (``skin_values``) + light (``shade``)."""
    h = RF.height(kind, size_mm, px=px, seed=seed, look=look, ridge_look=ridge_look)
    alb = albedo(skin_values(kind, size_mm, seed=seed, look=skin_look), px, h)
    return shade(h, alb, size_mm, azimuth, optics=optics)


# -- colour mottle fitted to the photos' chromaticity -------------------------------------------------------------
CHROMA_SCALES = (16, 32)  # low-pass scales (px of the look gate's 512 crop; 0.19 and 0.37 mm on a 6 mm frame)
GLINT_PCT = 95.0  # pixels above this luminance percentile (highlights, whitened by the sheen) are left out
MOTTLE_KEYS = ("mottle.melanin_1500um", "mottle.blood_1500um")


def chroma_split(img: np.ndarray, scales=CHROMA_SCALES) -> dict[int, tuple[float, float]]:
    """The skin's own colour unevenness in a crop (sRGB-encoded 0..1, resampled to the look gate's SIZE first),
    per low-pass scale: the standard deviation (percent) of log(R/G) and log(B/G) of the linear colour after the
    part that follows log luminance is removed (shading and furrow shadow tint the colour with the light), the
    brightest pixels (glints) left out. A light's colour and brightness shift log chromaticity by a constant, so
    the photo's unknown light and white balance drop out."""
    from scipy.ndimage import gaussian_filter

    from . import look_gate as LG

    a = LG._resample(img)
    lin = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92) + 1e-4
    lg = np.log(lin)
    y = np.log(lin @ np.array([0.2126, 0.7152, 0.0722]))
    keep = y < np.percentile(y, GLINT_PCT)
    out = {}
    for s in scales:
        yb = gaussian_filter(y, s)[keep]
        yb = yb - yb.mean()
        res = []
        for c in (lg[..., 0] - lg[..., 1], lg[..., 2] - lg[..., 1]):
            cb = gaussian_filter(c, s)[keep]
            cb = cb - cb.mean()
            k = float((cb * yb).sum() / max(float((yb * yb).sum()), 1e-12))
            res.append(float((cb - k * yb).std() * 100.0))
        out[s] = (res[0], res[1])
    return out


def photo_chroma(photo: np.ndarray, roi: tuple, side: int) -> dict:
    """``chroma_split`` of the 3 x 3 skin crops ``side`` px wide inside ``roi`` (photo_stats.ROI): per scale and
    channel ("rg16", "bg16", ...) the crops' mean, min and max."""
    from . import photo_stats as F

    h, w = photo.shape[:2]
    sub = photo[int(roi[1] * h): int(roi[3] * h), int(roi[0] * w): int(roi[2] * w)]
    rows = [chroma_split(c) for c in F.photo_crops(sub, side, region=1.0)]
    out = {}
    for s in CHROMA_SCALES:
        for i, ch in enumerate(("rg", "bg")):
            v = np.array([r[s][i] for r in rows])
            out[f"{ch}{s}"] = (float(v.mean()), float(v.min()), float(v.max()))
    return out


def patch_chroma(kind: RF.Kind, mottle: dict | None = None, px: int = 288, seeds=(1, 2, 3, 4),
                 azimuths=(0.0, 90.0)) -> dict[str, float]:
    """``chroma_split`` of 6 mm colour patches of ``kind`` with the mottle values ``mottle`` (``skin_maps``
    REGION_LOOK keys), averaged over seeds and two light azimuths: the shipped relief shades it, so the shading
    removal acts on the patch as it does on the photo."""
    rows = []
    for s in seeds:
        h = RF.height(kind, 6.0, px=px, seed=s)
        alb = albedo(skin_values(kind, 6.0, seed=s, look=mottle), px, h)
        for az in azimuths:
            rows.append(chroma_split(shade(h, alb, 6.0, az)))
    return {f"{ch}{sc}": float(np.mean([r[sc][i] for r in rows])) for sc in CHROMA_SCALES
            for i, ch in enumerate(("rg", "bg"))}


def fit_mottle(target: dict, kind: RF.Kind = RF.KINDS["back_of_hand"], grid=None) -> dict:
    """The fine mottle octave (``MOTTLE_KEYS``) that brings the patch's ``patch_chroma`` to the photo's crop mean
    (``photo_chroma``): least squares on log ratios over a grid (two values, a few minutes; a bench tool)."""
    import itertools

    grid = grid or (np.round(np.arange(0.0, 1.01, 0.1), 2), np.round(np.arange(0.0, 1.01, 0.1), 2))
    best = None
    for mel, bl in itertools.product(*grid):
        got = patch_chroma(kind, dict(zip(MOTTLE_KEYS, (float(mel), float(bl)), strict=True)))
        err = float(sum(np.log(got[k] / target[k][0]) ** 2 for k in got))
        if best is None or err < best["err"]:
            best = {"err": err, "values": dict(zip(MOTTLE_KEYS, (float(mel), float(bl)), strict=True)), "patch": got}
    return best


__all__ = ["CHROMA_SCALES", "COARSE", "MOTTLE_KEYS", "Optics", "SUN_OF", "albedo", "chroma_split", "fit_mottle",
           "patch", "patch_chroma", "photo_chroma", "shade", "skin_values"]
