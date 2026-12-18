"""D1 relief fit: the skin relief recipe's look values fitted to texture statistics of the Commons photos, no render.

docs/plans/data-fitted-hand-d1.md, scope 3. The shipped relief (``orrunfx.character.recipe_maps`` values ->
``orrunrender.recipe`` heights, the same functions the renderer is tested against) is made on a flat patch of skin
and shaded with a plain directional light, and its luminance crop is measured with the look gate's statistics
(``bench.look_gate``: octave band shares, spectrum slope, orientation coherence). The photos' crops give the
target: their crop-to-crop spread, the FR7 envelope (``fr7_grown.envelope``).

The photos have no scale bar and unknown light, so:

- statistics are shapes and ratios (band shares, slope, coherence), not absolute depth: absolute depth stays
  with the literature values (ridge height, skin Ra);
- the photo's scale is a nuisance: a set of scales is swept (``fr7_grown.SWEEP``) and each candidate is scored at
  its best scale; the fingertip photo is scaled by its ridges;
- light: one directional light at 40 degrees elevation; its azimuth is a nuisance too (eight tried, the best
  kept), since band shares and coherence depend on where the light comes from.

Photo statistics are measured once (``measure_photos``, downloads the photos) and saved with the fitted file, so
the gate (``gate``) needs no download. Fit on two photos, check on the third (rotated).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import look_gate as LG

PX = 256  # patch side, pixels (the look gate resamples crops to its SIZE)
LIGHT_ELEVATION = 40.0
LIGHT_AZIMUTHS = tuple(float(a) for a in range(0, 360, 45))  # the photo's light is unknown: each is tried
STATS = ("band1", "band2", "band3", "band4", "band5", "slope", "coherence", "patchy8", "patchy32")
# band0 (crop-scale shading) is left out: it is the photo's light and form, not relief
SWEEP = tuple(2.0 ** (k / 4.0) for k in range(-8, 5))  # photo scales tried against a nominal frame


@dataclass(frozen=True)
class Kind:
    """A patch of skin: its region weights (``recipe_maps`` names), friction ridges or not, and the frame's width
    (mm) at the photo's nominal scale."""

    name: str
    weights: dict
    frame_mm: float
    ridges: bool = False


KINDS = {
    "back_of_hand": Kind("back_of_hand", {"hand": 1.0}, 6.0),
    "skin_closeup": Kind("skin_closeup", {}, 6.0),
    "fingertip": Kind("fingertip", {"hand": 1.0, "fingertip": 1.0, "palm": 1.0}, 6.0, ridges=True),
}
PHOTO_OF = {"back_of_hand": "light_skin_hair", "skin_closeup": "skin_closeup", "fingertip": "fingertips"}
# the in-focus skin of each photo, (x0, y0, x1, y1) as shares of its width and height, picked by eye once
# (fingertips: the middle finger's pad, not the cloth; back of hand: the dorsum right of the knuckle crease;
# close-up: the sharp band). Crops are taken only inside it.
ROI = {"fingertips": (0.12, 0.33, 0.52, 0.62), "light_skin_hair": (0.35, 0.33, 0.95, 0.75),
       "skin_closeup": (0.2, 0.32, 0.95, 0.85)}


def _weights(kind: Kind, m: int) -> dict:
    from orrunfx.character.regions import REGIONS

    w = {r: np.zeros(m) for r in REGIONS}
    w["nail_fold"] = np.zeros(m)
    for k, v in kind.weights.items():
        w[k] = np.full(m, float(v))
    return w


def height(kind: Kind, size_mm: float, px: int = PX, seed: int = 7, look: dict | None = None,
           ridge_look: dict | None = None) -> np.ndarray:
    """Relief height (mm, <= 0) on a ``px`` x ``px`` grid ``size_mm`` wide, flat skin facing +z, with the recipe's
    look values (``RELIEF_LOOK`` / ``RIDGE_LOOK`` overridden by ``look`` / ``ridge_look``). Langer's lines run along
    x; ridges (friction skin) run along x too, gently bowed."""
    from orrunfx.character import recipe_maps as RM

    from .. import recipe as R

    old_r, old_g = dict(RM.RELIEF_LOOK), dict(RM.RIDGE_LOOK)
    try:
        RM.RELIEF_LOOK.update(look or {})
        RM.RIDGE_LOOK.update(ridge_look or {})
        g = (np.arange(px) + 0.5) / px * size_mm
        x, y = np.meshgrid(g, g)
        p_mm = np.stack([x.ravel() + 3.1, y.ravel() + 5.3, np.zeros(px * px)], 1)  # off the lattice origin
        pts = p_mm * 1e-3
        n = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
        w = _weights(kind, len(pts))
        fr = np.full(len(pts), 1.0 if kind.ridges else 0.0)
        dens, size = RM.pore_values(w, fr, 0.0)
        rdep, rcell = RM.relief_values(pts, w, fr, 0.0, seed)
        rdep, rcell = np.clip(rdep, 0.0, 0.1), np.clip(rcell, 0.2, 1.0)
        a = RM.anisotropy(w, 0.0)
        t = np.tile([1.0, 0.0, 0.0], (len(pts), 1))
        h = R.h_relief(p_mm, rdep, rcell, t, a)
        crest = np.ones(len(pts))
        if kind.ridges:
            depth = RM.ridge_depth(pts, fr, RM.RIDGE_DEPTH_MM, seed)
            yy = p_mm[:, 1] + 0.04 * (p_mm[:, 0] - 0.5 * size_mm - 3.1) ** 2  # bowed ridges
            phi = 2 * np.pi * yy / RM.RIDGE_BREADTH_MM
            h = h + R.h_ridge(depth, phi)
            crest = R.smoothstep(*R.CREST, 0.5 * (1 + np.cos(phi)))
        h = h + R.h_pores(p_mm, n, dens, size) * crest
        return h.reshape(px, px)
    finally:
        RM.RELIEF_LOOK.clear()
        RM.RELIEF_LOOK.update(old_r)
        RM.RIDGE_LOOK.clear()
        RM.RIDGE_LOOK.update(old_g)


def shade(h: np.ndarray, size_mm: float, azimuth: float, elevation: float = LIGHT_ELEVATION) -> np.ndarray:
    """Lambert shading (0..1, sRGB-encoded grey, (px, px, 3)) of a height field under one directional light."""
    d = size_mm / h.shape[0]
    gy, gx = np.gradient(h, d)
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    az, el = np.radians(azimuth), np.radians(elevation)
    lv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    lin = 0.05 + 0.6 * np.clip(n @ lv, 0.0, None)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.repeat(srgb[..., None], 3, -1)


def patchiness(lum: np.ndarray, window: float) -> float:
    """How uneven the relief's contrast is over the crop: the coefficient of variation of the fine detail's energy
    (luminance minus a 2 px blur, squared) averaged over Gaussian windows of ``window`` px (at the look gate's
    SIZE). Even relief gives a low value; deep furrows in patches a high one. Light-independent to first order."""
    from scipy.ndimage import gaussian_filter

    d = lum - gaussian_filter(lum, 2.0)
    e = gaussian_filter(d * d, window)
    m = 2 * int(window)  # drop the border the window reaches past
    e = e[m:-m, m:-m]
    return float(e.std() / max(e.mean(), 1e-12))


def stats_of(img: np.ndarray) -> dict[str, float]:
    m = LG.measure(img)
    out = {f"band{i}": float(v) for i, v in enumerate(m["spectrum"]["share"])}
    out["slope"] = float(m["spectrum"]["slope"])
    out["coherence"] = float(m["orientation"]["coherence"])
    lum = LG.srgb_to_lab(LG._resample(img))[..., 0] / 100.0
    out["patchy8"] = patchiness(lum, 8.0)
    out["patchy32"] = patchiness(lum, 32.0)
    return out


def _downsample(img: np.ndarray, side: int) -> np.ndarray:
    from PIL import Image

    if side >= img.shape[0]:
        return img
    a = (np.clip(img, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    return np.asarray(Image.fromarray(a).resize((side, side), Image.BOX), np.float64) / 255.0


def patch_stats(kind: Kind, size_mm: float, sides=(None,), **kw) -> list[list[dict[str, float]]]:
    """``STATS`` of the shaded patch per photo crop side in ``sides`` (pixels: the patch is box-filtered down to
    it first, so it is sampled as the photo crop is; None keeps it) and per light azimuth (``LIGHT_AZIMUTHS``)."""
    h = height(kind, size_mm, **kw)
    imgs = [shade(h, size_mm, az) for az in LIGHT_AZIMUTHS]
    return [[stats_of(im if side is None else _downsample(im, int(round(side)))) for im in imgs] for side in sides]


def loss(kind: Kind, targets: dict[str, dict], **kw) -> tuple[float, str, dict[str, float]]:
    """The patch scored against a photo's targets at each scale (sampled as that scale's crops) and light azimuth:
    the best pair's largest |z| over ``STATS`` (1 = on the envelope's edge), its "scale@azimuth" key and its z per
    statistic."""
    keys = list(targets)
    sts = patch_stats(kind, kind.frame_mm, sides=[targets[k]["side_px"] for k in keys], **kw)
    best = (np.inf, "", {})
    for key, per_light in zip(keys, sts, strict=True):
        env = targets[key]["envelope"]
        for az, st in zip(LIGHT_AZIMUTHS, per_light, strict=True):
            z = {k: (st[k] - env[k][0]) / env[k][1] for k in STATS}
            lo = float(max(abs(v) for v in z.values()))
            if lo < best[0]:
                best = (lo, f"{key}@{az:.0f}", z)
    return best


# -- photo targets --------------------------------------------------------------------------------------------------
def photo_targets(photo: np.ndarray, kind: Kind, roi: tuple | None = None) -> dict[str, dict]:
    """Per photo scale (``SWEEP``, or the ridge scale for friction skin): the crop envelope of ``STATS`` (centre,
    half width) over a 3 x 3 grid of crops inside ``roi`` (shares of the photo; default all of it) whose side shows
    ``kind.frame_mm`` at that scale. Nominal scale: the frame is a fifth of the photo's short side (a hand-held
    macro shows ~3 cm of hand); the fingertip photo's is fixed by its ridge period (``fr7_grown.ridge_period_px``)."""
    from . import fr7_grown as F

    short = min(photo.shape[:2])
    if roi is not None:
        h, w = photo.shape[:2]
        photo = photo[int(roi[1] * h): int(roi[3] * h), int(roi[0] * w): int(roi[2] * w)]
    out = {}
    if kind.ridges:
        from orrunfx.character.recipe_maps import RIDGE_BREADTH_MM

        mm_px = RIDGE_BREADTH_MM / F.ridge_period_px(photo, region=0.9)
        scales = {"ridge": kind.frame_mm / mm_px}
    else:
        scales = {f"{s:.3f}": short * 0.2 * s for s in SWEEP}
    for key, side in scales.items():
        crops = F.photo_crops(photo, int(round(side)), region=1.0 if roi is not None else 0.7)
        if len(crops) < F.MIN_CROPS:
            continue
        rows = [stats_of(c) for c in crops]
        env = {}
        for k in STATS:
            v = np.array([r[k] for r in rows])
            lo, hi = float(v.min()), float(v.max())
            pad = max(F.MARGIN * (hi - lo), F._floor(k))
            env[k] = (0.5 * (lo + hi), 0.5 * (hi - lo) + pad)
        out[key] = {"side_px": float(side), "crops": len(crops), "envelope": env}
    return out


# -- the gate ---------------------------------------------------------------------------------------------------------
Z_MAX = 1.5  # largest |z| at the best scale and light; the shipped relief scores 0.6-1.04 against a synthetic photo of itself (seed spread), flat skin 8.8
# What the shipped relief scored against the real photos when D1 measured it (2026-12-18, 3840 px Commons copies).
# Back of hand is inside Z_MAX; the close-up (band3, coherence) and the fingertip (band2, patchiness) are not, and
# no relief value moves them in: the photo statistics barely constrain the look values (``sensitivity``), so D1
# does not refit relief from them. The target stays Z_MAX; the test holds these as a floor so the relief can't
# drift further from the photos, and the miss goes to D3 (render-based fit) on the board.
D1_MEASURED = {"back_of_hand": 1.36, "skin_closeup": 1.71, "fingertip": 1.82}
DRIFT = 0.15  # seed and photo-copy (thumbnail vs original) spread allowed above D1_MEASURED


def gate(photos: dict[str, np.ndarray], seed: int = 7) -> dict[str, dict]:
    """The shipped relief against each photo's crop envelope (``photos``: ``fr7_grown.PHOTOS`` names -> uint8
    arrays): per kind, the best scale, its loss, each statistic's z (0 at the envelope's centre, +-1 at its edge)
    and pass when every |z| <= ``Z_MAX`` (the target), no_worse when it is within ``DRIFT`` of ``D1_MEASURED``."""
    out = {}
    for kind_name, photo_name in PHOTO_OF.items():
        kind = KINDS[kind_name]
        tg = photo_targets(photos[photo_name], kind, ROI[photo_name])
        lo, key, z = loss(kind, tg, seed=seed)
        out[kind_name] = {"photo": photo_name, "scale": key, "max_z": round(lo, 3),
                          "z": {k: round(float(v), 2) for k, v in z.items()}, "pass": bool(lo <= Z_MAX),
                          "no_worse": bool(lo <= D1_MEASURED[kind_name] + DRIFT)}
    return out


def sensitivity(kind: Kind, targets: dict[str, dict], values: dict[str, tuple], base: dict | None = None,
                seeds=(1, 2)) -> dict[str, list]:
    """Which look values the photo statistics can pin down: the loss (mean over ``seeds``) with each value of
    ``values`` set in turn (others at ``base``). A value whose whole range stays inside the envelope (loss <= 1)
    is not fixed by the photos. Slow (minutes): a bench tool, not a CI test."""
    base = dict(base or {})
    out = {}
    for name, vals in values.items():
        out[name] = [(v, round(float(np.mean([loss(kind, targets, seed=s, look={**base, name: v})[0]
                                              for s in seeds])), 3)) for v in vals]
    return out
