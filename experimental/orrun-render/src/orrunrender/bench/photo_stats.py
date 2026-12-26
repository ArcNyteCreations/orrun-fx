# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics of real skin in reference photos: what the skin relief and colour are measured against.

``look_gate.measure`` runs on several crops of a photo's in-focus skin (``ROI``); their crop-to-crop spread, widened by
``MARGIN`` (at least ``FLOOR``), is the envelope skin has to fall in (``relief_fit``, ``skin_patch``). The photos carry
no ruler: the fingertip one is scaled by its ridge period, the others over a set of scales (``SWEEP``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import look_gate as LG

# one octave either way in sixth-octave steps (band shares shift visibly at a quarter octave)
SWEEP = tuple(2.0 ** (k / 6.0) for k in range(-6, 7))
RIDGE_PROMINENCE = 3.0  # the ridge peak must stand this many times over the band's median power per log frequency
MARGIN = 0.25  # the photo envelope widened by this share of its own range on each side ...
FLOOR = {"band": 0.02, "slope": 0.15, "coherence": 0.05, "chroma": 0.35}  # ... and at least this much
CHROMA_SCALES = (4, 8, 16, 32)  # a*/b* blotchiness compared at these low-pass scales (px of the 512 crop)
CROPS = 9  # photo crops per scale
MIN_CROPS = 4  # a scale whose crop is too big for the grid (one centred crop: no spread to measure) is skipped

# The in-focus skin of each photo, (x0, y0, x1, y1) as shares of its width and height (fingertips: the middle finger's
# pad, not the cloth or the finger edges; back of hand: the dorsum right of the knuckle crease; close-up: the sharp band)
ROI = {
    "fingertips": (0.12, 0.33, 0.52, 0.62),
    "light_skin_hair": (0.35, 0.33, 0.95, 0.75),
    "skin_closeup": (0.2, 0.32, 0.95, 0.85),
}

PHOTOS = {  # Wikimedia Commons (orrun-fx/characters/reference-photos.md); urls from the Commons API
    "fingertips": (
        "https://upload.wikimedia.org/wikipedia/commons/b/b3/Fingertips_macro.jpg",
        "notfrancois (Flickr), CC BY 2.0",
    ),
    "skin_closeup": (
        "https://upload.wikimedia.org/wikipedia/commons/5/5f/Human_skin_close-up.jpg",
        "Montavius Howard via Pixabay, CC0",
    ),
    "light_skin_hair": (
        "https://upload.wikimedia.org/wikipedia/commons/6/64/Light_skin_and_hair.jpg",
        "Helena Paffen, CC BY-SA 3.0",
    ),
}


def stats(img: np.ndarray) -> dict[str, float]:
    """The gated statistics of one crop (sRGB-encoded) as named scalars."""
    m = LG.measure(img)
    out = {f"band{i}": float(v) for i, v in enumerate(m["spectrum"]["share"])}
    out["slope"] = float(m["spectrum"]["slope"])
    out["coherence"] = float(m["orientation"]["coherence"])
    sc = list(m["chroma"]["scales"])
    for s in CHROMA_SCALES:
        if s in sc:
            k = sc.index(s)
            out[f"chroma_a{s}"] = float(np.log2(max(m["chroma"]["a_std"][k], 1e-6)))
            out[f"chroma_b{s}"] = float(np.log2(max(m["chroma"]["b_std"][k], 1e-6)))
    return out


def floor(key: str) -> float:
    for k, v in FLOOR.items():
        if key.startswith(k):
            return v
    return 0.0


def envelope(samples: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Per statistic: the photo crops' min..max widened by ``MARGIN`` of the range, at least ``FLOOR``."""
    env = {}
    for key in samples[0]:
        v = np.array([s[key] for s in samples], np.float64)
        lo, hi = float(v.min()), float(v.max())
        pad = max(MARGIN * (hi - lo), floor(key))
        env[key] = (lo - pad, hi + pad)
    return env


def photo_crops(photo: np.ndarray, side: int, n: int = CROPS, region: float = 0.7) -> list[np.ndarray]:
    """``n`` square crops ``side`` px wide on a grid over the middle ``region`` of the photo (the in-focus part);
    one centred crop when they don't fit."""
    h, w = photo.shape[:2]
    side = int(min(side, h, w))
    rh, rw = int(h * region), int(w * region)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    g = int(round(np.sqrt(n)))
    if side >= min(rh, rw) or g < 2:
        cy, cx = (h - side) // 2, (w - side) // 2
        return [photo[cy : cy + side, cx : cx + side]]
    ys = np.linspace(y0, y0 + rh - side, g).astype(int)
    xs = np.linspace(x0, x0 + rw - side, g).astype(int)
    return [photo[y : y + side, x : x + side] for y in ys for x in xs]


def ridge_period_px(photo: np.ndarray, region: float = 0.4) -> float:
    """The dominant ridge period (px) in the middle of a fingertip photo: the peak of its radially averaged
    luminance power spectrum between 3 and 80 px periods."""
    h, w = photo.shape[:2]
    side = int(min(h, w) * region)
    c = photo[(h - side) // 2 : (h + side) // 2, (w - side) // 2 : (w + side) // 2]
    a = np.asarray(c, np.float64)
    a = a / 255.0 if a.max() > 1.5 else a
    y = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    n = y.shape[0]
    win = np.outer(np.hanning(n), np.hanning(y.shape[1]))
    p = np.abs(np.fft.fftshift(np.fft.fft2((y - y.mean()) * win))) ** 2
    fy, fx = np.indices(p.shape)
    r = np.hypot(fy - p.shape[0] // 2, fx - p.shape[1] // 2).round().astype(int)
    prof = np.bincount(r.ravel(), p.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    k = np.arange(len(prof))
    sel = (k >= n / 80.0) & (k <= n / 3.0)
    prof_w = prof * k  # power per log frequency: the ridge peak stands out of the 1/f fall-off
    band = prof_w[sel]
    i = int(np.argmax(band))
    if band[i] < RIDGE_PROMINENCE * float(np.median(band)):
        raise ValueError(
            f"no clear ridge period in the fingertip photo (peak {band[i] / np.median(band):.2f}x the median)"
        )
    return float(n / k[sel][i])


def fetch_patiently(fetch, url: str, dst: Path, log=print, waits=(30, 90, 240), sleep=None) -> Path:
    """``fetch`` again after a pause when the host rate-limits (Wikimedia answers 429 to back-to-back downloads; run
    50365211256 lost one photo so), honouring Retry-After up to 5 minutes. A cached file is never re-fetched."""
    import time
    import urllib.error

    sleep = sleep or time.sleep
    for i in range(len(waits) + 1):
        try:
            return fetch(url, dst)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or i == len(waits):
                raise
            ra = e.headers.get("Retry-After") if e.headers is not None else None
            wait = min(float(ra), 300.0) if ra and str(ra).isdigit() else waits[i]
            log(f"photos: {Path(url).name}: HTTP {e.code}, retry in {wait:.0f} s")
            sleep(wait)
    raise AssertionError("unreachable")
