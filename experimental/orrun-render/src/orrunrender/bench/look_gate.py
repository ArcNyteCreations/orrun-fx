"""Look gate: texture statistics of a render crop against a reference photo crop of the same subject and framing.

The judges' blind look rounds plateaued inside their own scoring noise (grown hand rounds 1-15, 2026-12-16/17;
verdict in judges/2026-12-17/hand-next-step). A render is now judged side by side with a matched reference crop, and
these numbers sit next to the judges' scores so a change can be measured:

- ``spectrum``: the radially averaged power spectrum of the luminance (mean removed, Hann window), as energy per
  octave band of spatial frequency and the log-log slope. Relief that is too regular shows as a peak in one band;
  relief that is too shallow or too deep shifts the bands' share against the photo's.
- ``orientation``: gradient-orientation histogram (structure tensor, gradient energy weighted) folded to 0..180
  degrees, and its coherence (0 = no preferred direction, 1 = all one way). Skin furrows run along Langer's lines,
  so a photo has a preferred direction where isotropic Worley cells have none.
- ``chroma``: the standard deviation of CIE a* and b* after a Gaussian low-pass at octave scales, i.e. how blotchy
  the colour is at each size (1-5 mm mottling shows in the coarse bands).

Absolute scale is unknown for most free photos, so crops are compared at matched framing (the same subject filling
the crop) and resampled to one size; the measures are ratios and shapes, not absolute frequencies.
"""

from __future__ import annotations

import numpy as np

SIZE = 512  # both crops are resampled to SIZE x SIZE before measuring
BANDS = 6  # octave bands of spatial frequency, from 2 cycles per crop up to Nyquist


def _resample(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    return np.asarray(Image.fromarray(a[..., :3]).resize((size, size), Image.LANCZOS), np.float64) / 255.0


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB-encoded floats (..., 3) in 0..1 to CIE Lab (D65)."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def spectrum(lum: np.ndarray, bands: int = BANDS) -> dict:
    """Share of luminance power per octave band (sums to 1) and the log-log slope of the radial power spectrum."""
    n = lum.shape[0]
    w = np.hanning(n)
    x = (lum - lum.mean()) * np.outer(w, w)
    p = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
    fy, fx = np.indices(p.shape) - n // 2
    r = np.hypot(fx, fy)
    edges = 2.0 ** np.arange(1, bands + 2)  # 2, 4, ... cycles per crop
    edges[-1] = n / 2
    e = np.array([p[(r >= edges[i]) & (r < edges[i + 1])].sum() for i in range(bands)])
    share = e / max(e.sum(), 1e-30)
    rr = np.arange(2, n // 2)
    prof = np.bincount(np.round(r).astype(int).ravel(), p.ravel())[2 : n // 2] / np.maximum(
        np.bincount(np.round(r).astype(int).ravel())[2 : n // 2], 1
    )
    ok = prof > 0
    slope = float(np.polyfit(np.log(rr[ok]), np.log(prof[ok]), 1)[0]) if ok.sum() > 4 else float("nan")
    return {"share": share, "slope": slope}


def orientation(lum: np.ndarray, bins: int = 18, sigma: float = 2.0) -> dict:
    """Gradient-orientation histogram (0..180 degrees, gradient energy weighted, sums to 1) and coherence."""
    from scipy.ndimage import gaussian_filter, sobel

    gx, gy = sobel(lum, 1), sobel(lum, 0)
    jxx, jyy, jxy = (gaussian_filter(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / np.maximum(tr, 1e-12)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    mag = gx * gx + gy * gy
    h, _ = np.histogram(ang, bins=bins, range=(0, 180), weights=mag)
    return {"hist": h / max(h.sum(), 1e-30), "coherence": float((coh * tr).sum() / max(tr.sum(), 1e-30))}


def chroma(lab: np.ndarray, scales=(1, 2, 4, 8, 16, 32)) -> dict:
    """Standard deviation of a* and b* over the crop after a Gaussian low-pass of each scale (pixels at SIZE)."""
    from scipy.ndimage import gaussian_filter

    a = np.array([float(gaussian_filter(lab[..., 1], s).std()) for s in scales])
    b = np.array([float(gaussian_filter(lab[..., 2], s).std()) for s in scales])
    return {"scales": list(scales), "a_std": a, "b_std": b}


def measure(img: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """All statistics of one crop (sRGB-encoded, uint8 or 0..1 floats). ``mask``: skin pixels (else the whole crop);
    pixels off the mask are filled with the mask's mean so the background adds no edges."""
    rgb = _resample(img)
    if mask is not None:
        from PIL import Image

        m = np.asarray(Image.fromarray(np.asarray(mask, np.uint8) * 255).resize((SIZE, SIZE)), np.float64) > 127
        rgb = np.where(m[..., None], rgb, rgb[m].mean(0))
    lab = srgb_to_lab(rgb)
    lum = lab[..., 0] / 100.0
    return {
        "spectrum": spectrum(lum),
        "orientation": orientation(lum),
        "chroma": chroma(lab),
        "mean_lab": lab.reshape(-1, 3).mean(0),
    }


def compare(render: dict, reference: dict) -> dict:
    """Distances between a render's statistics and a reference's (``measure`` results). Each is 0 for a match:
    ``bands`` total variation between band shares (0..1), ``slope`` difference of the spectrum slopes, ``orient``
    total variation between orientation histograms (0..1) and the coherence difference, ``chroma`` log2 ratio of the
    a*/b* blotchiness at each scale (positive: the render is blotchier)."""
    sr, sf = render["spectrum"], reference["spectrum"]
    orr, orf = render["orientation"], reference["orientation"]
    cr, cf = render["chroma"], reference["chroma"]
    return {
        "bands": float(0.5 * np.abs(sr["share"] - sf["share"]).sum()),
        "band_ratio": np.log2(np.maximum(sr["share"], 1e-9) / np.maximum(sf["share"], 1e-9)),
        "slope": float(sr["slope"] - sf["slope"]),
        "orient": float(0.5 * np.abs(orr["hist"] - orf["hist"]).sum()),
        "coherence": float(orr["coherence"] - orf["coherence"]),
        "chroma_a": np.log2(np.maximum(cr["a_std"], 1e-6) / np.maximum(cf["a_std"], 1e-6)),
        "chroma_b": np.log2(np.maximum(cr["b_std"], 1e-6) / np.maximum(cf["b_std"], 1e-6)),
    }


def report(render: dict, reference: dict) -> str:
    """A few lines for the judges' sheet."""
    c = compare(render, reference)
    f = ", ".join
    return "\n".join(
        [
            f"relief bands (2 cycles/crop .. Nyquist) log2 render/photo: {f(f'{x:+.2f}' for x in c['band_ratio'])}"
            f" (total variation {c['bands']:.2f})",
            f"spectrum slope: render {render['spectrum']['slope']:.2f}, photo {reference['spectrum']['slope']:.2f}",
            f"orientation: coherence render {render['orientation']['coherence']:.2f}, "
            f"photo {reference['orientation']['coherence']:.2f} (histogram TV {c['orient']:.2f})",
            f"colour blotchiness log2 render/photo, fine..coarse: a* {f(f'{x:+.2f}' for x in c['chroma_a'])}; "
            f"b* {f(f'{x:+.2f}' for x in c['chroma_b'])}",
        ]
    )


__all__ = ["BANDS", "SIZE", "chroma", "compare", "measure", "orientation", "report", "spectrum", "srgb_to_lab"]
