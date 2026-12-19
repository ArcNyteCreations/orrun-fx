"""FR4: the display transform. Scene-linear light to what a screen shows, for the viewport, previews and PNGs.

Clipping each channel at 1 (``metrics.to_srgb8``) turns bright saturated light into flat, hue-shifted patches: a
red lamp on skin goes orange then yellow then white at different places for each channel. The FR2 judges asked for
a filmic curve instead. This is **AgX** (Troy Sobotka's design, Blender's default view since 4.0), in the widely
used analytic form (Benjamin Wrensch's fit of the base contrast curve):

1. Rec.709 linear in, times ``2 ** exposure``.
2. Inset: a 3x3 matrix that pulls the primaries slightly toward white, so very bright saturated colours bleach
   toward white smoothly instead of skewing hue (the "notorious six" of per-channel curves).
3. Log2 encoding between -12.47393 and +4.026069 stops around middle grey 0.18 (16.5 stops of range).
4. The sigmoid contrast curve (a 6th-order polynomial fit of AgX's base curve).
5. Outset: the inverse inset matrix, then the 2.2 power to display-linear, then the sRGB encoding.

The EXR output is never touched: it stays scene-linear (``exr.py``). The curve is only for things people look at.
``view="standard"`` keeps the old clip for measurements that need the plain encoding (FLIP against Cycles uses
both images through the same transform, so it does not matter there).

Measured: mid grey 0.18 shows at 0.50 sRGB-encoded, 1.0 at 0.79, 16 at 0.996, so highlights roll off over four stops
above 1 instead of clipping at it; a bright red (4, 0.2, 0.05) shows as (253, 156, 132), bleached toward white
rather than clipped to pure red.
"""

from __future__ import annotations

import numpy as np

MIN_EV = -12.47393
MAX_EV = 4.026069
# row-vector form: rgb_out = rgb_in @ INSET (the GLSL source is column-major, so its listing reads the same)
INSET = np.array([[0.842479062253094, 0.0423282422610123, 0.0423756549057051],
                  [0.0784335999999992, 0.878468636469772, 0.0784336],
                  [0.0792237451477643, 0.0791661274605434, 0.879142973793104]])
OUTSET = np.array([[1.19687900512017, -0.0528968517574562, -0.0529716355144438],
                   [-0.0980208811401368, 1.15190312990417, -0.0980434501171241],
                   [-0.0990297440797205, -0.0989611768448433, 1.15107367264116]])
VIEWS = ("agx", "standard")  # the two this module computes itself; any OCIO view (ocio.VIEWS) goes through OCIO


def _contrast(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    x4 = x2 * x2
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232


def _srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def agx(img: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """Rec.709 scene-linear (..., 3) -> sRGB-encoded display values in [0, 1] through AgX."""
    x = np.asarray(img, dtype=np.float64) * 2.0**exposure
    x = np.maximum(x, 0.0) @ INSET
    x = np.log2(np.maximum(x, 1e-10))
    x = np.clip((x - MIN_EV) / (MAX_EV - MIN_EV), 0.0, 1.0)
    x = _contrast(x)
    x = np.maximum(x @ OUTSET, 0.0) ** 2.2  # back to display-linear
    return _srgb_encode(x)


def standard(img: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """The plain sRGB encoding, clipped at 1 (Blender's "Standard" view)."""
    return _srgb_encode(np.asarray(img, dtype=np.float64) * 2.0**exposure)


def to_display(img: np.ndarray, view: str = "agx", exposure: float = 0.0, display: str = "sRGB") -> np.ndarray:
    """Scene-linear Rec.709 -> display-encoded floats in [0, 1] through ``view``. AgX and Standard on an sRGB
    display are computed here (the same pictures as their OCIO views, tests/test_ocio.py); every other view or
    display goes through OpenColorIO (``ocio.to_display``)."""
    v = {"AgX": "agx", "Standard": "standard"}.get(view, view)
    if display == "sRGB" and v == "agx":
        return agx(img, exposure)
    if display == "sRGB" and v == "standard":
        return standard(img, exposure)
    from . import ocio  # noqa: PLC0415

    return ocio.to_display(img, view, exposure, display).astype(np.float64)


def to_display8(img: np.ndarray, view: str = "agx", exposure: float = 0.0, display: str = "sRGB") -> np.ndarray:
    """``to_display`` as 8-bit (for PNGs and the viewport's texture)."""
    return (to_display(img, view, exposure, display) * 255.0 + 0.5).astype(np.uint8)


__all__ = ["VIEWS", "agx", "standard", "to_display", "to_display8"]
