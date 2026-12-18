# SPDX-License-Identifier: GPL-3.0-or-later
"""D1 nail plates: size fitted to published nail measures, curvature checked, on the grown hand (no render).

- Jung et al. 2015 (Arch. Plast. Surg. 42(6); 300 Korean adults, 150 per sex): nail width (across the lateral
  grooves), length (fingertip to the proximal fold) and transverse radius (radius gauge on the plate's top) per
  finger, with each sex's hand length. Values quoted as published facts; the article text is CC BY-NC, its
  measured numbers are not a licensed dataset.
- Murdan et al. (Int. J. Cosmet. Sci.; 182 adults, 21-90): transverse radius per finger (radius gauge), the second
  curvature reference.

Our nail's visible outline is ``2 * NAIL_HALF_LENGTH * segment`` long and ``2 * NAIL_HALF_WIDTH * radius`` wide
(``regions.nails``); the two shares are fitted so every finger's width and length match Jung's means for the
member's sex, scaled by hand length (theirs to ours). The plate lies on the finger's own curve, so its transverse
radius is the finger's shape (D2), only measured here.
"""

from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Jung 2015, table 2 (mm, mean, SD): width, length, transverse radius; table 1: hand length (right/left mean)
JUNG_2015 = {
    "male": {"hand_length": 186.95, "width": ((15.2, 1.0), (12.3, 1.0), (12.6, 1.0), (11.7, 1.1), (9.8, 1.0)),
             "length": ((14.7, 1.0), (13.0, 1.0), (13.4, 1.0), (12.4, 1.1), (10.5, 0.9)),
             "radius": ((11.4, 1.3), (8.9, 1.2), (8.8, 1.2), (7.3, 1.0), (5.8, 0.9))},
    "female": {"hand_length": 174.95, "width": ((13.2, 1.1), (11.1, 1.1), (11.5, 1.1), (10.7, 0.9), (8.8, 0.8)),
               "length": ((14.6, 1.1), (12.1, 1.1), (12.6, 1.0), (11.8, 0.9), (9.8, 0.8)),
               "radius": ((9.6, 0.8), (7.4, 0.7), (7.3, 1.0), (6.8, 0.8), (5.2, 0.7))},
}
# Murdan, table II (mm, mean, SD; right hand of right-handed people; no hand length given)
MURDAN = {"male": ((13.2, 2.0), (11.2, 2.1), (10.7, 2.2), (8.7, 2.1), (6.8, 1.2)),
          "female": ((10.4, 1.8), (8.4, 1.9), (8.0, 1.7), (6.5, 1.5), (5.3, 0.9))}


def _mix(f, m, sex: float):
    s = float(np.clip(sex, 0.0, 1.0))
    return f + s * (m - f)


def targets(sex: float, hand_length_mm: float) -> dict[str, np.ndarray]:
    """Per finger (5,): Jung's width, length and radius (mean, SD) for ``sex`` (0 female .. 1 male), scaled by our
    hand length over theirs; Murdan's radius (mean, SD) for the sex, unscaled."""
    f, m = JUNG_2015["female"], JUNG_2015["male"]
    k = hand_length_mm / _mix(f["hand_length"], m["hand_length"], sex)
    out = {key: _mix(np.asarray(f[key]), np.asarray(m[key]), sex) * k for key in ("width", "length", "radius")}
    out["murdan_radius"] = _mix(np.asarray(MURDAN["female"]), np.asarray(MURDAN["male"]), sex)
    out["scale"] = np.array([k])
    return out


def transverse_radius(src, nl, span: float = 0.6, k: int = 15) -> float:
    """Radius (m) of the circle best fitting the skin's cross-section across the plate's middle (``span`` of the
    half width each side), as a radius gauge on the plate's top reads it (the plate follows the skin's curve)."""
    _u, v, w = nl.axes
    pts = []
    for x in np.linspace(-span * nl.half[1], span * nl.half[1], k):
        base = nl.centre + v * x
        lo, hi = -0.006, 0.004
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if src.distance((base + w * mid)[None])[0] < 0:
                lo = mid
            else:
                hi = mid
        pts.append((x, 0.5 * (lo + hi)))
    p = np.array(pts)
    a = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    cx, cy, c = np.linalg.lstsq(a, (p**2).sum(1), rcond=None)[0]
    return float(np.sqrt(c + cx**2 + cy**2))


def measure(src, side: str = "l", radius: bool = True) -> dict[str, np.ndarray]:
    """Per finger (5,), mm: the plate's visible width (2 x half width), its length from the proximal fold to the
    fingertip as Jung measured it (the outline, 2 x half length, plus the segment's last ``1 - NAIL_END`` between
    the outline's end and the tip; the free edge's ``overhang`` runs past the tip), and its transverse radius."""
    from orrunfx.character import regions as R

    by = {n.finger: n for n in R.nails(src) if n.side == side}
    w = np.array([2e3 * by[f].half[1] for f in FINGERS])
    seg = np.array([by[f].half[0] / R.NAIL_HALF_LENGTH for f in FINGERS])  # the last segment, base to skin tip
    ln = 1e3 * seg * (2.0 * R.NAIL_HALF_LENGTH + 1.0 - R.NAIL_END)
    out = {"width": w, "length": ln}
    if radius:
        out["radius"] = np.array([1e3 * transverse_radius(src, by[f]) for f in FINGERS])
    return out


def fit_shares(src, sex: float, hand_length_mm: float, rounds: int = 3) -> dict[str, float]:
    """``NAIL_HALF_LENGTH`` and ``NAIL_HALF_WIDTH`` fitted (weighted least squares in log size over the five
    fingers) so widths and lengths match ``targets``. The plate's centre moves with its length and the radius is
    measured there, so the fit is repeated ``rounds`` times on the re-measured hand."""
    from orrunfx.character import regions as R

    t = targets(sex, hand_length_mm)
    old = R.NAIL_HALF_LENGTH, R.NAIL_HALF_WIDTH
    try:
        for _ in range(rounds):
            m = measure(src, radius=False)
            for key, name in (("width", "NAIL_HALF_WIDTH"), ("length", "NAIL_HALF_LENGTH")):
                mu, sd = t[key][:, 0], t[key][:, 1]
                wgt = (mu / sd) ** 2  # a log error of e costs (e mu / sd)^2
                tip = 0.0 if key == "width" else m["length"] * (1.0 - R.NAIL_END) / (
                    2.0 * R.NAIL_HALF_LENGTH + 1.0 - R.NAIL_END)  # the outline-to-tip part the share doesn't scale
                corr = float(np.exp((wgt * np.log((mu - tip) / (m[key] - tip))).sum() / wgt.sum()))
                setattr(R, name, getattr(R, name) * corr)
        return {"NAIL_HALF_LENGTH": float(R.NAIL_HALF_LENGTH), "NAIL_HALF_WIDTH": float(R.NAIL_HALF_WIDTH)}
    finally:
        R.NAIL_HALF_LENGTH, R.NAIL_HALF_WIDTH = old


def check(src, sex: float, hand_length_mm: float) -> dict:
    """The shipped shares against the targets: z per finger of width, length, W/L, and radius (Jung and Murdan)."""
    t = targets(sex, hand_length_mm)
    m = measure(src)
    out = {}
    for key in ("width", "length", "radius"):
        out[key] = {"mm": np.round(m[key], 2).tolist(), "target": np.round(t[key][:, 0], 2).tolist(),
                    "z": np.round((m[key] - t[key][:, 0]) / t[key][:, 1], 2).tolist()}
    out["murdan_radius_z"] = np.round((m["radius"] - t["murdan_radius"][:, 0]) / t["murdan_radius"][:, 1], 2).tolist()
    out["w_over_l"] = np.round(m["width"] / m["length"], 3).tolist()
    return out
