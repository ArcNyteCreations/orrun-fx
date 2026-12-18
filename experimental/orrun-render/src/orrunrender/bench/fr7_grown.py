# SPDX-License-Identifier: GPL-3.0-or-later
"""FR7 finger gate on the real grown hand: the posed grown hand in film mode against free reference photos.

Plan: docs/plans/fr7-grown-finger-gate.md (owner made it an rc.1 blocker 2026-12-18). The capsule rows of
``bench.fr7`` (skin vs Mitsuba, hair vs Cycles) prove the renderer is right; this part asks whether the grown hand
LOOKS real:

- **The hand**: the family founder's grown left hand (``orrunfx.character.grown_hand``: bones, measured skin
  field, C1 stores with the C2 detail recipe, nails) posed relaxed through its C3 shell (``GrownHandPose``), lit
  like the grown hand's film rounds (overcast HDRI + one softbox, 100 mm macro at f/11).
- **Vellus only where it grows** (owner 2026-12-18 03:37 UTC; midphalangeal hair studies: the distal segments and
  pads never carry hair, the proximal segment does in most but not all people): the back of the hand and the
  forearm, stopping at the knuckles. ``proximal_phalanx=True`` adds the proximal finger segments (a per-character
  trait, off by default). Grown on the rest store and carried through the shell (``carry_strands``), so hair
  follows the pose.
- **Photo envelope**: each shot is matched to one of the three Commons photos (``PHOTOS``). ``look_gate.measure``
  runs on many crops of the photo; the photo's own crop-to-crop spread, widened by ``MARGIN`` (with a floor per
  statistic, ``FLOOR``), is the pass envelope for the render's centre crop: luminance power per octave band, the
  spectrum slope, orientation coherence and the a*/b* blotchiness at coarse scales. Photo scale: the fingertip
  photo is scaled by its ridge period (adult epidermal ridge breadth about 0.47 mm); the other two have no scale,
  so the render is compared at ``SWEEP`` scales (0.5-2x) and the best one counts (reported).

Colour is reported, not gated here: the photos have no grey card, and the renderer's skin colour is gated against
Mitsuba on the capsule (``fr7.finger_skin``) while the skin model is fitted to the NIST spectra.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import look_gate as LG

# relaxed hand: every finger curls a little (MCP, PIP, DIP degrees); no shell tet folds in it (checked on the CPU)
RELAXED = {f"{f}{k}": a for f in ("index", "middle", "ring", "pinky") for k, a in zip((1, 2, 3), (20.0, 35.0, 15.0))}
RIDGE_MM = 0.47  # adult fingertip epidermal ridge breadth (about 0.43 female to 0.50 male; Cummins & Midlo)
VELLUS_PER_CM2 = 20.0  # vellus on the back of the hand; no free published number for the hand: judged on the photo
SHELL_REACH = -0.075  # the pose shell covers the forearm from this far up (hand frame, m; C3's own: -0.034)
SHELL_IN, SHELL_OUT = 0.0035, 0.003  # its depth under and height over the skin (C3: 2 and 2 mm): room for the field
# where the sheet could not be fitted onto it
DORSAL_PAD = 0.006  # the back-of-hand store's finest level reaches this far past its box (m)
VELLUS_KEEP = 0.9  # the posed hair must keep at least this share of the hairs asked for
LIFT_TOL_DEG = 10.0  # a posed hair leaves the skin within this many degrees of its rest lift (half the 22 deg lift;
# where the pose stretches or shears skin the angle really changes: a 40 deg bent test finger shears it ~7 deg)
STOP_AT_KNUCKLES = 0.002  # hair stops this far short of the knuckle (MCP) line, m
# Unknown photo scale (the two photos carry no ruler, and the framing guess ``Shot.photo_frame`` was made without
# measuring them): one octave either way in sixth-octave steps (band shares shift visibly at a quarter octave). The
# bar is that ONE scale matches every statistic at once; the best scale is reported, so a pass at the sweep's end
# shows. Scales whose crop leaves fewer than MIN_CROPS photo crops are skipped (no spread, floors only).
SWEEP = tuple(2.0 ** (k / 6.0) for k in range(-6, 7))
RIDGE_PROMINENCE = 3.0  # the ridge peak must stand this many times over the band's median power per log frequency
RIDGE_SWEEP = (
    0.88,
    0.94,
    1.0,
    1.06,
    1.12,
)  # the fingertip photo is scaled by its ridges: only the ridge breadth spread
MARGIN = 0.25  # the photo envelope widened by this share of its own range on each side ...
FLOOR = {"band": 0.02, "slope": 0.15, "coherence": 0.05, "chroma": 0.35}  # ... and at least this much
CHROMA_SCALES = (4, 8, 16, 32)  # a*/b* blotchiness compared at these low-pass scales (px of the 512 crop)
CROPS = 9  # photo crops per scale
MIN_CROPS = 4  # a scale whose crop is too big for the grid (one centred crop: no spread to measure) is skipped (a 3 x 3 grid over the in-focus middle)

# The in-focus skin of each photo, (x0, y0, x1, y1) as shares of its width and height (fingertips: the middle
# finger's pad, not the cloth or the finger edges; back of hand: the dorsum right of the knuckle crease; close-up:
# the sharp band). Picked by eye once by the relief-fit thread (bench/relief_fit.py ROI); envelopes come only from
# crops inside it: over the whole photo, 6 of 9 fingertip crops held edges, background or cloth weave.
ROI = {
    "fingertips": (0.12, 0.33, 0.52, 0.62),
    "light_skin_hair": (0.35, 0.33, 0.95, 0.75),
    "skin_closeup": (0.2, 0.32, 0.95, 0.85),
}
CROP_MM = 6.0  # the matched skin frame: render and photo crops show this much skin (a pad holds it; 15 mm runs off)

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


@dataclass
class Shot:
    """One gate shot: which photo it is matched to, the render's frame width (m) and how the photo is scaled
    (``ridges``: by its ridge period; else ``photo_frame``, the share of the photo's short side the render frame
    shows at nominal scale, swept by ``SWEEP``)."""

    name: str
    photo: str
    frame: float
    photo_frame: float = 0.5
    ridges: bool = False
    hair: bool = False


# frames narrow enough that the 6 mm skin crop samples at least as finely as the photo's (fingertip photo ~72 px/mm;
# at 22 mm and 768 px the crop was 210 px against the photo's 432, and coarse sampling alone lifts coherence
# 0.56 -> 0.73 on a CPU relief patch). photo_frame keeps each photo's old physical scale (0.5 of the short side
# was the 30 mm and 10 mm frames).
SHOTS = (
    Shot("back_of_hand", "light_skin_hair", 0.012, 0.2, hair=True),
    Shot("fingertip_pad", "fingertips", 0.009, ridges=True),
    Shot("skin_closeup", "skin_closeup", 0.008, 0.4, hair=True),
)
FINE_ENOUGH = 0.9  # the render crop must have at least this share of the matched photo crop's pixels across


# -- the photo envelope ---------------------------------------------------------------------------------------------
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


CHROMA_SPLIT_SCALES = (16, 32)  # low-pass scales (px of the look gate's 512 crop; 0.19 and 0.37 mm on a 6 mm frame)
GLINT_PCT = 95.0  # pixels above this luminance percentile (highlights, whitened by the sheen) are left out


def chroma_split(img: np.ndarray, scales=CHROMA_SPLIT_SCALES) -> dict[int, tuple[float, float]]:
    """The skin's own colour unevenness in a crop (display 0..1 or uint8): per low-pass scale, the standard deviation
    (percent) of log(R/G) and log(B/G) of the linear colour after the part that follows log luminance is regressed
    out (shading and furrow shadow tint the colour with the light; the raw a*/b* spread is mostly a lighting
    statistic), the brightest ``100 - GLINT_PCT`` % left out. A light's colour and brightness shift log chromaticity
    by a constant, so the photo's unknown light and white balance drop out. Reported next to the raw chroma stats,
    not gated (suggested by the relief thread; its fits were fitted on this measure)."""
    from scipy.ndimage import gaussian_filter

    a = LG._resample(np.asarray(img, np.float64) / (255.0 if np.asarray(img).dtype == np.uint8 else 1.0))
    lin = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92) + 1e-4
    lg = np.log(lin)
    y = np.log(lin @ np.array([0.2126, 0.7152, 0.0722]))
    keep = y < np.percentile(y, GLINT_PCT)
    out = {}
    for sc in scales:
        yb = gaussian_filter(y, sc)[keep]
        yb = yb - yb.mean()
        res = []
        for c in (lg[..., 0] - lg[..., 1], lg[..., 2] - lg[..., 1]):
            cb = gaussian_filter(c, sc)[keep]
            cb = cb - cb.mean()
            k = float((cb * yb).sum() / max(float((yb * yb).sum()), 1e-12))
            res.append(float((cb - k * yb).std() * 100.0))
        out[sc] = (res[0], res[1])
    return out


def _chroma_cols(vals: dict) -> dict:
    return {f"{ch}{sc}": round(v[i], 3) for sc, v in vals.items() for i, ch in enumerate(("rg", "bg"))}


def _floor(key: str) -> float:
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
        pad = max(MARGIN * (hi - lo), _floor(key))
        env[key] = (lo - pad, hi + pad)
    return env


def judge(render: dict[str, float], env: dict[str, tuple[float, float]]) -> dict:
    """Which statistics of the render fall outside the envelope, and by how much."""
    out = {}
    for key, (lo, hi) in env.items():
        v = render.get(key)
        if v is None or not np.isfinite(v) or not (np.isfinite(lo) and np.isfinite(hi)):
            out[key] = {"value": v, "lo": lo, "hi": hi, "off": None}
        elif v < lo or v > hi:
            out[key] = {
                "value": round(v, 4),
                "lo": round(lo, 4),
                "hi": round(hi, 4),
                "off": round(v - lo if v < lo else v - hi, 4),
            }
    return out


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


def in_roi(photo: np.ndarray, roi: tuple | None) -> np.ndarray:
    """The photo's in-focus skin (``ROI``), or all of it."""
    if roi is None:
        return photo
    h, w = photo.shape[:2]
    return photo[int(roi[1] * h) : int(roi[3] * h), int(roi[0] * w) : int(roi[2] * w)]


def render_crop(render: np.ndarray, shot: Shot) -> np.ndarray:
    """The render's centre square showing ``CROP_MM`` of skin (the camera aims at the shot's skin)."""
    h, w = render.shape[:2]
    rc = int(min(h, w) * min(CROP_MM / (shot.frame * 1e3), 1.0))
    return render[(h - rc) // 2 : (h + rc) // 2, (w - rc) // 2 : (w + rc) // 2]


def compare_shot(render: np.ndarray, photo: np.ndarray, shot: Shot, roi: tuple | None = None) -> dict:
    """The render's ``CROP_MM`` skin crop against the envelope of photo crops inside ``roi`` at each scale; the best
    scale (fewest statistics out, then the smallest total miss) counts."""
    r_crop = render_crop(render, shot)
    rs = stats(r_crop)
    mean_lab = [round(float(x), 2) for x in LG.measure(r_crop)["mean_lab"]]  # reported, not gated (no grey card)
    short = min(photo.shape[:2])  # photo_frame is a share of the whole photo's short side
    skin = in_roi(photo, roi)
    share = min(CROP_MM / (shot.frame * 1e3), 1.0)
    if shot.ridges:
        try:
            period = ridge_period_px(skin, region=0.9)
        except ValueError as e:
            return {"render": {k: round(v, 4) for k, v in rs.items()}, "error": str(e), "pass": False}
        mm_px = RIDGE_MM / period
        nominal = shot.frame * share * 1e3 / mm_px  # the render crop's width in photo px
        scales, base = RIDGE_SWEEP, {"ridge_period_px": round(period, 2), "photo_mm_per_px": round(mm_px, 5)}
    else:
        nominal = short * shot.photo_frame * share
        scales, base = SWEEP, {}
    rows = []
    for s in scales:
        side = int(round(nominal * s))
        if side < 64:
            continue
        crops = photo_crops(skin, side, region=1.0 if roi is not None else 0.7)
        if len(crops) < MIN_CROPS:  # a crop too big for the grid: the envelope would be the floors alone
            continue
        env = envelope([stats(c) for c in crops])
        out = judge(rs, env)
        miss = sum(abs(v["off"]) if v["off"] is not None else 1e3 for v in out.values())
        rows.append(
            {
                "scale": s,
                "crop_px": int(min(side, *skin.shape[:2])),
                "crops": len(crops),
                "out": out,
                "miss": round(float(miss), 4),
            }
        )
    if not rows:
        return {**base, "error": "photo too small for every scale", "pass": False}
    best = min(rows, key=lambda r: (len(r["out"]), r["miss"]))
    # shading-removed colour unevenness (percent, reported): the render's against the photo crops' mean and range
    pc = [chroma_split(c) for c in photo_crops(skin, best["crop_px"], region=1.0 if roi is not None else 0.7)]
    cs_r = _chroma_cols(chroma_split(r_crop))
    cs_p = {}
    for sc in CHROMA_SPLIT_SCALES:
        for i, ch in enumerate(("rg", "bg")):
            v = np.array([q[sc][i] for q in pc])
            cs_p[f"{ch}{sc}"] = [round(float(v.mean()), 3), round(float(v.min()), 3), round(float(v.max()), 3)]
    # a render sampled coarser than the photo reads smoother and more ordered than it is: not a fair comparison
    fine = r_crop.shape[0] >= FINE_ENOUGH * best["crop_px"]
    return {
        **base,
        "render": {k: round(v, 4) for k, v in rs.items()},
        "mean_lab": mean_lab,
        "chroma_split": {"render": cs_r, "photo_mean_min_max": cs_p},
        "render_crop_px": int(r_crop.shape[0]),
        "fine_enough": bool(fine),
        "best": best,
        "scales": [{"scale": r["scale"], "out": len(r["out"]), "miss": r["miss"]} for r in rows],
        "pass": not best["out"] and fine,
    }


# -- vellus where it grows, carried by the pose ---------------------------------------------------------------------
def vellus_region(src, side: str = "l", proximal_phalanx: bool = False):
    """``region(p) -> bool`` for rest-world points: the back of the hand and the forearm up to ``STOP_AT_KNUCKLES``
    short of the knuckle (MCP) line, not on the thumb's segments; with ``proximal_phalanx`` the fingers' proximal
    segments too (up to the PIP line)."""
    fingers = ("index", "middle", "ring", "pinky")
    mcp = np.mean([src.joint(f"{side}_{f}1") for f in fingers], 0)
    pip = np.mean([src.joint(f"{side}_{f}2") for f in fingers], 0)
    wrist = src.joint(f"{side}_wrist")
    along = mcp - wrist
    along /= np.linalg.norm(along)
    back = -np.asarray(src.palm_normal(side), np.float64)  # the palm normal points out of the palm
    centre = 0.5 * (wrist + mcp)
    stop = (pip - mcp) @ along - STOP_AT_KNUCKLES if proximal_phalanx else -STOP_AT_KNUCKLES
    t0, t1 = src.joint(f"{side}_thumb2"), src.joint(f"{side}_thumb_null")

    def region(p):
        p = np.asarray(p, np.float64)
        d = t1 - t0
        u = np.clip(((p - t0) @ d) / (d @ d), 0.0, 1.0)
        near_thumb = np.linalg.norm(p - (t0 + u[:, None] * d), axis=1) < 0.011
        return ((p - centre) @ back > 0.0) & ((p - mcp) @ along < stop) & ~near_thumb

    return region


def region_area(points, faces, region) -> float:
    """Area (m^2) of the rest sheet's triangles whose centre lies in ``region``."""
    v = np.asarray(points, np.float64)
    f = np.asarray(faces, np.int64)
    c = v[f].mean(1)
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return float(a[region(c)].sum())


def carry_strands(st, shell):
    """Strands grown on the rest store, posed: every point of a curve moves with the affine map of the shell tet
    holding its root (a vellus hair is shorter than a tet is wide, so one map per hair keeps it straight-rooted
    and at its lift angle to the posed skin). Curves whose root no tet holds are dropped. Returns (posed strands,
    kept curve mask)."""
    from ..strands import Strands

    counts = np.asarray(st.counts, np.int64)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    roots = st.points[start]
    tid, _b = shell.locate(roots, shell.rest_shell)
    keep = tid >= 0
    R = shell.rest_shell[shell.tets[tid[keep]]]  # (k, 4, 3)
    P = shell.posed_shell[shell.tets[tid[keep]]]
    Er = np.transpose(R[:, 1:] - R[:, :1], (0, 2, 1))  # columns = edges
    Ep = np.transpose(P[:, 1:] - P[:, :1], (0, 2, 1))
    M = Ep @ np.linalg.inv(Er)
    curve = np.repeat(np.arange(len(counts)), counts)
    k_of = np.full(len(counts), -1)
    k_of[keep] = np.arange(int(keep.sum()))
    pts_keep = keep[curve]
    k = k_of[curve[pts_keep]]
    q = st.points[pts_keep] - R[k, 0]
    posed = np.einsum("nij,nj->ni", M[k], q) + P[k, 0]
    out = Strands(posed, counts[keep], st.widths[pts_keep], st.hair[keep], basis=st.basis, name=st.name)
    return out, keep


def _lift_deg(first, normal) -> np.ndarray:
    """Angle (degrees) between each hair's first segment and the skin's tangent plane at its root."""
    u = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-30)
    n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    return np.degrees(np.arcsin(np.clip((u * n).sum(1), -1.0, 1.0)))


def vellus_checks(rest, posed, shell, sdf_rest, requested: int | None = None, h: float = 2e-5) -> dict:
    """The posed hair against the skin it grew on. ``sdf_rest(p)``: the skin's signed distance at rest-world
    points. Checks: as many hairs as asked for (``requested``; at least ``VELLUS_KEEP`` of them, none dropped for a
    root the shell doesn't hold), each root maps back (``to_rest``) onto the zero of the rest skin, every point past
    the first segment maps back outside the skin (a point the shell doesn't hold fails: the shell reaches 3 mm over
    the skin, past any vellus), and each hair leaves the posed skin at the angle it left the rest skin
    (``LIFT_TOL_DEG``; the posed normal is the rest normal carried by the root tet's map, ``M^-T n``)."""
    counts = np.asarray(posed.counts, np.int64)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    root_back = shell.to_rest(posed.points[start])
    ok = np.isfinite(root_back).all(1)
    root_off = np.abs(sdf_rest(root_back[ok])) if ok.any() else np.zeros(0)
    mask = np.ones(len(posed.points), bool)
    mask[start] = False
    mask[np.minimum(start + 1, len(mask) - 1)] = False  # the first point past the root may still sit within a cell
    back = shell.to_rest(posed.points[mask])
    held = np.isfinite(back).all(1)
    d = sdf_rest(back[held]) if held.any() else np.zeros(0)
    # lift angle: rest normal = the rest skin's gradient at the rest root; posed = carried by the root tet's map
    rcounts = np.asarray(rest.counts, np.int64)
    rstart = np.concatenate([[0], np.cumsum(rcounts)[:-1]]).astype(np.int64)
    lift_err = np.zeros(0)
    if len(rcounts) == len(counts) and len(counts):
        r0, r1 = rest.points[rstart], rest.points[rstart + 1]
        e = np.eye(3) * h
        n_rest = np.stack([sdf_rest(r0 + e[k]) - sdf_rest(r0 - e[k]) for k in range(3)], 1)
        tid, _b = shell.locate(r0, shell.rest_shell)
        good = tid >= 0
        R = shell.rest_shell[shell.tets[np.maximum(tid, 0)]]
        P = shell.posed_shell[shell.tets[np.maximum(tid, 0)]]
        M = np.transpose(P[:, 1:] - P[:, :1], (0, 2, 1)) @ np.linalg.inv(np.transpose(R[:, 1:] - R[:, :1], (0, 2, 1)))
        n_posed = np.einsum("nji,nj->ni", np.linalg.inv(M), n_rest)  # M^-T n
        p0, p1 = posed.points[start], posed.points[start + 1]
        lift_err = np.abs(_lift_deg(p1 - p0, n_posed) - _lift_deg(r1 - r0, n_rest))[good]
    n_ok = requested is None or (len(counts) > 0 and len(counts) >= VELLUS_KEEP * requested)
    row = {
        "hairs": int(len(counts)),
        "requested": requested,
        "roots_unmapped": int((~ok).sum()),
        "root_off_skin_um_max": round(float(root_off.max(initial=0.0)) * 1e6, 2),
        "points_inside_skin": int((d < 0).sum()),
        "points_off_shell": int((~held).sum()),
        "lift_change_deg_max": round(float(lift_err.max(initial=0.0)), 2),
    }
    row["pass"] = bool(
        len(counts) > 0
        and n_ok
        and ok.all()
        and root_off.max(initial=0.0) <= 10e-6
        and held.all()
        and (d >= 0).all()
        and len(lift_err) == len(counts)
        and lift_err.max(initial=0.0) <= LIFT_TOL_DEG
    )
    return row


# -- the hand -------------------------------------------------------------------------------------------------------
@dataclass
class GrownScene:
    gs: object
    cp: object  # GrownHandPose, posed RELAXED
    hand: object  # the back of the hand's hero store (0.25 mm, wrist to past the PIP joints) and its frame
    xf_h: np.ndarray
    tip: object  # the index fingertip's hero store and its frame
    xf_t: np.ndarray
    tip_plate: tuple  # the index nail (plate, free edge), in the hand frame
    box_h: tuple = ()  # the back-of-hand store's box (local to ``xf_h``): its finest level ends DORSAL_PAD past it
    info: dict = field(default_factory=dict)


def build(log=print) -> GrownScene:
    """Grow the founder's left hand, bake its stores and pose it relaxed through its shell (CPU, a few minutes)."""
    import importlib.util
    import sys

    if importlib.util.find_spec("splatchar") is None:  # the bench venv installs the renderer and src/ only
        sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "packages" / "splatchar" / "src"))
    from orrunfx.character import grown_bench, recipe_maps as RM, stores as S  # noqa: PLC0415
    from orrunfx.character import grown_hand as G  # noqa: PLC0415

    from ..shell import ShellMap
    from . import c2_recipe as C2

    t = time.time()
    src = grown_bench.founder()
    src.seed = 0
    model = G.grow_member_hand(src)
    gs = G.grown_source(src, model)
    gs.seed = 0
    # the shell reaches further up the forearm than C3's (SHELL_REACH): the back-of-hand store's bricks run ~5 cm
    # past its box there (the coarse levels' band), and the renderer refuses a store the shell doesn't hold
    cp = G.GrownHandPose.for_model(
        gs,
        model,
        reach=SHELL_REACH,
        inner=SHELL_IN,
        outer=SHELL_OUT,
        shell_map=ShellMap,
        fit_field=True,
        fit_check=_no_depth,
    )
    cp.pose(G.source_world(gs, model, G.hand_maps(model, RELAXED)))
    info = {"pose": cp.shell.check(), "grow_pose_s": round(time.time() - t, 1)}
    if info["pose"]["inverted"] or info["pose"]["folded"]:
        raise ValueError(f"relaxed pose folds the shell: {info['pose']}")
    t = time.time()
    rs = RM.recipe_source(gs)
    xf_t, box_t = C2.fingertip_box(gs)
    tip = C2.fingertip_store(gs, rs, xf_t, box_t)
    xf_h, _box = S.hero_regions(gs)["hand_l"]
    xf_h = np.asarray(xf_h, np.float64)
    nls = S.nails(gs)
    # the back of the hand at the hero cell, veins and recipe on: a box over the middle of the back of the hand
    # (the shots' frames), well short of the finger clefts, where neighbouring fingers thin the pose shell to
    # nothing (the store's bricks still run a few cm past the box: the coarse levels' band)
    wrist, mcp = gs.joint("l_wrist"), np.mean([gs.joint(f"l_{f}1") for f in ("index", "middle", "ring", "pinky")], 0)
    loc = S._inverse(xf_h, np.array([0.7 * wrist + 0.3 * mcp, 0.2 * wrist + 0.8 * mcp]))
    box_d = (loc.min(0) - 0.016, loc.max(0) + 0.016)
    hand = dorsal_store(gs, rs, xf_h, box_d, nls)
    index = [n for n in nls if n.side == "l" and n.finger == "index"]
    tip_plate = tuple(S.nails_store(gs, "l", index, xf_h, part=k) for k in ("plate", "edge"))
    info["bake_s"] = round(time.time() - t, 1)
    log(f"fr7 grown: {json.dumps(info)}")
    return GrownScene(gs, cp, hand, xf_h, tip, np.asarray(xf_t, np.float64), tip_plate, box_d, info)


def dorsal_store(gs, rs, xf, box, nls, pad: float = None):
    """The back of the hand's hero store (``stores.skin_store`` with veins and the C2 recipe), its finest level
    cropped to ``box`` + ``pad``: the coarse levels' band carries the bricks centimetres past the box, out to the
    finger clefts and thumb web, where neighbouring skin thins the pose shell to nothing and the renderer would
    refuse the store. Past the crop the coarser levels still hold the skin (out of every shot's frame)."""
    from orrunfx.character import stores as S  # noqa: PLC0415
    from orrunfx.character.recipe_maps import bake_recipe_tiles  # noqa: PLC0415
    from orrunfx.unified import bricks as B  # noqa: PLC0415

    cell = S.CELLS["hero"]
    st = B.BrickStore.from_distance(S.skin_distance(gs, "hand_l", xf, nls), box, cell, edges=None, name="hand_l")
    pad = DORSAL_PAD if pad is None else pad
    L = st.levels[0]
    centre = st.origin + (L.coord.astype(np.float64) + 0.5) * B.BRICK * cell
    keep = np.all((centre >= np.asarray(box[0]) - pad) & (centre <= np.asarray(box[1]) + pad), axis=1)
    st.levels[0] = B.Level(L.coord[keep], L.sdf[keep])
    S.bake_skin_tiles(gs, st, xf, box, S.TILE_R["hero"], None, nls, S.veins(gs, int(gs.seed)), codec="f16")
    bake_recipe_tiles(gs, rs, st, xf, box, "hero")
    return st


def _no_depth(points, tris):
    """Sheet vertices whose shell would have no depth or height (``shell.auto_thickness``): two skins touching."""
    from ..shell import auto_thickness, vertex_normals

    h_in, h_out = auto_thickness(points, tris, vertex_normals(points, tris), SHELL_IN, SHELL_OUT)
    return (h_in <= 0) | (h_out <= 0)


def _affine(xf):
    A = np.eye(4)
    A[:3, :4] = np.asarray(xf, np.float64).reshape(3, 4)
    return A


def hand_vellus(g: GrownScene, bs, proximal_phalanx: bool = False, seed: int = 7, log=print):
    """Vellus on the rest hand store (``bs``, the hand's BrickSet), carried into the pose. Returns (posed strands,
    report row)."""
    from ..strands import vellus

    region = vellus_region(g.gs, proximal_phalanx=proximal_phalanx)
    cp = g.cp
    if g.box_h:  # hair grows on the store's finest level only: count the area it covers
        lo, hi = (np.asarray(b, np.float64) for b in g.box_h)

        def on_store(p, lo=lo - DORSAL_PAD, hi=hi + DORSAL_PAD):
            q = (np.asarray(p, np.float64) - g.xf_h[:3, 3]) @ g.xf_h[:3, :3]
            return np.all((q >= lo) & (q <= hi), axis=1)
    else:

        def on_store(p):
            return np.ones(len(p), bool)

    area = region_area(cp.surface.points, cp.surface.faces, lambda p: region(p) & on_store(p))
    count = max(int(round(VELLUS_PER_CM2 * area * 1e4)), 1)
    rest = vellus(bs, count, seed=seed, matrix=g.xf_h, region=region, flow=tuple(_hand_flow(g.gs)))
    posed, keep = carry_strands(rest, cp.shell)
    Ai = np.linalg.inv(_affine(g.xf_h))

    def sdf(p):
        q = p @ Ai[:3, :3].T + Ai[:3, 3]
        return bs.sample(q, 0)

    row = {
        "area_cm2": round(area * 1e4, 2),
        "per_cm2": VELLUS_PER_CM2,
        **vellus_checks(rest, posed, cp.shell, sdf, requested=count),
        "dropped_unheld_roots": int((~keep).sum()),
        "proximal_phalanx": proximal_phalanx,
    }
    log(f"fr7 grown vellus: {json.dumps(row)}")
    return posed, row


def _hand_flow(src, side: str = "l"):
    """Hair on the back of the hand lies toward the fingers and the little-finger side (the hair stream there)."""
    w, m = src.joint(f"{side}_wrist"), src.joint(f"{side}_middle1")
    along = (m - w) / np.linalg.norm(m - w)
    ulnar = src.joint(f"{side}_pinky1") - src.joint(f"{side}_index1")
    ulnar -= along * (ulnar @ along)
    ulnar /= max(np.linalg.norm(ulnar), 1e-12)
    f = along + 0.4 * ulnar
    return f / np.linalg.norm(f)


def macro_fstop(fov_deg: float, focal_mm: float = 100.0, n: float = 11.0) -> float:
    """The renderer's f-number giving a real ``focal_mm`` macro lens at f/``n`` its aperture: the renderer takes its
    focal length from the field of view on a 36 mm sensor (``Camera.focal_mm``) and its lens radius as f / (2 N)."""
    f_cam = 18.0 / np.tan(np.radians(fov_deg) / 2.0)
    return float(f_cam * n / focal_mm)


def cameras(g: GrownScene, px: int):
    """Each shot's camera (posed world): a 100 mm macro at f/11 about 18 cm off, looking along the posed skin normal
    (tilted) at the shot's skin point, framing ``Shot.frame``."""
    from ..scene import Camera

    src, sh = g.gs, g.cp.shell
    pn = np.asarray(src.palm_normal("l"), np.float64)
    wrist, mcp = src.joint("l_wrist"), np.mean([src.joint(f"l_{f}1") for f in ("index", "middle", "ring")], 0)
    j3, tip = src.joint("l_index3"), src.joint("l_index_null")
    along = (mcp - wrist) / np.linalg.norm(mcp - wrist)
    aims = {  # rest-world points a little off the skin, pushed onto it below
        "back_of_hand": (0.35 * wrist + 0.65 * mcp) - pn * 0.03,
        "skin_closeup": (0.55 * wrist + 0.45 * mcp) - pn * 0.03,
        "fingertip_pad": 0.5 * (j3 + tip) + pn * 0.02,
    }
    verts, nrm = sh.rest, sh.normals_of(sh.rest)
    out = {}
    for shot in SHOTS:
        k = int(np.argmin(np.linalg.norm(verts - aims[shot.name], axis=1)))
        target = sh.to_posed(verts[k][None] + nrm[k][None] * 1e-5)[0]
        posed_n = sh.normals_of(sh.posed)[k]
        d = -(posed_n + 0.35 * along)  # look a little up the hand: light grazes the relief
        d /= np.linalg.norm(d)
        dist = 0.18
        fov = 2.0 * np.degrees(np.arctan(0.5 * shot.frame / dist))
        # the renderer's lens: focal length (mm) from the field of view on a 36 mm sensor, radius = f / (2 N); a
        # 100 mm macro at f/11 has an aperture radius of 100 / 22 = 4.5 mm: N here gives the same radius
        fstop = macro_fstop(fov)
        up = np.cross(d, np.cross(along, d))
        up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-9 else along
        out[shot.name] = Camera(
            position=tuple(target - d * dist),
            target=tuple(target),
            up=tuple(up),
            fov_deg=fov,
            width=px,
            height=px,
            fstop=fstop,
        )
    return out


def render_shots(
    g: GrownScene,
    out: Path,
    px: int,
    spp: int,
    chunk: int = 4,
    only=None,
    hair: bool = True,
    env_map: Path | None = None,
    log=print,
) -> dict:
    """Film renders of the posed hand for each shot, written as ``<shot>.npy`` (linear sRGB) and ``<shot>.png``
    (AgX display). Returns per-shot timings and the vellus row."""
    from ..display import to_display
    from ..principled import Principled
    from ..scene import Scene
    from ..skin import PRESETS
    from ..slang.film import FilmRenderer
    from . import c2_recipe as C2

    out.mkdir(parents=True, exist_ok=True)
    for shot in SHOTS:  # never measure a shot an earlier run left behind
        (out / f"{shot.name}.npy").unlink(missing_ok=True)
    rows: dict = {}
    cams = cameras(g, px)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bs_hand = C2.to_render(g.hand, tmp / "hand")
        bs_tip = C2.to_render(g.tip, tmp / "tip")
        tip_nails = [C2.to_render(p, tmp / f"tipnail{k}") for k, p in enumerate(g.tip_plate)]
        rows["coverage"] = {
            n: {
                k: v
                for k, v in g.cp.shell.coverage(b, x, samples=20000).items()
                if k in ("samples", "outside", "overlap", "ok")
            }
            for n, b, x in (("hand", bs_hand, g.xf_h), ("tip", bs_tip, g.xf_t))
        }
        strands, rows["vellus"] = hand_vellus(g, bs_hand, log=log) if hair else (None, None)
        for shot in SHOTS:
            if only and shot.name not in only:
                continue
            cam = cams[shot.name]
            s = Scene(camera=cam, max_bounces=12)
            if env_map is not None:
                s.set_env_map(env_map, strength=0.25)
            _softbox(s, cam)
            skin = s.add_material(
                albedo=(0.8, 0.6, 0.5),
                skin=PRESETS["fair"],
                bsdf=Principled(roughness=0.5, ior=1.44, coat_weight=0.25, coat_roughness=0.3, coat_ior=1.44),
            )
            nail = s.add_material(
                albedo=(0.93, 0.85, 0.82),
                name="nail",
                bsdf=Principled(
                    roughness=0.3,
                    ior=1.55,
                    transmission_weight=0.35,
                    thin_walled=True,
                    coat_weight=1.0,
                    coat_roughness=0.12,
                ),
            )
            edge = s.add_material(albedo=(0.95, 0.93, 0.9), name="nail_edge", bsdf=Principled(roughness=0.75))
            if shot.name == "fingertip_pad":  # the hero store carries the fingertip; the hand store the rest
                s.add_field("tip", bs_tip, skin, matrix=g.xf_t, shell=g.cp.shell)
                s.add_field("tip_nail", tip_nails[0], nail, matrix=g.xf_h, shell=g.cp.shell)
                s.add_field("tip_edge", tip_nails[1], edge, matrix=g.xf_h, shell=g.cp.shell)
            else:
                s.add_field("hand", bs_hand, skin, matrix=g.xf_h, shell=g.cp.shell)
                if shot.hair and strands is not None:
                    s.add_strands(strands)
            t = time.time()
            # guides from the film samples' own first hits: the separate first-hit pass lost the device on Windows
            # (VK_ERROR_DEVICE_LOST, run 50234396264)
            r = FilmRenderer(s, guides=True)
            try:
                r.render(spp, seed=1, chunk=chunk)
                img = np.asarray(r.image("srgb"), np.float64)
                try:
                    den = np.asarray(r.denoised("srgb"), np.float64)
                except Exception as e:  # noqa: BLE001 - no denoiser: the raw shot is measured
                    log(f"fr7 grown {shot.name}: denoise failed: {type(e).__name__}: {e}")
                    den = None
            finally:
                r.close()
            use = den if den is not None else img
            lin = np.maximum(np.nan_to_num(use), 0.0)
            np.save(out / f"{shot.name}.npy", lin.astype(np.float32))
            from PIL import Image

            Image.fromarray((np.clip(to_display(lin), 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                out / f"{shot.name}.png"
            )
            rows[shot.name] = {
                "seconds": round(time.time() - t, 1),
                "denoised": den is not None,
                "non_finite": int((~np.isfinite(img)).sum()),
            }
            log(f"fr7 grown {shot.name}: {json.dumps(rows[shot.name])}")
    return rows


def _softbox(s, cam) -> None:
    """One 60 x 40 cm softbox up and to the side of the camera (the grown hand film rounds' key, 15 W)."""
    tgt = np.asarray(cam.target, np.float64)
    key = np.asarray(cam.position, np.float64) - tgt
    key /= np.linalg.norm(key)
    up = np.asarray(cam.up, np.float64)
    side = np.cross(key, up)
    side /= np.linalg.norm(side)
    p = tgt + 0.6 * (key + 0.9 * side + 0.7 * up)
    s.add_lamp(
        "area",
        power=15.0,
        color=(1.0, 0.98, 0.95),
        position=tuple(p),
        size=(0.6, 0.4),
        rotation=_look_quat(tgt - p),
        name="softbox",
    )


def _look_quat(d):
    """Unit quaternion (w, x, y, z) turning local -Z onto direction ``d`` (lamps shine along -Z)."""
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    z = np.array([0.0, 0.0, -1.0])
    c = float(z @ d)
    if c < -1 + 1e-9:
        return (0.0, 1.0, 0.0, 0.0)
    a = np.cross(z, d)
    q = np.array([1.0 + c, *a])
    return tuple(q / np.linalg.norm(q))


def compare(out: Path, photos: dict[str, np.ndarray], log=print) -> dict:
    """Each written shot against its photo's envelope; also writes ``<shot>-photo.png`` (the best-scale photo crop)
    for the blind A/B page."""
    from PIL import Image

    from ..display import to_display

    rows = {}
    for shot in SHOTS:
        f = out / f"{shot.name}.npy"
        if not f.exists():
            rows[shot.name] = {"error": "no render", "pass": False}
            continue
        if shot.photo not in photos:
            rows[shot.name] = {"error": f"no photo {shot.photo}", "pass": False}
            continue
        img = to_display(np.load(f).astype(np.float64))
        ph = photos[shot.photo]
        row = compare_shot(np.clip(img, 0, 1), ph, shot, ROI.get(shot.photo))
        if "best" in row:
            crop = np.clip(render_crop(img, shot), 0, 1)
            Image.fromarray((crop * 255 + 0.5).astype(np.uint8)).resize((512, 512), Image.LANCZOS).save(
                out / f"{shot.name}-crop.png"
            )
            c = photo_crops(in_roi(ph, ROI.get(shot.photo)), row["best"]["crop_px"], n=1)[0]
            Image.fromarray(np.asarray(c, np.uint8)).resize((512, 512), Image.LANCZOS).save(
                out / f"{shot.name}-photo.png"
            )
        row["credit"] = PHOTOS[shot.photo][1]
        rows[shot.name] = row
        log(
            f"fr7 grown {shot.name} vs {shot.photo}: pass {row['pass']}, out {list(row.get('best', {}).get('out', {}))}"
        )
    return rows


def _fetch_patiently(fetch, url: str, dst: Path, log=print, waits=(30, 90, 240), sleep=None) -> Path:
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
            log(f"fr7 grown: {Path(url).name}: HTTP {e.code}, retry in {wait:.0f} s")
            sleep(wait)
    raise AssertionError("unreachable")


def load_photos(fetch, cache: Path, log=print) -> dict[str, np.ndarray]:
    """The reference photos as uint8 arrays (``fetch(url, path)`` downloads once into ``cache``); a photo that won't
    download is left out (its shot then fails)."""
    from PIL import Image

    got = {}
    for name, (url, _credit) in PHOTOS.items():
        try:
            p = _fetch_patiently(fetch, url, cache / Path(url).name, log)
            got[name] = np.asarray(Image.open(p).convert("RGB"), np.uint8)
        except Exception as e:  # noqa: BLE001 - reported as the shot's error
            log(f"fr7 grown: photo {name}: {type(e).__name__}: {e}")
    return got


def hdri(fetch, cache: Path) -> Path:
    """The grown hand film rounds' overcast HDRI world (component ``hdri-overcast``): installed, else fetched and
    checked against its sha256."""
    import hashlib
    import tomllib

    from .. import envmap

    p = envmap.default_hdri()
    if p is not None:
        return p
    root = Path(__file__).resolve().parents[5]
    comps = tomllib.loads((root / "src" / "orrunfx" / "components" / "components.toml").read_text("utf-8"))
    f = next(c for c in comps["component"] if c["id"] == "hdri-overcast")["files"][0]
    dst = fetch(f["url"], cache / f["path"])
    if hashlib.sha256(dst.read_bytes()).hexdigest() != f["sha256"]:
        dst.unlink()
        raise ValueError("hdri-overcast: sha256 mismatch")
    return dst


def run(out: Path, quick: bool, fetch, cache: Path, log=print) -> dict:
    """The whole part: build, render, compare. ``quick``: tiny renders (smoke test; the comparison still runs)."""
    px, spp = (96, 4) if quick else (int(os.environ.get("FR7_GROWN_PX", "768")), 64)
    d = out / "finger_grown"
    g = build(log)
    try:
        env_map = hdri(fetch, cache)
    except Exception as e:  # noqa: BLE001 - the softbox alone still lights it; reported
        log(f"fr7 grown: no HDRI world ({type(e).__name__}: {e})")
        env_map = None
    rows = render_shots(g, d, px, spp, env_map=env_map, log=log)
    rows["hdri"] = env_map is not None
    photos = load_photos(fetch, cache, log)
    rows["photo"] = compare(d, photos, log)
    rows["build"] = g.info
    return rows


def gate_rows(row) -> list[str]:
    """What breaks the bar in a ``run`` result (empty: pass)."""
    if not isinstance(row, dict) or not row or row.get("error"):
        return [f"finger grown: {row.get('error') if isinstance(row, dict) else 'no result'}"]
    bad = []
    v = row.get("vellus")
    if not isinstance(v, dict) or not v.get("pass"):
        bad.append(f"finger grown vellus: {v}")
    for shot in SHOTS:
        rr = row.get(shot.name)
        if isinstance(rr, dict) and rr.get("denoised") is False:  # 64 raw samples: noise reads as fine relief
            bad.append(f"finger grown {shot.name}: not denoised (OIDN missing), its texture numbers mean nothing")
        r = (row.get("photo") or {}).get(shot.name)
        if not isinstance(r, dict):
            bad.append(f"finger grown {shot.name}: no comparison")
        elif r.get("fine_enough") is False:
            bad.append(
                f"finger grown {shot.name}: render crop {r.get('render_crop_px')} px is coarser than the photo's "
                f"{(r.get('best') or {}).get('crop_px')} px (narrow the frame or raise FR7_GROWN_PX)"
            )
        elif not r.get("pass"):
            out = (r.get("best") or {}).get("out")
            bad.append(
                f"finger grown {shot.name} vs {shot.photo}: {r.get('error') or sorted(out or {})} outside the "
                f"photo envelope"
            )
    return bad
