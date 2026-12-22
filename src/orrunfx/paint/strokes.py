# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint layers: recorded brush strokes, rasterised onto the brick texels on every cook.

A field has no fixed texel grid (a re-bake, an edit upstream or another ``detail`` makes new texels), so a paint
layer keeps what was painted, not the texels it landed on: each stroke is its dabs (``[x, y, z, radius, hardness,
flow]``, world metres, or rest space on a Character Body), the channel values it lays down, and how (erase, brush
tip, mirror planes). The cook turns the strokes into per-texel values and alpha (``rasterise``), stroke by stroke,
each stroke one coat (its dabs keep the most coverage, as ``splatchar.paint.layers.stroke_coverage``):

- paint: the stroke laid *over* the paint so far, ``alpha' = alpha + coverage * (1 - alpha)`` and
  ``value' = (value * alpha * (1 - coverage) + stroke value * coverage) / alpha'`` (faint old paint counts faintly);
- erase: ``alpha *= 1 - coverage`` on the stroke's channels (every channel when it names none).

Strokes are resolution free, seam free across facings and bricks (they live in 3D) and move with the shape
(``anchors``), which is what paint that follows edits and poses needs (docs/plans/field-painter.md, P4).

Layer JSON (the Field Paint node's stack): ``{"kind": "paint", "name", "opacity", "enabled", "blend", "masks",
"frames" (a body's rest frames, or absent), "strokes": [stroke, ...]}``; a stroke is ``{"dabs": [[...6]] or "d64":
base64 float32 rows of 6, "channels": {channel: value}, "erase", "tip", "seed", "mirror": "x"/"xz"/..., "origin",
"anchor": {"shape", "m", "s"}}``.
"""

from __future__ import annotations

import base64

import numpy as np

TIPS = ("round", "square", "spatter", "grain", "chalk")  # paint.slang ps_dabs tips
PAINTABLE = ("albedo", "roughness", "specular", "metal", "anisotropy", "emission", "height", "opacity", "coat")
WIDTH3 = ("albedo", "emission")
MAX_STROKES = 20_000


def encode_dabs(d: np.ndarray) -> str:
    """Dab rows (m, 6) as base64 float32: about half the characters of a JSON list."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(d, np.float32).reshape(-1, 6)).tobytes()).decode()


def dabs_of(stroke: dict) -> np.ndarray:
    """A stroke's dab rows (m, 6) float64 from either form."""
    if "d64" in stroke:
        raw = base64.b64decode(stroke["d64"])
        if len(raw) % 24:
            raise ValueError("a stroke's d64 is not whole rows of 6 float32")
        return np.frombuffer(raw, np.float32).reshape(-1, 6).astype(np.float64)
    d = np.asarray(stroke.get("dabs", []), np.float64)
    if d.size == 0:
        return np.zeros((0, 6))
    if d.ndim != 2 or d.shape[1] < 4:
        raise ValueError("dabs are rows [x, y, z, radius, hardness, flow]")
    if d.shape[1] < 6:  # hardness 0.5, flow 1 where left out
        d = np.concatenate([d, np.tile([0.5, 1.0][d.shape[1] - 4:], (len(d), 1))], 1)
    return d[:, :6]


def check_stroke(s, i: int = 0) -> None:
    """ValueError naming what is wrong with stroke ``s`` (before any GPU work)."""
    if not isinstance(s, dict):
        raise ValueError(f"stroke {i}: a stroke is a dict (dabs, channels, erase, tip, mirror)")
    d = dabs_of(s)
    if not np.isfinite(d).all():
        raise ValueError(f"stroke {i}: dabs must be finite numbers")
    if (d[:, 3] <= 0).any():
        raise ValueError(f"stroke {i}: a dab's radius must be above 0")
    ch = s.get("channels", {})
    if not isinstance(ch, dict):
        raise ValueError(f"stroke {i}: channels is a dict channel -> value")
    for c, v in ch.items():
        if c not in PAINTABLE:
            raise ValueError(f"stroke {i}: channel {c!r} isn't painted by brush (use {', '.join(PAINTABLE)})")
        a = np.asarray(v, np.float64).ravel()
        if a.size not in ((3, 1) if c in WIDTH3 else (1,)) or not np.isfinite(a).all():
            raise ValueError(f"stroke {i}: {c} is {'an rgb triple' if c in WIDTH3 else 'one number'}")
    if not ch and not s.get("erase"):
        raise ValueError(f"stroke {i}: a paint stroke needs channels (an erase stroke may name none)")
    if s.get("tip", "round") not in TIPS:
        raise ValueError(f"stroke {i}: tip is one of {', '.join(TIPS)}")
    m = s.get("mirror", "")
    if not isinstance(m, str) or any(a not in "xyz" for a in m):
        raise ValueError(f"stroke {i}: mirror is letters of x, y, z (or empty)")


def mirrored(d: np.ndarray, mirror: str, origin) -> np.ndarray:
    """The dabs and their mirror images across the planes through ``origin`` normal to each axis in ``mirror``
    (two axes: four copies, as Blender's and Substance's symmetry)."""
    out = d
    o = np.asarray(origin if origin is not None else (0.0, 0.0, 0.0), np.float64)
    for a in sorted(set(mirror)):
        k = "xyz".index(a)
        m = out.copy()
        m[:, k] = 2.0 * o[k] - m[:, k]
        out = np.concatenate([out, m])
    return out


def rasterise(samples, strokes: list, dab_map=None) -> tuple[dict, dict]:
    """(painted, alpha) per channel per sample of a paint layer's strokes. ``dab_map(stroke, dabs) -> dabs`` moves
    stored dabs to where the surface is now (anchors, a body's pose); None leaves them."""
    n = len(samples)
    painted: dict[str, np.ndarray] = {}
    alpha: dict[str, np.ndarray] = {}
    for s in strokes:
        d = dabs_of(s)
        if not len(d):
            continue
        # mirror in the space the stroke is stored in (rest on a body, the shape as it was), then move every copy
        d = mirrored(d, s.get("mirror", ""), s.get("origin"))
        if dab_map is not None:
            d = dab_map(s, d)
        rows = np.zeros((len(d), 8))
        rows[:, :6] = d
        rows[:, 6] = TIPS.index(s.get("tip", "round"))
        rows[:, 7] = int(s.get("seed", 0))
        cov = samples.coverage(rows)
        if not cov.any():
            continue
        chans = s.get("channels", {})
        if s.get("erase"):
            for c in (chans or list(alpha)):
                if c in alpha:
                    alpha[c] = alpha[c] * (1.0 - cov)
            continue
        for c, v in chans.items():
            w = 3 if c in WIDTH3 else 1
            val = np.asarray(v, np.float64).ravel()
            val = np.repeat(val, 3) if (w == 3 and val.size == 1) else val[:w]
            if c not in painted:
                painted[c] = np.zeros((n, w)) if w == 3 else np.zeros(n)
                alpha[c] = np.zeros(n)
            a = alpha[c]
            new = a + cov * (1.0 - a)
            old, add, div = a * (1.0 - cov), cov, np.where(new > 0.0, new, 1.0)
            if w == 3:
                old, add, div = old[:, None], add[:, None], div[:, None]
            painted[c] = np.where(div > 0.0, (painted[c] * old + val * add) / div, 0.0)
            alpha[c] = new
    return painted, alpha


def count_dabs(strokes: list) -> int:
    return int(sum(len(dabs_of(s)) for s in strokes))
