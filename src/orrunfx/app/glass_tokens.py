# SPDX-License-Identifier: GPL-3.0-or-later
"""One Gamma glass material for both painters: the Vulkan viewport's GPU glass and the Qt style (reskin).

The colours stay in ``theme.TOKENS`` (and the Light appearance's overrides), so a theme or appearance change
reaches both painters at once. This module adds the numbers only a renderer needs (blur, bevel, refraction band,
glint, text atlas) and turns token strings into linear-light floats for the GPU and QColors for Qt.

Spec: project files judges/2026-12-15/stack/glass-look/SUMMARY.md (owner chose the GPU glass, 2026-12-15).
- live half-res dual-Kawase blur, scissored to glass, every frame; cached while the frame is still
- scene-lit rim and bevel; luminance probe smoothed + quantised so it never shimmers; glass never turns light
- refraction only in a 2-4 px rim band; one static corner glint; SDF anti-aliased chamfers; no bloom/glow/noise/motion
- dark text bed whose opacity follows the backdrop's luminance (contrast test over white, black, grey, bright fluid)
- one top-left cut, no radius, no shadow, device-pixel-snapped lines (Qt and GPU alike)
- text: hinted glyphs at the exact device pixel size from the same font files as Qt; SDF only >= SDF_MIN_PX or rotated

Owners: the viewport thread owns this file; the Qt reskin imports it. Change a value only with both in step.
"""

from __future__ import annotations

import re

# --- geometry (logical px; multiply by the device pixel ratio) -----------------------------------------------------
CUT = 10  # the one top-left corner cut of a panel ("chamfer" token); buttons use CUT_SMALL
CUT_SMALL = 6
RIM_PX = 1.0  # the lit 1 px rim line (Qt and GPU)
BEVEL_PX = 6.0  # the glass band inside the rim ("rim.width")
REFRACT_PX = 3.0  # refraction only inside this rim band (2-4 px, judges)
REFRACT_SHIFT = 1.5  # px of backdrop shift at the very edge of the band
ROW_PX = 24  # row height ("size.row"); click targets stay MIN_TARGET (32)

# --- blur and the luminance probe --------------------------------------------------------------------------------
BLUR_SCALE = 2  # the blur runs at half resolution
BLUR_PASSES = 4  # dual-Kawase down/up passes (radius ~ 2^passes half-res px)
BLUR_OFFSET = 1.0
PROBE_SMOOTH = 0.15  # per-frame moving-average weight of a panel's backdrop luminance
PROBE_STEPS = 8  # the smoothed luminance is quantised to this many steps (no shimmer)
BED_ALPHA = (0.70, 0.92)  # text-bed opacity over the darkest / brightest backdrop
GLASS_MAX_LUMA = 0.18  # the frosted body is clamped grey below this luminance: glass never turns light (dark mode)

# --- light (the rim reads the scene's key light; this is the fallback when the scene has none) ---------------------
LIGHT_DIR = (-0.6, -0.8)  # screen space, from the top left
GLINT_PX = 14.0  # one static glint where the top-left cut meets the top rim; never moves

# --- text --------------------------------------------------------------------------------------------------------
ATLAS_PX = 1024  # glyph atlas page size (R8)
SDF_MIN_PX = 18  # larger (or rotated) text is drawn from the SDF atlas; smaller from hinted bitmaps
SDF_SPREAD = 6  # px of distance stored around an SDF glyph
SDF_BASE_PX = 48  # SDF glyphs are rasterised at this size, then scaled
FONT_LABEL = "font.label"  # token names of the two families (Rajdhani labels, JetBrains Mono numbers)
FONT_VALUE = "font.readout"
CARET_BLINK = False  # the caret never blinks (owner: no idle motion)

# --- obsidian (bible v3 section 3, owner 2026-12-20: black volcanic glass, not a blue-grey gradient) ---------------
# the dark appearance only; the Light appearance keeps its pale frost. Same numbers in the Qt painter (stage.glass)
OBSIDIAN = {
    "dim": 0.30,  # the refracted shot is darkened to ~30 %
    "body": 0.55,  # the near-black body over it
    "band": 0.030,  # flow-band brightness (very low: it reads as depth, not pattern)
    "reflect": 0.09,  # ~9 % reflection of the shot on the gloss
    "gloss": 0.06,  # top gloss
    "streak": 0.05,  # one soft specular streak
    "shadow": 0.35,  # inner shadow at the edges
    "fresnel": 220.0,  # px round the frame the rim stays bright from the top-left cut
}

# GPU glass budget at 1080p on the 4090 (judges: 0.4-0.6 ms); the 4090 gate checks it
BUDGET_MS = 0.6

_RGBA = re.compile(r"rgba\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)")


def rgba(value: str) -> tuple[float, float, float, float]:
    """A token colour ("#rrggbb", "#rrggbbaa" or "rgba(r, g, b, a)") as sRGB-encoded floats 0..1."""
    v = value.strip()
    m = _RGBA.fullmatch(v)
    if m:
        r, g, b, a = (float(x) for x in m.groups())
        return r / 255.0, g / 255.0, b / 255.0, a
    if v.startswith("#") and len(v) in (7, 9):
        n = [int(v[i:i + 2], 16) / 255.0 for i in range(1, len(v), 2)]
        return n[0], n[1], n[2], (n[3] if len(n) == 4 else 1.0)
    if not v:
        return 0.0, 0.0, 0.0, 0.0
    raise ValueError(f"not a colour token: {value!r}")


def to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear(value: str) -> tuple[float, float, float, float]:
    """A token colour in linear light (alpha unchanged): what the GPU blends with."""
    r, g, b, a = rgba(value)
    return to_linear(r), to_linear(g), to_linear(b), a


# the tokens the GPU glass reads (all in theme.TOKENS and LIGHT_GLASS)
GPU_COLOURS = (
    "glass.top", "glass.bottom", "glass.fallback", "glass.textbed", "glass.textbed.worst", "glass.sheen",
    "rim.outer", "rim.outer.shade", "rim.dark", "rim.band", "rim.inner", "rim.glint", "rim.bevel",
    "facet.lit", "facet.lit.edge", "facet.shade", "facet.shade.edge",
    "text.value", "text.key", "text.tertiary", "field.edge", "field.bed", "field.fill", "signal",
    "obsidian.top", "obsidian.bottom", "obsidian.reflect", "obsidian.bounce", "obsidian.keyline", "obsidian.lit",
    "obsidian.edge", "obsidian.hover.edge", "latch.fill", "latch.mark", "focus.ring", "focus.outline",
    "flat.rule", "flat.hover", "flat.hover.edge", "flat.down",
    "axis.x", "axis.y", "axis.z", "handle.box", "handle.center", "handle.hot", "vp.grid", "vp.grid.major",
    "sel.keyline", "edit.select", "edit.keyline", "active", "select",
)


def gpu_material(tokens: dict | None = None) -> dict[str, tuple[float, float, float, float]]:
    """Every GPU glass colour as linear RGBA, from the live theme tokens (default: theme.TOKENS)."""
    if tokens is None:
        from .theme import TOKENS as tokens
    return {k: linear(str(tokens[k])) for k in GPU_COLOURS if k in tokens}


def qcolor(value: str):
    """A token colour as a QColor (the Qt style paints with the same values)."""
    from PySide6.QtGui import QColor

    r, g, b, a = rgba(value)
    return QColor.fromRgbF(r, g, b, a)


def snap(x: float, dpr: float) -> float:
    """A line position in logical px snapped to the device pixel grid (crisp 1 px rims in Qt and GPU alike)."""
    return round(x * dpr) / dpr
