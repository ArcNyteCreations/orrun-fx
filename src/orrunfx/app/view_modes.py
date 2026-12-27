# SPDX-License-Identifier: GPL-3.0-or-later
"""The viewport's view modes beyond Solid, Lit and Debug (Gamma bible phase 7): Wire, X-ray, Heatmap and Color.

Both viewports (vk.viewport.VulkanViewport and viewport.Viewport) ask this module what to draw, so the two agree:

- **Wire:** edges only over the empty studio: mesh edges as lines, particles as points, colliders as outlines.
- **X-ray:** surfaces at ``XRAY_ALPHA`` so inner parts show through, hidden edges drawn faint.
- **Heatmap:** colour by one quantity (``HEAT_QUANTITIES``) on a perceptual, colour-blind-safe ramp (viridis);
  objects without that quantity are a flat neutral grey. ``heat_range`` gives the scale's min and max.
- **Color:** flat, unlit colour per object (or per solver) from the solver.* tokens.

Colours here never use the chrome's signal cyan or latch amber (``FORBIDDEN``): a solver colour too close to
either is turned away from it (``away_from_signals``).

Rendered (Orrastra Render's real-time path tracing) is a hook only: ``register_renderer`` hands the view to the
renderer, and the leg button shows only once a renderer has registered (docs/handoff/TRACKS.md, gate R8). The
app never imports the renderer.
"""

from __future__ import annotations

import math
import weakref
from functools import lru_cache
from typing import Protocol

import numpy as np

from .theme import TOKENS

# the modes this module draws; main_window.SHADINGS holds their words, icons and tips
MODES = ("wire", "xray", "heatmap", "color")
XRAY_ALPHA = 0.35  # surfaces in X-ray
XRAY_EDGE_ALPHA = 0.14  # hidden edges in X-ray
WIRE_POINT = 0.3  # particles in Wire: this share of their radius

# quantity -> (word, unit, tip). Only what the solvers send today; pressure, stress and cook time need solver output
HEAT_QUANTITIES = {
    "speed": ("Speed", "m/s", "Water by how fast it moves"),
    "heat": ("Heat", "", "Smoke and fire by temperature (0 cold, 1 flame)"),
    "smoke": ("Smoke", "", "Smoke by its density"),
    "temperature": ("Temperature", "\u00b0C", "Heat or cold the sims leave on models, hot liquid and gas, in degrees C"),
}
COLOR_BY = {"own": ("Own Colours", "Everything in its own colour, look or paint, with no light on it"),
            "object": ("By Object", "Each object its own shade of its solver's colour"),
            "solver": ("By Solver", "One colour per solver, as Find's icons show it")}

# viridis (matplotlib, CC0), ten even stops: perceptually even and readable with every common colour blindness
VIRIDIS = np.array([[0x44, 0x01, 0x54], [0x48, 0x28, 0x78], [0x3E, 0x49, 0x89], [0x31, 0x68, 0x8E],
                    [0x26, 0x82, 0x8E], [0x1F, 0x9E, 0x89], [0x35, 0xB7, 0x79], [0x6E, 0xCE, 0x58],
                    [0xB5, 0xDE, 0x2B], [0xFD, 0xE7, 0x25]], float) / 255.0  # fmt: skip

FORBIDDEN = ("signal", "latch.mark")  # chrome colours a view mode must not look like
MIN_DISTANCE = 0.12  # OKLab distance kept from them (just-noticeable is about 0.02; owner 2026-12-14: 0.12)


def ramp(t) -> np.ndarray:
    """Viridis at t in 0..1 (clamped): (..., 3) floats."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0) * (len(VIRIDIS) - 1)
    i = np.minimum(t.astype(int), len(VIRIDIS) - 2)
    f = (t - i)[..., None]
    return VIRIDIS[i] * (1 - f) + VIRIDIS[i + 1] * f


def ramp_glsl() -> str:
    """The same ramp as a GLSL function ``vec3 heat_ramp(float t)``, so both viewports draw one scale."""
    stops = ", ".join("vec3({:.5f}, {:.5f}, {:.5f})".format(*c) for c in VIRIDIS)
    n = len(VIRIDIS)
    return (f"const vec3 HEAT_STOPS[{n}] = vec3[]({stops});\n"
            "vec3 heat_ramp(float t) {\n"
            f"    float x = clamp(t, 0.0, 1.0) * {n - 1}.0;\n"
            f"    int i = min(int(x), {n - 2});\n"
            "    return mix(HEAT_STOPS[i], HEAT_STOPS[i + 1], x - float(i));\n"
            "}\n")


# -- colours kept apart from the chrome's signals ---------------------------------------------------------
def _hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def _to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def oklab(rgb) -> np.ndarray:
    """sRGB (0..1) to OKLab (Björn Ottosson, 2020)."""
    r, g, b = _to_linear(rgb)
    lms = np.cbrt(np.array([0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                            0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                            0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b]))
    return np.array([0.2104542553 * lms[0] + 0.7936177850 * lms[1] - 0.0040720468 * lms[2],
                     1.9779984951 * lms[0] - 2.4285922050 * lms[1] + 0.4505937099 * lms[2],
                     0.0259040371 * lms[0] + 0.7827717662 * lms[1] - 0.8086757660 * lms[2]])


def from_oklab(lab) -> np.ndarray:
    L, a, b = lab
    l_, m_, s_ = (L + 0.3963377774 * a + 0.2158037573 * b, L - 0.1055613458 * a - 0.0638541728 * b,
                  L - 0.0894841775 * a - 1.2914855480 * b)
    l3, m3, s3 = l_ ** 3, m_ ** 3, s_ ** 3
    lin = np.array([4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
                    -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
                    -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3])
    return _to_srgb(lin)


def distance(rgb1, rgb2) -> float:
    return float(np.linalg.norm(oklab(rgb1) - oklab(rgb2)))


@lru_cache(maxsize=1)
def _signals() -> tuple:
    """The signal colours themselves: Stage Dark's cyan and amber. Light deepens the same hues only so they read on
    pale glass; the stage under a view mode is the same in both, so both appearances keep away from these."""
    from .theme import build_tokens

    t = build_tokens("stage", appearance="dark")
    return tuple(str(t[k]) for k in FORBIDDEN)


def signal_distance(rgb, tokens: dict | None = None) -> float:
    """How far a colour is from the nearest chrome signal (OKLab). ``tokens`` is kept for callers; the signals
    are always Stage's own (_signals)."""
    return min(distance(rgb, _hex_rgb(h)) for h in _signals())


def _turn(rgb, degrees: float, lighten: float = 0.0) -> np.ndarray:
    L, a, b = oklab(rgb)
    c, h = math.hypot(a, b), math.atan2(b, a) + math.radians(degrees)
    return from_oklab((min(0.95, max(0.25, L + lighten)), c * math.cos(h), c * math.sin(h)))


def away_from_signals(rgb, tokens: dict | None = None) -> np.ndarray:
    """``rgb`` itself, or the closest colour to it (in OKLab) that is at least MIN_DISTANCE from signal cyan and
    latch amber: hue turned up to 60 degrees either way and lightness moved up to 0.2, in small steps."""
    rgb = np.asarray(rgb, float)
    if signal_distance(rgb, tokens) >= MIN_DISTANCE:
        return rgb
    best, best_d = np.array([0.6, 0.6, 0.6]), math.inf
    for turn in range(-60, 61, 5):
        for light in np.arange(-0.2, 0.21, 0.025):
            c = _turn(rgb, turn, float(light))
            d = distance(c, rgb)
            if d < best_d and signal_distance(c, tokens) >= MIN_DISTANCE:
                best, best_d = c, d
    return best


# object kind -> the solver token its colour comes from
# (fluid: its own view colour, periwinkle, as solver.fluid sits too near signal cyan; owner 2026-12-14)
SOLVER_TOKEN = {"rigid": "solver.rigid", "fluid": "vp.color.fluid", "gas": "solver.gas", "cloth": "solver.cloth",
                "anim": "solver.anim", "character": "char.clay", "metal": "solver.anim", "geo": "geo.display",
                "mpm": "solver.anim"}
# per-object shades: hue turns (degrees) and lightness steps, alternated so neighbours differ the most
_SHADES = ((0, 0.0), (22, -0.12), (-22, 0.1), (40, 0.0), (-40, -0.12), (10, 0.14), (-10, -0.16), (30, 0.07))


def object_colour(kind: str, index: int, by: str = "object", tokens: dict | None = None) -> tuple:
    """Color mode's flat colour for the ``index``-th object of a solver kind (rgb floats 0..1). Cached on the
    colours it is made from, as the search away from the signals is too slow to run per draw."""
    t = tokens or TOKENS
    base = str(t.get(SOLVER_TOKEN.get(kind, "solver.anim"), t["solver.anim"]))
    return _object_colour(base, str(t["signal"]), str(t["latch.mark"]), 0 if by == "solver" else max(0, index))


@lru_cache(maxsize=1024)
def _object_colour(base_hex: str, signal: str, latch: str, index: int) -> tuple:
    t = {"signal": signal, "latch.mark": latch}
    base = away_from_signals(_hex_rgb(base_hex), t)
    if index == 0:
        return tuple(float(x) for x in base)
    turn, light = _SHADES[index % len(_SHADES)]
    if index >= len(_SHADES):  # past eight: lightness only, a step further each lap
        light += 0.04 * (index // len(_SHADES))
    return tuple(float(x) for x in away_from_signals(_turn(base, turn, light), t))


def wire_colour(tokens: dict | None = None) -> tuple:
    t = tokens or TOKENS
    return _object_colour(str(t["vp.wire"]), str(t["signal"]), str(t["latch.mark"]), 0)  # kept off the signals too


def nodata_colour(tokens: dict | None = None) -> tuple:
    return tuple(float(x) for x in _hex_rgb(str((tokens or TOKENS)["vp.heat.nodata"])))


# -- heatmap values ----------------------------------------------------------------------------------------
def heat_values(snap, quantity: str) -> dict:
    """What carries ``quantity`` in this frame: {"particles": values per particle of a hot liquid, "gas": values per gas
    point}; a part without the quantity is left out (it draws in the no-data grey)."""
    out = {}
    if snap is None:
        return out
    if quantity == "speed":
        cells = speed_cells(snap)
        return out if cells is None else {"particles": cells[1]}
    if quantity == "temperature":
        _temperature_values(snap, out)
        return out
    gp = getattr(snap, "gas_points", None)
    if gp is not None and len(gp):
        if quantity == "heat" and snap.gas_heat is not None:
            out["gas"] = np.asarray(snap.gas_heat, float)
        elif quantity == "smoke" and snap.gas_density is not None:
            out["gas"] = np.asarray(snap.gas_density, float)
    return out


def speed_cells(snap) -> tuple | None:
    """How fast the water goes, cell by cell of its flow (core/flow_cells.py): (centres (N, 3) [m], speeds (N,) [m/s], cell [m]),
    or None where there is no water."""
    flows = [f for name in getattr(snap, "liquid_surfaces", None) or {} if (f := snap.flows.get(name)) is not None]
    if not flows:
        return None
    at = np.concatenate([(f["cells"] + 0.5) * f["cell"] for f in flows]).astype(np.float32)
    return at, np.concatenate([np.linalg.norm(f["velocity"], axis=1) for f in flows]).astype(float), max(f["cell"] for f in flows)


def water_dots(snap, quantity: str = "") -> tuple:
    """(centres (N, 3), radius [m]) of the dots that stand for the water where its surface is not drawn: a hot liquid's own
    particles, else its flow's cells, which are what carries a speed (as many as ``heat_values`` gives "particles")."""
    if snap is not None and getattr(snap, "points", None) is not None and quantity != "speed":
        return snap.points, snap.points_size
    cells = speed_cells(snap) if snap is not None else None
    return (np.zeros((0, 3), np.float32), 0.0) if cells is None else (cells[0], 0.5 * cells[2])


def _temperature_values(snap, out: dict) -> None:
    """Degrees C of a hot liquid's particles ("particles"), gas voxels ("gas") and every model's samples ("model:<key>")."""
    k = 273.15
    if getattr(snap, "temps", None) is not None:
        out["particles"] = np.asarray(snap.temps, float) - k
    if getattr(snap, "gas_temp", None) is not None:
        out["gas"] = np.asarray(snap.gas_temp, float) - k
    for key, (_pts, t) in (getattr(snap, "thermal", None) or {}).items():
        out["model:" + key] = np.asarray(t, float) - k


def heat_range(values: dict) -> tuple[float, float] | None:
    """The scale's (min, max) over every part, or None when nothing in the frame has the quantity. The max is the
    99th percentile, so one runaway particle does not flatten the rest of the ramp."""
    arrs = [v[np.isfinite(v)] for v in values.values() if len(v)]
    arrs = [a for a in arrs if len(a)]
    if not arrs:
        return None
    a = np.concatenate(arrs)
    lo, hi = float(a.min()), float(np.percentile(a, 99))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    return lo, hi


def heat_rgb(values, rng: tuple[float, float]) -> np.ndarray:
    lo, hi = rng
    return ramp((np.asarray(values, float) - lo) / max(hi - lo, 1e-12))


# -- Rendered: the hook to Orrastra Render (gate R8) ------------------------------------------------------------
class Renderer(Protocol):
    """What Orrastra Render registers once the owner promotes it into the app."""

    def start(self, viewport) -> None:
        """Take over drawing ``viewport`` (real-time path tracing)."""

    def stop(self, viewport) -> None:
        """Hand the viewport back (the user picked another mode)."""


_renderer: Renderer | None = None
_listeners: list = []  # weak references to callbacks told when the renderer comes or goes (open windows)


def register_renderer(r: Renderer | None) -> None:
    """Called by Orrastra Render when it is promoted; None takes it away. Open windows rebuild their view-mode
    buttons (``on_renderer_change``), so the Rendered button follows."""
    global _renderer
    _renderer = r
    for ref in list(_listeners):
        fn = ref()
        try:
            if fn is not None:
                fn()
                continue
        except RuntimeError:  # its window is gone (Qt deleted it)
            pass
        _listeners.remove(ref)


def on_renderer_change(method) -> None:
    """Call ``method`` (a bound method, held weakly) whenever a renderer registers or leaves."""
    _listeners.append(weakref.WeakMethod(method))


def renderer() -> Renderer | None:
    return _renderer
