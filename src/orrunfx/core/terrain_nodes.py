# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain nodes: the terrain generator in the node graph (docs/plans/terrain.md, docs/TERRAIN.md).

A ``terrain`` wire carries an immutable :class:`~orrunfx.terrain.core.Terrain` recipe; a ``terrain_feature``
wire carries one authoring input (a shape, a spline or a mask) as a plain dict. Terrain Macro (or Terrain
Preset) starts a terrain from a world and its features; each stage node returns a new terrain with one more
stage; To Field Model bakes a region into bricks (a ``field`` wire, shown and rendered like any field model).
Nothing heavy runs until something samples the terrain: the macro solve and detail patches are cached by
content key, so editing a late stage never re-solves the macro layer.
"""

from __future__ import annotations

import hashlib
import json
from functools import partial

from ..fields import ground as FG
from ..fields.ground import MATERIALS as FG_MATERIALS
from ..terrain.snow import DEFAULTS as SNOW_DEFAULTS
from ..terrain.snow import KINDS as SNOW_KINDS
from ..rocks.types import TYPES as ROCK_TYPES
from ..terrain import patterns as PT
from ..terrain import presets as TP
from ..terrain.core import MATERIALS, Terrain
from ..terrain.shapes import MASK_SOURCES, MASK_USES, SHAPE_MODES, SHAPES, SPLINE_KINDS, TerrainError, parse_points
from .follow_nodes import FOCUS_IN
from .nodegraph import KEY_EXTRA, GraphError, Socket, node, node_type
from .params import ParamSpec

TERRAIN_IN = Socket("terrain", "terrain")
TERRAIN_OUT = Socket("terrain", "terrain")
FEATURES_IN = Socket("features", "terrain_feature", multi=True)
FEATURE_OUT = Socket("feature", "terrain_feature")
MASK_IN = Socket("mask", "terrain_feature")
FIELD_OUT = Socket("field", "field")

def _vec(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-4000.0, soft_max=4000.0, step=10.0, vector=True, help=help)


def _m(label, lo, hi, soft, step=1.0, dec=1, unit="m", help=""):
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help)


def _i(label, lo, hi, soft, help=""):
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help)


def _need(ctx, inputs, name="terrain") -> Terrain:
    t = inputs.get(name)
    if t is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r} (start with Terrain Macro)")
    if not isinstance(t, Terrain):
        raise GraphError(f"node {ctx.node_id!r}: {name!r} needs a terrain wire")
    return t


def _mask(ctx, inputs):
    m = inputs.get("mask")
    if m is None:
        return None
    if not isinstance(m, dict) or m.get("kind") != "mask":
        raise GraphError(f"node {ctx.node_id!r}: only a Terrain Mask can drive 'mask'")
    return m


def _stage(ctx, inputs, s: dict) -> dict:
    t = _need(ctx, inputs)
    m = _mask(ctx, inputs)
    if m is not None:
        s["mask"] = m
    try:
        return {"terrain": t.with_stage(s)}
    except TerrainError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


# -- start ---------------------------------------------------------------------------------------
_MACRO_PARAMS = {
    "seed": _i("Seed", 0, 2**31 - 1, (0, 1000), "Another seed, another terrain with the same character"),
    "size": _i("Macro cells", 16, 2048, (64, 512), "Cells across the world's macro grid (the world is square)"),
    "cell": _m("Macro cell", 1.0, 2000.0, (10.0, 120.0), 1.0, 1, help="Size of one macro cell; world width = cells x cell"),
    "uplift": _m("Uplift", 0.0, 50.0, (0.0, 5.0), 0.05, 2, "mm/yr", "How fast the ground rises: more uplift, higher and steeper mountains"),
    "uplift_scale": _m("Uplift pattern", 50.0, 100000.0, (500.0, 20000.0), 50.0, 0, help="Feature size of the uplift's ups and downs"),
    "uplift_variation": _m("Uplift variation", 0.0, 3.0, (0.0, 2.0), 0.05, 2, "", "0: even uplift (one dome); higher: separate massifs"),
    "base_relief": _m("Start relief", 0.0, 5000.0, (0.0, 1000.0), 5.0, 0, help="Relief of the ground before erosion (also the border heights)"),
    "erodibility": _m("Erodibility", 0.0, 100.0, (0.0, 5.0), 0.01, 3, "x1e-4", "How easily rivers cut rock (K): lower is harder rock"),
    "m": _m("Area exponent m", 0.1, 1.0, (0.2, 0.8), 0.01, 2, "", "Stream power exponent: higher favours big rivers (flat tops, deep canyons)"),
    "years": _m("Time", 1e4, 1e9, (1e5, 3e7), 1e5, 0, "yr", "How long the landscape erodes"),
    "steps": _i("Steps", 1, 2000, (10, 200), "Implicit steps on the coarsest level (finer levels take fewer)"),
    "levels": _i("Levels", 1, 6, (1, 4), "Coarse-to-fine levels inside the macro grid"),
    "diffusion": _m("Hillslope creep", 0.0, 1.0, (0.0, 0.05), 0.0005, 4, "m²/yr", "Rounds hilltops (left off river channels)"),
    "talus": _m("Talus angle", 5.0, 89.0, (20.0, 70.0), 0.5, 1, "°", "Steepest slope loose rock holds; steeper slides (thermal erosion)"),
    "thermal_iterations": _i("Thermal passes", 0, 1000, (0, 200), "Passes of thermal erosion at the end"),
}
_MACRO_DEFAULTS = {"seed": 1, "size": 256, "cell": 30.0, "uplift": 1.0, "uplift_scale": 4000.0, "uplift_variation": 0.8,
                   "base_relief": 120.0, "erodibility": 1.0, "m": 0.4, "years": 2.0e6, "steps": 60, "levels": 3,
                   "diffusion": 0.005, "talus": 38.0, "thermal_iterations": 20}


def _features(ctx, inputs) -> list:
    fs = [f for f in (inputs.get("features") or []) if f is not None]
    for f in fs:
        if not isinstance(f, dict) or f.get("kind") not in ("shape", "spline", "mask"):
            raise GraphError(f"node {ctx.node_id!r}: 'features' takes Terrain Shape, Spline and Mask nodes")
    return fs


@node("terrain_macro", "Terrain Macro", "terrain", "terrain", inputs=[FEATURES_IN], outputs=[TERRAIN_OUT],
      params=_MACRO_PARAMS, defaults=_MACRO_DEFAULTS,
      summary="A {size}-cell world of {cell} cells, eroded for {years}")  # fmt: skip
def _terrain_macro(ctx, inputs, p):
    """Starts a terrain: a square world of macro cells raised by uplift and carved by rivers (stream power with
    lakes, hillslope creep and thermal erosion). Wire shapes, splines and masks into features to steer it."""
    world = {"seed": int(p["seed"]), "size": int(p["size"]), "cell": float(p["cell"])}
    macro = {k: float(p[k]) for k in _MACRO_PARAMS if k not in ("seed", "size", "cell", "steps", "levels",
                                                              "thermal_iterations")}
    macro.update(steps=int(p["steps"]), levels=int(p["levels"]), thermal_iterations=int(p["thermal_iterations"]))
    try:
        t = Terrain(world, macro)
        for f in _features(ctx, inputs):
            t = t.with_feature(f)
    except TerrainError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"terrain": t}


@node("terrain_preset", "Terrain Preset", "terrain", "terrain", inputs=[FEATURES_IN], outputs=[TERRAIN_OUT],
      params={"preset": ParamSpec("Preset", choices=TP.names(), help="A finished landscape to start from"),
              "seed": _i("Seed", 0, 2**31 - 1, (0, 1000), "Another seed, another terrain of the same kind")},
      defaults={"preset": "alpine", "seed": 1},
      summary="The {preset} preset")  # fmt: skip
def _terrain_preset(ctx, inputs, p):
    """A finished terrain recipe (world, erosion, features and stages) to start from: alpine range, rolling
    hills, canyon lands, desert mesas or a volcanic island. Add stages after it, or features into it."""
    try:
        t = TP.preset(str(p["preset"]), int(p["seed"]))
        for f in _features(ctx, inputs):
            t = t.with_feature(f)
    except (KeyError, TerrainError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"terrain": t}


# -- features -------------------------------------------------------------------------------------
@node("terrain_shape", "Terrain Shape", "terrain", "terrain", outputs=[FEATURE_OUT],
      params={"shape": ParamSpec("Shape", choices=SHAPES, help="volcano, crater, mesa, plateau, island or hill"),
              "center": _vec("Center", "Where it sits (x, y; z is ignored)"),
              "radius": _m("Radius", 1.0, 1e6, (50.0, 5000.0), 10.0, 0),
              "height": _m("Height", -1e4, 1e4, (-500.0, 3000.0), 5.0, 0, help="Height (a crater: its depth)"),
              "mode": ParamSpec("Mode", choices=SHAPE_MODES,
                                help="stamp: added once, then eroded; pin: held while it erodes; uplift: steers the uplift"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "", "How hard a pin holds (0 lets erosion win)"),
              "gain": _m("Uplift gain", 0.0, 20.0, (0.0, 6.0), 0.1, 1, "", "Uplift mode: how much more the shape rises"),
              "caldera": _m("Caldera", 0.0, 0.8, (0.0, 0.5), 0.01, 2, "", "Volcano: crater width as a share of the radius"),
              "edge": _m("Edge", 0.01, 1.0, (0.02, 0.6), 0.01, 2, "", "Mesa and plateau: how wide the cliff band is")},
      defaults={"shape": "volcano", "center": (0.0, 0.0, 0.0), "radius": 1500.0, "height": 800.0, "mode": "stamp",
                "strength": 0.5, "gain": 2.0, "caldera": 0.15, "edge": 0.1},
      summary="A {shape} of radius {radius}, {mode}")  # fmt: skip
def _terrain_shape(ctx, inputs, p):
    """A landmark shape for Terrain Macro: stamped (then eroded), pinned (held while rivers carve round it) or
    as an uplift pattern."""
    f = {k: p[k] for k in ("shape", "radius", "height", "mode", "strength", "gain", "caldera", "edge")}
    f.update(kind="shape", center=[float(p["center"][0]), float(p["center"][1])])
    return {"feature": f}


@node("terrain_shape", "Terrain Shape", "terrain", "terrain", outputs=[FEATURE_OUT],
      version=2, upgrade=lambda p: {**p, "ragged": 0.0},
      params={"shape": ParamSpec("Shape", choices=SHAPES, help="volcano, crater, mesa, plateau, island or hill"),
              "center": _vec("Center", "Where it sits (x, y; z is ignored)"),
              "radius": _m("Radius", 1.0, 1e6, (50.0, 5000.0), 10.0, 0),
              "height": _m("Height", -1e4, 1e4, (-500.0, 3000.0), 5.0, 0, help="Height (a crater: its depth)"),
              "mode": ParamSpec("Mode", choices=SHAPE_MODES,
                                help="stamp: added once, then eroded; pin: held while it erodes; uplift: steers the uplift"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "", "How hard a pin holds (0 lets erosion win)"),
              "gain": _m("Uplift gain", 0.0, 20.0, (0.0, 6.0), 0.1, 1, "", "Uplift mode: how much more the shape rises"),
              "caldera": _m("Caldera", 0.0, 0.8, (0.0, 0.5), 0.01, 2, "", "Volcano: crater width as a share of the radius"),
              "edge": _m("Edge", 0.01, 1.0, (0.02, 0.6), 0.01, 2, "", "Mesa and plateau: how wide the cliff band is"),
              "ragged": _m("Ragged outline", 0.0, 2.0, (0.0, 1.0), 0.05, 2, "", "0: a perfect circle; higher: bays, spurs and gullies in its outline")},
      defaults={"shape": "volcano", "center": (0.0, 0.0, 0.0), "radius": 1500.0, "height": 800.0, "mode": "stamp",
                "strength": 0.5, "gain": 2.0, "caldera": 0.15, "edge": 0.1, "ragged": 0.4},
      summary="A {shape} of radius {radius}, {mode}")  # fmt: skip
def _terrain_shape_2(ctx, inputs, p):
    """A landmark shape for Terrain Macro: stamped (then eroded), pinned (held while rivers carve round it) or
    as an uplift pattern, with a natural or a perfectly round outline."""
    f = {k: p[k] for k in ("shape", "radius", "height", "mode", "strength", "gain", "caldera", "edge", "ragged")}
    f.update(kind="shape", center=[float(p["center"][0]), float(p["center"][1])])
    return {"feature": f}


@node("terrain_spline", "Terrain Spline", "terrain", "terrain", outputs=[FEATURE_OUT],
      params={"spline": ParamSpec("Kind", choices=SPLINE_KINDS,
                                  help="ridge raises a crest; river carves a channel the water follows; road flattens a bed"),
              "points": ParamSpec("Points", text=True, max_len=65536,
                                  help="'x y; x y; ...' in metres, upstream first for a river"),
              "width": _m("Width", 0.5, 1e5, (4.0, 1000.0), 1.0, 1),
              "soft": _m("Soft edge", 0.0, 1e5, (0.0, 1000.0), 1.0, 1, help="How far past the width it fades out"),
              "height": _m("Ridge height", -1e4, 1e4, (0.0, 1000.0), 5.0, 0),
              "depth": _m("Channel depth", 0.0, 1000.0, (0.0, 80.0), 0.5, 1, help="River: depth of the channel below its banks"),
              "grade": _m("Grade", 0.0, 1.0, (0.0, 0.15), 0.001, 3, "", "River: bed fall per metre; road: steepest grade"),
              "gain": _m("Uplift gain", 0.0, 20.0, (0.0, 5.0), 0.1, 1, "", "Ridge: extra uplift along it"),
              "smooth": _m("Smoothing", 0.0, 1e4, (0.0, 500.0), 5.0, 0, help="Road: length its profile is averaged over"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "")},
      defaults={"spline": "river", "points": "-2000 0; 0 300; 2000 0", "width": 120.0, "soft": 150.0, "height": 150.0,
                "depth": 10.0, "grade": 0.004, "gain": 1.5, "smooth": 200.0, "strength": 1.0},
      summary="A {spline} {width} wide")  # fmt: skip
def _terrain_spline(ctx, inputs, p):
    """A drawn curve for Terrain Macro: a ridge to raise, a river guide the water must follow (the erosion
    then works round it) or a road bed flattened at full resolution."""
    try:
        pts = parse_points(str(p["points"]))
    except TerrainError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if len(pts) < 2:
        raise GraphError(f"node {ctx.node_id!r}: a spline needs at least two points ('x y; x y')")
    f = {k: p[k] for k in ("spline", "points", "width", "soft", "height", "depth", "grade", "gain", "smooth", "strength")}
    f["kind"] = "spline"
    return {"feature": f}


@node("terrain_mask", "Terrain Mask", "terrain", "terrain", outputs=[FEATURE_OUT],
      params={"source": ParamSpec("Source", choices=MASK_SOURCES,
                                  help="altitude, slope (°), flow (log10 m² drained), curvature, noise, painted strokes or an image"),
              "lo": _m("From", -1e5, 1e5, (-100.0, 3000.0), 0.1, 2, "", "Lower end of the range that counts"),
              "hi": _m("To", -1e5, 1e5, (-100.0, 3000.0), 0.1, 2, "", "Upper end"),
              "soft": _m("Soft", 0.0, 1e5, (0.0, 500.0), 0.1, 2, "", "Fade either side of the range"),
              "invert": ParamSpec("Invert", toggle=True),
              "use": ParamSpec("Use", choices=MASK_USES,
                               help="In Terrain Macro: scale the uplift or the erodibility; on a stage: its strength"),
              "gain": _m("Gain", 0.0, 20.0, (0.0, 5.0), 0.1, 1, "", "Uplift / erodibility at full mask (1 = unchanged)"),
              "scale": _m("Noise size", 1.0, 1e5, (20.0, 5000.0), 10.0, 0),
              "seed": _i("Noise seed", 0, 2**31 - 1, (0, 1000)),
              "strokes": ParamSpec("Strokes", text=True, max_len=262144, help="Painted: 'x y radius value; ...'"),
              "path": ParamSpec("Image", text=True, max_len=4096, help="A greyscale image laid over the whole world"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "")},
      defaults={"source": "slope", "lo": 25.0, "hi": 90.0, "soft": 5.0, "invert": False, "use": "strength", "gain": 2.0,
                "scale": 500.0, "seed": 1, "strokes": "", "path": "", "strength": 1.0},
      summary="A {source} mask from {lo} to {hi}")  # fmt: skip
def _terrain_mask(ctx, inputs, p):
    """Where something applies: from altitude, slope, flow, curvature, noise, paint strokes or an image. Into
    Terrain Macro it scales uplift or erodibility (selective erosion); into a stage's mask it sets the
    stage's strength there."""
    f = dict(p)
    f["kind"] = "mask"
    return {"feature": f}


# -- stages ---------------------------------------------------------------------------------------
@node("terrain_detail", "Terrain Detail Erode", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN],
      outputs=[TERRAIN_OUT],
      params={"cell": _m("Detail cell", 0.05, 100.0, (0.5, 10.0), 0.05, 2, help="Cell of the fine erosion grid"),
              "years": _m("Time", 0.0, 1e8, (0.0, 1e5), 100.0, 0, "yr"),
              "iterations": _i("Passes", 1, 64, (2, 16)),
              "erodibility": _m("Erodibility", 0.0, 100.0, (0.0, 5.0), 0.01, 3, "x1e-4"),
              "talus": _m("Talus angle", 5.0, 89.0, (20.0, 70.0), 0.5, 1, "°")},
      defaults={"cell": 3.75, "years": 20000.0, "iterations": 8, "erodibility": 1.0, "talus": 40.0},
      summary="Fine erosion at {cell}")  # fmt: skip
def _terrain_detail(ctx, inputs, p):
    """Erodes the terrain again on a fine grid, fed by the big rivers above it: rills and gullies the macro
    grid is too coarse to hold. Done on world-fixed overlapping patches, so tiles always meet exactly."""
    return _stage(ctx, inputs, {"kind": "detail", **{k: p[k] for k in p}})


@node("terrain_amplify", "Terrain Amplify", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"wavelength": _m("Ravine spacing", 0.1, 1e4, (5.0, 500.0), 1.0, 1),
              "amplitude": _m("Depth", 0.0, 1000.0, (0.0, 30.0), 0.1, 2),
              "octaves": _i("Octaves", 1, 8, (1, 5), "Each one about 3x finer"),
              "ratio": _m("Octave ratio", 1.5, 6.0, (2.0, 4.0), 0.1, 1, "", "Spacing ratio between octaves (Horton's ~3)"),
              "roughness": _m("Roughness", 0.0, 2.0, (0.3, 1.5), 0.05, 2, "", "How fast finer octaves fade"),
              "sharpness": _m("Sharpness", 1.0, 6.0, (1.0, 4.0), 0.1, 1, "", "V-shaped valleys, rounded crests"),
              "orientation": ParamSpec("Direction", choices=("flow", "fixed"),
                                       help="flow: ravines run downhill; fixed: all at one angle"),
              "angle": _m("Angle", -360.0, 360.0, (-180.0, 180.0), 1.0, 0, "°")},
      defaults={"wavelength": 90.0, "amplitude": 5.0, "octaves": 3, "ratio": 3.0, "roughness": 0.8, "sharpness": 2.0,
                "orientation": "flow", "angle": 0.0},
      summary="Ravines every {wavelength}, {amplitude} deep")  # fmt: skip
def _terrain_amplify(ctx, inputs, p):
    """Close-up detail: phasor-noise ravines that run down the slopes, octave after octave (Grenier et al.
    2024). Cheap at any distance and seamless everywhere."""
    return _stage(ctx, inputs, {"kind": "amplify", **{k: p[k] for k in p}})


@node("terrain_strata", "Terrain Strata", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"spacing": _m("Layer height", 0.1, 1000.0, (2.0, 100.0), 0.5, 1),
              "amount": _m("Amount", 0.0, 1.0, (0.0, 1.0), 0.01, 2, ""),
              "sharpness": _m("Sharpness", 1.0, 20.0, (1.0, 10.0), 0.1, 1, "", "Flat benches and steep risers"),
              "vary": _m("Uneven", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "", "Layers of their own thickness and hardness: hard ones stand as walls, soft ones as slopes"),
              "tilt": _m("Tilt", -1.0, 1.0, (-0.2, 0.2), 0.001, 3, "", "Dip of the layers (rise per metre)"),
              "tilt_direction": _m("Dip direction", -360.0, 360.0, (0.0, 360.0), 1.0, 0, "°"),
              "warp": _m("Warp", 0.0, 1000.0, (0.0, 50.0), 0.5, 1),
              "warp_scale": _m("Warp size", 1.0, 1e5, (50.0, 2000.0), 10.0, 0),
              "min_slope": _m("Min slope", 0.0, 2.0, (0.0, 0.5), 0.01, 2, "", "Slope (rise/run) where benches start")},
      defaults={"spacing": 25.0, "amount": 0.6, "sharpness": 4.0, "vary": 0.0, "tilt": 0.0, "tilt_direction": 0.0, "warp": 8.0,
                "warp_scale": 400.0, "min_slope": 0.08},
      summary="Rock layers every {spacing}")  # fmt: skip
def _terrain_strata(ctx, inputs, p):
    """Rock strata and terraces: benches every layer height on the slopes, tilted and warped."""
    return _stage(ctx, inputs, {"kind": "strata", **{k: p[k] for k in p}})


@node("terrain_noise", "Terrain Noise", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"type": ParamSpec("Type", choices=("fbm", "ridged")),
              "amplitude": _m("Amplitude", 0.0, 1000.0, (0.0, 20.0), 0.1, 2),
              "scale": _m("Size", 0.05, 1e5, (1.0, 500.0), 0.5, 1),
              "octaves": _i("Octaves", 1, 10, (1, 8))},
      defaults={"type": "fbm", "amplitude": 1.0, "scale": 30.0, "octaves": 4},
      summary="{type} noise {amplitude} high")  # fmt: skip
def _terrain_noise(ctx, inputs, p):
    """Small bumps on top: fBm or ridged noise (seeded by the world)."""
    return _stage(ctx, inputs, {"kind": "noise", **{k: p[k] for k in p}})


def _noise_v2(p: dict) -> dict:
    """The old node is one of the new one's patterns; its own look comes from another sum, so a scene keeps version 1
    until its owner upgrades the node."""
    return {**node_type("terrain_noise", 2).defaults, **{k: p[k] for k in ("type", "amplitude", "scale", "octaves") if k in p}}


@node("terrain_noise", "Terrain Noise", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      version=2, upgrade=_noise_v2,
      params={"type": ParamSpec("Pattern", choices=PT.TYPES, help="Fractal sums (fbm to billow), terraced steps, wind-blown dunes, bands and waves, craters, cracks, blocks"),
              "basis": ParamSpec("Base noise", choices=PT.BASES, help="What each octave is made of"),
              "amplitude": _m("Height", 0.0, 1e4, (0.0, 100.0), 0.1, 2),
              "scale": _m("Size", 0.05, 1e5, (1.0, 2000.0), 0.5, 1),
              "octaves": _i("Depth", 1, 16, (1, 10), "Octaves: how many finer waves are added"),
              "dimension": _m("Dimension", 0.0, 3.0, (0.2, 2.0), 0.05, 2, "", "How fast finer waves fade: low is rough, high is smooth"),
              "lacunarity": _m("Lacunarity", 1.01, 8.0, (1.5, 3.5), 0.05, 2, "", "How much finer each octave is"),
              "offset": _m("Offset", 0.0, 6.0, (0.0, 2.0), 0.05, 2, "", "hetero, hybrid and ridged_multi: how high the ground sits before the ridges"),
              "gain": _m("Gain", 0.0, 6.0, (0.0, 4.0), 0.05, 2, "", "hybrid and ridged_multi: how much ridges feed the detail on them"),
              "distortion": _m("Distortion", 0.0, 10.0, (0.0, 2.0), 0.05, 2, "", "Bends the pattern with another noise"),
              "hard": ParamSpec("Hard", toggle=True, help="Creased valleys in place of soft ones"),
              "bias": ParamSpec("Band shape", choices=("sine", "saw", "triangle"), help="marble, ripples, waves, rings and spiral"),
              "sharp": _m("Sharpness", 0.5, 5.0, (1.0, 4.0), 0.5, 1, "", "Crests of bands and dunes, steps of terraces"),
              "seed": _i("Seed", 0, 2**31 - 1, (0, 1000), "Another pattern of the same kind"),
              "move": _vec("Move", "Shifts the pattern (x, y)"),
              "stretch": ParamSpec("Stretch", "", 0.001, 1000.0, 0.1, 10.0, 0.05, 2, vector=True, help="Stretches the pattern along x and y"),
              "angle": _m("Turn", -360.0, 360.0, (0.0, 360.0), 1.0, 0, "°", "Dunes: the way the wind blows"),
              "invert": ParamSpec("Invert", toggle=True),
              "lift": _m("Height offset", -1e5, 1e5, (-100.0, 100.0), 0.1, 1, help="Added after the height"),
              "lowest": _m("Plateau from below", -1e5, 1e5, (-100.0, 0.0), 0.1, 1, help="The pattern never goes under this"),
              "highest": _m("Plateau from above", -1e5, 1e5, (0.0, 100.0), 0.1, 1, help="The pattern never goes over this"),
              "mix": ParamSpec("Mix", choices=PT.MIXES, help="How it joins the ground that is there"),
              "amount": _m("Mix amount", 0.0, 1.0, (0.0, 1.0), 0.01, 2, ""),
              "falloff": ParamSpec("Edge falloff", choices=PT.FALLOFFS, help="Brings the whole ground down to Edge level at the world's border"),
              "falloff_width": _m("Falloff width", 0.01, 1.0, (0.05, 0.5), 0.01, 2, "", "Share of the world"),
              "level": _m("Edge level", -1e5, 1e5, (-100.0, 100.0), 0.5, 1)},
      defaults={**{k: v for k, v in PT.DEFAULTS.items() if k not in ("move", "stretch")}, "move": (0.0, 0.0, 0.0), "stretch": (1.0, 1.0, 1.0)},
      summary="{type} {amplitude} high, {scale} wide")  # fmt: skip
def _terrain_noise_2(ctx, inputs, p):
    """Landscape patterns on top of the terrain, or in place of it: nine base noises in eight kinds of fractal sum, terraces,
    dunes, bands, craters, cracks and blocks, mixed in ten ways. Chain several for effects on effects."""
    return _stage(ctx, inputs, {"kind": "pattern", **{k: (list(p[k])[:2] if k in ("move", "stretch") else p[k]) for k in p}})


@node("terrain_image", "Terrain Image", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"path": ParamSpec("Image", text=True, max_len=4096, help="A height picture: PNG (8 or 16 bit), JPEG or EXR; white is high"),
              "center": _vec("Center", "Where the picture's middle lies (x, y)"),
              "width": _m("Width", 0.1, 1e6, (10.0, 10000.0), 10.0, 0, help="Metres from the picture's left edge to its right"),
              "height": _m("Height", -1e5, 1e5, (0.0, 2000.0), 1.0, 1, help="Height of white over black (an EXR's numbers are multiplied by it)"),
              "midlevel": _m("Midlevel", -1e5, 1e5, (0.0, 1.0), 0.05, 2, "", "The grey that leaves the ground where it is"),
              "angle": _m("Turn", -360.0, 360.0, (0.0, 360.0), 1.0, 0, "°"),
              "repeat": ParamSpec("Repeat", toggle=True, help="Lay the picture side by side for ever"),
              "edge": _m("Edge fade", 0.0, 0.5, (0.0, 0.5), 0.01, 2, "", "Share of the picture that fades into the ground round it"),
              "blur": _m("Blur", 0.0, 100.0, (0.0, 8.0), 0.1, 1, "px", "Smooths the steps of an 8-bit picture"),
              "mix": ParamSpec("Mix", choices=PT.MIXES, help="How it joins the ground that is there"),
              "amount": _m("Mix amount", 0.0, 1.0, (0.0, 1.0), 0.01, 2, "")},
      defaults={"path": "", "center": (0.0, 0.0, 0.0), "width": 1000.0, "height": 100.0, "midlevel": 0.0, "angle": 0.0,
                "repeat": False, "edge": 0.1, "blur": 0.0, "mix": "add", "amount": 1.0},
      summary="A height picture {width} wide, {height} high")  # fmt: skip
def _terrain_image(ctx, inputs, p):
    """Raises the terrain by a height picture: a real elevation map, or one painted or sculpted elsewhere. Later stages
    add detail, layers, rocks and cliffs to it."""
    from ..terrain import heightmap as HM

    if not p["path"]:
        return {"terrain": _need(ctx, inputs)}
    try:
        version = HM.stamp(p["path"])
    except OSError as e:
        raise GraphError(f"node {ctx.node_id!r}: can't read the height picture: {e}") from None
    return _stage(ctx, inputs, {"kind": "image", **p, "center": list(p["center"])[:2], "stamp": version})


@node("terrain_climate", "Terrain Climate", "terrain", "terrain", inputs=[TERRAIN_IN], outputs=[TERRAIN_OUT],
      params={"snow_line": _m("Snow line", -1e4, 1e4, (0.0, 4000.0), 10.0, 0),
              "snow_blend": _m("Snow blend", 0.0, 2000.0, (0.0, 400.0), 5.0, 0),
              "snow_slope": _m("Snow holds to", 0.0, 90.0, (20.0, 70.0), 1.0, 0, "°", "Steeper than this sheds snow"),
              "wind": _m("Wind from", -360.0, 360.0, (0.0, 360.0), 1.0, 0, "°", "Direction the moist air blows toward"),
              "shadow": _m("Rain shadow", 1.0, 1e5, (50.0, 3000.0), 10.0, 0, help="Height of ridge upwind that dries the air")},
      defaults={"snow_line": 2200.0, "snow_blend": 150.0, "snow_slope": 45.0, "wind": 270.0, "shadow": 600.0},
      summary="Snow above {snow_line}")  # fmt: skip
def _terrain_climate(ctx, inputs, p):
    """Snow line and rain: snow above the line (not on cliffs), less rain in the lee of ridges. Feeds Auto
    Material and Scatter."""
    return _stage(ctx, inputs, {"kind": "climate", **{k: p[k] for k in p}})


@node("terrain_material", "Terrain Auto Material", "terrain", "terrain", inputs=[TERRAIN_IN], outputs=[TERRAIN_OUT],
      params={"rock_slope": _m("Rock from", 0.0, 90.0, (15.0, 60.0), 0.5, 1, "°"),
              "grass_line": _m("Grass up to", -1e4, 1e4, (0.0, 4000.0), 10.0, 0),
              "sand": _m("Sand", 0.0, 4.0, (0.0, 2.0), 0.05, 2, "", "Sand on lake shores and river beds"),
              "grass": _m("Grass", 0.0, 4.0, (0.0, 2.0), 0.05, 2, "", "0 for deserts")},
      defaults={"rock_slope": 32.0, "grass_line": 1900.0, "sand": 1.0, "grass": 1.0},
      summary="Rock from {rock_slope}, grass to {grass_line}")  # fmt: skip
def _terrain_material(ctx, inputs, p):
    """Splat weights by rule: rock on steep ground, scree below cliffs, sand by water, grass and dirt by height
    and rain, snow from Climate. Six weights that sum to one: rock, scree, dirt, grass, sand, snow."""
    return _stage(ctx, inputs, {"kind": "material", **{k: p[k] for k in p}})


# -- painted areas (docs/plans/painted-areas.md) ------------------------------------------------------
MAP_IN = Socket("map", "own_map")


def _area(ctx, inputs, s: dict) -> dict:
    """A stage that works where a map of the user's own says so, a mask, or both."""
    m = inputs.get("map")
    if m is not None:
        if any(k["kind"] == "fill" for k in m.data["marks"]):
            raise GraphError(f"node {ctx.node_id!r}: a map that is filled from the land can't cover the same land; use a Terrain Mask for "
                             "that, and lines, areas, spots or paint on the map")
        s["map"] = {"kind": "mask", "source": "map", "map": m.text, "frame": m.frame}
    return _stage(ctx, inputs, s)


@node("terrain_snow", "Terrain Snow", "terrain", "terrain", inputs=[TERRAIN_IN, MAP_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"type": ParamSpec("Snow", choices=tuple(SNOW_KINDS), help="fresh: soft and white; wind-packed: ridges cut by the wind; old: summer snow with hollows melted by the sun"),
              "depth": _m("Depth", 0.0, 100.0, (0.0, 4.0), 0.05, 2, help="How thick it lies where the map is 1"),
              "edge": _m("Edge width", 0.0, 50.0, (0.05, 3.0), 0.05, 2, help="How far in from the outline it takes to rise to its full depth"),
              "smooth": _m("Levels over", 0.1, 200.0, (0.5, 20.0), 0.1, 1, help="Hollows and humps up to this wide are filled and covered"),
              "fill": _m("Fill hollows", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "0: the same depth over every bump; 1: a level top, deep in hollows, with the highest stones bare"),
              "holds": _m("Holds to", 0.0, 90.0, (20.0, 70.0), 1.0, 0, "°", "Steeper ground than this sheds its snow"),
              "uneven": _m("Uneven depth", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Drifts: thicker here, thinner there"),
              "relief": _m("Surface relief", 0.0, 10.0, (0.0, 2.0), 0.05, 2, "x", "Height of the swells, wind ridges or sun hollows, x their real size"),
              "cups": _m("Sun hollows", 0.05, 5.0, (0.15, 1.2), 0.05, 2, help="How wide the hollows in old snow are"),
              "wind": _m("Wind towards", -360.0, 360.0, (0.0, 360.0), 1.0, 0, "°", "The way the ridges of wind-packed snow run"),
              "dirt": _m("Dirt", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Dust and small stones lying on it")},
      defaults=dict(SNOW_DEFAULTS),
      summary="{type} snow, {depth} deep")  # fmt: skip
def _terrain_snow(ctx, inputs, p):
    """Real snow on the land, as thick as you say, where your map says: paint it, draw round it, or trace it from a photo. It is part
    of the ground, not a colour on it: it fills hollows, thins out to an edge, leaves steep rock bare, and has the ground's finest
    detail near the camera. With no map or mask it lies everywhere."""
    return _area(ctx, inputs, {"kind": "snow", **{k: p[k] for k in p}})


@node("terrain_cover", "Terrain Cover", "terrain", "terrain", inputs=[TERRAIN_IN, MAP_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"material": ParamSpec("Material", choices=tuple(m for m in MATERIALS if m != "snow"), help="What the ground is made of there"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.05, 2, ""),
              "rough": _m("Broken edge", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Lets the edge run out in patches where the map is weaker"),
              "rough_size": _m("Patch size", 0.05, 100.0, (0.2, 10.0), 0.1, 1),
              "holds": _m("Holds to", 0.0, 90.0, (20.0, 90.0), 1.0, 0, "°", "Steeper ground than this keeps its own material")},
      defaults={"material": "grass", "strength": 1.0, "rough": 0.5, "rough_size": 2.0, "holds": 90.0},
      summary="{material} where the map says")  # fmt: skip
def _terrain_cover(ctx, inputs, p):
    """Makes the ground rock, scree, dirt, grass or sand where your map says, over what Terrain Auto Material chose. Several in a row
    lie over each other in order."""
    return _area(ctx, inputs, {"kind": "cover", **{k: p[k] for k in p}})


@node("terrain_scatter", "Terrain Scatter", "terrain", "terrain", inputs=[TERRAIN_IN, MASK_IN], outputs=[TERRAIN_OUT],
      params={"spacing": _m("Spacing", 0.05, 1e4, (0.5, 100.0), 0.1, 2, help="One candidate per cell this size"),
              "density": _m("Density", 0.0, 1.0, (0.0, 1.0), 0.01, 2, ""),
              "material": ParamSpec("On", choices=("any", *MATERIALS), help="Only where this material is"),
              "scale_min": _m("Scale min", 0.001, 1000.0, (0.1, 5.0), 0.01, 2, ""),
              "scale_max": _m("Scale max", 0.001, 1000.0, (0.1, 5.0), 0.01, 2, ""),
              "slope_max": _m("Max slope", 0.0, 90.0, (0.0, 90.0), 1.0, 0, "°"),
              "align": _m("Align to ground", 0.0, 1.0, (0.0, 1.0), 0.05, 2, ""),
              "assets": _i("Variants", 1, 256, (1, 16), "How many prototypes the points pick between"),
              "sink": _m("Sink", 0.0, 1.0, (0.0, 0.5), 0.01, 2, "", "Share of the scale sunk into the ground")},
      defaults={"spacing": 8.0, "density": 0.5, "material": "any", "scale_min": 0.6, "scale_max": 1.4,
                "slope_max": 60.0, "align": 0.5, "assets": 4, "sink": 0.1},
      summary="Points every {spacing} on {material}")  # fmt: skip
def _terrain_scatter(ctx, inputs, p):
    """Instance points (rocks, trees, scree) with scale, orientation and variant, the same in every tile:
    exported as a USD PointInstancer."""
    s = {"kind": "scatter", "spacing": p["spacing"], "density": p["density"],
         "material": "" if p["material"] == "any" else p["material"], "scale": [p["scale_min"], p["scale_max"]],
         "slope_max": p["slope_max"], "align": p["align"], "assets": p["assets"], "sink": p["sink"]}
    return _stage(ctx, inputs, s)


# -- out -----------------------------------------------------------------------------------------
@node("terrain_to_field", "Terrain To Field Model", "terrain", "terrain", inputs=[TERRAIN_IN], outputs=[FIELD_OUT],
      params={"center": _vec("Center", "Middle of the region to build (x, y)"),
              "size": _m("Tile size", 1.0, 1e5, (64.0, 4096.0), 1.0, 0, help="Width of the square region built"),
              "cell": _m("Near detail", 0.01, 100.0, (0.25, 30.0), 0.05, 2, help="Brick cell (finest level)"),
              "channels": ParamSpec("Materials", toggle=True, help="Store splat weights and flow in the bricks")},
      defaults={"center": (0.0, 0.0, 0.0), "size": 512.0, "cell": 2.0, "channels": True},
      summary="{size} of terrain in bricks of {cell}")  # fmt: skip
def _terrain_to_field(ctx, inputs, p):
    """Builds a region of the terrain into bricks: a field model the viewport and renderer draw directly, with
    splat weights and flow stored beside the surface. Polygons only on export."""
    from ..terrain.bricks import to_bricks
    from .import_nodes import StoreShape

    t = _need(ctx, inputs)
    half = float(p["size"]) / 2.0
    cx, cy = float(p["center"][0]), float(p["center"][1])
    cell = float(p["cell"])
    if half / cell > 4096:
        raise GraphError(f"node {ctx.node_id!r}: {p['size']} m at {cell} m is over 8192 cells across; "
                         "raise Near detail or build a smaller tile")
    box = (cx - half, cy - half, cx + half, cy + half)
    from splatchar.model.recipe import EXTERNALS

    from ..fields.model import FieldModel

    key = hashlib.sha1(json.dumps([t.key(), box, cell, bool(p["channels"])]).encode()).hexdigest()[:20]
    # built before and still shown (undo, redo, a recook): no second bake. EXTERNALS holds shapes weakly, the
    # field models hold them, so a tile no field shows any more is let go
    shape = EXTERNALS.get("import-terrain-" + key)
    if shape is None:
        try:
            st, _R = to_bricks(t, box, cell, name=ctx.node_id, channels=bool(p["channels"]))
        except (TerrainError, ValueError) as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        shape = StoreShape(st, "terrain-" + key).register()
    return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}



# version 2: scanned surfaces with real depth, fine ground round a spot or the camera's way, rocks and cliffs
ROCKS_IN = Socket("rocks", "field", multi=True)
_SURFACES = {k: f"{k.capitalize()} is" for k in MATERIALS}
_V2 = {
    "center": _vec("Center", "Middle of the region to build (x, y)"),
    "size": _m("Tile size", 1.0, 1e5, (64.0, 4096.0), 1.0, 0, help="Width of the square region built"),
    "cell": _m("Far detail", 0.01, 100.0, (0.25, 30.0), 0.05, 2, help="Brick cell away from the fine ground"),
    "hero": ParamSpec("Fine ground", toggle=True, help="Build the ground finer and finer towards a spot (Fine at), or "
                                                       "along the camera's way when Follow Camera is wired into Focus"),
    "at": _vec("Fine at", "Where the ground is finest (x, y), when nothing is wired into Focus"),
    "near": _m("Fine cell", 0.002, 10.0, (0.01, 0.2), 0.005, 3, help="Finest brick cell: the smallest stone that is real geometry"),
    "radius": _m("Fine radius", 0.1, 1000.0, (2.0, 30.0), 0.5, 1, help="How far the finest ground reaches; each ring after "
                                                                      "it has twice the cell and twice the reach"),
    "depth": _m("Texture depth", 0.0, 10.0, (0.0, 2.0), 0.05, 2, "x", "How far the textures stand out as geometry, x their real height (0: shading only)"),
    "midlevel": _m("Midlevel", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "The height in the texture that stays on the ground's own surface: 0 only adds, 1 only cuts in"),
    "fine": _m("Bump strength", 0.0, 10.0, (0.0, 2.0), 0.05, 2, "", "Strength of the relief too fine for the bricks, which is shading only (0: none)"),
    "texture_size": _m("Texture size", 0.05, 50.0, (0.25, 4.0), 0.05, 2, "x", "x the scanned textures' real size"),
    "crags": _m("Cliff detail", 0.0, 5.0, (0.0, 2.0), 0.05, 2, "x", "Cracks and broken blocks from scans of whole cliffs, on bare rock and cliffs: real depth as "
                "far as the bricks are fine enough, shading past that (0: none)"),
    "crags_size": _m("Cliff detail size", 0.05, 50.0, (0.25, 4.0), 0.05, 2, "x", "x the size the rock type cracks at"),
    "relief": _m("Ground relief", 0.0, 10.0, (0.0, 0.5), 0.01, 2, help="Height of the bumps and hollows between texture and terrain"),
    "relief_size": _m("Relief size", 0.05, 100.0, (0.5, 10.0), 0.1, 1),
    "patches": _m("Bare patches", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Soil and stones showing through grass and sand"),
    "tint": _m("Colour variation", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Large soft patches of lighter and darker ground"),
    "bands": _m("Rock bands", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "", "Lighter and darker beds across bare sandstone, limestone and slate"),
    "banks": _m("Dirt round rocks", 0.0, 5.0, (0.0, 2.0), 0.05, 2, "x", "How high earth and small stones have piled up against the foot of the rocks (0: they lie on bare ground)"),
    "stones": _m("Stones under cliffs", 0.0, 5.0, (0.0, 2.0), 0.05, 2, "x", "How much has broken off and gathered at the foot of cliffs: a bank of gravel, and loose copies of the rocks wired in (0: none)"),
    "max_bricks": _i("Brick limit", 1000, 5_000_000, (20_000, 1_000_000), "Stops a build that would take more fine bricks than this (about 1 KB each)"),
    **{k: ParamSpec(label, choices=("auto", *FG_MATERIALS), help="Which scanned surface it gets (auto: what the terrain is made of)") for k, label in _SURFACES.items()},
}


def _v2_from_1(p: dict) -> dict:
    """The old node's tile as it was: no fine ground, no relief, the textures only as shading."""
    q = {k: p[k] for k in ("center", "size", "cell") if k in p}
    return {**node_type("terrain_to_field", 2).defaults, **q, "hero": False, "depth": 0.0, "relief": 0.0, "patches": 0.0, "tint": 0.0, "bands": 0.0, "banks": 0.0, "stones": 0.0, "crags": 0.0}


@node("terrain_to_field", "Terrain To Field Model", "terrain", "terrain", inputs=[TERRAIN_IN, FOCUS_IN, ROCKS_IN],
      outputs=[FIELD_OUT, TERRAIN_OUT], version=2, upgrade=_v2_from_1, params=_V2,
      defaults={"center": (0.0, 0.0, 0.0), "size": 512.0, "cell": 2.0, "hero": True, "at": (0.0, 0.0, 0.0), "near": 0.02,
                "radius": 6.0, "depth": 1.0, "midlevel": 0.5, "fine": 1.0, "texture_size": 1.0, "crags": 1.0, "crags_size": 1.0, "relief": 0.12, "relief_size": 3.0, "patches": 0.4, "tint": 0.35, "bands": 0.6, "banks": 1.0, "stones": 1.0,
                "max_bricks": 400_000, **{k: "auto" for k in _SURFACES}},
      summary="{size} of terrain, {near} fine near the camera")  # fmt: skip
def _terrain_to_field_2(ctx, inputs, p):
    """Builds a region of the terrain into bricks with its real surface: scanned rock, scree, soil, grass, sand and snow
    whose stones are geometry near the camera. Wire Follow Camera into Focus to keep the finest ground under a moving
    camera, and rocks into Rocks to place them where Terrain Scatter says. Plants and things wired to its Terrain output
    stand on this ground, bumps and all. Polygons only on export."""
    from splatchar.model.recipe import EXTERNALS

    from ..fields.model import FieldModel
    from ..terrain import ground as TG
    from .import_nodes import StoreShape

    t = _need(ctx, inputs)
    half = float(p["size"]) / 2.0
    cx, cy = float(p["center"][0]), float(p["center"][1])
    cell = float(p["cell"])
    if half / cell > 4096:
        raise GraphError(f"node {ctx.node_id!r}: {p['size']} m at {cell} m is over 8192 cells across; "
                         "raise Far detail or build a smaller tile")
    box = (cx - half, cy - half, cx + half, cy + half)
    focus = inputs.get("focus")
    rocks = [f for f in (inputs.get("rocks") or []) if f is not None]
    key = hashlib.sha1(json.dumps([TG.VERSION, t.key(), box, {k: p[k] for k in _V2 if k != "center"}, focus, FG.textures(),
                                   [f.key() for f in rocks]], default=list).encode()).hexdigest()[:20]
    shape = EXTERNALS.get("import-terrain-" + key)
    if shape is None:
        try:
            *what, stores = _ground_parts(t, box, dict(p), focus, rocks)
            st = TG.build(t, *what, name=ctx.node_id, rocks=stores)
        except (TerrainError, ValueError) as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        shape = StoreShape(st, "terrain-" + key).register()
    return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id),
            "terrain": TG.BuiltTerrain(t, partial(_ground_parts, t, box, dict(p), focus, rocks))}


def _ground_parts(t, box, p, focus, rocks) -> tuple:
    """What the ground is built from: its box, far cell, surface and rock models."""
    from ..terrain import focus as TF
    from ..terrain import ground as TG

    lines, cell = None, float(p["cell"])
    if p["hero"]:
        runs = TF.parse(focus["path"]) if focus else []
        lines = (TF.lines(runs, TG.reader(t, cell), float(p["radius"]), bool(focus["look_at"])) if runs
                 else [([[float(p["at"][0]), float(p["at"][1])]], 0.0)])
    spec = TG.GroundSpec(
        path=lines, near=float(p["near"]), radius=float(p["radius"]), depth=float(p["depth"]), relief=float(p["relief"]),
        relief_size=float(p["relief_size"]), patches=float(p["patches"]), tint=float(p["tint"]), bands=float(p["bands"]), banks=float(p["banks"]), stones=float(p["stones"]), max_bricks=int(p["max_bricks"]),
        layers=FG.layers_of(TG.surfaces(t, [p[k] for k in _SURFACES]), scale=float(p["texture_size"]), height=float(p["depth"]),
                            midlevel=float(p["midlevel"]), fine=float(p["fine"])))
    spec.layers = (FG.cragged(spec.layers[0], float(p["crags"]), float(p["crags_size"])), *spec.layers[1:])
    return box, cell, spec, [st for f in rocks for st in rock_stores(f)]


def rock_stores(f) -> list:
    """The models a field gives Terrain Scatter to place: each different rock of a Rock node that makes several, else the
    field itself as bricks."""
    from splatchar.model.recipe import EXTERNALS

    from .field_nodes import view_bricks
    from .import_nodes import store_of

    st = store_of(f)
    if st is None:
        return [view_bricks(f, 96, False)]
    parts = getattr(EXTERNALS.get(f.nodes[f.root]["ref"]), "parts", None)
    return [s.store for s in parts] if parts else [st]


@node("terrain_cliffs", "Terrain Cliffs", "terrain", "terrain", inputs=[TERRAIN_IN], outputs=[TERRAIN_OUT],
      params={"rock": ParamSpec("Rock type", choices=tuple(ROCK_TYPES), help="How the cliffs crack and layer"),
              "block": _m("Block size", 0.1, 200.0, (0.5, 12.0), 0.1, 1, help="Distance between the main cracks"),
              "depth": _m("Depth", 0.0, 3.0, (0.0, 1.5), 0.05, 2, "", "How deep blocks have broken out, x the block size"),
              "slope": _m("Cliffs from", 0.0, 90.0, (25.0, 65.0), 1.0, 0, "°", "Steeper rock than this is broken into cliffs"),
              "fallen": _m("Fallen blocks", 0.0, 1.0, (0.0, 1.0), 0.05, 2, ""),
              "ledges": _m("Ledges", 0.0, 10.0, (0.0, 3.0), 0.05, 2, "", "How far soft layers are worn back, x the rock type's own"),
              "crack": _m("Crack width", 0.0, 10.0, (0.0, 4.0), 0.05, 2, "", "x the rock type's own"),
              "rough": _m("Roughness", 0.0, 10.0, (0.0, 3.0), 0.05, 2, "", "x the rock type's own"),
              "strength": _m("Strength", 0.0, 1.0, (0.0, 1.0), 0.05, 2, "")},
      defaults={"rock": "sandstone", "block": 3.0, "depth": 0.6, "slope": 42.0, "fallen": 0.4, "ledges": 1.0, "crack": 1.0,
                "rough": 1.0, "strength": 1.0},
      summary="{rock} cliffs from {slope}")  # fmt: skip
def _terrain_cliffs(ctx, inputs, p):
    """Breaks the terrain's steep rock into real blocks, ledges, cracks and overhangs, in 3D. Shows where the ground is
    built finely enough to hold them (Terrain To Field Model); the map and height exports keep the plain slope."""
    return _stage(ctx, inputs, {"kind": "cliffs", **{k: p[k] for k in p}})


def terrain_of(value) -> Terrain | None:
    """The terrain a node output holds, if any."""
    return value if isinstance(value, Terrain) else None



KEY_EXTRA["terrain_to_field"] = lambda run, node_id: FG.textures()  # installing the scanned surfaces cooks it again
