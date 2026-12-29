# SPDX-License-Identifier: GPL-3.0-or-later
"""Parameter metadata: labels, units, hard limits and soft (slider) ranges.

Hard limits are enforced by the command API, so an agent gets a clear error
instead of a scene that explodes. Soft ranges are what the UI's sliders and
drag-scrubbing cover by default; typing a value can go past them up to the
hard limits.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

INF = float("inf")

# A choice whose own word is not what Blender or Houdini writes in the list. The key stays in files and commands.
CHOICE_NAMES = {
    "prim": "Face", "own": "Local", "scene": "Global", "centre": "Center", "colour": "Color", "grey": "Gray", "grey rock": "Gray Rock",
    "flower.colour": "Flower Color", "flower.fruit_colour": "Fruit Color", "none": "None", "nothing": "None", "nothing outside": "Clip",
    "hold the edge": "Extend", "matt": "Diffuse", "color or four": "Color", "number": "Float", "glow": "Emission", "any way": "Any Direction",
    "toon_glossy": "Toon Glossy", "divide_round": "Round Division", "divide_floor": "Floor Division", "divide_ceil": "Ceiling Division",
    "less_than": "Less Than", "arcsine": "Arcsine", "stepped": "Constant", "smoother": "Smoother Step", "xy": "XY", "rgb": "RGB", "hsv": "HSV",
    "hsl": "HSL", "fbm": "fBM", "f1": "F1", "f2": "F2", "smooth_f1": "Smooth F1", "voronoi_f1": "Voronoi F1", "voronoi_f2": "Voronoi F2",
    "voronoi_f3": "Voronoi F3", "voronoi_f4": "Voronoi F4", "mig": "MIG", "tig": "TIG", "nurbs": "NURBS", "poly": "Poly", "ngon": "Polygon",
    "schwarz_p": "Schwarz P", "aluminium": "Aluminum", "axis_angle": "Axis Angle", "millimetres": "Millimeters", "metres": "Meters",
    "limewashed": "Limewashed", "bounding box": "Bounding Box", "same id": "Same ID", "ease in": "Ease In", "ease out": "Ease Out",
    "there and back": "Ping-Pong", "again and again": "Loop", "ping_pong": "Ping-Pong", "vertex": "Face Corner", "detail": "Detail", "expo": "Exponential",
    "quad": "Quadratic", "quart": "Quartic", "quint": "Quintic", "circ": "Circular", "together": "Uniform", "each axis": "Per Axis",
    "one lamp": "One Light", "all lamps": "All Lights", "each look": "Each Material", "by look": "By Look", "upper case": "Uppercase", "lower case": "Lowercase",
    "backwards": "Reverse", "yes/no": "Boolean", "xform": "Transform", "imax_15_70": "IMAX 15/70",
    "65mm_5_perf": "65 mm 5-perf", "super_35": "Super 35", "academy_35": "Academy 35", "super_16": "Super 16", "super_8": "Super 8",
    "alexa_mini_lf": "ALEXA Mini LF", "alexa_35": "ALEXA 35", "alexa_65": "ALEXA 65", "red_vv": "RED VV", "aps_c": "APS-C",
    "vistavision": "VistaVision", "top_bottom": "Top-Bottom", "bottom_top": "Bottom-Top", "left_right": "Left-Right", "right_left": "Right-Left",
    "off_axis": "Off-Axis", "toe_in": "Toe-In", "in finals": "Final Render Only", "as it comes": "Default", "as they need": "As Needed",
    "as scanned": "As Scanned", "mars_plain": "Mars Plain", "giants_causeway": "Giant's Causeway", "sci-fi": "Sci-Fi", "two cut": "Two Corners Cut",
    "leanto": "Lean-to", "rect": "Rectangle", "push in": "Push In", "pull out": "Pull Out", "go on": "Continue", "set to": "Set", "bit_and": "Bitwise And", "bit_or": "Bitwise Or", "bit_xor": "Bitwise Xor", "bit_not": "Bitwise Not",
}
# the same word means another thing in these settings: (the setting's label, its word) -> what the list shows
SETTING_CHOICES = {
    ("Mode", "share"): "Factor", ("Mode", "metres"): "Length", ("Mode", "spacing"): "Length", ("Mode", "distance"): "All", ("Mode", "along edges"): "Connected",
    ("Action Crop", "own"): "Custom", ("Interpolation", "steady"): "Linear", ("Mode", "round one"): "Around the First", ("Mode", "along a chain"): "Connected",
    ("Type", "things"): "Objects", ("Mapping", "nearest place"): "Nearest", ("Number", "value and most"): "Value and Max", ("Cloud Cover", "pouches"): "Mammatus",
    ("Data Type", "number"): "Integer", ("Interpolation Type", "stepped"): "Stepped Linear", ("Interpolation Type", "smooth"): "Smooth Step",
    ("Color Space", "colour"): "sRGB", ("Color Space", "data"): "Non-Color", ("Blending Mode", "burn"): "Color Burn", ("Blending Mode", "dodge"): "Color Dodge",
    ("Profile", "chamfer"): "Flat", ("Fit Type", "count"): "Fixed Count", ("Fit Type", "length"): "Fit Length",
    ("Mode", "number"): "Index", ("Mapping", "number"): "Index", ("Interpolation", "stepped"): "Stepped Linear", ("Color", "own"): "Custom",
    ("Selection Type", "numbers"): "By Number", ("Flow Type", "body"): "Geometry", ("Emission Type", "body"): "Geometry", ("Transform Space", "own"): "Local", ("Transform Space", "scene"): "Global",
    **{(d, k): w for d in ("Domain", "Original Domain", "New Domain") for k, w in (("vertex", "Face Corner"), ("prim", "Face"), ("detail", "Geometry"))},
    ("Type", "push"): "Force", ("Type", "magnet"): "Magnetic", ("Type", "spring"): "Harmonic",
    ("Z Direction", "both"): "Both Z", ("Z Direction", "front"): "+Z", ("Z Direction", "back"): "-Z",
    ("Align X", "middle"): "Center", ("Align X", "spread"): "Flush", ("Align Y", "first line"): "Top Baseline", ("Align Y", "last line"): "Bottom Baseline",
    ("Overflow", "shrink"): "Scale to Fit", ("Overflow", "cut"): "Truncate", ("Mode", "least twist"): "Minimum Twist", ("Mode", "level"): "Z-Up",
    ("Offset Method", "each step"): "Offset", ("Offset Method", "the whole row"): "Endpoint", ("Interpolation", "mixed"): "Interpolated", ("Level", "note"): "Info",
    ("Mode", "even"): "Grid", ("Operation", "less_equal"): "Less Than or Equal", ("Operation", "greater_equal"): "Greater Than or Equal",
    ("Operation", "dot"): "Dot Product", ("Mode", "dot"): "Dot Product", ("Mode", "element"): "Element-Wise", ("Rounding Mode", "ceil"): "Ceiling",
}
_SMALL = {"and", "of", "to", "by", "the", "in", "on", "a", "for", "but", "at", "over"}


def choice_name(word: str, setting: str = "") -> str:
    """A choice as a list shows it, in title case as Blender writes them: blackman_harris is Blackman Harris. ``setting``: the label
    of the setting it is a choice of."""
    if word == "own" and setting.endswith("Color"):
        return "Custom"
    if (setting, word) in SETTING_CHOICES:
        return SETTING_CHOICES[(setting, word)]
    if word.lstrip("+-") in ("x", "y", "z"):
        return word.upper()
    if word in CHOICE_NAMES:
        return CHOICE_NAMES[word]
    head, dot, tail = word.partition(".")
    if dot and head.isalpha() and tail:  # a plant's setting: crown.profile.1
        return f"{choice_name(head)}: {choice_name(tail.replace('.', ' ').replace('colour', 'color'))}"
    parts = word.replace("_", " ").split()
    return " ".join(w if any(c.isupper() for c in w) or (i and w in _SMALL) else w[:1].upper() + w[1:] for i, w in enumerate(parts))


@dataclass(frozen=True)
class ParamSpec:
    label: str
    unit: str = ""
    min: float = -INF
    max: float = INF
    soft_min: float = -1.0
    soft_max: float = 1.0
    step: float = 0.01
    decimals: int = 3
    vector: bool = False
    help: str = ""
    integer: bool = False
    choices: tuple[str, ...] = ()  # a pick from a list (shown as a drop-down) instead of a number
    text: bool = False  # a line of text (an attribute or group name, a pattern, an expression)
    max_len: int = 1024
    toggle: bool = False  # on/off (shown as a check box)
    zero: str = ""  # the word a field shows at its lowest number, when that means no limit or someone else's setting

    def check(self, name: str, value) -> None:
        if self.text:
            if not isinstance(value, str):
                raise ValueError(f"{name} must be text, got {value!r}")
            if len(value) > self.max_len:
                raise ValueError(f"{name} is longer than {self.max_len} characters")
            return
        if self.toggle:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, got {value!r}")
            return
        if self.choices:
            if value not in self.choices:
                raise ValueError(f"{name} must be one of {', '.join(self.choices)}; got {value!r}")
            return
        if self.vector and not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} needs 3 values (x, y, z), got {value!r}")
        values = list(value) if self.vector else [value]
        if self.vector and len(values) != 3:
            raise ValueError(f"{name} needs 3 values (x, y, z), got {len(values)}")
        for v in values:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(f"{name} must be a number, got {v!r}")
            if not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
            if self.integer and not isinstance(v, int):
                raise ValueError(f"{name} must be a whole number, got {v!r}")
            if not (self.min <= v <= self.max):
                raise ValueError(f"{name} = {v} is outside its limits [{_fmt(self.min)}, {_fmt(self.max)}] {self.unit}".rstrip())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["choices"] = list(self.choices)
        for k in ("min", "max"):
            if abs(d[k]) == INF:
                d[k] = None  # JSON has no infinity
        return d


class LinesSpec(ParamSpec):
    """A text to read, of many lines (not a name, a pattern or stored data): the app gives it a larger box."""


def zero_word(s: ParamSpec) -> str:
    """The word a field shows at its lowest number where that stands for something else ("" where it is just a number)."""
    if s.zero and not s.vector:
        return s.zero
    if s.min != 0 or s.vector:
        return ""
    if re.search(r"\b0(:| is| =)? (no (end|limit)|unlimited)\b", s.help):
        return "None"
    return "Auto" if re.search(r"\b0(:| is| =)? auto(matic)?\b", s.help) else ""


def _fmt(v: float) -> str:
    return "∞" if v == INF else "-∞" if v == -INF else f"{v:g}"


# the sound engine's acoustic materials (audio/modal/materials.py; a test keeps the two lists equal)
SOUND_MATERIALS = ("auto", "ceramic", "glass", "wood", "plastic", "iron", "polycarbonate", "steel", "brass",
                   "aluminium", "titanium", "concrete", "stone", "leather", "rubber")  # fmt: skip

# destruction/materials.py and destruction/fracture.py (a test keeps these lists equal)
STRUCTURAL_MATERIALS = ("concrete", "brick", "stone", "sandstone", "glass", "cast_iron", "timber", "oak", "pine", "steel",
                        "spring_steel", "plasterboard", "sheet_steel", "aluminium", "titanium", "ice", "rust", "frost", "moss", "salt", "quartz")  # fmt: skip
FRACTURE_STYLES = ("auto", "voronoi", "concrete", "glass", "wood", "stone")

# Positions are limited to +-10 km: past that float32 loses centimetre precision.
_POS = dict(unit="m", min=-10_000.0, max=10_000.0, soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)

_HEAT = {
    "material": ParamSpec("Solidifies As", choices=("none", "aluminium", "steel", "cast_iron", "titanium", "ice"),
                          help="Molten metal (or water, as ice) that cools and sets solid; none = never freezes"),
    "temperature": ParamSpec("Temperature", "K", 0.0, 5000.0, 250.0, 2000.0, 1.0, 1,
                             help="How hot it starts (aluminum melts at 933 K, steel 1,783 K, ice 273 K)"),
    "ambient": ParamSpec("Ambient Temperature", "K", 1.0, 2000.0, 200.0, 330.0, 1.0, 1,
                         help="The air and the tank it cools into"),
    "convection": ParamSpec("Air Cooling", "W/m²K", 0.0, 10000.0, 0.0, 100.0, 1.0, 1,
                            help="Heat the air carries off its free surface per degree (still air ~10, a fan ~50)"),
    "emissivity": ParamSpec("Emissivity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                            help="How strongly it radiates heat (liquid aluminum ~0.1, oxidised steel ~0.8)"),
    "contact": ParamSpec("Contact Cooling", "W/m²K", 0.0, 100000.0, 0.0, 10000.0, 10.0, 1,
                         help="Heat the floor and walls draw per degree where it rests on them (a steel mould "
                              "~2,000, sand ~300)"),
}
HEAT_DEFAULTS = {"material": "none", "temperature": 0.0, "ambient": 293.15, "convection": 10.0, "emissivity": 0.3,
                 "contact": 2000.0}

SPECS: dict[str, dict[str, ParamSpec]] = {
    "rigid_box": {
        "position": ParamSpec("Location", **_POS, help="Center of the box at frame 0"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="How the box is turned at frame 0, about X, then Y, then Z"),
        "half_extents": ParamSpec("Half Size", "m", 0.005, 50.0, 0.01, 0.5, 0.005, vector=True,
                                  help="Half the box's width, depth and height"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 50.0, 5000.0, 10.0, 1,
                             help="Water is 1000. Lighter boxes float, heavier ones sink"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Initial linear velocity"),
        "sound_material": ParamSpec("Sound Material", choices=SOUND_MATERIALS,
                                    help="What it sounds like when it hits, slides or rolls. "
                                         "auto picks the material nearest its density"),
        "friction": ParamSpec("Friction", "", 0.0, 10.0, 0.0, 1.0, 0.01, 2, help="How well it grips: 0 slides like ice, 1 like rubber. The mean of two that meet counts"),
        "bounce": ParamSpec("Bounciness", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                            help="How much of its speed it comes back with: 0 stays down, 1 bounces for ever. Of two that "
                                 "meet, the bouncier decides"),
        "spin": ParamSpec("Angular Velocity", "°/s", -20000.0, 20000.0, -720.0, 720.0, 5.0, 1, vector=True,
                          help="How fast it turns at the start, about its middle"),
        "move_damping": ParamSpec("Damping", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3,
                                  help="Share of its speed it loses each second, as in thick air"),
        "turn_damping": ParamSpec("Damping Rotation", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3,
                                  help="Share of its spin it loses each second"),
        "asleep": ParamSpec("Start Deactivated", choices=("off", "on"),
                            help="on: it stays where it is, even in the air, until something touches it"),
    },
    "liquid_points": {
        "cell": ParamSpec("Cell Size", "m", 0.001, 2.0, 0.004, 0.1, 0.001, 4,
                          help="Detail: 8 particles a cell; twice the drop size keeps about one particle per drop"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 500.0, 10000.0, 10.0, 1,
                             help="Density of the liquid (molten steel ~7000, aluminum ~2400)"),
        "viscosity": ParamSpec("Viscosity", "Pa·s", 0.0, 100_000.0, 0.0, 20.0, 0.001, 4,
                               help="Viscosity: molten metal 0.001 to 0.007, honey 10. Hot metal thickens from there as it sets"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Velocity each drop is born with"),
        **_HEAT,
    },
    "mpm_domain": {
        "lo": ParamSpec("Min Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Where the grid starts counting; the material is free to leave it (no walls)"),
        "hi": ParamSpec("Max Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Upper corner of the starting area (not a wall)"),
        "cell": ParamSpec("Cell Size", "m", 0.002, 2.0, 0.01, 0.1, 0.005, 4,
                          help="Detail: 8 particles a cell; half the cell = 8 times the particles"),
        "ground": ParamSpec("Ground", toggle=True, help="The ground (z = 0) holds the material when there is no tank"),
        "friction": ParamSpec("Friction", "", 0.0, 5.0, 0.0, 1.5, 0.05, 2,
                              help="Friction of the ground"),
        "kill_below": ParamSpec("Kill Height", "m", -100_000.0, 10_000.0, -50.0, 0.0, 0.5, 2,
                                help="Material that falls below this height leaves the sim"),
        "max_blocks": ParamSpec("Max Blocks", "blocks", 1, 50_000_000, 10_000, 4_000_000, 10_000, 0, integer=True,
                                help="Most grid blocks (about 3 KB each); past it the frame stops with an error"),
    },
    "mpm_body": {
        "material": ParamSpec("Material", choices=("sand", "powder_snow", "packed_snow", "mud", "jelly"),
                              help="sand: dry grains that pile and pour; powder snow: fresh and light, boots sink "
                                   "in and it puffs apart; packed snow: snowballs and trodden snow, holds prints and "
                                   "breaks in clumps; mud: flows once pushed past its yield stress; jelly: springs "
                                   "back"),
        "shape": ParamSpec("Shape", choices=("box", "sphere", "cylinder", "model"),
                           help="Fill the box, the ball or upright cylinder inside it, or a field model (named under Model)"),
        "lo": ParamSpec("Min Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Lower corner of the body"),
        "hi": ParamSpec("Max Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Upper corner of the body"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Starting velocity of the whole body (a thrown snowball)"),
        "density": ParamSpec("Density", "kg/m³", 0.0, 50000.0, 0.0, 3000.0, 10.0, 1,
                             help="0: the material's own (sand 1600, snow 400, mud 1700)"),
        "stiffness": ParamSpec("Stiffness", "Pa", 0.0, 1.0e9, 0.0, 1.0e6, 1000.0, 0,
                               help="Young's modulus; 0: the material's own. Stiffer = more substeps"),
        "poisson": ParamSpec("Poisson Ratio", "", 0.0, 0.49, 0.0, 0.45, 0.01, 2, help="0: the material's own"),
        "friction_angle": ParamSpec("Friction Angle", "°", 0.0, 60.0, 0.0, 45.0, 0.5, 1,
                                    help="Sand: how steep it piles (about its angle of repose); 0: 32°"),
        "yield_stress": ParamSpec("Yield Stress", "Pa", 0.0, 1.0e6, 0.0, 1000.0, 1.0, 1,
                                  help="Mud: the shear stress it holds before it flows; 0: 1 kPa"),
        "viscosity": ParamSpec("Viscosity", "Pa·s", 0.0, 1.0e5, 0.0, 200.0, 0.5, 2,
                               help="Mud: how thick it flows once yielding; 0: 20 Pa·s"),
        "flow_index": ParamSpec("Flow Index", "", 0.0, 2.0, 0.0, 1.5, 0.05, 2,
                                help="Mud: 1 flows evenly (Bingham), below 1 thins the faster it flows; 0: 1"),
        "hardening": ParamSpec("Compression Hardening", "", 0.0, 30.0, 0.0, 20.0, 0.5, 1,
                               help="Snow: how fast it gets harder as it packs (xi); 0: the snow's own (4.5)"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                          help="Jitter of the particles' places (different grains, same body)"),
        "model": ParamSpec("Model", text=True, max_len=64, help="Shape model: the node of the field model it takes its shape from, stretched to the box"),
        "rotation": ParamSpec("Rotation", "°", -36000.0, 36000.0, -180.0, 180.0, 1.0, 1, vector=True, help="Turns the shape about its box's middle"),
        "flow": ParamSpec("Emission Type", choices=("body", "inflow"), help="body: the shape is full at the start and drops; inflow: it pours steadily out of the shape"),
        "on": ParamSpec("Enabled", toggle=True, help="Inflow: pours while on; keyframe it to open and shut"),
        "start": ParamSpec("Start Time", "s", 0.0, 100_000.0, 0.0, 20.0, 0.1, 2, help="Inflow: when it starts to pour"),
        "lasts": ParamSpec("Duration", "s", 0.0, 100_000.0, 0.1, 30.0, 0.1, 2, help="Inflow: for how long. The whole pour takes memory from the start"),
        "litres": ParamSpec("Volume", "l/s", 0.0, 1.0e9, 0.0, 100.0, 0.1, 3, help="Inflow: litres a second; 0: a full stream, as much as its opening carries at its speed"),
        "speed": ParamSpec("Speed", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, 2, help="Inflow: how fast it comes out along the shape's own Z; with no speed at all it falls out"),
        "push_out": ParamSpec("Normal Velocity", "m/s", 0.0, 100.0, 0.0, 10.0, 0.05, 2, help="Inflow: speed away from the shape's surface; alone, it comes off the whole surface"),
        "inherit": ParamSpec("Inherit Velocity", "", -10.0, 10.0, 0.0, 1.0, 0.05, 2, help="Inflow: how much of the moving shape's speed it takes along"),
        "spread": ParamSpec("Spread", "°", 0.0, 180.0, 0.0, 60.0, 1.0, 1, help="Inflow: the cone it sprays into"),
        "uneven": ParamSpec("Random Speed", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="Inflow: up to this share faster or slower"),
    },
    "sim_scene": {
        "sand_water": ParamSpec("Sand and Water", toggle=True, help="Sand, snow, mud and jelly sink, float and wade in water"),
        "sand_air": ParamSpec("Sand and Air", toggle=True, help="Wind and smoke carry loose grains; heaps are walls to it"),
        "water_air": ParamSpec("Water and Air", toggle=True, help="Water is a wall to smoke; spray drags the air along"),
        "solids_water": ParamSpec("Solids and Water", toggle=True, help="Rigid bodies, field parts and characters in water"),
        "solids_sand": ParamSpec("Solids and Sand", toggle=True, help="Rigid bodies, field parts and characters in sand"),
        "solids_air": ParamSpec("Solids and Air", toggle=True, help="Rigid bodies and field parts in smoke and wind"),
        "cloth_water": ParamSpec("Cloth and Water", toggle=True, help="Cloth in water"),
        "cloth_sand": ParamSpec("Cloth and Sand", toggle=True, help="Cloth under and against sand and snow"),
        "cloth_air": ParamSpec("Cloth and Air", toggle=True, help="Smoke, wind and blasts blow cloth; it stirs them"),
        "hair_water": ParamSpec("Hair and Water", toggle=True, help="Hair gets wet, floats and is carried by water"),
        "hair_air": ParamSpec("Hair and Air", toggle=True, help="Smoke, wind and blasts blow hair"),
        "hair_cloth": ParamSpec("Hair and Cloth", toggle=True, help="Cloth lies on hair and is held up by it"),
        "handovers": ParamSpec("Phase Changes", "per frame", 0, 240, 0, 48, 1, 0, integer=True,
                               help="The fewest times a frame the sims pass forces on; 0: automatic. More is stiffer "
                                    "and slower"),
    },
    "liquid_body": {
        "shape": ParamSpec("Shape", choices=("box", "sphere", "cylinder", "model"),
                           help="Fill the box, the ball or upright cylinder inside it, or a field model (named under Model)"),
        "lo": ParamSpec("Min Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Lower corner of the water"),
        "hi": ParamSpec("Max Corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Upper corner of the water"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Starting velocity of the whole body (water thrown from a bucket), or of the water an "
                                   "inflow brings in, along the world's axes"),
        "cell": ParamSpec("Cell Size", "m", 0.002, 2.0, 0.005, 0.1, 0.005, 4,
                          help="Detail: 8 particles a cell; half the cell = 8 times the particles. No box to "
                               "size: the grid follows the water"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 500.0, 2000.0, 10.0, 1,
                             help="Water 1000, sea water 1025"),
        "flip": ParamSpec("FLIP Ratio", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                          help="FLIP share: 1 lively and splashy, 0 calm and smooth (APIC)"),
        "viscosity": ParamSpec("Viscosity", "Pa·s", 0.0, 100_000.0, 0.0, 20.0, 0.1, 3,
                               help="Viscosity: water 0.001 (leave 0), oil 0.1, honey 10, tar 100 and more"),
        "tension": ParamSpec("Surface Tension", "N/m", 0.0, 100.0, 0.0, 1.0, 0.01, 3,
                             help="Pulls small drops round: water 0.072. Shows only on drops and ripples a few "
                                  "cells across, and needs smaller steps there"),
        "contact_angle": ParamSpec("Contact Angle", "°", 5.0, 175.0, 5.0, 175.0, 1.0, 0,
                                   help="With surface tension: under 90 the liquid wets walls, over 90 it beads"),
        "foam": ParamSpec("Foam", "", 0.0, 100.0, 0.0, 5.0, 0.1, 2,
                          help="Foam, bubbles and fine spray where the water breaks: 0 none, 1 plenty"),
        "foam_life": ParamSpec("Foam Lifetime", "s", 0.05, 600.0, 0.5, 20.0, 0.1, 2,
                               help="Fresh water's foam goes in 1 to 3 seconds, the sea's stays 5 to 20"),
        "ocean_wind": ParamSpec("Wind Velocity", "m/s", 0.0, 60.0, 0.0, 30.0, 0.5, 1,
                                help="Over 0 the water is a piece of open sea with this wind's waves (10 fresh, 20 a "
                                     "gale); its box only says where still water's level is (its top) and where "
                                     "the sea is drawn round. Full water comes by itself where something floats"),
        "ocean_fetch": ParamSpec("Fetch", "km", 0.05, 5000.0, 1.0, 500.0, 1.0, 1,
                                 help="How far the wind has blown over the water: longer makes higher, longer waves"),
        "ocean_direction": ParamSpec("Wind Direction", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 0,
                                     help="Where the wind blows to, from the X axis"),
        "ocean_depth": ParamSpec("Ocean Depth", "m", 0.0, 11_000.0, 0.0, 100.0, 1.0, 1,
                                 help="Shallow water lowers and steepens the waves; 0 is deep sea"),
        "ocean_extent": ParamSpec("Spatial Size", "m", 0.0, 5000.0, 0.0, 200.0, 1.0, 1,
                                  help="How far the open sea is drawn round the simulated piece"),
        "ocean_reach": ParamSpec("Simulated Margin", "m", 0.0, 500.0, 0.0, 50.0, 0.5, 1,
                                 help="How far round each thing in the sea water is fully simulated; 0 picks it by "
                                      "the thing's size"),
        "whitecaps": ParamSpec("Whitecaps", "", 0.0, 10.0, 0.0, 3.0, 0.1, 2,
                               help="Foam where the open sea's waves break: 1 covers as much of it as this wind does "
                                    "at sea, 0 none"),
        "ocean_height": ParamSpec("Wave Height", "", 0.0, 10.0, 0.0, 3.0, 0.05, 2,
                                  help="Scales every wave: 1 is what this wind raises"),
        "ocean_chop": ParamSpec("Choppiness", "", 0.0, 3.0, 0.0, 2.0, 0.05, 2,
                                help="Sharper crests and flatter troughs: 1 as at sea, 0 round waves"),
        "ocean_shortest": ParamSpec("Smallest Wave", "m", 0.0, 1000.0, 0.0, 20.0, 0.1, 2,
                                    help="Leaves out waves shorter than this; 0 keeps all the cells can hold (8 cells long)"),
        "ocean_alignment": ParamSpec("Alignment", "", 0.0, 50.0, 0.0, 5.0, 0.1, 2,
                                     help="1 as measured at sea, 0 every way alike, more: long parallel crests"),
        "ocean_against": ParamSpec("Opposing Waves", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                   help="Share kept of the waves that run into the wind: 1 as at sea, 0 none"),
        "ocean_peak": ParamSpec("Sharpness Peak", "", 1.0, 20.0, 1.0, 7.0, 0.1, 1,
                                help="How alike the big waves are: 3.3 a growing sea, 1 a mixed one after days of wind, 7 "
                                     "nearly a swell"),
        "foam_speed": ParamSpec("Min Foam Speed", "m/s", 0.01, 100.0, 0.1, 5.0, 0.05, 2,
                                help="Slower water makes no foam, bubbles or spray; lower for small, close shots"),
        "foam_rise": ParamSpec("Bubble Buoyancy", "m/s", 0.0, 10.0, 0.0, 1.0, 0.01, 2,
                               help="How fast bubbles come up: millimeter ones 0.25"),
        "foam_most": ParamSpec("Max Foam Particles", "", 64, 5_000_000, 10_000, 1_000_000, 10_000, 0, integer=True,
                               help="Specks of foam, bubbles and spray there can be at once"),
        "foam_spray": ParamSpec("Show Spray", toggle=True, help="Draw the foam's fine spray in the air"),
        "foam_bubbles": ParamSpec("Show Bubbles", toggle=True, help="Draw the bubbles under the surface"),
        "step_cells": ParamSpec("CFL Condition", "", 0.1, 5.0, 0.25, 3.0, 0.05, 2,
                                help="How far water may move in one step: less is more exact and slower, more is quicker "
                                     "and rougher"),
        "most_steps": ParamSpec("Max Substeps", "", 0, 100_000, 0, 1000, 10, 0, integer=True,
                                help="Holds a frame to this many steps however fast the water is; 0: no limit"),
        "surface_radius": ParamSpec("Particle Radius", "", 0.3, 4.0, 0.6, 2.0, 0.05, 2,
                                    help="How far outside its particles the drawn surface lies, in particle spacings: more "
                                         "joins thin sheets, less thins them"),
        "surface_smooth": ParamSpec("Surface Smoothing", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                    help="1 smooth, 0 shows every particle's lump"),
        "surface_detail": ParamSpec("Surface Detail", "", 0.25, 4.0, 0.5, 2.0, 0.25, 2,
                                    help="Finer or coarser drawn surface than the usual four cells to one of the water's"),
        "flow": ParamSpec("Flow Type", choices=("body", "spring", "drain", "rain", "lake", "inflow", "outflow"),
                          help="body: the shape full of water. inflow: a tap or hose that pours into the full water; outflow: "
                               "a drain or pump that takes it out. The others make a river or flood that runs over the "
                               "ground: a spring pours in, a drain takes out, rain falls over the box, a lake fills its "
                               "hollow to the box's top"),
        "flow_rate": ParamSpec("Flow Rate", "m³/s", 0.0, 1_000_000.0, 0.0, 50.0, 0.1, 3,
                               help="How much a spring gives or a drain takes (a brook 1, a small river 20); for rain "
                                    "millimeters an hour (heavy 50)"),
        "roughness": ParamSpec("Bed Roughness", "", 0.0, 1.0, 0.01, 0.1, 0.005, 3,
                               help="How the ground slows a river (Manning's n): concrete 0.015, a clean channel 0.03, "
                                    "a rocky brook 0.05"),
        "map_cell": ParamSpec("River Cell Size", "m", 0.0, 100.0, 0.0, 2.0, 0.05, 3,
                              help="Detail of a river where it is not fully simulated; 0: four times the cell size"),
        "on": ParamSpec("Enabled", toggle=True, help="An inflow or outflow turned off does nothing; keyframe it to open and shut a tap"),
        "model": ParamSpec("Model", text=True, max_len=64,
                           help="With shape model: the graph node of a field model (an imported mesh is one). It is "
                                "stretched to the box"),
        "rotation": ParamSpec("Rotation", "°", -3600.0, 3600.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="Turns the shape about its box's middle. An inflow's Speed goes along its own Z"),
        "attach_to": ParamSpec("Parent", text=True, max_len=64,
                               help="A rigid or animated box an inflow or outflow moves and turns with; its box and rotation "
                                    "are then in that box's own frame (a hose on a cart)"),
        "litres": ParamSpec("Inflow Volume Rate", "L/s", 0.0, 1.0e9, 0.0, 20.0, 0.05, 3,
                            help="How much an inflow gives or an outflow takes: a kitchen tap 0.15, a garden hose 0.3, a fire "
                                 "hose 15. 0: an inflow gives what its speed carries through the shape, or keeps the shape "
                                 "full when it has none; an outflow takes all that enters it"),
        "speed": ParamSpec("Speed", "m/s", -200.0, 200.0, 0.0, 20.0, 0.1, 2,
                           help="Of the water an inflow brings in, along the shape's own Z axis. 0 with Litres set: as fast "
                                "as that much needs to get through the shape"),
        "push_out": ParamSpec("Normal Velocity", "m/s", -200.0, 200.0, 0.0, 10.0, 0.1, 2,
                              help="Speed away from an inflow's surface on every side (a sprinkler, a burst)"),
        "inherit": ParamSpec("Inherit Velocity", "", -10.0, 10.0, 0.0, 1.0, 0.05, 2,
                             help="How much of a moving inflow's own velocity its water starts with: 1 as a real hose, 0 none"),
        "spread": ParamSpec("Spread", "°", 0.0, 80.0, 0.0, 45.0, 0.5, 1,
                            help="An inflow's water leaves within a cone this wide to each side: a jet 0, a spray nozzle 20"),
        "grow": ParamSpec("Surface Emission", "m", 0.0, 1000.0, 0.0, 0.5, 0.005, 3,
                          help="Makes the shape bigger all round without changing its box"),
        "skin": ParamSpec("Surface Only", toggle=True,
                          help="Only a layer one cell thick inside the shape's surface holds, gives or takes water (for thin "
                               "or open models)"),
        "least_steps": ParamSpec("Min Substeps", "", 0, 100_000, 0, 100, 1, 0, integer=True,
                                 help="Takes at least this many steps a frame; 0: as few as the water's speed allows"),
        **_HEAT,
        "ground": ParamSpec("Ground", toggle=True,
                            help="The ground (z = 0) holds the water when there is no tank"),
        "kill_height": ParamSpec("Kill Height", "m", -100_000.0, 100_000.0, -200.0, 0.0, 1.0, 1,
                                 help="Water that falls below this stops for good (off the edge of the world)"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                          help="Jitter of the particles' places"),
    },
    "force": {
        "type": ParamSpec("Type", choices=("wind", "vortex", "magnet", "push", "turbulence", "drag", "spring", "bend"),
                          help="wind: moving air; vortex: air going round an axis; turbulence: swirling air; magnet: pulls iron "
                               "and steel; push: away from a point, line or plane, or one way; drag: slows things; spring: back "
                               "to a place; bend: makes what moves go in circles"),
        "on": ParamSpec("Enabled", toggle=True, help="Off: nothing feels it"),
        "position": ParamSpec("Location", "m", -100_000.0, 100_000.0, -5.0, 5.0, 0.01, vector=True, help="Where it stands"),
        "rotation": ParamSpec("Rotation", "°", -3600.0, 3600.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="It points along its own Z: where wind blows to, the vortex's axis, the magnet's north pole"),
        "attach_to": ParamSpec("Parent", text=True, max_len=64,
                               help="A rigid or animated box it moves and turns with; position and rotation are then in "
                                    "the box's own frame (a magnet on a crane)"),
        "shape": ParamSpec("Shape", choices=("everywhere", "beam", "ball"),
                           help="Wind only. everywhere: the whole scene; beam: a fan, slowing as it widens; ball: inside "
                                "the radius"),
        "speed": ParamSpec("Speed", "m/s", -500.0, 500.0, 0.0, 40.0, 0.5, 1,
                           help="Of the air: 5 a breeze, 15 a strong wind, 30 a storm. A vortex has it at its radius, and a "
                                "negative one turns the other way"),
        "radius": ParamSpec("Radius", "m", 0.001, 100_000.0, 0.05, 10.0, 0.01, 3,
                            help="Of the beam at its start, the ball, the vortex's core or the magnet"),
        "reach": ParamSpec("Max Distance", "m", 0.0, 100_000.0, 0.0, 50.0, 0.1, 2,
                           help="How far a beam, vortex or magnet goes before it has faded away; 0: no end"),
        "spread": ParamSpec("Spread", "°", 0.0, 80.0, 0.0, 45.0, 0.5, 1,
                            help="Beam: how fast it widens (a free jet of air: 7)"),
        "height": ParamSpec("Height", "m", 0.0, 100_000.0, 0.0, 50.0, 0.1, 2,
                            help="Vortex: from its foot to its top, 0 no end. Magnet: its length, pole to pole"),
        "inflow": ParamSpec("Inflow", "m/s", -500.0, 500.0, -10.0, 20.0, 0.1, 1,
                            help="Vortex: air drawn in towards the axis, at the radius (negative: blown out)"),
        "lift": ParamSpec("Lift", "m/s", -500.0, 500.0, -10.0, 40.0, 0.1, 1,
                          help="Vortex: updraft at the axis (negative: pulled down)"),
        "gusts": ParamSpec("Amplitude", "", 0.0, 5.0, 0.0, 1.0, 0.05, 2,
                           help="Share of the speed that comes and goes: 0 steady, 0.2 open country, 0.5 a town"),
        "gust_size": ParamSpec("Turbulence Size", "m", 0.001, 10_000.0, 0.1, 10.0, 0.05, 2, help="Size of the largest gusts"),
        "grip": ParamSpec("Air Resistance", "×", 0.0, 1000.0, 0.0, 10.0, 0.1, 2,
                          help="How hard the air takes hold: 1 is real, more moves heavy things too"),
        "stir": ParamSpec("Sand and Water Drag", "1/s", 0.0, 1000.0, 0.0, 20.0, 0.5, 1,
                          help="Carries the inside of water and sand along as well, not only what flies: a whirlpool. 0: as "
                               "real air, which cannot"),
        "strength": ParamSpec("Strength", "T", 0.0, 100.0, 0.0, 5.0, 0.1, 2,
                              help="Magnet: 0.4 a fridge magnet, 1.2 neodymium, 2 the strongest iron-core electromagnet"),
        "boost": ParamSpec("Strength Multiplier", "×", 0.0, 100_000.0, 0.0, 100.0, 0.5, 1,
                           help="Magnet: times the real pull, which fades within a few radii"),
        "repel": ParamSpec("Repel", toggle=True, help="Magnet: push away what it would pull"),
        "pulls": ParamSpec("Affects", text=True, max_len=1024,
                           help="Magnet: names of objects it takes for iron besides iron and steel ones, with commas "
                                "between (sand becomes iron filings, water ferrofluid)"),
        "push": ParamSpec("Strength", "m/s²", -5000.0, 5000.0, -50.0, 50.0, 0.5, 1,
                          help="Push: how hard, the same for light and heavy things (gravity is 9.8); below 0 it draws in. "
                               "Within the radius it weakens to nothing at the center"),
        "acts_from": ParamSpec("Source Shape", choices=("point", "line", "plane", "direction"),
                               help="Push, spring, drag and bend. point: its place; line: its axis; plane: the plane square to "
                                    "the axis; direction (push): one way everywhere, along the axis"),
        "stiffness": ParamSpec("Stiffness", "1/s²", 0.0, 10_000.0, 0.0, 200.0, 1.0, 1,
                               help="Spring: 40 swings about once a second"),
        "rest": ParamSpec("Rest Length", "m", 0.0, 100_000.0, 0.0, 5.0, 0.01, 3,
                          help="Spring: how far from its place things settle (point: a ball, line: a pipe)"),
        "damping": ParamSpec("Damping", "1/s", 0.0, 10_000.0, 0.0, 20.0, 0.1, 2,
                             help="Drag, push, spring, magnet: slows things in proportion to their speed"),
        "drag": ParamSpec("Quadratic Drag", "1/m", 0.0, 10_000.0, 0.0, 10.0, 0.05, 2,
                          help="Drag, push, spring, magnet: slows fast things most, with the square of their speed"),
        "bend": ParamSpec("Bend", "rad/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, 2,
                          help="Bend: how fast a path turns round the axis; the speed stays the same"),
        "zone": ParamSpec("Falloff Shape", choices=("sphere", "tube", "cone"),
                          help="sphere: with distance; tube: along the axis and across it; cone: along the axis and with the "
                               "angle to it"),
        "side": ParamSpec("Z Direction", choices=("both", "front", "back"), help="front: only where it points; back: only behind it"),
        "falloff": ParamSpec("Power", "", 0.0, 50.0, 0.0, 4.0, 0.1, 2,
                             help="How fast it weakens past Near: 1 / (1 + meters past it) to this power; 0: not at all"),
        "near": ParamSpec("Min Distance", "m", 0.0, 100_000.0, 0.0, 10.0, 0.05, 2, help="Whole up to here"),
        "far": ParamSpec("Max Distance", "m", 0.0, 100_000.0, 0.0, 50.0, 0.1, 2, help="Ends here; 0: no end"),
        "across_falloff": ParamSpec("Radial Power", "", 0.0, 50.0, 0.0, 4.0, 0.1, 2,
                                    help="Tube and cone: how fast it weakens away from the axis past Near across"),
        "across_near": ParamSpec("Radial Min Distance", "", 0.0, 100_000.0, 0.0, 10.0, 0.05, 2,
                                 help="Whole up to here: meters from the axis (tube) or degrees (cone)"),
        "across_far": ParamSpec("Radial Max Distance", "", 0.0, 100_000.0, 0.0, 50.0, 0.1, 2,
                                help="Ends here: meters from the axis (tube) or degrees (cone); 0: no end"),
        "churn": ParamSpec("Pulse Rate", "1/s", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="How fast the gusts change by themselves"),
        "world_gusts": ParamSpec("Global Gusts", toggle=True,
                                 help="On: moving the force moves it through its gusts; off: it carries them along"),
        "slip": ParamSpec("Cloth Slip", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                          help="Cloth: share of the wind along the sheet that slides past; 1: only wind square to it pushes"),
        "weights": ParamSpec("Weights", text=True, max_len=4096,
                             help="How strongly it acts on objects by name: flag 0.5, crate 0, * 2 (* is all others; 1 is normal, "
                                  "0 not at all, below 0 the other way)"),
        "moves": ParamSpec("Affect Location", toggle=True, help="Solid bodies are pushed along"),
        "turns": ParamSpec("Affect Rotation", toggle=True, help="Solid bodies are spun by it"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True, help="Other gusts"),
        "solids": ParamSpec("Solid Bodies", toggle=True, help="Rigid bodies and broken pieces feel it"),
        "cloth": ParamSpec("Cloth", toggle=True, help="Garments and straps feel it"),
        "hair": ParamSpec("Hair", toggle=True, help="Hair and fur feel it"),
        "sand": ParamSpec("Sand and Snow", toggle=True, help="Sand, snow, mud and jelly feel it"),
        "water": ParamSpec("Water", toggle=True, help="Water feels it: its spray flies with the wind"),
        "smoke": ParamSpec("Smoke and Fire", toggle=True, help="Smoke and fire feel it"),
        "particles": ParamSpec("Particles", toggle=True, help="Particles of a Force Fields node feel it"),
    },
    "weather": {
        "clouds": ParamSpec("Clouds", toggle=True, help="Simulate the air: clouds form, grow and rain by themselves"),
        "sky": ParamSpec("Sky", choices=("fair", "storm", "rain", "snow", "clear"),
                         help="The air the clouds grow in. fair: a sunny day's small cumulus; storm: hot and humid under "
                              "cold air, towers grow; rain: a deep gray layer; snow: the same below freezing; clear: "
                              "too dry for clouds"),
        "lo": ParamSpec("Min Corner", "m", -100_000.0, 100_000.0, -10_000.0, 10_000.0, 100.0, 0, vector=True,
                        help="Lower corner of the simulated sky; its bottom is the ground"),
        "hi": ParamSpec("Max Corner", "m", -100_000.0, 100_000.0, -10_000.0, 16_000.0, 100.0, 0, vector=True,
                        help="Upper corner; a storm needs about 14 km of height, fair-weather clouds 4"),
        "cell": ParamSpec("Voxel Size", "m", 1.0, 1000.0, 25.0, 250.0, 5.0, 1,
                          help="Detail of the simulated clouds; half the size = 16 times the work"),
        "warmer": ParamSpec("Temperature Offset", "°C", -60.0, 40.0, -20.0, 20.0, 0.5, 1,
                            help="Degrees warmer (or colder) than this sky's usual day"),
        "humidity": ParamSpec("Humidity", "", 0.0, 2.0, 0.5, 1.2, 0.01, 2,
                              help="Times the sky's own moisture: lower lifts the cloud base, higher brings it down"),
        "wind": ParamSpec("Wind", "m/s", 0.0, 80.0, 0.0, 20.0, 0.5, 1, help="Wind at the ground; it slants rain and snow"),
        "wind_direction": ParamSpec("Wind Direction", "°", -360.0, 360.0, -180.0, 180.0, 5.0, 0,
                                    help="Where the wind blows to, counter-clockwise from +X"),
        "wind_shear": ParamSpec("Wind Shear", "m/s", -100.0, 100.0, 0.0, 40.0, 0.5, 1,
                                help="How much faster it blows 6 km up; it leans the clouds, and 25 or more organises "
                                     "storms"),
        "altitude": ParamSpec("Altitude", "m", 0.0, 6000.0, 0.0, 3000.0, 50.0, 0, help="Height of the ground above the sea"),
        "ground_heat": ParamSpec("Ground Heat", "W/m²", 0.0, 2000.0, 0.0, 500.0, 10.0, 0,
                                 help="Heat the sunny ground gives the air (a summer noon: 200)"),
        "ground_moisture": ParamSpec("Ground Moisture", "W/m²", 0.0, 2000.0, 0.0, 600.0, 10.0, 0,
                                     help="Heat carried off as vapour (wet meadows: 400, desert: 30)"),
        "patch_size": ParamSpec("Patch Size", "m", 10.0, 50_000.0, 200.0, 5000.0, 50.0, 0,
                                help="Size of the warmer patches of ground: about the distance between clouds"),
        "patchiness": ParamSpec("Patchiness", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                help="How uneven the ground's heat is: 0 even, 1 all in patches"),
        "lift": ParamSpec("Lift", "m/s", -2.0, 5.0, 0.0, 1.0, 0.05, 2,
                          help="A front pushing the whole layer up: steady rain or snow"),
        "trigger_warm": ParamSpec("Trigger", "°C", 0.0, 20.0, 0.0, 5.0, 0.5, 1,
                                  help="A warm lump of air in the middle at the start: it sets off a storm"),
        "trigger_radius": ParamSpec("Trigger Radius", "m", 1.0, 50_000.0, 500.0, 10_000.0, 100.0, 0, help="Its radius"),
        "trigger_height": ParamSpec("Trigger Height", "m", 0.0, 20_000.0, 0.0, 5000.0, 100.0, 0,
                                    help="Height of its middle"),
        "trigger_count": ParamSpec("Trigger Count", "", 1, 40, 1, 12, 1, 0, integer=True,
                                   help="1: a lone tower. More: smaller ones round it, which merge into one wide storm"),
        "head_start": ParamSpec("Pre-Roll", "min", 0.0, 600.0, 0.0, 120.0, 1.0, 1,
                                help="Minutes of weather before the first frame, so the shot opens on grown clouds"),
        "time_scale": ParamSpec("Time Scale", "×", 0.0, 10_000.0, 0.0, 300.0, 1.0, 1,
                                help="Seconds of weather per second of the shot: 1 real time, 60 a time-lapse. Drops "
                                     "always fall in real time"),
        "land": ParamSpec("Terrain Influence", toggle=True, help="The surface (a terrain) is ground the wind flows over"),
        "fall": ParamSpec("Precipitation", choices=("none", "rain", "snow", "clouds"),
                          help="rain or snow at the rate below, or whatever the simulated clouds drop"),
        "fall_rate": ParamSpec("Precipitation Rate", "mm/h", 0.0, 300.0, 0.0, 50.0, 0.5, 1,
                               help="Water falling per hour: drizzle 1, rain 5, downpour 30; snow 1 to 5 (1 mm is about "
                                    "a centimeter of fresh snow)"),
        "ground": ParamSpec("Ground Wetness", toggle=True, help="Rain wets the ground and stands in hollows; snow piles up"),
        "surface": ParamSpec("Surface", text=True, max_len=128,
                             help="Node of the field model (terrain, street, set) the rain and snow land on. Empty: the "
                                  "scene's field colliders, else flat ground"),
        "ground_center": ParamSpec("Ground Center", "m", -100_000.0, 100_000.0, -20.0, 20.0, 0.1, vector=True,
                                   help="Middle of the patch that gets wet or snowed on, and the height of flat ground"),
        "ground_size": ParamSpec("Ground Size", "m", 0.1, 100_000.0, 2.0, 200.0, 1.0, 1, help="Width of the patch"),
        "ground_cell": ParamSpec("Ground Cell", "m", 0.002, 1000.0, 0.02, 1.0, 0.01, 3,
                                 help="Detail of puddles and snow (the patch may hold 1024 x 1024 cells)"),
        "hollows": ParamSpec("Hollows", "m", 0.0, 0.5, 0.0, 0.05, 0.001, 3,
                             help="Flat ground is never quite flat: how deep the dips are that puddles stand in"),
        "start_wet": ParamSpec("Initial Wetness", "mm", 0.0, 1000.0, 0.0, 30.0, 0.5, 1,
                               help="Rain on the ground when the shot starts"),
        "start_snow": ParamSpec("Initial Snow", "m", 0.0, 20.0, 0.0, 1.0, 0.01, 3,
                                help="Depth of snow lying when the shot starts"),
        "droplet_size": ParamSpec("Droplet Size", "µm", 1.0, 100.0, 5.0, 25.0, 0.5, 1,
                                  help="Radius of the cloud's droplets: smaller makes denser, whiter clouds"),
        "detail": ParamSpec("Cloud Detail", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                            help="Billows finer than the voxels, added when the cloud is drawn (its water is kept)"),
        "darkness": ParamSpec("Cloud Darkness", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                              help="Darkens the clouds where they are thick, as storm clouds look; thin edges stay bright"),
        "streaks": ParamSpec("Rain Streak Strength", "", 0.5, 5.0, 0.5, 3.0, 0.1, 1,
                             help="How thick the streaks of rain are drawn in renders, and how far off they are seen; 1 is the real drop size"),
        "cover": ParamSpec("Cloud Cover", choices=("none", "storm", "pouches", "grey", "broken", "fair", "high"),
                           help="Ready-made moving clouds over the whole sky; not simulated. The simulated clouds stand in "
                                "an opening of their own"),
        "cover_amount": ParamSpec("Cover Amount", "×", 0.0, 4.0, 0.0, 2.0, 0.05, 2, help="How much of the sky is covered, times the cover's own"),
        "cover_thickness": ParamSpec("Cover Thickness", "×", 0.0, 10.0, 0.2, 3.0, 0.05, 2,
                                     help="How much water its clouds hold: thicker lets less light through"),
        "cover_height": ParamSpec("Cover Height", "×", 0.3, 5.0, 0.5, 2.0, 0.05, 2, help="Height of its underside, times the cover's own"),
        "cover_gap": ParamSpec("Cover Opening", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                               help="How far the cover breaks up round the simulated clouds, so that they can be seen"),
        "eye_adjusts": ParamSpec("Auto Exposure", toggle=True, help="The camera opens up under a dark cover, as an eye does"),
        "lightning": ParamSpec("Lightning", "/min", 0.0, 120.0, 0.0, 40.0, 1.0, 1,
                               help="Flashes a minute, a third of them down to the ground"),
        "lightning_power": ParamSpec("Lightning Power", "×", 0.0, 100.0, 0.2, 5.0, 0.1, 1, help="How bright the flashes are"),
        "max_tiles": ParamSpec("Max Tiles", "tiles", 8, 4_000_000, 1_000, 400_000, 1_000, 0, integer=True,
                               help="Most awake tiles of 8 x 8 x 8 voxels; past it the clouds stop spreading"),
        "cfl": ParamSpec("CFL Condition", "voxels", 0.1, 4.0, 0.5, 2.0, 0.1, 2,
                         help="Most voxels the air may move per step; lower is more accurate, slower"),
        "max_steps": ParamSpec("Max Substeps", "per frame", 1, 1000, 1, 100, 1, 0, integer=True,
                               help="Upper limit on weather steps per frame"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True, help="Another seed, other clouds"),
    },
    "gas_domain": {
        "lo": ParamSpec("Min Corner", **_POS, help="Lower corner of the box of air"),
        "hi": ParamSpec("Max Corner", **_POS, help="Upper corner of the box of air"),
        "voxel_size": ParamSpec("Voxel Size", "m", 0.001, 10.0, 0.01, 0.2, 0.005, 4,
                                help="Detail: smaller voxels = finer smoke, more memory, slower"),
        "ambient": ParamSpec("Ambient Temperature", "K", 1.0, 2000.0, 200.0, 330.0, 1.0, 1,
                             help="Temperature of the surrounding air (293 K = 20 °C)"),
        "buoyancy": ParamSpec("Buoyancy Heat", "", 0.0, 50.0, 0.0, 3.0, 0.05, 2,
                              help="How hard heat lifts the gas; 1 is physical"),
        "smoke_weight": ParamSpec("Buoyancy Density", "", 0.0, 100.0, 0.0, 5.0, 0.05, 2,
                                  help="How much soot pulls the gas down (dust sinks, steam does not)"),
        "vorticity": ParamSpec("Vorticity", "", 0.0, 20.0, 0.0, 2.0, 0.05, 2,
                               help="Adds back small swirls the grid smooths away"),
        "dissipation": ParamSpec("Dissipation", "1/s", 0.0, 100.0, 0.0, 2.0, 0.05, 2,
                                 help="How fast smoke thins out (0 = never)"),
        "cooling": ParamSpec("Cooling Rate", "1/s", 0.0, 100.0, 0.0, 5.0, 0.05, 2,
                             help="How fast heat fades back to the air temperature"),
        "wind": ParamSpec("Wind", "m/s", -200.0, 200.0, -10.0, 10.0, 0.1, vector=True,
                          help="Steady wind through the domain"),
        "cfl": ParamSpec("CFL Condition", "voxels", 0.1, 20.0, 0.5, 4.0, 0.1, 2,
                         help="Most voxels the gas may move per step; lower is more accurate, slower"),
        "max_steps": ParamSpec("Max Substeps", "per frame", 1, 64, 1, 16, 1, 0, integer=True,
                               help="Upper limit on gas steps per frame"),
        "pad": ParamSpec("Padding", "tiles", 0, 8, 1, 4, 1, 0, integer=True,
                         help="Tiles of still air kept awake round the smoke (8 voxels each); 2 keeps plumes true"),
        "max_tiles": ParamSpec("Max Tiles", "tiles", 1, 4_000_000, 1_000, 400_000, 1_000, 0, integer=True,
                               help="Most awake tiles (about 40 KB each); past it the smoke stops spreading"),
        "ignition": ParamSpec("Ignition", "K", 0.0, 5000.0, 100.0, 800.0, 10.0, 0,
                              help="Heat above the air at which fuel starts burning"),
        "burn_rate": ParamSpec("Reaction Speed", "1/s", 0.001, 1000.0, 1.0, 40.0, 0.5, 2,
                               help="How fast hot fuel burns"),
        "heat": ParamSpec("Heat Release", "K", 0.001, 20000.0, 200.0, 4000.0, 50.0, 0,
                          help="Heat added per unit of fuel burned"),
        "max_temperature": ParamSpec("Temperature Maximum", "K", 1.0, 20000.0, 500.0, 4000.0, 50.0, 0,
                                     help="Hottest the flame gets above the air"),
        "soot": ParamSpec("Flame Smoke", "", 0.0, 100.0, 0.0, 2.0, 0.05, 2,
                          help="Smoke left per unit of fuel burned (0 = a clean, magic flame)"),
        "flame_lifetime": ParamSpec("Flame Lifespan", "s", 0.001, 10.0, 0.02, 1.0, 0.01, 3,
                                    help="How long burning gas stays visibly lit"),
        "expansion": ParamSpec("Expansion Rate", "", 0.0, 1000.0, 0.0, 10.0, 0.1, 2,
                               help="How much burning gas swells: billowing fireballs, blasts"),
        "turbulence": ParamSpec("Turbulence", "m/s²", 0.0, 1000.0, 0.0, 30.0, 0.5, 2,
                                help="Flicker and break-up where it is hot"),
        "turbulence_size": ParamSpec("Swirl Size", "m", 0.001, 100.0, 0.02, 2.0, 0.01, 3,
                                     help="Size of the turbulent swirls"),
        "drag": ParamSpec("Object Drag", "", 0.0, 100.0, 0.0, 3.0, 0.05, 2,
                          help="How hard the gas pushes bodies coupled two-way to it (1 = real air)"),
        "look": ParamSpec("Look", choices=("smoke", "soot"),
                          help="smoke: pale wood smoke or steam that light passes through (albedo 0.9); "
                               "soot: dark smoke from oil or wreckage fires (albedo 0.5)"),
        "flame_brightness": ParamSpec("Intensity Scale", "×", 0.0, 10_000.0, 0.0, 400.0, 0.5, 2,
                                      help="How brightly the fire glows; it moves the same. Thin flames, "
                                           "such as a candle's, need more to show beside other lights"),
        "combustion": ParamSpec("Combustion Model", choices=("oxygen", "simple"),
                                help="oxygen: fuel burns only where it meets air, as real fire does, with soot that "
                                     "glows by its temperature; simple: fuel burns wherever it is hot"),
        "air": ParamSpec("Airflow Solver", choices=("fast", "full"),
                         help="fast: the air moves on voxels twice the size, smoke and fire keep theirs, so a step costs "
                              "far less, but fans and jets only a few voxels wide push too weakly; full: the air is "
                              "solved as finely as the fire"),
        "subgrid": ParamSpec("Subgrid Turbulence", choices=("deardorff", "none"),
                             help="deardorff: heat and smoke mix into the air as in real turbulent plumes; "
                                  "none: only the grid mixes (hot columns rise without spreading)"),
        "time_scale": ParamSpec("Time Scale", "×", 0.01, 100.0, 0.1, 4.0, 0.05, 2,
                                help="Speed of the smoke and fire: 0.5 is slow motion, 2 twice as fast"),
        "min_steps": ParamSpec("Min Substeps", "per frame", 1, 64, 1, 16, 1, 0, integer=True,
                               help="Fewest gas steps per frame, for sources that move fast"),
        "gravity_scale": ParamSpec("Gravity Scale", "×", -10.0, 10.0, 0.0, 2.0, 0.05, 2,
                                   help="The scene's gravity for this gas alone: 0 is weightless, 1 as the scene"),
        "flame_vorticity": ParamSpec("Flame Vorticity", "", 0.0, 20.0, 0.0, 2.0, 0.05, 2,
                                     help="More small swirls in the flames only, on top of Vorticity"),
        "smoke_color": ParamSpec("Smoke Color", "", 0.0, 1.0, 0.0, 1.0, 0.01, vector=True,
                                 help="Tints the smoke; white keeps the look's own color"),
        "smoke_opacity": ParamSpec("Density Scale", "×", 0.0, 1000.0, 0.0, 4.0, 0.05, 2,
                                   help="How thick the smoke looks; it moves the same"),
        "smoke_scatter": ParamSpec("Smoke Scattering", "", -0.95, 0.95, -0.9, 0.9, 0.05, 2,
                                   help="Where light goes on inside smoke: above 0 forward (bright against the light), "
                                        "0 every way, below 0 back"),
        "flame_tint": ParamSpec("Flame Tint", "", 0.0, 1.0, 0.0, 1.0, 0.01, vector=True,
                                help="Colors the fire's light; white keeps the color of its heat"),
    },
    "gas_source": {
        "center": ParamSpec("Center", **_POS, help="Middle of the emitter (an offset in the body's frame when it rides on one)"),
        "size": ParamSpec("Size", "m", 0.0001, 1000.0, 0.01, 2.0, 0.01, vector=True,
                          help="Radius (sphere: first value) or half size (box)"),
        "shape": ParamSpec("Shape", choices=("sphere", "box", "cylinder", "model", "map"),
                           help="What it comes out of: a ball, a box, an upright cylinder, a field model, or the painted parts of a "
                                "Paint Map (both named under Model)"),
        "density": ParamSpec("Density", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="Smoke it emits"),
        "temperature": ParamSpec("Temperature", "K", -1000.0, 20000.0, 0.0, 2000.0, 10.0, 0,
                                 help="Heat above the air it emits"),
        "fuel": ParamSpec("Fuel", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="Fuel it emits; hot fuel burns"),
        "velocity": ParamSpec("Initial Velocity", "m/s", -500.0, 500.0, -20.0, 20.0, 0.1, vector=True,
                              help="Velocity it gives the gas"),
        "mode": ParamSpec("Mode", choices=("max", "add", "remove"),
                          help="max keeps the source topped up to its values; add pours that much in per second; "
                               "remove takes smoke and fire away inside the shape"),
        "noise": ParamSpec("Noise", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                           help="Breaks the emission up with moving noise"),
        "noise_size": ParamSpec("Noise Size", "m", 0.0001, 100.0, 0.01, 2.0, 0.01, 3, help="Size of the noise"),
        "start": ParamSpec("Start Frame", "", 0, 10**7, 0, 240, 1, 0, integer=True, help="First frame it emits"),
        "end": ParamSpec("End Frame", "", -1, 10**7, -1, 240, 1, 0, integer=True,
                         help="Frame it stops (-1 = never)"),
        "attach_to": ParamSpec("Parent", text=True,
                               help="Name of a rigid or animated box it moves with, or of a breakable whose flying pieces leave the "
                                    "smoke behind them (empty = stays put)"),
        "heat_release": ParamSpec("Heat Release", "kW", 0.0, 1.0e7, 0.0, 500.0, 1.0, 1,
                                  help="Heat it pours in, as a fire's heat release rate (a campfire is about 50 kW). The "
                                       "plume is resolved when the voxel is below a fifth of D* = 0.06 Q^0.4 m "
                                       "(Q in kW): 2.5 cm for 6 kW, 6 cm for 50 kW"),
        "fire_power": ParamSpec("Fire Power", "kW", 0.0, 1.0e7, 0.0, 500.0, 1.0, 2,
                                help="How strong a fire it feeds: a candle 0.07, a torch 5, a campfire 60, a burning "
                                     "car 3000. It gives off the fuel for it; Heat lights it"),
        "inflow_turbulence": ParamSpec("Inflow Turbulence", "", 0.0, 2.0, 0.0, 0.5, 0.01, 2,
                                       help="Swirl at the source as a fraction of its speed; 0.3 matches measured "
                                            "plumes (Shabbir & George)"),
        "push_out": ParamSpec("Normal Velocity", "m/s", -500.0, 500.0, -20.0, 20.0, 0.1, 2,
                              help="Speed straight out of the shape's surface (below 0 pulls in), on top of Push"),
        "ride_push": ParamSpec("Inherit Velocity", "×", -10.0, 10.0, 0.0, 2.0, 0.05, 2,
                               help="Share of the motion of the body it rides on that it hands the gas"),
        "model": ParamSpec("Model", text=True, help="Node of the field model or Paint Map it takes its shape from"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="Turns the shape, and with it the way Speed blows"),
        "grow": ParamSpec("Surface Emission", "m", 0.0, 100.0, 0.0, 1.0, 0.01, 3, help="How far outside the shape's surface it still emits"),
        "skin": ParamSpec("Surface Thickness", "m", 0.0, 1000.0, 0.0, 2.0, 0.01, 3,
                          help="Emits only from a layer this thick under the surface (0 = from all of it). Of a map: only along the rim of "
                               "what is painted, as mist along a shore"),
        "speed": ParamSpec("Speed", "m/s", -500.0, 500.0, -20.0, 40.0, 0.1, 2,
                           help="Blows this fast along the shape's own Z; turn it with Rotation"),
        "spread": ParamSpec("Spread", "°", 0.0, 85.0, 0.0, 60.0, 1.0, 1, help="How far Speed fans out to each side"),
        "substeps": ParamSpec("Sampling Substeps", "", 0, 64, 0, 10, 1, 0, integer=True,
                              help="More places between two steps for a source that moves fast, so that it leaves no gaps"),
        "trails": ParamSpec("Trails", "", 0, 500, 0, 60, 1, 0, integer=True,
                            help="How many lumps fly out when it starts and draw smoke behind them"),
        "trail_speed": ParamSpec("Trail Speed", "m/s", 0.0, 500.0, 1.0, 40.0, 0.5, 1, help="How fast the fastest lump flies out"),
        "trail_spread": ParamSpec("Trail Spread", "°", 0.0, 180.0, 0.0, 180.0, 1.0, 1,
                                  help="How far from the shape's own Z they fly: 90 a half ball, 180 every way"),
        "trail_size": ParamSpec("Trail Size", "m", 0.001, 100.0, 0.02, 1.0, 0.01, 3, help="Radius of a trail where it starts"),
        "trail_time": ParamSpec("Trail Time", "s", 0.02, 1000.0, 0.2, 5.0, 0.05, 2, help="How long a lump goes on smoking"),
        "trail_least": ParamSpec("Min Trail Speed", "m/s", 0.0, 500.0, 0.0, 10.0, 0.1, 2,
                                 help="Riding on a breakable: pieces slower than this leave no smoke"),
    },
    "breakable": {
        "position": ParamSpec("Location", **_POS, help="Center of the solid at frame 0"),
        "half_extents": ParamSpec("Half Size", "m", 0.005, 50.0, 0.05, 2.0, 0.01, vector=True,
                                  help="Half the solid's width, depth and height"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="XYZ Euler angles in degrees"),
        "material": ParamSpec("Material", choices=STRUCTURAL_MATERIALS,
                              help="What it is made of: sets weight, strength and how it breaks"),
        "density": ParamSpec("Density", "kg/m³", 0.0, 50000.0, 0.0, 8000.0, 10.0, 1, zero="Material's own",
                             help="Its weight for its size; all the way down takes the material's own"),
        "velocity": ParamSpec("Velocity", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, vector=True,
                              help="Initial linear velocity of every piece"),
        "pieces": ParamSpec("Pieces", "", 1, 50000, 2, 300, 1, 0, integer=True,
                            help="About how many pieces it breaks into"),
        "style": ParamSpec("Fracture Type", choices=FRACTURE_STYLES,
                           help="Pattern of the cracks. auto takes the material's: concrete chunks, glass shards, "
                                "wood splinters, stone slabs"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                          help="Another seed gives another break with the same look"),
        "impact": ParamSpec("Impact Point", **_POS, help="World point the break centers on: smaller pieces "
                                                          "near it"),
        "impact_focus": ParamSpec("Impact Focus", "", 0.0, 4.0, 0.0, 2.0, 0.05, 2,
                                  help="How strongly pieces crowd round the impact point; 0 = evenly spread"),
        "grain": ParamSpec("Grain", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2, vector=True,
                           help="Wood: direction of the grain; stone: across the layers. (0, 0, 0) = automatic"),
        "detail": ParamSpec("Interior Detail", "", 0.0, 0.5, 0.0, 0.2, 0.005, 3,
                            help="How rough the broken faces are, as a share of a piece's size"),
        "strength": ParamSpec("Strength", "", 1e-6, 1000.0, 0.001, 10.0, 0.01, 4,
                              help="Times the material's real strength. Lower breaks more easily"),
        "debris": ParamSpec("Debris", "", 0.0, 20.0, 0.0, 5.0, 0.1, 2,
                            help="Small chunks thrown out where the glue breaks (times the usual amount; 0 for none)"),
        "dust": ParamSpec("Dust", "", 0.0, 20.0, 0.0, 5.0, 0.1, 2,
                          help="Dust puffed out where the glue breaks (times the material's usual amount; 0 for none)"),
        "shards": ParamSpec("Shards", "/m²", 0.0, 20000.0, 0.0, 3000.0, 50.0, 0,
                            help="Small shards each square meter of crack gives. They bounce off the pieces and pile "
                                 "up; above 0 they replace Debris"),
        "dust_cloud": ParamSpec("Dust Cloud", "", 0.0, 20.0, 0.0, 5.0, 0.1, 2,
                                help="Dust that hangs in the air as real smoke does, from every crack (times the "
                                     "material's usual amount; 0 for none). It replaces Dust"),
        "breaks": ParamSpec("Secondary Fracture", "", 0, 4, 0, 3, 1, 0, integer=True,
                            help="How many times a piece may break again, centered on where it is hit"),
        "max_pieces": ParamSpec("Max Pieces", "", 0, 50000, 0, 5000, 10, 0, integer=True,
                                help="Room for pieces that break again; 0 = four times Pieces"),
        "bend": ParamSpec("Bend", "", 0.0, 1.0, 0.0, 0.2, 0.005, 3,
                          help="How far pieces pull apart or turn before they let go, as a share of a piece's size; "
                               "0 = they snap"),
        "rebar": ParamSpec("Rebar Spacing", "m", 0.0, 10.0, 0.0, 0.5, 0.01, 3,
                           help="Distance between steel bars inside it; they bend and hold chunks together. 0 = none"),
        "rebar_size": ParamSpec("Rebar Size", "m", 0.001, 0.1, 0.004, 0.04, 0.001, 4, help="Thickness of the steel bars"),
        "active_from": ParamSpec("Start Frame", "", 0, 1000000, 0, 500, 1, 0, integer=True,
                                 help="Frame from which it can move and break; it is held still before"),
        "spots": ParamSpec("Weak Spots", text=True, max_len=16384,
                           help="Weak and strong places (JSON list; each: at, radius in meters, strength times the "
                                "usual, pieces: how many more to cut there)"),
        "cracks": ParamSpec("Cracks", text=True, max_len=262144,
                            help="Cracks drawn on it (Simulate > Draw a Crack): it breaks along these lines first. JSON: "
                                 "lines, each a list of points in the object's own coordinates; strength, the glue on them "
                                 "times the usual; size, the pieces beside them in meters, 0 for half the usual"),
        "fissure": ParamSpec("Fissure", text=True, max_len=65536,
                             help="A crack that runs through this ground along a path (JSON: path, a list of points "
                                  "whose last is the target; start frame, speed, width, branches...). Pieces are then "
                                  "cut to suit it"),
        "friction": ParamSpec("Friction", "", -1.0, 10.0, -1.0, 1.0, 0.01, 2, zero="Material's own", help="How well it grips: 0 slides like ice, 1 like rubber; below 0 takes the material's own"),
        "bounce": ParamSpec("Bounciness", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                            help="How much of its speed it comes back with: 0 stays down, 1 bounces for ever. Of two that "
                                 "meet, the bouncier decides"),
        "spin": ParamSpec("Angular Velocity", "°/s", -20000.0, 20000.0, -720.0, 720.0, 5.0, 1, vector=True,
                          help="How fast it turns at the start, about its middle"),
        "move_damping": ParamSpec("Damping", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3,
                                  help="Share of its speed it loses each second, as in thick air"),
        "turn_damping": ParamSpec("Damping Rotation", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3,
                                  help="Share of its spin it loses each second"),
        "asleep": ParamSpec("Start Deactivated", choices=("off", "on"),
                            help="on: it stays where it is, even in the air, until something touches it"),
        "glue": ParamSpec("Glue", choices=("on", "off"), help="on: pieces hold together until forces break them; "
                                                              "off: they fall apart at once"),
        "anchored": ParamSpec("Anchored", choices=("on", "off"),
                              help="on: pieces resting on the ground are glued to it"),
        "sound_material": ParamSpec("Sound Material", choices=SOUND_MATERIALS,
                                    help="What the pieces sound like; auto takes the material's"),
        "inside": ParamSpec("Inside", text=True, max_len=4096,
                            help="Rings or layers inside it (JSON: kind rings or layers, origin, axis, spacing in "
                                 "meters, in its own frame): broken faces show them, and wood rings guide its "
                                 "cracks. Interior nodes fill it in"),
    },
    "settings": {
        "fps": ParamSpec("Frame Rate", "fps", 1.0, 1000.0, 12.0, 120.0, 1.0, 2),
        "gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, 2, vector=True,
                             help="Z is up. Earth is (0, 0, -9.81)"),
        "rigid_substeps": ParamSpec("Substeps Per Frame", "", 0, 2000, 0, 200, 1, 0, integer=True,
                                    help="Least steps a frame for solids and breaking; fast or thin things may get more. "
                                         "More is more exact and slower. 0 = automatic"),
        "rigid_iterations": ParamSpec("Solver Iterations", "", 0, 500, 0, 50, 1, 0, integer=True,
                                      help="Rounds in each of those steps: more holds tall stacks and long chains of joints "
                                           "stiffer, and is slower. 0 = automatic"),
    },
}


JOINT_KINDS = ("fixed", "weld", "bolt", "nail", "glue", "hinge", "ball", "slider", "piston", "spring")

# Objects that live in the scene, not in the node graph: their specs label and limit the app's fields only
# (commands check them with the object's own check, e.g. solvers/metal_shell.check_sheet).
SCENE_SPECS: dict[str, dict[str, ParamSpec]] = {
    "metal_sheet": {
        "position": ParamSpec("Location", **_POS, help="Center of the plate at frame 0"),
        "size": ParamSpec("Size", "m", 0.01, 50.0, 0.1, 4.0, 0.01, vector=True, help="Width and height of the plate"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="XYZ Euler angles in degrees; unrotated, the plate lies flat"),
        "thickness": ParamSpec("Thickness", "m", 1e-4, 0.05, 5e-4, 0.01, 1e-4, 4,
                               help="Hull plating is 1 to 6 mm; thinner dents and folds sooner"),
        "material": ParamSpec("Material", choices=("sheet_steel", "aluminium", "titanium"),
                              help="Sets weight, stiffness and where it starts to bend for good"),
        "resolution": ParamSpec("Resolution", "m", 0.005, 1.0, 0.01, 0.2, 0.005, 3,
                                help="Triangle size: smaller folds sharper, slower"),
        "welded": ParamSpec("Welded Edges", text=True, max_len=64,
                            help="all, none, or any of left, right, top, bottom (comma separated)"),
        "weld_strength": ParamSpec("Weld Strength", "N/m", 0.0, 1e9, 0.0, 1e6, 1000.0, 0,
                                   help="Force per meter of seam that tears a weld; 0 never lets go"),
        "velocity": ParamSpec("Velocity", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, vector=True,
                              help="Initial velocity of the whole plate"),
        "tear": ParamSpec("Tear", "", 0.0, 100.0, 0.0, 3.0, 0.05, 2,
                          help="How far the metal stretches before it rips, times its material's own (1: as real metal; lower "
                               "rips sooner); 0 never rips"),
        "tear_size": ParamSpec("Tear Detail", "m", 0.0, 1.0, 0.0, 0.05, 0.001, 4,
                               help="Smallest triangle a rip is cut with: smaller tears finer, slower (0: a quarter of the "
                                    "resolution)"),
        "sound_material": ParamSpec("Sound Material", choices=SOUND_MATERIALS,
                                    help="What its folds sound like; auto follows the material"),
    },
    "joint": {
        "enabled": ParamSpec("On", toggle=True, help="Off: as if the joint were not there"),
        "kind": ParamSpec("Type", choices=JOINT_KINDS,
                          help="fixed holds; weld tears along its seam; bolts and nails pop one by one; hinge turns about its "
                               "axis; ball turns any way; slider moves along its axis; piston moves and turns; spring pulls back"),
        "pass_through": ParamSpec("Pass Through", toggle=True,
                                  help="The two parts go through each other while the joint holds (a door in its frame)"),
        "axis": ParamSpec("Axis", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2, vector=True, help="What it turns about or moves along"),
        "break_force": ParamSpec("Breaks At", "N", 0.0, 1e12, 0.0, 1e5, 100.0, 0,
                                 help="Force that breaks it (each bolt or nail); 0 never breaks"),
        "break_torque": ParamSpec("Bends Off At", "N m", 0.0, 1e12, 0.0, 1e4, 10.0, 0,
                                  help="Turning force that breaks it; 0 never"),
        "force_per_metre": ParamSpec("Seam Strength", "N/m", 0.0, 1e12, 0.0, 1e6, 1000.0, 0,
                                     help="Force on each meter of weld that tears it; 0 never lets go"),
        "fasteners": ParamSpec("Count", "", 0, 10000, 0, 24, 1, 0, integer=True, help="Bolts or nails; 0 = by Spacing, else 4"),
        "spacing": ParamSpec("Spacing", "m", 0.0, 100.0, 0.0, 1.0, 0.01, 3, help="Between bolts, nails or bits of weld; 0 = automatic"),
        "diameter": ParamSpec("Diameter", "m", 0.0, 1.0, 0.0, 0.05, 0.001, 4, help="How thick each bolt or nail is; 0 = 12 mm"),
        "limited": ParamSpec("Limits", toggle=True, help="Stop it at Lowest and Highest"),
        "lower": ParamSpec("Lowest", "° or m", -1e4, 1e4, -180.0, 180.0, 0.1, 3,
                           help="Hinge: degrees it may turn back; slider or piston: meters it may go back. 0 is where it starts"),
        "upper": ParamSpec("Highest", "° or m", -1e4, 1e4, -180.0, 180.0, 0.1, 3, help="The same, the other way"),
        "motor_speed": ParamSpec("Motor Speed", "°/s or m/s", -1e5, 1e5, -360.0, 360.0, 0.1, 2,
                                 help="What the motor drives it at; 0 is a brake"),
        "motor_force": ParamSpec("Motor Strength", "N m or N", 0.0, 1e12, 0.0, 1e4, 1.0, 1,
                                 help="The most it pushes with; 0 = no motor"),
        "stiffness": ParamSpec("Stiffness", "N/m", 0.0, 1e12, 0.0, 1e5, 100.0, 0, help="How hard the spring pulls back per meter"),
        "damping": ParamSpec("Damping", "N s/m", 0.0, 1e12, 0.0, 1e4, 10.0, 1, help="How soon the spring stops bouncing"),
    },
}


def spec(kind: str, param: str) -> ParamSpec | None:
    return SPECS.get(kind, SCENE_SPECS.get(kind, {})).get(param)


def validate(kind: str, param: str, value) -> None:
    """Check one parameter value. Unknown params pass (callers hand over whole objects);
    an unknown kind is a bug in the caller, so it fails loudly instead of checking nothing."""
    if kind not in SPECS:
        raise KeyError(f"no parameter specs for {kind!r}")
    s = spec(kind, param)
    if s is not None:
        s.check(param, value)
