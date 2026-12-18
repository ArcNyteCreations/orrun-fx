# SPDX-License-Identifier: GPL-3.0-or-later
"""Smart materials: saved layer stacks whose masks come from the bakes, so they
adapt to whatever they are applied to (edge wear lands on that object's edges).

Built-ins are below; users save their own with ``save_smart_material`` (fill
layers and generator masks only, since painted values belong to one object).
"""

from __future__ import annotations

import json
from pathlib import Path

from .colors import srgb_to_acescg
from .layers import Layer, Mask, layer_from_dict, layers_to_json


def _c(*srgb):
    return [float(x) for x in srgb_to_acescg([srgb])[0]]


def _skin_base():
    return [
        Layer(
            "Skin tone",
            channels={
                "albedo": {
                    "noise": {"scale": 0.04, "octaves": 4, "seed": 3},
                    "lo": _c(0.80, 0.60, 0.50),
                    "hi": _c(0.72, 0.50, 0.42),
                },
                "roughness": {"noise": {"scale": 0.02, "octaves": 3, "seed": 5}, "lo": 0.42, "hi": 0.6},
                "specular": {"value": 0.5},
            },
        ),
        Layer(
            "Crease redness",
            opacity=0.5,
            channels={"albedo": {"value": _c(0.70, 0.36, 0.33)}},
            masks=[Mask("ao", lo=0.05, hi=0.5, contrast=0.5)],
        ),
        Layer("Pores", channels={"normal": {"bump": {"scale": 0.004, "octaves": 2, "strength": 0.15, "seed": 9}}}),
        Layer(
            "Oily highlights",
            opacity=0.6,
            channels={"roughness": {"value": 0.32}},
            masks=[Mask("curvature", {"side": "convex"}, lo=0.0, hi=0.5)],
        ),
    ]


def _steel(name="Steel"):
    return Layer(
        name,
        channels={
            "albedo": {
                "noise": {"scale": 0.05, "octaves": 3, "seed": 1},
                "lo": _c(0.52, 0.53, 0.55),
                "hi": _c(0.62, 0.62, 0.63),
            },
            "roughness": {"noise": {"scale": 0.02, "octaves": 4, "seed": 2}, "lo": 0.22, "hi": 0.4},
            "specular": {"value": 1.0},
        },
    )


def _painted_metal_worn():
    return [
        _steel(),
        Layer(
            "Paint",
            channels={
                "albedo": {
                    "noise": {"scale": 0.08, "octaves": 3, "seed": 4},
                    "lo": _c(0.20, 0.23, 0.16),
                    "hi": _c(0.24, 0.27, 0.19),
                },
                "roughness": {"value": 0.62},
                "specular": {"value": 0.5},
            },
        ),
        Layer(
            "Edge wear",
            channels={
                "albedo": {"value": _c(0.66, 0.66, 0.67)},
                "roughness": {"value": 0.28},
                "specular": {"value": 1.0},
            },
            masks=[
                Mask("curvature", {"side": "convex"}, lo=0.08, hi=0.35, contrast=1.0),
                Mask("noise", {"scale": 0.008, "octaves": 4, "seed": 11}, op="multiply", lo=0.3, hi=0.6),
            ],
        ),
        Layer(
            "Grime",
            opacity=0.7,
            channels={"albedo": {"value": _c(0.35, 0.30, 0.24)}, "roughness": {"value": 0.85}},
            blend={"albedo": "multiply"},
            masks=[
                Mask("ao", lo=0.15, hi=0.6),
                Mask("noise", {"scale": 0.02, "seed": 6}, op="multiply", lo=0.2, hi=0.8),
            ],
        ),
    ]


def _rust():
    return [
        Layer(
            "Rust",
            channels={
                "albedo": {
                    "noise": {"scale": 0.01, "octaves": 5, "seed": 21},
                    "lo": _c(0.30, 0.13, 0.06),
                    "hi": _c(0.55, 0.28, 0.12),
                },
                "roughness": {"value": 0.88},
                "specular": {"value": 0.35},
                "normal": {"bump": {"scale": 0.003, "octaves": 3, "strength": 0.6, "seed": 22}},
            },
            masks=[
                Mask("noise", {"scale": 0.04, "octaves": 5, "seed": 23}, lo=0.5, hi=0.65),
                Mask("ao", op="max", lo=0.2, hi=0.6),
            ],
        )
    ]


def _dust():
    return [
        Layer(
            "Dust",
            channels={
                "albedo": {"value": _c(0.62, 0.58, 0.52)},
                "roughness": {"value": 0.92},
                "specular": {"value": 0.3},
            },
            masks=[
                Mask("facing", {"direction": [0, 0, 1], "power": 2.0}, lo=0.3, hi=0.9),
                Mask("noise", {"scale": 0.03, "seed": 31}, op="multiply", lo=0.1, hi=0.9),  # soft drifts
            ],
        )
    ]


def _dirt_cavities():
    return [
        Layer(
            "Cavity dirt",
            opacity=0.8,
            channels={"albedo": {"value": _c(0.30, 0.25, 0.20)}, "roughness": {"value": 0.8}},
            blend={"albedo": "multiply"},
            masks=[Mask("ao", lo=0.1, hi=0.55, contrast=0.5)],
        )
    ]


def _bare_steel():
    s = _steel("Bare steel")
    s.channels["normal"] = {"bump": {"scale": 0.002, "octaves": 2, "strength": 0.15, "seed": 41}}
    return [s]


def _machined(name, colour, rough, aniso, grooves, strength, spread=0.06):
    """A bare metal with directional marks (noise.groove_spec): the marks' direction sets the anisotropic
    highlight's tangent, their height the roughness spread and a slight relief."""
    return Layer(
        name,
        channels={
            "albedo": {"value": _c(*colour)},
            "metal": {"value": 1.0},
            "specular": {"value": 1.0},
            "roughness": {"grooves": grooves, "lo": rough - spread, "hi": rough + spread},
            "anisotropy": {"value": aniso},
            "tangent": {"grooves": grooves},
            "normal": {"grooves": grooves, "strength": strength},
        },
    )


# Metal colours: F0 of aluminium (0.913, 0.922, 0.924) and iron/steel (0.56, 0.57, 0.58) linear, as sRGB here.
# No.4 brushed stainless is Ra 0.4-1 um: marks far below a texel, so the look is the anisotropic lobe (0.7-0.85)
# plus mm-scale streaks; turned and milled marks are periodic at the tool's feed.
def _brushed_aluminium():
    g = {"pattern": "linear", "axis": [1.0, 0.0, 0.0], "pitch": 0.0012, "streak": 0.05, "seed": 51, "bands": 0.4,
         "band": 4.0}  # fmt: skip
    return [_machined("Brushed aluminium", (0.96, 0.965, 0.97), 0.34, 0.8, g, 0.05, spread=0.1)]


def _turned_steel():
    g = {"pattern": "turned", "axis": [0.0, 0.0, 1.0], "pitch": 0.0008, "streak": 0.02, "jitter": 0.1, "seed": 52,
         "bands": 0.3, "band": 4.0}  # fmt: skip
    return [_machined("Turned steel", (0.78, 0.785, 0.79), 0.26, 0.6, g, 0.08, spread=0.05)]


def _milled_aluminium():
    g = {"pattern": "milled", "axis": [0.0, 0.0, 1.0], "feed": [1.0, 0.0, 0.0], "radius": 0.04, "pitch": 0.002,
         "streak": 0.03, "seed": 53}  # fmt: skip
    return [_machined("Face-milled aluminium", (0.95, 0.955, 0.96), 0.3, 0.5, g, 0.06)]


def _weld_bead():
    g = {"pattern": "weld", "axis": [1.0, 0.0, 0.0], "radius": 0.005, "pitch": 0.0018, "streak": 0.01,
         "jitter": 0.2, "seed": 54}  # fmt: skip
    return [_machined("Weld bead", (0.55, 0.53, 0.5), 0.45, 0.3, g, 0.35, spread=0.1)]


SMART_MATERIALS = {
    "brushed_aluminium": (
        "Brushed aluminium: highlight stretched along the brushing, fine streaks",
        _brushed_aluminium,
    ),
    "turned_steel": ("Lathe-turned steel: ring marks about an axis (set the axis and centre)", _turned_steel),
    "milled_aluminium": ("Face-milled aluminium: overlapping cutter arcs along the feed", _milled_aluminium),
    "weld_bead": ("Weld bead look: ripples across the travel direction (the bead shape is a sculpt)", _weld_bead),
    "skin_base": ("Skin tone with mottling, redness in creases, pores and oily convex areas", _skin_base),
    "painted_metal_worn": (
        "Painted steel, paint worn off the edges, grime in cavities (props, guns)",
        _painted_metal_worn,
    ),
    "bare_steel": ("Machined steel with fine grain", _bare_steel),
    "rust": ("Rust patches, more in cavities, with pitting", _rust),
    "dust": ("Dust settled on upward-facing surfaces", _dust),
    "dirt_cavities": ("Dark dirt in occluded creases", _dirt_cavities),
}


def smart_material_layers(name_or_path: str) -> list[Layer]:
    """Fresh layers of a built-in smart material, or of a saved one (.json)."""
    if name_or_path in SMART_MATERIALS:
        return SMART_MATERIALS[name_or_path][1]()
    p = Path(name_or_path)
    if p.suffix == ".json" and p.exists():
        data = json.loads(p.read_text())
        return [layer_from_dict(d) for d in data["layers"]]
    raise ValueError(f"unknown smart material {name_or_path!r}; built-ins: {sorted(SMART_MATERIALS)}")


def save_smart_material(layers: list[Layer], path: str | Path, description: str = "") -> Path:
    """Save fill layers and their generator masks as a reusable smart material."""
    keep = []
    for layer in layers:
        if layer.kind != "fill":
            continue
        masks = [m for m in layer.masks if m.kind != "paint"]
        keep.append(
            Layer(
                layer.name, "fill", layer.enabled, layer.opacity, dict(layer.channels), dict(layer.blend), masks=masks
            )
        )
    stack, arrays = layers_to_json(keep)
    if arrays:  # triplanar images: keep them inline so the file stands alone
        stack = _inline(stack, arrays)
    path = Path(path)
    path.write_text(
        json.dumps({"format": "splatpaint-smart-material", "description": description, "layers": stack}, indent=1)
    )
    return path


def _inline(obj, arrays):
    if isinstance(obj, dict):
        if set(obj) == {"$array"}:
            return arrays[obj["$array"]].tolist()
        return {k: _inline(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_inline(v, arrays) for v in obj]
    return obj
