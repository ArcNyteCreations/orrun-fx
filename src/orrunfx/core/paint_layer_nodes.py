# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint as nodes: every paint layer, folder, mask, generator and texture is a node (painter phase 2).

Three wire types, all of them recipes (plain data), so wiring costs nothing until Field Paint cooks:

- ``layers``: a stack, bottom first. A layer node takes the layers below it and adds itself on top, so a stack is a
  chain of nodes and its order is the order of the wires. A folder also takes the layers inside it.
- ``mask``: where a layer shows. A mask node takes the mask before it and combines with it (``op``).
- ``texture``: a value or colour for every point of the surface (noise, marks, an image, words, a blend of two).

A cook gives the same dicts ``orrunfx.paint`` reads from a version 1 Field Paint, each with the ``node`` that made it
(``paint.graph`` finds the node of a layer that way; ``paint.graph.plain`` takes it out again before anything is
painted or hashed).
"""

from __future__ import annotations

import json
from typing import Any

from .nodegraph import NODE_TYPES, GraphError, Socket, node
from .params import ParamSpec

LAYERS_IN, LAYERS_OUT = Socket("layers", "layers"), Socket("layers", "layers")
MASK_IN, MASK_OUT = Socket("mask", "mask"), Socket("mask", "mask")
TEX_OUT = Socket("texture", "texture")
TYPES = ("layers", "mask", "texture")  # the wire types of this file
BLENDS = ("normal", "multiply", "add", "subtract", "screen", "overlay", "detail")
OPS = ("multiply", "add", "subtract", "max", "min", "replace")
BIG = 20_000_000  # characters: as Field Paint's stack

# a fill's channels: name -> (label, a colour or direction (3 numbers), the value a new one starts with, min, max, unit)
CHANNELS: dict[str, tuple] = {
    "albedo": ("Colour", True, (0.5, 0.5, 0.5), 0.0, 100.0, ""),
    "roughness": ("Roughness", False, 0.5, 0.0, 1.0, ""),
    "metal": ("Metal", False, 0.0, 0.0, 1.0, ""),
    "specular": ("Specular", False, 0.5, 0.0, 1.0, ""),
    "normal": ("Normal", True, (0.0, 0.0, 1.0), -1.0, 1.0, ""),
    "height": ("Height", False, 0.0, -100.0, 100.0, "mm"),
    "emission": ("Glow", True, (0.0, 0.0, 0.0), 0.0, 1e6, ""),
    "opacity": ("See-through", False, 1.0, 0.0, 1.0, ""),
    "coat": ("Clear coat", False, 0.0, 0.0, 1.0, ""),
    "anisotropy": ("Anisotropy", False, 0.0, 0.0, 1.0, ""),
    "tangent": ("Anisotropy direction", True, (1.0, 0.0, 0.0), -1.0, 1.0, ""),
}


def value_param(ch: str) -> str:
    """A channel's value on a Fill Layer (``opacity`` is the layer's own)."""
    return "see_through" if ch == "opacity" else ch


def _data(ctx, text: str, what: str, kind) -> Any:
    try:
        v = json.loads(text) if text else kind()
    except json.JSONDecodeError as e:
        raise GraphError(f"node {ctx.node_id!r}: {what} is not JSON: {e}") from None
    if not isinstance(v, kind):
        raise GraphError(f"node {ctx.node_id!r}: {what} must be a {'list' if kind is list else 'dict'}")
    return v


def num3(v) -> float | list[float]:
    """Three equal numbers as one (a grey, a plain amount), else the three."""
    a = [float(x) for x in v]
    return a[0] if a[0] == a[1] == a[2] else a


# -- layers ------------------------------------------------------------------------------------------------------------
_LAYER = {"name": ParamSpec("Name", text=True, max_len=256, help="The layer's name in the Paint box"),
          "enabled": ParamSpec("Shown", toggle=True, help="Off hides the layer; its settings stay"),
          "opacity": ParamSpec("Opacity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2)}
_META = {"meta": ParamSpec("Notes", text=True, max_len=65536, help="Data kept with the layer (which smart material it came from)")}
_BLEND = {"blend": ParamSpec("Blend", choices=("auto", *BLENDS),
                             help="How the layer mixes with what is below; auto: detail for bumps, else normal"),
          "blends": ParamSpec("Blend by channel", text=True, max_len=4096,
                              help='Channels that blend their own way, as data: {"albedo": "multiply"}')}


def _layer(ctx, inputs, p, kind: str, more: dict) -> dict:
    d = {"kind": kind, "name": p["name"], "opacity": float(p["opacity"]), "enabled": bool(p["enabled"]),
         "masks": list(inputs["mask"] or ()), **more, "node": ctx.node_id}
    if p["enabled"]:
        del d["enabled"]
    meta = _data(ctx, p["meta"], "notes", dict)
    if meta:
        d["meta"] = meta
    return d


def _blend(ctx, p, chans) -> dict:
    b = {c: p["blend"] for c in chans} if p["blend"] != "auto" else {}
    b.update(_data(ctx, p["blends"], "blend by channel", dict))
    return {"blend": b} if b else {}


def _channel_specs() -> tuple[dict, dict]:
    specs, defaults = {}, {}
    for ch, (label, vec, val, lo, hi, unit) in CHANNELS.items():
        specs[f"set_{ch}"] = ParamSpec(f"Set {label.lower()}", toggle=True,
                                       help=f"The layer paints {label.lower()} (a wired texture sets it too)")
        specs[value_param(ch)] = ParamSpec(label, unit, lo, hi, max(lo, -10.0), min(hi, 10.0), 0.01, 3, vector=vec,
                                           help="Linear ACEScg" if ch in ("albedo", "emission") else "")
        defaults[f"set_{ch}"], defaults[value_param(ch)] = ch == "albedo", val
    return specs, defaults


_CH, _CHD = _channel_specs()


@node("paint_fill", "Fill Layer", "paint", "field",
      inputs=[LAYERS_IN, MASK_IN, *(Socket(c, "texture") for c in CHANNELS)], outputs=[LAYERS_OUT],
      params={**_LAYER, **_BLEND, **_CH, **_META},
      defaults={"name": "Fill", "enabled": True, "opacity": 1.0, "blend": "auto", "blends": "{}", **_CHD, "meta": "{}"},
      summary="Fills the surface: {name}")  # fmt: skip
def _paint_fill(ctx, inputs, p):
    """A paint layer that covers the whole surface where its mask lets it: a value for each channel it sets, or the
    texture wired into that channel."""
    chans = {}
    for ch, (_l, vec, *_r) in CHANNELS.items():
        if inputs[ch] is not None:
            chans[ch] = inputs[ch]
        elif p[f"set_{ch}"]:
            v = p[value_param(ch)]
            chans[ch] = {"value": [float(x) for x in v] if vec else float(v)}
    d = _layer(ctx, inputs, p, "fill", {"channels": chans, **_blend(ctx, p, chans)})
    return {"layers": (*(inputs["layers"] or ()), d)}


@node("paint_strokes", "Paint Layer", "paint", "field", inputs=[LAYERS_IN, MASK_IN], outputs=[LAYERS_OUT],
      params={**_LAYER, **_BLEND,
              "strokes": ParamSpec("Strokes", text=True, max_len=BIG, help="The brush strokes as data, oldest first"),
              "frames": ParamSpec("Rest frames", text=True, max_len=BIG,
                                  help="On a Character Body: the rest pose the strokes are kept in"), **_META},
      defaults={"name": "Paint", "enabled": True, "opacity": 1.0, "blend": "auto", "blends": "{}", "strokes": "[]",
                "frames": "", "meta": "{}"},
      summary="Brush strokes: {name}")  # fmt: skip
def _paint_strokes(ctx, inputs, p):
    """A paint layer that holds brush strokes. They are kept as recorded and laid down again on every cook, so they
    follow edits to the shape and a body's pose."""
    more = {"strokes": _data(ctx, p["strokes"], "strokes", list)}
    if p["frames"]:
        more["frames"] = p["frames"]
    b = _data(ctx, p["blends"], "blend by channel", dict)
    if p["blend"] != "auto":
        b = {**{c: p["blend"] for s in more["strokes"] for c in s.get("channels", {})}, **b}
    if b:
        more["blend"] = b
    return {"layers": (*(inputs["layers"] or ()), _layer(ctx, inputs, p, "paint", more))}


PATH_CHANNELS = ("albedo", "roughness", "metal", "specular", "emission", "height", "opacity", "coat", "anisotropy")


@node("paint_path", "Paint Path", "paint", "field", inputs=[LAYERS_IN, MASK_IN], outputs=[LAYERS_OUT],
      params={**_LAYER, "points": ParamSpec("Points", text=True, max_len=BIG, help="[[x, y, z], ...] on the surface"),
              "closed": ParamSpec("Closed", toggle=True), "smooth": ParamSpec("Smooth", toggle=True, help="A curve through the points, not straight lines"),
              "radius": ParamSpec("Radius", "m", 1e-6, 100.0, 0.0005, 0.1, 0.001, 4), "hardness": ParamSpec("Hardness", min=0.0, max=1.0, soft_min=0.0, decimals=2),
              "flow": ParamSpec("Flow", min=0.0, max=1.0, soft_min=0.0, decimals=2),
              "spacing": ParamSpec("Spacing", "", 0.01, 100.0, 0.05, 4.0, 0.05, 2, help="Between dabs, in brush radii: over 2 leaves gaps (rivets, stitches)"),
              "tip": ParamSpec("Tip", choices=("round", "square", "spatter", "grain", "chalk")),
              **{k: _CH[k] for c in PATH_CHANNELS for k in (f"set_{c}", value_param(c))},
              "more": ParamSpec("Placing", text=True, max_len=BIG, help="Mirror, copies and the shape it follows, as data"),
              "frames": ParamSpec("Rest frames", text=True, max_len=BIG, help="On a Character Body: the rest pose the points are kept in"), **_META},
      defaults={"name": "Path", "enabled": True, "opacity": 1.0, "points": "[]", "closed": False, "smooth": True, "radius": 0.005,
                "hardness": 0.8, "flow": 1.0, "spacing": 0.25, "tip": "round",
                **{k: _CHD[k] for c in PATH_CHANNELS for k in (f"set_{c}", value_param(c))}, "more": "{}", "frames": "", "meta": "{}"},
      summary="A brush line: {name}")  # fmt: skip
def _paint_path(ctx, inputs, p):
    """A brush line through a few points on the surface. Move a point, or change the brush, and the line is laid down
    again."""
    pts = _data(ctx, p["points"], "points", list)
    chans = {c: [float(x) for x in p[value_param(c)]] if CHANNELS[c][1] else float(p[value_param(c)])
             for c in PATH_CHANNELS if p[f"set_{c}"]}
    path = {"points": pts, "closed": p["closed"], "smooth": p["smooth"],
            **{k: float(p[k]) for k in ("radius", "hardness", "flow", "spacing")}}
    st = {"path": path, "channels": chans, "tip": p["tip"], "snap": True, **_data(ctx, p["more"], "placing", dict)}
    more = {"strokes": [st] if pts and chans else []}
    if p["frames"]:
        more["frames"] = p["frames"]
    return {"layers": (*(inputs["layers"] or ()), {**_layer(ctx, inputs, p, "paint", more), "path": True})}


@node("paint_folder", "Paint Folder", "paint", "field",
      inputs=[LAYERS_IN, Socket("inside", "layers"), MASK_IN], outputs=[LAYERS_OUT],
      params={**_LAYER, **_META}, defaults={"name": "Folder", "enabled": True, "opacity": 1.0, "meta": "{}"},
      summary="A folder of layers: {name}")  # fmt: skip
def _paint_folder(ctx, inputs, p):
    """A group of paint layers: the layers wired into ``inside`` are laid on what is below, then mixed in by the
    folder's own opacity and mask."""
    d = _layer(ctx, inputs, p, "folder", {"layers": list(inputs["inside"] or ())})
    return {"layers": (*(inputs["layers"] or ()), d)}


_FILTER = {"filter": ParamSpec("Filter", choices=("blur", "sharpen", "warp", "levels", "hue")),
           "size": ParamSpec("Size", "m", 1e-6, 100.0, 0.0005, 0.1, 0.001, 4, help="Blur and sharpen: how far it spreads"),
           "amount": ParamSpec("Amount", "", 0.0, 1000.0, 0.0, 4.0, 0.05, 2, help="Sharpen: how strong"),
           "push": ParamSpec("Push", "m", 0.0, 100.0, 0.0, 0.1, 0.001, 4, help="Warp: how far it moves paint"),
           "scale": ParamSpec("Warp size", "m", 1e-6, 10_000.0, 0.0005, 0.5, 0.001, 4), "octaves": ParamSpec("Octaves", "", 1, 12, 1, 8, 1, 0, integer=True),
           "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True),
           "in_low": ParamSpec("In low", min=-1e6, max=1e6, soft_min=0.0), "in_high": ParamSpec("In high", min=-1e6, max=1e6, soft_min=0.0),
           "gamma": ParamSpec("Gamma", "", 0.01, 100.0, 0.1, 4.0, 0.01, 2),
           "out_low": ParamSpec("Out low", min=-1e6, max=1e6, soft_min=0.0), "out_high": ParamSpec("Out high", min=-1e6, max=1e6, soft_min=0.0)}
_FILTERD = {"filter": "blur", "size": 0.005, "amount": 1.0, "push": 0.005, "scale": 0.03, "octaves": 3, "seed": 0,
            "in_low": 0.0, "in_high": 1.0, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0}
_HUE = {"hue": ParamSpec("Hue", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1), "saturation": ParamSpec("Saturation", "", 0.0, 100.0, 0.0, 2.0, 0.01, 2),
        "brightness": ParamSpec("Brightness", "", 0.0, 1000.0, 0.0, 2.0, 0.01, 2)}
# what each filter reads, as its own setting -> the node's
FILTERS = {"blur": {"size": "size"}, "sharpen": {"size": "size", "amount": "amount"},
           "warp": {"amount": "push", "scale": "scale", "octaves": "octaves", "seed": "seed"},
           "levels": {k: k for k in ("in_low", "in_high", "gamma", "out_low", "out_high")}, "hue": {k: k for k in _HUE}}


def _filter_spec(p) -> dict:
    return {"op": p["filter"], **{k: p[v] for k, v in FILTERS[p["filter"]].items()}}


@node("paint_filter", "Filter Layer", "paint", "field", inputs=[LAYERS_IN, MASK_IN], outputs=[LAYERS_OUT],
      params={**_LAYER, **_FILTER, **_HUE,
              **{f"on_{c}": ParamSpec(f"On {v[0].lower()}", toggle=True) for c, v in CHANNELS.items()}, **_META},
      defaults={"name": "Filter", "enabled": True, "opacity": 1.0, **_FILTERD, "hue": 0.0, "saturation": 1.0, "brightness": 1.0,
                **{f"on_{c}": c in ("albedo", "roughness", "metal") for c in CHANNELS}, "meta": "{}"},
      summary="{filter}: {name}")  # fmt: skip
def _paint_filter(ctx, inputs, p):
    """Changes the paint under it: blur, sharpen, warp, levels, or hue and saturation. Blur, sharpen and warp work along the
    surface, so they show no seams."""
    on = [c for c in CHANNELS if p[f"on_{c}"]]
    return {"layers": (*(inputs["layers"] or ()), _layer(ctx, inputs, p, "filter", {"filter": {**_filter_spec(p), "channels": on}}))}


# -- masks -------------------------------------------------------------------------------------------------------------
_MASK = {"op": ParamSpec("Combine", choices=OPS, help="How it combines with the mask wired in"),
         "invert": ParamSpec("Invert", toggle=True),
         "strength": ParamSpec("Opacity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2),
         "enabled": ParamSpec("Shown", toggle=True)}
_LEVELS = {"lo": ParamSpec("Low", "", -100.0, 100.0, 0.0, 1.0, 0.01, 3, help="At or under this the mask is 0"),
           "hi": ParamSpec("High", "", -100.0, 100.0, 0.0, 1.0, 0.01, 3, help="At or over this the mask is 1"),
           "contrast": ParamSpec("Contrast", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2)}
_MASKD = {"op": "multiply", "invert": False, "strength": 1.0, "enabled": True}
_LEVELSD = {"lo": 0.0, "hi": 1.0, "contrast": 0.0}
_01: dict[str, Any] = dict(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, step=0.01, decimals=2)
_DIR: dict[str, Any] = dict(min=-1.0, max=1.0, step=0.01, vector=True)
_M: dict[str, Any] = dict(unit="m", min=-10_000.0, max=10_000.0, soft_min=-1.0, soft_max=1.0, step=0.001, decimals=4)
_SIZE: dict[str, Any] = dict(unit="m", min=1e-6, max=10_000.0, soft_min=0.0005, soft_max=0.5, step=0.001, decimals=4)
_SEED = ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True)
_OCT = ParamSpec("Octaves", "", 1, 12, 1, 8, 1, 0, integer=True, help="How many finer copies are added")


def mask_extras(m: dict, levels: bool) -> dict:
    """The settings every mask node shares, as a mask dict's fields (those that differ from its defaults)."""
    out = {"op": m["op"], "invert": m["invert"], "opacity": float(m["strength"]), "enabled": m["enabled"]}
    if levels:
        out.update({k: float(m[k]) for k in _LEVELS})
    base = {"op": "multiply", "invert": False, "opacity": 1.0, "enabled": True, **_LEVELSD}
    return {k: v for k, v in out.items() if v != base[k]}


# mask node type -> (kind, generator type or "", its own settings' names): how paint.graph makes one from a mask dict
MASK_NODES: dict[str, tuple[str, str, tuple]] = {}


def _mask_node(name, label, kind, gen, params, defaults, help_, make=None):
    levels = not gen
    keys = tuple(params)
    MASK_NODES[name] = (kind, gen, keys)

    def cook(ctx, inputs, p):
        own = make(ctx, inputs, p) if make else {k: list(p[k]) if isinstance(p[k], tuple) else p[k] for k in keys}
        m = {"kind": kind, "params": {"type": gen, **own} if gen else own, **mask_extras(p, levels), "node": ctx.node_id}
        return {"mask": (*(inputs["mask"] or ()), m)}

    cook.__doc__ = help_
    extra = [Socket("texture", "texture")] if kind == "texture" else []
    node(name, label, "paint", "field", inputs=[MASK_IN, *extra], outputs=[MASK_OUT],
         params={**params, **(_LEVELS if levels else {}), **_MASK},
         defaults={**defaults, **(_LEVELSD if levels else {}), **_MASKD}, summary=label)(cook)


def _opt(ctx, inputs, p):
    """Position's start and end only when they are set (``auto`` off)."""
    out = {"axis": [float(x) for x in p["axis"]]}
    if not p["auto"]:
        out.update(start=float(p["start"]), end=float(p["end"]))
    if "fade" in p:
        out["contrast"] = float(p["fade"])
    return out


_AXIS = {"axis": ParamSpec("Along", **_DIR), "auto": ParamSpec("Whole object", toggle=True, help="From its bottom to its top along the axis"),
         "start": ParamSpec("From", **_M), "end": ParamSpec("To", **_M)}
_AXISD = {"axis": (0.0, 0.0, 1.0), "auto": True, "start": 0.0, "end": 1.0}
_BREAK = {"breakup": ParamSpec("Breakup", **_01), "scale": ParamSpec("Breakup size", **_SIZE), "seed": _SEED}
_AMOUNT = {"amount": ParamSpec("Amount", **_01)}
_SPREAD = {"spread": ParamSpec("Spread", **_01)}

_mask_node("mask_edge_wear", "Edge Wear", "generator", "edge_wear",
           {**_AMOUNT, "sharpness": ParamSpec("Sharpness", **_01), **_BREAK},
           {"amount": 0.5, "sharpness": 0.5, "breakup": 0.6, "scale": 0.02, "seed": 0},
           "Worn edges: convex edges, broken up by noise.")
_mask_node("mask_dirt", "Dirt", "generator", "dirt", {**_AMOUNT, **_SPREAD, **_BREAK},
           {"amount": 0.5, "spread": 0.5, "breakup": 0.5, "scale": 0.05, "seed": 1},
           "Dirt in corners and creases, broken up by noise.")
_mask_node("mask_dust", "Dust", "generator", "dust",
           {**_AMOUNT, "direction": ParamSpec("Falls from", **_DIR), **_SPREAD, **_BREAK},
           {"amount": 0.5, "direction": (0.0, 0.0, 1.0), "spread": 0.5, "breakup": 0.4, "scale": 0.03, "seed": 2},
           "Dust settled on surfaces facing up.")
_mask_node("mask_cavity_grime", "Cavity Grime", "generator", "cavity_grime",
           {**_AMOUNT, "contrast": ParamSpec("Contrast", **_01)}, {"amount": 0.6, "contrast": 0.5},
           "Grime in fine cracks and panel gaps.")
_mask_node("mask_gradient", "Position Gradient", "generator", "position",
           {**_AXIS, "fade": ParamSpec("Contrast", **_01)}, {**_AXISD, "fade": 0.0},
           "A gradient along an axis, bottom to top by default.", _opt)
_mask_node("mask_facing_soft", "Facing Direction", "generator", "world_normal",
           {"direction": ParamSpec("Direction", **_DIR), **_SPREAD}, {"direction": (0.0, 0.0, 1.0), "spread": 0.5},
           "Surfaces facing a direction.")
_mask_node("mask_feature_id", "Named Face or Part", "generator", "id",
           {"name": ParamSpec("Name", text=True, help="A face, edge, corner or part named in Edit mode"),
            "width": ParamSpec("Edge width", **_SIZE)}, {"name": "", "width": 0.002},
           "A named face, edge, corner or part of the field.")
_mask_node("mask_drips", "Drips", "generator", "drips",
           {**_AMOUNT, "length": ParamSpec("Length", **_SIZE), "width": ParamSpec("Width", **_SIZE),
            "direction": ParamSpec("Runs", **_DIR), "wander": ParamSpec("Wander", **_01), "seed": _SEED},
           {"amount": 0.5, "length": 0.05, "width": 0.004, "direction": (0.0, 0.0, -1.0), "wander": 0.3, "seed": 3},
           "Runs of rust, rain or paint down the sides.")
_mask_node("mask_thin", "Thin Parts", "generator", "thickness", _AMOUNT, {"amount": 0.5},
           "Thin parts: fins, ears, edges light shows through.")

_mask_node("mask_curvature", "Curvature Mask", "curvature", "",
           {"side": ParamSpec("Side", choices=("convex", "concave", "both", "signed"))}, {"side": "convex"},
           "How sharply the surface bends: edges (convex), creases (concave) or both.")
_mask_node("mask_ao", "Occlusion Mask", "ao", "", {"occluded": ParamSpec("Closed-in parts", toggle=True)},
           {"occluded": True}, "Closed-in parts of the surface, or the open ones.")
_mask_node("mask_cavity", "Cavity Mask", "cavity", "", {}, {}, "Fine cracks and gaps.")
_mask_node("mask_thickness", "Thickness Mask", "thickness", "", {}, {}, "How thick the solid is under the surface (1 = thick).")
_NOISE = {"scale": ParamSpec("Size", **_SIZE), "octaves": _OCT, "roughness": ParamSpec("Roughness", **_01), "seed": _SEED}
_NOISED = {"scale": 0.05, "octaves": 4, "roughness": 0.5, "seed": 0}
_mask_node("mask_noise", "Noise Mask", "noise", "", _NOISE, _NOISED, "3D fractal noise as a mask.")
_mask_node("mask_height", "Height Mask", "height", "", _AXIS, _AXISD, "A straight ramp along an axis.", _opt)
_mask_node("mask_facing", "Facing Mask", "facing", "",
           {"direction": ParamSpec("Direction", **_DIR), "power": ParamSpec("Power", "", 0.01, 100.0, 0.5, 8.0, 0.1, 2)},
           {"direction": (0.0, 0.0, 1.0), "power": 1.0}, "How squarely the surface faces a direction.")


def _region(ctx, inputs, p):
    c = [float(x) for x in p["center"]]
    if p["shape"] == "ball":
        return {"center": c, "radius": float(p["radius"]), "falloff": float(p["falloff"])}
    h = [float(x) for x in p["half"]]
    return {"min": [a - b for a, b in zip(c, h, strict=True)], "max": [a + b for a, b in zip(c, h, strict=True)],
            "falloff": float(p["falloff"])}


_mask_node("mask_region", "Region Mask", "region", "",
           {"shape": ParamSpec("Shape", choices=("ball", "box")), "center": ParamSpec("Centre", vector=True, **_M),
            "radius": ParamSpec("Radius", **_SIZE), "half": ParamSpec("Half size", vector=True, **_SIZE),
            "falloff": ParamSpec("Falloff", "m", 0.0, 10_000.0, 0.0, 0.1, 0.001, 4)},
           {"shape": "ball", "center": (0.0, 0.0, 0.0), "radius": 0.1, "half": (0.1, 0.1, 0.1), "falloff": 0.0},
           "A ball or a box in space.", _region)
_mask_node("mask_feature", "Feature Mask", "feature", "",
           {"name": ParamSpec("Name", text=True, help="A face, edge, corner or part named in Edit mode"),
            "width": ParamSpec("Edge width", **_SIZE)}, {"name": "", "width": 0.002},
           "A named face, edge, corner or part, with levels.")


def _flood(ctx, inputs, p):
    out = {"point": [float(x) for x in p["point"]], "by": p["by"], "angle": float(p["angle"])}
    a = _data(ctx, p["anchor"], "the anchor", dict)
    return {**out, **({"anchor": a} if a else {}), **({"frames": p["frames"]} if p["frames"] else {})}


_mask_node("mask_flood", "Fill Region", "flood", "",
           {"point": ParamSpec("Start", vector=True, **_M),
            "by": ParamSpec("Stops at", choices=("angle", "flat", "connected"),
                            help="angle: a sharper turn than this; flat: also where it faces away; connected: the whole piece"),
            "angle": ParamSpec("Angle", "°", 0.0, 180.0, 0.0, 90.0, 1.0, 1),
            "anchor": ParamSpec("Follows", text=True, max_len=65536, help="The shape the start moves with, as data"),
            "frames": ParamSpec("Rest frames", text=True, max_len=BIG, help="On a Character Body: the rest pose the start is kept in")},
           {"point": (0.0, 0.0, 0.0), "by": "angle", "angle": 30.0, "anchor": "{}", "frames": ""},
           "The surface reached from a point: a face, a smooth part or a whole piece.", _flood)
_mask_node("mask_constant", "Constant Mask", "constant", "", {"value": ParamSpec("Value", **_01)}, {"value": 1.0},
           "The same everywhere.")
_mask_node("mask_filter", "Filter Mask", "filter", "",
           {**_FILTER, "filter": ParamSpec("Filter", choices=("blur", "sharpen", "warp", "levels"))}, _FILTERD,
           "Changes the mask wired in: blur, sharpen, warp or levels, along the surface.", lambda c, i, p: _filter_spec(p))
_mask_node("mask_texture", "Texture Mask", "texture", "", {}, {}, "Any texture as a mask: how bright it is.",
           lambda ctx, inputs, p: {"source": inputs["texture"] if inputs["texture"] is not None else {"value": 1.0}})


@node("mask_data", "Mask Data", "paint", "field", inputs=[MASK_IN], outputs=[MASK_OUT],
      params={"data": ParamSpec("Mask", text=True, max_len=BIG, help="One mask as data: {kind, params, op, lo, hi, ...}"),
              "enabled": _MASK["enabled"]},
      defaults={"data": '{"kind": "constant", "params": {"value": 1.0}}', "enabled": True}, summary="A mask as data")
def _mask_data(ctx, inputs, p):
    """A mask given as data: what the other mask nodes have no settings for (a projected image's outline, dabs)."""
    m = _data(ctx, p["data"], "the mask", dict)
    m = {k: v for k, v in m.items() if k != "enabled"}
    if not p["enabled"]:
        m["enabled"] = False
    return {"mask": (*(inputs["mask"] or ()), {**m, "node": ctx.node_id})}


# -- textures ----------------------------------------------------------------------------------------------------------
_RANGE = {"low": ParamSpec("From", vector=True, min=-1e6, max=1e6, soft_min=0.0, soft_max=1.0, step=0.01),
          "high": ParamSpec("To", vector=True, min=-1e6, max=1e6, soft_min=0.0, soft_max=1.0, step=0.01)}
_RANGED = {"low": (0.0, 0.0, 0.0), "high": (1.0, 1.0, 1.0)}
# texture node type -> the source key it makes: how paint.graph makes one from a fill's source dict
TEX_NODES: dict[str, str] = {}


def _tex(name, label, key, params, defaults, make, help_, inputs=()):
    TEX_NODES[name] = key

    def cook(ctx, inputs, p):
        return {"texture": {**make(ctx, inputs, p), "node": ctx.node_id}}

    cook.__doc__ = help_
    node(name, label, "paint", "field", inputs=[Socket(i, "texture" if i != "mask" else "mask") for i in inputs],
         outputs=[TEX_OUT], params=params, defaults=defaults, summary=label)(cook)


def _range(p) -> dict:
    return {"lo": num3(p["low"]), "hi": num3(p["high"])}


def _noise(p) -> dict:
    return {"scale": float(p["scale"]), "octaves": int(p["octaves"]), "roughness": float(p["roughness"]), "seed": int(p["seed"])}


_tex("tex_value", "Value", "value", {"value": ParamSpec("Value", vector=True, min=-1e6, max=1e6, soft_min=0.0, soft_max=1.0)},
     {"value": (0.5, 0.5, 0.5)}, lambda c, i, p: {"value": num3(p["value"])}, "One value or colour (linear ACEScg).")
_tex("tex_noise", "Noise", "noise", {**_NOISE, **_RANGE}, {**_NOISED, **_RANGED},
     lambda c, i, p: {"noise": _noise(p), **_range(p)}, "3D fractal noise between two values.")
_tex("tex_bump", "Noise Bump", "bump",
     {"scale": _NOISE["scale"], "octaves": _OCT, "strength": ParamSpec("Strength", "", 0.0, 100.0, 0.0, 1.0, 0.01, 3), "seed": _SEED},
     {"scale": 0.01, "octaves": 3, "strength": 0.3, "seed": 0},
     lambda c, i, p: {"bump": {k: p[k] for k in ("scale", "octaves", "strength", "seed")}},
     "Noise as relief, for the normal channel: hammered metal, pores, grain.")

_GROOVE = {"pattern": ParamSpec("Pattern", choices=("linear", "turned", "milled", "weld")),
           "profile": ParamSpec("Profile", choices=("auto", "noise", "periodic")),
           "axis": ParamSpec("Axis", **_DIR), "feed": ParamSpec("Feed", **_DIR), "centre": ParamSpec("Centre", vector=True, **_M),
           "radius": ParamSpec("Radius", **_SIZE), "pitch": ParamSpec("Pitch", "m", 1e-7, 100.0, 0.0001, 0.01, 0.0001, 5),
           "streak": ParamSpec("Streak", "m", 1e-7, 100.0, 0.001, 0.1, 0.001, 4),
           "jitter": ParamSpec("Jitter", "", 0.0, 100.0, 0.0, 1.0, 0.01, 2),
           "bands": ParamSpec("Bands", **_01), "band": ParamSpec("Band width", "", 1.0, 1000.0, 1.0, 32.0, 0.5, 1), "seed": _SEED}
_GROOVED = {"pattern": "linear", "profile": "auto", "axis": (1.0, 0.0, 0.0), "feed": (1.0, 0.0, 0.0), "centre": (0.0, 0.0, 0.0),
            "radius": 0.05, "pitch": 0.0008, "streak": 0.03, "jitter": 0.15, "bands": 0.0, "band": 8.0, "seed": 0}


def _grooves(ctx, inputs, p):
    g = {k: [float(x) for x in p[k]] if k in ("axis", "feed", "centre") else p[k] for k in _GROOVE}
    if g["profile"] == "auto":
        del g["profile"]
    return {"grooves": g, **_range(p), "strength": float(p["strength"])}


_tex("tex_grooves", "Machining Marks", "grooves",
     {**_GROOVE, "strength": ParamSpec("Relief", "", 0.0, 100.0, 0.0, 1.0, 0.01, 3), **_RANGE},
     {**_GROOVED, "strength": 0.1, **_RANGED}, _grooves,
     "Brushed, turned, milled or weld marks: relief on normal, their direction on tangent, a range elsewhere.")

_PIC = {"image": ParamSpec("Image", text=True, max_len=4096, help="The image file"),
        "scale": ParamSpec("Size", **_SIZE), "sharpness": ParamSpec("Sharpness", "", 0.1, 64.0, 1.0, 16.0, 0.5, 1),
        "offset": ParamSpec("Offset", vector=True, **_M),
        "low": ParamSpec("From", min=-1e6, max=1e6, soft_min=0.0, help="Its darkest, on a channel that is one number"),
        "high": ParamSpec("To", min=-1e6, max=1e6, soft_min=0.0, help="Its brightest, on a channel that is one number"),
        "directx": ParamSpec("DirectX normal map", toggle=True, help="The map's green points down"),
        "strength": ParamSpec("Strength", "", 0.0, 1e6, 0.0, 10.0, 0.1, 2, help="On glow: how bright")}
_PICD = {"image": "", "scale": 0.5, "sharpness": 4.0, "offset": (0.0, 0.0, 0.0), "low": 0.0, "high": 1.0, "directx": False, "strength": 1.0}


def _image(ctx, inputs, p):
    if not p["image"]:
        return {"value": 0.5}  # nothing picked yet: mid grey, not an error on a new node
    out = {"triplanar": {"image": p["image"], "scale": float(p["scale"]), "sharpness": float(p["sharpness"]),
                         "offset": [float(x) for x in p["offset"]]}, "lo": float(p["low"]), "hi": float(p["high"]),
           "strength": float(p["strength"])}
    return {**out, "directx": True} if p["directx"] else out


_tex("tex_image", "Image", "triplanar", _PIC, _PICD, _image,
     "An image laid on along x, y and z and blended: no seams and no stretch on any side.")
_tex("tex_data", "Texture Data", "", {"data": ParamSpec("Texture", text=True, max_len=BIG, help="One source as data")},
     {"data": '{"value": 0.5}'}, lambda c, i, p: {k: v for k, v in _data(c, p["data"], "the texture", dict).items() if k != "node"},
     "A texture given as data: a label, words, an image on a plane or round an axis, a projected picture.")


def _in(inputs, name, default):
    return inputs[name] if inputs[name] is not None else {"value": default}


_tex("tex_blend", "Blend Textures", "tex",
     {"mode": ParamSpec("Blend", choices=BLENDS[:-1]), "factor": ParamSpec("Factor", **_01)}, {"mode": "normal", "factor": 0.5},
     lambda c, i, p: {"tex": {"op": "blend", "mode": p["mode"], "factor": _in(i, "factor", float(p["factor"])),
                              "a": _in(i, "a", 0.0), "b": _in(i, "b", 1.0)}},
     "Texture b over texture a by a blend mode; a wired factor decides where.", ("a", "b", "factor"))
_tex("tex_levels", "Levels", "tex",
     {"in_low": ParamSpec("In low", min=-1e6, max=1e6, soft_min=0.0), "in_high": ParamSpec("In high", min=-1e6, max=1e6, soft_min=0.0),
      "gamma": ParamSpec("Gamma", "", 0.01, 100.0, 0.1, 4.0, 0.01, 2), "out_low": ParamSpec("Out low", min=-1e6, max=1e6, soft_min=0.0),
      "out_high": ParamSpec("Out high", min=-1e6, max=1e6, soft_min=0.0)},
     {"in_low": 0.0, "in_high": 1.0, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0},
     lambda c, i, p: {"tex": {"op": "levels", "a": _in(i, "a", 0.5), **{k: float(p[k]) for k in
                              ("in_low", "in_high", "gamma", "out_low", "out_high")}}},
     "Stretch a range of a texture, bend its middle and set the new range.", ("a",))
_tex("tex_hue", "Hue and Saturation", "tex",
     {"hue": ParamSpec("Hue", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1),
      "saturation": ParamSpec("Saturation", "", 0.0, 100.0, 0.0, 2.0, 0.01, 2),
      "brightness": ParamSpec("Brightness", "", 0.0, 1000.0, 0.0, 2.0, 0.01, 2)},
     {"hue": 0.0, "saturation": 1.0, "brightness": 1.0},
     lambda c, i, p: {"tex": {"op": "hue", "a": _in(i, "a", 0.5), **{k: float(p[k]) for k in ("hue", "saturation", "brightness")}}},
     "Turn a texture's hue and change its saturation and brightness.", ("a",))
_tex("tex_ramp", "Colour Ramp", "tex",
     {"low": ParamSpec("Colour at 0", vector=True, min=0.0, max=1e6, soft_min=0.0), "middle": ParamSpec("Colour between", vector=True, min=0.0, max=1e6, soft_min=0.0),
      "high": ParamSpec("Colour at 1", vector=True, min=0.0, max=1e6, soft_min=0.0), "at": ParamSpec("Middle at", "", 0.001, 0.999, 0.0, 1.0, 0.01, 3)},
     {"low": (0.0, 0.0, 0.0), "middle": (0.5, 0.5, 0.5), "high": (1.0, 1.0, 1.0), "at": 0.5},
     lambda c, i, p: {"tex": {"op": "ramp", "a": _in(i, "a", 0.5), "at": float(p["at"]),
                              **{k: [float(x) for x in p[k]] for k in ("low", "middle", "high")}}},
     "Colours a texture by how bright it is, through three colours.", ("a",))
_tex("tex_warp", "Warp", "tex",
     {"amount": ParamSpec("Amount", "m", 0.0, 1000.0, 0.0, 0.1, 0.001, 4), "scale": _NOISE["scale"], "octaves": _OCT, "seed": _SEED},
     {"amount": 0.01, "scale": 0.05, "octaves": 3, "seed": 0},
     lambda c, i, p: {"tex": {"op": "warp", "a": _in(i, "a", 0.5), "amount": float(p["amount"]), "scale": float(p["scale"]),
                              "octaves": int(p["octaves"]), "seed": int(p["seed"])}},
     "Pushes a texture about by noise, in 3D, so it stays seamless.", ("a",))
_tex("tex_cells", "Cells", "tex",
     {"scale": _NOISE["scale"], "kind": ParamSpec("Kind", choices=("distance", "edges", "cells")),
      "random": ParamSpec("Randomness", **_01), "seed": _SEED},
     {"scale": 0.02, "kind": "distance", "random": 1.0, "seed": 0},
     lambda c, i, p: {"tex": {"op": "cells", "scale": float(p["scale"]), "kind": p["kind"], "random": float(p["random"]), "seed": int(p["seed"])}},
     "3D cells: spots (distance), cracks (edges) or a random shade a cell.")
_tex("tex_math", "Math", "tex",
     {"op": ParamSpec("Does", choices=("add", "subtract", "multiply", "divide", "min", "max", "power", "absolute", "step")),
      "value": ParamSpec("b", min=-1e6, max=1e6, soft_min=0.0)}, {"op": "multiply", "value": 1.0},
     lambda c, i, p: {"tex": {"op": "math", "do": p["op"], "a": _in(i, "a", 0.5), "b": _in(i, "b", float(p["value"]))}},
     "Arithmetic on two textures, or a texture and a number.", ("a", "b"))
_tex("tex_position", "Position", "tex",
     {"scale": ParamSpec("Metres to 1", "m", 1e-6, 1e6, 0.01, 10.0, 0.01, 3), "origin": ParamSpec("Origin", vector=True, **_M)},
     {"scale": 1.0, "origin": (0.0, 0.0, 0.0)},
     lambda c, i, p: {"tex": {"op": "position", "scale": float(p["scale"]), "origin": [float(x) for x in p["origin"]]}},
     "Where a point is, as x, y and z.")
_tex("tex_direction", "Surface Direction", "tex", {}, {}, lambda c, i, p: {"tex": {"op": "direction"}},
     "Which way the surface faces, as x, y and z from 0 to 1.")
_tex("tex_mask", "Mask to Texture", "tex", {}, {},
     lambda c, i, p: {"tex": {"op": "mask", "masks": list(i["mask"] or ())}},
     "A mask as a texture: wear, dirt, curvature or cavity for a ramp or a blend.", ("mask",))

PAINT_TYPES = tuple(k for k, t in NODE_TYPES.items() if t.category == "paint")
