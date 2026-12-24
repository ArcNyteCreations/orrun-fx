# SPDX-License-Identifier: GPL-3.0-or-later
"""Rock nodes: boulders, spires, arches, outcrops and cliffs as field models (docs/ROCKS.md)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any

from ..fields import ground as FG
from ..rocks import group as RG
from ..rocks import presets as RP
from ..rocks.bricks import RockLook
from ..rocks.shape import FORMS, RockSpec, with_
from ..rocks.types import TYPES
from .field_nodes import FIELD_OUT
from .nodegraph import KEY_EXTRA, GraphError, node
from .params import ParamSpec

VERSION = 1  # of the shapes: bump when the same settings give another rock
FILLS = ("dirt", "sand", "scree", "grass", "snow")


def _x(label, hi, help, soft=None, lo=0.0):
    return ParamSpec(label, "", lo, hi, lo, soft if soft is not None else hi, 0.05, 2, help=help)


_LOOK = {
    "dirt": _x("Dirt", 1.0, "Soil or sand in the cracks and on the ledges"),
    "fill": ParamSpec("Dirt is", choices=FILLS, help="What lies in the cracks"),
    "moss": _x("Moss", 1.0, "Moss, first on tops and in hollows"),
    "lichen": _x("Lichen", 1.0, "Patches of lichen"),
    "snow": _x("Snow", 1.0, "Snow on everything flat enough to hold it"),
    "depth": _x("Texture depth", 4.0, "How far the surface texture stands out of the shape, x its real height (0: shading only)", 2.0),
    "midlevel": _x("Midlevel", 1.0, "The height in the texture that stays on the shape's own surface: 0 only adds, 1 only cuts in"),
    "fine": _x("Bump strength", 10.0, "Strength of the relief too fine for the detail cell, which is shading only (0: none)", 2.0),
    "texture_size": ParamSpec("Texture size", "", 0.05, 20.0, 0.25, 4.0, 0.05, 2, help="x the scanned texture's real size"),
    "tint": ParamSpec("Tint", "", 0.0, 4.0, 0.0, 1.0, 0.01, 2, vector=True, help="Colour the rock is multiplied by (red, green, blue)"),
    "variation": _x("Colour variation", 1.0, "Patches of lighter and darker rock"),
}
_COUNT = {
    "count": ParamSpec("Number of rocks", "", 1, 2000, 1, 60, 1, 0, integer=True, help="More than 1: that many rocks lying on level ground"),
    "spread": ParamSpec("Spread", "m", 0.0, 1e4, 0.0, 50.0, 0.1, 2, help="How far from the middle the rocks lie"),
    "size_vary": ParamSpec("Size variation", "", 0.0, 4.0, 0.0, 2.0, 0.05, 2, help="0: all one size; 1: from half to twice the size"),
    "axis_vary": ParamSpec("Variation by axis", "", 0.0, 4.0, 0.0, 2.0, 0.05, 2, vector=True,
                           help="How much each different rock's width, depth and height differ; 1: from half to twice"),
    "variants": ParamSpec("Different rocks", "", 1, 64, 1, 12, 1, 0, integer=True, help="How many different shapes the rocks pick from"),
}
_COUNT0 = {"count": 1, "spread": 5.0, "size_vary": 0.5, "axis_vary": (0.0, 0.0, 0.0), "variants": 4}


def make(ctx, spec: RockSpec, look: RockLook, cell: float, p: dict) -> dict:
    """The rock (or rocks) as a field: built once per content."""
    from splatchar.model.recipe import EXTERNALS

    from ..fields.model import FieldError, FieldModel
    from ..rocks.bricks import build
    from .import_nodes import StoreShape

    n = int(p.get("count", 1))
    rows = RG.placed(spec, n, float(p["spread"]), float(p["size_vary"]), spec.seed, min(int(p["variants"]), n)) if n > 1 else None

    def one(s: RockSpec):
        key = "rock-" + hashlib.sha1(json.dumps([VERSION, asdict(s), asdict(look), float(cell), FG.textures()]).encode()).hexdigest()[:20]
        shape = EXTERNALS.get("import-" + key)
        return shape if shape is not None else StoreShape(build(s, look, float(cell), name=ctx.node_id), key).register()

    try:
        if rows is None:
            shape = one(spec)
        else:
            kinds = [RG.variant(spec, k, p["axis_vary"]) for k in range(min(int(p["variants"]), n))]
            parts = [one(s) for s in kinds]
            key = "rocks-" + hashlib.sha1(json.dumps([[s.ref for s in parts], rows]).encode()).hexdigest()[:20]
            shape = EXTERNALS.get("import-" + key)
            if shape is None:
                shape = StoreShape(RG.assemble([s.store for s in parts], spec, rows, cell, ctx.node_id, [s.size[2] for s in kinds]), key)
                shape.parts = parts  # holds the variants, so another size or spread reuses them
                shape = shape.register()
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except (ValueError, FieldError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@node("rock", "Rock", "terrain", "field", outputs=[FIELD_OUT],
      params={"form": ParamSpec("Shape", choices=tuple(FORMS), help="Boulder, slab, pebble, spire, sea stack, arch, outcrop, cliff wall, columns or a pile"),
              "kind": ParamSpec("Rock type", choices=tuple(TYPES), help="How it cracks, layers, wears and looks"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 1000, 1, 0, integer=True, help="Another seed, another rock of the same kind"),
              "size": ParamSpec("Size", "m", 0.001, 1e4, 0.05, 30.0, 0.05, 3, vector=True, help="Width, depth and height"),
              "cell": ParamSpec("Detail cell", "m", 0.0001, 10.0, 0.002, 0.2, 0.001, 4, help="Smallest detail built into the shape: halving it takes about 4x the memory"),
              "cuts": _x("Corner cuts", 8.0, "Corners and edges broken off a boulder (0.65 is the average of real rock fragments)", 4.0),
              "skew": ParamSpec("Skew", "", -2.0, 2.0, -1.0, 1.0, 0.05, 2, vector=True, help="Leans the shape along x, y and z"),
              "deform": _x("Deform", 4.0, "Large bends and bulges", 1.5),
              "joints": ParamSpec("Crack spacing", "m", 0.0, 1e3, 0.0, 10.0, 0.1, 2, help="Distance between the main cracks of outcrops, spires, arches and cliffs (0: none)"),
              "crack": _x("Crack width", 10.0, "x the rock type's own", 4.0),
              "missing": _x("Fallen blocks", 1.0, "How many of the outer blocks have fallen out"),
              "layering": _x("Layer depth", 10.0, "How far soft layers are worn back, x the rock type's own", 3.0),
              "bed_size": ParamSpec("Layer thickness", "", 0.05, 20.0, 0.25, 4.0, 0.05, 2, help="x the rock type's own"),
              "dip": ParamSpec("Layer tilt", "°", -90.0, 90.0, -90.0, 90.0, 1.0, 0, help="Lean of the layers and cracks"),
              "strike": ParamSpec("Layer turn", "°", -360.0, 360.0, 0.0, 360.0, 1.0, 0, help="Which way the layers and cracks run"),
              "rough": _x("Roughness", 10.0, "Size of the broken surface's bumps, x the rock type's own", 3.0),
              "round": _x("Smoothing", 5.0, "How round the corners are worn, x the rock type's own", 3.0),
              "pits": _x("Pits", 5.0, "Holes in limestone and tuff, x the rock type's own", 3.0),
              "wear": _x("Weathering", 1.0, "Rounds corners, opens cracks and cuts soft layers back"),
              **_LOOK, **_COUNT},
      defaults={"form": "boulder", "kind": "granite", "seed": 1, "size": (2.0, 1.5, 1.2), "cell": 0.016, "cuts": 1.8,
                "skew": (0.0, 0.0, 0.0), "deform": 0.25, "joints": 1.0, "crack": 1.0, "missing": 0.35, "layering": 1.0,
                "bed_size": 1.0, "dip": 0.0, "strike": 0.0, "rough": 1.0, "round": 1.0, "pits": 1.0, "wear": 0.3,
                "dirt": 0.25, "fill": "dirt", "moss": 0.0, "lichen": 0.1, "snow": 0.0, "depth": 1.0, "midlevel": 0.5, "fine": 1.0, "texture_size": 1.0,
                "tint": (1.0, 1.0, 1.0), "variation": 0.5, **_COUNT0},
      summary="A {kind} {form}")  # fmt: skip
def _rock(ctx, inputs, p):
    """A rock from its geology: a body, cracked into blocks, layered, worn, broken rough and covered with scanned
    rock, soil, moss, lichen and snow. The result is a solid field model, so it cuts, breaks and works with the sims."""
    try:
        kw: dict[str, Any] = {k: (tuple(float(v) for v in p[k]) if k in ("size", "skew") else p[k])
                              for k in RockSpec.__dataclass_fields__}
        spec = RockSpec(**kw)
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return make(ctx, spec, _look(p), float(p["cell"]), p)


def _look(p) -> RockLook:
    kw: dict[str, Any] = {k: (tuple(float(v) for v in p[k]) if k == "tint" else p[k]) for k in RockLook.__dataclass_fields__}
    return RockLook(**kw)


@node("rock_preset", "Rock Preset", "terrain", "field", outputs=[FIELD_OUT],
      params={"preset": ParamSpec("Preset", choices=RP.names(), help="A ready-made rock, formation or cliff"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 1000, 1, 0, integer=True, help="Another seed, another rock of the same kind"),
              "scale": ParamSpec("Scale", "", 0.001, 1000.0, 0.1, 5.0, 0.05, 3, help="x the preset's own size; the detail scales with it"),
              "detail": ParamSpec("Detail", "", 0.1, 8.0, 0.25, 2.0, 0.05, 2, help="2: details half as big, about 4x the memory"),
              "moss": _x("More moss", 1.0, "Added to the preset's own"),
              "snow": _x("More snow", 1.0, "Added to the preset's own"), **_COUNT},
      defaults={"preset": "granite_boulder", "seed": 1, "scale": 1.0, "detail": 1.0, "moss": 0.0, "snow": 0.0, **_COUNT0},
      summary="The {preset} preset")  # fmt: skip
def _rock_preset(ctx, inputs, p):
    """One of the ready-made rocks: boulders, pebbles, slabs, spires, sea stacks, arches, outcrops, cliffs, basalt
    columns and piles. Use Rock for every setting."""
    from dataclasses import replace

    spec, look, cell = RP.preset(str(p["preset"]), int(p["seed"]))
    k = float(p["scale"])
    spec = with_(spec, size=tuple(k * a for a in spec.size), joints=k * spec.joints)
    look = replace(look, moss=min(look.moss + float(p["moss"]), 1.0), snow=min(look.snow + float(p["snow"]), 1.0))
    return make(ctx, spec, look, k * cell / float(p["detail"]), p)


for _t in ("rock", "rock_preset"):
    KEY_EXTRA[_t] = lambda run, node_id: FG.textures()  # installing the scanned surfaces cooks these again
