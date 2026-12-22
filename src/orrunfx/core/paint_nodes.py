# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Paint: a layer stack painted on a field's surface tiles (paint on bricks P1, ``orrunfx.paint``)."""

from __future__ import annotations

import json

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_IN, FIELD_OUT, _need
from .nodegraph import GraphError, node
from .params import ParamSpec


@node("field_paint", "Field Paint", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"stack": ParamSpec("Layers", text=True, max_len=20_000_000,
                                 help="The paint layers as data, bottom first: fills (colour, roughness, metal, "
                                      "normal relief, anisotropy and its direction, emission, height, opacity, "
                                      "coat; values, noise, images laid triplanar, planar or round an axis, text) "
                                      "and paint layers (brush strokes) with masks and generators (curvature, AO, "
                                      "cavity, edge wear, dirt, dust, position, named features, ...), in folders; "
                                      "smart materials add several at once"),
              "resolution": ParamSpec("Resolution", "", 16, 2048, 64, 1024, 16, 0, integer=True,
                                      help="Cells along the field's longest side when it has no surface tiles of "
                                           "its own yet (an import keeps its own)"),
              "detail": ParamSpec("Detail", "", -1, 32, -1, 32, 1, 0, integer=True,
                                  help="Texels a tile side to paint at: 0 the surface's own (8 on a new field), "
                                       "8, 16 or 32 (4x and 16x the texels of 8), -1 picks from the finest brush "
                                       "stroke (at least 3 texels across it)")},
      defaults={"stack": "[]", "resolution": 256, "detail": 0},
      summary="Paint layers on the field's surface")  # fmt: skip
def _field_paint(ctx, inputs, p):
    """Paint on the field's surface: a stack of layers (Substance-style fills and masks, smart materials, brush
    strokes, projected images) evaluated on its brick tiles. Re-evaluated on whatever comes in, so the paint
    follows upstream changes; an import's own textures are the bottom layer."""
    from splatchar.model.recipe import EXTERNALS

    from ..paint import node as PN
    from .import_nodes import StoreShape

    f = _need(ctx, inputs)
    try:
        layers = PN.parse(p["stack"])
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if not layers:
        return {"field": f}
    detail = int(p.get("detail", 0))
    if detail not in (-1, 0, *PN.DETAILS):
        raise GraphError(f"node {ctx.node_id!r}: detail is -1 (auto), 0, 8, 16 or 32")
    key = PN.content_key(f, p["stack"], int(p["resolution"]), detail)
    shape = EXTERNALS.get("import-" + key)
    if shape is None:
        from ..paint.stack import StackError

        try:
            st = PN.paint_field(f, layers, int(p["resolution"]), detail, json.loads(p["stack"] or "[]"))
        except (StackError, ValueError, TypeError, KeyError, RuntimeError) as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        root = f.nodes[f.root]
        src = EXTERNALS.get(root.get("ref")) if root.get("kind") == "external" else None
        shape = StoreShape(st, key, getattr(src, "meshes", None)).register()  # an import keeps its exact shape
        shape.unpainted = f  # paint never moves the surface: the view draws this field's bricks (view_bricks)
    try:
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
