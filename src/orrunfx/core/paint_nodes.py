# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Paint: a layer stack painted on a field's surface tiles (paint on bricks P1, ``orrunfx.paint``)."""

from __future__ import annotations

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_IN, FIELD_OUT, _need
from .nodegraph import GraphError, node
from .params import ParamSpec


@node("field_paint", "Field Paint", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"stack": ParamSpec("Layers", text=True, max_len=2_000_000,
                                 help="The paint layers as data, bottom first: fills (colour, roughness, metal, "
                                      "normal relief, anisotropy and its direction) with masks (curvature, AO, "
                                      "cavity, thickness, noise, height, facing, region, named features, brush "
                                      "strokes, projected images); smart materials add several at once"),
              "resolution": ParamSpec("Resolution", "", 16, 2048, 64, 1024, 16, 0, integer=True,
                                      help="Cells along the field's longest side when it has no surface tiles of "
                                           "its own yet (an import keeps its own)")},
      defaults={"stack": "[]", "resolution": 256},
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
    key = PN.content_key(f, p["stack"], int(p["resolution"]))
    shape = EXTERNALS.get("import-" + key)
    if shape is None:
        from ..paint.stack import StackError

        try:
            st = PN.paint_field(f, layers, int(p["resolution"]))
        except (StackError, ValueError, TypeError, KeyError, RuntimeError) as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        root = f.nodes[f.root]
        src = EXTERNALS.get(root.get("ref")) if root.get("kind") == "external" else None
        shape = StoreShape(st, key, getattr(src, "meshes", None)).register()  # an import keeps its exact shape
    try:
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
