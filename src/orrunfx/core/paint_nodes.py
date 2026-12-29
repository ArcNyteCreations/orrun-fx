# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint Surface: a layer stack painted on a field's surface tiles (paint on bricks P1, ``orrunfx.paint``)."""

from __future__ import annotations

import json

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_IN, FIELD_OUT, _need
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec


@node("field_paint", "Paint Surface", "field", "field", inputs=[FIELD_IN, Socket("layers", "layers")], outputs=[FIELD_OUT],
      params={"resolution": ParamSpec("Resolution", "", 16, 2048, 64, 1024, 16, 0, integer=True,
                                      help="Cells along the field's longest side when it has no surface tiles of "
                                           "its own yet (an import keeps its own)"),
              "detail": ParamSpec("Detail", "", -1, 32, -1, 32, 1, 0, integer=True,
                                  help="Texels a tile side to paint at: 0 the surface's own (8 on a new field), "
                                       "8, 16 or 32 (4x and 16x the texels of 8), -1 picks from the finest brush "
                                       "stroke (at least 3 texels across it)"),
              "show": ParamSpec("Show", choices=("picture", "layer", "mask"),
                                help="picture: every layer; layer: one alone; mask: where it shows, white on black. Exporting the paint always takes the whole picture"),
              "show_layer": ParamSpec("Layer Shown", text=True, max_len=256, help="The layer node shown alone")},
      defaults={"resolution": 256, "detail": 0, "show": "picture", "show_layer": ""},
      summary="Paint layers on the field's surface")  # fmt: skip
def _field_paint(ctx, inputs, p):
    """Paint on the field's surface: the paint layers wired in, bottom first, evaluated on its brick tiles. Evaluated
    again on whatever comes in, so the paint follows upstream changes; an import's own textures are the bottom layer."""
    from ..paint.graph import plain, shown

    f = _need(ctx, inputs)
    if not inputs["layers"]:
        return {"field": f}
    return _paint(ctx, f, p, json.dumps(plain(shown(list(inputs["layers"]), p["show"], p["show_layer"])), separators=(",", ":")))


def _paint(ctx, f, p, stack: str) -> dict:
    """``f`` with the layers of ``stack`` (JSON) painted on it."""
    from ..fields.core.recipe import EXTERNALS

    from ..paint import node as PN
    from ..paint import quick
    from .import_nodes import StoreShape

    try:
        layers = PN.parse(stack)
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    if not layers:
        return {"field": f}
    detail = int(p.get("detail", 0))
    if detail not in (-1, 0, *PN.DETAILS):
        raise GraphError(f"node {ctx.node_id!r}: detail is -1 (auto), 0, 8, 16 or 32")
    key = PN.content_key(f, stack, int(p["resolution"]), detail)
    shape = EXTERNALS.get("import-" + key)
    if quick.wanted() == "ready" and shape is not None:
        quick.get_ready(f, layers, int(p["resolution"]), detail, json.loads(stack))
    if shape is None:
        from ..paint.stack import StackError

        cook = PN.paint_field
        if not quick.wanted():
            quick.at_node(ctx.node_id)
        if quick.wanted() == "ready":
            raise quick.NotNeeded
        if quick.wanted():  # for the view alone: coarser, under a name of its own
            cook, key = quick.picture, key + "-quick"
        try:
            st = cook(f, layers, int(p["resolution"]), detail, json.loads(stack))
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
