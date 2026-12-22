# SPDX-License-Identifier: GPL-3.0-or-later
"""Field NURBS Surface: a sheet, tube, sphere, torus or your own control net as an exact field (the distance is to the
surface itself, not to a mesh of it). docs/CURVES.md."""

from __future__ import annotations

import json


from ..fields import nurbs_surface as NS
from .field_nodes import _CENTER, _ROT, FIELD_OUT, _build, _len, _xf
from .nodegraph import GraphError, node
from .params import ParamSpec

DEFAULTS = {"shape": "sheet", "width": 0.3, "depth": 0.3, "radius": 0.1, "minor": 0.03, "rows": 4, "columns": 4,
            "net": "", "thickness": 0.01}  # fmt: skip


def surface_of(node_id: str, params: dict) -> dict:
    """The node's control net (nurbs_surface.NET), checked."""
    from splatchar.model import nurbs as NB
    from splatchar.model.recipe import RecipeError

    p = {**DEFAULTS, **params}
    try:
        if p["shape"] != "custom":
            return NS.preset(str(p["shape"]), float(p["width"]), float(p["depth"]), float(p["radius"]), float(p["minor"]),
                             int(p["rows"]), int(p["columns"]))  # fmt: skip
        text = str(p["net"]).strip()
        s = json.loads(text) if text else {}
        if not isinstance(s, dict) or not s:
            raise ValueError("a custom surface needs its control net (edit a preset in Curve mode to make one)")
        s = {k: s[k] for k in NS.NET}
        NB.check({**s, "thickness": 1.0})
        return s
    except KeyError as e:
        raise GraphError(f"node {node_id!r}: the control net has no {e}") from None
    except (ValueError, TypeError, RecipeError) as e:
        raise GraphError(f"node {node_id!r}: {e}") from None


@node("field_nurbs_surface", "Field NURBS Surface", "field", "field", inputs=[], outputs=[FIELD_OUT],
      params={"shape": ParamSpec("Shape", choices=NS.SHAPES, help="A preset, or custom: the control points as edited"),
              "width": _len("Width", "Sheet: size along x", 1e-4, (0.01, 2.0)),
              "depth": _len("Depth", "Sheet: size along y; tube: its height", 1e-4, (0.01, 2.0)),
              "radius": _len("Radius", "Tube, sphere: radius; torus: centre to the ring's middle", 1e-4, (0.01, 1.0)),
              "minor": _len("Minor Radius", "Torus: the ring's own radius", 1e-4, (0.001, 0.5)),
              "rows": ParamSpec("Rows", "", 2, 64, 2, 12, 1, 0, integer=True, help="Sheet: control points along x"),
              "columns": ParamSpec("Columns", "", 2, 64, 2, 12, 1, 0, integer=True,
                                   help="Sheet: control points along y"),
              "net": ParamSpec("Control Net", text=True, max_len=2_000_000,
                               help="Custom: JSON {points: [[x, y, z, weight], ...], nu, nv, order_u, order_v, knots_u, "
                                    "knots_v}"),
              "thickness": _len("Thickness", "How thick the surface is; 0 fills a closed one (sphere, torus)", 0.0,
                                (0.0, 0.1)),
              "center": _CENTER, "rotation": _ROT},
      defaults={**DEFAULTS, "center": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0)},
      summary="A NURBS {shape}")  # fmt: skip
def _nurbs(ctx, inputs, p):
    """A NURBS surface as a field: control points pull it, each by its weight. Edit the points in Curve mode (drag,
    W for weight, S for another row). Its distance is exact, so offsets, shells and blends on it stay true. A surface
    that closes on itself can be solid (Thickness 0)."""
    from splatchar.model import nurbs as NB

    s = surface_of(ctx.node_id, p)
    rn = {"kind": "nurbs", **s, "transform": _xf(p)}
    th = float(p["thickness"])
    if th > 0:
        rn["thickness"] = th
    elif NB.closes(s):
        rn["solid"] = True
    else:
        raise GraphError(f"node {ctx.node_id!r}: this surface has open edges, so it needs a Thickness above 0")
    return _build(ctx, rn)
