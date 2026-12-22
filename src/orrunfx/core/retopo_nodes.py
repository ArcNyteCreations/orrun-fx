# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Retopo: a hand-drawn quad cage kept on a field's surface (Retopo mode draws it). docs/UV_RETOPO.md."""

from __future__ import annotations

import json

import numpy as np

from ..unified import retopo as RT
from .field_nodes import FIELD_IN, GEO_OUT, _need
from .geometry import Geometry
from .nodegraph import GraphError, node
from .params import ParamSpec


def cage_of(node_id: str, text: str) -> dict:
    try:
        cage = json.loads(text) if text.strip() else RT.empty()
        RT.check(cage)
    except (ValueError, TypeError, AttributeError) as e:
        raise GraphError(f"node {node_id!r}: {e}") from None
    return cage


@node("field_retopo", "Field Retopo", "field", "field", inputs=[FIELD_IN], outputs=[GEO_OUT],
      params={"cage": ParamSpec("Cage", text=True, max_len=8_000_000,
                                help="The drawn quads: JSON {verts: [[x, y, z], ...], faces: [[i, j, k, l], ...]}"),
              "mirror": ParamSpec("Mirror", choices=("none", "x", "y", "z"),
                                  help="Add the mirrored half across this axis' zero plane"),
              "radial": ParamSpec("Radial", "", 1, 64, 1, 16, 1, 0, integer=True,
                                  help="How many times the cage goes round the axis (1: once, no copies)"),
              "radial_axis": ParamSpec("Radial Axis", choices=("x", "y", "z"),
                                       help="The axis through the origin the radial copies turn round")},
      defaults={"cage": "", "mirror": "none", "radial": 1, "radial_axis": "z"},
      summary="Hand-drawn quads on the field[, mirrored in {mirror}]")  # fmt: skip
def _retopo(ctx, inputs, p):
    """Your own quads on the field's surface, for animation-ready exports: draw them in Retopo mode (Quad Draw:
    click four points, Ctrl-drag an edge to extend, relax). Each cook puts the vertices back on the surface, so the
    cage follows changes upstream."""
    f = _need(ctx, inputs)
    cage = cage_of(ctx.node_id, p["cage"])
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    V, F = RT.build(cage, f, p["mirror"], 1e-4 * float(np.max(hi - lo)), int(p["radial"]), p["radial_axis"])
    if not F:
        return {"geometry": Geometry.from_points(V)}
    g = Geometry.from_polys(V, [np.asarray(x, np.int64) for x in F])
    nrm = f.gradient(V)
    g.set_attrib("point", "N", nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None])
    return {"geometry": g}
