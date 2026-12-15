# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Views: a field as a brick store, and the views made from it (docs/UNIFIED_FIELD.md "U2").

The node samples its field into a ``unified.bricks.BrickStore`` at the asked cell (made once per field and
resolution, as Field to Mesh caches its mesh) and hands on one view of it as geometry: the dual contouring
mesh, surfels (splats as points with N, pscale and Cd), particles filling the inside, or strands growing from
the surface. Level picks a coarser level of detail of the same store (each level halves the cells).
"""

from __future__ import annotations

import numpy as np

from ..fields.model import FieldError
from .field_nodes import FIELD_IN, GEO_OUT, MAX_EXTENT, _need
from .geometry import Geometry
from .nodegraph import GraphError, node
from .params import ParamSpec

VIEWS = ("mesh", "splats", "points", "strands")


def field_store(f, resolution: int, who: str = "field"):
    """The brick store of field ``f`` at ``resolution`` cells along its longest side (made once per field)."""
    from ..unified.bricks import BrickStore

    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    ext = float(np.max(hi - lo))
    if not np.isfinite(ext) or ext > MAX_EXTENT:
        raise GraphError(f"node {who!r}: the field is endless (a half space?); intersect it with a box first")
    if ext <= 0:
        raise GraphError(f"node {who!r}: the field is empty (no size to make bricks over)")
    cell = ext / int(resolution)
    try:
        return f.cached(("bricks", int(resolution)),  # one store per field and resolution, shared by views
                        lambda: BrickStore.from_field(f, cell, name=who))
    except (FieldError, ValueError) as e:
        raise GraphError(f"node {who!r}: {e}") from None


@node("field_views", "Field Views", "field", "field", inputs=[FIELD_IN], outputs=[GEO_OUT],
      params={"view": ParamSpec("View", choices=VIEWS,
                                help="mesh: quads from the bricks; splats: one disc per surface cell (points with "
                                     "N, pscale, Cd); points: particles filling the inside; strands: fibres "
                                     "growing out of the surface"),
              "resolution": ParamSpec("Resolution", "", 8, 1024, 16, 512, 1, 0, integer=True,
                                      help="Cells along the longest side of the field's bricks"),
              "level": ParamSpec("Level", "", 0, 8, 0, 4, 1, 0, integer=True,
                                 help="Level of detail for mesh, splats and strands: 0 is the finest, each level "
                                      "halves the cells (points follow Count)"),
              "faces": ParamSpec("Faces", choices=("triangles", "quads"),
                                 help="Mesh view: triangles or the quads themselves"),
              "count": ParamSpec("Count", "", 1, 50_000_000, 100, 2_000_000, 1000, 0, integer=True,
                                 help="Points view: about this many particles; strands view: this many fibres"),
              "length": ParamSpec("Length", "m", 1e-4, 10.0, 0.001, 0.5, 0.001, 3,
                                  help="Strands view: fibre length"),
              "droop": ParamSpec("Droop", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                 help="Strands view: 0 straight out, 1 the tips hang down"),
              "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True,
                                help="Random seed for points and strands")},
      defaults={"view": "mesh", "resolution": 128, "level": 0, "faces": "triangles", "count": 100_000,
                "length": 0.02, "droop": 0.0, "seed": 0},
      summary="Shows the field's bricks at {resolution} cells as {view}")  # fmt: skip
def _views(ctx, inputs, p):
    """Turns a field into a brick store (U1) and hands on one of its views (U2). Mesh: points get N, faces get
    brick (the key of the brick that made them). Splats: points with N, pscale (one sigma) and Cd. Points:
    particles with pscale and id. Strands: curves as the hair nodes take them."""
    from ..unified import views as V

    f = _need(ctx, inputs)
    st = field_store(f, int(round(p["resolution"])), ctx.node_id)
    lv = int(round(p["level"]))
    kind = p["view"]
    key = (int(round(p["resolution"])), kind, lv if kind != "points" else 0, p["faces"],
           int(p["count"]), float(p["length"]), float(p["droop"]), int(p["seed"]))
    try:  # one view kept per node: changing a parameter replaces it instead of piling up every combination
        slot = f.cached(("view", ctx.node_id), dict)
        if slot.get("key") != key:
            slot.clear()
            slot.update(key=key, geometry=_make(V, st, kind, lv, p))
        return {"geometry": slot["geometry"]}
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


def _make(V, st, kind: str, lv: int, p) -> Geometry:
    if kind == "mesh":
        m = V.quads(st, lv)
        prims = m.Q if p["faces"] == "quads" else m.triangles()
        g = Geometry.from_polys(m.V, prims)
        if len(m.V):
            g.set_attrib("point", "N", m.N.astype(np.float64))
        if len(prims):
            b = m.brick if p["faces"] == "quads" else np.repeat(m.brick, 2)
            g.set_attrib("prim", "brick", b[:, None], type="int")
        return g
    if kind == "splats":
        s = V.splats(st, lv)
        g = Geometry.from_points(s.P)
        g.set_attrib("point", "N", s.N.astype(np.float64))
        g.set_attrib("point", "pscale", s.radius.astype(np.float64)[:, None])
        g.set_attrib("point", "Cd", s.colour.astype(np.float64))
        return g
    if kind == "points":
        return V.particles(st, count=int(p["count"]), seed=int(p["seed"])).geometry()
    if kind == "strands":
        return V.strands(st, int(p["count"]), float(p["length"]), level=lv, droop=float(p["droop"]),
                         seed=int(p["seed"])).to_geometry()
    raise ValueError(f"unknown view {kind!r}")
