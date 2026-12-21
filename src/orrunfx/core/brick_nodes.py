# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Views: a field as a brick store, and the views made from it (docs/UNIFIED_FIELD.md "U2"); Field Quad
Remesh: clean quads from that store (docs/FIELD_MODELING.md "F6").

The node samples its field into a ``unified.bricks.BrickStore`` at the asked cell (made once per field and
resolution, as Field to Mesh caches its mesh) and hands on one view of it as geometry: the dual contouring
mesh, surfels (splats as points with N, pscale and Cd), particles filling the inside, or strands growing from
the surface. Level picks a coarser level of detail of the same store (each level halves the cells).
"""

from __future__ import annotations

import json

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


LAYOUTS = ("auto", "regular", "fine")


@node("field_quad_remesh", "Field Quad Remesh", "field", "field", inputs=[FIELD_IN], outputs=[GEO_OUT],
      params={"faces": ParamSpec("Faces", "", 16, 2_000_000, 200, 50_000, 100, 0, integer=True,
                                 help="About this many quads"),
              "resolution": ParamSpec("Resolution", "", 0, 1024, 0, 512, 1, 0, integer=True,
                                      help="Cells along the longest side of the bricks the quads are made from; 0 "
                                           "picks enough for the face count (four cells to an edge)"),
              "layout": ParamSpec("Layout", choices=LAYOUTS,
                                  help="regular: laid out at twice the edge and split once (all quads, three in "
                                       "four vertices regular); fine: laid out at the edge itself, follows "
                                       "grooves and chamfers down to one edge wide; auto: regular unless two "
                                       "creases run closer than two edges"),
              "conformal": ParamSpec("Size follows shape", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                     help="1: quads grow and shrink with the surface (rings round a revolved part "
                                          "keep their count); 0: every quad the same size"),
              "crease_angle": ParamSpec("Crease angle", "°", 5.0, 90.0, 10.0, 60.0, 1.0, 1,
                                        help="Faces meeting at more than this make a sharp edge the quads follow"),
              "uvs": ParamSpec("UVs", toggle=True, help="Unwrap: seams on sharp edges and shape boundaries"),
              "seams": ParamSpec("Seams", text=True, max_len=400_000,
                                 help="Your UV seams: lines on the surface, JSON [[[x, y, z], ...], ...] (the UV "
                                      "bench draws them)")},
      defaults={"faces": 5000, "resolution": 0, "layout": "auto", "conformal": 1.0, "crease_angle": 35.0,
                "uvs": True, "seams": ""},
      summary="Clean quads, about {faces}, from the field ({layout} layout)")  # fmt: skip
def _quad_remesh(ctx, inputs, p):
    """Well-made quads from a field for animation, UVs and hand editing (F6): the quads follow a cross field
    from the field itself (principal curvature, sharp edges), sharp edges become edge loops, vertices sit on the
    exact surface. Points get N and the group ``crease``; primitives get shape / shape_id and chart; vertices
    get uv."""
    from ..unified import quadmesh as QM

    f = _need(ctx, inputs)
    faces = int(round(p["faces"]))
    res = int(round(p["resolution"]))
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    if not np.isfinite(hi - lo).all() or float(np.max(hi - lo)) > MAX_EXTENT:
        raise GraphError(f"node {ctx.node_id!r}: the field is endless (a half space?); intersect it with a box first")
    if res <= 0:  # four cells to an edge, from a rough area (the box's) and the face count
        ext = hi - lo
        area = 2.0 * float(ext[0] * ext[1] + ext[1] * ext[2] + ext[0] * ext[2])
        if not area > 0:
            raise GraphError(f"node {ctx.node_id!r}: the field has no extent to remesh (an empty or flat field?)")
        res = int(np.clip(np.ceil(4 * float(np.max(ext)) / np.sqrt(0.6 * area / max(faces, 1))), 32, 1024))
    st = field_store(f, res, ctx.node_id)
    sub = {"auto": "auto", "regular": True, "fine": False}[p["layout"]]
    seams_text = str(p.get("seams", "") or "")
    try:
        lines = json.loads(seams_text) if seams_text.strip() else []
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: seams are not JSON ({e})") from None
    key = ("quads", ctx.node_id, res, faces, p["layout"], float(p["conformal"]), float(p["crease_angle"]),
           bool(p["uvs"]), seams_text)

    def make():
        from ..unified import uv as UV

        try:
            qm = QM.remesh(st, f, faces=faces, crease_angle=float(p["crease_angle"]), uv=bool(p["uvs"]) and not lines,
                           conformal=float(p["conformal"]), subdivide=sub)
            if lines and p["uvs"]:
                QM.unwrap(qm, crease_angle=float(p["crease_angle"]), extra_seams=UV.seam_edges(qm, lines, 0.75 * qm.edge))
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        return _quad_geometry(f, qm)

    return {"geometry": f.cached(key, make)}


def _quad_geometry(f, qm) -> Geometry:
    polys = qm.polys()
    g = Geometry.from_polys(qm.V, polys)
    if not len(polys):
        return g
    g.set_attrib("point", "N", qm.N.astype(np.float64))
    crease = np.zeros(len(qm.V), bool)
    crease[qm.sharp.ravel()] = True
    g.set_group("point", "crease", crease)
    if qm.shape is not None:
        names = np.array(f.shape_names(), dtype=object)
        g.set_attrib("prim", "shape_id", qm.shape.astype(np.int64)[:, None], type="int")
        g.set_attrib("prim", "shape", names[qm.shape], type="string")
    if qm.uv is not None:
        n = np.array([len(x) for x in polys])
        uv = np.concatenate([qm.uv[i, :k] for i, k in enumerate(n)])
        g.set_attrib("vertex", "uv", uv)
        g.set_attrib("prim", "chart", qm.chart.astype(np.int64)[:, None], type="int")
    return g
