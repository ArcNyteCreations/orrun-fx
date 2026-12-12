# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair graph nodes: Hair Roots (follicles on a skin) and Groom Fibres (grow them through a groom field).

A groom is a small graph: skin -> Hair Roots -> Groom Fibres, with comb strokes and partings drawn as
curves wired into Groom Fibres. Every number is a parameter, so a groom is repeatable, keyable and
driveable by an agent; the app's brushes (phase H3) write the same strokes.
"""

from __future__ import annotations

import numpy as np

from ..core.geometry import Geometry
from ..core.nodegraph import GraphError, Socket, node
from ..core.params import ParamSpec
from .field import GroomField, MeshSurface, Stroke
from .grow import Roots, grow, scatter_roots
from .kinds import KINDS

MAX_ROOTS = 2_000_000  # stored fibres; film-density fur is made at render time (phase H8)
MAX_POINTS = 40_000_000

_DIR = {"unit": "", "min": -1.0, "max": 1.0, "soft_min": -1.0, "soft_max": 1.0, "step": 0.05, "vector": True}


def _need(inputs, ctx, name) -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return g


def _skin(ctx, g: Geometry):
    tris, _ = g.triangles()
    if not len(tris):
        raise GraphError(f"node {ctx.node_id!r}: the skin has no closed faces to grow from")
    return tris


@node("hair_roots", "Hair Roots", "hair", "hair", inputs=[Socket("skin", "geometry")],
      outputs=[Socket("roots", "geometry")],
      params={"count": ParamSpec("Count", "", 0, MAX_ROOTS, 0, 200_000, 1, 0, integer=True,
                                 help="Follicles to place (a human scalp has about 100,000)"),
              "density": ParamSpec("Density map", text=True, max_len=64,
                                   help="Point attribute on the skin (0..1) that thins fibres out; empty for even"),
              "length": ParamSpec("Length map", text=True, max_len=64,
                                  help="Point attribute on the skin that scales fibre length; empty for none"),
              "group": ParamSpec("Prim group", text=True, max_len=512,
                                 help="Only grow on these faces (a scalp, a mane line); empty for all"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                                help="Same seed, same follicles, on every machine")},
      defaults={"count": 20_000, "density": "", "length": "", "group": "", "seed": 0})
def _hair_roots(ctx, inputs, p):
    """Follicles spread over the skin by area (and a density map). Each point records its skin triangle
    (root_tri), where in it (root_uvw), the skin normal (N), a stable id and a length scale."""
    g = _need(inputs, ctx, "skin")
    tris, owner = g.triangles()
    if len(tris):
        tris = tris[g.select("prim", p["group"])[owner]]
    if not len(tris):
        if p["count"]:
            raise GraphError(f"node {ctx.node_id!r}: the skin has no closed faces to grow from")
        return {"roots": Geometry()}
    maps = {}
    for key in ("density", "length"):
        name = p[key]
        if name:
            a = g.attribs["point"].get(name)
            if a is None or a.dtype == object or a.ndim != 1:
                raise GraphError(f"node {ctx.node_id!r}: the skin has no number point attribute {name!r}")
            maps[key] = a
    r = scatter_roots(g.P, tris, int(p["count"]), seed=int(p["seed"]), density=maps.get("density"),
                      length=maps.get("length"))
    out = Geometry.from_points(r.positions)
    out.set_attrib("point", "N", r.normals)
    out.set_attrib("point", "root_tri", r.tri, type="int")
    out.set_attrib("point", "root_uvw", r.uvw)
    out.set_attrib("point", "id", r.ids, type="int")
    out.set_attrib("point", "length_scale", r.scale)
    return {"roots": out}


def _strokes(ctx, g: Geometry | None) -> list[Stroke]:
    if g is None:
        return []
    out = []
    pr = g.attribs["prim"]
    for i in range(g.count("prim")):
        if g.prim_closed[i]:
            continue
        pts = g.P[g.vertex_point[g.prim_start[i]:g.prim_start[i + 1]]]
        if len(pts) < 2:
            continue
        what = str(pr["stroke"][i]) if "stroke" in pr else "comb"
        if what not in ("comb", "part"):
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} is {what!r}; strokes are 'comb' or 'part'")
        radius = float(pr["radius"][i]) if "radius" in pr else 0.03
        strength = float(pr["strength"][i]) if "strength" in pr else 1.0
        out.append(Stroke(pts, max(radius, 1e-4), float(np.clip(strength, 0.0, 1.0)), parting=what == "part"))
    return out


@node("groom_fibres", "Groom Fibres", "hair", "hair",
      inputs=[Socket("roots", "geometry"), Socket("skin", "geometry"), Socket("strokes", "geometry")],
      outputs=[Socket("fibres", "geometry")],
      params={"kind": ParamSpec("Kind", choices=tuple(KINDS),
                                help="What grows: hair, fur, mane, whisker, feather, quill, spine, scale or tendril; "
                                     "sets its size, stiffness and shape"),
              "length": ParamSpec("Length", "m", 0.0, 10.0, 0.0, 1.0, 0.005,
                                  help="0 uses the kind's usual length"),
              "length_jitter": ParamSpec("Length variation", "", 0.0, 1.0, 0.0, 0.5, 0.01,
                                         help="Fibres vary by up to this fraction of the length"),
              "segments": ParamSpec("Segments", "", 0, 200, 0, 48, 1, 0, integer=True,
                                    help="Points per fibre minus one; 0 uses the kind's usual count"),
              "lift": ParamSpec("Lift", "deg", -1.0, 90.0, -1.0, 90.0, 1.0,
                                help="How steeply fibres leave the skin; -1 uses the kind's usual lift"),
              "volume": ParamSpec("Volume", "m", -1.0, 1.0, -1.0, 0.1, 0.001,
                                  help="How far fibres stand off the skin once they lie down; -1 uses the kind's"),
              "flow": ParamSpec("Flow", **_DIR, help="The way fibres fall where no stroke says otherwise"),
              "flow2": ParamSpec("Crown flow", **_DIR,
                                 help="Used where the flow points straight into the skin (a crown or whorl)"),
              "gravity": ParamSpec("Hang", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                   help="How much long fibres hang once they pass the body"),
              "clump_size": ParamSpec("Clump size", "fibres", 0, 100_000, 0, 200, 1, 0, integer=True,
                                      help="Fibres per clump; 0 for no clumps"),
              "clump": ParamSpec("Clumping", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                 help="How tightly clumped fibres gather toward the tip"),
              "curl_radius": ParamSpec("Curl radius", "m", 0.0, 0.5, 0.0, 0.02, 0.0005),
              "curl_turns": ParamSpec("Curl turns", "", 0.0, 200.0, 0.0, 20.0, 0.1, help="Turns along a fibre"),
              "frizz": ParamSpec("Frizz", "m", 0.0, 0.1, 0.0, 0.01, 0.0002, help="Random wiggle toward the tip"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True)},
      defaults={"kind": "hair", "length": 0.0, "length_jitter": 0.1, "segments": 0, "lift": -1.0, "volume": -1.0,
                "flow": (0.0, 0.0, -1.0), "flow2": (0.0, 1.0, 0.0), "gravity": 1.0, "clump_size": 0, "clump": 0.0,
                "curl_radius": 0.0, "curl_turns": 0.0, "frizz": 0.0, "seed": 0})
def _groom_fibres(ctx, inputs, p):
    """Grow a fibre from every root by following the groom field (flow, comb strokes, partings, lift),
    keeping it outside the skin, then clump, curl and frizz it. Wire curves into "strokes" to comb
    (prim attribute stroke = comb, the default) or part (stroke = part); prim attributes radius (m) and
    strength (0..1) set their reach."""
    roots_g = _need(inputs, ctx, "roots")
    skin = _need(inputs, ctx, "skin")
    k = KINDS[p["kind"]]
    n = roots_g.count("point")
    nseg = int(p["segments"]) or k.segments
    if n * (nseg + 1) > MAX_POINTS:
        raise GraphError(f"node {ctx.node_id!r}: {n} fibres x {nseg + 1} points is over {MAX_POINTS:,} points; "
                         "use fewer roots or segments (film-density fur is made at render time)")
    tris = _skin(ctx, skin)
    pa = roots_g.attribs["point"]
    if n == 0:
        return {"fibres": Geometry()}
    nrm = pa["N"] if "N" in pa and pa["N"].ndim == 2 else MeshSurface(skin.P, tris).query(roots_g.P)[1]
    roots = Roots(
        positions=roots_g.P.copy(), normals=nrm,
        tri=pa["root_tri"].reshape(-1, 3) if "root_tri" in pa else np.full((n, 3), -1, np.int64),
        uvw=pa["root_uvw"] if "root_uvw" in pa else np.zeros((n, 3)),
        ids=pa["id"] if "id" in pa else np.arange(n, dtype=np.int64),
        scale=pa["length_scale"] if "length_scale" in pa else np.ones(n),
    )
    field = GroomField(MeshSurface(skin.P, tris), flow=tuple(p["flow"]), flow2=tuple(p["flow2"]),
                       gravity=float(p["gravity"]), strokes=_strokes(ctx, inputs.get("strokes")))
    if np.linalg.norm(p["flow"]) == 0 or np.linalg.norm(p["flow2"]) == 0:
        raise GraphError(f"node {ctx.node_id!r}: flow and crown flow cannot be (0, 0, 0)")
    st = grow(roots, field, k, length=float(p["length"]), segments=nseg, length_jitter=float(p["length_jitter"]),
              lift=None if p["lift"] < 0 else float(p["lift"]), volume=None if p["volume"] < 0 else float(p["volume"]),
              clump_size=int(p["clump_size"]), clump=float(p["clump"]), curl_radius=float(p["curl_radius"]),
              curl_turns=float(p["curl_turns"]), frizz=float(p["frizz"]), seed=int(p["seed"]))
    return {"fibres": st.to_geometry()}
