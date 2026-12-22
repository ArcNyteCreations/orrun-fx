# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair graph nodes: Hair Roots (follicles on a skin) and Groom Fibres (grow them through a groom field).

A groom is a small graph: skin -> Hair Roots -> Groom Fibres, with comb strokes and partings drawn as
curves wired into Groom Fibres. Every number is a parameter, so a groom is repeatable, keyable and
driveable by an agent; the app's brushes (phase H3) write the same strokes.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from ..core.geometry import Geometry
from ..core.nodegraph import NODE_VERSIONS, OBJ_OUT, GraphError, Socket, node
from ..core.params import ParamSpec
from .field import GroomField, MeshSurface, Stroke
from .grow import Roots, finish, grow_paths, scatter_roots
from .kinds import KINDS
from .pigment import preview_colour
from .strands import Strands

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
                                help="Same seed, same follicles, on every machine"),
              "even": ParamSpec("Even spacing", toggle=True,
                                help="Space follicles evenly instead of at random: scales in rows, feather tracts")},
      defaults={"count": 20_000, "density": "", "length": "", "group": "", "seed": 0, "even": False},
      summary="{count} hair roots on the skin")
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
                      length=maps.get("length"), even=bool(p["even"]))
    out = Geometry.from_points(r.positions)
    out.set_attrib("point", "N", r.normals)
    out.set_attrib("point", "root_tri", r.tri, type="int")
    out.set_attrib("point", "root_uvw", r.uvw)
    out.set_attrib("point", "id", r.ids, type="int")
    out.set_attrib("point", "length_scale", r.scale)
    return {"roots": out}


BRUSHES = ("comb", "part", "length", "density", "puff", "clump", "smooth")
BRUSH_HELP = ("comb: fibres near the stroke point along it; part: they point away from it; length: longer "
              "(strength above 0) or shorter (below 0); density: thins fibres out; puff: lifts them off the skin; "
              "clump: gathers them into locks (below 0 loosens); smooth: evens out the shapes of neighbouring fibres "
              "(Shift while stroking; it applies after growth, so it also softens later comb and part strokes)")
MAX_STROKES = 2000
MAX_STROKE_POINTS = 4000


def _strokes(ctx, g: Geometry | None) -> list[Stroke]:
    """Every stroke on the wire (comb and part bend the field; the rest change roots, see _root_brushes)."""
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
        if what not in BRUSHES:
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} is {what!r}; strokes are {', '.join(BRUSHES)}")
        radius = float(pr["radius"][i]) if "radius" in pr else 0.03
        strength = float(pr["strength"][i]) if "strength" in pr else 1.0
        out.append(Stroke(pts, max(radius, 1e-4), float(np.clip(strength, -1.0, 1.0)), parting=what == "part",
                          brush=what))
    return out


def _root_brushes(strokes: list[Stroke], roots: Roots, kind_lift: float, kind_volume: float, seed: int,
                  clump: float = 0.0):
    """Length, density, puff and clump strokes as per-root values: (keep mask, length scale, lift or None,
    volume or None, clump or None)."""
    from .field import _closest_on_polylines, wendland
    from .grow import hash01

    n = len(roots)
    keep = np.ones(n, dtype=bool)
    scale = np.ones(n)
    lift = np.full(n, float(kind_lift))
    volume = np.full(n, float(kind_volume))
    puffed = False
    clumps = np.full(n, float(clump))
    clumped = False
    for s in strokes:
        if s.brush not in ("length", "density", "puff", "clump"):
            continue
        pts = np.asarray(s.points, np.float64)
        puffed |= s.brush == "puff"
        clumped |= s.brush == "clump"
        sel = s.near(roots.positions)  # only roots within reach
        if not len(sel):
            continue
        d, _, _ = _closest_on_polylines(roots.positions[sel], pts[:-1], pts[1:])
        w = wendland(d / s.radius) * s.strength
        if s.brush == "length":
            scale[sel] *= np.maximum(1.0 + w, 0.05)
        elif s.brush == "density":
            keep[sel] &= hash01(roots.ids[sel], seed * 7 + 11) >= np.clip(w, 0.0, 1.0)
        elif s.brush == "clump":
            clumps[sel] = np.clip(clumps[sel] + w, 0.0, 1.0)
        else:
            lift[sel] = np.clip(lift[sel] + 50.0 * w, 0.0, 85.0)
            volume[sel] = np.maximum(volume[sel] * (1.0 + 2.0 * w), 0.0) + 0.01 * np.clip(w, 0.0, None)
    return keep, scale, (lift if puffed else None), (volume if puffed else None), (clumps if clumped else None)


@node("groom_strokes", "Groom Strokes", "hair", "hair", outputs=[Socket("strokes", "geometry")],
      params={"brush": ParamSpec("Brush", choices=BRUSHES, help="What the next stroke drawn in the viewport does: "
                                 + BRUSH_HELP),
              "radius": ParamSpec("Radius", "m", 0.001, 1.0, 0.002, 0.2, 0.001, help="How far the next stroke reaches"),
              "strength": ParamSpec("Strength", "", -1.0, 1.0, -1.0, 1.0, 0.05,
                                    help="How strongly the next stroke acts (below 0 shortens with Length)"),
              "strokes": ParamSpec("Strokes", text=True, max_len=4_000_000,
                                   help="The strokes drawn so far (JSON; the Groom brush in the viewport adds to it)")},
      defaults={"brush": "comb", "radius": 0.03, "strength": 1.0, "strokes": "[]"},
      summary="Groom strokes with the {brush} brush")
def _groom_strokes(ctx, inputs, p):
    """Comb, part, length, density and puff strokes drawn with the Groom brush in the viewport (or sent by
    an agent with groom_stroke), as curves for Groom Fibres' strokes input. Each keeps its own brush,
    radius and strength, so the groom stays editable and moves to any body of the same shape."""
    import json

    try:
        data = json.loads(p["strokes"] or "[]")
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: strokes are not valid JSON ({e})") from None
    if not isinstance(data, list):
        raise GraphError(f"node {ctx.node_id!r}: strokes must be a list")
    polys, pts, kinds, radii, strengths = [], [], [], [], []
    n = 0
    for i, st in enumerate(data):
        try:
            P_ = np.asarray(st["points"], np.float64).reshape(-1, 3)
            kinds.append(str(st.get("brush", "comb")))
            radii.append(float(st.get("radius", 0.03)))
            strengths.append(float(st.get("strength", 1.0)))
        except (KeyError, TypeError, ValueError):
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} needs points [[x, y, z], ...] and optional "
                             "brush, radius and strength") from None
        if kinds[-1] not in BRUSHES:
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} brush {kinds[-1]!r} is not one of {', '.join(BRUSHES)}")
        if not np.isfinite(P_).all():
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} has a point that is not a number")
        pts.append(P_)
        polys.append(np.arange(n, n + len(P_)))
        n += len(P_)
    g = Geometry.from_polys(np.concatenate(pts) if pts else np.zeros((0, 3)), polys, closed=False)
    if polys:
        g.set_attrib("prim", "stroke", kinds, type="string")
        g.set_attrib("prim", "radius", np.asarray(radii))
        g.set_attrib("prim", "strength", np.asarray(strengths))
    return {"strokes": g}


_GROW_CACHE: dict = {}  # node id -> (key, stroke signatures, paths): a brush stroke regrows only what it reaches
_PATH_PARAMS = ("kind", "segments", "length", "length_jitter", "lift", "volume", "flow", "flow2", "gravity", "seed")


def _stroke_sig(s: Stroke) -> tuple:
    return (s.brush, round(float(s.radius), 9), round(float(s.strength), 9),
            np.ascontiguousarray(s.points, np.float64).tobytes())


def _paths(ctx, p, roots_g, skin, roots, field, k, nseg, lift, volume, strokes, root_lift, root_volume):
    """Grown paths for every root (dropped ones too). When only strokes changed since the last cook, only the
    fibres within reach of the added or removed strokes are regrown: a brush stroke stays interactive."""
    from collections import Counter

    from .field import _closest_on_polylines

    key = (_fingerprint(roots_g, attribs=True), _fingerprint(skin, attribs=False), roots_g.count("point"),
           repr([p[n] for n in _PATH_PARAMS]))
    sigs = [_stroke_sig(s) for s in strokes]
    args = {"length": float(p["length"]), "segments": nseg, "length_jitter": float(p["length_jitter"]), "lift": lift,
            "volume": volume, "seed": int(p["seed"]), "root_lift": root_lift, "root_volume": root_volume}
    old = _GROW_CACHE.get(ctx.node_id)
    if old is None or old[0] != key:
        P = grow_paths(roots, field, k, **args)
        N = _skin_normals(field, P)
    else:
        new_c, old_c = Counter(sigs), Counter(old[1])
        changed = (new_c - old_c) + (old_c - new_c)
        by_sig = {sg: s for sg, s in zip(sigs, strokes, strict=True)}
        dirty = np.zeros(len(roots), dtype=bool)
        L = float(p["length"]) if p["length"] > 0 else k.length
        longest = max(float(roots.scale.max(initial=1.0)), old[3])  # before or after the stroke
        reach_fibre = L * longest * (1.0 + float(p["length_jitter"])) * 1.05
        base = old[2]
        step = reach_fibre / max(nseg, 1)
        for sg in changed:
            s = by_sig.get(sg) or _sig_stroke(sg)
            if s.brush in ("density", "clump", "smooth"):
                continue  # thinning drops roots; clumps and smoothing act after growth: no path changes
            pts = np.asarray(s.points, np.float64)
            d, _, _ = _closest_on_polylines(roots.positions, pts[:-1], pts[1:])
            if s.brush not in ("comb", "part"):  # length, puff: the roots under the brush
                dirty |= d < 1.15 * s.radius
                continue
            # the field changed only within the stroke's reach, so a fibre whose path never came near it
            # (allowing for the half-step midpoints) grows exactly as before
            cand = np.flatnonzero((d < 1.15 * s.radius + reach_fibre) & ~dirty)
            if len(cand):
                pad = Stroke(pts, 1.15 * s.radius + step, brush=s.brush)
                hit = pad.near(base[cand].reshape(-1, 3))
                dirty[cand[np.unique(hit // base.shape[1])]] = True
        P = grow_paths(roots, field, k, only=dirty, base=base, **args)
        N = old[4].copy()
        if dirty.any():
            N[dirty] = _skin_normals(field, P[dirty])
    if 2 * P.nbytes <= 1 << 30:
        _GROW_CACHE[ctx.node_id] = (key, sigs, P, float(roots.scale.max(initial=1.0)), N)
    else:
        _GROW_CACHE.pop(ctx.node_id, None)
    return P, N


def _skin_normals(field, P: np.ndarray) -> np.ndarray:
    """The skin normal under every path point (on the GPU when fibres grow there)."""
    from .grow_gpu import push_points, wanted

    device = wanted(field.surface)
    if device is not None:
        return push_points(field.surface, P.reshape(-1, 3), -np.inf)[1].reshape(P.shape)
    return field.surface.query(P.reshape(-1, 3))[1].reshape(P.shape)


_SURFACES: dict = {}  # skin fingerprint -> MeshSurface (a few kept: rebuilding one each brush stroke is slow)


def _surface(skin: Geometry, tris: np.ndarray) -> MeshSurface:
    import hashlib

    key = _fingerprint(skin) + hashlib.sha1(np.ascontiguousarray(tris, np.int64).tobytes()).hexdigest()
    if key not in _SURFACES:
        while len(_SURFACES) >= 4:
            _SURFACES.pop(next(iter(_SURFACES)))
        _SURFACES[key] = MeshSurface(skin.P, tris)
    return _SURFACES[key]


def _sig_stroke(sg: tuple) -> Stroke:
    brush, radius, strength, raw = sg
    return Stroke(np.frombuffer(raw, np.float64).reshape(-1, 3), radius, strength, parting=brush == "part",
                  brush=brush)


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
              "melanin": ParamSpec("Melanin", "", 0.0, 1.0, 0.0, 1.0, 0.01,
                                   help="Pigment amount: 0 white, 0.2 blond, 0.5 brown, 0.9 black (as Principled Hair)"),
              "redness": ParamSpec("Melanin redness", "", 0.0, 1.0, 0.0, 1.0, 0.01,
                                   help="Share of red pigment (pheomelanin): 0 ash, 1 ginger"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True)},
      defaults={"kind": "hair", "length": 0.0, "length_jitter": 0.1, "segments": 0, "lift": -1.0, "volume": -1.0,
                "flow": (0.0, 0.0, -1.0), "flow2": (0.0, 1.0, 0.0), "gravity": 1.0, "clump_size": 0, "clump": 0.0,
                "curl_radius": 0.0, "curl_turns": 0.0, "frizz": 0.0, "melanin": 0.5, "redness": 0.2, "seed": 0},
      summary="Grows {kind} fibres from the roots[, {length} long]")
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
    surface = _surface(skin, tris)
    nrm = pa["N"] if "N" in pa and pa["N"].ndim == 2 else surface.query(roots_g.P)[1]
    roots = Roots(
        positions=roots_g.P.copy(), normals=nrm,
        tri=pa["root_tri"].reshape(-1, 3) if "root_tri" in pa else np.full((n, 3), -1, np.int64),
        uvw=pa["root_uvw"] if "root_uvw" in pa else np.zeros((n, 3)),
        ids=pa["id"] if "id" in pa else np.arange(n, dtype=np.int64),
        scale=pa["length_scale"] if "length_scale" in pa else np.ones(n),
    )
    if np.linalg.norm(p["flow"]) == 0 or np.linalg.norm(p["flow2"]) == 0:
        raise GraphError(f"node {ctx.node_id!r}: flow and crown flow cannot be (0, 0, 0)")
    strokes = _strokes(ctx, inputs.get("strokes"))
    field = GroomField(surface, flow=tuple(p["flow"]), flow2=tuple(p["flow2"]),
                       gravity=float(p["gravity"]), strokes=[s for s in strokes if s.brush in ("comb", "part")])
    lift = k.lift if p["lift"] < 0 else float(p["lift"])
    volume = k.volume if p["volume"] < 0 else float(p["volume"])
    keep, scale, root_lift, root_volume, root_clump = _root_brushes(strokes, roots, lift, volume, int(p["seed"]),
                                                                    float(p["clump"]))
    roots.scale = roots.scale * scale
    P, N = _paths(ctx, p, roots_g, skin, roots, field, k, nseg, lift, volume, strokes, root_lift, root_volume)
    if not keep.all():
        roots = Roots(roots.positions[keep], roots.normals[keep], roots.tri[keep], roots.uvw[keep], roots.ids[keep],
                      roots.scale[keep])
        P, N = P[keep], N[keep]
        root_clump = None if root_clump is None else root_clump[keep]
    if any(s.brush == "smooth" for s in strokes):  # after growth and thinning: even out the shapes under the brush
        from .grow import SKIN_GAP
        from .smooth import smooth_paths

        gap = SKIN_GAP + k.radius_at(np.linspace(0.0, 1.0, nseg + 1))[1:]
        P, touched = smooth_paths(P, roots.positions, roots.normals, strokes, surface, gap)
        if touched.any():
            N = N.copy()
            N[touched] = _skin_normals(field, P[touched])
    clump_size = int(p["clump_size"])
    if root_clump is not None and clump_size <= 1:
        clump_size = 12  # a clump brush on a groom without clumps: locks of about a dozen fibres
    st = finish(P, roots, field, k, clump_size=clump_size,
                clump=float(p["clump"]) if root_clump is None else root_clump,
                curl_radius=float(p["curl_radius"]), curl_turns=float(p["curl_turns"]), frizz=float(p["frizz"]),
                seed=int(p["seed"]), skin_n=N)
    S = len(st)
    st.prim_extra["melanin"] = np.full(S, float(p["melanin"]))
    st.prim_extra["melanin_redness"] = np.full(S, float(p["redness"]))
    if S:
        u = np.tile(np.linspace(0.0, 1.0, nseg + 1), S)
        st.point_extra["Cd"] = preview_colour(float(p["melanin"]), float(p["redness"]), u)
    return {"fibres": st.to_geometry()}


# -- fur at film density (H8) ------------------------------------------------------------------------------
_FUR_CACHE: OrderedDict = OrderedDict()  # node id -> (binding key, FurMaker): bound once, fur made every cook
FUR_KEEP = 4  # Fur nodes whose binding stays in memory (one is up to 50M x 76 B)
MAX_FUR = 50_000_000


def _check_follicles(ctx, st: Strands, skin: Geometry) -> None:
    if np.any(st.root_tri < 0) or int(st.root_tri.max()) >= len(skin.P):
        raise GraphError(f"node {ctx.node_id!r}: the fibres were not grown on this skin (wire the skin the "
                         "Hair Roots node used)")


def fur_key(skin: Geometry, tris: np.ndarray, st: Strands, p: dict) -> str:
    """What a fur binding depends on: skin topology, the guides' follicles and the node's spread settings
    (never the pose, so posed skin and moving guides reuse it)."""
    import hashlib

    h = hashlib.sha1()
    for a in (tris, st.root_tri, st.root_uvw, np.asarray([len(skin.P)])):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr((int(p["count"]), int(p["seed"]), float(p["length_jitter"]), p["density"])).encode())
    return h.hexdigest()


def fur_maker(node_id: str, skin: Geometry, tris: np.ndarray, st: Strands, p: dict):
    """The node's FurMaker, binding the fur the first time (or when skin, guides or spread settings change)."""
    from .fur import FurMaker, FurParams, bind_fur

    key = fur_key(skin, tris, st, p)
    got = _FUR_CACHE.get(node_id)
    if got is None or got[0] != key:
        dens = None
        if p["density"]:
            if p["density"] not in skin.attribs["point"]:
                raise GraphError(f"node {node_id!r}: the skin has no point attribute {p['density']!r}")
            dens = np.clip(np.asarray(skin.attribs["point"][p["density"]], np.float64).reshape(len(skin.P), -1)[:, 0],
                           0.0, 1.0)
        b = bind_fur(skin.P, tris, st, count=int(p["count"]), seed=int(p["seed"]), density=dens,
                     length_jitter=float(p["length_jitter"]))
        got = (key, FurMaker(b, tris))
        _FUR_CACHE[node_id] = got
    _FUR_CACHE.move_to_end(node_id)
    while len(_FUR_CACHE) > FUR_KEEP:
        _FUR_CACHE.popitem(last=False)
    maker = got[1]
    maker.params = FurParams(clump=float(p["clump"]), frizz=float(p["frizz"]) * 1e-3)
    return maker


@node("hair_fur", "Fur", "hair", "hair", inputs=[Socket("guides", "geometry"), Socket("skin", "geometry")],
      outputs=[Socket("fibres", "geometry")],
      params={"count": ParamSpec("Fibres", "", 0, MAX_FUR, 0, 2_000_000, 1000, 0, integer=True,
                                 help="Render fibres in the coat (a dog has a few million). They are made from the "
                                      "guides each frame, never stored"),
              "shown": ParamSpec("Shown fibres", "", 0, 2_000_000, 0, 500_000, 1000, 0, integer=True,
                                 help="How many of them travel down the wire to the viewport (an even, random "
                                      "pick that widens to cover the same skin); renders and exports make them all"),
              "clump": ParamSpec("Clump", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                                 help="How far fibres gather toward their nearest guide at the tip"),
              "frizz": ParamSpec("Frizz", "mm", 0.0, 50.0, 0.0, 5.0, 0.05, 2, help="Wiggle at the tip"),
              "length_jitter": ParamSpec("Length jitter", "", 0.0, 0.9, 0.0, 0.5, 0.01, 2,
                                         help="Each fibre's length varies by up to this share"),
              "density": ParamSpec("Density map", text=True, max_len=64,
                                   help="Point attribute on the skin (0..1) that thins the coat; empty for even"),
              "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True)},
      defaults={"count": 500_000, "shown": 50_000, "clump": 0.3, "frizz": 0.0, "length_jitter": 0.1, "density": "",
                "seed": 0},
      summary="{count} fur fibres, {shown} of them shown")
def _hair_fur(ctx, inputs, p):
    """Film-density fur from guides: every render fibre blends its nearest guides (turned to its own spot on
    the skin), gathers toward the nearest one and keeps off the skin. Wire the groom or the Fibre Solver
    into "guides" and the skin they grew on (posed or not) into "skin": the fur follows both every frame.
    Fibres carry the guides' pigment."""
    gd = _need(inputs, ctx, "guides")
    skin = _need(inputs, ctx, "skin")
    st = Strands.from_geometry(gd)
    if not len(st) or int(p["count"]) == 0:
        return {"fibres": Geometry()}
    if st.uniform() is None:
        raise GraphError(f"node {ctx.node_id!r}: every guide needs the same number of points")
    _check_follicles(ctx, st, skin)
    tris = _skin(ctx, skin)
    maker = fur_maker(ctx.node_id, skin, tris, st, p)
    fr = maker.make(skin.P, st.grid(), shown=int(p["shown"]))
    return {"fibres": fr.to_strands(maker.b, st).to_geometry()}


# -- simulation ------------------------------------------------------------------------------------------
_SIM_CACHE: dict = {}  # node id -> _SimState (one live simulation per node)
SIM_CACHE_BYTES = 512 * 1024 * 1024  # frames kept per node for scrubbing back


class _SimState:
    def __init__(self, key, solver, body_rest, start):
        self.key, self.solver, self.body_rest, self.start = key, solver, body_rest, start
        self.frame = start
        self.frames: dict[int, np.ndarray] = {start: solver.x.numpy().copy()}
        self.normals: dict[int, np.ndarray] = {}  # hair_sim v2: carried ribbon normals per kept frame
        self.act: dict[int, tuple] = {}  # hair_sim v2: (raise, curl, direction) each frame was simulated with
        self.act_now: tuple = (0.0, 0.0, 0.0)
        self.skin_n: np.ndarray | None = None

    def keep(self, f: int) -> None:
        a = self.solver.x.numpy().copy()
        if (len(self.frames) + 1) * a.nbytes <= SIM_CACHE_BYTES:
            self.frames[f] = a


def _fingerprint(g: Geometry | None, attribs: bool = False) -> str:
    import hashlib

    if g is None:
        return "-"
    h = hashlib.sha1(np.ascontiguousarray(g.P, np.float64).tobytes())
    h.update(np.ascontiguousarray(g.prim_start).tobytes())
    h.update(np.ascontiguousarray(g.vertex_point).tobytes())
    if attribs:
        for name, a in sorted(g.attribs["point"].items()):
            if a.dtype != object:
                h.update(name.encode())
                h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _rigid_fit(rest: np.ndarray, now: np.ndarray):
    """Rotation (x, y, z, w) and translation that best carry ``rest`` points onto ``now`` (Kabsch)."""
    from scipy.spatial.transform import Rotation

    a, b = rest.mean(0), now.mean(0)
    H = (rest - a).T @ (now - b)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return Rotation.from_matrix(Rm).as_quat(), b - Rm @ a


@node("hair_sim", "Fibre Solver", "hair", "hair",
      inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[Socket("fibres", "geometry")], time_dependent=True,
      params={"start": ParamSpec("Start frame", "", 0, 10**6, 0, 240, 1, 0, integer=True,
                                 help="The groom is the rest state at this frame"),
              "hold": ParamSpec("Hold", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                help="How strongly fibres keep their groom (0 = pure physics)"),
              "stiffness": ParamSpec("Stiffness", "x", 0.01, 100.0, 0.1, 10.0, 0.1,
                                     help="Multiplies the material's real stiffness (Young's modulus)"),
              "damping": ParamSpec("Damping", "1/s", 0.0, 100.0, 0.0, 10.0, 0.1),
              "drag": ParamSpec("Air drag", "1/s", 0.0, 100.0, 0.0, 10.0, 0.1, help="Pull toward the wind"),
              "wind": ParamSpec("Wind", "m/s", -100.0, 100.0, -10.0, 10.0, 0.1, vector=True),
              "gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, vector=True),
              "friction": ParamSpec("Body friction", "", 0.0, 1.0, 0.0, 1.0, 0.05),
              "substeps": ParamSpec("Substeps", "per frame", 1, 64, 1, 32, 1, 0, integer=True),
              "iterations": ParamSpec("Iterations", "per substep", 1, 32, 1, 16, 1, 0, integer=True),
              "voxel": ParamSpec("Body voxel", "m", 0.0, 0.1, 0.0, 0.02, 0.0005,
                                 help="Grid spacing of the body's distance field; 0 picks one from the body's size")},
      defaults={"start": 0, "hold": 1.0, "stiffness": 1.0, "damping": 1.0, "drag": 2.0, "wind": (0.0, 0.0, 0.0),
                "gravity": (0.0, 0.0, -9.81), "friction": 0.3, "substeps": 8, "iterations": 4, "voxel": 0.0},
      summary="Fibres move from frame {start}, sub-steps {substeps}")
def _hair_sim(ctx, inputs, p):
    """Simulates guide fibres from the start frame on: they bend like their material, hold their groom,
    never stretch, and rest on and slide over the body (wired into "body"; it may move, and its rigid
    motion carries the fibres' roots). Frames are kept for scrubbing back. 2k to 20k guides is the
    intended size; film-density fur is made from guides at render time."""
    return _sim_cook(ctx, inputs, p, v2=False)


ACT_PARAMS = ("raise", "curl", "curl_direction")  # hair_sim v2: may change over time without a new simulation


def _upgrade_sim_v1(p: dict) -> dict:
    return {**p, "raise": 0.0, "curl": 0.0, "curl_direction": 0.0, "hair_friction": 0.0, "hair_volume": 0.0,
            "hair_squash": 0.25}


def _root_skin_normals(st: Strands, body: Geometry | None, ctx) -> np.ndarray:
    """The skin normal at each follicle (S, 3), from the body's vertex normals at the root's triangle. Without a
    body (or for roots on another skin) the root's ribbon normal stands in, so raise angles count from it."""
    from .field import vertex_normals

    if not len(st):
        return np.zeros((0, 3))
    N0 = st.normal.reshape(len(st), -1, 3)[:, 0].astype(np.float64)
    if body is None:
        return N0
    tri, uvw = np.asarray(st.root_tri), np.asarray(st.root_uvw, np.float64)
    ok = np.all((tri >= 0) & (tri < len(body.P)), axis=1)
    if not ok.any():
        return N0
    vn = vertex_normals(body.P, _skin(ctx, body))
    n = np.einsum("sk,skd->sd", uvw[ok], vn[tri[ok]])
    out = N0.copy()
    out[ok] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return out


def _sim_cook(ctx, inputs, p, v2: bool, engine: str | None = "warp"):
    from .solver import FibreParams, FibreSolver, SdfGrid

    fib = _need(inputs, ctx, "fibres")
    body = inputs.get("body")
    frame = round(ctx.frame)
    start = int(p["start"])
    if frame <= start or fib.count("prim") == 0:
        return {"fibres": fib}
    st = Strands.from_geometry(fib)
    if st.uniform() is None or st.uniform() < 3:
        raise GraphError(f"node {ctx.node_id!r}: every fibre needs the same number of points (at least 3)")
    params = FibreParams(gravity=tuple(p["gravity"]), wind=tuple(p["wind"]), drag=float(p["drag"]),
                         damping=float(p["damping"]), hold=float(p["hold"]), substeps=int(p["substeps"]),
                         iterations=int(p["iterations"]), friction=float(p["friction"]),
                         youngs_scale=float(p["stiffness"]), sleep=bool(p.get("sleep", False)))
    if v2 and "hair_friction" in p:
        from .contact import ContactParams

        params.hair_contact = ContactParams(friction=float(p["hair_friction"]), volume=float(p["hair_volume"]),
                                            squash=float(p["hair_squash"]))
    act = tuple(float(p[k]) for k in ACT_PARAMS) if v2 else ()
    key = (tuple(sorted((k, str(v)) for k, v in p.items() if not (v2 and k in ACT_PARAMS))), _fingerprint(fib),
           _fingerprint(body))
    state = _SIM_CACHE.get(ctx.node_id)
    if state is not None and v2 and frame in state.frames and state.act.get(frame, act) != act:
        state = None  # raise or curl changed at a frame already simulated: simulate again from the start
    if state is None or state.key != key or (frame < state.frame and frame not in state.frames):
        grid, rest = None, None
        if body is not None:
            tris = _skin(ctx, body)
            lo, hi = body.P.min(0), body.P.max(0)
            size = float(np.max(hi - lo))
            vox = float(p["voxel"]) or max(size / 160.0, 0.002)
            pad = 0.1 * size + 4 * vox
            grid = SdfGrid.from_surface(MeshSurface(body.P, tris), lo - pad, hi + pad, vox)
            rest = body.P.copy()
        state = _SimState(key, FibreSolver(st, params, body=grid, engine=engine), rest, start)
        if v2:
            state.skin_n = _root_skin_normals(st, body, ctx)
        _SIM_CACHE[ctx.node_id] = state
    if frame in state.frames and frame <= state.frame:
        normal = state.normals.get(frame, st.normal) if v2 else st.normal
        out = Strands(state.frames[frame].astype(np.float32), st.counts, st.width, normal, st.kind, st.root_tri,
                      st.root_uvw, st.ids, st.prim_extra, st.point_extra)
        return {"fibres": out.to_geometry()}
    if frame - state.frame > 10_000:
        raise GraphError(f"node {ctx.node_id!r}: {frame - state.frame} frames to simulate at once is too many")
    fps = ctx.fps
    s = state.solver
    if v2 and state.act_now != act:
        from .actuate import actuate

        P0, N0 = st.grid().astype(np.float64), st.normal.reshape(s.S, s.n, 3).astype(np.float64)
        s.set_rest(*actuate(P0, N0, state.skin_n, st.kind, act[0], act[1], act[2]))
        state.act_now = act
    for f in range(state.frame + 1, frame + 1):
        # the graph hands over this frame's upstream; frames skipped while scrubbing forward use it too
        roots = st.grid()[:, 0]
        rot = None
        if body is not None and state.body_rest is not None:
            q, t = _rigid_fit(state.body_rest, body.P)
            s.set_body(t, q)
            rot = np.tile(q, (s.S, 1))
        s.set_roots(roots, rot)
        s.step(1.0 / fps)
        state.frame = f
        state.keep(f)
        if v2:
            state.act[f] = act
            if f in state.frames:
                state.normals[f] = s.normals().reshape(-1, 3).astype(np.float32)
    return {"fibres": s.strands(st, transport=v2).to_geometry()}


@node("hair_sim", "Fibre Solver", "hair", "hair",
      inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[Socket("fibres", "geometry")], time_dependent=True, version=2, upgrade=_upgrade_sim_v1,
      params={"start": ParamSpec("Start frame", "", 0, 10**6, 0, 240, 1, 0, integer=True,
                                 help="The groom is the rest state at this frame"),
              "hold": ParamSpec("Hold", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                help="How strongly fibres keep their groom (0 = pure physics)"),
              "stiffness": ParamSpec("Stiffness", "x", 0.01, 100.0, 0.1, 10.0, 0.1,
                                     help="Multiplies the material's real stiffness (Young's modulus)"),
              "damping": ParamSpec("Damping", "1/s", 0.0, 100.0, 0.0, 10.0, 0.1),
              "drag": ParamSpec("Air drag", "1/s", 0.0, 100.0, 0.0, 10.0, 0.1, help="Pull toward the wind"),
              "wind": ParamSpec("Wind", "m/s", -100.0, 100.0, -10.0, 10.0, 0.1, vector=True),
              "gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, vector=True),
              "friction": ParamSpec("Body friction", "", 0.0, 1.0, 0.0, 1.0, 0.05),
              "substeps": ParamSpec("Substeps", "per frame", 1, 64, 1, 32, 1, 0, integer=True),
              "iterations": ParamSpec("Iterations", "per substep", 1, 32, 1, 16, 1, 0, integer=True),
              "voxel": ParamSpec("Body voxel", "m", 0.0, 0.1, 0.0, 0.02, 0.0005,
                                 help="Grid spacing of the body's distance field; 0 picks one from the body's size"),
              "raise": ParamSpec("Raise", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                 help="Piloerection: turns fibres up toward their kind's erect angle (quills, fur on end)"),
              "curl": ParamSpec("Curl", "1/m", -1000.0, 1000.0, 0.0, 50.0, 0.5,
                                help="Curvature the fibres curl to along their length (tendrils); 10 = a 10 cm circle"),
              "curl_direction": ParamSpec("Curl direction", "°", -360.0, 360.0, -180.0, 180.0, 5.0,
                                          help="Which way to curl, about the root: 0 away from the skin, 180 toward it"),
              "hair_friction": ParamSpec("Hair friction", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                         help="Fibres touching fibres drag each other along: clumps and manes move "
                                              "as a mass (0 = off)"),
              "hair_volume": ParamSpec("Hair volume", "1/s²", 0.0, 1e6, 0.0, 5000.0, 50.0, 0,
                                       help="How hard packed fibres push apart, so hair keeps its body (0 = off)"),
              "hair_squash": ParamSpec("Hair squash", "", 0.0, 10.0, 0.0, 1.0, 0.05, 2,
                                       help="How much denser than groomed hair may pack before it pushes back")},
      defaults={"start": 0, "hold": 1.0, "stiffness": 1.0, "damping": 1.0, "drag": 2.0, "wind": (0.0, 0.0, 0.0),
                "gravity": (0.0, 0.0, -9.81), "friction": 0.3, "substeps": 8, "iterations": 4, "voxel": 0.0,
                "raise": 0.0, "curl": 0.0, "curl_direction": 0.0, "hair_friction": 0.0, "hair_volume": 0.0,
                "hair_squash": 0.25})
def _hair_sim_v2(ctx, inputs, p):
    """Simulates guide fibres from the start frame on: they bend like their material, hold their groom,
    never stretch, and rest on and slide over the body (wired into "body"; it may move, and its rigid
    motion carries the fibres' roots). Frames are kept for scrubbing back. 2k to 20k guides is the
    intended size; film-density fur is made from guides at render time. Version 2 adds Raise and Curl,
    which change the fibres' rest shape so they move there by physics, and turns ribbon normals with the fibres
    (a feather vane stays flat on its rachis)."""
    return _sim_cook(ctx, inputs, p, v2=True)


def _v3_spec():
    from ..core.nodegraph import NODE_VERSIONS

    v2 = NODE_VERSIONS["hair_sim"][2]
    params = {**v2.params, "sleep": ParamSpec("Sleep when still", toggle=True,
                                              help="Still fibres stop being solved until their root, the body, "
                                                   "gravity or the wind moves; off = solve every fibre every step")}
    return params, {**v2.defaults, "sleep": True}


_V3_PARAMS, _V3_DEFAULTS = _v3_spec()


@node("hair_sim", "Fibre Solver", "hair", "hair",
      inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[Socket("fibres", "geometry")], time_dependent=True, version=3,
      upgrade=lambda p: {**p, "sleep": True}, params=_V3_PARAMS, defaults=_V3_DEFAULTS)
def _hair_sim_v3(ctx, inputs, p):
    """As version 2, and still fibres sleep: a fibre whose points have all moved slower than 1 mm/s for 0.5 s
    skips its solve until its root, the body, gravity or the wind moves (docs/SPARSE_SOLVERS.md). With hair
    contact on, fibres never sleep (a neighbour can push a sleeper). Versions 1 and 2 never sleep."""
    return _sim_cook(ctx, inputs, p, v2=True)


@node("hair_sim", "Fibre Solver", "hair", "hair",
      inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[Socket("fibres", "geometry")], time_dependent=True, version=4,
      upgrade=dict, params=_V3_PARAMS, defaults=_V3_DEFAULTS)
def _hair_sim_v4(ctx, inputs, p):
    """As version 3, on the sims' own GPU device (Vulkan) where there is one. The same method: fibres end within half a
    millimetre of version 3's, but not on the same bits."""
    return _sim_cook(ctx, inputs, p, v2=True, engine=None)


@node("hair_scales", "Scale Layering", "hair", "hair",
      inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[Socket("fibres", "geometry")],
      params={"gap": ParamSpec("Gap", "mm", 0.0, 10.0, 0.0, 2.0, 0.05, 2,
                               help="Room left between a scale and the one it lies on"),
              "max_lift": ParamSpec("Max lift", "°", 0.0, 89.0, 0.0, 89.0, 1.0, 1,
                                    help="A scale never rises past this; one that would have to is counted crowded"),
              "min_width": ParamSpec("Min width", "", 0.1, 1.0, 0.1, 1.0, 0.05, 2,
                                     help="How far a scale may narrow where its neighbour sits right beside it")},
      defaults={"gap": 0.2, "max_lift": 60.0, "min_width": 0.5},
      summary="Lays the scales over each other, gap {gap}")
def _hair_scales(ctx, inputs, p):
    """Overlapping scales that never pass through each other: each scale whose plate reaches over the next one
    lies on top of it and rises about its hinge just enough to clear it, and scales that sit side by side narrow
    to fit. Put it after the groom, or after posing or the Fibre Solver, so it re-layers every frame. Other
    fibre kinds pass through. Writes width_scale and crowded (1 where a scale hit Max lift) per fibre."""
    from .scales import layer_scales

    fib = _need(inputs, ctx, "fibres")
    if fib.count("prim") == 0:
        return {"fibres": fib}
    st = Strands.from_geometry(fib)
    if not len(st):  # no fibres among the prims (a mesh wired in): nothing to layer
        return {"fibres": fib}
    skin_n = _root_skin_normals(st, inputs.get("body"), ctx)
    out, rep = layer_scales(st, skin_n, gap=float(p["gap"]) * 1e-3, max_lift=float(p["max_lift"]),
                            min_width=float(p["min_width"]))
    crowded = np.zeros(len(st), np.float32)
    crowded[rep["crowded_fibres"]] = 1.0
    out.prim_extra["crowded"] = crowded
    return {"fibres": out.to_geometry()}


def _body_sdf(ctx, body: Geometry, voxel: float = 0.0):
    """The body's distance field for keeping fibres out of it (padded around the body)."""
    from .solver import SdfGrid

    tris = _skin(ctx, body)
    lo, hi = body.P.min(0), body.P.max(0)
    size = float(np.max(hi - lo))
    vox = float(voxel) or max(size / 160.0, 0.002)
    pad = 0.1 * size + 4 * vox
    return SdfGrid.from_surface(MeshSurface(body.P, tris), lo - pad, hi + pad, vox)


@node("hair_object", "Hair Object", "hair", "hair", inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[OBJ_OUT], makes="hair",
      params={"hold": ParamSpec("Hold", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                help="How strongly fibres keep their groom (0 = pure physics)"),
              "stiffness": ParamSpec("Stiffness", "x", 0.01, 100.0, 0.1, 10.0, 0.1,
                                     help="Multiplies the material's real stiffness (Young's modulus)"),
              "damping": ParamSpec("Damping", "1/s", 0.0, 100.0, 0.0, 10.0, 0.1),
              "air": ParamSpec("Air drag", "x real", 0.0, 10.0, 0.0, 3.0, 0.05,
                               help="Real air drag from each fibre's thickness (1 = real air): fine hair follows a "
                                    "gust, quills barely move"),
              "wind": ParamSpec("Still-air wind", "m/s", -100.0, 100.0, -10.0, 10.0, 0.1, vector=True,
                                help="Uniform wind on top of any gas solver coupled in"),
              "substeps": ParamSpec("Substeps", "per frame", 1, 64, 1, 32, 1, 0, integer=True),
              "hair_friction": ParamSpec("Hair friction", "", 0.0, 1.0, 0.0, 1.0, 0.05,
                                         help="Hair touching hair moves together (clumps, manes)"),
              "hair_volume": ParamSpec("Hair volume", "1/s²", 0.0, 1e6, 0.0, 5000.0, 50.0, 0,
                                       help="Push where hair packs tighter than its groom"),
              "hair_squash": ParamSpec("Hair squash", "", 0.0, 10.0, 0.0, 2.0, 0.05,
                                       help="How much tighter than the groom hair may pack before it pushes"),
              "represents": ParamSpec("Hairs per guide", "", 1.0, 1e5, 1.0, 1000.0, 1.0, 0,
                                      help="How many real hairs each simulated guide stands for: what the hair "
                                           "pushes on other solvers (a hood resting on it) is that many hairs' worth"),
              "dry_time": ParamSpec("Drying time", "s", 0.0, 1e5, 0.0, 3600.0, 10.0, 0,
                                    help="How long wet hair takes to dry in air after a fluid solver soaks it "
                                         "(couple the fluid solver into the hair solver with a field wire); 0 never dries"),
              "fur": ParamSpec("Fur fibres", "", 0, MAX_FUR, 0, 2_000_000, 1000, 0, integer=True,
                               help="Film-density fibres made from the simulated guides every frame (needs the "
                                    "skin wired into body); the viewport shows an even pick of them; 0 = guides only"),
              "voxel": ParamSpec("Body voxel", "m", 0.0, 0.1, 0.0, 0.02, 0.0005,
                                 help="Grid spacing of the body's distance field; 0 picks one from the body's size")},
      defaults={"hold": 1.0, "stiffness": 1.0, "damping": 1.0, "air": 1.0, "wind": (0.0, 0.0, 0.0), "substeps": 8,
                "hair_friction": 0.0, "hair_volume": 0.0, "hair_squash": 0.25, "represents": 1.0, "dry_time": 1200.0,
                "fur": 0, "voxel": 0.0},
      summary="Fibres ready to simulate, sub-steps {substeps}")
def _hair_object(ctx, inputs, p, rests_on_hair: bool = False):
    """A groom as an object in the shot: wire it into a Hair Solver, and couple a Gas Solver into that with a field
    wire, so smoke, blasts and wind blow it. The fibres keep out of the body wired into "body"."""
    from ..core.nodegraph import Bundle
    from ..scene.scene import HairObject

    fib = _need(inputs, ctx, "fibres")
    st = Strands.from_geometry(fib)
    if not len(st) or st.uniform() is None or st.uniform() < 3:
        raise GraphError(f"node {ctx.node_id!r}: every fibre needs the same number of points (at least 3)")
    body = inputs.get("body")
    voxel = float(p["voxel"])
    sdf = _body_sdf(ctx, body, voxel) if body is not None else None  # cached with the node's outputs
    vals = {k: (tuple(float(x) for x in v) if k == "wind" else v) for k, v in p.items() if k != "voxel"}
    import hashlib

    from . import cooked

    h = hashlib.sha1()
    for a in (st.points, st.counts, st.width, st.normal, np.asarray(st.kind, str)):
        h.update(np.ascontiguousarray(a).tobytes())
    key = f"{h.hexdigest()}:{_fingerprint(body)}:{voxel}:{int(bool(int(p.get('fur', 0))))}"
    skin = None
    if body is not None and int(p.get("fur", 0)):
        _check_follicles(ctx, st, body)
        skin = (np.asarray(body.P, np.float64), _skin(ctx, body))
    cooked.put(key, st, sdf, skin)
    obj = HairObject(ctx.node_id, **vals, groom=key, cloth_rests_on_hair=rests_on_hair)
    return {"objects": Bundle(hair=(obj,), makers=((ctx.node_id, ctx.node_id),))}


@node("hair_object", "Hair Object", "hair", "hair", inputs=[Socket("fibres", "geometry"), Socket("body", "geometry")],
      outputs=[OBJ_OUT], makes="hair", version=2, upgrade=dict, params=NODE_VERSIONS["hair_object"][1].params,
      defaults=NODE_VERSIONS["hair_object"][1].defaults)
def _hair_object_v2(ctx, inputs, p):
    """A groom as an object in the shot: wire it into a Hair Solver, and couple a Gas Solver into that with a field
    wire, so smoke, blasts and wind blow it. The fibres keep out of the body wired into "body". A cloth coupled
    two way (lagged, VBD) rests on the hair's volume (version 1: it could drape between guides onto the skin)."""
    return _hair_object(ctx, inputs, p, rests_on_hair=True)
