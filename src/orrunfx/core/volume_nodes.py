# SPDX-License-Identifier: GPL-3.0-or-later
"""Volume nodes (docs/VALUES.md "Volumes", core/volume_grid.py): fog and distance grids from shapes, points, values and VDB files."""

from __future__ import annotations

import os

import numpy as np

from . import value_nodes as VN
from . import value_use as U
from . import values as V
from . import gas_nodes as gas
from . import volume_grid as G
from .copy_nodes import turns
from .geometry import Geometry, GeometryError
from .lookup_nodes import TARGET, across, outs
from .nodegraph import Socket
from .params import ParamSpec
from .value_geo_nodes import GEO, _WHERE, geo_node
from .value_nodes import choice, free, place, vec3
from .values import Matrix

VOXEL = (ParamSpec("Voxel Size", "m", 0.0005, 1000.0, 0.01, 0.5, 0.005, 4, help="Edge of one voxel: half the size is 8 times the voxels"), 0.05)
CHANNEL = ParamSpec("Channel", text=True, max_len=60, help="The volume's value to use: density, distance, temperature or your own")
_VOLUME = Socket("volume", "geometry")


def one_name(text: str) -> str:
    got = gas.channel_names(text)
    if len(got) != 1:
        raise GeometryError("name one channel, like density")
    return got[0]


@geo_node("volume_from_shape", "Mesh to Volume", {"radius": VN.num("Radius", 0.1, 0.0, unit="m", help="The ball round each point; points only")},
          {"source": (choice("From", ("faces", "points"), help="faces: a closed shape; points: a ball round each point"), "faces"),
           "make": (choice("Output", ("fog", "distance", "both"), help="fog: a density inside; distance: how far the surface is, less than 0 inside"), "fog"),
           "voxel": VOXEL, "density": (VN.num("Density", 1.0, 0.0, soft=(0.0, 20.0)).spec, 1.0),
           "fade": (VN.num("Fade", 0.1, 0.0, unit="m", help="The density grows from 0 at the surface to all of it this far inside").spec, 0.1),
           "band": (VN.whole("Band", 3, 1, 100, (1, 10), help="How many voxels of distance to keep on both sides of the surface").spec, 3)},
          category="gas", summary="{make} from {source}, {voxel} voxels")  # fmt: skip
def _from_shape(G_, S, p, ctx):
    """Fills a closed shape, or balls round points, with fog, or measures how far the surface is around it. The result is a volume
    like the gas nodes make: colour it, blow it about, render it."""
    g, dx, make = G_["geometry"], float(p["voxel"]), p["make"]
    band = p["band"] * dx if make != "fog" else 0.0
    if p["source"] == "faces":
        ijk, d = G.shape_distance(g, dx, band, max(band, float(p["fade"])), make != "distance")
    else:
        r = U.Here(g, "point", ctx).read(S["radius"])[0].astype(float)
        some = r > 0
        ijk, d = G.ball_distance(np.asarray(g.P)[some], r[some], dx, band)
        if make == "distance":
            keep = d >= -band
            ijk, d = ijk[keep], d[keep]
    got: dict[str, np.ndarray] = {}
    fog = np.clip(-d / float(p["fade"]), 0.0, 1.0) if p["fade"] > 0 else (d < 0).astype(float)
    if make == "fog":
        ijk, fog = ijk[fog > 0], fog[fog > 0]
    if make != "distance":
        got["density"] = fog * p["density"]
    if make != "fog":
        got["distance"] = np.clip(d, -band, band)
    return G.build((-0.5 * dx,) * 3, dx, ijk, got, outside={"distance": band} if make != "fog" else None)


@geo_node("volume_from_value", "Volume Cube", {"value": free("any", lambda: V.lit(1.0)), "where": _WHERE},
          {"channel": (CHANNEL, "density"), "low": (vec3("Min Corner", unit="m").spec, (-1.0, -1.0, -1.0)), "high": (vec3("Max Corner", unit="m").spec, (1.0, 1.0, 1.0)),
           "voxel": VOXEL, "above": (VN.num("Threshold", 0.0, help="Voxels with no more than this are left out").spec, 0.0)},
          geos=(), category="gas", summary="{channel} in a box, {voxel} voxels")  # fmt: skip
def _from_value(G_, S, p, ctx):
    """A volume in a box from any value: noise for clouds, a formula for a field. Voxels that hold nothing cost nothing."""
    dx, lo, hi = float(p["voxel"]), np.asarray(p["low"], float), np.asarray(p["high"], float)
    if (hi <= lo).any():
        raise GeometryError("the high corner must be above the low one on every axis")
    n = np.maximum(np.round((hi - lo) / dx), 1).astype(np.int64)
    if float(np.prod(n.astype(float))) > 3e8:
        raise GeometryError(f"a box of {n[0]:,} x {n[1]:,} x {n[2]:,} voxels is too big; use bigger voxels or a smaller box")
    name, ids, vals = one_name(p["channel"]), [], []
    for z in range(0, n[0], max(1, int(2_000_000 // (n[1] * n[2])))):  # slab by slab, so an empty box needs little memory
        x = np.arange(z, min(n[0], z + max(1, int(2_000_000 // (n[1] * n[2])))))
        ijk = np.stack(np.meshgrid(x, np.arange(n[1]), np.arange(n[2]), indexing="ij"), -1).reshape(-1, 3).astype(np.int64)
        h = U.Here(Geometry.from_points(lo + (ijk + 0.5) * dx), "point", ctx)
        a, m = h.read(S["value"])[0], h.mask(S["where"])
        keep = (np.abs(a).max(1) if a.ndim > 1 else a) > p["above"]
        keep = keep if m is None else keep & m
        ids.append(ijk[keep])
        vals.append(a[keep])
        if sum(map(len, ids)) > gas.MAX_GAS_VOXELS:
            break
    return G.build(lo, dx, np.concatenate(ids), {name: np.concatenate(vals)})


def _grid(g, ctx) -> G.Grid:
    if g is None:
        raise V.ValueError_("nothing is wired into 'target'")
    return G.Grid(g, ctx.node_id)


def _values(grid: G.Grid, v, ctx, seen: dict) -> np.ndarray:
    """A value on every voxel, once for each."""
    if id(v) not in seen:
        here = seen.setdefault("here", U.Here(grid.g, "point", ctx))
        seen[id(v)] = here.read(v)[0].astype(float)[grid.rows]
    return seen[id(v)]


def _outside(grid: G.Grid, v, size: int) -> np.ndarray:
    return grid.outside(v.args[0], size) if v.op == "attr" else np.zeros(size)


@geo_node("volume_sample", "Sample Volume", {"value": free("any"), "position": place(), "voxel": free("vector")},
          {"channel": (CHANNEL, "density"), "how": (choice("Interpolation Mode", ("smooth", "nearest", "cubic"), help="smooth: mixed between the 8 voxels round the place"), "smooth")},
          geos=(TARGET,), outs=outs("value", "inside"), category="value", summary="{channel} of a volume, {how}")  # fmt: skip
def _sample(G_, S, p, ctx):
    """Reads a volume at any place: density for a mask, distance to keep points off a shape, flow to carry them. Wire voxel to ask
    by voxel numbers instead of a place."""
    grid, seen = _grid(G_["target"], ctx), {}
    v = S["value"] if S["value"] is not None else _channel(grid, p["channel"])

    def cells(h):
        return np.floor(h.read(S["voxel"])[0].astype(float) + 0.5).astype(np.int64) + _shift(grid)

    def value(r):
        def fn(h):
            a, out = _values(grid, r, ctx, seen), _outside(grid, r, r.size)
            got = grid.at(a, cells(h), out) if S["voxel"] is not None else grid.mixed(a, h.read(S["position"])[0], out, p["how"])
            return got[:, 0] if r.size == 1 else got

        return V.host(r.size, fn, r.kind)

    def inside(h):
        at = cells(h) if S["voxel"] is not None else np.floor((h.read(S["position"])[0] - grid.first) / grid.dx + 0.5).astype(np.int64)
        return grid.find(at) >= 0

    return across(v, value), V.host(1, inside, "yes/no")


def _shift(grid: G.Grid) -> np.ndarray:
    """Voxel numbers on wires count from the scene's middle where the grid lines up with it, as in Blender and VDB files."""
    return -np.floor(grid.first / grid.dx + 0.5).astype(np.int64)


def _channel(grid: G.Grid, text: str):
    name = one_name(text)
    if not grid.g.has_attrib("point", name):
        raise GeometryError(f"the volume has no {name!r}; it has {' '.join(grid.vol.channels) or 'no channels'}")
    a = grid.g.read("point", name)
    return V.attr(name, 1 if a.ndim == 1 else a.shape[1])


@geo_node("volume_slope", "Volume Gradient", {"value": free("any"), "position": place()}, {"channel": (CHANNEL, "density")}, geos=(TARGET,),
          outs=outs("gradient", "curl", "divergence", "laplacian"), category="value", summary="How {channel} changes from place to place")  # fmt: skip
def _slope(G_, S, p, ctx):
    """How a volume changes round a place: the way up (gradient) for a number; swirl (curl) and outflow (divergence) for a flow; and
    how much it differs from its surroundings (laplacian)."""
    grid, seen = _grid(G_["target"], ctx), {}
    v = S["value"] if S["value"] is not None else _channel(grid, p["channel"])
    if isinstance(v, Matrix):
        raise V.ValueError_("slopes are of a number or a vector")

    def work():
        if "d" not in seen:
            seen["d"] = grid.slopes(_values(grid, v, ctx, seen), _outside(grid, v, v.size))
        return seen["d"]

    def read(make, size):
        def fn(h):
            a = make(*work())
            return grid.mixed(a, h.read(S["position"])[0], np.zeros(size)).reshape((h.n, size) if size > 1 else (h.n,))

        return fn

    zero, flow = V.vec(0.0, 0.0, 0.0), v.size == 3
    up = read(lambda d, _l: d[:, :, 0] if v.size == 1 else d.mean(2), 3)
    return (V.host(3, up, "vector"),
            V.host(3, read(lambda d, _l: np.stack([d[:, 1, 2] - d[:, 2, 1], d[:, 2, 0] - d[:, 0, 2], d[:, 0, 1] - d[:, 1, 0]], 1), 3), "vector") if flow else zero,
            V.host(1, read(lambda d, _l: d[:, 0, 0] + d[:, 1, 1] + d[:, 2, 2], 1)) if flow else V.lit(0.0),
            V.host(v.size, read(lambda _d, lap: lap, v.size), v.kind))  # fmt: skip


@geo_node("volume_info", "Volume Info", options={"channel": (CHANNEL, "density")}, geos=(TARGET,), outs=outs("matrix", "voxel_size", "count", "low", "high", "outside"),
          category="value", summary="Where a volume is and how fine")  # fmt: skip
def _info(G_, S, p, ctx):
    """A volume's voxel size, how many voxels count, the box they fill, the matrix from voxel numbers to places, and what a channel
    is outside."""
    grid = _grid(G_["target"], ctx)
    dx, n = grid.dx, len(grid.rows)
    shift = grid.first + _shift(grid) * dx
    m = np.diag([dx, dx, dx, 1.0])
    m[:3, 3] = shift
    lo = grid.first + (grid.ijk.min(0) - 0.5) * dx if n else np.zeros(3)
    hi = grid.first + (grid.ijk.max(0) + 0.5) * dx if n else np.zeros(3)
    name = one_name(p["channel"])
    return Matrix([V.const(r) for r in m]), V.const(dx), V.const(n, "integer"), V.const(lo, "vector"), V.const(hi, "vector"), V.const(grid.outside(name, 1))


def _kept(g: Geometry, keep: np.ndarray, who: str) -> Geometry:
    """``g`` with only some of its voxels (one yes or no a point)."""
    vol = gas.Volume.of(g, who)
    out = g.delete("point", gas.gas_mask(g) & ~keep)
    vol.stamp(out)
    return out


@geo_node("volume_clip", "Clip Volume", {"where": _WHERE},
          {"box": (ParamSpec("Limit to Box", toggle=True, help="Keep only voxels between the corners"), False),
           "low": (vec3("Min Corner", unit="m").spec, (-1.0, -1.0, -1.0)), "high": (vec3("Max Corner", unit="m").spec, (1.0, 1.0, 1.0)),
           "channel": (CHANNEL, "density"), "least": (VN.num("Threshold", 0.0, 0.0, help="Voxels whose channel is no more than this, plus or minus, go; 0 keeps all").spec, 0.0)},
          category="gas", summary="Keeps some voxels[ in a box{?box}][, where {channel} is over {least}{?least}]")  # fmt: skip
def _clip(G_, S, p, ctx):
    """Throws voxels away: outside a box, where a value says no, or where a channel is next to nothing."""
    g = G_["geometry"]
    grid = _grid(g, ctx)
    keep = np.ones(g.count("point"), bool)
    m = U.Here(g, "point", ctx).mask(S["where"])
    if m is not None:
        keep &= m
    if p["box"]:
        keep &= ((g.P >= np.asarray(p["low"])) & (g.P <= np.asarray(p["high"]))).all(1)
    if p["least"] > 0:
        a = np.abs(np.asarray(g.read("point", _channel(grid, p["channel"]).args[0]), float))
        keep &= (a if a.ndim == 1 else a.max(1)) > p["least"]
    return _kept(g, keep, ctx.node_id)


@geo_node("volume_combine", "Combine Volumes", options={
    "how": (choice("Keep", ("either", "both", "first only"), help="either: voxels of one or the other; both: only where they overlap; first only: the first less the second"), "either"),
    "mix": (choice("Operation", ("first", "add", "multiply", "largest", "smallest"), help="Where both have voxels"), "first")},
          geos=(GEO, _VOLUME), category="gas", summary="Voxels of {how}, values: {mix}")  # fmt: skip
def _combine(G_, S, p, ctx):
    """Joins two volumes, keeps their overlap, or cuts one out of the other. A second volume with other voxels is read at the first
    one's. For distances: smallest joins shapes, largest keeps the overlap."""
    a, b = _grid(G_["geometry"], ctx), _grid(G_["volume"], ctx)
    off = (b.first - a.first) / a.dx
    same = abs(a.dx - b.dx) < 1e-6 * a.dx and np.abs(off - np.round(off)).max() < 1e-3
    shift = np.round(off).astype(np.int64)
    if same:
        there = b.ijk + shift
    else:  # voxels of the first grid that touch the second's
        k = int(np.ceil(b.dx / a.dx))
        fine = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)
        if len(b.ijk) * len(fine) > 4 * gas.MAX_GAS_VOXELS:
            raise GeometryError("the second volume is much coarser than the first; make it again with voxels nearer in size")
        low = (b.first + (b.ijk - 0.5) * b.dx - a.first) / a.dx
        there = np.unique((np.ceil(low - 1e-6).astype(np.int64)[:, None] + fine[None]).reshape(-1, 3), axis=0)
        there = there[b.find(np.floor((a.first + there * a.dx - b.first) / b.dx + 0.5).astype(np.int64)) >= 0]
    has = np.zeros(len(a.ijk), bool)
    i = a.find(there)
    has[i[i >= 0]] = True
    ijk = a.ijk[has] if p["how"] == "both" else a.ijk[~has] if p["how"] == "first only" else np.concatenate([a.ijk, there[i < 0]])
    P = a.first + ijk * a.dx
    names = [n for n in dict.fromkeys([*a.vol.channels, *b.vol.channels, "Cd", "v"]) if n in a.g.attribs["point"] or n in b.g.attribs["point"]]
    got: dict[str, np.ndarray] = {}
    ia, ib = a.find(ijk) >= 0, (b.find(ijk - shift) >= 0 if same else b.find(np.floor((P - b.first) / b.dx + 0.5).astype(np.int64)) >= 0)
    for n in names:
        parts = []
        for grid, at in ((a, None), (b, P)):
            if not grid.g.has_attrib("point", n):
                parts.append(None)
                continue
            x = np.asarray(grid.g.read("point", n), float)[grid.rows]
            size = 1 if x.ndim == 1 else x.shape[1]
            out = grid.outside(n, size)
            parts.append(grid.at(x, ijk, out) if at is None else grid.at(x, ijk - shift, out) if same else grid.mixed(x, at, out))
        x, y = parts
        if x is None or y is None:
            v = np.asarray(x if y is None else y)  # (a name comes from one of the two)
        else:
            both = {"first": x, "add": x + y, "multiply": x * y, "largest": np.maximum(x, y), "smallest": np.minimum(x, y)}[p["mix"]]
            v = np.where((ia & ib)[:, None], both, np.where(ia[:, None], x, y))
        got[n] = v[:, 0] if v.shape[1] == 1 else v
    out = G.build(a.vol.origin, a.dx, ijk, got, keep=a.g, outside=None)
    return out


@geo_node("volume_place", "Transform Volume", {"matrix": VN.matrix()},
          {"move": (vec3("Translation", unit="m").spec, (0.0, 0.0, 0.0)), "turn": (VN.turn("Rotation").spec, (0.0, 0.0, 0.0)),
           "scale": (VN.num("Scale", 1.0, 0.0001, soft=(0.1, 4.0)).spec, 1.0),
           "voxel": (ParamSpec("Voxel Size", "m", 0.0, 1000.0, 0.0, 0.5, 0.005, 4, help="0 keeps the voxels it has where it can"), 0.0)},
          category="gas", summary="Moved {move:pos}, turned {turn:pos}, scaled {scale}[, into {voxel} voxels{?voxel}]")  # fmt: skip
def _place(G_, S, p, ctx):
    """Moves, turns and scales a volume, or gives it new voxels. A turn, or a scale that isn't the same all ways, reads the volume
    into new voxels; a plain move keeps every value as it is."""
    g = G_["geometry"]
    grid = _grid(g, ctx)
    M = U.Here(Geometry(), "detail", ctx).read(S["matrix"])[0][0].astype(float)
    own = np.eye(4)
    q = VN.setting(VN.turn("Rotation"), p["turn"])
    own[:3, :3], own[:3, 3] = turns(np.array([q.args[0]]))[0] * p["scale"], p["move"]
    M = own @ M
    A = M[:3, :3]
    if abs(np.linalg.det(A)) < 1e-12:
        raise GeometryError("the matrix flattens the volume")
    s = float(np.cbrt(abs(np.linalg.det(A))))
    dx = float(p["voxel"]) or grid.dx * s
    plain = np.abs(A - np.eye(3) * A[0, 0]).max() < 1e-6 * abs(A[0, 0]) and A[0, 0] > 0
    if plain and not p["voxel"]:
        out = g.copy()
        m = gas.gas_mask(g)
        origin = grid.vol.origin * A[0, 0] + M[:3, 3]
        P = np.array(g.P)
        P[m] = origin + (np.asarray(g.read("point", "voxel"))[m] + 0.5) * dx
        out.attribs["point"]["P"] = P
        gas.Volume(origin, dx, grid.vol.size, grid.vol.closed, grid.vol.channels).stamp(out)
    else:
        out = _into(g, grid, M, dx)
    if s != 1.0:  # a distance grows with the shape
        for cls, n in (("point", "distance"), ("detail", G.OUTSIDE + "distance")):
            if out.has_attrib(cls, n):
                out.set_attrib(cls, n, np.asarray(out.read(cls, n), float) * s)
    return out


def _into(g: Geometry, grid, M: np.ndarray, dx: float) -> Geometry:
    """The volume moved by ``M`` and read into plain voxels of size ``dx``; its numbers stay as they are."""
    A, back = M[:3, :3], np.linalg.inv(M)
    mid = (np.concatenate([grid.first + grid.ijk * grid.dx, np.ones((len(grid.ijk), 1))], 1) @ M.T)[:, :3]
    half = np.abs(A).sum(1) * grid.dx / 2
    lo = np.floor((mid - half) / dx + 0.5).astype(np.int64)
    k = int(np.ceil((2 * half / dx).max())) + 1
    if len(lo) * k**3 > 6 * gas.MAX_GAS_VOXELS:
        raise GeometryError("the new voxels are too small for a volume of this size; use bigger ones")
    a = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ijk = np.unique((lo[:, None] + a[None]).reshape(-1, 3), axis=0)
    at = ijk * dx @ back[:3, :3].T + back[:3, 3]
    ijk, at = (x[grid.find(np.floor((at - grid.first) / grid.dx + 0.5).astype(np.int64)) >= 0] for x in (ijk, at))
    got = {}
    for n, x in ((n, g.read("point", n)) for n in g.attribs["point"]):
        if n in ("P", "voxel", "pressure", "vel") or x.dtype == object:
            continue
        x = np.asarray(x, float)[grid.rows]
        size = 1 if x.ndim == 1 else x.shape[1]
        y = grid.mixed(x, at, grid.outside(n, size))
        got[n] = y[:, 0] if size == 1 else y
    return G.build((-0.5 * dx,) * 3, dx, ijk, got, keep=g)


@geo_node("volume_outside", "Set Volume Background", options={"channel": (CHANNEL, "density"), "number": (VN.num("Value", 0.0, soft=(-1.0, 1.0)).spec, 0.0)},
          category="gas", summary="{channel} is {number} where there are no voxels")  # fmt: skip
def _set_outside(G_, S, p, ctx):
    """Says what a channel is where the volume has no voxels, for nodes that read it there."""
    g = G_["geometry"].copy()
    _grid(g, ctx)
    g.set_detail(G.OUTSIDE + one_name(p["channel"]), float(p["number"]))
    return g


@geo_node("volume_points", "Distribute Points in Volume", options={
    "how": (choice("Mode", ("random", "even"), help="random: more points where the volume is denser; even: a regular grid of points where it is over the least"), "random"),
    "channel": (CHANNEL, "density"), "amount": (VN.num("Points per m³", 1000.0, 0.0, soft=(0.0, 100_000.0), step=10.0, dec=1,
                                                       help="Points in a cubic meter where the channel is 1").spec, 1000.0),
    "seed": (VN.whole("Seed", 0, 0).spec, 0), "spacing": (vec3("Spacing", (0.1, 0.1, 0.1), soft=(0.01, 1.0), unit="m").spec, (0.1, 0.1, 0.1)),
    "least": (VN.num("Threshold", 0.1, help="For even: only where the channel is over this").spec, 0.1)},
          category="gas", summary="{how} points by {channel}")  # fmt: skip
def _points(G_, S, p, ctx):
    """Scatters points through a volume, not only on its skin: dust in a beam, sparks in smoke, bubbles in water."""
    g = G_["geometry"]
    grid = _grid(g, ctx)
    v = _channel(grid, p["channel"])
    a = np.asarray(g.read("point", v.args[0]), float)[grid.rows]
    a = a if a.ndim == 1 else a.mean(1)
    if p["how"] == "random":
        rng = np.random.Generator(np.random.PCG64(int(p["seed"])))
        want = np.maximum(a, 0.0) * p["amount"] * grid.dx**3
        if want.sum() > 50_000_000:
            raise GeometryError(f"about {want.sum():,.0f} points is too many; ask for fewer")
        n = np.floor(want + rng.random(len(want))).astype(np.int64)
        P = grid.first + (np.repeat(grid.ijk, n, axis=0) + rng.random((int(n.sum()), 3)) - 0.5) * grid.dx
        return Geometry.from_points(P)
    step = np.asarray(p["spacing"], float)
    if not len(a) or (step <= 0).any():
        return Geometry()
    lo, hi = grid.first + (grid.ijk.min(0) - 1) * grid.dx, grid.first + (grid.ijk.max(0) + 1) * grid.dx
    n = np.floor((hi - lo) / step).astype(np.int64) + 1
    if float(np.prod(n.astype(float))) > 5e7:
        raise GeometryError("the spacing is too small for a volume of this size")
    P = np.stack(np.meshgrid(*[np.ceil(lo[k] / step[k]) * step[k] + np.arange(n[k]) * step[k] for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    return Geometry.from_points(P[grid.mixed(a, P, grid.outside(v.args[0], 1))[:, 0] > p["least"]])


@geo_node("volume_import", "Import VDB", options={"file": (ParamSpec("File", text=True, max_len=1024, help="A .vdb file; #### stands for the frame's number"), ""),
                                                  "grids": (ParamSpec("Channels", text=True, max_len=256, help="Which of the file's grids; empty for all"), "")},
          geos=(), category="gas", texts=("file",), summary="Reads a VDB file[, {file}]", time_dependent=True)  # fmt: skip
def _import(G_, S, p, ctx):
    """Reads smoke, fire or a distance field from an OpenVDB file, from Blender, Houdini, EmberGen and others."""
    from ..gas.vdb import read_vdb

    path = frame_file(p["file"], ctx)
    try:
        grids = read_vdb(path, strict=False)
    except FileNotFoundError:
        raise GeometryError(f"there is no file {path!r}") from None
    except (OSError, ValueError) as e:
        raise GeometryError(f"can't read {path!r}: {e}") from None
    want = p["grids"].split()
    grids = {k: v for k, v in grids.items() if not want or k in want}
    if not grids:
        raise GeometryError(f"{path!r} has no grid that can be read" + (f" named {' or '.join(want)}" if want else ""))
    base = next(iter(grids.values()))
    M = base["matrix"]
    dx = float(M[0, 0])
    plain = dx > 0 and np.abs(M[:3, :3] - np.eye(3) * dx).max() < 1e-6 * dx
    lined = plain and all(np.abs(v["matrix"] - M).max() < 1e-6 * dx for v in grids.values())
    size = dx if plain else float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
    parts = []
    local = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for name, v in grids.items():
        name = {"flames": "flame", "color": "Cd", "velocity": "v", "vel": "v"}.get(name, "".join(c if c.isalnum() else "_" for c in name))
        name = f"{name}_vdb" if name in gas.RESERVED else name
        on = v["active"].reshape(-1)
        ijk = (v["tiles"][:, None] * 8 + local[None]).reshape(-1, 3)[on]
        x = v["blocks"].reshape(len(on), -1)[on].astype(float)
        x = x[:, 0] if x.shape[1] == 1 else x
        first = tuple(v["matrix"][:3, 3] - 0.5 * v["matrix"][0, 0])
        if lined:
            parts.append(G.build(first, dx, ijk, {name: x}, outside={name: v["background"]}))
            continue
        # turned or uneven voxels, or another size than the first grid's: read into plain ones
        if abs(np.linalg.det(v["matrix"][:3, :3])) < 1e-30:
            raise GeometryError(f"{path!r}: the voxels of {name!r} are flat")
        g = G.build((-0.5,) * 3, 1.0, ijk, {name: x}, outside={name: v["background"]})
        parts.append(_into(g, _grid(g, ctx), np.asarray(v["matrix"], float), size))
    out = parts[0]
    for g in parts[1:]:
        out = _combine({"geometry": out, "volume": g}, {}, {"how": "either", "mix": "first"}, ctx)
    for g in parts:  # what each is outside
        for k in g.attribs["detail"]:
            if k.startswith(G.OUTSIDE):
                out.attribs["detail"][k] = np.asarray(g.read("detail", k)).copy()
    return out


def frame_file(text: str, ctx) -> str:
    """A file's name with its #### filled in with the frame."""
    path = os.path.expanduser(str(text).strip().strip('"'))
    if not path:
        raise GeometryError("choose a file")
    n = path.count("#")
    if n and "#" * n in path:
        path = path.replace("#" * n, f"{int(np.floor(ctx.frame + 1e-6)):0{n}d}")
    return path
