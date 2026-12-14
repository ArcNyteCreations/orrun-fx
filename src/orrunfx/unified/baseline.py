# SPDX-License-Identifier: GPL-3.0-or-later
"""U0: the baseline the unified material field has to beat (docs/UNIFIED_FIELD.md).

One reference object, a field model, is turned into every element kind Orrun FX uses today, with today's own
code: quads and triangles (the narrow-band mesher), splats (splatchar's bound ``SplatSet`` and the compact
``SplatStore``), particles (a ``Geometry`` wire), strands (``hair.Strands`` and their hair Gaussians), gas
voxels (the sparse ``TileGrid``) and the streamed folders on disk (``orrunfx.stream/1``, meshstream, VDB).
For each it records the bytes per element, in memory and on disk, and the seconds each conversion took.

Surface kinds are also given per square centimetre of the object's surface, so they compare at the same
detail. The 8x8x8-cell bricks the surface passes through, at the mesh's own cell, are what U1 would keep for
this object (a tighter band than the one the mesher samples), so ``bricks`` gives, for each surface kind, the bytes per brick voxel at which a brick store costs the
same: that is the break-even U0 hands to U1 as its bytes-per-element target.

Nothing here is used by the app. Run it with ``python -m orrunfx.unified.baseline`` (``--help``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

FORMAT = "orrunfx.unified-baseline/1"
BRICK = 8  # cells per brick side, as the mesher's blocks and the gas tiles
OBJECTS = ("hard", "smooth")


# -- reference objects -----------------------------------------------------------------------------------------
def reference_field(name: str = "hard"):
    """A field model about 1 m across: ``hard`` is a chamfered box with a bore (hard surface), ``smooth`` two
    blended balls (organic)."""
    from ..fields.model import FieldModel

    if name == "hard":
        a = FieldModel.build("a", {"kind": "box", "size": [1.0, 0.6, 0.4], "transform": {"rotate": [0, 0, 17]}})
        c = FieldModel.build("c", {"kind": "cylinder", "radius": 0.12, "height": 1.0,
                                   "transform": {"rotate": [90, 0, 0]}})
        return FieldModel.build("f", {"kind": "subtract", "children": ["a", "c"], "blend": "chamfer",
                                      "radius": 0.03}, [a, c])
    if name == "smooth":
        a = FieldModel.build("a", {"kind": "sphere", "radius": 0.35, "transform": {"translate": [-0.15, 0, 0]}})
        b = FieldModel.build("b", {"kind": "sphere", "radius": 0.25, "transform": {"translate": [0.3, 0.05, 0]}})
        return FieldModel.build("f", {"kind": "union", "children": ["a", "b"], "blend": "smooth",
                                      "radius": 0.08}, [a, b])
    raise ValueError(f"unknown reference object {name!r}; one of {', '.join(OBJECTS)}")


# -- helpers ---------------------------------------------------------------------------------------------------
def _timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t


def geometry_bytes(geo) -> int:
    """Every array a ``Geometry`` holds: attributes, topology and groups."""
    total = geo.vertex_point.nbytes + geo.prim_start.nbytes + geo.prim_closed.nbytes
    for cls in geo.attribs.values():
        total += sum(np.asarray(a).nbytes for a in cls.values())
    for cls in geo.groups.values():
        total += sum(np.asarray(m).nbytes for m in cls.values())
    return int(total)


def folder_bytes(path: Path) -> int:
    return int(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()))


def _arrays_bytes(obj, names) -> int:
    return int(sum(np.asarray(getattr(obj, k)).nbytes for k in names if getattr(obj, k) is not None))


def _quat_z_to(n: np.ndarray) -> np.ndarray:
    """wxyz rotations taking +z to the unit normals ``n`` (as ``splatstore.from_surfels``)."""
    q = np.concatenate([1.0 + n[:, 2:3], -n[:, 1:2], n[:, 0:1], np.zeros((len(n), 1))], axis=1)
    q[q[:, 0] < 1e-9] = (0.0, 1.0, 0.0, 0.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _inside_points(f, n: int, rng) -> np.ndarray:
    """``n`` points uniformly inside the field (rejection sampling in its bounds)."""
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
    out, have = [], 0
    while have < n:
        p = rng.uniform(lo, hi, size=(max(4 * (n - have), 1024), 3))
        p = p[f.distance(p) < 0.0]
        out.append(p)
        have += len(p)
    return np.concatenate(out)[:n]


class _Report:
    def __init__(self):
        self.rows: list[dict] = []
        self.conversions: list[dict] = []

    def row(self, kind: str, form: str, elements: int, nbytes: int, where: str = "memory", note: str = "",
            element: str = "", area_cm2: float | None = None) -> dict:
        r = {"kind": kind, "form": form, "element": element or kind, "elements": int(elements),
             "bytes": int(nbytes), "bytes_per_element": nbytes / max(int(elements), 1), "where": where,
             "note": note}
        if area_cm2:
            r["bytes_per_cm2"] = nbytes / area_cm2
        self.rows.append(r)
        return r

    def conv(self, src: str, dst: str, seconds: float, elements: int, note: str = "") -> None:
        self.conversions.append({"from": src, "to": dst, "seconds": float(seconds), "elements": int(elements),
                                 "ns_per_element": 1e9 * seconds / max(int(elements), 1), "note": note})


# -- the measurement ------------------------------------------------------------------------------------------
def measure(obj: str = "hard", resolution: int = 256, particles: int = 1_000_000, fibres: int = 20_000,
            fibre_points: int = 16, gas_cell: int = 4, folder: str | Path | None = None, seed: int = 0) -> dict:
    """Measure every element kind made from reference object ``obj`` meshed at ``resolution`` cells along its
    longest side. ``particles`` points fill it, ``fibres`` strands of ``fibre_points`` points grow from its
    surface, gas voxels are ``gas_cell`` mesh cells wide. Streamed folders go to ``folder`` (default a temporary
    folder, removed afterwards). Returns a JSON-ready dict (``FORMAT``)."""
    if min(resolution, particles, fibres, fibre_points - 1, gas_cell) < 1:
        raise ValueError("resolution, particles, fibres and gas_cell must be at least 1, fibre_points at least 2")
    if folder is None:
        with tempfile.TemporaryDirectory(prefix="orrunfx-u0-") as tmp:
            return measure(obj, resolution, particles, fibres, fibre_points, gas_cell, tmp, seed)
    from splatchar.splats import SplatSet, bind, pose

    from ..core import meshstream, native, stream
    from ..core.geometry import Geometry
    from ..core.lod import HAIR_KIND
    from ..core.splatstore import SplatStore
    from ..fields.mesh import mesh_field, split_quads
    from ..hair.splats import fibre_gaussians
    from ..hair.strands import Strands

    folder = Path(folder)
    rng = np.random.default_rng(seed)
    rep = _Report()
    f = reference_field(obj)
    lo, hi = (np.asarray(b, np.float64) for b in f.bounds())

    # field -> quads (narrow-band dual contouring); its 8^3 blocks near the surface are U1's bricks
    stats: dict = {}
    (V, Q, cell, N), t = _timed(mesh_field, f.distance, f.gradient, lo, hi, resolution, lipschitz=f.lipschitz(),
                                stats=stats, normals=True)
    rep.conv("field", "quads", t, len(Q), "narrow-band mesher, exact normals")
    T, t = _timed(split_quads, Q, V, normals=N)
    rep.conv("quads", "triangles", t, len(T))
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    cr = np.cross(e1, e2)
    tri_area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = tri_area > 1e-6 * cell * cell  # sliver-free: a zero-area triangle has no frame to bind a splat to
    T, cr, tri_area = T[keep], cr[keep], tri_area[keep]
    area_cm2 = float(tri_area.sum()) * 1e4
    tri_n = cr / np.maximum(2.0 * tri_area, 1e-30)[:, None]

    geo, t = _timed(Geometry.from_polys, V, Q)
    geo.set_attrib("point", "N", N)
    rep.conv("quads", "Geometry wire", t, len(Q))
    gb = geometry_bytes(geo)
    rep.row("quads", "Geometry wire (P, N float64; int64 topology)", len(Q), gb, area_cm2=area_cm2,
            element="quad", note=f"{len(V)} points, {gb / len(V):.0f} B per point")
    tgeo = Geometry.from_polys(V, T)
    rep.row("triangles", "Geometry wire (P float64; int64 topology)", len(T), geometry_bytes(tgeo),
            area_cm2=area_cm2, element="triangle")
    ms_dir = folder / "meshstream"
    _, t = _timed(meshstream.build, tgeo, folder=ms_dir, _open=False)
    rep.conv("triangles", "meshstream folder", t, len(T), "streamed mesh LOD, all levels")
    rep.row("triangles", "meshstream folder (all LOD levels)", len(T), folder_bytes(ms_dir), "disk",
            area_cm2=area_cm2, element="triangle")
    del geo, tgeo

    # mesh -> splats: one surfel per triangle, at its centroid, facing its normal, covering its area
    cen = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3.0
    sigma = np.sqrt(tri_area / np.pi)
    rot = _quat_z_to(tri_n)
    scale = np.column_stack([sigma, sigma, np.zeros_like(sigma)])
    albedo = np.clip(0.5 + 0.1 * rng.standard_normal((len(T), 3)), 0, 1)
    opacity = np.ones(len(T))
    ss, t = _timed(bind, V, T, cen, rot, scale, opacity, albedo, roughness=np.full(len(T), 0.5),
                   specular=np.full(len(T), 0.5), normal=np.tile([0.0, 0.0, 1.0], (len(T), 1)))
    rep.conv("triangles", "bound splats (splatchar SplatSet)", t, len(T), "bind, one splat per triangle")
    ss_bytes = _arrays_bytes(ss, [k for k in SplatSet.__dataclass_fields__ if k not in ("kernel", "extra")])
    rep.row("splats", "splatchar SplatSet (bound, float64)", len(ss), ss_bytes, area_cm2=area_cm2, element="splat")
    _, t = _timed(pose, V, V, ss)
    rep.conv("bound splats", "world splats (pose)", t, len(ss), "per frame for skin")
    del ss
    for pos in ("f32", "q16"):
        st, t = _timed(SplatStore.pack, cen, scale, rot, albedo, opacity, positions=pos)
        rep.conv("world splats", f"SplatStore {pos}", t, len(st))
        rep.row("splats", f"SplatStore ({pos} positions)", len(st), st.nbytes, area_cm2=area_cm2,
                element="splat")
    del st
    sp_dir = folder / "splats"
    _, t = _timed(stream.build_splats, cen.astype(np.float32), scale.astype(np.float32), rot.astype(np.float32),
                  albedo.astype(np.float32), opacity.astype(np.float32), folder=sp_dir, _open=False)
    rep.conv("world splats", "splat stream folder", t, len(cen), "orrunfx.stream/1, all LOD levels")
    rep.row("splats", "orrunfx.stream/1 splat folder (all LOD levels)", len(cen), folder_bytes(sp_dir), "disk",
            area_cm2=area_cm2, element="splat")

    # field -> particles: a Geometry wire as particle sims hand it on
    P, t = _timed(_inside_points, f, particles, rng)
    rep.conv("field", "particles (fill)", t, len(P), "rejection sampling of the field")
    pg = Geometry.from_points(P)
    pg.set_attrib("point", "v", np.zeros((len(P), 3)))
    pg.set_attrib("point", "pscale", np.full(len(P), cell))
    pg.set_attrib("point", "Cd", np.full((len(P), 3), 0.5))
    pg.set_attrib("point", "age", np.zeros(len(P)))
    pg.set_attrib("point", "id", np.arange(len(P), dtype=np.int64), type="int")
    rep.row("particles", "Geometry wire (P, v, Cd, pscale, age float64; id int64)", len(P), geometry_bytes(pg),
            element="particle")
    del pg
    pt_dir = folder / "points"
    _, t = _timed(stream.build, P, radius=cell, folder=pt_dir, attrs={"Cd": np.full((len(P), 3), 0.5)},
                  _open=False)
    rep.conv("particles", "point stream folder", t, len(P), "orrunfx.stream/1 with Cd, all LOD levels")
    rep.row("particles", "orrunfx.stream/1 point folder (Cd, all LOD levels)", len(P), folder_bytes(pt_dir),
            "disk", element="particle")
    del P

    # surface -> strands: straight fibres along the normal from random triangle centroids, then hair Gaussians
    pick = rng.choice(len(T), size=min(fibres, len(T)), replace=False)
    S, n = len(pick), int(fibre_points)
    along = np.linspace(0.0, 0.02, n)
    pts = (cen[pick][:, None, :] + along[None, :, None] * tri_n[pick][:, None, :]).reshape(-1, 3)
    strands = Strands(points=pts.astype(np.float32), counts=np.full(S, n, np.int32),
                      width=np.tile(np.linspace(40e-6, 10e-6, n), S).astype(np.float32),
                      normal=np.repeat(_any_perp(tri_n[pick]), n, axis=0).astype(np.float32),
                      kind=np.full(S, "hair", dtype=object), root_tri=np.full((S, 3), -1, np.int64),
                      root_uvw=np.zeros((S, 3), np.float32), ids=np.arange(S, dtype=np.int64))
    per_point = sum(a.nbytes for a in (strands.points, strands.width, strands.normal)) / len(pts)
    rep.row("strands", "hair.Strands (float32 points, per fibre ids)", S, strands.nbytes, element="fibre",
            note=f"{n} points per fibre: {per_point:.0f} B per point + {strands.nbytes / S - n * per_point:.0f} B "
                 "per fibre (kind counted as pointers)")
    hs, t = _timed(fibre_gaussians, strands)
    rep.conv("strands", "hair Gaussians", t, len(hs), "one per segment")
    rep.row("strands", "HairSplats (one Gaussian per segment)", len(hs), hs.nbytes, element="hair Gaussian")
    hst, t = _timed(SplatStore.pack, hs.positions, hs.scales, hs.rotations, hs.albedos, hs.opacities,
                    kind=np.full(len(hs), HAIR_KIND), hair=hs.hair)
    rep.conv("hair Gaussians", "SplatStore hair block", t, len(hs))
    rep.row("strands", "SplatStore hair block (f32 positions)", len(hs), hst.nbytes, element="hair Gaussian")
    del strands, hs, hst

    # field -> gas: the sparse tile grid over the object's inside, then a VDB file
    gas = _gas(f, lo, hi, cell * gas_cell, rep)

    # bricks: 8^3-cell blocks the surface passes through, at the same cell (the mesher samples a wider band)
    nb = np.maximum(np.ceil((hi - lo) / cell / BRICK - 1e-9).astype(np.int64), 1)
    bi = _cells(nb)
    d = f.distance(lo + (bi + 0.5) * BRICK * cell)
    bricks = int(np.count_nonzero(np.abs(d) <= f.lipschitz() * 0.5 * np.sqrt(3) * BRICK * cell))
    voxels = bricks * BRICK**3
    surface = [r for r in rep.rows if "bytes_per_cm2" in r]
    brick = {"cell_m": cell, "bricks": bricks, "voxels": voxels, "voxels_per_cm2": voxels / area_cm2,
             "quads_per_brick": len(Q) / bricks, "mesher_band_bricks": int(stats["blocks_near"]),
             "band": "bricks whose centre is within half a brick diagonal of the surface",
             "break_even_bytes_per_voxel": {f"{r['kind']}: {r['form']}": r["bytes"] / voxels for r in surface},
             "break_even_bytes_per_brick": {f"{r['kind']}: {r['form']}": r["bytes"] / bricks for r in surface}}
    return {"format": FORMAT, "object": obj, "resolution": int(resolution), "cell_m": cell,
            "area_cm2": area_cm2, "quads": len(Q), "triangles": len(T), "rows": rep.rows,
            "conversions": rep.conversions, "gas": gas, "bricks": brick,
            "machine": {"cpus": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "native_core": bool(native.available()), "gpu": False}}


def _cells(shape) -> np.ndarray:
    """(n, 3) int64 coordinates of every cell of a 3D grid, C order."""
    return np.argwhere(np.ones(tuple(int(k) for k in shape), dtype=bool)).astype(np.int64)


def _any_perp(n: np.ndarray) -> np.ndarray:
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    p = np.cross(n, a)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _gas(f, lo, hi, dx: float, rep: _Report) -> dict:
    import warp as wp

    setattr(wp.config, "quiet", True)  # noqa: B010 (warp.config has no stubs)
    from ..gas.grid import TILE, TILE_VOXELS
    from ..gas.solver import GasSettings, GasSolver
    from ..gas.vdb import grids_from_tilegrid, vdb_bytes

    pad = 2 * TILE * dx
    sol, t = _timed(GasSolver, GasSettings(lo=tuple(lo - pad), hi=tuple(hi + pad), dx=dx, closed=0), device="cpu")
    g = sol.grid
    tiles = _cells(g.tiles_shape)
    centre = g.origin + (tiles + 0.5) * TILE * dx
    tiles = tiles[f.distance(centre) < f.lipschitz() * 0.5 * np.sqrt(3) * TILE * dx]  # tiles touching the inside
    _, t2 = _timed(g.set_tiles, tiles.astype(np.int32))
    nvox = g.n_active * TILE_VOXELS
    rep.conv("field", "gas tiles (activate)", t + t2, nvox, "solver setup + set_tiles")
    vox = np.stack(np.meshgrid(*[np.arange(TILE)] * 3, indexing="ij"), -1).reshape(-1, 3)
    p = g.origin + ((g.active_tiles()[:, None, :] * TILE + vox[None]) + 0.5).reshape(-1, 3) * dx
    dens, t = _timed(lambda: np.clip(-f.distance(p) / dx, 0.0, 1.0).astype(np.float32))
    rep.conv("field", "gas density (sample)", t, nvox)
    # a plume-like state, so the VDB writer keeps what a real frame would: smoke, heat and a swirl where it is
    swirl = np.column_stack([-(p[:, 1] - p[:, 1].mean()), p[:, 0] - p[:, 0].mean(), np.ones(nvox)]) * dens[:, None]
    for name, values in (("density", dens), ("temperature", (293.15 + 400.0 * dens).astype(np.float32)),
                         ("u", swirl[:, 0]), ("v", swirl[:, 1]), ("w", swirl[:, 2])):
        arr = g.fields[name].numpy().reshape(-1, TILE_VOXELS)
        # g._active: the slot of each active tile, in active_tiles() order
        arr[g._active] = np.asarray(values, np.float32).reshape(-1, TILE_VOXELS)
        g.fields[name].assign(arr.reshape(-1))
    fields = sorted(g.fields)  # before the VDB export adds its scratch field
    per_voxel = sum(wp.types.type_size_in_bytes(a.dtype) for a in g.fields.values())
    allocated = sum(a.size * wp.types.type_size_in_bytes(a.dtype) for a in g.fields.values())
    rep.row("gas", f"TileGrid solver state ({len(g.fields)} fields)", nvox, per_voxel * nvox, element="voxel",
            note=f"{allocated / nvox:.0f} B per active voxel allocated with slack; index {g.index_bytes()} B")
    grids = grids_from_tilegrid(g, {"density": "density", "temperature": "temperature", "velocity": "vel"})
    data, t = _timed(vdb_bytes, grids)
    rep.conv("gas tiles", "VDB (density, temperature, vel)", t, nvox)
    rep.row("gas", "VDB file (density, temperature, vec3 vel)", nvox, len(data), "disk", element="voxel")
    return {"dx_m": dx, "active_tiles": int(g.n_active), "active_voxels": int(nvox), "fields": fields}


# -- output -----------------------------------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def markdown(result: dict) -> str:
    """Tables for docs/UNIFIED_FIELD.md."""
    m = result["machine"]
    out = [f"Object `{result['object']}`, {result['resolution']} cells across (cell {1e3 * result['cell_m']:.2f} mm), "
           f"surface {result['area_cm2']:,.0f} cm2, {result['quads']:,} quads; "
           f"gas voxels {1e3 * result['gas']['dx_m']:.1f} mm. "
           f"{m['cpus']} CPUs, no GPU, "
           f"native core {'on' if m['native_core'] else 'off'}.", "",
           "| Kind | Form | Where | Elements | B per element | B per cm2 |", "|---|---|---|---:|---:|---:|"]
    for r in result["rows"]:
        cm2 = _fmt(r["bytes_per_cm2"]) if "bytes_per_cm2" in r else ""
        out.append(f"| {r['kind']} | {r['form']} | {r['where']} | {r['elements']:,} {r['element']}s | "
                   f"{_fmt(r['bytes_per_element'])} | {cm2} |")
    out += ["", "| From | To | Elements | Seconds | ns per element |", "|---|---|---:|---:|---:|"]
    for c in result["conversions"]:
        out.append(f"| {c['from']} | {c['to']} | {c['elements']:,} | {c['seconds']:.3f} | "
                   f"{_fmt(c['ns_per_element'])} |")
    b = result["bricks"]
    out += ["", f"Bricks at the same cell: {b['bricks']:,} of 8x8x8 = {b['voxels']:,} voxels "
                f"({_fmt(b['voxels_per_cm2'])} per cm2 of surface, {_fmt(b['quads_per_brick'])} quads per brick).", "",
            "| Today's surface form | Brick store costs the same at: B per brick | B per voxel |", "|---|---:|---:|"]
    for k, v in b["break_even_bytes_per_voxel"].items():
        out.append(f"| {k} | {_fmt(b['break_even_bytes_per_brick'][k])} | {_fmt(v)} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.baseline", description=__doc__.split("\n\n")[0])
    ap.add_argument("--object", choices=OBJECTS, default="hard")
    ap.add_argument("--resolution", type=int, default=256, help="mesh cells along the longest side")
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--fibres", type=int, default=20_000)
    ap.add_argument("--gas-cell", type=int, default=4, help="gas voxel size in mesh cells")
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--markdown", action="store_true", help="print the tables")
    a = ap.parse_args(argv)
    result = measure(a.object, a.resolution, a.particles, a.fibres, gas_cell=a.gas_cell)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(markdown(result) if a.markdown else json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
