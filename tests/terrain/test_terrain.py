# SPDX-License-Identifier: GPL-3.0-or-later
"""The terrain recipe: the same bits in every tile, its stages, materials, scatter, bricks and export (docs/TERRAIN.md). The erosion has its
own tests (test_erosion.py). Small worlds, so the suite stays quick."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.terrain import core
from orrunfx.terrain.core import MATERIALS, Terrain
from orrunfx.terrain.fmath import fatan2, fcos, fexp, flog, fsin
from orrunfx.terrain.metrics import spectrum_band_power
from orrunfx.terrain.scatter import scatter


def _small(seed=5, size=64, **macro) -> Terrain:
    return Terrain({"seed": seed, "size": size}, macro)


def _full(t: Terrain) -> Terrain:
    for s in ({"kind": "erode", "cell": 7.5, "years": 2e4, "steps": 6}, {"kind": "amplify", "wavelength": 60.0, "amplitude": 4.0},
              {"kind": "strata"}, {"kind": "pattern"}, {"kind": "climate", "snow_line": 150.0}, {"kind": "material"}):
        t = t.with_stage(s)
    return t


# -- maths ---------------------------------------------------------------------------------------------------------
def test_bit_stable_maths_match_numpy():
    x = np.linspace(-80, 80, 20001)
    assert np.abs(fsin(x) - np.sin(x)).max() < 1e-10
    assert np.abs(fcos(x) - np.cos(x)).max() < 1e-10
    e = np.linspace(-40, 40, 2001)
    assert np.abs(fexp(e) / np.exp(e) - 1).max() < 1e-13
    v = np.exp(np.linspace(-30, 30, 2001))
    assert np.abs(flog(v) - np.log(v)).max() < 1e-12
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 5000))
    assert np.abs(fatan2(a, b) - np.arctan2(a, b)).max() < 1e-10


def test_point_values_do_not_depend_on_the_array_they_are_in():
    t = _full(_small())
    xs = np.linspace(-500, 500, 37)
    one = np.array([t.height(np.array([x]), np.array([12.5]))[0] for x in xs[:5]])
    many = t.height(xs, np.full_like(xs, 12.5))[:5]
    assert np.array_equal(one, many)


# -- seams -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("step", [3.75, 7.5])
def test_adjacent_tiles_are_bit_exact(step):
    t = _full(_small())
    big = t.raster(-40, -30, 81, 61, step)
    core._SOLVED.clear()
    a = t.raster(-40, -30, 41, 61, step)
    b = t.raster(0, -30, 41, 61, step)
    c = t.raster(-40, 0, 81, 31, step)
    for k in ("height", "slope", "materials", "water", "snow", "area", "wear", "soil"):
        assert np.array_equal(a[k][:, -1], b[k][:, 0], equal_nan=True), k
        assert np.array_equal(np.concatenate([a[k], b[k][:, 1:]], 1), big[k], equal_nan=True), k
        assert np.array_equal(c[k], big[k][30:], equal_nan=True), k


# -- determinism ---------------------------------------------------------------------------------------------
def test_same_recipe_same_bits_other_seed_differs():
    a, b = _small(seed=3), _small(seed=3)
    assert a.key() == b.key()
    M_a = a.solve().height
    core._SOLVED.clear()
    assert np.array_equal(M_a, b.solve().height)
    assert not np.array_equal(M_a, _small(seed=4).solve().height)


# -- constraints ---------------------------------------------------------------------------------------------
def test_river_guide_becomes_the_valley_floor():
    pts = "-800 -300; 0 150; 900 -100"
    t = Terrain({"seed": 5, "size": 72, "cell": 30.0}, {}).with_feature({"kind": "spline", "spline": "river", "points": pts, "width": 90.0,
                                      "soft": 60.0, "depth": 10.0, "grade": 0.004})
    r = t.solve()
    from orrunfx.terrain.shapes import parse_points, densify

    line = densify(parse_points(pts), 10.0)[5:-5]
    gx, gy = r.grid_xy(line[:, 0], line[:, 1])
    ix, iy = np.round(gx).astype(int), np.round(gy).astype(int)
    here = (ix >= 0) & (ix < r.height.shape[1]) & (iy >= 0) & (iy < r.height.shape[0] - 6)
    ix, iy = ix[here], iy[here]
    on = r.log_area[iy, ix]
    assert np.median(on) > np.percentile(r.log_area, 95)
    side = r.height[iy + 6, ix]
    assert np.mean(r.height[iy, ix] < side) > 0.8


def test_ridge_rises_pins_hold_strength_zero_does_nothing():
    base = _small(size=64)
    ridge = base.with_feature({"kind": "spline", "spline": "ridge", "points": "-600 0; 600 0", "width": 150.0,
                               "soft": 200.0, "height": 200.0})
    hb, hr = base.solve().height, ridge.solve().height
    mid = slice(28, 36)
    assert hr[mid, 20:44].mean() > hb[mid, 20:44].mean() + 50.0
    bare = Terrain({"seed": 5, "size": 64, "cell": 30.0}, {"uplift": 0.0})
    mesa = {"kind": "shape", "shape": "mesa", "center": (0.0, 0.0), "radius": 400.0, "height": 150.0, "strength": 0.8}
    stamp, pin = (bare.with_feature({**mesa, "mode": m}).solve() for m in ("stamp", "pin"))
    top = np.s_[36:44, 36:44]  # hard rock stays while the land wears down
    assert pin.wear[top].mean() < 0.5 * stamp.wear[top].mean()
    zero = base.with_feature({"kind": "spline", "spline": "ridge", "points": "-600 0; 600 0", "width": 150.0,
                              "height": 200.0, "strength": 0.0})
    assert np.allclose(zero.solve().height, hb)


# -- phasor ------------------------------------------------------------------------------------------------
def test_ravines_add_band_energy_keep_the_mean_and_run_downhill():
    t = _small(size=64, diffusion=0.1)  # smooth between its valleys, so that the ravines are what the stage added
    amp = t.with_stage({"kind": "amplify", "wavelength": 40.0, "amplitude": 5.0, "octaves": 1})
    a = t.raster(-60, -60, 128, 128, 2.0, surface=False)["height"]
    b = amp.raster(-60, -60, 128, 128, 2.0, surface=False)["height"]
    pa = spectrum_band_power(a, 2.0, 25.0, 60.0)
    pb = spectrum_band_power(b, 2.0, 25.0, 60.0)
    assert pb > 4.0 * pa
    relief = float(a.max() - a.min())
    assert abs(float((b - a).mean())) < 0.01 * relief
    # ravine lines (the gradient of the added pattern runs across them) follow the coarse downslope
    d = b - a
    dy, dx = np.gradient(d)
    gy, gx = np.gradient(a)
    m = (np.hypot(dx, dy) > np.percentile(np.hypot(dx, dy), 60)) & (np.hypot(gx, gy) > np.percentile(np.hypot(gx, gy), 40))
    cos = np.abs(dx * gx + dy * gy)[m] / (np.hypot(dx, dy) * np.hypot(gx, gy))[m]
    assert np.mean(cos) < 0.5  # the pattern varies across the slope, so the ravines run along it


# -- materials -----------------------------------------------------------------------------------------------
def test_material_weights_sum_to_one_snow_above_line_rock_on_steep():
    t = _full(_small())
    R = t.raster(-60, -60, 120, 120, 4.0)
    w = R["materials"]
    assert w.shape[-1] == len(MATERIALS)
    assert np.allclose(w.sum(-1), 1.0)
    # the snow line: put it at the median height with a narrow blend, so both sides of it are well filled
    base = _small()
    line = float(np.median(base.raster(-60, -60, 120, 120, 4.0, surface=False)["height"]))
    S = base.with_stage({"kind": "climate", "snow_line": line, "snow_blend": 10.0}).with_stage({"kind": "material"})
    Q = S.raster(-60, -60, 120, 120, 4.0)
    snow = Q["materials"][..., MATERIALS.index("snow")]
    low = Q["height"] < line - 30.0  # below the line by more than the blend and its jitter
    high = (Q["height"] > line + 30.0) & (Q["slope"] < 35.0)
    assert low.sum() > 200 and high.sum() > 200
    assert snow[low].max() < 1e-6
    assert np.mean(snow[high] > 0.3) > 0.8
    steep = R["slope"] > 45.0
    if steep.any():
        rock = w[..., 0] + w[..., MATERIALS.index("snow")]
        assert np.mean(rock[steep] > 0.5) > 0.8


# -- scatter -------------------------------------------------------------------------------------------------
def test_scatter_is_the_same_from_any_split_and_follows_its_mask():
    t = _full(_small()).with_stage({"kind": "scatter", "spacing": 12.0, "density": 1.0, "material": "rock"})
    full = scatter(t, (-300, -300, 300, 300))
    left = scatter(t, (-300, -300, 0, 300))
    right = scatter(t, (0, -300, 300, 300))
    ids = set(full["id"].tolist())
    assert ids == set(left["id"].tolist()) | set(right["id"].tolist())
    assert len(full["position"]) > 0
    from orrunfx.terrain.scatter import point_layers

    L = point_layers(t, full["position"][:, 0], full["position"][:, 1], 3.0)
    assert np.mean(L["materials"][:, 0] > 0.2) > 0.9
    # a mask: an east-west paint stroke. No point where the mask is 0, about as many per area where it is 1
    m = {"source": "paint", "strokes": "150 0 120 1"}
    plain = _full(_small()).with_stage({"kind": "scatter", "spacing": 12.0, "density": 1.0})
    masked = _full(_small()).with_stage({"kind": "scatter", "spacing": 12.0, "density": 1.0, "mask": m})
    a = scatter(plain, (-300, -300, 300, 300))["position"]
    b = scatter(masked, (-300, -300, 300, 300))["position"]
    d = np.hypot(b[:, 0] - 150.0, b[:, 1])
    assert len(b) > 0 and d.max() <= 120.0
    near = np.hypot(a[:, 0] - 150.0, a[:, 1]) <= 60.0  # the stroke's full-strength core
    assert np.sum(d <= 60.0) == np.sum(near)
    q = full["orient"]
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0)


# -- bricks -------------------------------------------------------------------------------------------------
def test_bricks_hold_the_surface_materials_and_budget():
    from orrunfx.terrain.bricks import FLOW, SPLAT, HeightTile, to_bricks

    t = _full(_small())
    st, R = to_bricks(t, (-200, -200, 200, 200), cell=5.0)
    rng = np.random.default_rng(3)
    xs, ys = rng.uniform(-180, 180, (2, 500))
    h = t.height(xs, ys)
    p = np.stack([xs, ys, h], 1)
    assert np.abs(st.sample_sdf(p)).max() < 0.5 * 5.0
    sp = st.sample(SPLAT, p)
    assert np.allclose(sp.sum(1), 1.0, atol=len(MATERIALS) / 255.0)
    flow = st.sample(FLOW, p).reshape(-1)
    want = np.log10(np.maximum(t.raster(-40, -40, 81, 81, 5.0)["area"], 1.0))
    i, j = np.round((xs + 200) / 5.0).astype(int), np.round((ys + 200) / 5.0).astype(int)
    assert np.median(np.abs(flow - want[j, i])) < 0.25  # u8 over 0..10 plus the half-cell offset of the check
    nb = st.nbytes()
    bricks = sum(len(L.coord) for L in st.levels)
    assert sum(nb.values()) / bricks <= 1536
    tile = st.terrain_tile
    assert isinstance(tile, HeightTile)
    assert np.abs(tile.decode() - R["height"]).max() <= tile.error + 1e-9


# -- export -------------------------------------------------------------------------------------------------
def test_export_tiles_share_edges_and_round_trip(tmp_path):
    from orrunfx.terrain.export import export_tiles, read_exr

    t = _full(_small()).with_stage({"kind": "scatter", "spacing": 20.0, "density": 0.8})
    idx = export_tiles(t, (-120, -120, 120, 120), 32, 4.0, tmp_path, formats=("exr", "png", "obj", "usd"))
    assert len(idx["tiles"]) == 4
    a = read_exr(tmp_path / "tile_000_000.exr")
    b = read_exr(tmp_path / "tile_001_000.exr")
    assert np.array_equal(a["height"][:, -1], b["height"][:, 0])
    for m in idx["tiles"]:
        h = read_exr(tmp_path / f"tile_{m['tile'][0]:03d}_{m['tile'][1]:03d}.exr")["height"]
        assert m["height_min"] <= h.min() and h.max() <= m["height_max"]
    meta = json.loads((tmp_path / "tile_000_000.json").read_text())
    from orrunfx.terrain.images import read_grey

    g = read_grey(tmp_path / "tile_000_000.png")  # 16-bit, scaled to the tile's own height range
    lo, hi = meta["height_min"], meta["height_max"]
    assert g.shape == a["height"].shape and np.abs(lo + g * (hi - lo) - a["height"]).max() <= (hi - lo) / 65535 + 1e-6
    R = t.raster(meta["i0"], meta["j0"], meta["samples"], meta["samples"], 4.0)
    assert np.array_equal(a["height"], R["height"][::-1].astype(np.float32))
    pxr = pytest.importorskip("pxr")
    st = pxr.Usd.Stage.Open(str(tmp_path / "tile_000_000.usda"))
    assert st.GetPrimAtPath("/Terrain/Ground").IsValid()
    mesh = pxr.UsdGeom.Mesh(st.GetPrimAtPath("/Terrain/Ground"))
    assert len(mesh.GetPointsAttr().Get()) == meta["samples"] ** 2
    assert pxr.UsdGeom.PrimvarsAPI(mesh).GetPrimvar("splat_rock").IsDefined()
    inst = pxr.UsdGeom.PointInstancer(st.GetPrimAtPath("/Terrain/Scatter"))
    x0, y0 = meta["origin"]
    size = meta["size_m"]
    want = scatter(t, (x0, y0, x0 + size, y0 + size))
    assert inst and len(want["position"]) > 0
    assert len(inst.GetPositionsAttr().Get()) == len(want["position"]) == len(inst.GetProtoIndicesAttr().Get())


def test_exr_opens_in_openexr(tmp_path):
    OpenEXR = pytest.importorskip("OpenEXR")
    from orrunfx.terrain.export import write_exr

    a = np.random.default_rng(1).random((17, 23)).astype(np.float32)
    write_exr(tmp_path / "h.exr", {"height": a, "splat.rock": a * 2})
    with OpenEXR.File(str(tmp_path / "h.exr")) as f:
        assert np.array_equal(f.channels()["height"].pixels, a)


def test_mask_images_read_back_through_qt(tmp_path):
    from orrunfx.terrain.images import write_png
    from orrunfx.terrain.shapes import load_mask_image

    a8 = (np.arange(48, dtype=np.uint8).reshape(6, 8) * 5).astype(np.uint8)
    a16 = (np.arange(48, dtype=np.uint16).reshape(6, 8) * 1000).astype(np.uint16)
    write_png(tmp_path / "m8.png", a8)
    write_png(tmp_path / "m16.png", a16)
    assert np.allclose(load_mask_image(str(tmp_path / "m8.png")), a8 / 255.0)
    assert np.allclose(load_mask_image(str(tmp_path / "m16.png")), a16 / 65535.0)


def test_uneven_strata_are_continuous_and_leave_even_ones_alone():
    from orrunfx.terrain.core import _strata

    h = np.linspace(0.0, 400.0, 400_001)[None]
    x = y = np.zeros_like(h)
    s = {"spacing": 40.0, "amount": 1.0, "sharpness": 6.0, "warp": 0.0}
    even, off = _strata(h, x, y, s, 3), _strata(h, x, y, {**s, "vary": 0.0}, 3)
    np.testing.assert_array_equal(even, off)
    got = h + _strata(h, x, y, {**s, "vary": 1.0}, 3)
    step = np.diff(got[0])
    assert step.min() > -1e-9 and step.max() < 0.05  # never folds back, never jumps
    steep = np.array([v.max() for v in np.split(step[:400_000], 10)]) / 1e-3
    assert steep.max() > 2 * steep.min()  # some layers stand as walls, others only slope
