"""FR0: the unified-field brick stand-in and the CPU reference intersector (orrunrender.field)."""
from pathlib import Path

import numpy as np
import pytest

from orrunrender import field as F

DATA = Path(__file__).parent / "data"
R = 0.3
CENTRE = np.array([0.01, -0.02, 0.015])
CELL = 1 / 64


def sphere(p):
    return np.linalg.norm(p - CENTRE, axis=1) - R


def sphere_truth(o, d):
    oc = o - CENTRE
    b = np.einsum("ij,ij->i", oc, d)
    c = np.einsum("ij,ij->i", oc, oc) - R * R
    disc = b * b - c
    t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    n = np.zeros_like(o)
    hit = np.isfinite(t)
    n[hit] = (o[hit] + d[hit] * t[hit, None] - CENTRE) / R
    return t, n


@pytest.fixture(scope="module")
def ball():
    return F.from_sdf(sphere, CENTRE - R, CENTRE + R, CELL)


def u0(name):
    z = np.load(DATA / "bricks_u0.npz")
    return {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(name + "/")}


def test_morton_lookup_round_trip(ball):
    lv = ball.levels[0]
    assert np.all(np.diff(lv.key.astype(np.int64)) > 0)  # sorted, unique
    assert np.array_equal(lv.find(lv.coord), np.arange(len(lv)))
    assert np.all(lv.find(lv.coord + np.array([10_000, 0, 0])) == -1)
    assert np.all(F.morton(np.array([[-3, 7, -1]])) != F.morton(np.array([[3, 7, -1]])))


def test_quantisation_within_half_a_step(ball):
    d = np.linspace(-5, 5, 1001) * CELL
    back = ball.dequant(ball.quant(d, 0), 0)
    inside = np.abs(d) <= F.BAND * CELL
    assert np.max(np.abs(back - d)[inside]) <= F.BAND * CELL / 255 + 1e-12
    assert np.allclose(np.abs(back[~inside]), F.BAND * CELL)  # clamped at the band, sign kept
    assert np.all(np.sign(back[~inside]) == np.sign(d[~inside]))


def test_levels_nest_and_top_is_dense(ball):
    for lvl in range(ball.top):
        parents = ball.levels[lvl].coord // 2
        assert np.all(ball.levels[lvl + 1].find(parents) >= 0), "every brick's parent exists"
    top = ball.levels[ball.top].coord
    span = top.max(0) - top.min(0) + 1
    assert len(top) == np.prod(span)


def test_apron_matches_neighbours_and_coarse_fallback(ball):
    lv = ball.levels[0]
    a = ball.apron(0)
    own = ball.corners(0)
    assert np.array_equal(a[:, :8, :8, :8], own)
    nb = lv.find(lv.coord + np.array([1, 0, 0]))
    has = nb >= 0
    assert has.any()
    assert np.array_equal(a[has, 8, :8, :8], own[nb[has], 0, :, :])  # +x face = the neighbour's first layer
    # where the neighbour is absent, the corner comes from the coarser level, which knows the sign
    pos = ball.origin + (lv.coord[~has] * 8 + np.array([8, 4, 4])) * CELL
    assert np.all(np.sign(a[~has, 8, 4, 4]) == np.sign(sphere(pos)))


def test_sample_is_continuous_across_bricks(ball):
    rng = np.random.default_rng(3)
    p = CENTRE + rng.normal(size=(5000, 3)) * R * 0.6
    p = CENTRE + (p - CENTRE) / np.linalg.norm(p - CENTRE, axis=1, keepdims=True) * R
    err = np.abs(ball.sample(p)) / CELL
    assert err.max() < 0.05  # quantisation (0.016 cell) + trilinear error of the curved surface


@pytest.mark.parametrize("level", [0, 1])
def test_sphere_hits_match_analytic(ball, level):
    o, d = F.camera_rays([1.2, -0.9, 0.6], CENTRE, 24, fov_deg=30)
    hit = F.intersect(ball, o, d, level=level)
    t, n = sphere_truth(o, d)
    r = F.compare(hit, t, n, d, ball.cell_at(level))
    assert r["true_hits"] > 150
    assert r["mask_mismatch"] <= 0.005  # at most a grazing ray or two
    assert r["surface_err_cells_max"] < 0.05
    assert r["normal_err_deg_p99"] < 4.0 * (1 + level)  # faceting grows with the cell (radius 19 or 10 cells)
    assert np.all(hit.entering[hit.hit])


def test_ray_from_inside_reports_its_exit(ball):
    o = np.array([CENTRE])
    d = np.array([[0.0, 0.0, 1.0]])
    hit = F.intersect(ball, o, d)
    assert hit.hit[0] and not hit.entering[0]
    assert abs(hit.t[0] - R) < 0.05 * CELL
    assert hit.normal[0, 2] > 0.99  # outward


def test_tmin_tmax_window(ball):
    o, d = F.camera_rays([1.2, -0.9, 0.6], CENTRE, 8, fov_deg=10)
    full = F.intersect(ball, o, d)
    t0 = full.t[full.hit].min()
    short = F.intersect(ball, o, d, tmax=t0 - 1e-3)
    assert not short.hit.any()
    past = F.intersect(ball, o, d, tmin=full.t[full.hit].max() + 1e-3)
    assert np.all(~past.hit | ~past.entering)  # beyond the front hits only exits remain


def test_u0_fixture_round_trips():
    sub = u0("hard")
    bs = F.from_arrays(sub)
    back = F.to_arrays(bs)
    for k, v in back.items():
        assert np.array_equal(np.asarray(v), np.asarray(sub[k])), k


def test_u0_smooth_object():
    sub = u0("smooth")
    bs = F.from_arrays(sub)
    hit = F.intersect(bs, sub["rays.o"], sub["rays.d"])
    r = F.compare(hit, sub["true.t"], sub["true.n"], sub["rays.d"], bs.cell)
    assert r["true_hits"] > 300
    assert r["mask_mismatch"] == 0.0
    assert r["surface_err_cells_max"] < 0.05
    assert r["normal_err_deg_p99"] < 8.0  # the trilinear gradient is faceted at cell scale ...
    p = sub["rays.o"] + sub["rays.d"] * np.where(hit.hit, hit.t, 0)[:, None]
    g = bs.gradient(p[hit.hit])
    smooth = F.FieldHit(hit.t, hit.normal.copy(), hit.brick, hit.cell, hit.entering)
    smooth.normal[hit.hit] = g / np.linalg.norm(g, axis=1, keepdims=True)
    r2 = F.compare(smooth, sub["true.t"], sub["true.n"], sub["rays.d"], bs.cell)
    assert r2["normal_err_deg_p99"] < 2.0  # ... the central-difference normal is not (FR1 picks the default)
    assert r2["normal_err_deg_p99"] < r["normal_err_deg_p99"]


def test_u0_hard_object_rounds_sharp_edges_within_a_cell():
    """Trilinear bricks round a sharp edge by a fraction of a cell: rays that graze an edge by less than about a
    quarter cell miss, and hits near edges sit up to ~0.3 cell off. Flat faces are exact to quantisation."""
    sub = u0("hard")
    bs = F.from_arrays(sub)
    hit = F.intersect(bs, sub["rays.o"], sub["rays.d"])
    r = F.compare(hit, sub["true.t"], sub["true.n"], sub["rays.d"], bs.cell)
    assert r["true_hits"] > 300
    assert r["mask_mismatch"] < 0.02
    assert not (hit.hit & ~np.isfinite(sub["true.t"])).any(), "edges shrink, never grow"
    assert r["t_err_cells_p50"] < 0.03
    assert r["surface_err_cells_max"] < 0.4
