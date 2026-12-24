# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain built with its real surface: displacement that is geometry, rings without seams, cliffs without holes, rocks on
the ground, and detail along the camera's way (docs/plans/rocks-and-ground.md, acceptance)."""

from __future__ import annotations

import copy
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.core import native
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import Engine
from orrunfx.fields import ground as FG
from orrunfx.terrain import cliffs as TC
from orrunfx.terrain import focus as TF
from orrunfx.terrain import ground as TG
from orrunfx.terrain import patterns as PT
from orrunfx.terrain import presets as TP
from orrunfx.terrain.core import Terrain
from orrunfx.terrain.images import write_png
from orrunfx.terrain.scatter import point_layers

SCENES = Path(__file__).resolve().parents[1] / "data" / "scenes"
HERE = (-864.0, 40.0)  # a steep wall of the mesas preset


@pytest.fixture(scope="module")
def hills():
    return Terrain({"seed": 3, "size": 64, "cell": 30.0}, {"steps": 6, "thermal_iterations": 2}).with_stage(
        {"kind": "material", "rock_slope": 25.0, "grass_line": 1900.0, "sand": 1.0, "grass": 0.3})


@pytest.fixture(scope="module")
def mesas():
    return TP.preset("mesas").with_stage({"kind": "cliffs", "rock": "sandstone", "block": 4.0, "slope": 38.0})


def _built(t, box=(-16.0, -16.0, 16.0, 16.0), cell=1.0, rocks=(), **kw):
    kw.setdefault("layers", FG.layers_of(TG.surfaces(t)))
    return TG.build(t, box, cell, TG.GroundSpec(**{"path": [([[0.3, 0.2]], 0.0)], "near": 0.0625, "radius": 2.0, **kw}), rocks=rocks)


def _top(st, x, y, lo, hi):
    """The highest place the surface of one store crosses above each (x, y)."""
    z = np.arange(hi, lo, -st.cell)
    P = np.stack([np.repeat(x, len(z)), np.repeat(y, len(z)), np.tile(z, len(x))], 1)
    d = st.distance(P).reshape(len(x), -1)
    i = np.argmax(d < 0, 1)
    r = np.arange(len(x))
    a, b = d[r, np.maximum(i - 1, 0)], d[r, i]
    return z[np.maximum(i - 1, 0)] - st.cell * a / np.where(a > b, a - b, 1.0)


def open_sides(st) -> int:
    """Sides of finest bricks the surface runs out of, up, down or into a neighbour column the store holds, with no brick."""
    L = st.levels[0]
    have = {tuple(c) for c in L.coord.tolist()}
    cols = {c[:2] for c in have}
    q = np.asarray(L.sdf).reshape(-1, 8, 8, 8) < 128
    n = 0
    for ax in range(3):
        for step, end in ((1, 7), (-1, 0)):
            f = np.take(q, end, 3 - ax).reshape(len(q), -1)
            for i in np.nonzero(f.any(1) & ~f.all(1))[0]:
                c = L.coord[i].tolist()
                c[ax] += step
                n += tuple(c[:2]) in cols and tuple(c) not in have
    return n


def test_the_app_and_the_renderer_know_the_same_surfaces():
    from orrunfx.look.ground import MATERIALS

    assert set(FG.MATERIALS) == set(MATERIALS)


def test_displacement_is_geometry_and_brick_heights_are_base_plus_texture(hills):
    """The bricks' own surface is the bare ground plus the texture's height, to half a cell."""
    c = 1 / 64
    deep, flat = _built(hills, near=c, radius=1.0), _built(hills, near=c, radius=1.0, layers=FG.layers_of(TG.surfaces(hills), height=0.0), depth=0.0)
    r = np.random.default_rng(0)
    x, y = r.uniform(-0.2, 0.6, 400), r.uniform(-0.2, 0.6, 400)
    a, b = deep.refs[0], flat.refs[0]
    assert a.cell == c
    h = TG.reader(hills, c)(x, y)
    ta, tb = (_top(s, x, y, h.min() - 0.6, h.max() + 0.6) for s in (a, b))
    raised = ta - tb
    assert raised.std() > 0.008  # stones stand out of the ground
    sh = TG.Sheet(hills, TG.GroundSpec(path=[([[0.3, 0.2]], 0.0)], near=c, radius=1.0,
                                       layers=FG.layers_of(TG.surfaces(hills))), [c * 2**k for k in range(7)])
    F = sh.fields(0, -32, -32, 64, 64)
    i, j = np.meshgrid(np.arange(-16, 17), np.arange(-16, 17))
    want = (F["h"] + F["D"] / F["nz"])[j + 32, i + 32].ravel()
    got = _top(a, i.ravel() * c, j.ravel() * c, want.min() - 0.3, want.max() + 0.3)
    assert np.quantile(np.abs(got - want), 0.95) < 0.5 * c


def test_displaced_stones_change_the_outline_the_shadows_and_what_rests_on_them(hills):
    """Seen and lit at a grazing angle: only real geometry does this, a bump effect leaves all three as they were."""
    c, n = 1 / 64, 64
    kw = {"near": c, "radius": 1.0, "relief": 0.0, "patches": 0.0}
    deep = _built(hills, **kw).refs[0]
    flat = _built(hills, depth=0.0, **kw).refs[0]
    x, y = (v.ravel() for v in np.meshgrid(-0.2 + np.arange(n) * c, -0.3 + np.arange(n) * c))
    h = TG.reader(hills, c)(x, y)
    a, b = (_top(s, x, y, h.min() - 0.4, h.max() + 0.4).reshape(n, n) for s in (deep, flat))
    plane = np.linalg.lstsq(np.c_[x, y, np.ones(n * n)], b.ravel(), rcond=None)[0]
    a, b = (v - (np.c_[x, y, np.ones(n * n)] @ plane).reshape(n, n) for v in (a, b))  # along the slope of the ground
    sky = [np.degrees(np.arctan2((v - 0.05).max(0), 1.0)) for v in (a, b)]  # eye 5 cm up, one angle a column
    assert (sky[0] - sky[1]).std() > 0.2
    sun = np.tan(np.radians(8.0)) * c * np.arange(n)[:, None]
    dark = [(np.maximum.accumulate(v + sun, 0) > v + sun + 1e-3).mean() for v in (a, b)]  # the sun comes along y, 8 degrees up
    assert dark[0] > dark[1] + 0.1
    r = 0.08  # a ball let down onto the ground
    k = int(r / c)
    i, j = np.mgrid[-k:k + 1, -k:k + 1]
    in_ = (i * i + j * j) * c * c < r * r
    lift = np.sqrt(r * r - (i * i + j * j)[in_] * c * c) - r
    rests = [[], []]
    for v, out in zip((a, b), rests, strict=True):
        for ci in range(k, n - k, 6):
            for cj in range(k, n - k, 6):
                under = v[ci + i[in_], cj + j[in_]]
                out.append(under[np.argmax(under + lift)] - np.median(under))  # how proud the spot that carries it stands
    assert np.mean(np.array(rests[0]) > 0) > 0.95  # on the raised stones, not on the ground between them
    assert np.mean(rests[0]) > 3 * abs(np.mean(rests[1]))


def test_no_ray_slips_between_the_rings(hills):
    st = _built(hills, near=0.125, radius=3.0)
    r = np.random.default_rng(5)
    n = 600
    R = 3.0 * 2.0 ** r.integers(0, 3, n) + r.uniform(-1, 1, n)
    a, b, tilt = r.uniform(0, 2 * np.pi, n), r.uniform(0, 2 * np.pi, n), np.radians(r.uniform(15, 80, n))
    x, y = 0.3 + R * np.cos(a), 0.2 + R * np.sin(a)
    d = np.stack([np.cos(tilt) * np.cos(b), np.cos(tilt) * np.sin(b), -np.sin(tilt)], 1)
    end = np.stack([x, y, TG.reader(hills, 0.125)(x, y) - 1.0], 1)  # a metre under the ground, at a ring's border
    p, go = end - d * (3.0 / np.sin(tilt))[:, None], np.ones(n, bool)
    left = 3.0 / np.sin(tilt)
    for _ in range(400):
        s = st.distance(p[go])
        step = np.maximum(s / st.lipschitz, 0.02)
        k = np.nonzero(go)[0]
        p[k] += d[k] * step[:, None]
        left[k] -= step
        assert (left[k] > 0).all()  # got through
        go[k[s < 0.01]] = False
        if not go.any():
            break
    assert not go.any()


def test_rings_meet_without_a_step_and_without_holes(hills):
    st = _built(hills, near=0.125, radius=3.0)
    rings = st.refs
    assert [r.cell for r in rings] == [0.125, 0.25, 0.5, 1.0]
    assert all(open_sides(r) == 0 for r in rings)
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    for k in range(3):
        R = 3.0 * 2**k - 0.75 * 8 * rings[k].cell  # inside the strip both rings hold
        x, y = 0.3 + R * np.cos(a), 0.2 + R * np.sin(a)
        h = TG.reader(hills, 0.25)(x, y)
        both = [_top(s, x, y, h.min() - 2, h.max() + 2) for s in (rings[k], rings[k + 1])]
        assert np.abs(both[0] - both[1]).max() < 0.5 * rings[k + 1].cell


@pytest.mark.skipif(not native.has("cliff_cut"), reason="needs the compiled core (its CI job runs this): minutes with the twins")
def test_cliffs_are_cut_only_where_it_is_steep_and_have_no_holes(mesas):
    from scipy.ndimage import maximum_filter, minimum_filter

    x, y = HERE
    box = (x - 48, y - 48, x + 48, y + 48)
    spec = {"path": [([[x, y]], 0.0)], "near": 0.5, "radius": 200.0}
    st = _built(mesas, box, 1.0, **spec)
    ref = st.refs[0]
    assert ref.cell == 0.5 and open_sides(ref) == 0
    assert ref.lipschitz >= ref.measured_slope()
    # overhangs: some columns cross the surface more than once
    gx, gy = np.meshgrid(np.arange(x - 44, x + 44, 2.0), np.arange(y - 44, y + 44, 2.0))
    gx, gy = gx.ravel(), gy.ravel()
    h = TG.reader(mesas, 0.25)(gx, gy)
    z = np.arange(h.min() - 4, h.max() + 6, 0.25)
    d = ref.distance(np.stack([np.repeat(gx, len(z)), np.repeat(gy, len(z)), np.tile(z, len(gx))], 1)).reshape(len(gx), -1)
    turns = (np.diff((d < 0).astype(int), axis=1) != 0).sum(1)
    assert (turns > 1).mean() > 0.01
    # level ground is left as it was
    e = 2.0
    slope = np.degrees(np.arctan(np.hypot(TG.reader(mesas, 0.25)(gx + e, gy) - TG.reader(mesas, 0.25)(gx - e, gy),
                                          TG.reader(mesas, 0.25)(gx, gy + e) - TG.reader(mesas, 0.25)(gx, gy - e)) / (2 * e)))
    plain = _built(TP.preset("mesas"), box, 1.0, **spec).refs[0]
    skin = TC.Cliffs(mesas, mesas.stages[-1]).skin(box)
    p = np.stack([gx, gy, h], 1)
    level = skin.at(p)[:, 5] <= 0
    steep = level & (slope >= 45)  # only at a wall's foot, where a cut would leave a fin of ground standing before it
    assert level.any() and steep.sum() < 0.1 * (slope >= 45).sum()
    H = h.reshape(44, 44)
    low, high = (f(H, 9).ravel() for f in (minimum_filter, maximum_filter))
    assert ((h - low) / (high - low))[steep].max() < 0.5
    lo, hi = h.min() - 4, h.max() + 6
    calm = level & (slope < 20)
    np.testing.assert_allclose(_top(ref, gx[calm], gy[calm], lo, hi), _top(plain, gx[calm], gy[calm], lo, hi), atol=0.25)


@pytest.mark.skipif(not native.has("cliff_cut"), reason="needs the compiled core (its CI job runs this): minutes with the twins")
def test_cracks_of_whole_cliffs_are_shape_on_the_faces_and_leave_no_holes(mesas):
    x, y = HERE
    box, spec = (x - 40, y - 40, x + 40, y + 40), {"path": [([[x, y]], 0.0)], "near": 0.5, "radius": 200.0}
    rock, *rest = FG.layers_of(TG.surfaces(mesas))
    plain = _built(mesas, box, 1.0, **spec).refs[0]
    ref = _built(mesas, box, 1.0, layers=(FG.cragged(rock, 1.0), *rest), **spec).refs[0]
    assert open_sides(ref) == 0 and ref.lipschitz >= ref.measured_slope()
    # points on the plain cliff's faces lie this far in or out of the cracked one
    p = np.random.default_rng(0).uniform((x - 36, y - 36), (x + 36, y + 36), (4000, 2))
    h = TG.reader(mesas, 0.25)(p[:, 0], p[:, 1])
    p = np.c_[np.repeat(p, 20, 0), np.repeat(h, 20) + np.tile(np.linspace(-6, 2, 20), len(p))]
    face = np.stack([plain.distance(p + e) - plain.distance(p - e) for e in 0.5 * np.eye(3)], 1)
    n = face / np.maximum(np.linalg.norm(face, axis=1), 1e-9)[:, None]
    cut = TC.Cliffs(mesas, mesas.stages[-1]).skin(box).at(p)[:, 5]
    p = p[(np.abs(plain.distance(p)) < 0.15) & (np.abs(n[:, 2]) < 0.4) & (cut > 0.9)]
    d = ref.distance(p) - plain.distance(p)
    assert len(p) > 100 and 0.05 < d.std() < 0.6
    assert np.abs(d).max() < 2 * FG.cragged(rock, 1.0).span + 0.5


def test_bare_rock_between_the_cliffs_is_cracked_too_and_grass_is_not(hills):
    layers = FG.layers_of(TG.surfaces(hills))
    cragged = (FG.cragged(layers[0], 1.0), *layers[1:])
    assert cragged[0].crag and FG.cragged(layers[4], 1.0) == layers[4]  # sand does not crack
    x, y = (v.ravel() for v in np.meshgrid(*[np.linspace(-400, 400, 80)] * 2))
    a, b = (TG.Sheet(hills, TG.GroundSpec(layers=la), [0.25]).stand(x, y)[0] for la in (layers, cragged))
    rock = point_layers(hills, x, y, 0.25)["materials"][:, 0]
    assert (rock == 0).any() and (rock > 0.5).any()
    np.testing.assert_allclose(a[rock == 0], b[rock == 0], atol=1e-6)
    assert np.abs(a - b)[rock > 0.5].max() > 0.1


def test_a_file_from_before_cliff_detail_keeps_its_look():
    g = G.Graph()
    g.add_node("terrain_to_field", "ground")
    assert g.nodes["ground"]["params"]["crags"] == g.nodes["ground"]["params"]["stones"] == 1.0
    d = copy.deepcopy(g.data)
    for k in ("crags", "crags_size", "stones"):
        del d["nodes"]["ground"]["params"][k]
    old = G.Graph(d)
    old.validate()
    assert old.nodes["ground"]["params"]["crags"] == old.nodes["ground"]["params"]["stones"] == 0.0


def test_stones_gather_at_the_foot_of_cliffs(mesas):
    from orrunfx.terrain.scatter import point_layers

    x, y = (v.ravel() for v in np.meshgrid(HERE[0] + np.arange(-60, 60, 0.7), HERE[1] + np.arange(-60, 60, 0.7)))
    sh, bare = (TG.Sheet(mesas, TG.GroundSpec(stones=s), [0.25]) for s in (1.0, 0.0))
    assert bare.stones is None
    bank = sh.stones.bank(x, y)
    assert 0.02 < (bank > 0.2).mean() < 0.6
    up = sh.stand(x, y)[0] - bare.stand(x, y)[0]
    assert np.abs(up[bank == 0]).max() < 1e-9 and up.min() > -1e-9 and 0.2 < up.max() < sh.cliffs.small
    # a wall stands over every spot of it, and it is not on one
    r = 1.7 * sh.stones.wide
    on = np.flatnonzero(bank > 0.2)[::40]
    h = TG.reader(mesas, 0.25)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    round_ = np.max([h(x[on] + q * r * np.cos(t), y[on] + q * r * np.sin(t)) for t in a for q in (0.4, 0.7, 1.0)], axis=0)
    assert (round_ - h(x[on], y[on]) > 0.3 * sh.cliffs.small).all()
    assert point_layers(mesas, x[on], y[on], 1.0)["slope"].max() < 60
    # the same however it is asked
    again = TG.Sheet(mesas, TG.GroundSpec(), [0.25]).stones
    np.testing.assert_array_equal(again.bank(x[::-7], y[::-7]), bank[::-7])
    X, Y = np.meshgrid(HERE[0] + np.arange(0, 20, 0.25), HERE[1] + np.arange(0, 20, 0.25))
    got = sh.stones.lay(X, Y, 0.25)
    if got is not None:
        part = again.lay(X[10:30, 5:40], Y[10:30, 5:40], 0.25)
        np.testing.assert_array_equal(part[0], got[0][10:30, 5:40])


def test_things_stand_on_the_built_bank(mesas):
    """``stand`` has the bank as the bricks have it, the bare rock's cracks under it included."""
    from orrunfx.terrain.scatter import point_layers

    layers = FG.layers_of(TG.surfaces(mesas))
    spec = TG.GroundSpec(layers=(FG.cragged(layers[0], 1.0), *layers[1:]))
    sh = TG.Sheet(mesas, spec, [0.25])
    i, j = int((HERE[0] - 30) * 4), int((HERE[1] - 30) * 4)
    f = sh.raw(0, i, j, 240, 240)
    X, Y = np.meshgrid(np.arange(i, i + 240) * 0.25, np.arange(j, j + 240) * 0.25)
    rock = point_layers(mesas, X.ravel(), Y.ravel(), 0.25)["materials"][:, 0].reshape(X.shape)
    on = (sh.stones.bank(X, Y) > 0.2) & (f["nz"] > 0.7) & (rock > 0.5)  # where the bank covers bare rock
    assert on.sum() > 200
    off = sh.stand(X[on], Y[on])[0] - (f["h"] + f["D"] / f["nz"])[on]
    assert np.median(np.abs(off)) < 0.01 and np.percentile(np.abs(off), 90) < 0.06


def test_loose_pieces_are_the_same_in_any_box(mesas):
    s = TG.Sheet(mesas, TG.GroundSpec(), [0.25]).stones
    x, y = HERE
    whole = s.thrown((x - 40, y - 40, x + 40, y + 40), 0.4)
    halves = [s.thrown((x + a, y - 40, x + b, y + 40), 0.4) for a, b in ((-40, 3.3), (3.3, 40))]
    assert len(whole["id"]) > 50 and whole["size"].min() >= 0.4
    two = np.concatenate([h["id"] for h in halves if h is not None])
    np.testing.assert_array_equal(np.sort(two), np.sort(whole["id"]))
    small, large = s.thrown((x - 40, y - 40, x + 40, y + 40), 0.4, 1.0), s.thrown((x - 40, y - 40, x + 40, y + 40), 1.0)
    assert len(small["id"]) + len(large["id"]) == len(whole["id"])
    assert s.bank(whole["x"], whole["y"]).min() > 0


@pytest.mark.skipif(not native.has("cliff_cut"), reason="needs the compiled core (its CI job runs this): a minute with the twins")
def test_loose_pieces_lie_on_the_ground_not_on_the_walls(mesas):
    from orrunfx.rocks import presets as RP
    from orrunfx.rocks.bricks import build

    spec, look, cell = RP.preset("sandstone_boulder")
    rock = build(spec, look, cell * 6)
    x, y = HERE
    box = (x - 30, y - 30, x + 30, y + 30)
    spec = TG.GroundSpec(path=[([[x, y]], 0.0)], near=0.25, radius=25.0)
    sh, _, placed, lean = TG.sheet_of(mesas, box, 1.0, spec, [rock])
    M = placed[0]
    assert len(M) > 40 and len(lean[0]) == len(M)
    lo, hi = rock.bounds()
    ctr = np.einsum("nij,j->ni", M[:, :, :3], (lo + hi) / 2) + M[:, :, 3]
    z = sh.stand(ctr[:, 0], ctr[:, 1])[0]
    half = 0.5 * (hi - lo)[2] * np.linalg.norm(M[:, :, 0], axis=1)
    assert (np.abs(ctr[:, 2] - z) < 1.3 * half).all()  # neither in the air nor under the ground
    assert np.hypot(*lean[0].T).max() < TG.REST
    # the coarser rings have theirs too, larger ones only
    far, size = np.hypot(ctr[:, 0] - x, ctr[:, 1] - y), (hi - lo).max() * np.linalg.norm(M[:, :, 0], axis=1)
    small = TG.sheet_of(mesas, box, 1.0, TG.GroundSpec(path=[([[x, y]], 0.0)], near=0.25, radius=6.0), [rock])[2][0]
    c2 = np.einsum("nij,j->ni", small[:, :, :3], (lo + hi) / 2) + small[:, :, 3]
    s2 = (hi - lo).max() * np.linalg.norm(small[:, :, 0], axis=1)
    out = np.hypot(c2[:, 0] - x, c2[:, 1] - y) > 13
    assert out.sum() > 3 and s2[out].min() > 0.74 and (far < 26).any()
    assert abs((s2 > 1.5).sum() - (size > 1.5).sum()) <= 2  # the large ones lie there whatever the rings
    skin = sh.skin(np.array(box[:2]), np.array(box[2:]))
    assert skin.at(np.column_stack([ctr[:, :2], z]))[:, 5].max() < 0.1


def test_painted_ground_has_no_cracks():
    """Field Paint bakes the field coarser than the fine ground: its stones must not be read as sharp edges."""
    from orrunfx.unified.bricks import BrickStore

    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 32, "cell": 2.0, "steps": 3, "uplift": 0.0, "base_relief": 1.5})
    e.create_node("terrain_to_field", "ground", {"size": 8.0, "cell": 0.25, "near": 0.06, "radius": 2.0})
    e.connect("land", "terrain", "ground", "terrain")
    f = e.field("ground")
    assert f.scanned_cell() < 0.0626
    st = BrickStore.from_field(f, 0.19)
    assert len(st.levels[0]) and not len(st.levels[0].edge_cell)
    e.create_node("field_box", "box", {})
    box = e.field("box")
    assert box.scanned_cell() == np.inf and len(BrickStore.from_field(box, 0.1).levels[0].edge_cell)


def test_scattered_rocks_stand_in_the_ground(hills):
    from orrunfx.rocks import presets as RP
    from orrunfx.rocks.bricks import build

    spec, look, cell = RP.preset("granite_boulder")
    rock = build(spec, look, cell * 5)
    t = hills.with_stage({"kind": "scatter", "spacing": 5.0, "density": 0.8, "material": "", "scale": [0.4, 1.0],
                          "slope_max": 60.0, "align": 0.5, "assets": 1, "sink": 0.2})
    st = _built(t, near=0.25, radius=8.0, rocks=[rock])
    M = st.inst_xf[st.inst_ref == next(i for i, r in enumerate(st.refs) if r is rock)]
    assert len(M) > 10
    lo, hi = rock.bounds()
    mid = (lo + hi) / 2
    foot = np.einsum("nij,j->ni", M[:, :3, :3], [mid[0], mid[1], lo[2]]) + M[:, :3, 3]
    ctr = np.einsum("nij,j->ni", M[:, :3, :3], mid) + M[:, :3, 3]
    h = TG.reader(t, 0.25)
    assert (foot[:, 2] < h(foot[:, 0], foot[:, 1])).all()
    assert (ctr[:, 2] > h(ctr[:, 0], ctr[:, 1])).all()
    solid = st.view_store()  # the Solid view traces one plain store: the rocks are in its bricks
    assert not solid.refs and solid.cell < 1.0 and len(solid.levels) <= 8
    big = M[:, 0, 0] ** 2 + M[:, 1, 0] ** 2 + M[:, 2, 0] ** 2 > 0.5
    assert (solid.sample_sdf(ctr[big]) < 0).all()
    from orrunfx.app.field_store import pack

    assert pack(solid)["levels"] == len(solid.levels)


def test_stretches_of_a_long_way_hold_the_same_bricks(hills):
    """Two overlapping stretches of a camera move: where both are finest, byte for byte the same."""
    way = np.stack([np.linspace(-10, 10, 21), np.zeros(21)], 1)
    box = (-16.0, -16.0, 16.0, 16.0)
    a, b = (_built(hills, box, near=0.125, path=[(w, 0.0)]).refs[0] for w in (way[:14], way[7:]))
    ka, kb = ({tuple(c): i for i, c in enumerate((s.levels[0].coord + np.round((s.origin / (8 * s.cell))).astype(int)).tolist())} for s in (a, b))
    both = [k for k in ka if k in kb and -2.0 < k[0] < 2.0 and abs(k[1]) < 1.5]  # brick numbers: 1 m each
    assert len(both) > 5
    ia, ib = [ka[k] for k in both], [kb[k] for k in both]
    assert np.array_equal(a.levels[0].sdf[ia], b.levels[0].sdf[ib])
    assert np.array_equal(a.levels[0].voxels[FG.CHANNEL][ia], b.levels[0].voxels[FG.CHANNEL][ib])


def test_a_stretch_reaches_far_enough_that_its_end_is_not_seen():
    """However short the stretches, the way is built at least ``ahead`` metres before and behind the camera."""
    f = np.arange(0.0, 201.0)
    way = np.zeros((201, 8))
    way[:, 0], way[:, 1], way[:, 4], way[:, 7] = f, 0.5 * f, 1.0, 50.0
    for frame in (0.0, 57.0, 60.0, 119.9, 200.0):
        got = TF.stretch([way], frame, 20, 30.0)[0]
        assert got[0, 1] <= max(0.5 * frame - 30.0, 0.0) and got[-1, 1] >= min(0.5 * frame + 30.0, 100.0)
    assert len(TF.stretch([way], 100.0, 20, 0.0)[0]) < len(got) + 40


def test_the_ground_is_finest_under_every_frame_of_the_camera(hills):
    way = np.stack([np.linspace(-10, 10, 40), 4 * np.sin(np.linspace(0, 3, 40))], 1)
    ref = _built(hills, near=0.125, path=[(way, 0.0)]).refs[0]
    h = TG.reader(hills, 0.125)(way[:, 0], way[:, 1])
    assert ref.cell == 0.125
    assert ref.present(np.column_stack([way, _top(ref, way[:, 0], way[:, 1], h.min() - 2, h.max() + 2)])).all()


def test_follow_camera_keeps_up_with_the_camera_and_undo():
    e = Engine()
    e.create_node("follow_camera", "f")
    e.set_render_settings(camera={"eye": [5.0, 6.0, 20.0], "target": [9.0, 6.0, 0.0]})
    path = lambda: e.scene.graph["nodes"]["f"]["params"]["path"]  # noqa: E731
    first = path()
    assert TF.parse(first)[0][0, 1:3] == pytest.approx([5, 6])
    e.set_render_settings(camera={"eye": [8.0, 6.0, 20.0], "target": [9.0, 6.0, 0.0]})
    assert TF.parse(path())[0][0, 1:3] == pytest.approx([8, 6])
    e.undo()
    assert path() == first


def test_follow_camera_follows_a_camera_made_of_nodes():
    e = Engine()
    e.create_node("follow_camera", "f")
    e.create_camera(eye=[5.0, 6.0, 20.0], target=[9.0, 6.0, 0.0])
    way = lambda: TF.parse(e.scene.graph["nodes"]["f"]["params"]["path"])  # noqa: E731
    assert way()[0][0, 1:4] == pytest.approx([5, 6, 20])
    e.set_keyframe("camera_body", "position.x", frame=1, value=5.0)
    e.set_keyframe("camera_body", "position.x", frame=80, value=45.0)
    (run,) = way()
    assert run[-1, 0] == 80 and run[0, 1] == pytest.approx(5) and run[-1, 1] == pytest.approx(45)
    other = e.create_camera(name="Far", eye=[500.0, 0.0, 3.0], target=[500.0, 9.0, 0.0], use=False)["camera"]
    e.cut_to_camera(other, frame=100)
    e.set_node_param("f", "until", 120)
    runs = way()
    assert len(runs) == 2 and runs[1][0, 0] == 100 and runs[1][-1, 0] == 120 and runs[1][0, 1] == pytest.approx(500)


def test_the_camera_moves_even_when_its_ground_cannot_be_built(monkeypatch):
    """Ground that fails to build where the camera goes leaves the camera free, and says which node is in trouble."""
    e = Engine()
    e.create_node("terrain_macro", "m", {"size": 32, "steps": 2})
    b = e.terrain_build(size=16.0, cell=2.0, fine=1.0, follow_camera=True, node="m")["node"]
    cam = lambda x: {"eye": [x, 0.0, 20.0], "target": [5.0, 0.0, 0.0]}  # noqa: E731
    e.set_render_settings(camera=cam(0.0))
    e.create_node("field_to_mesh", "mesh", {"resolution": 16})
    e.connect(b, "field", "mesh", "field")
    e.create_node("copy_to_points", "stones")
    e.connect("mesh", "geometry", "stones", "geometry")
    e.create_node("rigid_solver", "solver")
    if not any(n["type"] == "output" for n in e.scene.graph["nodes"].values()):
        e.create_node("output", "output")
    e.connect("solver", "state", "output", "solvers")
    e.connect("stones", "objects", "solver", "objects")  # now the scene itself is made from the ground

    def broken(*a, **k):
        raise ValueError("too fine")

    monkeypatch.setattr(TG, "build", broken)
    out = e.set_render_settings(camera=cam(9.0))
    assert e.get_render_settings()["camera"]["eye"][0] == 9.0
    assert out["broken"]["node"] == b
    assert not e.keep_broken_edits


def test_building_again_keeps_a_follow_camera_of_your_own():
    e = Engine()
    e.create_node("terrain_macro", "m", {"size": 32, "steps": 2})
    e.create_node("follow_camera", "mine")
    b = e.terrain_build(size=64.0, cell=2.0, node="m")["node"]
    e.connect("mine", "focus", b, "focus")
    feeds = lambda: [ln["from"] for ln in e.scene.graph["links"] if ln["to"] == b and ln["in"] == "focus"]  # noqa: E731
    e.terrain_build(size=64.0, cell=2.0, node="m")
    assert feeds() == ["mine"]
    e.terrain_build(size=64.0, cell=2.0, follow_view=True, node="m")
    assert feeds() == ["mine"] and e.scene.graph["nodes"]["mine"]["params"]["live"] is True
    assert sum(n["type"] == "follow_camera" for n in e.scene.graph["nodes"].values()) == 1


def test_fine_ground_on_an_older_terrain_node_brings_it_up_to_date():
    e = Engine()
    e.load_scene(str(SCENES / "format28-terrain-v1.orrun"))
    g = e.scene.graph
    g["nodes"]["terrain_build"] = g["nodes"].pop("field")
    for ln in g["links"]:
        ln.update({k: "terrain_build" for k in ("from", "to") if ln[k] == "field"})
    src = next(ln["from"] for ln in g["links"] if ln["to"] == "terrain_build")
    e.terrain_build(size=32.0, cell=1.0, fine=0.25, node=src)
    n = e.scene.graph["nodes"]["terrain_build"]
    assert n["version"] == 2 and n["params"]["near"] == 0.25


def test_every_node_with_a_newer_version_can_be_upgraded():
    for name, versions in G.NODE_VERSIONS.items():
        for v, t in versions.items():
            if t.upgrade is not None and v - 1 in versions:
                assert set(t.upgrade(dict(versions[v - 1].defaults))) == set(t.params), f"{name} {v}"


def test_a_zoom_alone_keeps_its_keys():
    """A lens change with the camera still is part of the way, so the ground gets finer for it."""
    t = np.arange(21.0)
    R = np.zeros((21, 8))
    R[:, 0], R[:, 3], R[:, 4], R[:, 7] = t, 2.0, 5.0, np.where(t < 10, 50, 50 - 4 * (t - 10))
    assert len(TF._thin(R, 0.05)) > 2


def test_installing_the_scanned_surfaces_builds_the_ground_again(monkeypatch, tmp_path):
    e = Engine()
    e.create_node("rock", "r", {"cell": 0.3})
    g = G.Graph(e.scene.graph)
    monkeypatch.delenv("ORRUNFX_GROUND_DIR", raising=False)
    plain = G.KEY_EXTRA["rock"](g, "r")
    (tmp_path / "x_disp_2k.jpg").write_bytes(b"")
    monkeypatch.setenv("ORRUNFX_GROUND_DIR", str(tmp_path))
    assert G.KEY_EXTRA["rock"](g, "r") != plain != G.KEY_EXTRA["terrain_to_field"](g, "r")
    old = G.KEY_EXTRA["rock"](g, "r")  # a newer set of scans in the same folder counts as well
    (tmp_path / "y_disp_2k.jpg").write_bytes(b"")
    assert G.KEY_EXTRA["rock"](g, "r") != old


@pytest.mark.parametrize("kind", ["fbm", "hybrid", "ridged_multi", "hetero", "multifractal", "billow"])
def test_a_pattern_keeps_its_height_when_sampled_coarsely(kind):
    """Octaves finer than the samples count as their average, so far ground stands as high as near ground."""
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(0, 400, 90), np.linspace(0, 400, 90)))
    s = {"kind": kind, "scale": 60.0, "octaves": 7}
    fine, coarse = (PT.pattern(x, y, s, 3, step) for step in (0.05, 6.0))
    assert abs(fine.mean() - coarse.mean()) < 0.12 * max(np.ptp(fine), 1e-9)


def test_an_exr_is_read_by_the_name_of_its_channel():
    from orrunfx.terrain.heightmap import _which

    assert _which(["A", "flow", "height"]) == 2 and _which(["B", "G", "R"]) == 2 and _which(["tile.Y"]) == 0
    assert _which(["depth"]) == 0


def test_the_ground_can_follow_the_view_without_undo_steps():
    e = Engine()
    e.create_node("follow_camera", "f")
    view = {"eye": [1.0, 2.0, 9.0], "target": [3.0, 2.0, 0.0]}
    assert e.terrain_follow_view(**view) == {"nodes": []}  # not asked to
    e.set_node_param("f", "live", True)
    steps = len(e._undo)
    assert e.terrain_follow_view(**view) == {"nodes": ["f"]} and e.terrain_follow_view(**view) == {"nodes": []}
    assert len(e._undo) == steps
    runs = TF.parse(G.Graph(e.scene.graph).evaluate("f")["focus"]["path"])
    assert runs[-1][0, 1:4] == pytest.approx([1, 2, 9])


def test_scenes_saved_with_the_first_nodes_build_what_they_did():
    """format28-terrain-v1.orrun and its bricks were written by the last version without this ground."""
    from orrunfx.core.import_nodes import store_of

    e = Engine()
    e.load_scene(str(SCENES / "format28-terrain-v1.orrun"))
    st = store_of(G.Graph(e.scene.graph).evaluate("field")["field"])
    want = np.load(SCENES / "format28-terrain-v1.bricks.npz")
    L = st.levels[0]
    o = np.lexsort(L.coord.T)
    assert np.array_equal(L.coord[o], want["coord"])
    assert np.abs(L.sdf[o].astype(int) - want["sdf"].astype(int)).max() <= 1


def test_at_least_twenty_presets_all_finite():
    assert len(TP.names()) >= 20
    r = np.random.default_rng(0)
    x, y = r.uniform(-900, 900, 300), r.uniform(-900, 900, 300)
    seen = []
    for n in TP.names():
        h = TP.preset(n).height(x, y)
        assert np.isfinite(h).all() and np.ptp(h) > 0.5, n
        seen.append(h)
    assert all(not np.allclose(a, b) for i, a in enumerate(seen) for b in seen[:i])


@pytest.mark.parametrize("kind", PT.TYPES)
def test_every_pattern_is_finite_bounded_and_the_same_in_any_tile(kind):
    x, y = np.meshgrid(np.arange(-64.0, 64.0), np.arange(-64.0, 64.0))
    s = {"type": kind, "amplitude": 2.0, "scale": 25.0}
    n = PT.pattern(x, y, s, 3, 1.0)
    assert np.isfinite(n).all() and np.abs(n).max() < 8 and n.std() > 0.02
    assert np.array_equal(PT.pattern(x[40:50, 7:90], y[40:50, 7:90], s, 3, 1.0), n[40:50, 7:90])


@pytest.mark.parametrize("basis", PT.BASES)
def test_every_base_noise_stays_in_range(basis):
    p = np.random.default_rng(0).uniform(-50, 50, (2, 4000))
    v = PT.base(basis, *p, 1, 2)
    assert -1.0001 <= v.min() < -0.2 and 0.2 < v.max() <= 1.0001


def test_mixes_do_what_they_say():
    h, n = np.array([1.0, 4.0, -2.0]), np.array([2.0, 1.0, 1.0])
    want = {"add": h + n, "subtract": h - n, "multiply": h * (1 + n / 2), "max": [2, 4, 1], "min": [1, 1, -2], "replace": n,
            "difference": [1, 3, 3], "absolute": [3, 5, 3], "screen": [2, 3, 0], "modulo": [1, 1, 1]}
    assert set(want) == set(PT.MIXES)
    for k, w in want.items():
        np.testing.assert_allclose(PT.mix(h, n, k, 2.0), w, err_msg=k)


def test_a_height_picture_raises_the_ground_the_right_way_up(tmp_path):
    im = np.zeros((65, 129), np.uint16)
    im[:32] = 65535  # the top of the picture is north
    f = tmp_path / "h.png"
    write_png(str(f), im)
    e = Engine()
    e.create_node("terrain_macro", "m", {"size": 32, "steps": 2})
    e.create_node("terrain_image", "i", {"path": str(f), "width": 256.0, "height": 50.0, "mix": "replace"})
    e.connect("m", "terrain", "i", "terrain")
    read = lambda: G.Graph(e.scene.graph).evaluate("i")["terrain"]  # noqa: E731
    np.testing.assert_allclose(read().height(np.zeros(2), np.array([30.0, -30.0])), [50, 0], atol=1e-6)
    was = read().key()
    write_png(str(f), im[::-1])
    import os

    os.utime(f, (1, 1))
    assert read().key() != was  # a changed file is another terrain
    np.testing.assert_allclose(read().height(np.zeros(2), np.array([30.0, -30.0])), [0, 50], atol=1e-6)
    f.unlink()
    with pytest.raises(G.GraphError, match="height picture"):
        read()


def test_a_way_too_long_for_the_brick_limit_says_what_to_change(hills):
    with pytest.raises(ValueError, match="Fine radius"):
        _built(hills, max_bricks=100)


@pytest.mark.serial
@pytest.mark.slow
def test_a_hero_tile_builds_in_ninety_seconds():
    t = TP.preset("hills")
    spec = TG.GroundSpec(path=[([[0.0, 0.0]], 0.0)], near=1 / 64, radius=6.0, layers=FG.layers_of(TG.surfaces(t)))
    a = time.perf_counter()
    TG.build(t, (-256, -256, 256, 256), 2.0, replace(spec), name="t")
    assert_fast(time.perf_counter() - a, 90.0, "512 m of ground, 1.6 cm fine")


def test_a_moved_way_reuses_tiles_and_gives_the_ground_a_fresh_build_gives(monkeypatch):
    t = TP.preset("rocky_highlands")  # it has cliffs
    kw = {"near": 0.125, "radius": 3.0}
    monkeypatch.setattr(TG, "TILES", TG._Tiles())
    _built(t, path=[([[0.0, 0.0]], 0.0)], **kw)
    made = []
    one = TG._tile_bricks
    monkeypatch.setattr(TG, "_tile_bricks", lambda *a, **k: made.append(1) or one(*a, **k))
    warm = _built(t, path=[([[0.0, 0.0]], 0.0), ([[7.0, 3.0]], 0.0)], **kw)
    n = len(made)
    TG.TILES = TG._Tiles()
    cold = _built(t, path=[([[0.0, 0.0]], 0.0), ([[7.0, 3.0]], 0.0)], **kw)
    assert n < 0.8 * (len(made) - n)
    for a, b in zip(warm.refs, cold.refs, strict=True):
        for x, y in zip(a.levels, b.levels, strict=True):
            assert np.array_equal(x.coord, y.coord) and np.array_equal(x.sdf, y.sdf)
            assert np.array_equal(x.voxels["ground"], y.voxels["ground"])


def test_a_coarse_ring_goes_under_the_fine_one_where_they_meet(hills):
    """Its last cell is off by millimetres: on top of the fine ground, a low camera saw in under it as a dark slit."""
    R, c = 4.0, 1 / 32
    st = _built(hills, near=c, radius=R)
    fine, coarse = st.refs[:2]
    b = 8 * coarse.cell
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    for r in (R - 1.6 * b, R - 1.9 * b):
        x, y = 0.3 + r * np.cos(a), 0.2 + r * np.sin(a)
        h = TG.reader(hills, c)(x, y)
        f, g = (_top(s, x, y, h.min() - 0.5, h.max() + 0.5) for s in (fine, coarse))
        on = np.isfinite(f) & np.isfinite(g)
        assert on.sum() > 40 and (g[on] < f[on]).all()


def test_rock_bands_lighten_and_darken_bare_layered_rock_only():
    t = TP.preset("red_canyon")
    look = lambda bands, layers: TG.Sheet(t, TG.GroundSpec(path=None, layers=layers, bands=bands), [2.0]).beds(  # noqa: E731
        np.zeros(200), np.zeros(200), np.linspace(0, 200, 200), 2.0)
    layered = FG.layers_of(TG.surfaces(t))
    assert layered[0].material in TG.BEDDED
    got = look(0.6, layered)
    assert got.std() > 0.03 and abs(got.mean()) < 0.1
    assert not look(0.0, layered).any()
    assert not look(0.6, FG.layers_of(TG.surfaces(TP.preset("rocky_highlands")))).any()


def test_pieces_of_a_cliff_that_hang_in_the_air_are_left_out():
    floor = np.stack([*(v.ravel() for v in np.meshgrid(np.arange(8), np.arange(8))), np.zeros(64, int)], 1)
    loose = np.array([[3, 3, 5], [3, 4, 5]])
    on = TG._held(np.concatenate([floor, loose]))
    assert on[:64].all() and not on[64:].any()


def test_dirt_lies_against_the_foot_of_every_rock_and_nowhere_else(hills):
    from orrunfx.rocks import presets as RP
    from orrunfx.rocks.bricks import build

    spec, look, cell = RP.preset("granite_boulder")
    rock = build(spec, look, cell * 4)
    t = hills.with_stage({"kind": "scatter", "spacing": 5.0, "density": 0.8, "material": "", "scale": [0.5, 1.0],
                          "slope_max": 60.0, "align": 0.5, "assets": 1, "sink": 0.1})
    how = {"near": 0.0625, "radius": 10.0, "rocks": [rock]}
    bare, dirt, more = (_built(t, banks=b, **how) for b in (0.0, 1.0, 2.0))
    i = next(i for i, r in enumerate(dirt.refs) if r is rock)
    M = dirt.inst_xf[dirt.inst_ref == i]
    np.testing.assert_array_equal(M, bare.inst_xf[bare.inst_ref == next(i for i, r in enumerate(bare.refs) if r is rock)])
    M = M[np.hypot(M[:, 0, 3], M[:, 1, 3]) < 7]  # on the finest ground
    assert len(M) >= 2
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    lo, hi = rock.bounds()
    foot = np.stack([0.5 * (lo + hi)[0] + 0.55 * (hi - lo)[0] * np.cos(a), 0.5 * (lo + hi)[1] + 0.55 * (hi - lo)[1] * np.sin(a)], 1)
    for m in M:
        x, y = (foot @ m[:2, :2].T + m[:2, 3]).T
        z = m[2, 3]
        up = [_top(s.refs[0], x, y, z - 6, z + 6) - _top(bare.refs[0], x, y, z - 6, z + 6) for s in (dirt, more)]
        tall = (hi - lo)[2] * np.linalg.norm(m[:, 0])
        assert 0.01 * tall < up[0].mean() < 0.3 * tall and up[0].min() > -0.03  # (the stones in the dirt stand out and in)
        assert np.ptp(up[0]) > 0.02 * tall  # uneven
        assert up[1].mean() > 1.4 * up[0].mean()
    g = np.stack(np.meshgrid(np.arange(-6, 6, 0.5), np.arange(-6, 6, 0.5)), -1).reshape(-1, 2)
    far = np.min(np.linalg.norm(g[:, None] - dirt.inst_xf[dirt.inst_ref == i][None, :, :2, 3], axis=2), axis=1) > 4.0
    if far.any():
        x, y = g[far].T
        h = [_top(s.refs[0], x, y, -200, 200) for s in (bare, dirt)]
        np.testing.assert_allclose(*h, atol=1e-6)


def test_no_dirt_where_the_ground_is_too_coarse_for_it():
    from orrunfx.terrain.banks import Banks, Outline

    class Ball:
        def bounds(self):
            return np.array([-0.5, -0.5, -0.5]), np.array([0.5, 0.5, 0.5])

        def distance(self, p):
            return np.linalg.norm(p, axis=1) - 0.5

    o = Outline(Ball(), 0.0)
    assert o.at(np.array([1.0]), np.array([0.0])) == pytest.approx(0.5, abs=0.04)
    assert o.at(np.array([3.0]), np.array([0.0])) == pytest.approx(2.5, abs=0.06)
    b = Banks([o], [np.eye(3, 4)[None]], [np.array([[0.4, 0.0]])], 1.0, 1)
    X, Y = np.meshgrid(np.arange(-64, 64) * 0.02, np.arange(-64, 64) * 0.02)
    up, soil = b.lift(X, Y, 0.02)
    assert up.min() >= 0 and soil.max() <= 1 and up[:, X[0] > 0].mean() > 1.2 * up[:, X[0] < 0].mean()  # more on the uphill side
    assert b.lift(*np.meshgrid(np.arange(-8, 8) * 2.0, np.arange(-8, 8) * 2.0), 2.0) is None
    assert b.key(50, 50, 60, 60) == b"" and b.key(-1, -1, 1, 1)


def test_plants_stand_on_the_built_ground_and_not_above_or_in_it():
    from splatchar.model.recipe import EXTERNALS


    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 64, "steps": 10})
    e.create_node("rock", "stone", {"size": [1.2, 1.0, 0.8]})
    e.create_node("terrain_scatter", "stones", {"spacing": 4.0, "density": 1.0})
    e.create_node("terrain_to_field", "ground", {"size": 32.0, "cell": 1.0, "near": 0.0625, "radius": 5.0, "relief": 0.3, "depth": 0.0})
    e.connect("land", "terrain", "stones", "terrain")
    e.connect("stones", "terrain", "ground", "terrain")
    e.connect("stone", "field", "ground", "rocks")
    grown = e.plants_add("meadow", size=8.0)["nodes"]["plants"]
    assert {"from": "ground", "out": "terrain", "to": grown, "in": "terrain"} in e.scene.graph["links"]
    out = G.Graph(e.scene.graph).evaluate("ground")
    t, plain = out["terrain"], G.Graph(e.scene.graph).evaluate("stones")["terrain"]
    st = EXTERNALS[out["field"].nodes["ground"]["ref"]].store
    x, y = np.random.default_rng(2).uniform(-3.0, 3.0, (2, 400))
    z = t.stand(x, y)
    smooth = TG.reader(plain, 0.25)(x, y)
    assert np.abs(z - smooth).max() > 0.08  # else this shows nothing
    off = np.abs(_top(st.refs[0], x, y, z.min() - 1.0, z.max() + 1.0) - z)
    assert np.quantile(off, 0.95) < 0.02 and off.max() < 0.1, (np.quantile(off, 0.95), off.max())
    again = pickle.loads(pickle.dumps(t))  # noqa: S301 - our own
    assert np.array_equal(again.stand(x, y), z)
