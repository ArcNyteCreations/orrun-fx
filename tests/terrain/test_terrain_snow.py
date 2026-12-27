# SPDX-License-Identifier: GPL-3.0-or-later
"""Snow and ground materials where a painted area says so (docs/plans/painted-areas.md, acceptance)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import ground as FG
from orrunfx.terrain import ground as TG
from orrunfx.terrain import snow as SN
from orrunfx.terrain.core import MATERIALS, Terrain
from orrunfx.terrain.scatter import point_layers

A = np.linspace(0, 2 * math.pi, 48, endpoint=False)
RING = np.c_[8 * np.cos(A), 6 * np.sin(A)].tolist()
MAP = {"kind": "mask", "source": "map", "frame": 1.0, "map": json.dumps(
    {"name": "x", "join": "add", "most": 1.0, "marks": [{"kind": "area", "rings": [RING], "strength": 1.0, "soft": 0.0}]})}


@pytest.fixture(scope="module")
def land():
    return Terrain({"seed": 3, "size": 64, "cell": 30.0}, {"steps": 6}).with_stage(
        {"kind": "material", "rock_slope": 25.0, "grass_line": 1900.0, "sand": 1.0, "grass": 0.3})


def snowy(t, **kw):
    return t.with_stage({"kind": "snow", "type": "old", "depth": 1.0, "edge": 1.0, "map": MAP, **kw})


def _built(t, **kw):
    sp = {"path": [([[7.5, 0.0]], 0.0)], "near": 1 / 32, "radius": 2.0, "layers": FG.layers_of(TG.surfaces(t)), **kw}
    return TG.build(t, (-16.0, -16.0, 16.0, 16.0), 1.0, TG.GroundSpec(**sp))


@pytest.mark.parametrize("kind", list(SN.KINDS))
def test_it_has_the_depth_asked_for_inside_and_nothing_outside(land, kind):
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-12, 12, 97), np.linspace(-9, 9, 73)))
    r = np.hypot(x / 8, y / 6)
    was, now = point_layers(land, x, y, 0.05), point_layers(snowy(land, type=kind, uneven=0.0, relief=0.0), x, y, 0.05)
    d = now["snow_depth"]
    assert abs(d[r < 0.6].mean() - 1.0) < 0.1
    out = r > 1.2
    assert (d[out] == 0).all() and np.array_equal(was["materials"][out], now["materials"][out])
    assert np.array_equal(was["height"], now["height"])  # what grows stays rooted in the ground
    assert now["materials"][r < 0.6, 5].min() > 0.6
    np.testing.assert_allclose(now["materials"].sum(-1), 1.0, atol=1e-9)


def test_its_edge_thins_out_without_a_cliff(land):
    x = np.arange(4.0, 10.0, 0.01)
    d = point_layers(snowy(land, uneven=0.0, relief=0.0), x, 0 * x, 0.01)["snow_depth"]
    last = np.flatnonzero(d > 0)[-1]
    assert abs(x[last] - 8.0) < 1.0  # it ends about at the outline
    assert np.abs(np.diff(d)).max() < 0.05  # no step
    assert d[0] > 0.8 > 0.3 > d[last - 20]


def test_it_fills_hollows_and_leaves_steep_ground_bare(land):
    bumpy = land.with_stage({"kind": "pattern", "amplitude": 0.5, "scale": 1.5, "octaves": 1})
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-4, 4, 81), np.linspace(-3, 3, 61)))
    kw = {"uneven": 0.0, "relief": 0.0, "depth": 1.5, "edge": 0.3}
    rough = lambda h: np.std(h - np.c_[x, y, x * 0 + 1] @ np.linalg.lstsq(np.c_[x, y, x * 0 + 1], h, rcond=None)[0])  # noqa: E731
    top = {}
    for fill in (0.0, 1.0):
        got = point_layers(snowy(bumpy, fill=fill, **kw), x, y, 0.05)
        top[fill] = rough(got["height"] + got["snow_depth"])
    assert top[1.0] < 0.8 * top[0.0]
    slope = point_layers(land, x, y, 0.05)["slope"].mean()
    bare = point_layers(snowy(land, holds=max(slope - 10.0, 0.0), **kw), x, y, 0.05)["snow_depth"]
    assert bare.mean() < 0.2


def test_the_built_ground_carries_it_and_is_the_same_elsewhere(land):
    a, b = _built(land, near=1 / 16), _built(snowy(land), near=1 / 16)
    lo, hi = float(point_layers(land, [6.5], [0.0], 0.1)["height"][0]), 0.0
    z = np.arange(lo + 2.0, lo - 1.0, -0.01)

    def top(st, x):
        d = st.distance(np.c_[np.full(len(z), x), np.zeros(len(z)), z])
        return z[np.argmax(d < 0)]

    assert top(b.refs[0], 6.5) - top(a.refs[0], 6.5) > 0.4
    hi = max(r.cell for r in b.refs)
    assert hi == 1.0
    fa, fb = (TG.Sheet(t, TG.GroundSpec(path=[([[0.0, 0.0]], 0.0)], near=0.125, layers=FG.layers_of(TG.surfaces(land))), [0.125, 0.25]) for t in (land, snowy(land)))
    A_, B_ = fa.raw(0, 200, 200, 32, 32), fb.raw(0, 200, 200, 32, 32)  # 25 m away
    assert all(np.array_equal(A_[k], B_[k]) for k in A_)


def test_rings_agree_about_the_snow(land):
    """Coarser rings read the same snow, so no step shows where one ends: apart by less than a coarse cell."""
    t = snowy(land)
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-9, 9, 73), np.linspace(-7, 7, 57)))
    got = {c: point_layers(t, x, y, c) for c in (0.125, 0.25, 0.5)}
    top = {c: g["height"] + g["snow_depth"] for c, g in got.items()}
    assert np.abs(top[0.125] - top[0.25]).max() < 0.25
    assert np.percentile(np.abs(top[0.25] - top[0.5]), 99) < 0.5


def test_a_material_lies_where_it_is_painted(land):
    x = np.array([0.0, 1.0, 20.0])
    was = point_layers(land, x, 0 * x, 0.1)["materials"]
    now = point_layers(land.with_stage({"kind": "cover", "material": "grass", "strength": 1.0, "rough": 0.0, "map": MAP}), x, 0 * x, 0.1)["materials"]
    assert now[0, MATERIALS.index("grass")] == pytest.approx(1.0) and np.array_equal(was[2], now[2])


def test_laying_snow_is_one_step_and_everything_made_from_the_land_gets_it():
    e = Engine()
    e.create_node(type="terrain_macro", name="land", params={"size": 64, "steps": 4})
    e.terrain_build(size=64.0, cell=2.0, node="land")
    got = e.terrain_lay("snow", settings={"type": "fresh", "depth": 0.4})
    feeds = lambda n: [(ln["from"], ln["in"]) for ln in e.scene.graph["links"] if ln["to"] == n]  # noqa: E731
    assert (got["node"], "terrain") in feeds("terrain_build")
    assert set(feeds(got["node"])) == {("land", "terrain"), (got["map"], "map")}
    assert e.terrain_info(got["node"])
    e.land_draw(got["name"], {"kind": "area", "rings": [RING]})
    again = e.terrain_lay("snow")
    assert again["name"] == "Snow 2" and (got["node"], "terrain") in feeds(again["node"])
    e.undo()
    assert again["node"] not in e.scene.graph["nodes"] and got["node"] in e.scene.graph["nodes"]
    with pytest.raises(CommandError, match="what is one of"):
        e.terrain_lay("lava")
