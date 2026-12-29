# SPDX-License-Identifier: GPL-3.0-or-later
"""Rivers, the sea, shaping by hand, survey files, and the commands the Terrain page works with (docs/TERRAIN.md)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core import progress, terrain_unfold
from orrunfx.core.commands import CommandError, Engine
from orrunfx.terrain import geotiff, places, rivers
from orrunfx.terrain.core import Terrain
from orrunfx.terrain.geotiff import Survey, SurveyError
from orrunfx.terrain.presets import names, preset
from orrunfx.terrain.shapes import densify

LAND = Terrain({"seed": 4, "size": 129, "cell": 16.0}, {"steps": 10, "uplift": 0.2})
WAY = [[-700.0, -200.0], [0.0, 150.0], [700.0, -100.0]]


def _grid(t: Terrain, cell: float = 8.0) -> dict:
    n = int(1000 / cell)
    return t.raster(-n, -n, 2 * n + 1, 2 * n + 1, cell)


# -- rivers ------------------------------------------------------------------------------------------------
def _river(**kw) -> tuple[Terrain, dict]:
    s = {"kind": "river", "points": "; ".join(f"{x} {y}" for x, y in WAY), "width": 24.0, "seed": 3, **kw}
    return LAND.with_stage(s), s


def test_a_drawn_river_only_falls_and_has_water_in_its_bed():
    t, s = _river(depth=3.0)
    land = LAND.solve()
    main = rivers.lay_out("test", s, land, t.extent(), lambda x, y: (LAND.height(x, y), np.full(np.shape(x), -np.inf), np.zeros(np.shape(x))))[0]
    assert (np.diff(main.level) <= 1e-9).all()
    P = main.path.points
    P, lv = P[len(P) // 10 : -len(P) // 10], main.level[len(P) // 10 : -len(P) // 10]
    got = t.sample(P[:, 0], P[:, 1])
    assert np.isfinite(got["water"]).mean() > 0.98
    np.testing.assert_allclose(got["water"], lv, atol=0.05)
    deep = got["water"] - got["height"]
    assert 1.0 < np.median(deep) < 6.0


def test_bends_grow_with_the_setting_and_cut_off_bends_stay_as_lakes():
    line = np.stack([np.linspace(-4000, 4000, 400), np.zeros(400)], -1)
    long = []
    for bends in (0.0, 0.4, 1.0):
        P, old = rivers.wander(line, 30.0, bends, 1, 500.0)
        long.append(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 8000.0)
        assert np.abs(P[:, 1]).max() < 800.0  # it keeps to the line it was given
        assert np.allclose(P[[0, -1]], line[[0, -1]], atol=60.0)
    assert long[0] == pytest.approx(1.0) and long[1] > 1.05 and long[2] > max(long[1], 1.4)
    assert old and all(0.0 <= age <= 1.0 for _, age in old)


def test_the_lands_own_rivers_follow_its_water():
    s = {"kind": "river", "source": "land", "count": 3, "least": 0.2, "width": 20.0}
    base = preset("hills").draft()
    t, land = base.with_stage(s), base.solve()
    own = rivers.lay_out("own", s, land, t.extent(), lambda x, y: (base.height(x, y), np.full(np.shape(x), -np.inf), np.zeros(np.shape(x))))
    assert 1 <= len(own) <= 3
    P = own[0].path.points
    i, j = ((P[:, k] - o) / land.cell for k, o in ((0, land.x0), (1, land.y0)))
    near = [land.log_area[max(int(b) - 2, 0) : int(b) + 3, max(int(a) - 2, 0) : int(a) + 3].max() for a, b in zip(i, j, strict=True)]
    assert np.median(near) > np.percentile(land.log_area, 95)


# -- the sea -----------------------------------------------------------------------------------------------
def test_the_sea_has_cliffs_beaches_and_a_floor_that_deepens():
    line = "-1100 0; -400 120; 300 -100; 1100 60"
    t = LAND.with_stage({"kind": "sea", "coast": line, "level": 40.0, "cliffs": 60.0, "beach": 45.0, "ragged": 0.5})
    r = _grid(t)
    wet = np.isfinite(r["water"])
    assert 0.2 < wet.mean() < 0.8
    np.testing.assert_allclose(r["water"][wet], 40.0)
    assert (r["height"][wet] < 40.0).all() and (r["height"][~wet] >= 40.0 - 0.2).all()
    Y = r["y"]
    assert wet[Y < -500].mean() > 0.95 and wet[Y > 500].mean() < 0.05  # land on the line's left
    turned = _grid(LAND.with_stage({"kind": "sea", "coast": line, "level": 40.0, "flip": True}))
    assert np.isfinite(turned["water"])[Y > 500].mean() > 0.95
    deep = [40.0 - np.median(r["height"][wet & (Y < a) & (Y > a - 100)]) for a in (-350, -550, -750)]
    assert deep[0] < deep[1] < deep[2]


def test_wearing_the_land_later_leaves_its_sea_and_rivers():
    _, river = _river()
    t = LAND.with_stage(river).with_stage({"kind": "sea", "coast": "-1100 -500; 1100 -500", "level": 40.0})
    a, b = _grid(t), _grid(t.with_stage({"kind": "erode", "years": 1e5, "steps": 6}))
    wet = np.isfinite(a["water"]) & (a["water"] - a["height"] > 1.0)
    assert wet.any() and np.isfinite(b["water"])[wet].all()
    np.testing.assert_allclose(b["water"][wet], a["water"][wet], atol=1e-6)
    np.testing.assert_allclose(b["height"][wet], a["height"][wet], atol=1e-6)
    assert np.abs(b["height"] - a["height"])[~np.isfinite(a["water"])].max() > 0.5  # the rest did wear


# -- by hand -----------------------------------------------------------------------------------------------
def test_brushes_do_what_they_say_and_only_there():
    def shaped(*marks) -> np.ndarray:
        return _grid(LAND.with_stage({"kind": "sculpt", "strokes": json.dumps(marks)}))["height"]

    r = _grid(LAND)
    h, away = r["height"], np.hypot(r["x"] - 100, r["y"] + 50)
    spot = {"points": [[100.0, -50.0]], "size": 200.0, "soft": 0.5}
    up, down = shaped({**spot, "tool": "raise", "strength": 30.0}), shaped({**spot, "tool": "lower", "strength": 30.0})
    core = away < 90
    np.testing.assert_allclose((up - h)[core], 30.0, atol=0.2)
    np.testing.assert_allclose((down - h)[core], -30.0, atol=0.2)
    assert np.abs((up - h)[away > 235]).max() < 1e-3
    flat, soft = shaped({**spot, "tool": "flatten", "strength": 1.0}), shaped({**spot, "tool": "smooth", "strength": 1.0})
    assert np.ptp(flat[core]) < 0.05 * np.ptp(h[core]) + 0.05
    rough = lambda a: np.abs(np.diff(a, 2, axis=0))[core[1:-1]].mean()  # noqa: E731
    assert rough(soft) < 0.7 * rough(h)
    half = _grid(LAND.with_stage({"kind": "sculpt", "amount": 0.5, "strokes": json.dumps([{**spot, "tool": "raise", "strength": 30.0}])}))["height"]
    np.testing.assert_allclose((half - h)[core], 15.0, atol=0.2)


# -- survey files ------------------------------------------------------------------------------------------
def _hills(n=240, step=10.0) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] * step
    return 1500.0 + 200.0 * np.sin(x / 300.0) * np.cos(y / 410.0) + 0.05 * x


def test_a_survey_file_comes_back_at_true_size(tmp_path):
    h = _hills()
    f = Survey.open(geotiff.write(tmp_path / "a.tif", h, 10.0))
    assert f.size() == pytest.approx((2400.0, 2400.0), rel=0.01) and f.step() == pytest.approx(10.0)
    got, step = f.land(None, 1000.0)
    n = len(got)
    assert step * (n - 1) == pytest.approx(1000.0)
    mid = (h.shape[0] - 1) / 2
    y, x = np.mgrid[0:n, 0:n] * step + mid * 10.0 - 500.0
    np.testing.assert_allclose(got, 1500.0 + 200.0 * np.sin(x / 300.0) * np.cos(y / 410.0) + 0.05 * x, atol=0.05)
    PIL = pytest.importorskip("PIL.Image")  # another reader, of files we did not write: packed and in the plain way
    a = np.asarray(PIL.open(tmp_path / "a.tif"))
    np.testing.assert_allclose(a[::-1], h, atol=1e-3)
    (tmp_path / "bad.tif").write_bytes(b"not a survey")
    with pytest.raises(SurveyError):
        Survey.open(tmp_path / "bad.tif")


def test_a_file_packed_as_differences_is_read_whether_whole_numbers_or_not():
    for kind in ("i2", "f4"):
        h = np.round(_hills(8), 1).astype(kind)
        bits = h.view(f"u{h.itemsize}")
        packed = np.diff(bits, axis=1, prepend=bits[:, :1] * 0).astype(bits.dtype).tobytes()
        f = Survey(lambda at, n: packed[at : at + n], "<", {256: 8, 257: 8, 258: 8 * h.itemsize, 259: 1, 317: 2, 339: 3 if kind == "f4" else 2, 273: (0,), 279: (len(packed),), 278: 8}, "a")
        np.testing.assert_array_equal(f.block(0, 8, 8), h)


@pytest.mark.parametrize("text", ["44.75, -110.64", "44.75 N 110.64 W", "44°45'0\"N 110°38'24\"W", "110.64 W 44.75 N"])
def test_places_are_read_the_way_maps_write_them(text):
    assert places.parse(text) == pytest.approx((44.75, -110.64))
    assert places.tile_of(44.75, -110.64) == "n45w111"


def test_a_place_is_fetched_once_and_the_server_is_asked_for_parts_only(tmp_path, monkeypatch):
    file = geotiff.write(tmp_path / "tile.tif", _hills(), 10.0).read_bytes()
    monkeypatch.setattr(places, "folder", lambda: tmp_path / "kept")
    asked = []

    def opener(url):
        asked.append(url)
        return lambda at, n: file[at : at + n]

    # the file is in metres: ask for its own middle
    monkeypatch.setattr(Survey, "land", lambda self, at, wide, step=0.0, _land=Survey.land: _land(self, None, wide, step))
    p = places.fetch(44.75, -110.64, 1000.0, opener)
    assert len(asked) == 1 and "n45w111" in asked[0]
    assert Survey.open(p).size()[0] == pytest.approx(1000.0, rel=0.02)
    assert places.fetch(44.75, -110.64, 1000.0, opener) == p and len(asked) == 1
    with pytest.raises(SurveyError):
        places.fetch(44.75, -110.64, 1e6, opener)
    assert places.fetch(44.75, -110.64, 600.0, opener) == p and len(asked) == 1  # a piece of what is here
    with places.without_waiting() as missing, pytest.raises(places.NotHere):  # the window's own thread never fetches
        places.fetch(40.5, -105.5, 1000.0, opener)
    assert missing and len(asked) == 1


def test_a_server_that_fails_leaves_no_half_place_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(places, "folder", lambda: tmp_path / "kept")
    file = geotiff.write(tmp_path / "tile.tif", _hills(), 10.0).read_bytes()

    def opener(url):
        def read(at, n):
            if "w111" in url:
                raise SurveyError("can't reach the survey's server")
            return file[at : at + n]
        return read

    with pytest.raises(SurveyError, match="reach"):  # two tiles are needed and one fails
        places.fetch(44.75, -110.0, 3000.0, opener)
    assert not list((tmp_path / "kept").glob("*.tif"))


# -- the Terrain page's commands -----------------------------------------------------------------------------
def _start() -> Engine:
    e = Engine()
    e.terrain_start("hills", build=False)
    return e


def _shown(e: Engine) -> Terrain:
    return e._terrain(None)[1]


@pytest.mark.parametrize("name", names())
def test_a_landform_laid_out_as_nodes_is_the_same_land(name):
    t, e, got = preset(name), Engine(), {}
    e._edit("start", lambda g: got.update(r=terrain_unfold.put(g, t)))
    u = G.Graph(e.scene.graph).evaluate(got["r"][1])["terrain"]
    assert u.recipe()["world"] == t.recipe()["world"]
    small = [Terrain({**q.world, "size": 65, "cell": t.cell * 16}, q.macro_params, q.features, q.stages).raster(-12, -12, 24, 24, t.cell * 16) for q in (t, u)]
    for k, v in small[0].items():
        np.testing.assert_allclose(v, small[1][k], atol=1e-6, err_msg=k)


def test_every_stroke_is_one_undo_step_and_lands_where_it_was_drawn():
    e = _start()
    for tool in ("raise", "smooth", "river", "range", "valley", "coast", "rock", "snow"):
        before = json.dumps(e.scene.graph, sort_keys=True)
        key = _shown(e).key()
        got = e.terrain_draw(tool, WAY, 150.0)
        assert got["node"] in e.scene.graph["nodes"], tool
        assert _shown(e).key() != key, tool
        e.undo()
        assert json.dumps(e.scene.graph, sort_keys=True) == before, tool
        e.redo()
    with pytest.raises(CommandError, match="beside the land"):
        e.terrain_draw("raise", [[1e6, 1e6]], 100.0)
    with pytest.raises(CommandError, match="tool is one of"):
        e.terrain_draw("shovel", WAY, 100.0)


def test_strokes_gather_on_one_node():
    e = _start()
    a = e.terrain_draw("raise", WAY, 100.0)["node"]
    n = len(e.scene.graph["nodes"])
    assert e.terrain_draw("lower", [[0, 0]], 80.0)["node"] == a and len(e.scene.graph["nodes"]) == n


def test_parts_are_added_and_taken_away_and_the_rest_goes_on():
    from orrunfx.core.terrain_commands import ADDS

    e = _start()
    for what in ADDS:
        before, key = json.dumps(e.scene.graph, sort_keys=True), _shown(e).key()
        node = e.terrain_add(what)["node"]
        if json.dumps(e.scene.graph, sort_keys=True) == before:
            continue  # the landform has it already
        e.undo()
        assert json.dumps(e.scene.graph, sort_keys=True) == before, what
        e.redo()
        if what == "water":
            e.undo()
            continue
        e.terrain_remove(node)
        assert _shown(e).key() == key, what
    with pytest.raises(CommandError):
        e.terrain_remove("nothing")


def test_starting_again_keeps_what_was_shaped_by_hand(tmp_path):
    e = _start()
    node = e.terrain_draw("raise", WAY, 150.0)["node"]
    e.terrain_start("mesas", build=False)
    assert node in e.scene.graph["nodes"] and any(s["kind"] == "sculpt" for s in _shown(e).stages)
    e.terrain_start(path=str(geotiff.write(tmp_path / "a.tif", _hills(), 10.0)), wide=1500.0, build=False)
    t = _shown(e)
    x0, _, x1, _ = t.extent()
    assert x1 - x0 == pytest.approx(1500.0, rel=0.02)
    with pytest.raises(CommandError):
        e.terrain_start("no such land")
    with pytest.raises(CommandError):
        e.terrain_start()


def test_a_long_work_out_can_be_stopped():
    calls = []

    def stop() -> bool:
        calls.append(1)
        return len(calls) > 3

    t = Terrain({"seed": 77, "size": 513, "cell": 16.0}, {"steps": 60})
    with pytest.raises(progress.Stopped), progress.reporting(lambda *a: None, stop):
        t.solve()
    assert not t.solved()


def test_water_comes_with_the_land_that_has_it():
    e = Engine()

    def pools():
        return [k for k, n in e.scene.graph["nodes"].items() if n["type"] == "terrain_water"]

    e.terrain_start("sea_cliffs", build=False)
    assert len(pools()) == 1 and e.effect_outputs()
    e.terrain_start("dune_sea", build=False)  # a dry land: the water goes, its look with it
    assert not pools() and not e.effect_outputs()
    assert not [k for k in e.scene.graph["nodes"] if k.startswith("water_")]
    e.terrain_draw("river", [[-800, 0], [0, 100], [900, 50]], size=30)
    e.terrain_draw("river", [[-800, 500], [0, 600], [900, 550]], size=30)
    assert len(pools()) == 1
    assert e.terrain_add("water")["node"] == pools()[0]
    e.undo()
    e.undo()
    assert not pools()  # with the stroke that brought it


def test_fine_ground_brings_loose_rocks_of_the_lands_own_stone():
    e = Engine()
    land = e.terrain_start("stony_desert")
    rocks = lambda: [ln["from"] for ln in e.scene.graph["links"] if ln["to"] == land["build"] and ln["in"] == "rocks"]  # noqa: E731
    assert not rocks()  # too small to see on the whole land
    e.terrain_build(size=256.0, cell=2.0, fine=0.05)
    e.terrain_build(size=256.0, cell=2.0, fine=0.05)
    assert len(rocks()) == 1 and e.scene.graph["nodes"][rocks()[0]]["params"]["preset"] == "sandstone_boulder"


def test_paint_goes_on_top_of_what_was_painted_since():
    e = _start()
    first = e.terrain_draw("grass", WAY, 150.0)["node"]
    e.terrain_draw("sand", WAY, 150.0)
    again = e.terrain_draw("grass", WAY, 150.0)["node"]
    assert again != first
    assert [s.get("material") for s in _shown(e).stages if s["kind"] == "cover"][-3:] == ["grass", "sand", "grass"]


def test_a_map_that_reads_the_land_follows_a_new_landform():
    e = _start()
    node = e.own_map_add("mine")["node"]
    read = lambda: [ln["from"] for ln in e.scene.graph["links"] if ln["to"] == node and ln["in"] == "terrain"]  # noqa: E731
    assert read()
    e.terrain_start("mesas", build=False)
    assert len(read()) == 1 and read()[0] in e.scene.graph["nodes"]


def test_a_river_drawn_across_mountains_gets_a_valley_the_erosion_wears():
    e = Engine()
    e.terrain_start(preset="alpine", build=False)
    way = [[-4000, -3000], [-1000, -500], [1500, 500], [4000, 3000]]

    def valley() -> list[dict]:
        return [n for n in e.scene.graph["nodes"].values() if n["type"] == "terrain_spline"]

    node = e.terrain_draw("river", way, size=40.0)["node"]
    river = e._terrain(None)[1].draft()
    before = Terrain(river.world, river.macro_params, river.features, [s for s in river.stages if s["kind"] != "river"])
    got, worn = (t.raster(-150, -150, 301, 301, 30.0) for t in (river, before))
    assert np.isfinite(got["water"]).any()
    assert np.percentile(np.abs(got["height"] - worn["height"]), 98) < 40.0  # the river lies in it: no trench cut through the hills
    (one,) = valley()
    moved = [[x, y + 400] for x, y in way]
    e.terrain_draw("river", moved, size=40.0, on=node)
    assert valley()[0]["params"]["points"] == e.scene.graph["nodes"][node]["params"]["points"] != one["params"]["points"]
    e.undo()
    e.undo()
    assert not valley() and node not in e.scene.graph["nodes"]


def test_a_drawn_range_rises_as_high_as_it_is_asked_to():
    e = Engine()
    e.terrain_start(preset="alpine", build=False)
    x, y = np.linspace(-2500, 2500, 60), np.zeros(60)
    was = e._terrain(None)[1].draft().sample(x, y)["height"]
    e.terrain_draw("range", [[-3500, 0], [3500, 0]], size=400.0, strength=300.0)
    rose = np.median(e._terrain(None)[1].draft().sample(x, y)["height"] - was)
    assert 150.0 < rose < 600.0


# -- lines that meet something ---------------------------------------------------------------------------------
def _at(e: Engine, *shares) -> list:
    half = _shown(e).extent()[2]
    return [[a * half, b * half] for a, b in shares]


def _look(t: Terrain, n: int = 300) -> dict:
    x0, _y0, x1, _y1 = t.extent()
    step = (x1 - x0) / n
    return t.draft().raster(round(x0 / step), round(x0 / step), n, n, step, surface=False)


def _hangs(got: dict) -> float:
    """How far water stands above dry ground right beside it, at worst."""
    h, w = got["height"], got["water"]
    wet, worst = np.isfinite(w), 0.0
    for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        for p, q in ((a, b), (b, a)):
            at = wet[p] & ~wet[q]
            worst = max(worst, float((w[p][at] - h[q][at]).max(initial=0.0)))
    return worst


def _cut(e: Engine) -> np.ndarray:
    """How deep the last river lies in the land there was before it."""
    t = _shown(e)
    last = max(i for i, s in enumerate(t.stages) if s["kind"] == "river")
    before = Terrain(t.world, t.macro_params, t.features, t.stages[:last])
    return _look(before)["height"] - _look(t)["height"]


def test_a_river_drawn_into_the_sea_ends_there():
    e = Engine()
    e.terrain_start(preset="sea_cliffs", build=False)
    was = _look(_shown(e))
    e.terrain_draw("river", _at(e, (0.1, 0.8), (0.05, 0.2), (0.15, -0.5)), size=40.0)
    now = _look(_shown(e))
    sea = np.isfinite(was["water"]) & (was["water"] - was["height"] > 3.0)
    assert np.isfinite(now["water"][sea]).mean() > 0.995 and now["water"][np.isfinite(now["water"])].min() > 44.9


@pytest.mark.parametrize("name, way", [
    ("canyon", [(0.95, 0.2), (0.2, -0.2), (-0.3, 0.3), (-0.95, 0.0)]),
    ("river_plain", [(0.4, -0.95), (0.45, 0.0), (0.4, 0.95)]),
])  # fmt: skip
def test_no_water_hangs_over_a_drawn_sea(name, way):
    e = Engine()
    e.terrain_start(preset=name, build=False)
    e.terrain_draw("coast", _at(e, *way), size=100.0)
    got, level = _look(_shown(e)), next(s["level"] for s in _shown(e).stages if s["kind"] == "sea")
    wet = np.isfinite(got["water"])
    assert wet.mean() > 0.2 and _hangs(got) < 1.5  # (behind the shore a river stands higher, in its bed)
    assert (got["water"][wet] < level + 0.1).mean() > 0.9


@pytest.mark.parametrize("name, tool, way, kw", [
    ("river_plain", "lower", [[-300, -400], [600, -400]], {"size": 300.0, "strength": 60.0}),
    ("river_plain", "valley", [[-2112, -1344], [192, 384], [2304, 1728]], {"size": 200.0, "strength": 150.0}),
])  # fmt: skip
def test_ground_lowered_beside_a_river_fills_up_to_it(name, tool, way, kw):
    e = Engine()
    e.terrain_start(preset=name, build=False)
    before = _look(_shown(e))
    e.terrain_draw(tool, way, **kw)
    got = _look(_shown(e))
    assert np.isfinite(got["water"]).mean() > 1.2 * np.isfinite(before["water"]).mean()  # a lake
    assert _hangs(got) < 6.0 and np.nanmax(np.where(np.isfinite(got["water"]), got["water"], np.nan)) < np.max(before["water"]) + 3.0


def test_a_sea_added_to_a_river_plain_leaves_the_river_running_into_it():
    e = Engine()
    e.terrain_start(preset="river_plain", build=False)
    before = _look(_shown(e))
    e.terrain_add("sea")
    got = _look(_shown(e))
    sea = next(s["level"] for s in _shown(e).stages if s["kind"] == "sea")
    behind = ~(np.abs(got["water"] - sea) < 0.1)
    here = np.isfinite(before["water"]) & behind
    assert 0.1 < (np.abs(got["water"] - sea) < 0.1).mean() < 0.5
    assert here.sum() > 100 and np.abs(got["height"] - before["height"])[here].max() < 1.0
    e.undo()
    assert not any(s["kind"] == "sea" for s in _shown(e).stages)


def test_rivers_that_join_on_a_steep_side_meet_at_one_level():
    e = Engine()
    e.terrain_start(preset="volcanic_island", build=False)
    e.terrain_draw("river", [[384, 192], [1536, 1152], [3648, 2304]], size=30.0)
    e.terrain_draw("river", [[384, -384], [1920, 384], [1152, 1920], [384, 3456]], size=25.0)
    end = [float(v) for v in [s for s in _shown(e).stages if s["kind"] == "river"][1]["points"].split(";")[-1].split()]
    got = _shown(e).draft().raster(round(end[0] / 8) - 30, round(end[1] / 8) - 30, 60, 60, 8.0, surface=False)
    assert _hangs(got) < 15.0  # (one ended in a pit 229 m deep)


@pytest.mark.parametrize("name", ["alpine", "granite_peaks"])
def test_rivers_that_join_in_mountains_meet_at_one_level(name):
    e = Engine()
    e.terrain_start(preset=name, build=False)
    e.terrain_draw("river", _at(e, (-0.7, 0.5), (0.0, 0.1), (0.7, -0.5)), size=22.0)
    e.terrain_draw("river", _at(e, (-0.5, -0.7), (0.1, 0.0), (0.6, 0.6)), size=18.0)
    end = [float(v) for v in [s for s in _shown(e).stages if s["kind"] == "river"][1]["points"].split(";")[-1].split()]
    got = _shown(e).draft().raster(round(end[0] / 2) - 100, round(end[1] / 2) - 100, 200, 200, 2.0, surface=False)
    assert _hangs(got) < 3.0  # (it stood 117 m over the other, and ran on past it and back)


def test_a_curve_does_not_swing_past_points_that_lie_close_together():
    line = np.array([[-2304.0, -3226.0], [461.0, 0.0], [523.0, 73.0]])
    way = densify(line, 8.0)
    assert np.allclose(way[-1], line[-1]) and (way.max(0) <= line[-1] + 1.0).all()


def test_a_coast_across_a_valley_leaves_no_lake_over_the_sea():
    e = Engine()
    e.terrain_start(preset="hills", build=False)
    e.terrain_draw("valley", [[-1500, 2500], [0, 1500], [1500, -2500]], size=250.0, strength=150.0)
    e.terrain_draw("coast", [[-3500, -2000], [0, -2400], [3500, -1800]])
    assert _hangs(_look(_shown(e).draft())) < 3.0


def test_a_river_in_mountains_runs_down_through_the_cliffs_to_the_sea():
    e = Engine()
    e.terrain_start(preset="alpine", build=False)
    e.terrain_draw("coast", [[-4300, -1800], [0, -1500], [4300, -2100]])
    e.terrain_draw("river", [[300, 3500], [0, 1000], [200, -2500]], size=35.0)
    t = _shown(e).draft()
    sea, end = (next(s for s in t.stages if s["kind"] == k) for k in ("sea", "river"))
    way = rivers.parse_points(end["points"])
    assert np.linalg.norm(np.diff(way, axis=0), axis=1).sum() < 1500.0  # it ends at its mouth, not far out in the sea
    assert t.sample(way[-1:, 0], way[-1:, 1])["water"][0] == pytest.approx(sea["level"], abs=2.0)


def test_a_moved_river_is_as_if_drawn_there():
    here, there = (((-0.7, 0.5), (0.0, 0.1), (0.7, -0.5)), ((-0.6, -0.6), (0.0, -0.3), (0.6, -0.7)))
    a, b = Engine(), Engine()
    for e in (a, b):
        e.terrain_start(preset="hills", build=False)
    n = a.terrain_draw("river", _at(a, *here), size=20.0)["node"]
    a.terrain_draw("river", _at(a, *there), size=20.0, on=n)
    b.terrain_draw("river", _at(b, *there), size=20.0)
    np.testing.assert_allclose(_look(_shown(a).draft())["height"], _look(_shown(b).draft())["height"], atol=0.5)


def test_ground_lowered_deep_stays_dry():
    e = Engine()
    e.terrain_start(preset="canyon", build=False)
    e.terrain_draw("lower", [[-1830.0, -4039.0]], size=400.0, strength=1100.0)
    assert not np.isfinite(_shown(e).draft().sample(np.array([-1830.0]), np.array([-4039.0]))["water"]).any()


def test_a_river_ends_in_the_river_it_meets():
    e = Engine()
    e.terrain_start(preset="river_plain", build=False)
    was = _look(_shown(e))["water"]
    line = _at(e, (0.0, 0.95), (0.15, 0.3), (-0.2, -0.3), (0.1, -0.95))
    n = e.terrain_draw("river", line, size=30.0)["node"]
    way = rivers.parse_points(e.scene.graph["nodes"][n]["params"]["points"])
    assert way[-1][1] > line[-1][1] + 1000.0
    assert np.isfinite(_look(_shown(e))["water"][np.isfinite(was)]).mean() > 0.97  # the first one runs on


def test_a_river_moved_into_hills_gets_its_valley_too():
    e = Engine()
    e.terrain_start(preset="salt_flat", build=False)
    n = e.terrain_draw("river", _at(e, (-0.5, -0.6), (-0.1, -0.3), (0.3, -0.5)), size=40.0)["node"]
    e.terrain_draw("river", _at(e, (-0.5, 0.0), (-0.4, 0.6), (-0.3, 0.95)), size=40.0, on=n)
    assert np.percentile(_cut(e), 99.5) < 80.0


@pytest.mark.parametrize("name, size", [("hills", 15.0), ("hills", 120.0), ("canyon", 120.0), ("salt_flat", 120.0)])
def test_a_river_of_any_width_cuts_no_trench(name, size):
    e = Engine()
    e.terrain_start(preset=name, seed=2, build=False)
    e.terrain_draw("river", _at(e, (0.0, 0.95), (0.15, 0.3), (-0.2, -0.3), (0.1, -0.95)), size=size)
    assert np.percentile(_cut(e), 99.5) < 60.0


@pytest.mark.parametrize("name", ["river_plain", "stony_desert", "hills", "tropical_island"])
def test_ranges_and_valleys_come_out_as_high_and_deep_as_asked(name):
    for tool, much in (("range", 300.0), ("valley", -200.0)):
        e = Engine()
        e.terrain_start(preset=name, build=False)
        way = np.linspace(*np.array(_at(e, (-0.6, -0.45), (0.6, 0.45))), 60)
        was = _shown(e).draft().sample(way[:, 0], way[:, 1])["height"]
        e.terrain_draw(tool, _at(e, (-0.8, -0.6), (0.8, 0.6)), size=400.0, strength=abs(much))
        got = float(np.median(_shown(e).draft().sample(way[:, 0], way[:, 1])["height"] - was))
        assert 0.4 < got / much < 1.7, (tool, got)


def test_another_seed_is_another_land():
    for name in ("volcanic_island", "mesas", "impact_crater", "river_plain"):
        a, b = (_look(preset(name, k), 160) for k in (1, 2))
        assert np.abs(a["height"] - b["height"]).mean() > 0.01 * np.ptp(a["height"]), name
    assert preset("river_plain", 2).stages[0]["seed"] != preset("river_plain").stages[0]["seed"]


def test_a_valley_with_no_way_out_shows_the_lake_that_fills_it():
    from orrunfx.core import nodegraph as G
    from orrunfx.core.terrain_commands import _water_of

    e = Engine()
    e.terrain_start("hills")
    e.terrain_draw("raise", [(900, -1500), (2000, -1200)], size=450.0, strength=180.0)
    assert _water_of(G.Graph(e.scene.graph)) is None  # dry land has no water to show
    e.terrain_draw("valley", [(200, 1300), (0, -200), (-700, -2200)], size=260.0, strength=220.0)
    x, y = np.linspace(200, -700, 40), np.linspace(-900, -2200, 40)
    assert np.isfinite(e._terrain(None)[1].draft().sample(*np.meshgrid(x, y))["water"]).any()
    assert _water_of(G.Graph(e.scene.graph)) is not None
    across = [np.isfinite(e._terrain(None)[1].sample(a + np.linspace(-600, 600, 241), np.full(241, b))["water"]).sum() * 5.0
              for a, b in ((-105.0, -500.0), (-210.0, -800.0), (-315.0, -1100.0), (-420.0, -1400.0))]
    assert max(across) > 1.2 * min(v for v in across if v)  # its shores go in and out, as nothing dug does
    e.undo()
    assert _water_of(G.Graph(e.scene.graph)) is None


def test_a_wider_land_is_still_shown_whole():
    e = Engine()
    e.terrain_start("hills")
    nodes = e.scene.graph["nodes"]
    land = next(k for k, n in nodes.items() if n["type"] == "terrain_macro")
    tile = next(k for k, n in nodes.items() if n["type"] == "terrain_to_field")
    was = nodes[tile]["params"]["size"]
    e.set_node_param(land, "cell", nodes[land]["params"]["cell"] * 2)
    assert abs(e.scene.graph["nodes"][tile]["params"]["size"] - 2 * was) <= 2
    e.set_node_param(tile, "size", 100.0)  # a tile the user chose stays
    e.set_node_param(land, "cell", 5.0)
    assert e.scene.graph["nodes"][tile]["params"]["size"] == 100.0
