# SPDX-License-Identifier: GPL-3.0-or-later
"""A made-up photo of made-up land, taken by plain ray marching (not by orrunfx.photo.land), is matched, traced and laid back on the
land through the commands. No network is needed: the sky and the patch are told by their colour."""

import json
import math

import numpy as np
import pytest

from orrunfx_photo_scene import BOX, SIZE, SPOT, TRUE, WIDE, hills, shoot

from orrunfx.core.commands import CommandError, Engine
from orrunfx.photo import land as L
from orrunfx.photo import lens, models, solve, work
from orrunfx.terrain.images import write_png

@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    img, at, hit = shoot()
    return str(write_png(tmp_path_factory.mktemp("photo") / "hills.png", img)), at, hit


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_PHOTO_MODELS", str(tmp_path / "none"))
    monkeypatch.setattr(Engine, "_photo_land", lambda self, needed=False: (L.Land(hills, BOX), "hills"))
    return Engine()


def started(e, path, eye=(0, 0, 0), turn=0.0, longer=1.0):
    """The photo with a camera ``eye`` metres and ``turn`` degrees off the right one."""
    got = e.photo_match(path)
    a = math.radians(turn)
    f = TRUE.turn[2]
    f = np.array([f[0] * math.cos(a) - f[1] * math.sin(a), f[0] * math.sin(a) + f[1] * math.cos(a), f[2]])
    at = TRUE.eye + eye
    at[2] = float(hills(at[0], at[1])) + 30.0
    e.aim_camera(got["camera"], at.tolist(), (at + 50 * f).tolist(), TRUE.fov() * longer)
    return got


def test_photo_match_sets_up_a_camera_in_one_step(engine, shot):
    before = len(engine.get_history()["undo"])
    got = engine.photo_match(shot[0])
    assert got["size"] == [*SIZE] and not got["models"]
    assert len(engine.get_history()["undo"]) == before + 1
    assert engine.list_cameras()["in_use"] == got["camera"] and engine.list_cameras()["cameras"][0]["size"] == [*SIZE]
    assert engine.get_view_settings()["picture"].endswith("hills.png")
    engine.undo()
    assert not engine.list_cameras()["cameras"]


def test_points_find_the_camera_and_survive_saving(engine, shot, tmp_path):
    path, at, hit = shot
    started(engine, path, (25, -20, 0), 8, 1.2)
    ys, xs = np.nonzero(hit)
    pick = np.random.default_rng(3).choice(len(ys), 9, replace=False)
    engine.photo_known(points=[{"px": [xs[i] + 0.5, ys[i] + 0.5], "at": at[ys[i], xs[i]].tolist()} for i in pick])
    got = engine.photo_solve()
    assert got["error"] < 0.05 and np.linalg.norm(np.subtract(got["at"]["eye"], TRUE.eye)) < 0.1
    assert abs(got["at"]["fov"] - TRUE.fov()) < 0.05 and abs(got["at"]["roll"] - 1.5) < 0.05
    engine.save_scene(str(tmp_path / "a.orrun"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "a.orrun"))
    info = e2.photo_info()
    assert max(p["error"] for p in info["points"]) < 0.1 and np.allclose(info["at"]["eye"], TRUE.eye, atol=0.1)


@pytest.mark.parametrize("anywhere", [False, True])
def test_the_skyline_turns_the_camera(engine, shot, anywhere):
    path = shot[0]
    started(engine, path, (0, 0, 0), 130 if anywhere else 7, 1.1)
    engine.photo_outline("sky", [[240, 12]], same_colour=True)
    got = engine.photo_solve(move=False, sky="sky", any_direction=anywhere)
    ahead = np.subtract(got["at"]["target"], got["at"]["eye"])
    off = math.degrees(math.acos(min(1.0, float(ahead @ TRUE.turn[2]) / np.linalg.norm(ahead))))
    assert got["skyline"] < 0.6 and off < 0.2 and abs(got["at"]["fov"] - TRUE.fov()) < 0.3


def test_the_shore_tells_where_the_camera_stood(engine, shot):
    started(engine, shot[0], (6, -5, 0), 3)
    engine.photo_outline("sky", [[240, 12]], same_colour=True)
    p, _z = TRUE.project([[-90.0, 120.0, 5.0]])
    engine.photo_outline("lake", [p[0].tolist()], same_colour=True, reach=0.06)
    got = engine.photo_solve(sky="sky", shoreline="lake")
    assert got["skyline"] < 0.7 and got["shoreline"] < 1.2
    assert np.linalg.norm(np.subtract(got["at"]["eye"], TRUE.eye)) < 2.5  # it started 8 m off


def test_a_traced_patch_comes_back_where_it_lies(engine, shot):
    path, _at, _hit = shot
    started(engine, path)
    engine.aim_camera("hills", TRUE.eye.tolist(), (TRUE.eye + 50 * TRUE.turn[2]).tolist(), TRUE.fov(), 1.5)
    img = work.picture(path)
    ys, xs = np.nonzero((img[..., 0] > 180) & (img[..., 1] < 60))
    p = np.array([[np.median(xs) + 0.5, np.median(ys) + 0.5]])
    traced = engine.photo_outline("patch", [p[0].tolist()], same_colour=True)
    assert traced["rings"] >= 1 and traced["score"] is None
    got = engine.photo_paint("patch", "Snow", soft=2.0, close=0.0)
    rings = [np.array(r) for r in engine.own_maps()["maps"][0]["marks"][0]["rings"]]
    # what the land shows of the patch, counted on a grid by looking from the eye at each place
    g = np.arange(-60, 60, 0.5)
    X, Y = np.meshgrid(SPOT[0] + g, SPOT[1] + g)
    on = np.hypot(X - SPOT[0], Y - SPOT[1]) < WIDE
    P = np.stack([X[on], Y[on], hills(X[on], Y[on])], 1)
    t = np.linspace(0.02, 0.985, 400)[:, None, None]
    way = TRUE.eye + t * (P - TRUE.eye)
    px, _ = TRUE.project(P)
    seen = (way[..., 2] > hills(way[..., 0], way[..., 1])).all(0) & (px >= 0).all(1) & (px <= SIZE).all(1)
    assert abs(got["square_metres"] - 0.25 * seen.sum()) < 0.06 * 0.25 * seen.sum()
    assert max(np.hypot(*(r - SPOT).T).max() for r in rings) < WIDE + 3.0
    assert got["on_land"] > 0.99
    # laid again it replaces itself; beside it another outline gets a mark of its own; each is one step
    steps = len(engine.get_history()["undo"])
    engine.photo_paint("patch", "Snow", close=0.0)
    assert len(engine.own_maps()["maps"][0]["marks"]) == 1 and len(engine.get_history()["undo"]) == steps + 1
    engine.photo_outline("by hand", rings=[[[200, 200], [260, 200], [260, 240], [200, 240]]])
    engine.photo_paint("by hand", "Snow")
    assert len(engine.own_maps()["maps"][0]["marks"]) == 2


def test_ground_behind_a_ridge_stays_bare():
    """A mask over the whole photo reaches only what the eye can see."""
    def wall(x, y):
        return np.where((y > 40) & (y < 50), 10.0, 0.0)

    land = L.Land(wall, (-200.0, -200.0, 200.0, 200.0))
    cam = lens.PhotoCamera((400, 300), np.array([0.0, 0.0, 5.0]), lens.looking([0, 0, 5], [0, 45, 5]), 2.0)
    t = L.for_camera(land, cam)
    got = L.lay(np.ones((300, 400), np.float32), cam, land, t, 0.5)
    assert max(r[:, 1].max() for r in got.rings) < 43 and got.square_metres > 100
    p = L.hit(t, cam.rays([[200.5, 200.5], [200.5, 10.0]]))
    assert np.isnan(p[1]).all()
    back, _z = cam.project(p[:1])
    assert np.abs(back - [200.5, 200.5]).max() < 0.2


def test_what_stands_in_front_is_left_out():
    land = L.Land(lambda x, y: 0.05 * np.maximum(y, 0), (-300.0, -300.0, 300.0, 300.0))
    cam = lens.PhotoCamera((400, 300), np.array([0.0, 0.0, 6.0]), lens.looking([0, 0, 6], [0, 60, 2]), 1.6)
    t = L.for_camera(land, cam)
    far = L.distances(t, cam, 1)
    near = np.where(np.isfinite(far), 3.0 / np.maximum(far, 1) ** 0.7, 0.0)
    near[100:260, 180:220] = 3.0 / 4.0**0.7  # someone 4 m away
    f = L.in_front(near.astype(np.float32), t, cam)
    assert f[30:60, 47:53].min() > 0.5 and f[:, :40].max() < 0.5


def test_refusals_say_what_to_do(engine, shot):
    with pytest.raises(CommandError, match="no photo yet"):
        engine.photo_info()
    with pytest.raises(CommandError, match="can't read the photo"):
        engine.photo_match("nowhere.png")
    engine.photo_match(shot[0])
    with pytest.raises(CommandError, match="photo models aren't installed"):
        engine.photo_outline("x", [[10, 10]])
    with pytest.raises(CommandError, match="outside the photo"):
        engine.photo_outline("x", [[1000, 10]], same_colour=True)
    with pytest.raises(CommandError, match="not enough to go by"):
        engine.photo_solve()
    with pytest.raises(CommandError, match="no outline 'snow'"):
        engine.photo_paint("snow")
    with pytest.raises(CommandError, match="models"):
        engine.photo_solve(skyline=True)
    with pytest.raises(CommandError, match="one of x, -x"):
        engine.photo_known(lines=[{"axis": "up", "from": [0, 0], "to": [9, 9]}])
    engine.photo_outline("x", [[240, 12]], same_colour=True)
    assert engine.photo_remove_outline("X") == {"outlines": []}


def test_a_better_scan_keeps_what_is_known(engine, shot, tmp_path):
    engine.photo_match(shot[0])
    engine.photo_known(points=[{"px": [100, 50], "at": [1, 2, 3]}])
    img = np.repeat(np.repeat(shoot_small(shot[0]), 2, 0), 2, 1)
    engine.photo_match(str(write_png(tmp_path / "big.png", img)), photo="photo")
    info = engine.photo_info()
    assert info["size"] == [960, 640] and info["points"][0]["px"] == [200, 100]
    with pytest.raises(CommandError, match="another shape"):
        engine.photo_match(str(write_png(tmp_path / "odd.png", img[:300])), photo="photo")


def shoot_small(path):
    from orrunfx.photo.outline import read

    return read(path)


def test_pictures_and_the_simulation_ignores_the_photo(engine, shot, tmp_path):
    from orrunfx.camera.nodes import without

    started(engine, shot[0])
    engine.photo_outline("sky", [[240, 12]], same_colour=True)
    for what in ("outlines", "land"):
        got = engine.photo_picture(str(tmp_path / f"{what}.png"), what, size=240)
        assert got["size"] == [240, 160] and (tmp_path / f"{what}.png").stat().st_size > 1000
    assert not without(engine.scene.graph)["nodes"]
    json.dumps(engine.photo_info())


def test_outlines_as_rings_come_back_as_the_same_mask():
    y, x = np.mgrid[0:120, 0:200]
    m = ((np.hypot(x - 80, y - 60) < 40) & ~(np.hypot(x - 85, y - 60) < 15)).astype(np.float32)
    rings = work.rings_of(m, 0)
    assert len(rings) == 2 and ((work.mask_of(rings, (200, 120)) > 0.5) != (m > 0.5)).mean() < 0.002


@pytest.mark.skipif(not models.available(), reason="the photo models aren't installed (orrunfx-components install photo-models)")
def test_the_networks_outline_a_thing_and_tell_near_from_far(shot):
    rgb = work.picture(shot[0])
    p, _z = TRUE.project([[*SPOT, float(hills(*SPOT))]])
    m, score = models.outline(rgb, "t", [(*p[0], True)])
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 80)
    assert score > 0.7 and ((m > 0.5) & red).sum() / ((m > 0.5) | red).sum() > 0.9
    x0, y0, x1, y1 = np.nonzero(red.any(0))[0][0], np.nonzero(red.any(1))[0][0], np.nonzero(red.any(0))[0][-1], np.nonzero(red.any(1))[0][-1]
    m, _score = models.outline(rgb, "t", [], [float(x0), float(y0), float(x1), float(y1)])
    assert ((m > 0.5) & red).sum() / ((m > 0.5) | red).sum() > 0.9
    assert models.nearness(rgb).shape == rgb.shape[:2]


def test_level_water_has_one_shore():
    s = L.shoreline(L.Land(hills, BOX), None, -90.0, 120.0, 150.0)
    r = np.hypot(s[:, 0] + 90, s[:, 1] - 120)
    assert len(s) > 200 and np.abs(r - np.median(r)).max() < 3.0 and abs(np.median(r) - 61.5) < 3.0
    assert solve.Shore(np.zeros((10, 10))).far is None


def test_without_move_lines_and_an_origin_leave_the_place_alone(engine, shot):
    started(engine, shot[0])
    lines = []
    for axis, way in (("x", (40, 0, 0)), ("y", (0, 40, 0))):
        for z in (-20.0, 25.0):
            a = TRUE.eye + 150 * TRUE.turn[2] + [0, 0, z]
            p, _z = TRUE.project([a, a + way])
            lines.append({"axis": axis, "from": p[0].tolist(), "to": p[1].tolist()})
    engine.photo_known(lines=lines, zero=[200, 150])
    before = engine.photo_info()["at"]["eye"]
    engine.photo_solve(move=False)
    assert np.allclose(engine.photo_info()["at"]["eye"], before, atol=1e-6)


def test_the_sky_can_be_clicked_where_the_networks_know_it(engine, shot, monkeypatch):
    monkeypatch.setattr(models, "available", lambda: True)
    monkeypatch.setattr(work, "sky", lambda path: (shot[2] == 0).astype(np.float32))
    engine.photo_match(shot[0])
    assert engine.photo_outline("Sky", [[240, 12]], same_colour=True)["share"] > 0.1


def test_rings_of_a_ragged_mask_never_cross():
    from scipy.ndimage import gaussian_filter

    m = (gaussian_filter(np.random.default_rng(5).normal(size=(70, 90)), 2.0) > 0.02).astype(np.float32)
    sides = np.array([[*a, *b] for r in work.rings_of(m, 0) for a, b in zip(r, r[1:] + r[:1], strict=True) if a != b])
    p, d = sides[:, :2], sides[:, 2:] - sides[:, :2]

    def side(q):  # which side of each edge (rows) each point (columns) is on
        return np.sign(d[:, None, 0] * (q[None, :, 1] - p[:, None, 1]) - d[:, None, 1] * (q[None, :, 0] - p[:, None, 0]))

    split = side(p) * side(sides[:, 2:]) < 0
    assert len(sides) > 200 and not (split & split.T).any()


def test_a_real_terrain_is_seen_and_painted(tmp_path, shot):
    e = Engine()
    e.create_node("terrain_macro", "land", {"size": 128, "cell": 16.0, "steps": 1, "uplift": 0.0, "base_relief": 60.0})
    land, key = e._photo_land(needed=True)
    x, y = np.array([10.0, -120.0]), np.array([30.0, 200.0])
    _n, t = e._terrain(None)
    assert np.allclose(land.height(x, y), np.maximum(t._eval(x, y)[0], t._eval(x, y)[1]["water"])) and key == t.key()
    near = L.round_eye(land, np.array([0.0, 0.0, 0.0]), -np.pi, np.pi, 1500, 1500)
    assert np.abs(near.height(x, y) - land.height(x, y)).max() < 0.5
    got = e.photo_match(shot[0])
    z = float(land.height(np.array([0.0]), np.array([0.0]))[0])
    e.aim_camera(got["camera"], [0.0, 0.0, z + 120.0], [150.0, 150.0, z], 50.0)
    e.photo_outline("spot", rings=[[[200, 200], [260, 200], [260, 240], [200, 240]]])
    done = e.photo_paint("spot")
    assert done["on_land"] > 0.99 and done["square_metres"] > 1.0


def test_cutting_out_leaves_no_slivers():
    m, bush = np.zeros((300, 400), np.float32), np.zeros((300, 400), np.float32)
    m[20:80, 50:200] = 1.0  # snow far from it
    m[100:160, 50:90] = 1.0  # snow that reaches into it
    m[200:260, 300:340] = 1.0  # flowers, all but a fringe inside
    bush[130:300], bush[199:262, 299:339] = 1.0, 1.0
    bush[130:300, 340:] = 0.0
    bush[190:270, 338:342] = 0.0
    got = work.cut_out(m, [bush]) > 0.5
    assert got[20:80, 50:200].all() and got[100:130, 50:90].all() and got.sum() == 60 * 150 + 30 * 40
