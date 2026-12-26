# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene map's core (docs/plans/scene-map.md): proxies for every object kind, the Find filter grammar, the
height slice, the map's own camera, picking, the shot frustum, drawing speed, and the code-mode commands."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import scene_map as SM
from orrunfx_testing import assert_fast


def _town(n: int, seed: int = 1) -> list[SM.Proxy]:
    rng = np.random.default_rng(seed)
    side = int(math.ceil(math.sqrt(n)))
    out = []
    for i in range(n):
        lo = np.array([(i % side) * 12.0, (i // side) * 12.0, 0.0])
        out.append(SM.Proxy(f"b{i}", "rigid_box", SM.box(lo, lo + [8.0, 8.0, rng.uniform(4, 40)])))
    out.append(SM.Proxy("Ship", "rigid_box", SM.box([100, 100, 300], [160, 130, 320])))
    out.append(SM.Proxy("Pod", "rigid_box", SM.box([-20, -20, 0], [-18, -18, 2])))
    out.append(SM.Proxy("rubble", "breakable", SM.box([-15, -20, 0], [-14, -19, 1])))
    out.append(SM.Proxy("far rubble", "breakable", SM.box([400, 400, 0], [401, 401, 1])))
    out.append(SM.Proxy("lake", "liquid_body", SM.box([-50, -50, -1], [50, 50, 1])))
    return out


# -- proxies ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("preset", ["fluid_tank_gate", "cloth_gate", "destruction_gate", "dam_break"])
def test_every_object_of_a_preset_is_on_the_map(preset):
    e = Engine()
    e.new_scene(preset)
    items = e._map_proxies()
    assert {p.name for p in items} == set(e.scene.object_names()), "an object kind has no proxy"
    for p in items:
        assert p.corners.shape == (8, 3) and np.all(np.isfinite(p.corners)) and np.all(p.hi >= p.lo)


def test_proxy_boxes_match_the_objects_data():
    e = Engine()
    e.new_scene("fluid_tank_gate")
    for p in e._map_proxies():
        o = e.scene.find(p.name)
        if p.kind == "rigid_box":
            np.testing.assert_allclose((p.lo + p.hi) / 2, o.position, atol=1e-9)
            np.testing.assert_allclose((p.hi - p.lo) / 2, o.half_extents, atol=1e-9)
        elif p.kind == "liquid_body":
            np.testing.assert_allclose(p.lo, o.lo)
            np.testing.assert_allclose(p.hi, o.hi)


def test_shown_frame_positions_win_over_start_poses():
    e = Engine()
    e.new_scene("fluid_tank_gate")
    name = e.scene.rigid_boxes[0].name
    moved = SM.box([10, 10, 10], [11, 11, 11])
    p = next(q for q in SM.proxies(e.scene, {name: moved}) if q.name == name)
    np.testing.assert_allclose(p.lo, [10, 10, 10])


@pytest.mark.usefixtures("vulkan")
def test_a_stepped_sim_moves_the_proxies():
    e = Engine()
    e.new_scene("fluid_tank_gate")
    before = {p.name: p.lo.copy() for p in e._map_proxies() if p.kind == "rigid_box"}
    e.step(12)
    after = {p.name: p.lo for p in e._map_proxies() if p.kind == "rigid_box"}
    assert any(np.linalg.norm(after[n] - before[n]) > 1e-3 for n in before), "the map kept the start poses"


def test_brick_points_come_from_occupied_bricks():
    class Gen:  # a store with a dense top (1 brick) and a band level of 3 bricks
        origin, cell, levels = np.zeros(3), 0.1, 2

        def level(self, lv):
            return (np.array([[0, 0, 0], [1, 0, 0], [3, 2, 1]]) if lv == 0 else np.array([[0, 0, 0]]),)

    pts, corners = SM.brick_points(Gen())
    side = 8 * 0.1
    np.testing.assert_allclose(pts, (np.array([[0, 0, 0], [1, 0, 0], [3, 2, 1]]) + 0.5) * side)
    np.testing.assert_allclose(corners.min(0), [0, 0, 0])
    np.testing.assert_allclose(corners.max(0), [4 * side, 3 * side, 2 * side])
    few, _ = SM.brick_points(Gen(), limit=1)  # the band has too many: the top level's one brick
    assert len(few) == 1


def _person(n=600, seed=0):
    """Points over a T-posed person 1.75 m tall: trunk, head, two arms, two legs."""
    r = np.random.default_rng(seed)
    parts = [((-.2, -.1, .9), (.2, .1, 1.5)), ((-.1, -.1, 1.5), (.1, .1, 1.75)), ((-.9, -.05, 1.35), (-.2, .05, 1.45)),
             ((.2, -.05, 1.35), (.9, .05, 1.45)), ((-.18, -.08, 0), (-.04, .08, .9)), ((.04, -.08, 0), (.18, .08, .9))]
    return np.vstack([r.uniform(lo, hi, (n, 3)) for lo, hi in parts])


def _inside(pts, boxes, tol=1e-9):
    return np.any([np.all((pts >= c.min(0) - tol) & (pts <= c.max(0) + tol), axis=1) for c in boxes], axis=0)


def test_shape_boxes_follow_a_person_not_one_big_box():
    """Owner 2026-12-19: one box per object makes things hard to tell apart; a rough shape, not the full mesh."""
    pts = _person()
    boxes = SM.shape_boxes(pts)
    assert boxes is not None and 4 <= len(boxes) <= SM.MAX_SHAPE_BOXES
    assert _inside(pts, boxes).all()  # every point is covered
    vol = lambda c: float(np.prod(np.ptp(c, 0)))  # noqa: E731
    whole = vol(SM.box(pts.min(0), pts.max(0)))
    assert sum(vol(c) for c in boxes) < 0.4 * whole  # the empty space round arms and legs is gone
    # the space under an arm, beside the legs, is empty on the map
    assert not _inside(np.array([[0.6, 0.0, 0.5], [-0.6, 0.0, 0.5]]), boxes).any()


def test_shape_boxes_leave_a_plain_box_as_one_box():
    r = np.random.default_rng(1)
    assert SM.shape_boxes(r.uniform((0, 0, 0), (1, 2, 3), (2000, 3))) is None
    assert SM.shape_boxes(np.zeros((5, 3))) is None  # too few points to say


def test_mesh_objects_and_shown_characters_get_shape_boxes():
    from orrunfx.scene.scene import MeshCollider, Scene

    s = Scene()
    pts = _person()
    s.mesh_colliders.append(MeshCollider("statue", points=tuple(map(tuple, pts)), triangles=((0, 1, 2),),
                                         position=(10, 0, 0)))
    s.mesh_colliders.append(MeshCollider("moved", points=tuple(map(tuple, pts)), triangles=((0, 1, 2),)))
    got = {p.name: p for p in SM.proxies(s, shown={"moved": SM.box((50, 50, 0), (51, 51, 2))})}
    statue = got["statue"]
    assert statue.parts and len(statue.boxes) >= 4 and statue.as_dict()["shape_boxes"] == len(statue.parts)
    assert _inside(pts[::7] + (10, 0, 0), statue.boxes).all()
    assert got["moved"].parts is None  # its start-pose points are not where the shot has it: just its box
    posed = {p.name: p for p in SM.proxies(s, shown={"moved": SM.box((50, 50, 0), (51, 51, 2))},
                                           shapes={"moved": pts + (50, 50, 0)})}["moved"]
    assert posed.parts and _inside(pts[::7] + (50, 50, 0), posed.boxes).all()


def test_pick_misses_the_empty_space_inside_an_objects_box():
    pts = _person()
    item = SM.Proxy("guy", "character", SM.box(pts.min(0), pts.max(0)), parts=SM.shape_boxes(pts))
    cam = SM.MapCamera("side")  # looking along +y at the person's front
    cam.fit(item.lo, item.hi, 800, 600)
    (chest,), _ = cam.project([[0.0, 0.0, 1.2]], 800, 600)
    (under_arm,), _ = cam.project([[0.6, 0.0, 0.5]], 800, 600)
    assert SM.pick(cam, [item], *chest, 800, 600) == "guy"
    assert SM.pick(cam, [item], *under_arm, 800, 600) is None


def test_brick_objects_get_a_shape_round_their_bricks():
    class Gen:  # an L of bricks
        origin, cell, levels = np.zeros(3), 0.125, 1

        def level(self, lv):
            a = [[x, 0, z] for x in range(12) for z in range(2)] + [[0, 0, z] for z in range(2, 12)]
            return (np.array(a),)

    class S:
        bricks = [{"name": "L"}]

        def objects(self):
            return []

    (p,) = SM.proxies(S(), brick_gen=lambda n: Gen())
    assert p.points is not None and p.parts and len(p.parts) >= 2
    assert _inside(p.points, p.boxes).all()
    side = 8 * 0.125
    for c in p.parts:  # each box reaches half a brick past the centres it holds
        assert np.all(np.ptp(c, 0) >= side - 1e-9)


# -- Find filters and the slice -----------------------------------------------------------------------------------
def test_query_grammar():
    q = SM.parse_query("tower type:debris near:Pod,20 above:5 below:80m")
    assert q.words == ["tower"] and q.types == ["debris"] and q.near == [("Pod", 20.0)]
    assert q.above == 5.0 and q.below == 80.0 and not q.errors
    assert SM.parse_query("near:Pod").near == [("Pod", SM.NEAR_DEFAULT)]
    assert SM.parse_query("above:high").errors
    assert SM.parse_query("odd:name").words == ["odd:name"]  # an unknown key is part of a name
    assert SM.parse_query("  ").empty


def test_mockup_filter_type_debris_near_pod():
    items = _town(50)
    found = {p.name for p in SM.matches(items, "type:debris near:Pod")}
    assert found == {"rubble"}, found  # the far rubble is 400 m away
    assert {p.name for p in SM.matches(items, "type:debris")} == {"rubble", "far rubble"}
    assert SM.matches(items, "near:NoSuchThing") == []


def test_filters_by_name_type_and_height():
    items = _town(50)
    assert [p.name for p in SM.matches(items, "ship")] == ["Ship"]
    assert {p.name for p in SM.matches(items, "above:100")} == {"Ship"}
    assert "Ship" not in {p.name for p in SM.matches(items, "below:100")}
    assert {p.kind for p in SM.matches(items, "type:fluid")} == {"liquid_body"}
    assert {p.kind for p in SM.matches(items, "type:rigid_box")} == {"rigid_box"}


def test_height_slice_hides_what_is_above_or_below():
    items = _town(50)
    kept = {p.name for p in SM.height_slice(items, 0, 120)}
    assert "Ship" not in kept and "Pod" in kept
    assert {p.name for p in SM.height_slice(items, 250, None)} == {"Ship"}
    assert len(SM.height_slice(items, None, None)) == len(items)


# -- the map camera and picking -----------------------------------------------------------------------------------
def test_plan_looks_down_with_north_up_and_side_shows_height_up():
    cam = SM.MapCamera("plan")
    xy, _ = cam.project(np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 5]]), 100, 100)
    assert xy[1, 1] < xy[0, 1] and xy[2, 0] > xy[0, 0]  # +Y up the screen, +X right
    np.testing.assert_allclose(xy[3], xy[0])  # height does not move a point in plan
    cam.set_view("side")
    xy, _ = cam.project(np.array([[0, 0, 0], [0, 0, 1], [0, 5, 0]]), 100, 100)
    assert xy[1, 1] < xy[0, 1]  # height up
    np.testing.assert_allclose(xy[2], xy[0])  # depth along the view does not move a point in side


def test_ray_is_the_inverse_of_project():
    cam = SM.MapCamera("3d")
    cam.orbit(30, -10)
    cam.target = np.array([3.0, -2.0, 1.0])
    cam.scale = 17.0
    p = np.array([[1.5, 2.0, 4.0]])
    xy, _ = cam.project(p, 640, 480)
    o, d = cam.ray(*xy[0], 640, 480)
    t = float((p[0] - o) @ d)
    np.testing.assert_allclose(o + t * d, p[0], atol=1e-6)


def test_fit_shows_everything():
    items = _town(200)
    cam = SM.MapCamera("3d")
    cam.fit(*SM.bounds(items), 800, 600)
    xy, _ = cam.project(np.concatenate([p.corners for p in items]), 800, 600)
    assert xy.min() >= -1 and xy[:, 0].max() <= 801 and xy[:, 1].max() <= 601


def test_zoom_keeps_the_point_under_the_mouse():
    cam = SM.MapCamera("plan")
    cam.scale = 10.0
    o0, _ = cam.ray(300, 100, 800, 600)
    cam.zoom(2.0, (300, 100), 800, 600)
    o1, _ = cam.ray(300, 100, 800, 600)
    np.testing.assert_allclose(o0[:2], o1[:2], atol=1e-9)


def test_pick_nearest_box_and_volumes_last():
    items = _town(4)
    cam = SM.MapCamera("plan")
    cam.fit(*SM.bounds(items), 800, 600)
    pod = next(p for p in items if p.name == "Pod")
    xy, _ = cam.project([(pod.lo + pod.hi) / 2], 800, 600)
    assert SM.pick(cam, items, *xy[0], 800, 600) == "Pod"  # inside the lake's box, but the lake is a volume
    lake_only, _ = cam.project([[-40.0, -40.0, 0.0]], 800, 600)
    assert SM.pick(cam, items, *lake_only[0], 800, 600) == "lake"
    assert SM.pick(cam, items, 1, 1, 800, 600) is None


def test_orbit_never_moves_a_shot_camera():
    from orrunfx.scene.scene import Scene

    sc = Scene()
    sc.render.camera = {"eye": [1, 2, 3], "target": [0, 0, 0], "fov": 40.0}
    cam = SM.MapCamera("3d")
    for _ in range(5):
        cam.orbit(40, 15)
        cam.pan(10, 5)
        cam.zoom(1.3)
    assert sc.render.camera == {"eye": [1, 2, 3], "target": [0, 0, 0], "fov": 40.0}


def test_shot_frustum_corners_land_on_the_shot_cameras_image_corners():
    """Second method: the app's own orbit camera projects the frustum's far corners to the picture's corners."""
    pytest.importorskip("PySide6")
    from orrunfx.app.viewport import OrbitCamera

    oc = OrbitCamera()
    oc.target = np.array([2.0, 1.0, 0.5])
    oc.yaw, oc.pitch, oc.distance = math.radians(30), math.radians(20), 6.0
    w, h = 1600, 900
    apex, far = SM.shot_frustum(oc.eye(), oc.target, oc.fov, w / h)
    np.testing.assert_allclose(apex, oc.eye())
    xy, z = oc.project(far, w, h)
    assert np.all(z > 0)
    np.testing.assert_allclose(xy, [[0, 0], [w, 0], [w, h], [0, h]], atol=1e-6)


# -- drawing and speed --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from orrunfx.render import preview

    return preview.ensure_qt()


def test_town_of_5000_draws_fast(qt, tmp_path):
    from orrunfx.render import scene_map_draw as D

    items = _town(5000)
    shot = {"eye": np.array([-20.0, -20, 10]), "target": np.array([60.0, 60, 5]), "fov": 0.7, "aspect": 16 / 9}
    for view in SM.VIEWS:
        cam = SM.MapCamera(view)
        cam.fit(*SM.bounds(items), 1024, 640)
        D.render_png(items[:10], cam, 1024, 640, tmp_path / "warm.png")  # fonts load once
        t = time.perf_counter()
        r = D.render_png(items, cam, 1024, 640, tmp_path / f"{view}.png",
                         D.MapDraw(selected="Pod", shot=shot, slice=(0, 400), title="5,005 objects"))
        assert_fast(time.perf_counter() - t, 0.6, f"drawing a 5,000-object town ({view})")
        assert r["drawn"] == len(items) and r["labels"] >= 2  # Pod (selected) and the shot camera at least


def test_picture_shows_the_selection_in_orange_red(qt, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from orrunfx.render import scene_map_draw as D

    items = _town(9)
    cam = SM.MapCamera("plan")
    cam.fit(*SM.bounds([p for p in items if p.name.startswith("b")]), 400, 300)
    r = D.render_png(items, cam, 400, 300, tmp_path / "sel.png", D.MapDraw(selected="b4", labels=False))
    img = QImage(r["image"])
    p = next(q for q in items if q.name == "b4")
    xy, _ = cam.project([(p.lo + p.hi) / 2], 400, 300)
    c = QColor(img.pixel(int(xy[0, 0]), int(xy[0, 1])))
    assert c.red() > 200 and c.red() > c.blue() + 40, c.name()


# -- code mode ----------------------------------------------------------------------------------------------------
def test_scene_map_command_headless(qt, tmp_path):
    e = Engine()
    e.new_scene("destruction_gate")
    r = e.scene_map(view="3d", path=str(tmp_path / "m.png"))
    assert r["count"] == len(e.scene.object_names()) == len(r["objects"])
    assert os.path.exists(r["image"]) and "scene map, 3d view" in r["caption"]
    some = e.scene.object_names()[0]
    r = e.scene_map(query=some, picture=False)
    assert [o["name"] for o in r["objects"]] == [some] and "image" not in r
    with pytest.raises(CommandError):
        e.scene_map(view="isometric")
    with pytest.raises(CommandError):
        e.scene_map(query="above:high")


def test_select_and_fly_headless_check_the_name_and_call_the_app_hook():
    e = Engine()
    e.new_scene("fluid_tank_gate")
    name = e.scene.object_names()[0]
    assert e.map_select(name)["source"] == "offscreen"
    with pytest.raises(CommandError):
        e.map_fly_to("nothing by that name")
    calls = []
    e.view_hook = lambda action, n: calls.append((action, n))
    assert e.map_fly_to(name)["source"] == "app"
    assert e.map_select(name)["source"] == "app"
    assert calls == [("fly_to", name), ("select", name)]


def test_map_commands_reach_code_mode():
    from orrunfx.agent import codemode

    hits = [m.split("(")[0] for m in codemode.search("map of the objects in the scene, fly the view to one")["matches"]]
    assert {"scene_map", "map_fly_to"} <= set(hits[:5]), hits
