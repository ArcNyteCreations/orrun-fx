# SPDX-License-Identifier: GPL-3.0-or-later
"""Lit lights a closed room with every lamp (docs/plans/lit-lamps.md): by formula, with shadows, drawn again only on change."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("slangpy")
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.look import Light, Look, World  # noqa: E402

DARK = World(kind="const", color=(0.0, 0.0, 0.0))
W, H = 240, 160


@pytest.fixture(scope="module")
def vk_app():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    return app


def _boxes(*boxes):
    from orrunfx.app.geo_overlay import OverlayMesh

    P, T = [], []
    for lo, hi in boxes:
        lo, hi = np.array(lo, float), np.array(hi, float)
        c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * (hi - lo) + lo
        for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            k = len(P)
            P += [c[i] for i in q]
            T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    P, T = np.array(P, np.float32), np.array(T, np.uint32)
    return OverlayMesh(points=P, tris=T, label="room", edges=P[T[:, [0, 1, 1, 2, 2, 0]]].reshape(-1, 3))


ROOM = (((-4, -3, -0.1), (4, 3, 0)), ((-4, -3, 3), (4, 3, 3.1)), ((-4.1, -3, 0), (-4, 3, 3)), ((4, -3, 0), (4.1, 3, 3)),
        ((-4, 3, 0), (4, 3.1, 3)))  # fmt: skip


@pytest.fixture
def room(vk_app):
    from orrunfx.app.vk.viewport import VulkanViewport

    vp = VulkanViewport()
    vp.resize(W, H)
    vp.show()
    vp.set_shading("lit")
    vp.film_look["supersample"] = False
    vp.shows_floor = lambda: False
    c = vp.camera
    c.target, c.yaw, c.pitch, c.distance, c.fov = np.array([0.0, 1.0, 1.0]), math.pi / 2, math.radians(20), 3.2, math.radians(70)
    vp.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], liquid_bodies=[]))
    vp.overlay_display = _boxes(*ROOM)
    yield vp
    vp.close()


def _pixels(img) -> np.ndarray:
    a = np.frombuffer(img.convertToFormat(QImage.Format.Format_RGB32).constBits(), np.uint8)
    return a.reshape(img.height(), img.width(), 4)[..., :3].astype(int)


def _light(vp, *lamps) -> np.ndarray:
    """The linear picture (H, W) under these lamps."""
    vp.set_look(Look(lights=lamps, world=DARK))
    vp.render_to_image(W, H)
    return vp._film_pass.t["hdr"].to_numpy()[..., :3].mean(-1)


def _at(vp, *p) -> tuple[int, int]:
    s, _ = vp.camera.project(np.array(p, float), W, H)
    return round(float(s[0][1])), round(float(s[0][0]))


def test_a_closed_room_is_lit_by_every_lamp(room):
    """What Lit did before: only the strongest lamp, as a sun that the ceiling hides: a black picture."""
    a = Light("a", "point", power=40.0, position=(-3.0, 1.0, 2.0), size=0.05)
    b = Light("b", "spot", power=200.0, position=(2.0, 0.0, 2.8), direction=(0.0, 0.5, -1.0), size=0.05, spot_angle=60.0)
    c = Light("c", "area", power=30.0, position=(0.0, 1.0, 2.9), size=0.5)
    each = [_light(room, li) for li in (a, b, c)]
    assert all(e.max() > 0.01 for e in each)
    both = _light(room, a, b, c)
    assert np.allclose(both, sum(each), atol=0.02 * both.max(), rtol=0.03)
    assert (both > 1e-3).mean() > 0.95


def test_light_on_the_floor_follows_the_formulas(room):
    """Blender's units: a point lamp gives P / (4 pi d^2), a small area lamp P cos / (pi d^2) facing it."""
    y, x = _at(room, 0.0, 1.5, 0.0)
    point = _light(room, Light("p", "point", power=100.0, position=(0.0, 1.5, 2.0), size=0.02))[y, x]
    area = _light(room, Light("a", "area", power=100.0, position=(0.0, 1.5, 2.0), size=0.05))[y, x]
    far = _light(room, Light("p", "point", power=100.0, position=(0.0, 1.5, 1.0), size=0.02))[y, x]
    assert area / point == pytest.approx(4.0, rel=0.03)
    assert far / point == pytest.approx(4.0, rel=0.08)
    warm = Light("p", "point", power=100.0, position=(0.0, 1.5, 2.0), size=0.02, diffuse=0.0, glossy=0.0)
    assert _light(room, warm)[y, x] == 0.0


def test_lamps_cast_shadows_and_a_still_scene_keeps_them(room):
    room.overlay_display = _boxes(*ROOM, ((-0.5, 1.2, 0.9), (0.5, 2.2, 1.0)))
    lamp = Light("p", "point", power=100.0, position=(0.0, 1.7, 2.5), size=0.02)
    y, x = _at(room, 0.3, 1.0, 0.0)
    lit = _light(room, lamp)
    shadows = room._film_pass.lamps
    assert shadows.drawn == 6 and not shadows.waiting
    free = _light(room, Light("p", "point", power=100.0, position=(0.0, 1.7, 2.5), size=0.02, cast_shadow=False))
    assert free[y, x] > 0.01 and lit[y, x] < 0.02 * free[y, x]  # under the shelf
    y2, x2 = _at(room, 2.5, 1.5, 0.0)
    assert lit[y2, x2] == pytest.approx(free[y2, x2], rel=0.02)  # beside it
    _light(room, lamp)
    room.camera.distance = 3.0
    _light(room, lamp)
    assert shadows.drawn == 0  # the camera moved, the light did not
    room.overlay_display = _boxes(*ROOM)
    assert _light(room, lamp)[_at(room, 0.3, 1.0, 0.0)] > 0.01
    assert shadows.drawn == 6


def test_the_suns_shadow_is_drawn_again_only_on_change(room):
    room.overlay_display = _boxes(*ROOM[:1], ((-0.5, 1.2, 0.9), (0.5, 2.2, 1.0)))
    sun = Light("s", "sun", power=3.0, direction=(0.0, 0.0, -1.0))
    y, x = _at(room, 0.3, 1.7, 0.0)
    first, film = _light(room, sun), room._film_pass
    assert film.sun_drawn
    again = _light(room, sun)
    assert not film.sun_drawn and np.array_equal(first, again)
    room.camera.distance = 3.0
    _light(room, sun)
    assert not film.sun_drawn  # the camera moved, nothing else did
    room.camera.distance = 3.2
    _light(room, Light("s", "sun", power=3.0, direction=(0.3, 0.0, -1.0)))
    assert film.sun_drawn
    room.overlay_display = _boxes(*ROOM[:1])
    assert _light(room, sun)[y, x] > first[y, x] + 0.01 and film.sun_drawn  # out from under the shelf


def test_draws_that_share_their_blocks_make_the_same_picture(room, monkeypatch):
    """Draws in a row with one pipeline keep the blocks they share: the picture is the one with every block written again."""
    from orrunfx.app.vk.raster import Raster

    lamps = (Light("s", "sun", power=3.0, direction=(0.3, 0.2, -1.0)), Light("a", "area", power=30.0, position=(0.0, 1.0, 2.9), size=0.5))
    room.shows_floor = lambda: True
    room.overlay_display = _boxes(*ROOM[:2])
    room.overlay_effects = [_boxes(b) for b in ROOM[2:]]
    kept = _light(room, *lamps)
    draw = Raster._draw

    def apart(self, *a, **k):
        self._bound = ()
        draw(self, *a, **k)

    monkeypatch.setattr(Raster, "_draw", apart)
    assert kept.max() > 0.01 and np.array_equal(kept, _light(room, *lamps))


@pytest.mark.parametrize("shading", ["solid", "lit"])
def test_a_turned_copy_looks_like_the_shape_turned(room, shading):
    """One stored solid drawn at a place, against the same solid stored where it stands: edges and light alike."""
    from orrunfx.app.field_store import live_field
    from orrunfx.app.vk.raster import Raster
    from orrunfx.core.commands import Engine
    from orrunfx.core.field_nodes import _rot

    e = Engine()
    e.new_scene()
    e.create_node("field_box", "box", {"size": [1.2, 0.8, 0.5]})
    e.create_node("field_transform", "turned", {"rotate": [160.0, 40.0, 0.0]})
    e.connect("box", "field", "turned", "field")
    box, turned = (live_field(k, e.field(k), True) for k in ("box", "turned"))
    R = np.eye(4)
    R[:3, :3] = _rot([160.0, 40.0, 0.0])
    room.overlay_display = None
    room.camera.target = np.zeros(3)
    room.set_shading(shading)
    room.overlay_field = turned
    want = room.render_to_image(W, H)
    draw = Raster.field
    room.overlay_field = box
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Raster, "field", lambda self, live, **k: draw(self, live, **{**k, "places": [R]}))
        got = room.render_to_image(W, H)
    a, b = (_pixels(q) for q in (want, got))
    off, step = np.abs(a - b).max(-1), np.abs(np.diff(a.sum(-1), axis=1, append=0)) + np.abs(np.diff(a.sum(-1), axis=0, append=0))
    edge = step[1:-1, 1:-1] > 90
    assert edge.sum() > 100 and off[1:-1, 1:-1][edge].mean() < 4.5  # 3.3; 6.2 when an edge is lit as if its copy were not turned


def test_a_live_window_draws_heavy_shadows_over_several_frames(room, monkeypatch):
    from orrunfx.app.vk import lamps as L

    monkeypatch.setattr(L, "FRAME_TRIANGLES", 1)
    lamp = Light("p", "point", power=100.0, position=(0.0, 1.7, 2.5), size=0.02)
    _light(room, lamp)
    s = room._film_pass.lamps
    done = []

    def draw(along, pixel):
        s.R.triangles += 10

    enc = s.R.dev.create_command_encoder()
    lamps = L.lamp_set([lamp], None, (0.0, 0.0, 0.0), 5.0)
    for i in range(6):
        s.update(enc, lamps, [((), ("moved",))], draw, whole=False, fine=False)
        assert s.drawn == 1 and s.waiting == (i < 5)
        done.append(sorted(f.layer for f in s.faces.values() if f.casters == [((), ("moved",))]))
    assert [len(t) for t in done] == [1, 2, 3, 4, 5, 6]  # another view each frame, never the same one again


def test_a_long_area_lamp_is_cut_and_keeps_its_light():
    from orrunfx.app.vk import lamps as L

    strip = Light("s", "area", power=60.0, position=(1.0, 2.0, 3.0), shape="rectangle", size=0.2, size_y=2.4)
    s = L.lamp_set([strip], None, (0.0, 0.0, 0.0), 5.0)
    assert len(s.rows) == 3
    power = s.rows[:, 8] * s.rows[:, 15] * math.pi  # radiance x area x pi
    assert power.sum() == pytest.approx(60.0, rel=1e-5)
    assert np.allclose(s.rows[:, :3].mean(0), (1.0, 2.0, 3.0))
    many = L.lamp_set([Light(f"s{i}", "area", power=60.0, size=0.2, size_y=2.4, shape="rectangle") for i in range(30)])
    assert len(many.rows) == 30 and sum(map(len, many.views)) == 150  # no room for the shadows of parts


def test_edges_of_faces_show_in_wire_and_xray_only(room):
    from orrunfx.app.geo_overlay import shown_edges

    m = room.overlay_display
    assert len(m.edges)
    for mode in ("solid", "lit", "rendered", "color", "heatmap"):
        assert not len(shown_edges(m, mode)), mode
    assert shown_edges(m, "wire") is m.edges and shown_edges(m, "xray") is m.edges


def test_a_thin_wall_far_from_a_lamp_keeps_its_light_out(room):
    """Depth has few digits left at the far end of a hall."""
    floor, wall = ((-9, -2, -0.1), (9, 70, 0)), ((-4, 60, 0), (4, 60.05, 3))
    room.camera.target, room.camera.pitch, room.camera.distance = np.array([0.0, 60.25, 0.0]), math.radians(89), 2.0
    lamp = Light("a", "area", power=1e6, position=(0.0, 0.0, 1.5), direction=(0.0, 1.0, 0.0), size=0.3)
    room.overlay_display = _boxes(floor, wall)
    y, x = _at(room, 0.0, 60.2, 0.0)
    behind = _light(room, lamp)[y, x]
    room.overlay_display = _boxes(floor)
    free = _light(room, lamp)[y, x]
    assert free > 0.01 and behind < 0.02 * free


def test_the_moon_shines_once(room):
    from orrunfx.app.vk import film
    from orrunfx.look import Moon, Night

    look = Look(world=DARK, night=Night(moons=(Moon(surface="smooth", elevation=70.0, light=1.0),)))
    assert look.moon_lights()
    room.set_look(look)
    seen = []
    was, film.lamp_set = film.lamp_set, lambda *a, **k: seen.append(was(*a, **k)) or seen[-1]
    try:
        room.render_to_image(W, H)
    finally:
        film.lamp_set = was
    assert seen and all(not len(x.rows) for x in seen)  # it is the key light, and no lamp as well


def test_fields_count_as_heavy_and_those_out_of_sight_are_left_out(room, monkeypatch):
    """Thousands of fields: the shadow views share the work over frames, and no picture draws what it can't see."""
    from orrunfx.app.field_store import live_field
    from orrunfx.app.vk import lamps as L
    from orrunfx.app.vk.raster import FIELD_COST, Raster
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    at = {"near": (0.0, 1.0, 0.5), "side": (0.9, 1.0, 0.5), "behind": (0.0, -30.0, 0.5), "far_left": (-40.0, 0.0, 0.5)}
    lives = []
    for k, p in at.items():
        e.create_node("field_box", k, {"size": [0.4, 0.4, 0.4], "center": list(p)})
        lives.append(live_field(k, e.field(k), False))
    room.overlay_object_fields = tuple(lives)
    lamp = Light("p", "point", power=100.0, position=(0.0, 1.7, 2.5), size=0.02)
    drawn, draw = [], Raster.field
    monkeypatch.setattr(Raster, "field", lambda self, live, **k: (drawn.append((live.node, self.cull is None and self.note is None)), draw(self, live, **k))[1])
    _light(room, lamp)  # (the first picture of a scene has a few pixels of its own)
    got = _light(room, lamp)
    seen = {n for n, camera in drawn if camera}
    assert {"near", "side"} <= seen and not {"behind", "far_left"} & seen
    left_out = {"field:%x" % id(lives[i].packed) for i in (2, 3)}
    assert left_out <= room.raster._kept.keys(), "their bricks stay on the card for when the camera turns"
    monkeypatch.setattr(Raster, "unseen", lambda self, lo, hi: np.zeros(len(lo), bool))
    assert np.array_equal(got, _light(room, lamp))
    monkeypatch.setattr(L, "FRAME_TRIANGLES", FIELD_COST)
    s = room._film_pass.lamps
    enc = s.R.dev.create_command_encoder()
    s.update(enc, L.lamp_set([lamp], None, (0.0, 0.0, 0.0), 5.0), [((), ("moved",))],
             lambda along, pixel: draw(s.R, lives[0], base=(1, 1, 1), pixel=pixel, mode=4, ortho_dir=along), whole=False, fine=False)
    assert s.drawn == 1 and s.waiting
