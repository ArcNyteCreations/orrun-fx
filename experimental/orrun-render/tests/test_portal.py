# SPDX-License-Identifier: GPL-3.0-or-later
"""See-through portals (orrunrender.portal, portal.slang; docs/plans/energy-effects.md E4b)."""
from __future__ import annotations

import numpy as np
import pytest

from orrunrender.portal import Portal, place, rows
from orrunrender.scene import Camera, Scene, quad, uv_sphere


def _film(sc, spp=8, seed=1, **attrs):
    pytest.importorskip("slangpy")
    from orrunrender.slang import FilmRenderer

    r = type("Film", (FilmRenderer,), attrs)(sc, "vulkan")
    r.render(spp, seed=seed)
    return np.asarray(r.image("srgb"), np.float64)


def test_the_matrix_is_a_doorway():
    p = Portal(place((0, 0, 1), (0, -1, 0), 0.5), place((10, 0, 1), (1, 0, 0), 1.0))
    t = p.through()

    def go(x):
        return t[:, :3] @ np.asarray(x, float) + t[:, 3]

    assert go((0, 0, 1)) == pytest.approx((10, 0, 1))
    assert go((0, -1, 1)) == pytest.approx((8, 0, 1))  # in front of one is behind the other, twice as far
    assert go((0, 0, 1.5)) == pytest.approx((10, 0, 2))  # up stays up
    back = np.vstack([p.through(True), [0, 0, 0, 1]]) @ np.vstack([t, [0, 0, 0, 1]])
    assert back == pytest.approx(np.eye(4), abs=1e-12)
    assert rows([p])[0, 0] == 2 and len(rows([p])) == 11
    assert rows([Portal(p.here, p.there, both_ways=False)])[0, 0] == 1
    with pytest.raises(ValueError):
        Portal(np.diag([1.0, 2.0, 1.0, 1.0]), p.there)


def _room(sc: Scene, at) -> None:
    """A lit corner with a ball, far from everything."""
    x, y, z = at
    sc.add_mesh("ground", *quad((x - 4, y - 4, z), (8, 0, 0), (0, 8, 0)), sc.add_material(albedo=(0.7, 0.3, 0.2)))
    sc.add_mesh("ball", *uv_sphere((x + 0.3, y, z + 0.6), 0.5), sc.add_material(albedo=(0.2, 0.6, 0.3)))
    sc.add_mesh("lamp", *quad((x - 1, y - 1, z + 4), (0, 2, 0), (2, 0, 0)), sc.add_material(albedo=(0, 0, 0), emission=(6.0, 6.0, 5.0)))


def test_what_is_seen_through_is_what_a_moved_camera_sees():
    """The disc fills the view: the picture is the one of a camera carried through the doorway, twice as large there."""
    p = Portal(place((0, 0, 1), (0, -1, 0), 3.0), place((100, 0, 1), (0, 1, 0), 6.0, turn=0.0))
    t = p.through()
    cam = Camera(position=(0.4, -1.5, 1.3), target=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0), fov_deg=50.0, width=40, height=40)
    sc = Scene(camera=cam, max_bounces=1)
    _room(sc, (100, 4, 0))
    pos = t[:, :3] @ np.array(cam.position) + t[:, 3]
    tgt = t[:, :3] @ np.array(cam.target) + t[:, 3]
    sc.camera = Camera(position=tuple(pos), target=tuple(tgt), up=(0.0, 0.0, 1.0), fov_deg=50.0, width=40, height=40)
    want = _film(sc, 48)
    sc.camera = cam
    sc.portals.append(p)
    got = _film(sc, 48, seed=2)
    assert want.mean() > 0.02
    assert got.mean((0, 1)) == pytest.approx(want.mean((0, 1)), rel=0.02)
    a, b = (v.reshape(8, 5, 8, 5, 3).mean((1, 3)) for v in (got, want))
    assert np.abs(a - b).max() < 0.12 * want.max() and np.abs(a - b).mean() < 0.02 * want.mean() + 0.01


@pytest.mark.parametrize("light", ["lamp", "sun"])
def test_light_falls_through(light):
    """A dark room is lit through the disc alone; light samples through it agree with paths that find the way unaided."""
    from orrunrender.look import lamp_from_look

    sc = Scene(camera=Camera(position=(0.0, -3.0, 2.5), target=(0.0, -0.8, 0.0), up=(0.0, 0.0, 1.0), fov_deg=50.0, width=24, height=24),
               max_bounces=1)
    sc.add_mesh("floor", *quad((-3, -3, 0), (6, 0, 0), (0, 6, 0)), sc.add_material(albedo=(0.7, 0.7, 0.7)))
    # the near disc hangs over the floor and faces down; the far one looks at the light
    sc.portals.append(Portal(place((0, -0.5, 1.5), (0, 0, -1), 0.7), place((50, 0, 10), (0, 0, 1), 0.7)))
    if light == "lamp":
        sc.add_mesh("lamp", *quad((49, -1, 12), (0, 2, 0), (2, 0, 0)), sc.add_material(albedo=(0, 0, 0), emission=(20.0, 10.0, 5.0)))
    else:
        # a lid keeps the sun off the floor; the far disc sees it
        sc.add_mesh("lid", *quad((-9, -9, 6), (18, 0, 0), (0, 18, 0)), sc.add_material(albedo=(0, 0, 0)))
        sc.lamps.append(lamp_from_look({"kind": "sun", "size": 20.0, "direction": (-0.1, 0.0, -1.0)}))
    fast = _film(sc, 128)
    slow = _film(sc, 512, seed=3, portal_share=0.0)
    assert slow.mean() > 0.01
    assert fast.mean((0, 1)) == pytest.approx(slow.mean((0, 1)), rel=0.05)
    a, b = (v.reshape(4, 6, 4, 6, 3).mean((1, 3)) for v in (fast, slow))
    assert np.abs(a - b).max() < 0.12 * b.max()


def test_portals_are_saved_with_the_scene(tmp_path):
    sc = Scene()
    sc.portals.append(Portal(place((0, 0, 1)), place((5, 0, 1), radius=2.0), both_ways=False))
    sc.save(tmp_path / "s.npz")
    q = Scene.load(tmp_path / "s.npz").portals[0]
    assert np.allclose(q.there, sc.portals[0].there) and q.both_ways is False
