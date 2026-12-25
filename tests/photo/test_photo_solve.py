# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera of a photo, found again from what is known about it (docs/PHOTO.md)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from orrunfx.photo import solve as S
from orrunfx.photo.lens import PhotoCamera, bent, looking, straight

SIZE = (1500, 1000)


def cam(eye=(4.0, -9.0, 2.5), target=(0.2, 0.3, 1.0), roll=2.0, focal=1.7, **more) -> PhotoCamera:
    return PhotoCamera(SIZE, np.array(eye), looking(eye, target, roll=roll), focal, **more)


def spots(n=10, seed=3):
    return np.random.default_rng(seed).uniform([-2, -2, 0], [2, 2, 3], (n, 3))


def off(a: PhotoCamera, b: PhotoCamera):
    turn = math.degrees(math.acos(min(1.0, (np.trace(a.turn @ b.turn.T) - 1) / 2)))
    return float(np.linalg.norm(a.eye - b.eye)), turn, abs(a.focal / b.focal - 1)


def test_a_pixel_goes_out_and_comes_back():
    c = cam(shift=(0.05, -0.1), bend=(0.12, -0.03))
    px = np.random.default_rng(1).uniform([0, 0], SIZE, (50, 2))
    at = c.eye + 7.0 * c.rays(px)
    back, z = c.project(at)
    assert np.allclose(back, px, atol=1e-6) and (z > 0).all()
    q = np.array([[0.3, 0.2], [-0.9, 0.6]])
    assert np.allclose(straight(bent(q, (0.2, 0.1)), (0.2, 0.1)), q, atol=1e-9)


def test_the_lens_is_the_renderers():
    lens = pytest.importorskip("orrunrender.lens")
    f = lens.CameraFilm(distortion=(0.12, -0.03, 0.0), shift=(0.05, -0.1))
    q = np.array([[0.3, 0.2], [-0.9, 0.6]])
    assert np.allclose(lens.distort(f, q), bent(q, (0.12, -0.03)))


@pytest.mark.parametrize("roll", [0.0, 7.0, -20.0])
def test_pose_is_a_camera_bodys(roll):
    from orrunfx.camera import rigs

    c = cam(roll=roll)
    p = c.pose()
    m = rigs.frame([p["eye"]], [p["target"]], np.radians([p["roll"]]))[0]
    assert np.allclose(np.stack([m[:, 0], m[:, 1], -m[:, 2]]), c.turn, atol=1e-9)


def test_points_alone_find_place_turn_and_lens():
    true, at = cam(), spots()
    k = S.Known(true.project(at)[0], at)
    got = S.solve(k, PhotoCamera(SIZE))
    d, turn, lens = off(got.camera, true)
    assert d < 1e-3 and turn < 1e-3 and lens < 1e-4 and got.error < 1e-3
    assert 0 < got.place_unsure < 0.5


def test_flat_ground_and_clicks_a_little_off():
    true, at = cam(), spots(12)
    at[:, 2] = 0.0
    px = true.project(at)[0] + np.random.default_rng(5).normal(0, 0.5, (12, 2))
    d, turn, lens = off(S.solve(S.Known(px, at), PhotoCamera(SIZE)).camera, true)
    assert d < 0.15 and turn < 0.6 and lens < 0.02


def test_shift_and_distortion_are_found_when_free_and_held_when_too_few():
    true, at = cam(shift=(0.03, -0.06), bend=(0.08, 0.0)), spots(24)
    got = S.solve(S.Known(true.project(at)[0], at), PhotoCamera(SIZE), ("focal", "shift", "k1"))
    assert np.allclose(got.camera.shift, true.shift, atol=1e-3) and got.camera.bend[0] == pytest.approx(0.08, abs=2e-3)
    few = S.solve(S.Known(true.project(at[:4])[0], at[:4]), PhotoCamera(SIZE), ("focal", "shift", "k1"))
    assert few.free == ("focal",) and any("held" in x for x in few.notes)


def segment(c, a, b):
    p = c.project([a, b])[0]
    return tuple(p[0]), tuple(p[1])


def box_lines(c, axes="xyz"):
    out = []
    for a in axes:
        i = "xyz".index(a)
        for u, v in ((-1, 0), (1, 0), (1, 2)):
            p = np.insert(np.array([u, v], float), i, 0.0)
            q = np.insert(np.array([u, v], float), i, 1.5)
            out.append((a, *segment(c, p, q)))
    return out


@pytest.mark.parametrize("axes", ["xy", "xz", "yz", "xyz"])
def test_lines_find_the_turn_the_lens_and_with_a_length_the_place(axes):
    true = cam(roll=3.0)
    k = S.Known(lines=box_lines(true, axes), origin=tuple(true.project([[0, 0, 0]])[0][0]),
                length=("z", *segment(true, (0, 0, 0), (0, 0, 1.8)), 1.8))
    got = S.solve(k, PhotoCamera(SIZE))
    d, turn, lens = off(got.camera, true)
    assert turn < 0.01 and lens < 1e-3 and d < 0.01


def test_a_line_drawn_against_its_axis_turns_the_world_round():
    true = cam()
    lines = [("-x", b, a) if ax == "x" else (ax, a, b) for ax, a, b in box_lines(true, "xz")]
    assert off(S.solve(S.Known(lines=lines), replace(true, turn=np.eye(3))).camera, true)[1] < 0.01


def test_lines_and_points_count_together():
    true, at = cam(), spots(3)
    k = S.Known(true.project(at)[0], at, lines=box_lines(true, "xy"))
    d, turn, lens = off(S.solve(k, PhotoCamera(SIZE)).camera, true)
    assert d < 0.01 and turn < 0.01 and lens < 1e-3


def test_refusals_say_what_is_missing():
    with pytest.raises(S.SolveError, match="pair 4 points"):
        S.solve(S.Known(np.zeros((2, 2)), np.zeros((2, 3))), PhotoCamera(SIZE))
