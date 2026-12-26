"""Motion blur of surfaces made anew every frame (flow.py): water, spray, sand."""
from __future__ import annotations

import numpy as np

from orrunrender import field as F
from orrunrender.flow import Flow, FlowShell, _volumes, settle
from orrunrender.motion import Shutter
from orrunrender.scene import Camera, Lamp, Scene

CELL = 1 / 32
R = 0.3


def ball(shift=(0.0, 0.0, 0.0)):
    c = np.asarray(shift, float)
    return F.from_sdf(lambda p: np.linalg.norm(p - c, axis=1) - R, c - R, c + R, CELL)


def inside(n=6000, seed=0):
    x = np.random.default_rng(seed).uniform(-R, R, (n, 3))
    return x[np.linalg.norm(x, axis=1) < R]


def test_a_flow_gives_back_its_speeds():
    x = np.random.default_rng(1).uniform(-1, 1, (40000, 3))
    turn = np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], 1)
    f = Flow.of(x, turn, 0.1)
    at = np.random.default_rng(2).uniform(-0.8, 0.8, (500, 3))
    v, known = f.at(at)
    assert known.all() and np.abs(v - np.stack([-at[:, 1], at[:, 0], 0 * at[:, 0]], 1)).max() < 0.06
    assert not f.at([[5.0, 5.0, 5.0]])[1].any()
    assert Flow.of(np.full((3, 3), np.nan), np.zeros((3, 3)), 0.1) is None


def test_the_lattice_covers_the_store_and_never_turns_inside_out():
    bs = ball()
    x = inside()
    rng = np.random.default_rng(3)
    wild = rng.normal(0, 6.0, x.shape)  # spray that goes every way at once
    s = FlowShell.build(bs, Flow.of(x, wild, 2 * CELL), 1 / 24, Shutter(1.0))
    vol = _volumes(s.rest_shell, s.tets)
    n = len(np.unique(bs.levels[0].coord, axis=0))
    assert np.isclose(vol.sum() / 6, n * (8 * CELL) ** 3) and (vol > 0).all()
    way = s.next - s.rest_shell
    for t in np.linspace(-0.5, 0.5, 9):
        assert (_volumes(s.rest_shell + t * way, s.tets) > 0.05 * vol).all()
    even = np.broadcast_to([0.3, 0.0, 0.1], s.rest_shell.shape)
    assert np.array_equal(settle(s.rest_shell, s.tets, even, (-0.5, 0.5)), even)


def test_what_hardly_moves_stays_a_plain_store():
    x = inside()
    assert FlowShell.build(ball(), Flow.of(x, np.full_like(x, 1e-3), 2 * CELL), 1 / 24, Shutter(0.5)) is None
    assert FlowShell.build(ball(), Flow.of(x, np.full_like(x, 3.0), 2 * CELL), 1 / 24, Shutter(0.0)) is None


def shot(bricks, shell=None, shutter=0.0) -> Scene:
    s = Scene(camera=Camera(position=(0, -2.4, 0.3), target=(0, 0, 0), width=40, height=28, fov_deg=36), max_bounces=2,
              environment=(0.3, 0.35, 0.4), lamps=[Lamp("point", 60.0, position=(1.5, -2, 2), radius=0.1)], shutter=shutter)
    s.add_field("water", bricks, s.add_material((0.7, 0.4, 0.2)), shell=shell)
    return s


def test_a_scene_keeps_its_lattice(tmp_path):
    x = inside()
    shell = FlowShell.build(ball(), Flow.of(x, np.full_like(x, 3.0), 2 * CELL), 1 / 24, Shutter(1.0))
    shot(ball(), shell, 1.0).save(tmp_path / "s.npz")
    back = Scene.load(tmp_path / "s.npz").fields[0].shell
    assert np.array_equal(back.next, shell.next) and np.array_equal(back.tets, shell.tets)


def test_moving_water_equals_the_mean_of_stills():
    from orrunrender.slang.film import FilmRenderer
    from orrunrender.slang.renderer import make_device

    way = np.array([0.35, 0.0, 0.15])  # a frame
    dev = make_device("vulkan")

    def film(scene, spp, seed):
        r = FilmRenderer(scene, device=dev)
        try:
            return np.asarray(r.render(spp, seed=seed), float)
        finally:
            r.close()

    x = inside()
    shell = FlowShell.build(ball(), Flow.of(x, np.broadcast_to(way * 24, x.shape), 2 * CELL), 1 / 24, Shutter(1.0))
    n = 8
    ref = np.mean([film(shot(ball(way * ((k + 0.5) / n - 0.5))), 32, k) for k in range(n)], 0)
    moved = shot(ball(), shell, 1.0)
    got = film(moved, 256, 99)
    sharp = film(shot(ball()), 256, 98)
    held = film(shot(ball(), shell, 0.0), 256, 98)

    def soft(a):
        return a.reshape(7, 4, 10, 4, 3).mean((1, 3))
    err, was = np.abs(soft(got) - soft(ref)).mean(), np.abs(soft(sharp) - soft(ref)).mean()
    print("off by", err, "without blur", was, "brightness", got.mean() / ref.mean(), "held", np.abs(soft(held) - soft(sharp)).mean())
    assert abs(got.mean() / ref.mean() - 1) < 0.015 and err < 0.15 * was
    assert np.abs(soft(held) - soft(sharp)).mean() < 0.05 * was
