"""Ground surfaces: the shader against its numpy twin, and scenes that have none."""

from dataclasses import replace

import numpy as np
import pytest

from orrunrender import ground as GD

spy = pytest.importorskip("slangpy")


def _scene(size=48, **ground_kw):
    from orrunrender.field import from_sdf
    from orrunrender.scene import Camera, FieldInstance, Material, Scene

    bs = from_sdf(lambda p: p[:, 2] - 0.2 * np.sin(p[:, 0]), (-2, -2, -0.5), (2, 2, 0.5), 0.05)
    lv = bs.levels[0]
    rng = np.random.default_rng(1)
    values = np.zeros((len(lv), 4, 4, 4, 8), np.uint8)
    mix = rng.integers(0, 256, (len(lv), 6))
    values[..., :6] = mix[:, None, None, None]
    values[..., 6] = 140
    values[..., 7] = rng.integers(0, 256, len(lv))[:, None, None, None]
    layers = [GD.Layer(m) for m in ("granite", "scree", "dirt", "grass", "sand", "snow")]
    bs.ground = GD.Ground(layers, GD.corner_weights(values, lv.coord, lv.find), **ground_kw)
    cam = Camera(position=(0.0, -3.0, 1.6), target=(0, 0, 0), fov_deg=50, width=size, height=size)
    return Scene(camera=cam, materials=[Material(albedo=(0.8, 0.8, 0.8))], fields=[FieldInstance("ground", bs, np.eye(4)[:3], 0)],
                 environment=(1.0, 1.0, 1.0))


@pytest.fixture(scope="module", autouse=True)
def vulkan():
    from test_slang import _vulkan_ok

    if not _vulkan_ok():
        pytest.skip("no Vulkan device (install mesa-vulkan-drivers)")


@pytest.mark.parametrize("crag", ["", "blocks"])  # with whole cliff faces laid over the rock too
def test_the_shader_and_the_builder_read_the_same_ground(view_dev, crag):
    from orrunrender.slang.renderer import SlangRenderer

    sc = _scene()
    bs = sc.fields[0].bricks
    first, *rest = bs.ground.layers
    bs.ground.layers = [replace(first, crag=crag, crags=0.8, crag_size=1.5), *rest]
    lv = bs.levels[0]
    m = 1000
    rng = np.random.default_rng(3)
    b = rng.integers(0, len(lv), m)
    pc = rng.random((m, 3)) * 8
    n = rng.normal(size=(m, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    foot = np.where(np.arange(m) % 2 == 0, 0.0, 0.02).astype(np.float32)
    with SlangRenderer(sc, device=view_dev) as r:
        k = r.dev.create_compute_kernel(r.load_program("ground_check.slang", ["ground_check"]))

        def buf(a):
            return r.dev.create_buffer(usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                                       data=np.ascontiguousarray(a, np.float32).reshape(-1).view(np.uint8))

        out = buf(np.zeros((2 * m, 4)))
        k.dispatch([m, 1, 1], vars={"R": r.res, "q_p": buf(np.c_[pc, b]), "q_n": buf(np.c_[n, foot]), "q_out": out,
                                    "q_count": m})
        got = out.to_numpy().view(np.float32).reshape(m, 8)
    p = bs.origin + (lv.coord[b] * 8 + pc) * bs.cell
    w = GD.weights_at(bs.ground.weights, b, pc)
    res = GD.pick_res(6)
    for f in (0.0, 0.02):
        on = foot == np.float32(f)
        ref = GD.shade(bs.ground.layers, w[on, :6], w[on, 7], w[on, 6], p[on], n[on], f, res)
        assert np.percentile(np.abs(got[on, :3] - ref["colour"]), 99) < 2 / 255
        assert np.percentile(np.abs(got[on, 3] - ref["rough"]), 99) < 2 / 255
        amp = max(layer.amp for layer in bs.ground.layers)
        amp += bs.ground.layers[0].over[2] if crag else 0.0
        assert np.percentile(np.abs(got[on, 7] - ref["height"]), 99) < 2 / 255 * amp
        assert np.percentile(np.abs(got[on, 4:7] - ref["grad"]), 99) < 0.03
        h = GD.displacement(bs.ground.layers, w[on, :6], w[on, 7], p[on], n[on], f, res)
        assert np.abs(h - ref["height"]).max() < 2 / 255 * 0.1


def test_snows_crystals_are_the_same_in_the_shader_and_the_builder(view_dev):
    from orrunrender.slang.renderer import SlangRenderer

    sc = _scene()
    bs = sc.fields[0].bricks
    first, *rest = bs.ground.layers
    bs.ground.layers = [replace(first, material="old snow"), *rest]
    lv = bs.levels[0]
    m, foot = 4000, 0.004
    rng = np.random.default_rng(3)
    b, pc = rng.integers(0, len(lv), m), rng.random((m, 3)) * 8
    n = np.tile([0.0, 0.0, 1.0], (m, 1))
    with SlangRenderer(sc, device=view_dev) as r:
        k = r.dev.create_compute_kernel(r.load_program("ground_check.slang", ["ground_check"]))

        def buf(a):
            return r.dev.create_buffer(usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                                       data=np.ascontiguousarray(a, np.float32).reshape(-1).view(np.uint8))

        out = buf(np.zeros((2 * m, 4)))
        k.dispatch([m, 1, 1], vars={"R": r.res, "q_p": buf(np.c_[pc, b]), "q_n": buf(np.c_[n, np.full(m, foot)]), "q_out": out,
                                    "q_count": m})
        got = out.to_numpy().view(np.float32).reshape(m, 8)
    w = GD.weights_at(bs.ground.weights, b, pc)
    ref = GD.shade(bs.ground.layers, w[:, :6], w[:, 7], w[:, 6], bs.origin + (lv.coord[b] * 8 + pc) * bs.cell, n, foot, GD.pick_res(6))
    same = (np.abs(got[:, 3] - ref["rough"]) < 0.01) & (np.abs(got[:, 4:7] - ref["grad"]).max(1) < 0.04)
    lit = ref["rough"] < 0.4
    assert same.mean() > 0.99 and same[lit].mean() > 0.95
    assert 0.002 < lit.mean() < 0.09  # a few in a hundred, only where the snow is


def test_ground_shows_its_colour_in_the_view(view_dev):
    from orrunrender.slang.renderer import GROUND, SlangRenderer

    sc = _scene(32)
    with SlangRenderer(sc, device=view_dev) as r:
        assert r.ntc_mode & GROUND
        a = r.render(48)
    ground = sc.fields[0].bricks.ground
    sc.fields[0].bricks.ground = None
    with SlangRenderer(sc, device=view_dev) as r:
        assert r.ntc_mode == 0
        clay = r.render(8)
    sc.fields[0].bricks.ground = ground
    assert np.isfinite(a).all()
    assert np.ptp(clay.mean((0, 1))) < 0.02 < np.ptp(a.mean((0, 1)))


def test_the_film_shows_the_same_ground_as_the_view(view_dev):
    from orrunrender.slang.film import FilmRenderer
    from orrunrender.slang.renderer import SlangRenderer

    sc = _scene(32)
    with SlangRenderer(sc, device=view_dev) as r:
        a = r.render(64)
    with FilmRenderer(sc, device=view_dev) as r:
        f = r.render(64)
    assert np.abs(a.mean((0, 1)) / f.mean((0, 1)) - 1).max() < 0.05


def test_the_moving_view_shows_the_same_ground(view_dev):
    from orrunrender.slang.realtime import RealtimeFrame
    from orrunrender.slang.renderer import SlangRenderer

    sc = _scene(32)
    with SlangRenderer(sc, device=view_dev) as r:
        a = r.render(64)
    rf = RealtimeFrame(SlangRenderer(sc, device=view_dev))
    for _ in range(24):
        rf.frame()
    assert np.abs(rf.linear().mean((0, 1)) / a.mean((0, 1)) - 1).max() < 0.05
