# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM particles as a brick store (orrunfx.mpm.surface): a ball of particles reads as a ball of the same radius
(within a fifth of a spacing on average, with Yu-Turk's smoothed, stretched kernels), its outside distances stay
within the store's Lipschitz bound of the true ones, and the store
keeps a shell of bricks, not the whole inside. The GPU build matches BrickStore.from_distance over the same
distance (the host twin): the same bricks at every level, corners within one quantisation step."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


def _ball(dev, first_pad: int = 0):
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore
    from orrunfx.scene.scene import MpmBody
    from orrunfx.solvers.mpm import seed_body

    dx, rad = 0.04, 0.3
    sp = dx / 2
    x = seed_body(MpmBody("b", "jelly", "sphere", (-rad, -rad, 0.1), (rad, rad, 0.1 + 2 * rad)), sp)
    if first_pad:  # other bodies' particles before this one, far off to one side
        x = np.concatenate([np.full((first_pad, 3), (0.8, 0.8, 0.0)), x])
    m = M.resolve("jelly")
    core = MpmCore((-1, -1, -0.2), dx, M.record(m, sp ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x)), np.zeros((len(x), 2)), [M.wave_speed(m)], dev=dev)
    return core, sp, rad, len(x) - first_pad


def _device():
    from orrunfx.simkit import device

    try:
        return device.sim_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def test_gpu_build_matches_host_twin():
    from orrunfx.mpm.surface import ParticleSurface

    core, sp, rad, n = _ball(_device(), first_pad=50)
    ps = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp, first=50, count=n)
    gpu, ref = ps.store("g"), ps.reference_store("r")
    assert len(gpu.levels) == len(ref.levels) == ps.levels
    for a, b in zip(gpu.levels, ref.levels, strict=True):
        assert len(a) == len(b) and (a.coord == b.coord).all()
        assert np.abs(a.sdf.astype(int) - b.sdf.astype(int)).max() <= 1
    assert len(gpu.levels[0]) > 100  # (the padding particles, 0.8 m off, are not part of this surface)
    lo, hi = gpu.bounds()
    assert hi[0] < 0.6
    core.close()


def test_ball_surface():
    from orrunfx.mpm.surface import LIPSCHITZ, ParticleSurface

    core, sp, rad, _ = _ball(_device())
    st = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp).store("ball")
    d = np.random.default_rng(0).normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    c = np.array([0.0, 0.0, 0.1 + rad])
    on = st.sample_sdf(c + d * rad)
    assert abs(float(np.mean(on))) < 0.2 * sp and np.percentile(np.abs(on), 95) < 0.35 * sp
    for r in (rad + 0.5 * sp, rad + 2.5 * sp):
        out = st.sample_sdf(c + d * r)
        # outside, and not past the true distance by more than the store's Lipschitz bound lets a tracer step
        # (the stretched kernels leave rare dimples between particles: the 99th percentile)
        assert (out > 0).all() and np.percentile(out, 99) <= LIPSCHITZ * (r - rad) + 0.35 * sp, out.max()
    shell = 4 * np.pi * rad ** 2 / (8 * st.cell) ** 2  # bricks a one-brick-thick shell needs
    assert len(st.levels[0]) < 2.5 * shell
    core.close()


def test_rest_offsets_follow_the_material(tmp_path):
    """The rest offsets (a moving least-squares affine map from the particles' places to their places at rest): a
    ball moved 7 cm and spun 30 degrees reads, at its surface, the places that surface had at rest within a
    seventh of a spacing (so a texture read there sticks to the material); the store carries them as a channel."""
    from orrunfx.mpm.surface import REST_CHANNEL, ParticleSurface

    core, sp, rad, n = _ball(_device(), first_pad=20)
    x = core.read("x")
    c, t = np.array([0.0, 0.0, 0.1 + rad]), np.array([0.07, 0.0, 0.0])
    a = np.radians(30.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    moved = x.copy()
    moved[20:] = (x[20:] - c) @ R.T + c + t
    core.write("x", moved)
    ps = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp, first=20, count=n)
    st = ps.store("g", rest=True)  # (builds the grid)
    assert REST_CHANNEL in st.voxel_channels and st.levels[0].voxels[REST_CHANNEL].shape[0] == len(st.levels[0])
    d = np.random.default_rng(0).normal(size=(500, 3))
    pts = c + t + d / np.linalg.norm(d, axis=1)[:, None] * rad
    err = np.linalg.norm(pts + ps.rest_offsets(pts) - ((pts - c - t) @ R + c), axis=1)
    assert np.percentile(err, 90) < 0.15 * sp, np.percentile(err, 90) / sp
    assert all(REST_CHANNEL in L.voxels for L in st.levels)  # every level holds it: the store saves and loads
    from orrunfx.unified import bricks as B

    back = B.open_store(B.save(st, tmp_path / "snow"))
    assert np.array_equal(back.levels[0].voxels[REST_CHANNEL], st.levels[0].voxels[REST_CHANNEL])


def test_a_level_built_in_parts_is_the_same_surface(monkeypatch):
    """Spray blown wide has more bricks than one buffer may hold: they are looked at a part at a time."""
    from orrunfx.mpm import surface

    p = np.random.default_rng(3).uniform(0.0, (0.6, 0.4, 0.3), (60, 3)).astype(np.float32)
    dev = _device()  # (skips where there is no Vulkan, as the others here do)
    whole = surface.points_store(p, 0.02, aniso=False, dev=dev)
    monkeypatch.setattr(surface, "PART", 37)
    parts = surface.points_store(p, 0.02, aniso=False, dev=dev)
    assert max(len(lv) for lv in whole.levels) > 3 * 37
    for a, b in zip(whole.levels, parts.levels, strict=True):
        assert np.array_equal(a.coord, b.coord) and np.array_equal(a.sdf, b.sdf)


def test_snow_that_came_apart_is_flakes_not_a_web():
    """Falling snow at an eighth of its density draws as separate flakes, each near its particle; snow that lies close is unchanged."""
    from orrunfx.mpm.surface import ParticleSurface, _Points
    from orrunfx.simkit.prims import buffer

    dev, sp = _device(), 0.01
    rng = np.random.default_rng(3)
    x = (np.stack(np.meshgrid(*[np.arange(12)] * 3, indexing="ij"), -1).reshape(-1, 3) + rng.uniform(-0.3, 0.3, (12**3, 3))) * 2 * sp
    x[:, 1] *= 0.15  # a thin sheet
    p = np.stack([rng.uniform(0.03, 0.19, 4000), np.full(4000, x[:, 1].mean()), rng.uniform(0.03, 0.19, 4000)], 1)
    phi = {}
    for apart in (0.0, 2.08):
        c = _Points(x, dev)
        c.bufs["plast"] = buffer(dev, 8 * len(x))
        c.bufs["plast"].copy_from_numpy(np.tile(np.float32([0.0, -apart]), len(x)).view(np.uint8).ravel())
        for flakes in (False, True):
            s = ParticleSurface(c, x.min(0) - 0.1, x.max(0) + 0.1, sp, kernel=4.0, radius=0.6, flakes=flakes)
            s.build_grid()
            phi[apart, flakes] = s.distance(p)
            if apart and flakes:
                assert s.distance(x).max() < 0.0  # every flake is there
    np.testing.assert_allclose(phi[0.0, True], phi[0.0, False], atol=1e-6)
    solid = {k: float((v < 0).mean()) for k, v in phi.items()}
    assert solid[2.08, True] < 0.6 * solid[2.08, False], solid
