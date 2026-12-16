# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM particles as a brick store (orrunfx.mpm.surface): a ball of particles reads as a ball of the same radius
(within a fifth of a spacing on average), its outside distances are lower bounds of the true ones, and the store
keeps a shell of bricks, not the whole inside."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


def test_ball_surface():
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore
    from orrunfx.mpm.surface import ParticleSurface
    from orrunfx.scene.scene import MpmBody
    from orrunfx.simkit import device
    from orrunfx.solvers.mpm import seed_body

    try:
        dev = device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")
    dx, rad = 0.04, 0.3
    sp = dx / 2
    x = seed_body(MpmBody("b", "jelly", "sphere", (-rad, -rad, 0.1), (rad, rad, 0.1 + 2 * rad)), sp)
    m = M.resolve("jelly")
    core = MpmCore((-1, -1, -0.2), dx, (13, 13, 10), M.record(m, sp ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x)), np.zeros((len(x), 2)), [M.wave_speed(m)], dev=dev)
    st = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp).store("ball")
    d = np.random.default_rng(0).normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    c = np.array([0.0, 0.0, 0.1 + rad])
    on = st.sample_sdf(c + d * rad)
    assert abs(float(np.mean(on))) < 0.2 * sp and np.percentile(np.abs(on), 95) < 0.35 * sp
    for r in (rad + 0.5 * sp, rad + 2.5 * sp):
        out = st.sample_sdf(c + d * r)
        assert (out > 0).all() and (out <= (r - rad) + 0.35 * sp).all(), out.max()  # outside, not far past the true distance
    shell = 4 * np.pi * rad ** 2 / (8 * st.cell) ** 2  # bricks a one-brick-thick shell needs
    assert len(st.levels[0]) < 2.5 * shell
    core.close()
