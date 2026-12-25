# SPDX-License-Identifier: GPL-3.0-or-later
"""Motion blur of what the simulations make anew every frame: water, sand, smoke, each by its own speed."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("orrunrender")
pytest.importorskip("slangpy")

from orrunfx.core.flow_cells import cells_of  # noqa: E402


@pytest.fixture(autouse=True)
def _device():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _built(e, shutter):
    from orrunfx.render import orrun as O

    return O.build_motion_scene(O.shot_from_engine(e), 32, 24, shutter)[0]


def test_cells_hold_the_mean_speed():
    from orrunrender.flow import Flow

    x = np.random.default_rng(0).uniform(-1, 1, (300_000, 3)).astype(np.float32)
    v = np.stack([x[:, 1], 0 * x[:, 0] + 2, x[:, 0]], 1)
    c = cells_of(x, v, 0.1)
    at = np.array([[0.2, 0.5, 0.0], [-0.6, -0.4, 0.3]])
    got, known = Flow(c["cell"], c["cells"], c["velocity"]).at(at)
    assert known.all() and np.allclose(got, np.stack([at[:, 1], [2, 2], at[:, 0]], 1), atol=0.02)
    assert cells_of(np.zeros((0, 3)), np.zeros((0, 3)), 0.1) is None


def test_falling_water_carries_its_speed():
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot

    e = Engine()
    e.create_object("liquid_body", "drop", lo=[-0.1, -0.1, 1.0], hi=[0.1, 0.1, 1.2], cell=0.04)
    e.step(8)
    s = snapshot(e)
    fall = -9.81 * float(e.sim.time)
    c = s.flows["drop"]
    assert np.allclose(np.average(c["velocity"], axis=0), (0, 0, fall), atol=0.1 * abs(fall))
    sc = _built(e, 0.5)
    shell = next(f.shell for f in sc.fields if f.name == "drop")
    way = shell.next - shell.rest_shell
    assert np.allclose(way.mean(0), (0, 0, fall / e.scene.settings.fps), atol=0.1 * abs(fall) / 24) and sc.shutter == 0.5
    assert all(f.shell is None for f in _built(e, 0.0).fields)
    e.scene.graph["props"] = {"drop": {"motion_blur": False}}
    assert all(f.shell is None for f in _built(e, 0.5).fields)


def test_smoke_carries_its_speed():
    from orrunfx.core.commands import Engine
    from orrunfx.gas.vdb import read_vdb

    e = Engine()
    e.create_object("gas_domain", "air", lo=[-0.4, -0.4, 0.0], hi=[0.4, 0.4, 1.2], voxel_size=0.05)
    e.create_object("gas_source", "fire", center=[0.0, 0.0, 0.2], size=[0.12, 0.12, 0.12], temperature=600.0)
    e.step(10)
    gas = e.sim.solvers["gas"]
    vol = gas.volume()
    assert vol["velocity"].shape == (len(vol["tiles"]), 4, 4, 4, 3)
    sc = _built(e, 0.5)
    v = sc.volumes[0]
    assert v.velocity is not None and v.velocity_scale == 1.0 / e.scene.settings.fps
    from orrunrender import volume as V

    keys = {tuple(t): i for i, t in enumerate(np.asarray(v.density.tiles).tolist())}
    app = V._coarse(v.velocity, v.density)
    # the baked file says the same, on whichever lattice the air has
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        file = read_vdb(gas.write_vdb(Path(d) / "a.vdb"))
    baked = V._coarse(V.Grid.of(file["velocity"]), v.density)
    a, b = (np.array([g[t] for t in keys if t in baked]) for g in (app, baked))
    assert len(a) and np.abs(a).max() > 0.2 and np.allclose(a, b, atol=0.02 * np.abs(a).max())
    assert a[..., 2].mean() > 0  # it rises
    assert _built(e, 0.0).volumes[0].velocity is None


def test_sand_grains_and_skin_go_with_the_sand():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("mpm_body", "sand", lo=[-0.1, -0.1, 0.9], hi=[0.1, 0.1, 1.1], material="sand")
    e.step(8)
    sc = _built(e, 0.5)
    fall = -9.81 * float(e.sim.time) / e.scene.settings.fps
    grains = [g for g in sc.glows if len(g.va)]
    assert any(np.allclose(g.va.mean(0), (0, 0, fall), atol=0.15 * abs(fall)) for g in grains)
    assert all(not np.any(g.va) for g in _built(e, 0.0).glows)


def test_the_blur_of_water_can_be_longer_or_off():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("liquid_body", "drop", lo=[-0.1, -0.1, 1.0], hi=[0.1, 0.1, 1.2], cell=0.04)
    e.step(8)

    def way(**options):
        e.scene.render.options = options
        f = next(f for f in _built(e, 0.5).fields if f.name == "drop")
        return 0.0 if f.shell is None else float(np.abs(f.shell.next - f.shell.rest_shell).mean())

    true = way()
    assert way(blur_flow=2.0) == pytest.approx(2 * true, rel=0.05) and way(blur_flow=0.0) == 0.0


def test_the_sea_round_a_tank_moves_too():
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot
    from orrunfx.render import orrun as O

    e = Engine()
    e.create_object("liquid_body", "bay", lo=[-2, -2, -1], hi=[2, 2, 0], cell=0.25, ocean_wind=8.0, ocean_fetch=1.0, ocean_extent=5.0)
    e.step(1)
    was = snapshot(e)
    e.step(1)
    sc = O.build_motion_scene(O.shot_from_engine(e), 32, 24, 0.5, prev_snap=was)[0]
    sea = next(m for m in sc.meshes if "sea" in m.name)
    assert sea.vertices_prev is not None and 1e-4 < np.abs(np.asarray(sea.vertices_prev) - np.asarray(sea.vertices)).max() < 1.0
