# SPDX-License-Identifier: GPL-3.0-or-later
"""The settings Blender's gas domains and flows have too (docs/PYRO.md "Next to Blender's settings"): each does what
its name says, and none does anything at its default."""

import numpy as np
import pytest

from orrunfx.core.nodegraph import ADDED_PARAMS, NODE_TYPES
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import GasDomain, GasSource, Scene, Settings


@pytest.fixture(autouse=True)
def _vulkan(vulkan):
    """All of these run on the simkit engine."""


def _run(frames=6, sources=None, **dom):
    kw = {"voxel_size": 0.05, "vorticity": 0.0, "cooling": 0.0, "max_steps": 16, **dom}
    if sources is None:
        sources = [GasSource("s", center=(0, 0, 0.3), size=(0.15,) * 3, temperature=400.0, end=2)]
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-1, -1, 0), hi=(1, 1, 3), **kw))
    for s in sources:
        sc.add(s)
    sim = Simulation(sc)
    sim.step(frames)
    return sim.solvers["gas"]


def _height(s) -> float:
    g = s._cells
    d = g.values("density")
    z = g.origin[2] + (g.voxel_coords()[:, 2] + 0.5) * g.dx
    return float((z * d).sum() / d.sum())


def test_half_the_time_scale_is_the_same_smoke_at_half_the_speed():
    # 12 frames at half speed hold as much gas time as 6 at full; a source that is on for as long in gas time
    slow = _run(12, [GasSource("s", center=(0, 0, 0.3), size=(0.15,) * 3, temperature=400.0, end=4)], time_scale=0.5)
    full = _run(6)
    assert slow.gas.time == pytest.approx(full.gas.time, rel=1e-6)
    assert _height(slow) == pytest.approx(_height(full), rel=0.05)


def test_min_steps_is_the_fewest_a_frame_takes():
    assert _run(2, min_steps=5).steps_last_frame >= 5 > _run(2).steps_last_frame


def test_gravity_scale_zero_leaves_hot_smoke_where_it_is():
    still, up = _run(gravity_scale=0.0), _run()
    assert abs(_height(still) - 0.3) < 0.02 < _height(up) - 0.3
    assert _height(_run(gravity_scale=-1.0)) < 0.3  # turned over: hot gas sinks


def test_push_out_blows_smoke_away_from_the_shape_on_every_side():
    src = GasSource("s", center=(0, 0, 1.0), size=(0.15,) * 3, temperature=0.0)
    blown = _run(4, [GasSource(**{**vars(src), "push_out": 2.0})], gravity_scale=0.0)
    calm = _run(4, [src], gravity_scale=0.0)

    def spread(s):
        g = s._cells
        p = g.origin + (g.voxel_coords() + 0.5) * g.dx - np.array([0, 0, 1.0])
        d = g.values("density")[:, None]
        return np.sqrt((p * p * d).sum(0) / d.sum())

    assert (spread(blown) > 1.2 * spread(calm)).all()


def test_a_remove_source_takes_the_gas_away():
    feed = GasSource("s", center=(0, 0, 0.3), size=(0.15,) * 3, temperature=400.0)
    drain = GasSource("hood", center=(0, 0, 0.9), size=(0.5, 0.5, 0.15), shape="box", mode="remove", fuel=1.0)
    open_, hood = _run(24, [feed]), _run(24, [feed, drain])
    assert not hood.burns  # a drain feeds nothing, whatever its values say

    def above(s):
        g = s._cells
        z = g.origin[2] + (g.voxel_coords()[:, 2] + 0.5) * g.dx
        return float(s._cells.values("density")[z > 1.1].sum())

    assert above(open_) > 1.0 and above(hood) < 0.05 * above(open_)


def test_a_remove_source_takes_burning_gas_and_its_mass():
    fire = GasSource("f", center=(0, 0, 0.2), size=(0.2, 0.2, 0.1), shape="box", temperature=900.0, fire_power=60.0, density=0.0)
    lid = GasSource("lid", center=(0, 0, 0.2), size=(0.6, 0.6, 0.6), shape="box", mode="remove", start=8)
    s = _run(10, [fire, GasSource(**vars(lid))], combustion="oxygen", advection="conservative")
    assert s.oxygen and s.gas.by_mass
    g = s._cells
    p = g.origin + (g.voxel_coords() + 0.5) * g.dx - np.array([0, 0, 0.2])
    deep = (np.abs(p) < 0.4).all(1) & (np.abs(p) > 0.25).any(1)  # well inside the lid, clear of the bed
    assert g.values("temperature")[deep].max() < 150.0 and s.nonfinite() == 0


def test_flame_vorticity_stirs_the_flames_only():
    fire = [GasSource("f", center=(0, 0, 0.2), size=(0.2, 0.2, 0.1), shape="box", temperature=900.0, fuel=1.0)]
    cold = [GasSource("s", center=(0, 0, 0.3), size=(0.15,) * 3, temperature=200.0)]

    def speed(s):
        return np.concatenate([s.gas.grid.values(c) for c in "uvw"])

    assert np.array_equal(speed(_run(4, cold)), speed(_run(4, cold, flame_vorticity=2.0)))
    assert not np.allclose(speed(_run(4, fire)), speed(_run(4, fire, flame_vorticity=2.0)), atol=1e-2)


def test_velocities_are_written_in_the_shots_seconds(tmp_path):
    from orrunfx.gas.vdb import read_vdb

    s = _run(4, time_scale=0.5)
    s.write_vdb(tmp_path / "a.vdb")
    v = read_vdb(tmp_path / "a.vdb")["velocity"]
    v = np.asarray(v["blocks"] if isinstance(v, dict) else v.blocks)
    w = np.abs(s.gas.grid.centre_component("w", 2)).max()
    assert np.abs(v[..., 2]).max() == pytest.approx(0.5 * w, rel=0.01)


def test_the_look_settings_reach_every_way_the_gas_is_drawn():
    pytest.importorskip("orrunrender.volume")
    from orrunrender.volume import GAS_LOOKS, pyro_volume

    from orrunfx.app.vk.gas_volume import look_colours, look_medium

    s = _run(2, look="smoke", smoke_color=(1.0, 0.5, 0.25), smoke_opacity=2.0, smoke_scatter=0.6, flame_tint=(0.2, 0.4, 1.0))
    vol = s.volume()
    from orrunfx.render.orrun import volume_grids

    v = pyro_volume(volume_grids(vol), 293.15, look="smoke", drawn=vol)
    base = GAS_LOOKS["smoke"][0]
    assert v.color == pytest.approx([a * b for a, b in zip(base, (1.0, 0.5, 0.25), strict=True)])
    assert (v.density_scale, v.anisotropy, v.blackbody_tint) == (12.0, 0.6, (0.2, 0.4, 1.0))
    assert look_colours("smoke", vol["smoke_color"])[0] == pytest.approx(v.color)
    assert look_medium("smoke", vol) == (12.0, 0.6)
    plain = pyro_volume(volume_grids(vol), 293.15, look="smoke")
    assert (plain.color, plain.density_scale, plain.anisotropy) == (base, 6.0, 0.3)
    assert GasDomain("d").drawn() == {"look": "soot", "flame_brightness": 1.0, "smoke_color": [1.0] * 3,
                                      "smoke_opacity": 1.0, "smoke_scatter": 0.3, "flame_tint": [1.0] * 3}


def test_nodes_saved_before_these_settings_open_with_neutral_ones():
    new = set(ADDED_PARAMS["gas_domain"]) | set(ADDED_PARAMS["gas_source"])
    assert {"time_scale", "smoke_color", "push_out", "flame_vorticity"} <= new
    for kind, obj in (("gas_domain", GasDomain("d")), ("gas_source", GasSource("s"))):
        versions = NODE_TYPES[kind]
        for t in (versions.values() if isinstance(versions, dict) else [versions]):
            for p in ADDED_PARAMS[kind]:
                if p in t.defaults:
                    assert t.defaults[p] == getattr(obj, p)


def test_walls_push_as_fast_in_slow_motion_on_the_warp_engine():
    """A wall's speed is per second of the shot; the gas runs time_scale seconds in one, so it meets the wall faster."""
    import warp as wp

    from orrunfx.scene.scene import GasDomain, Scene, Settings

    seen = {}
    for ts in (1.0, 0.5):
        sc = Scene(settings=Settings(device="cpu"))
        sc.add(GasDomain("air", lo=(-0.4,) * 3, hi=(0.4,) * 3, voxel_size=0.1, engine="warp", time_scale=ts))
        sc.add(GasSource("s", center=(0, 0, 0), size=(0.2,) * 3))
        s = Simulation(sc).solvers["gas"]
        s.step(1 / 24)

        class Box:
            count = 1
            transform = wp.array([wp.transform_identity()], dtype=wp.transform, device="cpu")
            half_extents = wp.array([wp.vec3(0.15, 0.15, 0.15)], dtype=wp.vec3, device="cpu")
            velocity = wp.array([wp.spatial_vector(1.0, 0, 0, 0, 0, 0)], dtype=wp.spatial_vector, device="cpu")

        s._colliders = {"b": Box}
        s._rasterize(s.gas)
        seen[ts] = max(float(np.abs(s.gas.grid[k].numpy()).max()) for k in ("su", "sv", "sw"))
    assert seen[0.5] == pytest.approx(2.0 * seen[1.0], rel=1e-5) and seen[1.0] > 0
