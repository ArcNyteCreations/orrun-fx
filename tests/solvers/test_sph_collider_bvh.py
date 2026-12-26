# SPDX-License-Identifier: GPL-3.0-or-later
"""Each fluid particle visits only the colliders it could touch (docs/SPARSE_SOLVERS.md), with the same results."""

import time

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, FluidBlock, RigidBox, Scene, Settings, Tank
from orrunfx.solvers import sph_fluid


def boxes_scene(n: int) -> Scene:
    s = Scene(settings=Settings(device="cpu"), tank=Tank((0, 0, 0), (2.0, 2.0, 1.0)))
    s.fluids.append(FluidBlock("water", (0.0, 0.0, 0.0), (0.5, 0.5, 0.3), spacing=0.05))
    k = int(np.ceil(np.sqrt(n)))
    for i in range(n):  # some in the water's way, most far off
        s.rigid_boxes.append(RigidBox(f"b{i}", (0.3 + 1.6 * (i % k) / k, 0.3 + 1.6 * (i // k) / k, 0.4),
                                      (0.03, 0.03, 0.03), density=500.0 + 50.0 * (i % 7)))
    s.coupling.append({"source": "rigid", "target": "fluid", "mode": "lagged"})
    return s


def run(scene: Scene, frames: int, bvh: bool, monkeypatch) -> tuple[np.ndarray, np.ndarray]:
    monkeypatch.setattr(sph_fluid, "BVH_MIN_COLLIDERS", 8 if bvh else 10**9)
    sim = Simulation(scene)
    sim.step(frames)
    return sim.solvers["fluid"].x.numpy(), sim.solvers["rigid"].body_transforms()


@pytest.mark.usefixtures("vulkan")
def test_boxes_bit_identical_with_and_without_the_bvh(monkeypatch):
    s = boxes_scene(25)
    s.settings.sleep = False
    a = run(s, 12, True, monkeypatch)
    b = run(s, 12, False, monkeypatch)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.usefixtures("vulkan")
def test_fracture_pieces_bit_identical_with_and_without_the_bvh(monkeypatch):
    """Convex pieces with sharp corners: the bounds must hold their whole grown shape, not just r past them."""
    s = Scene(settings=Settings(device="cpu", sleep=False), tank=Tank((0, 0, 0), (1.2, 0.6, 1.0)))
    s.fluids.append(FluidBlock("w", (0.0, 0.0, 0.0), (0.4, 0.6, 0.5), spacing=0.05))
    s.breakables.append(Breakable("wall", (0.7, 0.3, 0.25), (0.03, 0.28, 0.25), material="glass", pieces=20, seed=2,
                                  strength=0.05, anchored=False))
    s.coupling.append({"source": "rigid", "target": "fluid", "mode": "lagged"})
    a = run(s, 20, True, monkeypatch)
    b = run(s, 20, False, monkeypatch)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_padded_radius_holds_every_point_a_particle_counts_as_inside():
    """Sample points of the grown convex shape all lie within its padded radius."""
    import warp as wp

    from orrunfx.coupling.interfaces import BoxColliders, hull_planes

    rng = np.random.default_rng(3)
    pts = rng.normal(size=(12, 3)) * [0.2, 0.02, 0.1]  # a thin sliver: sharp corners
    pl = np.asarray(hull_planes(pts), np.float32)
    cols = BoxColliders(1, wp.zeros(1, dtype=wp.transform), wp.array([0.5 * np.ptp(pts, 0)], dtype=wp.vec3),
                        wp.zeros(1, dtype=wp.spatial_vector), wp.zeros(1, dtype=wp.int32),
                        planes=wp.array(pl, dtype=wp.vec4), plane_range=wp.array([[0, len(pl)]], dtype=wp.vec2i))
    r = 0.01
    R = sph_fluid.padded_radius(cols, r)[0]
    q = rng.uniform(-1, 1, size=(200000, 3)) * (np.abs(pts).max(0) + 4 * r)
    inside = (q @ pl[:, :3].T - pl[:, 3] - r < 0).all(1)
    assert inside.any() and np.linalg.norm(q[inside], axis=1).max() <= R


@pytest.mark.usefixtures("vulkan")
@pytest.mark.serial
def test_far_colliders_cost_little(monkeypatch):
    """Speed gate: 400 boxes, nearly all far from the water."""
    from orrunfx_testing import check_speed

    def fluid_time(bvh: bool) -> float:
        monkeypatch.setattr(sph_fluid, "BVH_MIN_COLLIDERS", 8 if bvh else 10**9)
        sim = Simulation(boxes_scene(400))
        sim.step(1)
        fl = sim.solvers["fluid"]
        t = time.perf_counter()
        for _ in range(24):
            fl.step(1 / 24 / 48)
        return time.perf_counter() - t

    with_bvh, without = fluid_time(True), fluid_time(False)
    check_speed(with_bvh * 1.5 < without, f"400 colliders: {with_bvh:.2f} s with the BVH vs {without:.2f} s without")
