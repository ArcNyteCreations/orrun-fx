# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal sheets (D4): plate bending against theory, dents that stay, welds that tear, two-way hits, the app path."""

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, MetalSheet, RigidBox, Scene
from orrunfx.solvers.metal_shell import MOST_PIECES, check_sheet, fineness, sheet_mesh, welded_edges


def test_welded_edges_and_mesh():
    assert welded_edges("all") == {"left", "right", "top", "bottom"}
    assert welded_edges("none") == set()
    assert welded_edges("left, top") == {"left", "top"}
    with pytest.raises(ValueError):
        welded_edges("middle")
    m = MetalSheet("p", position=(1, 2, 3), size=(1.0, 0.5), rotation=(90, 0, 0), resolution=0.1, welded="left")
    v, f, w = sheet_mesh(m)
    assert np.allclose(v.mean(axis=0), (1, 2, 3))
    assert np.ptp(v[:, 1]) < 1e-9 and np.ptp(v[:, 2]) == pytest.approx(0.5)  # stood up by the rotation
    assert len(w) == 2 * 6  # two rows of the 0.5 m edge
    with pytest.raises(ValueError):
        check_sheet(MetalSheet("p", material="paper"))
    with pytest.raises(ValueError):
        check_sheet(MetalSheet("p", size=(10.0, 10.0), resolution=0.01))


def _ram(speed, weld_strength=0.0, seconds=0.5, z=0.8, density=7800.0):
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 0.6), size=(0.6, 0.6), resolution=0.06,
                                     welded="all", weld_strength=weld_strength))
    s.rigid_boxes.append(RigidBox("ram", position=(0, 0, z), half_extents=(0.08, 0.08, 0.08), density=density,
                                  velocity=(0, 0, -speed)))
    sim = Simulation(s)
    sim.step(int(seconds * 24))
    return sim


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_hit_dents_the_plate_and_the_plate_stops_the_ram():
    sim = _ram(6.0)
    metal, rigid = sim.solvers["metal"], sim.solvers["rigid"]
    dent = metal.stats()["sheets"]["plate"]
    # bent for good, by the 2 cm its energy pays for. The sharpest crease is 0.048 with four times the work in every step, 0.049 as it is
    assert dent["max_fold"] > 0.04 and 0.01 < dent["out_of_plane"] < 0.03
    assert dent["bend_energy"] > 1.0
    z = rigid.body_transforms()[0, 2]
    assert 0.3 < z < 0.75  # stopped in the dent, not through the plate and not bounced off over it
    v = rigid.state_0.body_qd.numpy()[0]
    assert abs(v[2]) < 2.0  # the plate took most of its 6 m/s


@pytest.mark.usefixtures("vulkan")
def test_soft_touch_leaves_no_dent():
    """A 4 kg block set down on the plate bends it, but only elastically."""
    sim = _ram(0.0, seconds=0.4, z=0.6 + 0.08 + 0.002, density=1000.0)
    dent = sim.solvers["metal"].stats()["sheets"]["plate"]
    assert dent["max_fold"] < 1e-3
    assert sim.solvers["rigid"].body_transforms()[0, 2] > 0.6 + 0.07  # and it stays on top


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_weak_welds_tear():
    sim = _ram(8.0, weld_strength=2.0e3, seconds=0.4)
    assert sim.solvers["metal"].stats()["welds_broken"] > 0
    strong = _ram(8.0, weld_strength=0.0, seconds=0.4)
    assert strong.solvers["metal"].stats()["welds_broken"] == 0


@pytest.mark.usefixtures("vulkan")
def test_engine_create_edit_cache(tmp_path):
    e = Engine()
    e.create_object("metal_sheet", "hull", position=[0, 0, 0.6], size=[0.6, 0.6], resolution=0.06)
    e.create_object("rigid_box", "ram", position=[0, 0, 0.8], half_extents=[0.08, 0.08, 0.08], density=7800,
                    velocity=[0, 0, -6])
    with pytest.raises(CommandError):
        e.set_param("hull", "material", "cardboard")
    with pytest.raises(CommandError):
        e.create_object("metal_sheet", "bad", welded="middle")
    e.set_param("hull", "thickness", 0.003)
    e.translate_object("hull", [0, 0, 0.0])
    assert e.get_object("hull")["thickness"] == 0.003
    e.start_recording()
    e.step(4)
    e.export_cache(str(tmp_path / "c.usda"))
    text = (tmp_path / "c.usda").read_text()
    assert 'string orrunfx = "metal_sheet"' in text and "faceVertexIndices" in text
    e.delete_object("hull")
    assert "hull" not in e.scene.object_names()


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_dent_makes_a_crumple_sound(tmp_path):
    e = Engine()
    e.create_object("metal_sheet", "hull", position=[0, 0, 0.6], size=[0.6, 0.6], resolution=0.06)
    e.create_object("rigid_box", "ram", position=[0, 0, 0.8], half_extents=[0.08, 0.08, 0.08], density=7800,
                    velocity=[0, 0, -6])
    r = e.destruction_sound(0.5, out_dir=str(tmp_path))
    rep = r["sheets"]["hull"]
    assert "crumple.wav" in rep["files"] and rep["snaps"] > 0
    assert (tmp_path / "sheet_hull" / "crumple.wav").stat().st_size > 1000


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_a_still_plate_sleeps_and_a_falling_block_wakes_it_before_it_lands():
    """docs/SPARSE_SOLVERS.md: once every sheet is still the metal solver stops stepping; a block falling from
    far above leaves it asleep until it comes near, then the plate is awake to take the hit."""
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 0.6), size=(0.6, 0.6), resolution=0.06, welded="all"))
    s.rigid_boxes.append(RigidBox("ram", position=(0, 0, 5.0), half_extents=(0.08, 0.08, 0.08), density=7800.0))
    sim = Simulation(s)
    metal = sim.solvers["metal"]
    sim.step(16)
    assert metal.asleep, "the block 4 m up does not keep the plate awake"
    awake = Simulation(Scene.from_dict({**s.to_dict(), "settings": {**s.to_dict()["settings"], "sleep": False}}))
    sim.step(7)  # the block has just landed and turned round. Its flight after that magnifies rounding: 0.03 mm in the
    awake.step(23)  # start height moves it 0.6 mm here and 27 mm seven frames later, asleep or not
    assert metal.frames_asleep > 0
    np.testing.assert_allclose(sim.solvers["rigid"].body_transforms()[0, :3],
                               awake.solvers["rigid"].body_transforms()[0, :3], atol=0.002)
    assert metal.stats()["sheets"]["plate"]["max_fold"] == pytest.approx(
        awake.solvers["metal"].stats()["sheets"]["plate"]["max_fold"], rel=0.2, abs=1e-3)


@pytest.mark.usefixtures("vulkan")
def test_a_block_resting_beside_a_sheet_stays_where_it_is():
    """The floor holds the block up once, in its own solver, not again in the sheets'."""
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 0.0025), size=(0.3, 0.3), thickness=0.003, resolution=0.05, welded="none"))
    s.rigid_boxes.append(RigidBox("block", (0.26, 0, 0.1), (0.1, 0.1, 0.1), density=700.0))
    sim = Simulation(s)
    high = []
    for _ in range(12):
        sim.step(1)
        high.append(sim.solvers["rigid"].body_transforms()[0, 2])
    assert np.abs(np.array(high) - 0.1).max() < 0.002


@pytest.mark.usefixtures("vulkan")
def test_a_shot_resumes_after_a_body_has_come_near():
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 1), size=(0.4, 0.4), thickness=0.002, resolution=0.05))
    s.rigid_boxes.append(RigidBox("ram", (0, 0, 1.5), (0.08, 0.08, 0.08), density=7800.0, velocity=(0, 0, -5.0)))
    one, two = Simulation(s), Simulation(s)
    one.step(1)
    assert not one.solvers["metal"]._pieces  # still far away
    one.step(3)
    assert one.solvers["metal"]._pieces
    saved = checkpoint.snapshot(one)
    two.step(1)  # (as resuming does)
    checkpoint.restore(two, *saved)
    one.step(2)
    two.step(2)
    assert np.array_equal(one.solvers["metal"].positions("plate"), two.solvers["metal"].positions("plate"))
    assert one.solvers["metal"].dent("plate")["max_fold"] > 0.02
    assert np.array_equal(one.solvers["rigid"].body_transforms(), two.solvers["rigid"].body_transforms())


def test_a_large_sheet_that_can_tear_is_as_fine_as_there_is_room_for():
    m = MetalSheet("wall", size=(2.5, 2.5), resolution=0.05, tear=1.0)
    check_sheet(m)
    assert 0.0125 <= fineness(m) < 0.0135
    with pytest.raises(ValueError, match="vertices"):
        check_sheet(MetalSheet("wall", size=(2.5, 2.5), resolution=0.05, tear=1.0, tear_size=0.01))


@pytest.mark.usefixtures("vulkan")
def test_a_sheet_across_a_wall_meets_48_of_its_pieces():
    """Software Vulkan read one row past the last piece, which 48 pieces put on the next page of memory: the app went down
    (ui-stress, seed 48516)."""
    s = Scene()
    s.breakables.append(Breakable(name="wall", position=(0.6, 0.3, 0.5), half_extents=(0.5, 0.1, 0.5), material="concrete", pieces=40, shards=400.0, breaks=1))
    s.metal_sheets.append(MetalSheet(name="plate", position=(0.6, 0.3, 0.6), size=(1.0, 1.0), resolution=0.1))
    sim = Simulation(s)
    metal, met = sim.solvers["metal"], []
    step = metal.core.step

    class Enough(Exception):  # the rest of the frame takes a minute
        pass

    def seen(*a, **k):
        step(*a, **k)
        met.append(metal.core.n_ride)
        if met.count(MOST_PIECES) == 3:
            raise Enough

    metal.core.step = seen
    with pytest.raises(Enough):
        sim.step()
    assert MOST_PIECES * 128 * 4 % 4096 == 0, "a whole number of pages, or this looks at nothing"
    assert np.isfinite(metal.core.positions()).all()


def test_a_round_solid_whose_corners_nearly_meet_still_gets_its_grid(monkeypatch):
    """Qhull gave up on corners 5e-7 apart and the step failed (ui-stress seed 49221, 2026-12-30)."""
    import scipy.spatial as S

    from orrunfx.coupling.interfaces import hull_planes
    from orrunfx.solvers.metal_shell import _hull_grid

    turn = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    planes = np.asarray(hull_planes([(0.1 * np.cos(a), 0.1 * np.sin(a), z) for a in turn for z in (-0.05, 0.05)]), np.float32)
    want, hull, asked = _hull_grid(planes), S.ConvexHull, []

    def fails_first(pts, qhull_options=None):
        asked.append(qhull_options)
        if qhull_options is None:
            raise S.QhullError("QH6297 Qhull precision error")
        return hull(pts, qhull_options=qhull_options)

    monkeypatch.setattr(S, "ConvexHull", fails_first)
    got = _hull_grid(planes)
    assert asked == [None, "QJ"]
    assert got.keys() == want.keys() if isinstance(want, dict) else np.allclose(got, want, atol=1e-5)
