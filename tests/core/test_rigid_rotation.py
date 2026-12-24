# SPDX-License-Identifier: GPL-3.0-or-later
"""A rigid box starts turned the way its Rotation says: in both rigid solvers, in the picture and in what is picked."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from orrunfx.core.commands import Engine
from orrunfx.scene.scene import RigidBox, Scene

TURNS = [(0.0, 0.0, 0.0), (30.0, 0.0, 0.0), (0.0, -50.0, 20.0), (12.0, 34.0, 56.0), (180.0, 90.0, -270.0)]


@pytest.mark.parametrize("turn", TURNS)
def test_the_quaternion_is_xyz_euler(turn):
    q = RigidBox("b", (0, 0, 0), (1, 1, 1), rotation=turn).start_turn()
    assert np.allclose(Rotation.from_quat(q).as_matrix(), Rotation.from_euler("xyz", turn, degrees=True).as_matrix())


def _engine(rotation=None, **more) -> Engine:
    e = Engine()
    e.create_object(kind="rigid_box", name="a", position=[0.0, 0.0, 3.0], half_extents=[0.3, 0.1, 0.1], **more)
    if rotation:
        e.set_param("a", "rotation", rotation)
    return e


@pytest.mark.parametrize("solver", ["newton", "slang"])
def test_the_solver_starts_it_turned_and_it_lands_flat(solver):
    e = _engine([0.0, 40.0, 0.0])
    e.set_settings(rigid_engine=solver)
    e.step(1)
    q = e.sim.solvers["rigid"].body_transforms()[0]
    assert np.allclose(np.abs(q[3:]), np.abs(Rotation.from_euler("xyz", [0, 40, 0], degrees=True).as_quat()), atol=1e-3)
    e.step(60)
    z = float(e.sim.solvers["rigid"].body_transforms()[0][2])
    assert 0.08 < z < 0.13, "it tipped over and lies on a long face"


@pytest.mark.parametrize("solver", ["newton", "slang"])
def test_a_welded_pair_keeps_its_shape(solver):
    from orrunfx.core.simulation import Simulation

    s = Scene()
    s.settings.rigid_engine = solver
    s.rigid_boxes = [RigidBox("a", (0.0, 0.0, 2.0), (0.2, 0.1, 0.1), rotation=(0.0, 30.0, 10.0)),
                     RigidBox("b", (0.3, 0.0, 2.1), (0.1, 0.1, 0.1), rotation=(45.0, 0.0, 0.0), weld="a")]
    sim = Simulation(s)

    def between():
        q = sim.solvers["rigid"].body_transforms().astype(float)
        ra, rb = Rotation.from_quat(q[0, 3:]), Rotation.from_quat(q[1, 3:])
        return np.concatenate([ra.inv().apply(q[1, :3] - q[0, :3]), (ra.inv() * rb).as_matrix().ravel()])

    ra = Rotation.from_euler("xyz", (0, 30, 10), degrees=True)
    want = np.concatenate([ra.inv().apply([0.3, 0.0, 0.1]),
                           (ra.inv() * Rotation.from_euler("xyz", (45, 0, 0), degrees=True)).as_matrix().ravel()])
    assert np.allclose(between(), want, atol=1e-3)
    for _ in range(6):
        sim.step()
    assert np.allclose(between(), want, atol=0.02)


def test_rotate_and_an_old_file(tmp_path):
    e = _engine()
    e.transform_object("a", turn=[0.0, 0.0, 90.0])
    assert np.allclose(e.scene.rigid_boxes[0].rotation, (0.0, 0.0, 90.0))
    d = json.loads(json.dumps(e.scene.to_dict()))  # as an older version saved it
    del d["graph"]["nodes"]["a"]["params"]["rotation"]
    for b in d.get("rigid_boxes", []):
        b.pop("rotation", None)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(d), "utf-8")
    again = Engine()
    again.load_scene(str(path))
    assert again.scene.rigid_boxes[0].rotation == (0.0, 0.0, 0.0)


def test_joint_part_of_a_turned_box():
    from orrunfx.destruction.joints import box_part

    q = Rotation.from_euler("xyz", (20, 30, 40), degrees=True)
    p = box_part(0, (1.0, 2.0, 3.0), (0.2, 0.3, 0.4), q.as_quat())
    d = p.points @ p.normals.T - p.offsets
    assert np.allclose(d.max(axis=0), 0.0, atol=1e-9)
