# SPDX-License-Identifier: GPL-3.0-or-later
"""Quick Effects > Rigid Bodies on plain shapes: turned ones too, and round ones start as any other."""

import numpy as np
import pytest

from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import Engine
from orrunfx.coupling.interfaces import hull_planes


@pytest.mark.parametrize("turn", [[0, 0, 0], [0, 0, 30], [0, 0, 45], [20, 35, 50]])
def test_a_turned_box_becomes_a_rigid_body(turn):
    e = Engine()
    k = e.add_shape("field_box")["id"]
    e.transform_object(k, move=[1, 0, 0])
    e.set_origins([k], "world")
    e.transform_object(k, turn=turn)
    e.apply_transforms([k])
    got = e.field_to_physical(SO.end_of(e.scene.graph, k))
    assert len(got["parts"]) == 1 and not got["skipped"]


def test_a_fine_round_hull_gets_few_planes_that_still_hold_it():
    d = np.random.default_rng(1).normal(size=(4000, 3))
    planes = np.array(hull_planes(0.5 * d / np.linalg.norm(d, axis=1)[:, None]))
    assert len(planes) < 200  # one for each of its 8,000 triangles took minutes to sort through
    assert 0.44 < planes[:, 3].min() and planes[:, 3].max() <= 0.5 + 1e-9
    assert len(hull_planes([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])) == 6
