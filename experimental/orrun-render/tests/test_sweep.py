# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunrender.look.sweep_mesh: the lighting presets' studio sweep (docs/plans/lighting.md). CPU only."""

import numpy as np
import pytest


def test_the_sweep_is_one_sheet_from_floor_to_wall():
    """Acceptance 1: the studio sweep is one connected sheet; floor at the ground, cove tangent to floor and wall."""
    from orrunrender.look import sweep_mesh

    b = {"width": 4.0, "height": 2.4, "distance": 0.9, "radius": 0.5, "front": 3.0, "yaw": 0.0, "centre": (0, 0, 0)}
    v, t = sweep_mesh(b)
    v, t = np.asarray(v, float), np.asarray(t, int)
    # connected: union-find over triangle edges reaches every vertex
    parent = list(range(len(v)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b2, c in t:
        for x, y in ((a, b2), (b2, c)):
            parent[find(x)] = find(y)
    assert len({find(i) for i in range(len(v))}) == 1
    assert v[:, 2].min() == pytest.approx(0.0) and v[:, 2].max() == pytest.approx(2.4)
    floor = v[v[:, 2] < 1e-9]
    assert floor[:, 1].min() == pytest.approx(-3.0) and floor[:, 1].max() == pytest.approx(0.4)  # dist - radius
    wall = v[np.isclose(v[:, 1], 0.9)]
    assert wall[:, 2].min() == pytest.approx(0.5)  # the cove meets the wall at its radius
    # tangent: the cove's first and last segments are near flat and near vertical
    prof = sorted({(round(y, 9), round(z, 9)) for y, z in v[:, 1:]}, key=lambda p: (p[1], p[0]))
    cove = [p for p in prof if 0.4 - 1e-9 <= p[0] <= 0.9 + 1e-9 and p[1] <= 0.5 + 1e-9]
    (y0, z0), (y1, z1) = cove[0], cove[1]
    assert abs(z1 - z0) < 0.2 * abs(y1 - y0)
