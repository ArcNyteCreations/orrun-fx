# SPDX-License-Identifier: GPL-3.0-or-later
"""The reference field models the brick store is measured on."""

import numpy as np
import pytest

from orrunfx.unified import baseline


@pytest.mark.parametrize("obj", baseline.OBJECTS)
def test_reference_objects_are_solid(obj):
    f = baseline.reference_field(obj)
    lo, hi = (np.asarray(b) for b in f.bounds())
    assert f.distance(((lo + hi) / 2 + [0.3, 0, 0])[None])[0] < 0  # off the bore's axis, inside
    assert f.distance(hi[None] + 1.0)[0] > 0
