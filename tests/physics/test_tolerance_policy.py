# SPDX-License-Identifier: GPL-3.0-or-later
"""The tolerance policy for comparing numbers (tests/orrunfx_testing.py TOLERANCE, backlog B42)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx_testing import TOLERANCE, assert_close


def test_kinds_are_strict_where_they_must_be():
    assert_close("exact", np.arange(5), np.arange(5))
    with pytest.raises(AssertionError, match="'exact' tolerance"):
        assert_close("exact", np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-12]))
    assert_close("elementwise", np.float32([1.0]), np.float32([1.0 + 5e-7]))
    with pytest.raises(AssertionError):
        assert_close("elementwise", [1.0], [1.001])
    assert_close("solver", [[0.5, 0.2, 0.1]], [[0.5004, 0.2, 0.1]])  # under a millimetre
    with pytest.raises(AssertionError, match="shape"):
        assert_close("reduction", np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="unknown tolerance kind"):
        assert_close("loose", 1.0, 1.0)
    # looser kinds never get stricter than tighter ones
    order = ["exact", "elementwise", "reduction"]
    assert all(TOLERANCE[a] <= TOLERANCE[b] for a, b in zip(order, order[1:]))
