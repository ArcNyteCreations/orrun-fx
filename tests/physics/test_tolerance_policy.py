# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU-vs-CUDA tolerance policy (tests/orrunfx_testing.py TOLERANCE, backlog B42) and the device
parametrisation: the same kernels on every device, checked against a float64 numpy reference."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx_testing import TOLERANCE, assert_close, devices, on_device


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


@pytest.mark.parametrize("device", devices())
def test_elementwise_and_reduction_kernels_match_numpy(device):
    import warp as wp

    device = on_device(device)

    @wp.kernel
    def saxpy_sqrt(a: float, x: wp.array(dtype=float), y: wp.array(dtype=float), out: wp.array(dtype=float)):
        i = wp.tid()
        out[i] = wp.sqrt(a * x[i] + y[i])

    @wp.kernel
    def atomic_sum(x: wp.array(dtype=float), total: wp.array(dtype=float)):
        wp.atomic_add(total, 0, x[wp.tid()])

    rng = np.random.default_rng(7)
    x = rng.random(10_000, dtype=np.float32)
    y = rng.random(10_000, dtype=np.float32)
    xd, yd = wp.array(x, device=device), wp.array(y, device=device)
    out = wp.empty_like(xd)
    wp.launch(saxpy_sqrt, dim=len(x), inputs=[0.5, xd, yd, out], device=device)
    assert_close("elementwise", out.numpy(), np.sqrt(0.5 * x.astype(np.float64) + y), what="sqrt(a*x+y)")

    total = wp.zeros(1, dtype=float, device=device)
    wp.launch(atomic_sum, dim=len(x), inputs=[xd, total], device=device)
    assert_close("reduction", total.numpy()[0], x.astype(np.float64).sum(), what="atomic sum")
