# SPDX-License-Identifier: GPL-3.0-or-later
"""TEMPORARY (issues 239, 251): measure the hood gates' through-share on this machine. Removed before merge."""

import platform
import warnings

import pytest
import warp as wp

from test_hair_cloth import _hood, _through  # noqa: E402  (tests/hair is on sys.path under pytest)


@pytest.mark.slow
@pytest.mark.parametrize("run", range(4))
@pytest.mark.parametrize("mode", ["one_way", "lagged"])
def test_measure_hood_through(mode, run):
    e = _hood(True, mode, 600.0 if mode == "lagged" else 1.0)
    e.step(20)
    v = _through(e)
    dev = e.sim.device if hasattr(e.sim, "device") else "?"
    warnings.warn(f"HOODMEASURE mode={mode} run={run} host={platform.node()} device={dev} cuda={wp.is_cuda_available()} through={v:.5f}",
                  stacklevel=1)
