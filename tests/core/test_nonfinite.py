"""The engine's NaN guard counts arrays where they live (core/simulation.py nonfinite_count)."""

import numpy as np
import warp as wp

from orrunfx.core import simulation


def test_host_arrays_are_never_handed_to_a_gpu_kernel(monkeypatch):
    # the unified cloth solver keeps its state on the host while the scene runs on CUDA: a CUDA kernel that read it
    # stopped the whole device (error 700)
    def launch(*a, **k):
        raise AssertionError("a host array went to a kernel")

    monkeypatch.setattr(simulation.wp, "launch", launch)
    x = np.zeros((4, 3), np.float32)
    x[1, 2], x[3, 0] = np.nan, np.inf
    arrays = [wp.array(x, dtype=wp.vec3, device="cpu"), x, None, np.zeros((0, 3), np.float32), np.ones(5)]
    assert simulation.nonfinite_count(arrays) == 4
