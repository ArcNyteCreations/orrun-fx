# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic scatter (gate 4): many threads adding floats into few bins through fixed-point int64 atomics,
and float min/max through integer atomics, give the exact sums (the integer sum of the rounded values, in any
order) and the same bits run after run."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

SRC = r"""
import scatter;
struct P { float* v; int* bin; int64_t* sum; uint* mx; uint* mn; int n; float scale; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void scatter_add(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    int b = pc.bin[i];
    atomic_add_fixed((Atomic<int64_t>*)(pc.sum + b), pc.v[i], pc.scale);
    atomic_max_f((Atomic<uint>*)(pc.mx + b), pc.v[i]);
    atomic_min_f((Atomic<uint>*)(pc.mn + b), pc.v[i]);
}
"""

N, BINS, SCALE = 200_000, 7, float(2**20)


def test_fixed_point_scatter_exact_and_repeatable():
    from orrunfx.simkit import device
    from orrunfx.simkit.prims import buffer
    from orrunfx.simkit.vkreplay import Replay

    try:
        dev = device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")
    rp = Replay(dev)
    k = rp.kernel(dev.load_module_from_source("scatter_test", SRC), "scatter_add")
    rng = np.random.default_rng(5)
    v = (rng.standard_normal(N) * 10.0 ** rng.uniform(-4, 2, N)).astype(np.float32)
    v[:3] = (-0.0, 0.0, -1e-30)
    b = rng.integers(0, BINS, N).astype(np.int32)
    vb, bb = buffer(dev, 0, v), buffer(dev, 0, b)
    runs = []
    for _ in range(2):
        s = buffer(dev, 0, np.zeros(BINS, np.int64))
        mx = buffer(dev, 0, np.zeros(BINS, np.uint32))
        mn = buffer(dev, 0, np.full(BINS, 0xFFFFFFFF, np.uint32))
        rec = rp.record()
        rec.dispatch(k, N, struct.pack("<5Qif", vb.device_address, bb.device_address, s.device_address,
                                       mx.device_address, mn.device_address, N, SCALE))
        rec.end()
        rec.submit()
        runs.append((s.to_numpy().view(np.int64)[:BINS].copy(), mx.to_numpy().view(np.uint32)[:BINS].copy(),
                     mn.to_numpy().view(np.uint32)[:BINS].copy()))
    for a, c in zip(runs[0], runs[1], strict=True):
        assert np.array_equal(a, c)  # bit-equal run to run
    want = np.zeros(BINS, np.int64)
    np.add.at(want, b, np.floor(v.astype(np.float64) * SCALE + 0.5).astype(np.int64))
    assert np.array_equal(runs[0][0], want)
    keys = runs[0][1]
    got_max = np.where(keys & 0x80000000, keys & 0x7FFFFFFF, ~keys).view(np.float32)
    keys = runs[0][2]
    got_min = np.where(keys & 0x80000000, keys & 0x7FFFFFFF, ~keys).view(np.float32)
    for j in range(BINS):
        assert got_max[j] == v[b == j].max() and got_min[j] == v[b == j].min()
    rp.close()
