# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit hash grid against every pair measured: the same neighbours within the radius, each once."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

SRC = r"""
import hashgrid;
import grid;
struct P { HashGrid* g; float* pts; uint* out; int n; float r; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void count(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 64), 0, 0);
    int i = int(t.x);
    if (i >= pc.n) return;
    float3 p = float3(pc.pts[3 * i], pc.pts[3 * i + 1], pc.pts[3 * i + 2]);
    HashGridQuery q = hash_grid_query(*pc.g, p, pc.r);
    int j;
    uint c = 0, h = 0, visited = 0;
    while (q.next(j))
    {
        visited += 1;
        float3 d = float3(pc.pts[3 * j], pc.pts[3 * j + 1], pc.pts[3 * j + 2]) - p;
        if (dot(d, d) <= pc.r * pc.r) { c += 1; h += (uint(j) + 1u) * 2654435761u; }
    }
    pc.out[3 * i] = c; pc.out[3 * i + 1] = h; pc.out[3 * i + 2] = visited;
}
"""


def test_hashgrid_finds_every_neighbour_once():
    from orrunfx.simkit import device
    from orrunfx.simkit.prims import HashGrid, buffer
    from orrunfx.simkit.vkreplay import Replay

    try:
        dev = device.sim_device()
    except RuntimeError as e:
        pytest.skip(str(e))
    n, r, dims = 5000, 0.08, (16, 16, 16)
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32)  # spans more cells than dims: cells wrap
    rp = Replay(dev)
    hg = HashGrid(rp, *dims, capacity=n)
    pb, ob = buffer(dev, 0, pts), buffer(dev, 12 * n)
    k = rp.kernel(dev.load_module_from_source("simkit_hg_test", SRC), "count")
    rec = rp.record()
    hg.record_build(rec, pb, n, 2.0 * r)
    rec.dispatch(k, n, struct.pack("<3Qif", hg.info.device_address, pb.device_address, ob.device_address, n, r))
    rec.end()
    rec.submit()
    got = ob.to_numpy().view(np.uint32).reshape(n, 3)
    rp.close()

    near = ((pts[:, None] - pts[None]) ** 2).sum(2) <= np.float32(r) * np.float32(r)
    name = (np.arange(n, dtype=np.uint32) + np.uint32(1)) * np.uint32(2654435761)
    assert np.array_equal(got[:, 0], near.sum(1))
    assert np.array_equal(got[:, 1], (near * name).sum(1, dtype=np.uint32))  # these very points
    assert (got[:, 2] >= got[:, 0]).all() and got[:, 2].mean() < 0.2 * n  # and most of the others were never looked at
