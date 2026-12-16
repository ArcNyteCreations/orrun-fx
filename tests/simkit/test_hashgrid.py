# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit hash grid against wp.HashGrid: same neighbours within the radius, visited in the same order."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")
wp = pytest.importorskip("warp")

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
        if (dot(d, d) <= pc.r * pc.r) { c += 1; h = h * 31u + uint(j); }
    }
    pc.out[3 * i] = c; pc.out[3 * i + 1] = h; pc.out[3 * i + 2] = visited;
}
"""


@wp.kernel
def _ref(grid: wp.uint64, pts: wp.array(dtype=wp.vec3), r: float, out: wp.array2d(dtype=wp.uint32)):
    i = wp.tid()
    p = pts[i]
    q = wp.hash_grid_query(grid, p, r)
    c = wp.uint32(0)
    h = wp.uint32(0)
    v = wp.uint32(0)
    for j in q:
        v += wp.uint32(1)
        d = pts[j] - p
        if wp.dot(d, d) <= r * r:
            c += wp.uint32(1)
            h = h * wp.uint32(31) + wp.uint32(j)
    out[i, 0] = c
    out[i, 1] = h
    out[i, 2] = v


def test_hashgrid_matches_warp():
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

    wp.init()
    g = wp.HashGrid(*dims, device="cpu")
    wpts = wp.array(pts, dtype=wp.vec3, device="cpu")
    g.build(wpts, 2.0 * r)
    out = wp.zeros((n, 3), dtype=wp.uint32, device="cpu")
    wp.launch(_ref, dim=n, inputs=[g.id, wpts, r, out], device="cpu")
    ref = out.numpy()
    assert np.array_equal(got[:, 0], ref[:, 0])  # same neighbours
    assert np.array_equal(got[:, 2], ref[:, 2])  # same candidates visited
    assert np.array_equal(got[:, 1], ref[:, 1])  # in the same order
