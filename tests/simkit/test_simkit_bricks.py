# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit brick sampling (the renderer's shared brick reader over buffer addresses) against the CPU store:
distance equal to BrickStore._own_sdf (level-0 trilinear, coarser levels where level 0 has no brick, sharp-edge
cells), gradient equal to the trilinear read's slope."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

SRC = r"""
import bricks;
struct P { BrickArrays* b; float* pts; float* out; int n; int store; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void query(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    float4 r = brick_query(*pc.b, pc.store, float3(pc.pts[3 * i], pc.pts[3 * i + 1], pc.pts[3 * i + 2]));
    pc.out[4 * i] = r.x; pc.out[4 * i + 1] = r.y; pc.out[4 * i + 2] = r.z; pc.out[4 * i + 3] = r.w;
}
"""


def _box(h, R):
    def d(p):
        q = np.abs(np.asarray(p, np.float64) @ R) - h
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    return d


def _R():
    a, b = np.radians(30.0), np.radians(17.0)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ \
        np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])


def _sphere(r):
    return lambda p: np.linalg.norm(np.asarray(p, np.float64), axis=1) - r


def _stores():
    from orrunfx.unified import bricks as B

    box = B.BrickStore.from_distance(_box(np.array([0.15, 0.12, 0.10]), _R()), (np.full(3, -0.25), np.full(3, 0.25)),
                                     0.01)
    ball = B.BrickStore.from_distance(_sphere(0.2), (np.full(3, -0.3), np.full(3, 0.3)), 0.004, dense_top=False)
    return box, ball


def _run(dev, rp, sb, s, pts):
    from orrunfx.simkit.prims import buffer

    mod = dev.load_module_from_source("bricks_test", SRC)
    k = rp.kernel(mod, "query")
    p = buffer(dev, 0, pts.astype(np.float32))
    out = buffer(dev, 16 * len(pts))
    rec = rp.record()
    rec.dispatch(k, len(pts), struct.pack("<3Q2i", sb.info.device_address, p.device_address, out.device_address,
                                          len(pts), s))
    rec.end()
    rec.submit()
    return out.to_numpy().view(np.float32).reshape(-1, 4)[:len(pts)]


def test_brick_query_matches_cpu_store():
    from orrunfx.simkit import device
    from orrunfx.simkit.bricks import SimBricks
    from orrunfx.simkit.vkreplay import Replay

    try:
        dev = device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")
    rp = Replay(dev)
    stores = _stores()
    sb = SimBricks(dev, stores)
    rng = np.random.default_rng(3)
    for s, st in enumerate(stores):
        r = (0.25, 0.3)[s]  # the stores' build bounds (+-r), sparse ball levels absent far from the surface
        pts = rng.uniform(-r, r, (20000, 3))
        if s == 0:  # and points round the box's 12 edges (sharp-edge cells)
            h = np.array([0.15, 0.12, 0.10])
            loc = rng.uniform(-1, 1, (6000, 3)) * h
            k = rng.integers(0, 3, len(loc))
            for j in range(3):  # pin the two other axes to the box's faces
                pin = k != j
                loc[pin, j] = np.sign(loc[pin, j]) * h[j]
            loc += rng.normal(0, 0.5 * st.cell, loc.shape)
            pts = np.concatenate([pts, loc @ _R().T])
        got = _run(dev, rp, sb, s, pts)
        want = st._own_sdf(pts, 0)
        err = np.abs(got[:, 0] - want)
        assert np.isfinite(got).all()
        assert err.max() < 1e-5 * st.cell + 1e-6, (s, err.max(), pts[err.argmax()], got[err.argmax()], want[err.argmax()])
        if s == 0:
            assert len(st.levels[0].edge_cell) > 100
        # gradient: the trilinear read's slope, against central differences well inside cells
        h = 1e-3 * st.cell
        g = np.stack([(st._own_sdf(pts + h * np.eye(3)[k], 0) - st._own_sdf(pts - h * np.eye(3)[k], 0)) / (2 * h)
                      for k in range(3)], 1)
        f = ((pts - st.origin) / st.cell) % 1.0
        inner = ((f > 0.01) & (f < 0.99)).all(1) & (np.abs(want) < st.far() * 0.99)
        close = np.linalg.norm(got[inner, 1:] - g[inner], axis=1) < 2e-2
        assert inner.sum() > 5000 and close.mean() > 0.99, (s, inner.sum(), close.mean())
        if s == 1:
            assert (got[:, 0] == np.float32(st.far())).any()  # absent at every level: far
    rp.close()
