# SPDX-License-Identifier: GPL-3.0-or-later
"""A small check that the sims' GPU kit runs on this machine (the app's --self-test, phase 0 gate 5): the sim
device opens (hardware Vulkan, else lavapipe), a recorded command buffer runs again on every submit, and the
deterministic scatter gives the exact sums, the same bits twice."""

from __future__ import annotations

import struct
import time

import numpy as np

SRC = r"""
import scatter;
struct P { uint* ctr; float* v; int64_t* sum; int n; float scale; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void smoke(uint3 t: SV_DispatchThreadID)
{
    if (t.x == 0) InterlockedAdd(pc.ctr[0], 1u);
    int i = int(t.x);
    if (i < pc.n) atomic_add_fixed((Atomic<int64_t>*)(pc.sum + (i & 3)), pc.v[i], pc.scale);
}
"""


def run(n: int = 4096, submits: int = 3) -> dict:
    from .device import sim_device
    from .prims import buffer
    from .vkreplay import Replay

    t0 = time.perf_counter()
    dev = sim_device()
    info = dev.info
    rp = Replay(dev)
    try:
        k = rp.kernel(dev.load_module_from_source("simkit_smoke", SRC), "smoke")
        scale = float(2**20)
        v = np.random.default_rng(1).standard_normal(n).astype(np.float32)
        ctr, vb, s = buffer(dev, 0, np.zeros(4, np.uint32)), buffer(dev, 0, v), buffer(dev, 0, np.zeros(4, np.int64))
        rec = rp.record()
        rec.dispatch(k, n, struct.pack("<3Qif", ctr.device_address, vb.device_address, s.device_address, n, scale))
        rec.end()
        sums = []
        for _ in range(submits):
            rec.submit()
            sums.append(s.to_numpy().view(np.int64)[:4].copy())
        count = int(ctr.to_numpy().view(np.uint32)[0])
        one = np.zeros(4, np.int64)
        np.add.at(one, np.arange(n) & 3, np.floor(v.astype(np.float64) * scale + 0.5).astype(np.int64))
        if count != submits:
            raise RuntimeError(f"a recorded frame ran {count} times in {submits} submits")
        for j, got in enumerate(sums):
            if not np.array_equal(got, one * (j + 1)):
                raise RuntimeError(f"deterministic scatter off on submit {j + 1}: {got} vs {one * (j + 1)}")
        return {"adapter": info.adapter_name, "api": str(info.api_name), "submits": count,
                "seconds": round(time.perf_counter() - t0, 2)}
    finally:
        rp.close()
