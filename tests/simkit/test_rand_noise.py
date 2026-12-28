# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit rand.slang / noise.slang against kept values (tests/data/simkit/rand_noise.npz), from NVIDIA Warp 1.20.1, whose
random numbers and noise these are: a shot must draw the same smoke and sparks from one version to the next."""

import struct
from pathlib import Path

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

KEPT = np.load(Path(__file__).parents[1] / "data" / "simkit" / "rand_noise.npz")
N = len(KEPT["pts"])
SRC = r"""
import rand;
import noise;
struct P { uint* u; float* f; float* nz; float* curl; float4* pts; int n; int seed; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void sample(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    uint s = rand_init(pc.seed, i);
    pc.u[2 * i] = s;
    pc.u[2 * i + 1] = randu(s);
    pc.f[2 * i] = randf(s);
    pc.f[2 * i + 1] = randf(s, 0.25, 1.0);
    uint s0 = rand_init(pc.seed);
    float4 p = pc.pts[i];
    pc.nz[i] = noise(s0, p);
    float3 c = curlnoise(s0, p, 2u, 2.0, 0.5);
    pc.curl[3 * i] = c.x; pc.curl[3 * i + 1] = c.y; pc.curl[3 * i + 2] = c.z;
}
"""


@pytest.fixture(scope="module")
def results():
    from orrunfx.simkit import device
    from orrunfx.simkit.vkreplay import Replay

    try:
        dev = device.sim_device()
    except RuntimeError as e:
        pytest.skip(str(e))
    pts = KEPT["pts"]  # the first 16 are lattice points: d = 0 exactly
    use = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    bu = dev.create_buffer(size=8 * N, usage=use)
    bf = dev.create_buffer(size=8 * N, usage=use)
    bn = dev.create_buffer(size=4 * N, usage=use)
    bc = dev.create_buffer(size=12 * N, usage=use)
    bp = dev.create_buffer(size=16 * N, usage=use, data=pts)
    rp = Replay(dev)
    k = rp.kernel(dev.load_module_from_source("simkit_rand_test", SRC), "sample")
    rec = rp.record()
    rec.dispatch(k, N, struct.pack("<5Q2i", bu.device_address, bf.device_address, bn.device_address,
                                   bc.device_address, bp.device_address, N, 1234))
    rec.end()
    rec.submit()
    s = {"u": bu.to_numpy().view(np.uint32).reshape(N, 2), "f": bf.to_numpy().view(np.float32).reshape(N, 2),
         "noise": bn.to_numpy().view(np.float32), "curl": bc.to_numpy().view(np.float32).reshape(N, 3)}
    rp.close()

    return s


def test_rand_bit_exact(results):
    assert np.array_equal(results["u"], KEPT["u"])
    assert np.array_equal(results["f"], KEPT["f"])


def test_noise_and_curlnoise_close(results):
    assert np.abs(results["noise"] - KEPT["noise"]).max() <= 1e-5
    assert np.abs(results["curl"] - KEPT["curl"]).max() / np.abs(KEPT["curl"]).max() <= 1e-5
