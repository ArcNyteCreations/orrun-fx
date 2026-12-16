# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit rand.slang / noise.slang against Warp's own wp.rand_init / randf / noise / curlnoise (the forms the
sims use: gas/sources, gas/combustion, destruction/debris)."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")
wp = pytest.importorskip("warp")

N = 4096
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
    rng = np.random.default_rng(1)
    pts = (rng.normal(0, 4.0, (N, 4))).astype(np.float32)
    pts[:16] = np.floor(pts[:16])  # lattice points: d = 0 exactly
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

    @wp.kernel
    def ref(pts: wp.array(dtype=wp.vec4), u: wp.array2d(dtype=wp.uint32), f: wp.array2d(dtype=float),
            nz: wp.array(dtype=float), curl: wp.array(dtype=wp.vec3), seed: int):
        i = wp.tid()
        st = wp.rand_init(seed, i)
        u[i, 0] = st
        st2 = wp.rand_init(seed, i)
        u[i, 1] = wp.randu(st2)
        f[i, 0] = wp.randf(st2)
        f[i, 1] = wp.randf(st2, 0.25, 1.0)
        s0 = wp.rand_init(seed)
        nz[i] = wp.noise(s0, pts[i])
        curl[i] = wp.curlnoise(s0, pts[i], wp.uint32(2), 2.0, 0.5)

    wp.init()
    out = {}
    for d in ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else []):
        a = [wp.array(pts, dtype=wp.vec4, device=d), wp.zeros((N, 2), dtype=wp.uint32, device=d),
             wp.zeros((N, 2), dtype=float, device=d), wp.zeros(N, dtype=float, device=d),
             wp.zeros(N, dtype=wp.vec3, device=d)]
        wp.launch(ref, dim=N, inputs=a + [1234], device=d)
        out[d] = {"u": a[1].numpy(), "f": a[2].numpy(), "noise": a[3].numpy(), "curl": a[4].numpy()}
    return s, out, dev.info.adapter_name


def _ulp(a, b):
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return np.abs(ia - ib)


def test_rand_bit_exact(results):
    s, ref, _ = results
    for d, r in ref.items():
        assert np.array_equal(s["u"], r["u"]), d
        assert np.array_equal(s["f"], r["f"]), d


def test_noise_and_curlnoise_close(results):
    s, ref, adapter = results
    for d, r in ref.items():
        n_ulp = _ulp(s["noise"], r["noise"])
        scale = np.abs(r["curl"]).max()
        c_err = np.abs(s["curl"] - r["curl"]).max() / scale
        print(f"{adapter} vs warp {d}: noise max {n_ulp.max()} ulp (abs {np.abs(s['noise'] - r['noise']).max():.2e}),"
              f" curl rel {c_err:.2e}")
        assert np.abs(s["noise"] - r["noise"]).max() <= 1e-5
        assert c_err <= 1e-5
