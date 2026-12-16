# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit's 3x3 SVD (shaders/svd3.slang): F = U diag(s) V^T with rotations U, V, s sorted, only s[2] negative,
on random, near-singular, inverted and repeated-value matrices."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")

SRC = r"""
import svd3;
struct P { float* f; float* out; int n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void run(uint3 t: SV_DispatchThreadID)
{
    int i = int(t.x);
    if (i >= pc.n) return;
    float3x3 F;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            F[r][c] = pc.f[9 * i + 3 * r + c];
    Svd3 d = svd3(F);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
        {
            pc.out[21 * i + 3 * r + c] = d.U[r][c];
            pc.out[21 * i + 12 + 3 * r + c] = d.V[r][c];
        }
    pc.out[21 * i + 9] = d.s.x; pc.out[21 * i + 10] = d.s.y; pc.out[21 * i + 11] = d.s.z;
}
"""


def _cases(rng) -> np.ndarray:
    out = [np.eye(3), np.diag([2.0, 2.0, 2.0]), np.diag([1.0, 1.0, 1e-6]), np.diag([1.0, -1.0, 1.0]),
           np.zeros((3, 3)), np.diag([0.5, 3.0, 1.0])]
    for _ in range(400):
        out.append(rng.standard_normal((3, 3)))
    for _ in range(200):  # near the identity, as an MPM deformation gradient mostly is
        out.append(np.eye(3) + 0.05 * rng.standard_normal((3, 3)))
    for _ in range(100):  # nearly flat
        u, _, vt = np.linalg.svd(rng.standard_normal((3, 3)))
        out.append(u @ np.diag([1.2, 0.8, 10.0 ** rng.uniform(-7, -3)]) @ vt)
    return np.asarray(out, np.float32)


def test_svd3_matches_numpy():
    from orrunfx.simkit import device
    from orrunfx.simkit.prims import buffer
    from orrunfx.simkit.vkreplay import Replay

    try:
        dev = device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")
    rp = Replay(dev)
    k = rp.kernel(dev.load_module_from_source("svd3_test", SRC), "run")
    F = _cases(np.random.default_rng(3))
    n = len(F)
    fb, ob = buffer(dev, 0, F.reshape(-1)), buffer(dev, n * 21 * 4)
    rec = rp.record()
    rec.dispatch(k, n, struct.pack("<2Qi", fb.device_address, ob.device_address, n))
    rec.end()
    rec.submit()
    o = ob.to_numpy().view(np.float32)[: n * 21].reshape(n, 21).astype(np.float64)
    U, s, V = o[:, :9].reshape(n, 3, 3), o[:, 9:12], o[:, 12:].reshape(n, 3, 3)
    eye = np.eye(3)
    for i in range(n):
        f = F[i].astype(np.float64)
        scale = max(1.0, np.abs(f).max())
        assert np.abs(U[i] @ np.diag(s[i]) @ V[i].T - f).max() < 2e-5 * scale, i
        assert np.abs(U[i].T @ U[i] - eye).max() < 2e-5 and np.abs(V[i].T @ V[i] - eye).max() < 2e-5, i
        assert np.linalg.det(U[i]) > 0 and np.linalg.det(V[i]) > 0, i
        ref = np.linalg.svd(f, compute_uv=False)
        assert np.allclose(np.abs(s[i]), ref, atol=2e-5 * scale), (i, s[i], ref)
        assert s[i][0] >= s[i][1] - 1e-6 * scale and s[i][1] >= abs(s[i][2]) - 1e-6 * scale and s[i][1] >= -1e-7, i
        assert np.sign(np.linalg.det(f)) * s[i][2] >= -1e-6 * scale, i
    rp.close()
