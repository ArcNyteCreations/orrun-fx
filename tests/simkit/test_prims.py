# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit prefix sums and radix sort against numpy (stable order, GPU-side counts, resubmitted recordings)."""

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")


@pytest.fixture(scope="module")
def rp():
    from orrunfx.simkit import device
    from orrunfx.simkit.vkreplay import Replay

    try:
        r = Replay(device.sim_device())
    except RuntimeError as e:
        pytest.skip(str(e))
    yield r
    r.close()


@pytest.mark.parametrize("n", [1, 1000, 1024, 5000, 300_000])
def test_scan(rp, n):
    from orrunfx.simkit.prims import Scan, buffer

    rng = np.random.default_rng(n)
    x = rng.integers(0, 100, n).astype(np.uint32)
    src, dst = buffer(rp.device, 0, x), buffer(rp.device, 4 * n)
    s = Scan(rp, n)
    rec = rp.record()
    s.record(rec, src, dst, n)
    rec.end()
    rec.submit()
    got = dst.to_numpy().view(np.uint32)[:n]
    ref = np.concatenate([[0], np.cumsum(x, dtype=np.uint64)[:-1]]).astype(np.uint32)
    assert np.array_equal(got, ref)


@pytest.mark.parametrize("n,bits", [(7, 32), (4096, 16), (70_000, 32), (200_001, 24)])
def test_radix_sort_stable(rp, n, bits):
    from orrunfx.simkit.prims import RadixSort, buffer

    rng = np.random.default_rng(n)
    keys = rng.integers(0, 2**bits if bits < 32 else 2**32, n, dtype=np.uint64).astype(np.uint32)
    keys[: n // 3] = keys[0]  # many equal keys: order must stay stable
    vals = np.arange(n, dtype=np.uint32)
    kb, vb = buffer(rp.device, 0, keys), buffer(rp.device, 0, vals)
    srt = RadixSort(rp, n)
    rec = rp.record()
    srt.record(rec, kb, vb, n, bits=bits)
    rec.end()
    rec.submit()
    order = np.argsort(keys, kind="stable")
    assert np.array_equal(kb.to_numpy().view(np.uint32)[:n], keys[order])
    assert np.array_equal(vb.to_numpy().view(np.uint32)[:n], vals[order])


def test_radix_sort_gpu_count_and_resubmit(rp):
    from orrunfx.simkit.prims import RadixSort, buffer

    cap, live = 10_000, 6_543
    rng = np.random.default_rng(3)
    keys = rng.integers(0, 1 << 20, cap).astype(np.uint32)
    kb, vb = buffer(rp.device, 4 * cap), buffer(rp.device, 4 * cap)
    nb = buffer(rp.device, 0, np.array([live, 0, 0, 0], np.uint32))
    srt = RadixSort(rp, cap)
    rec = rp.record()
    srt.record(rec, kb, vb, cap, bits=20, n_ptr=nb)
    rec.end()
    for trial in range(2):  # the same recording sorts fresh data each submit
        k = np.roll(keys, trial)
        kb.copy_from_numpy(k)
        vb.copy_from_numpy(np.arange(cap, dtype=np.uint32))
        rec.submit()
        order = np.argsort(k[:live], kind="stable")
        assert np.array_equal(kb.to_numpy().view(np.uint32)[:live], k[:live][order])
        assert np.array_equal(vb.to_numpy().view(np.uint32)[:live], order.astype(np.uint32))
