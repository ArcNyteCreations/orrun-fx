# SPDX-License-Identifier: GPL-3.0-or-later
"""Chunks (core/chunks.py) and their compiled kernels (chunk_bounds, morton_order)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import warp as wp

from orrunfx.core import chunks as K
from orrunfx.core import native
from orrunfx_testing import check_speed

wp.config.quiet = True
NATIVE = [False, True] if native.available() else [False]


def cloud(n=200_000, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 3)).astype(np.float32)


@pytest.mark.parametrize("use_native", NATIVE)
def test_chunk_bounds_match_plain_maths(use_native):
    p = cloud(10_000)
    lo, hi = native.chunk_bounds(p, 4096, use_native=use_native)
    assert lo.shape == (3, 3)
    for c in range(3):
        np.testing.assert_array_equal(lo[c], p[c * 4096:(c + 1) * 4096].min(axis=0))
        np.testing.assert_array_equal(hi[c], p[c * 4096:(c + 1) * 4096].max(axis=0))


@pytest.mark.skipif(not native.available(), reason="compiled core not installed")
def test_kernels_give_the_same_bits_as_their_twins():
    p = cloud()
    p[7, 1] = np.nan  # a NaN makes that chunk's bounds NaN on that axis, both ways
    for a, b in zip(native.chunk_bounds(p, 65536, True), native.chunk_bounds(p, 65536, False), strict=True):
        assert np.array_equal(a, b, equal_nan=True)
    assert np.isnan(native.chunk_bounds(p, 65536, True)[0][0, 1])
    assert np.array_equal(native.morton_order(p, use_native=True), native.morton_order(p, use_native=False))
    box = ([-1, -1, -1], [1, 1, 1])  # points outside the box clamp to its faces
    assert np.array_equal(native.morton_order(p, *box, use_native=True), native.morton_order(p, *box, use_native=False))
    assert len(native.chunk_bounds(np.zeros((0, 3), np.float32), 8, True)[0]) == 0


@pytest.mark.parametrize("use_native", NATIVE)
def test_morton_order_makes_chunks_compact(use_native):
    p = np.random.default_rng(3).random((4096 * 64, 3), dtype=np.float32)  # a cube, cut into 64 chunks
    order = native.morton_order(p, use_native=use_native)
    assert sorted(order.tolist()) == list(range(len(p)))
    before = np.prod(np.subtract(*native.chunk_bounds(p, 4096)[::-1]), axis=1)
    after = np.prod(np.subtract(*native.chunk_bounds(p[order], 4096)[::-1]), axis=1)
    assert before.mean() > 0.9 and after.mean() < 0.05  # each sorted chunk is a small block of the cube


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        native.chunk_bounds(np.zeros((4, 2), np.float32), 2)
    with pytest.raises(ValueError):
        native.chunk_bounds(np.zeros((4, 3), np.float32), 0)
    with pytest.raises(ValueError):
        K.ChunkTable(10, chunk=0)


DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_device_bounds_match_the_host_kernel(device):
    p = cloud(150_000)
    t = K.ChunkTable(len(p), device=device)
    assert t.k == 3
    t.update_bounds(wp.array(p, dtype=wp.vec3, device=device))
    lo, hi = t.bounds()
    ref = native.chunk_bounds(p, K.CHUNK)
    np.testing.assert_array_equal(lo, ref[0])
    np.testing.assert_array_equal(hi, ref[1])
    t2 = K.ChunkTable(len(p), device=device)
    t2.update_bounds(p)
    np.testing.assert_array_equal(t2.bounds()[0], ref[0])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU and the CPU")
def test_points_on_another_device_are_refused_not_crashed():
    """Warp's default device is the GPU when there is one: a CPU table must refuse GPU points (a CPU
    kernel reading GPU memory is an access violation that kills the process)."""
    t = K.ChunkTable(10, device="cpu")
    with pytest.raises(ValueError, match="cuda"):
        t.update_bounds(wp.zeros(10, dtype=wp.vec3, device="cuda:0"))


def test_state_awake_list_and_versions():
    t = K.ChunkTable(5 * K.CHUNK)
    assert t.awake_ids().tolist() == [0, 1, 2, 3, 4]
    t.set_state([1, 3], K.ASLEEP)
    assert t.awake_ids().tolist() == [0, 2, 4] and t.awake_ids().dtype == np.int32
    t.mark_dirty([3, 3])
    assert t.awake_ids().tolist() == [0, 2, 3, 4] and t.version.tolist() == [0, 0, 0, 1, 0]
    assert t.chunk_of([0, K.CHUNK, 3 * K.CHUNK + 5]).tolist() == [0, 1, 3]


def _look_down_x(fov=1.0, near=0.1, far=100.0):
    """View-projection of a camera at the origin looking along +x (z up)."""
    f = 1.0 / np.tan(fov / 2)
    proj = np.array([[f, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])
    view = np.array([[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)  # x forward
    return proj @ view


def test_views_mark_chunks_in_view_influencing_or_dormant():
    lo = [(10, -1, -1), (-11, -1, -1), (10, 9.5, -1), (200, -1, -1)]
    hi = [(12, 1, 1), (-9, 1, 1), (12, 11.5, 1), (202, 1, 1)]
    t = K.ChunkTable.from_bounds(lo, hi)
    rel = t.set_views([_look_down_x()], margin=3.0)
    # ahead: in view; behind: dormant; just off to the side: influencing; past the far plane: dormant
    assert rel.tolist() == [K.IN_VIEW, K.DORMANT, K.INFLUENCING, K.DORMANT]
    behind = np.diag([-1.0, -1.0, 1.0, 1.0])  # a second camera turned round
    assert t.set_views([_look_down_x(), _look_down_x() @ behind], margin=3.0).tolist()[:2] == [K.IN_VIEW, K.IN_VIEW]


def test_chunked_array_spills_past_its_budget_and_reads_back(tmp_path):
    a = cloud(10 * 1000)
    budget = K.MemoryBudget(limit=3 * 1000 * 12)  # three chunks of 1000 rows
    c = K.ChunkedArray.from_array(a, chunk=1000, budget=budget, spill_dir=tmp_path)
    assert len(c.resident()) <= 3 and budget.used <= budget.limit
    np.testing.assert_array_equal(c.to_array(), a)  # every chunk comes back from disk unchanged
    c.pin([0, 1])
    c[5] = np.ones((1000, 3))
    _ = c[9]
    assert {0, 1} <= set(c.resident()) or len(c.resident()) <= 3
    np.testing.assert_array_equal(c[5], 1.0)
    c.close()
    assert not list(tmp_path.iterdir())  # the spill file goes with the array


def test_full_disk_keeps_chunks_in_ram(tmp_path, monkeypatch):
    budget = K.MemoryBudget(limit=1000 * 12)
    c = K.ChunkedArray(5000, (3,), chunk=1000, budget=budget, spill_dir=tmp_path)
    c[0] = np.zeros((1000, 3))

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(c, "_spill", lambda: type("F", (), {"seek": lambda s, n: None, "write": full,
                                                                "flush": lambda s: None})())
    for k in range(1, 5):
        c[k] = np.full((1000, 3), k)
    assert c.warning and "No space" in c.warning
    for k in range(1, 5):
        np.testing.assert_array_equal(c[k], k)  # nothing lost


def test_plan_memory_says_when_a_job_cannot_fit(tmp_path):
    ok = K.plan_memory(1 << 20, spill_dir=tmp_path)
    assert ok["fits"] and ok["ram"] and ok["vram"] is None
    too_big = K.plan_memory(1 << 62, spill_dir=tmp_path)
    assert not too_big["fits"] and "free disk" in too_big["reason"]


def test_phase2_gate_chunk_kernels_beat_numpy():
    if not native.available():
        pytest.skip("compiled core not installed")
    p = cloud(2_000_000)
    for name, call in (("chunk_bounds", lambda u: native.chunk_bounds(p, K.CHUNK, use_native=u)),
                       ("morton_order", lambda u: native.morton_order(p, use_native=u))):
        best = {}
        for u in (True, False):
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                call(u)
                ts.append(time.perf_counter() - t)
            best[u] = min(ts)
        check_speed(best[False] / best[True] >= 1.5,
                    f"{name}: compiled {best[True] * 1e3:.1f} ms vs numpy {best[False] * 1e3:.1f} ms (gate 1.5x)")
