# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit.vkreplay: a recorded frame runs again on every submit, matches its Warp twin, and is bit-repeatable.
Runs on lavapipe in CPU CI (renderer-tests installs it) and on any hardware Vulkan adapter."""

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")


@pytest.fixture(scope="module")
def dev():
    from orrunfx.simkit import device

    try:
        return device.sim_device()
    except RuntimeError as e:
        pytest.skip(str(e))


SRC = r"""
struct P { uint* ctr; float* x; int n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void step(uint3 t: SV_DispatchThreadID)
{
    if (t.x == 0) InterlockedAdd(pc.ctr[0], 1u);
    if (int(t.x) < pc.n) pc.x[t.x] = pc.x[(t.x + 1) % uint(pc.n)] + 1.0;
}
"""


def test_resubmit_runs_the_recording_again(dev):
    import struct

    from orrunfx.simkit.vkreplay import Replay

    use = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    ctr = dev.create_buffer(size=4, usage=use, data=np.zeros(1, np.uint32))
    x = dev.create_buffer(size=4 * 256, usage=use, data=np.zeros(256, np.float32))
    rp = Replay(dev)
    k = rp.kernel(dev.load_module_from_source("vkreplay_test", SRC), "step")
    assert k.pc_size == 20 and k.group == (64, 1, 1)
    rec = rp.record()
    for _ in range(50):  # each dispatch reads its neighbour's last value: needs the barrier between dispatches
        rec.dispatch(k, 256, struct.pack("<QQi", ctr.device_address, x.device_address, 256))
    rec.end()
    for _ in range(3):
        rec.submit()
    assert int(ctr.to_numpy().view(np.uint32)[0]) == 150  # SlangPy's own command buffers would give 50
    assert np.all(x.to_numpy().view(np.float32) >= 150.0)
    assert rec.gpu_ms() >= 0.0
    rp.close()


def test_vbd_shaped_frame_matches_warp_and_repeats(dev):
    wp = pytest.importorskip("warp")
    from orrunfx.simkit.vbd_shape import Workload, frame_schedule, warp_kernels
    from orrunfx.simkit.device import SHADERS
    from orrunfx.simkit.vkreplay import Replay

    wl = Workload(1)
    sched = frame_schedule(wl, "tunic")[:600]  # a substep and a bit: every kernel kind, all colours
    b = wl.slang_buffers(dev)
    mod = dev.load_module(str(SHADERS / "vbd_shape.slang"))
    rp = Replay(dev)
    ks = {"solve": rp.kernel(mod, "solve"), "pass": rp.kernel(mod, "pass_"), "tiny": rp.kernel(mod, "tiny")}
    assert ks["solve"].pc_size == 80
    rec = rp.record()
    for kind, n, off in sched:
        rec.dispatch(ks[kind], n, wl.push(b, n, off))
    rec.end()
    runs = []
    for _ in range(2):
        wl.reset_slang(b)
        rec.submit()
        runs.append(wl.read_slang(b))
    rp.close()
    assert np.array_equal(runs[0], runs[1])  # same recording, same bits

    wp.init()
    a = wl.warp_arrays("cpu")
    kern = warp_kernels()
    for kind, n, off in sched:
        wp.launch(kern[kind], dim=max(n, 1), inputs=wl.warp_inputs(a, n, off), device="cpu")
    ref = wl.read_warp(a)
    moved = np.abs(ref - wl.pos0).max()
    assert moved > 1e-5  # the frame did something
    assert np.abs(runs[0] - ref).max() <= 1e-4 * max(1.0, moved) + 1e-6


WIDE = r"""
import grid;
struct W { uint* out; uint n; };
[[vk::push_constant]] ConstantBuffer<W> pw;
[shader("compute")][numthreads(64, 1, 1)]
void wide(uint3 g: SV_GroupID, uint3 l: SV_GroupThreadID)
{
    uint i = thread_flat(g, l, 64);
    if (i < pw.n) pw.out[i] = i + 1u;
}
"""


def test_a_dispatch_past_65535_groups_reaches_every_thread(dev):
    """Vulkan guarantees only 65535 groups along x: Recording.dispatch lays more out in rows (grid.slang)."""
    import struct

    from orrunfx.simkit.vkreplay import MAX_GROUPS_X, Replay

    n = MAX_GROUPS_X * 64 + 777  # one row and a bit: the last row's spare groups must write nothing
    use = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    out = dev.create_buffer(size=4 * (n + 64), usage=use, data=np.zeros(n + 64, np.uint32))
    rp = Replay(dev)
    k = rp.kernel(dev.load_module_from_source("vkreplay_wide", WIDE), "wide")
    rec = rp.record()
    rec.dispatch(k, n, struct.pack("<QI", out.device_address, n))
    rec.end()
    rec.submit()
    got = out.to_numpy().view(np.uint32)
    rp.close()
    assert np.array_equal(got[:n], np.arange(1, n + 1, dtype=np.uint32))
    assert not got[n:].any()


def test_read_back_gives_the_same_bytes_as_slangpy(dev):
    """Longer than its own memory (piece by piece), an odd length, and again through the same one."""
    from orrunfx.simkit.prims import buffer
    from orrunfx.simkit.vkreplay import ReadBack

    data = np.random.default_rng(3).integers(0, 256, 1_000_003, np.uint8)
    buf = buffer(dev, 0, data)
    back = ReadBack(dev, size=1 << 18)
    try:
        for n in (len(data), 5, 1 << 18):
            assert np.array_equal(back.read(buf, n), data[:n])
        assert np.array_equal(back.read(buf, len(data)), buf.to_numpy().view(np.uint8)[:len(data)])
    finally:
        back.close()


def test_solvers_built_again_share_the_sim_devices_pipelines():
    """Each edit builds the scene's solvers again. They compiled their kernels again too: up to a minute a scene without
    a graphics card, and the UI monkey took over 40 minutes on GitHub's Windows machines (2026-12-26)."""
    from orrunfx.simkit import vkreplay
    from orrunfx.simkit.device import SHADERS, sim_device

    dev = sim_device()

    def build():
        rp = vkreplay.Replay(dev)
        mod = dev.load_module(str(SHADERS / "scan.slang"))
        k = {e: rp.kernel(mod, e) for e in ("scan_tiles", "scan_add")}
        return rp, k

    rp, first = build()
    rp.close()
    n = len(vkreplay._PIPELINES)
    rp, again = build()
    assert len(vkreplay._PIPELINES) == n
    assert all(again[e].pipeline is first[e].pipeline for e in first)
    assert again["scan_tiles"].handle != again["scan_add"].handle
    rp.close()
