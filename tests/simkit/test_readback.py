# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading sim buffers back from two threads at once: a sim steps on one while the app reads its stats on another."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("slangpy")

TWO_THREADS = """
import threading
import numpy as np
import slangpy as spy
from orrunfx.simkit import device, readback

try:
    dev = device.sim_device()
except RuntimeError as e:
    print("skip", e)
    raise SystemExit
use = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
want = [np.arange(n, dtype=np.uint32) + k for k, n in enumerate((50, 20_000, 90_000, 400_000))]
bufs = [dev.create_buffer(size=w.nbytes, usage=use, data=w) for w in want]
wrong, start = [], threading.Barrier(2)

def read(order):
    start.wait()
    for i in order:
        if i == 0 and readback._readers:
            readback._readers[id(dev)].size = 0  # the next read makes its memory anew, as a longer one does
        try:
            ok = np.array_equal(readback.fetch(dev, bufs[i]).view(np.uint32), want[i])
        except Exception as e:
            ok = print(repr(e), flush=True)
        if not ok:
            wrong.append(i)

threads = [threading.Thread(target=read, args=(o * 40,)) for o in ((0, 1, 2, 3), (3, 0, 2, 1))]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("wrong", len(wrong), flush=True)
"""


def test_two_threads_read_at_once():
    """In a process of its own: without the lock both use the same memory, and it goes away under one of them."""
    r = subprocess.run([sys.executable, "-c", TWO_THREADS], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    if r.stdout.startswith("skip"):
        pytest.skip(r.stdout)
    # (the last line: an NVIDIA driver's own warnings come before it)
    assert r.returncode == 0 and r.stdout.split()[-2:] == ["wrong", "0"], (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
