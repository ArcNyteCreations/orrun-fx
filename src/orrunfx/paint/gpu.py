# SPDX-License-Identifier: GPL-3.0-or-later
"""The paint kernels (shaders/paint.slang) on the sims' Vulkan device: a hardware GPU, else Mesa lavapipe (CI)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

SHADER = Path(__file__).resolve().parent / "shaders" / "paint.slang"
ENTRIES = ("ps_surface", "ps_bakes", "ps_stack", "ps_dabs", "ps_project")

_GPU = None


KEEP_BYTES = 1 << 28  # buffers made between two ``settle``s


class PaintGpu:
    """Kernels and buffers on one device; ``run(entry, n, fields)`` dispatches once and waits."""

    def __init__(self):
        from ..simkit import device
        from ..simkit.vkreplay import Replay

        self.dev = device.sim_device()
        self.rp = Replay(self.dev)
        self._made = 0  # bytes of buffers made since ``settle``
        mod = self.dev.load_module(str(SHADER))
        self.k = {e: self.rp.kernel(mod, e) for e in ENTRIES}

    def buffer(self, data=None, nbytes: int = 0):
        from ..simkit.prims import buffer

        if data is not None:
            data = np.ascontiguousarray(data)
        self.settle(KEEP_BYTES)
        self._made += nbytes if data is None else data.nbytes
        return buffer(self.dev, nbytes) if data is None else buffer(self.dev, 0, data)

    def settle(self, most: int = 0) -> None:
        """Give the memory of buffers nothing uses any more back now, when more than ``most`` bytes were made since the
        last time. SlangPy keeps them until some later GPU step and then frees them all with Python's lock held: gigabytes
        of a whole cook stopped the window for 0.6 s in the middle of a brush stroke."""
        if self._made > most:
            self.dev.wait()
            self._made = 0

    def run(self, entry: str, n: int, bricks=None, bufs=(), ints=()) -> None:
        """Dispatch ``entry`` over ``n`` threads with paint.slang's push struct: the brick arrays (a SimBricks'
        ``info`` buffer), up to five buffers (b0..b4) and up to three ints (i0..i2)."""
        k, pk = self._push(entry, n, bricks, bufs, ints)
        from ..unified.meshquery import one_off

        one_off(self.rp, lambda rec: rec.dispatch(k, n, pk))

    def run_all(self, entry: str, n: int, calls: list) -> None:
        """``run`` for every (bufs, ints) of ``calls`` in one submit; none may read what another writes. A buffer can
        be (buffer, first byte)."""
        from ..unified.meshquery import one_off

        ready = [self._push(entry, n, None, bufs, ints) for bufs, ints in calls]
        one_off(self.rp, lambda rec: [rec.dispatch(k, n, pk, barrier=False) for k, pk in ready])

    def _push(self, entry: str, n: int, bricks, bufs, ints):
        null = self._null()
        bufs = list(bufs) + [null] * (5 - len(bufs))
        ints = [int(x) for x in ints] + [0] * (3 - len(ints))
        fields = [bricks or null, *bufs, int(n), *ints]
        fmt, vals = "<", []
        for f in fields:
            if isinstance(f, tuple):
                fmt += "Q"
                vals.append(f[0].device_address + int(f[1]))
            elif hasattr(f, "device_address"):
                fmt += "Q"
                vals.append(f.device_address)
            elif isinstance(f, float):
                fmt += "f"
                vals.append(f)
            else:
                fmt += "i"
                vals.append(int(f))
        pk = struct.pack(fmt, *vals)
        k = self.k[entry]
        if len(pk) < k.pc_size:
            pk += bytes(k.pc_size - len(pk))
        return k, pk

    def _null(self):
        if getattr(self, "_null_buf", None) is None:
            self._null_buf = self.buffer(nbytes=16)
        return self._null_buf

    @staticmethod
    def read(buf, dtype, shape) -> np.ndarray:
        n = int(np.prod(shape))
        return buf.to_numpy().view(dtype)[:n].reshape(shape).copy()


def gpu() -> PaintGpu:
    """This process's paint kernels, made once."""
    global _GPU
    if _GPU is None:
        _GPU = PaintGpu()
    return _GPU
