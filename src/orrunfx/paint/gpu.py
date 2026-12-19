# SPDX-License-Identifier: GPL-3.0-or-later
"""The paint kernels (shaders/paint.slang) on the sims' Vulkan device: a hardware GPU, else Mesa lavapipe (CI)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

SHADER = Path(__file__).resolve().parent / "shaders" / "paint.slang"
ENTRIES = ("ps_surface", "ps_bakes", "ps_stack", "ps_dabs", "ps_project")

_GPU = None


class PaintGpu:
    """Kernels and buffers on one device; ``run(entry, n, fields)`` dispatches once and waits."""

    def __init__(self):
        from ..simkit import device
        from ..simkit.vkreplay import Replay

        self.dev = device.sim_device()
        self.rp = Replay(self.dev)
        mod = self.dev.load_module(str(SHADER))
        self.k = {e: self.rp.kernel(mod, e) for e in ENTRIES}

    def buffer(self, data=None, nbytes: int = 0):
        from ..simkit.prims import buffer

        if data is not None:
            return buffer(self.dev, 0, np.ascontiguousarray(data))
        return buffer(self.dev, nbytes)

    def run(self, entry: str, n: int, bricks=None, bufs=(), ints=()) -> None:
        """Dispatch ``entry`` over ``n`` threads with paint.slang's push struct: the brick arrays (a SimBricks'
        ``info`` buffer), up to five buffers (b0..b4) and up to three ints (i0..i2)."""
        null = self._null()
        bufs = list(bufs) + [null] * (5 - len(bufs))
        ints = [int(x) for x in ints] + [0] * (3 - len(ints))
        fields = [bricks or null, *bufs, int(n), *ints]
        from ..unified.meshquery import one_off

        fmt, vals = "<", []
        for f in fields:
            if hasattr(f, "device_address"):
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
        one_off(self.rp, lambda rec: rec.dispatch(k, n, pk))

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
