# SPDX-License-Identifier: GPL-3.0-or-later
"""Small data to and from the GPU inside the submit that uses it.

SlangPy's ``copy_from_numpy`` and ``to_numpy`` each send work of their own to the card and wait for it. On Windows that
round trip costs milliseconds and lets the card idle between a sim's short submits. A ``Mailbox`` is two pieces of
host memory the CPU keeps mapped: a recording copies what it needs out of one at its start and leaves its answers in the
other at its end (``vkreplay.Recording.cb``)."""

from __future__ import annotations

import ctypes as C
import sys

import numpy as np

from .readback import _ALL, _CACHED, _COHERENT, _HOST, _TRANSFER, _VISIBLE, _AllocI, _BufCI, _Copy, _Reader, _ReqS
from .vkreplay import _U64, _VP, _MemBar, _ok

_READ, _WRITE = 0x8000, 0x10000  # VK_ACCESS_MEMORY_READ, MEMORY_WRITE


class _Memory:
    """Host memory with a Vulkan buffer on it, mapped for its whole life."""

    def __init__(self, box: _Reader, size: int, usage: int, cached: bool):
        a = box.a
        self.box, self.size = box, max(1 << 16, 1 << (size - 1).bit_length())
        buf, mem, at, req = _U64(), _U64(), _VP(), _ReqS()
        _ok("vkCreateBuffer", box.create(a.dev, C.byref(_BufCI(12, None, 0, self.size, usage, 0, 0, None)), None, C.byref(buf)))
        box.need(a.dev, buf.value, C.byref(req))
        base = _VISIBLE | _COHERENT
        fit = [k for want in ((base | _CACHED, base) if cached else (base,)) for k, f in enumerate(box.types)
               if req.types >> k & 1 and f & want == want]
        code = box.alloc(a.dev, C.byref(_AllocI(5, None, req.size, fit[0])), None, C.byref(mem))
        if code:
            box.destroy(a.dev, buf.value, None)
        _ok("vkAllocateMemory", code)
        _ok("vkBindBufferMemory", box.bind(a.dev, buf.value, mem.value, 0))
        _ok("vkMapMemory", box.map(a.dev, mem.value, 0, _U64(-1).value, 0, C.byref(at)))
        self.buf, self.mem = buf.value, mem.value
        self.bytes = np.ctypeslib.as_array(C.cast(at.value or 0, C.POINTER(C.c_uint8)), (self.size,))

    def free(self) -> None:
        dev = self.box.a.dev
        self.bytes = np.zeros(0, np.uint8)
        self.box.destroy(dev, self.buf, None)
        self.box.free(dev, self.mem, None)


class Mailbox:
    """One sim's mapped memory. Its recordings must finish before the next one is written (they are waited for)."""

    def __init__(self, device):
        self.box = _Reader.of(device)
        self.up: _Memory | None = None
        self.down: _Memory | None = None

    def __del__(self):
        """As ``Replay``: a sim thrown away without ``close`` gives its memory back (at exit the driver does)."""
        if getattr(self, "up", None) is not None or getattr(self, "down", None) is not None:
            if not sys.is_finalizing():
                self.close()

    def close(self) -> None:
        for m in (self.up, self.down):
            if m is not None:
                m.free()
        self.up = self.down = None

    def send(self, rec, parts: list[tuple[int, int, np.ndarray]]) -> None:
        """Record at the start of ``rec``: copy each (buffer handle, offset, bytes) into place."""
        total = sum((len(x) + 15) & ~15 for _, _, x in parts)
        if self.up is None or self.up.size < total:
            if self.up is not None:
                self.up.free()
            self.up = None
            self.up = _Memory(self.box, total, 1, False)
        at = 0
        for handle, offset, x in parts:
            self.up.bytes[at:at + len(x)] = x
            self.box.copy(rec.cb, self.up.buf, handle, 1, C.byref(_Copy(at, offset, len(x))))
            at += (len(x) + 15) & ~15
        self._barrier(rec, _TRANSFER, _ALL, _WRITE, _READ | _WRITE)

    def collect(self, rec, parts: list[tuple[int, int, int]]) -> None:
        """Record at the end of ``rec``: leave (buffer handle, offset, size) bytes here, for ``read``."""
        total = sum((n + 15) & ~15 for _, _, n in parts)
        if self.down is None or self.down.size < total:
            if self.down is not None:
                self.down.free()
            self.down = None
            self.down = _Memory(self.box, total, 2, True)
        self._barrier(rec, _ALL, _TRANSFER, _WRITE, _READ)
        at = 0
        for handle, offset, n in parts:
            self.box.copy(rec.cb, handle, self.down.buf, 1, C.byref(_Copy(offset, at, n)))
            at += (n + 15) & ~15
        self._barrier(rec, _TRANSFER, _HOST, 0x1000, 0x2000)

    def read(self, sizes: list[int]) -> list[np.ndarray]:
        """What the last ``collect`` left, once its recording has finished."""
        assert self.down is not None
        out, at = [], 0
        for n in sizes:
            out.append(self.down.bytes[at:at + n].copy())
            at += (n + 15) & ~15
        return out

    def _barrier(self, rec, before: int, after: int, src: int, dst: int) -> None:
        b = _MemBar(46, None, src, dst)
        self.box.a.CmdPipelineBarrier(rec.cb, before, after, 0, 1, C.byref(b), 0, None, 0, None)
