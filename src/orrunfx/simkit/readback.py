# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a sim buffer back into numpy fast.

SlangPy's ``Buffer.to_numpy`` maps memory the CPU does not cache, which it reads at some 100 MB/s on a PC with a
graphics card. ``fetch`` copies the buffer into cached host memory on the GPU and reads that. It uses the queue the
recorded kernels run on (``vkreplay``), so it sees everything submitted before it. Any thread may read: one at a time
uses the shared memory (the app reads a sim's stats while the sim steps on another thread)."""

from __future__ import annotations

import ctypes as C
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .vkreplay import _FUNC, _U32, _U64, _VP, _Api, _CbAI, _CbBI, _FenceCI, _loader, _MemBar, _ok, _PoolCI, _st, _SubmitI

_ReqS = _st("VkMemoryRequirements", [("size", _U64), ("align", _U64), ("types", _U32)])
_BufCI = _st("VkBufferCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("size", _U64), ("usage", _U32),
                                    ("sharing", _U32), ("nfam", _U32), ("fams", _VP)])
_AllocI = _st("VkMemoryAllocateInfo", [("sType", _U32), ("pNext", _VP), ("size", _U64), ("type", _U32)])
_Copy = _st("VkBufferCopy", [("src", _U64), ("dst", _U64), ("size", _U64)])
_MemType = _st("VkMemoryType", [("flags", _U32), ("heap", _U32)])
_MemHeap = _st("VkMemoryHeap", [("size", _U64), ("flags", _U32)])
_MemProps = _st("VkPhysicalDeviceMemoryProperties", [("nt", _U32), ("types", _MemType * 32), ("nh", _U32),
                                                     ("heaps", _MemHeap * 16)])
_VISIBLE, _COHERENT, _CACHED = 2, 4, 8
_PIECE = 2 << 20  # bytes one thread copies at a time
_copiers: ThreadPoolExecutor | None = None
_ALL, _TRANSFER, _HOST = 0x10000, 0x1000, 0x4000  # pipeline stages


class _Reader:
    """Staging memory and a command buffer on one device."""

    def __init__(self, device):
        self.device = device
        a = self.a = _Api(device)
        lib, i = _loader(), C.c_int

        def gd(name, res, *args):
            return _FUNC(res, *args)(lib.vkGetDeviceProcAddr(a.dev, name))

        self.create = gd(b"vkCreateBuffer", i, _VP, C.POINTER(_BufCI), _VP, C.POINTER(_U64))
        self.destroy = gd(b"vkDestroyBuffer", None, _VP, _U64, _VP)
        self.need = gd(b"vkGetBufferMemoryRequirements", None, _VP, _U64, C.POINTER(_ReqS))
        self.alloc = gd(b"vkAllocateMemory", i, _VP, C.POINTER(_AllocI), _VP, C.POINTER(_U64))
        self.free = gd(b"vkFreeMemory", None, _VP, _U64, _VP)
        self.bind = gd(b"vkBindBufferMemory", i, _VP, _U64, _U64, _U64)
        self.map = gd(b"vkMapMemory", i, _VP, _U64, _U64, _U64, _U32, C.POINTER(_VP))
        self.copy = gd(b"vkCmdCopyBuffer", None, _VP, _U64, _U64, _U32, C.POINTER(_Copy))
        props = _MemProps()
        _FUNC(None, _VP, C.POINTER(_MemProps))(lib.vkGetInstanceProcAddr(a.instance, b"vkGetPhysicalDeviceMemoryProperties"))(
            a.phys, C.byref(props))
        self.types = [props.types[k].flags for k in range(props.nt)]
        pool, cb, fence = _U64(), _VP(), _U64()
        _ok("vkCreateCommandPool", a.CreateCommandPool(a.dev, C.byref(_PoolCI(39, None, 2, a.family)), None, C.byref(pool)))
        _ok("vkAllocateCommandBuffers", a.AllocateCommandBuffers(a.dev, C.byref(_CbAI(40, None, pool.value, 0, 1)), C.byref(cb)))
        _ok("vkCreateFence", a.CreateFence(a.dev, C.byref(_FenceCI(8, None, 0)), None, C.byref(fence)))
        self.cb, self.fence = cb, fence
        self.size, self.buf, self.mem, self.at = 0, 0, 0, 0

    @staticmethod
    def of(device) -> _Reader:
        """The device's reader, made on first use."""
        with _one:
            r = _readers.get(id(device))
            if r is None:
                r = _readers[id(device)] = _Reader(device)
            return r

    def _grow(self, size: int) -> None:
        a = self.a
        if self.buf:
            self.destroy(a.dev, self.buf, None)
            self.free(a.dev, self.mem, None)
            self.size = self.buf = self.mem = 0
        size = max(1 << 16, 1 << (size - 1).bit_length())
        buf, mem, at, req = _U64(), _U64(), _VP(), _ReqS()
        _ok("vkCreateBuffer", self.create(a.dev, C.byref(_BufCI(12, None, 0, size, 2, 0, 0, None)), None, C.byref(buf)))
        self.need(a.dev, buf.value, C.byref(req))
        fit = [k for want in (_VISIBLE | _COHERENT | _CACHED, _VISIBLE | _COHERENT) for k, f in enumerate(self.types)
               if req.types >> k & 1 and f & want == want]
        code = self.alloc(a.dev, C.byref(_AllocI(5, None, req.size, fit[0])), None, C.byref(mem))
        if code:
            self.destroy(a.dev, buf.value, None)
        _ok("vkAllocateMemory", code)
        _ok("vkBindBufferMemory", self.bind(a.dev, buf.value, mem.value, 0))
        _ok("vkMapMemory", self.map(a.dev, mem.value, 0, _U64(-1).value, 0, C.byref(at)))
        self.size, self.buf, self.mem, self.at = size, buf.value, mem.value, at.value or 0

    def fetch(self, parts: list[tuple[int, int, int]]) -> list[np.ndarray]:
        """The bytes of each (buffer handle, size, offset), in one submit."""
        a = self.a
        size = sum(n for _h, n, _o in parts)
        if size > self.size:
            self._grow(size)
        _ok("vkBeginCommandBuffer", a.BeginCommandBuffer(self.cb, C.byref(_CbBI(42, None, 1, None))))
        before, after = _MemBar(46, None, 0x10000, 0x800), _MemBar(46, None, 0x1000, 0x2000)
        a.CmdPipelineBarrier(self.cb, _ALL, _TRANSFER, 0, 1, C.byref(before), 0, None, 0, None)
        at = 0
        for handle, n, offset in parts:
            self.copy(self.cb, handle, self.buf, 1, C.byref(_Copy(offset, at, n)))
            at += n
        a.CmdPipelineBarrier(self.cb, _TRANSFER, _HOST, 0, 1, C.byref(after), 0, None, 0, None)
        _ok("vkEndCommandBuffer", a.EndCommandBuffer(self.cb))
        cbs = (_VP * 1)(self.cb)
        _ok("vkQueueSubmit", a.QueueSubmit(a.queue, 1, C.byref(_SubmitI(4, None, 0, None, None, 1, cbs, 0, None)), self.fence.value))
        _ok("vkWaitForFences", a.WaitForFences(a.dev, 1, C.byref(self.fence), 1, 2**63 - 1))
        _ok("vkResetFences", a.ResetFences(a.dev, 1, C.byref(self.fence)))
        got = np.ctypeslib.as_array(C.cast(self.at, C.POINTER(C.c_uint8)), (size,))
        out, at = [], 0
        for _h, n, _o in parts:
            out.append(_copy(got[at:at + n]))
            at += n
        return out


def _copy(a: np.ndarray) -> np.ndarray:
    """A copy, made by several threads when it is long (most of the time goes into the new memory's first use)."""
    global _copiers
    if len(a) <= _PIECE:
        return a.copy()
    if _copiers is None:  # (not core/rows.py's: its threads may themselves be waiting for the caller)
        _copiers = ThreadPoolExecutor(min(6, os.cpu_count() or 1), thread_name_prefix="read-back")
    out = np.empty_like(a)

    def job(lo: int) -> None:
        out[lo:lo + _PIECE] = a[lo:lo + _PIECE]

    list(_copiers.map(job, range(0, len(a), _PIECE)))
    return out


_readers: dict[int, _Reader] = {}  # by device (each holds its device, so an id is not reused)
_one = threading.RLock()  # a reader has one staging buffer, one command buffer and one fence


def fetch(device, buf, nbytes: int | None = None, offset: int = 0) -> np.ndarray:
    """``nbytes`` bytes of ``buf`` from ``offset`` on (all of it by default), as a uint8 array of their own."""
    n = int(buf.size) - offset if nbytes is None else int(nbytes)
    return fetch_all(device, [(buf, n, offset)])[0] if n > 0 else np.zeros(0, np.uint8)


def fetch_all(device, parts: list) -> list[np.ndarray]:
    """``fetch`` for several (buffer, bytes, offset) at once, with one wait for the GPU. None may be empty."""
    want = [(int(b.native_handle.value), int(n), int(o)) for b, n, o in parts]
    with _one:
        return _Reader.of(device).fetch(want)
