# SPDX-License-Identifier: GPL-3.0-or-later
"""Record a frame of compute dispatches once, submit it again every frame.

Why this exists: a cloth frame is 21k-112k small dispatches (VBD: substeps x iterations x colours x passes).
SlangPy records a command buffer per frame at 9-18 us of CPU per dispatch, so 0.2-2 s of CPU a frame, and its
Vulkan layer (slang-rhi) begins every command buffer with ONE_TIME_SUBMIT, so a recorded buffer cannot be
submitted twice (measured: the second submit runs nothing). This module records a plain Vulkan command buffer
on SlangPy's own VkDevice, through the Vulkan loader with ctypes, and submits it as often as needed: the CPU
cost of a frame is one vkQueueSubmit.

What a recorded kernel may use, so nothing in the buffer has to change between submits:
- Slang compute entry points whose parameters are ONE push-constant struct
  (``[[vk::push_constant]] ConstantBuffer<P> pc;``) holding buffer device addresses (``float*``) and constants.
  No descriptor sets: buffers are reached through ``Buffer.device_address``, which never moves.
- Anything that changes per substep (time, substep index, collider poses) lives in a buffer the GPU reads or
  advances itself; counts known only on the GPU (contacts) go through ``dispatch_indirect``.

The pipelines are SlangPy's own (``Device.create_compute_pipeline``), so compiling, the shader cache and the
shipped pipeline cache stay SlangPy's. slang-rhi builds their layouts with one push-constant range
(VK_SHADER_STAGE_ALL, offset 0, the struct's size); our layout has the same range, which the Vulkan spec makes
compatible for vkCmdPushConstants. Submissions go to SlangPy's queue (same family rule as slang-rhi: the first
family with graphics + compute, queue 0) from the thread that drives the device; every recorded buffer starts
and ends with a full memory barrier, so it orders with SlangPy's own work like any other submit.
"""

from __future__ import annotations

import ctypes as C
import sys
from dataclasses import dataclass

import numpy as np

from . import awake

_VP = C.c_void_p
_U32 = C.c_uint32
_U64 = C.c_uint64
MAX_GROUPS_X = 65535  # maxComputeWorkGroupCount[0] every Vulkan device has (the spec's minimum)
_STAGE_ALL = 0x7FFFFFFF  # VK_SHADER_STAGE_ALL, what slang-rhi gives its push-constant range
_BIND_COMPUTE = 1  # VK_PIPELINE_BIND_POINT_COMPUTE
_ALL_COMMANDS = 0x00010000  # VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
_TOP, _BOTTOM = 0x1, 0x2000
_MEM_RW = 0x8000 | 0x10000  # VK_ACCESS_MEMORY_READ | MEMORY_WRITE
_SHADER_RW = 0x20 | 0x40
_INDIRECT = 0x1
_COMPUTE = 0x00000800  # VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
_DRAW_INDIRECT = 0x00000002
_SIMULTANEOUS = 0x4  # VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
_DEVICE_LOST = -4


def _st(name, fields):
    return type(name, (C.Structure,), {"_fields_": fields})


_PoolCI = _st("VkCommandPoolCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("qfi", _U32)])
_CbAI = _st("VkCommandBufferAllocateInfo", [("sType", _U32), ("pNext", _VP), ("pool", _U64), ("level", _U32),
                                             ("count", _U32)])
_CbBI = _st("VkCommandBufferBeginInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("inh", _VP)])
_PcRange = _st("VkPushConstantRange", [("stage", _U32), ("offset", _U32), ("size", _U32)])
_PlCI = _st("VkPipelineLayoutCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("nset", _U32),
                                           ("sets", _VP), ("npc", _U32), ("pcs", C.POINTER(_PcRange))])
_MemBar = _st("VkMemoryBarrier", [("sType", _U32), ("pNext", _VP), ("src", _U32), ("dst", _U32)])
_SubmitI = _st("VkSubmitInfo", [("sType", _U32), ("pNext", _VP), ("nwait", _U32), ("waits", _VP), ("masks", _VP),
                                ("ncb", _U32), ("cbs", C.POINTER(_VP)), ("nsig", _U32), ("sigs", _VP)])
_FenceCI = _st("VkFenceCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32)])
_QpCI = _st("VkQueryPoolCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("type", _U32),
                                      ("count", _U32), ("stats", _U32)])
_QFamily = _st("VkQueueFamilyProperties", [("flags", _U32), ("count", _U32), ("ts_bits", _U32), ("w", _U32),
                                           ("h", _U32), ("d", _U32)])

_BufferCI = _st("VkBufferCreateInfo", [("sType", _U32), ("pNext", _VP), ("flags", _U32), ("size", _U64),
                                       ("usage", _U32), ("sharing", _U32), ("nfam", _U32), ("fams", _VP)])
_MemReq = _st("VkMemoryRequirements", [("size", _U64), ("alignment", _U64), ("types", _U32)])
_MemAI = _st("VkMemoryAllocateInfo", [("sType", _U32), ("pNext", _VP), ("size", _U64), ("type", _U32)])
_MemType = _st("VkMemoryType", [("flags", _U32), ("heap", _U32)])
_MemHeap = _st("VkMemoryHeap", [("size", _U64), ("flags", _U32)])
_MemProps = _st("VkPhysicalDeviceMemoryProperties", [("ntypes", _U32), ("types", _MemType * 32), ("nheaps", _U32),
                                                    ("heaps", _MemHeap * 16)])
_Copy = _st("VkBufferCopy", [("src", _U64), ("dst", _U64), ("size", _U64)])

_LIB = None


def _loader():
    global _LIB
    if _LIB is None:
        name = "vulkan-1.dll" if sys.platform == "win32" else ("libvulkan.1.dylib" if sys.platform == "darwin"
                                                                else "libvulkan.so.1")
        lib = C.CDLL(name)
        lib.vkGetInstanceProcAddr.restype = _VP
        lib.vkGetInstanceProcAddr.argtypes = [_VP, C.c_char_p]
        lib.vkGetDeviceProcAddr.restype = _VP
        lib.vkGetDeviceProcAddr.argtypes = [_VP, C.c_char_p]
        _LIB = lib
    return _LIB


_FUNC = C.WINFUNCTYPE if sys.platform == "win32" else C.CFUNCTYPE  # VKAPI_CALL is stdcall only on 32-bit Windows


class VulkanError(RuntimeError):
    """A Vulkan call failed; ``device_lost`` tells the caller to drop the device and build a new one."""

    def __init__(self, what: str, code: int):
        super().__init__(f"{what} failed: VkResult {code}" + (" (device lost)" if code == _DEVICE_LOST else ""))
        self.code = code
        self.device_lost = code == _DEVICE_LOST


def _ok(what, code):
    if code != 0:
        raise VulkanError(what, code)


class _Ids(C.Structure):  # VkPhysicalDeviceIDProperties
    _fields_ = [("s_type", _U32), ("next", _VP), ("device", C.c_uint8 * 16), ("driver", C.c_uint8 * 16), ("luid", C.c_uint8 * 8), ("nodes", _U32), ("luid_valid", _U32)]


class _Api:
    """The Vulkan entry points we use, loaded for one SlangPy device."""

    def __init__(self, device):
        h = {x.type.name: x.value for x in device.native_handles}
        if "VkDevice" not in h:
            raise RuntimeError(f"vkreplay needs a Vulkan device, got {device.info.api_name}")
        lib = _loader()
        self.instance, self.phys, self.dev = _VP(h["VkInstance"]), _VP(h["VkPhysicalDevice"]), _VP(h["VkDevice"])

        def gi(name, res, *args):
            return _FUNC(res, *args)(lib.vkGetInstanceProcAddr(self.instance, name))

        def gd(name, res, *args):
            addr = lib.vkGetDeviceProcAddr(self.dev, name)
            if not addr:
                raise RuntimeError(f"Vulkan entry point {name.decode()} missing")
            return _FUNC(res, *args)(addr)

        who = _Ids(1000071004)  # VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, behind a VkPhysicalDeviceProperties2
        props = (_U64 * 256)(1000059001, C.addressof(who))
        gi(b"vkGetPhysicalDeviceProperties2", None, _VP, _VP)(self.phys, props)
        self.uuid = bytes(who.device)
        qfp = gi(b"vkGetPhysicalDeviceQueueFamilyProperties", None, _VP, C.POINTER(_U32), _VP)
        n = _U32()
        qfp(self.phys, C.byref(n), None)
        fams = (_QFamily * n.value)()
        qfp(self.phys, C.byref(n), fams)
        self.family = next(i for i, q in enumerate(fams) if q.flags & 3 == 3)  # slang-rhi's findQueue(GRAPHICS|COMPUTE)
        self.ts_bits = fams[self.family].ts_bits
        i = C.c_int
        self.GetDeviceQueue = gd(b"vkGetDeviceQueue", None, _VP, _U32, _U32, C.POINTER(_VP))
        self.CreateCommandPool = gd(b"vkCreateCommandPool", i, _VP, C.POINTER(_PoolCI), _VP, C.POINTER(_U64))
        self.DestroyCommandPool = gd(b"vkDestroyCommandPool", None, _VP, _U64, _VP)
        self.AllocateCommandBuffers = gd(b"vkAllocateCommandBuffers", i, _VP, C.POINTER(_CbAI), C.POINTER(_VP))
        self.FreeCommandBuffers = gd(b"vkFreeCommandBuffers", None, _VP, _U64, _U32, C.POINTER(_VP))
        self.BeginCommandBuffer = gd(b"vkBeginCommandBuffer", i, _VP, C.POINTER(_CbBI))
        self.EndCommandBuffer = gd(b"vkEndCommandBuffer", i, _VP)
        self.CmdBindPipeline = gd(b"vkCmdBindPipeline", None, _VP, _U32, _U64)
        self.CmdPushConstants = gd(b"vkCmdPushConstants", None, _VP, _U64, _U32, _U32, _U32, _VP)
        self.CmdDispatch = gd(b"vkCmdDispatch", None, _VP, _U32, _U32, _U32)
        self.CmdDispatchIndirect = gd(b"vkCmdDispatchIndirect", None, _VP, _U64, _U64)
        self.CmdPipelineBarrier = gd(b"vkCmdPipelineBarrier", None, _VP, _U32, _U32, _U32, _U32, C.POINTER(_MemBar),
                                     _U32, _VP, _U32, _VP)
        self.CmdResetQueryPool = gd(b"vkCmdResetQueryPool", None, _VP, _U64, _U32, _U32)
        self.CmdWriteTimestamp = gd(b"vkCmdWriteTimestamp", None, _VP, _U32, _U64, _U32)
        self.CreatePipelineLayout = gd(b"vkCreatePipelineLayout", i, _VP, C.POINTER(_PlCI), _VP, C.POINTER(_U64))
        self.DestroyPipelineLayout = gd(b"vkDestroyPipelineLayout", None, _VP, _U64, _VP)
        # Python's lock is kept for the submit alone: SlangPy submits to the same queue from other threads with it held
        self.QueueSubmit = C.PYFUNCTYPE(i, _VP, _U32, C.POINTER(_SubmitI), _U64)(lib.vkGetDeviceProcAddr(self.dev, b"vkQueueSubmit"))
        self.CreateFence = gd(b"vkCreateFence", i, _VP, C.POINTER(_FenceCI), _VP, C.POINTER(_U64))
        self.DestroyFence = gd(b"vkDestroyFence", None, _VP, _U64, _VP)
        self.WaitForFences = gd(b"vkWaitForFences", i, _VP, _U32, C.POINTER(_U64), _U32, _U64)
        self.ResetFences = gd(b"vkResetFences", i, _VP, _U32, C.POINTER(_U64))
        self.GetFenceStatus = gd(b"vkGetFenceStatus", i, _VP, _U64)
        self.CreateQueryPool = gd(b"vkCreateQueryPool", i, _VP, C.POINTER(_QpCI), _VP, C.POINTER(_U64))
        self.DestroyQueryPool = gd(b"vkDestroyQueryPool", None, _VP, _U64, _VP)
        self.GetQueryPoolResults = gd(b"vkGetQueryPoolResults", i, _VP, _U64, _U32, _U32, C.c_size_t, _VP, _U64, _U32)
        q = _VP()
        self.GetDeviceQueue(self.dev, self.family, 0, C.byref(q))
        self.queue = q


class ReadBack:
    """Reads SlangPy buffers through memory of our own that the CPU caches.

    SlangPy's read_back memory is not cached on NVIDIA under Windows: 24 MB took 0.12 s to copy out (0.2 GB/s, a cached
    copy 0.005 s), all of it with Python's lock held, so the window stood still. Here the wait and the copy both leave
    the lock free. One thread at a time may use one of these."""

    def __init__(self, device, size: int = 32 << 20):
        self.device, self.size = device, int(size)  # (longer reads go piece by piece)
        a = self.api = _Api(device)
        lib, i = _loader(), C.c_int

        def gd(name, res, *args):
            return _FUNC(res, *args)(lib.vkGetDeviceProcAddr(a.dev, name))

        self._copy = gd(b"vkCmdCopyBuffer", None, _VP, _U64, _U64, _U32, C.POINTER(_Copy))
        self._destroy = gd(b"vkDestroyBuffer", None, _VP, _U64, _VP)
        self._free = gd(b"vkFreeMemory", None, _VP, _U64, _VP)
        self._pool = self._fence = self._buf = self._mem = 0
        try:
            self._make(gd, i)
        except Exception:
            self.close()
            raise

    def _make(self, gd, i) -> None:
        a, out = self.api, _U64()
        _ok("vkCreateCommandPool", a.CreateCommandPool(a.dev, C.byref(_PoolCI(39, None, 0x2, a.family)), None, C.byref(out)))
        self._pool = out.value
        self._cb = _VP()
        _ok("vkAllocateCommandBuffers", a.AllocateCommandBuffers(a.dev, C.byref(_CbAI(40, None, self._pool, 0, 1)),
                                                                 C.byref(self._cb)))
        _ok("vkCreateFence", a.CreateFence(a.dev, C.byref(_FenceCI(8, None, 0)), None, C.byref(out)))
        self._fence = out.value
        make = gd(b"vkCreateBuffer", i, _VP, C.POINTER(_BufferCI), _VP, C.POINTER(_U64))
        _ok("vkCreateBuffer", make(a.dev, C.byref(_BufferCI(12, None, 0, self.size, 0x2, 0, 0, None)), None, C.byref(out)))
        self._buf = out.value
        need = _MemReq()
        gd(b"vkGetBufferMemoryRequirements", None, _VP, _U64, C.POINTER(_MemReq))(a.dev, self._buf, C.byref(need))
        have = _MemProps()
        _FUNC(None, _VP, C.POINTER(_MemProps))(_loader().vkGetInstanceProcAddr(
            a.instance, b"vkGetPhysicalDeviceMemoryProperties"))(a.phys, C.byref(have))
        # visible to the CPU + coherent, and cached where there is such memory
        ok = [k for want in (0x2 | 0x4 | 0x8, 0x2 | 0x4) for k in range(have.ntypes)
              if need.types >> k & 1 and have.types[k].flags & want == want]
        if not ok:
            raise RuntimeError("no GPU memory the CPU can read")
        allocate = gd(b"vkAllocateMemory", i, _VP, C.POINTER(_MemAI), _VP, C.POINTER(_U64))
        _ok("vkAllocateMemory", allocate(a.dev, C.byref(_MemAI(5, None, need.size, ok[0])), None, C.byref(out)))
        self._mem = out.value
        _ok("vkBindBufferMemory", gd(b"vkBindBufferMemory", i, _VP, _U64, _U64, _U64)(a.dev, self._buf, self._mem, 0))
        at = _VP()
        _ok("vkMapMemory", gd(b"vkMapMemory", i, _VP, _U64, _U64, _U64, _U32, C.POINTER(_VP))(
            a.dev, self._mem, 0, 2**64 - 1, 0, C.byref(at)))
        self._at = np.ctypeslib.as_array(C.cast(at, C.POINTER(C.c_uint8)), (self.size,))

    def read(self, buf, size: int) -> np.ndarray:
        """The first ``size`` bytes of ``buf`` (a SlangPy buffer), once the work submitted so far is done."""
        a, src = self.api, int(buf.native_handle.value)
        out = np.empty(int(size), np.uint8)
        for lo in range(0, len(out), self.size):
            n = min(self.size, len(out) - lo)
            _ok("vkBeginCommandBuffer", a.BeginCommandBuffer(self._cb, C.byref(_CbBI(42, None, 0x1, None))))
            b = _MemBar(46, None, _SHADER_RW | _MEM_RW, _SHADER_RW | _MEM_RW)
            a.CmdPipelineBarrier(self._cb, _ALL_COMMANDS, _ALL_COMMANDS, 0, 1, C.byref(b), 0, None, 0, None)
            self._copy(self._cb, src, self._buf, 1, C.byref(_Copy(lo, 0, n)))
            b = _MemBar(46, None, 0x1000, 0x2000)  # the copy's write -> the CPU's read
            a.CmdPipelineBarrier(self._cb, 0x1000, 0x4000, 0, 1, C.byref(b), 0, None, 0, None)
            _ok("vkEndCommandBuffer", a.EndCommandBuffer(self._cb))
            cbs = (_VP * 1)(self._cb)
            _ok("vkQueueSubmit", a.QueueSubmit(a.queue, 1, C.byref(_SubmitI(4, None, 0, None, None, 1, cbs, 0, None)),
                                               self._fence))
            fence = _U64(self._fence)
            _ok("vkWaitForFences", a.WaitForFences(a.dev, 1, C.byref(fence), 1, 2**63 - 1))
            _ok("vkResetFences", a.ResetFences(a.dev, 1, C.byref(fence)))
            np.copyto(out[lo:lo + n], self._at[:n])
        return out

    def close(self) -> None:
        a = self.api
        self._at = np.empty(0, np.uint8)  # (the mapped memory goes)
        if self._buf:
            self._destroy(a.dev, self._buf, None)
        if self._mem:
            self._free(a.dev, self._mem, None)
        if self._fence:
            a.DestroyFence(a.dev, self._fence, None)
        if self._pool:
            a.DestroyCommandPool(a.dev, self._pool, None)
        self._pool = self._fence = self._buf = self._mem = 0


@dataclass
class Kernel:
    """A compute entry point ready to record: SlangPy's pipeline + a layout with its push-constant range."""

    name: str
    pipeline: object  # spy.ComputePipeline (kept alive: the recorded buffers use its VkPipeline)
    handle: int
    layout: int
    pc_size: int
    group: tuple


_PIPELINES: dict[tuple, tuple] = {}  # of the sims' device: (module, its file, entry) -> (name, pipeline, push-constant bytes)
_PIPELINES_MAX = 2000


class Replay:
    """Vulkan replay of recorded compute work on one SlangPy device (see the module docstring)."""

    def __init__(self, device, barrier: str = "compute", simultaneous: bool = False):
        """``barrier`` between dispatches: "compute" (compute writes -> compute reads/writes + indirect args),
        "all" (every stage and access; the safe reference) or "none" (measurement floor only: unordered).
        ``simultaneous``: record with SIMULTANEOUS_USE (a driver-cost experiment)."""
        if barrier not in ("compute", "all", "none"):
            raise ValueError(f"barrier {barrier!r}")
        self.barrier_mode, self.simultaneous = barrier, simultaneous
        self.device = device
        self.api = _Api(device)
        a = self.api
        pool = _U64()
        _ok("vkCreateCommandPool", a.CreateCommandPool(a.dev, C.byref(_PoolCI(39, None, 0, a.family)), None,
                                                        C.byref(pool)))
        self._pool = pool.value
        self._layouts: dict[int, int] = {}
        self._kernels: list[Kernel] = []
        self.modules: dict[str, dict[str, Kernel]] = {}  # prims.Kernels: a shader file's kernels by entry point
        self._recordings: list[Recording] = []
        self.timestamp_ns = 1e9 / float(device.info.timestamp_frequency)
        self.card = str(device.info.adapter_name), self.api.uuid

    def kernel(self, program, entry: str | None = None) -> Kernel:
        """``program``: a linked spy.ShaderProgram, or a module (``entry`` then names the entry point)."""
        from . import device as sims

        # The sims' own device lasts as long as the process, and so do its pipelines: an edited scene is built again
        # with new solvers, and without this each of them compiled its kernels anew (without a graphics card a minute
        # a scene; a driver with a cache on disk still reads and links every one).
        key = (program.name, str(program.path), entry) if entry is not None and self.device is sims._DEVICE else None
        made = _PIPELINES.get(key) if key else None
        if made is None:
            if entry is not None:
                program = self.device.link_program([program], [program.entry_point(entry)])
            params = list(program.layout.parameters)
            if len(params) > 1:
                raise ValueError(f"replay kernels take one push-constant struct, got {[p.name for p in params]}")
            size = int(params[0].type_layout.element_type_layout.size) if params else 0
            made = (params[0].name if params else "", self.device.create_compute_pipeline(program), size)
            if key:
                while len(_PIPELINES) >= _PIPELINES_MAX:  # (expressions a person types make kernels without end)
                    _PIPELINES.pop(next(iter(_PIPELINES)), None)
                _PIPELINES[key] = made
        name, pipe, size = made
        k = Kernel(name, pipe, int(pipe.native_handle.value), self._layout(size), size,
                   tuple(int(x) for x in pipe.thread_group_size))
        self._kernels.append(k)
        return k

    def _layout(self, size: int) -> int:
        if size not in self._layouts:
            a = self.api
            rng = _PcRange(_STAGE_ALL, 0, size)
            info = _PlCI(30, None, 0, 0, None, 1 if size else 0, C.pointer(rng) if size else None)
            out = _U64()
            _ok("vkCreatePipelineLayout", a.CreatePipelineLayout(a.dev, C.byref(info), None, C.byref(out)))
            self._layouts[size] = out.value
        return self._layouts[size]

    def record(self) -> Recording:
        r = Recording(self)
        self._recordings.append(r)
        return r

    def __del__(self):
        """A sim that is thrown away (an edited scene is built again) gives its GPU work back, whoever forgot to."""
        if getattr(self, "_pool", 0) and not sys.is_finalizing():  # (at exit the driver frees it all)
            self.close()

    def close(self) -> None:
        a = self.api
        for r in self._recordings:
            r._free()
        self._recordings.clear()
        self.modules.clear()
        self._kernels.clear()
        for lay in self._layouts.values():
            a.DestroyPipelineLayout(a.dev, lay, None)
        self._layouts.clear()
        if self._pool:
            a.DestroyCommandPool(a.dev, self._pool, None)
            self._pool = 0


class Recording:
    """One recorded command buffer: ``dispatch``/``barrier`` while open, ``end()``, then ``submit()`` any number
    of times. A barrier (all shader reads/writes, indirect args) follows every dispatch unless ``barrier=False``,
    so dispatches run in order."""

    def __init__(self, rp: Replay):
        self.rp = rp
        a = rp.api
        self.api = a
        cb = _VP()
        _ok("vkAllocateCommandBuffers", a.AllocateCommandBuffers(a.dev, C.byref(_CbAI(40, None, rp._pool, 0, 1)),
                                                                  C.byref(cb)))
        self.cb = cb
        fence, qp = _U64(), _U64()
        _ok("vkCreateFence", a.CreateFence(a.dev, C.byref(_FenceCI(8, None, 0)), None, C.byref(fence)))
        _ok("vkCreateQueryPool", a.CreateQueryPool(a.dev, C.byref(_QpCI(11, None, 0, 2, 2, 0)), None, C.byref(qp)))
        self.fence, self.qp = fence, qp.value
        flags = _SIMULTANEOUS if rp.simultaneous else 0
        _ok("vkBeginCommandBuffer", a.BeginCommandBuffer(cb, C.byref(_CbBI(42, None, flags, None))))
        a.CmdResetQueryPool(cb, self.qp, 0, 2)
        self._full_barrier()
        a.CmdWriteTimestamp(cb, _TOP, self.qp, 0)
        self.dispatches = 0
        self.open = True
        self.in_flight = False
        self._bound = 0
        if rp.barrier_mode == "all":
            self._stages = (_ALL_COMMANDS, _ALL_COMMANDS)
            self._bar = _MemBar(46, None, _SHADER_RW | _MEM_RW, _SHADER_RW | _MEM_RW | _INDIRECT)
        else:
            self._stages = (_COMPUTE, _COMPUTE | _DRAW_INDIRECT)
            self._bar = _MemBar(46, None, 0x40, _SHADER_RW | _INDIRECT)  # shader write -> shader rw + indirect

    def _full_barrier(self):
        b = _MemBar(46, None, _SHADER_RW | _MEM_RW, _SHADER_RW | _MEM_RW | _INDIRECT)
        self.api.CmdPipelineBarrier(self.cb, _ALL_COMMANDS, _ALL_COMMANDS, 0, 1, C.byref(b), 0, None, 0, None)

    def barrier(self) -> None:
        if self.rp.barrier_mode == "none":
            return
        self.api.CmdPipelineBarrier(self.cb, self._stages[0], self._stages[1], 0, 1, C.byref(self._bar), 0, None, 0,
                                    None)

    def _bind(self, k: Kernel, push) -> None:
        a = self.api
        if self._bound != k.handle:
            a.CmdBindPipeline(self.cb, _BIND_COMPUTE, k.handle)
            self._bound = k.handle
        if k.pc_size:
            data = bytes(push) if isinstance(push, (bytes, bytearray)) else bytes(np.ascontiguousarray(push).data)
            if len(data) < k.pc_size:
                raise ValueError(f"push constants: {len(data)} bytes, kernel needs {k.pc_size}")
            a.CmdPushConstants(self.cb, k.layout, _STAGE_ALL, 0, k.pc_size, data)

    def dispatch(self, k: Kernel, threads: int, push=b"", barrier: bool = True) -> None:
        """``threads`` along x (rounded up to whole groups; the kernel bounds-checks against its own count)."""
        assert self.open, "recording already ended"
        self._bind(k, push)
        groups = max(1, -(-int(threads) // k.group[0]))
        # Vulkan only guarantees 65535 groups along each axis: past that the groups go MAX_GROUPS_X wide in rows
        # (y); kernels index with grid.slang's group_flat / thread_flat and bounds-check the last row's spare groups
        x, y = min(groups, MAX_GROUPS_X), -(-groups // MAX_GROUPS_X)
        if y > MAX_GROUPS_X:
            raise ValueError(f"{k.name}: {threads} threads = {groups} groups (at most {MAX_GROUPS_X ** 2})")
        self.api.CmdDispatch(self.cb, x, y, 1)
        self.dispatches += 1
        if barrier:
            self.barrier()

    def dispatch_indirect(self, k: Kernel, args_buffer, offset: int = 0, push=b"", barrier: bool = True) -> None:
        """Group counts read on the GPU from ``args_buffer`` (uint3 at ``offset``), e.g. written by a count pass."""
        assert self.open, "recording already ended"
        self._bind(k, push)
        self.api.CmdDispatchIndirect(self.cb, int(args_buffer.native_handle.value), int(offset))
        self.dispatches += 1
        if barrier:
            self.barrier()

    def end(self) -> Recording:
        a = self.api
        a.CmdWriteTimestamp(self.cb, _BOTTOM, self.qp, 1)
        self._full_barrier()
        _ok("vkEndCommandBuffer", a.EndCommandBuffer(self.cb))
        self.open = False
        return self

    def submit(self, wait: bool = True) -> None:
        """Run the recorded work once more. With ``wait=False`` call ``wait()`` before the next submit."""
        assert not self.open, "end() the recording first"
        if self.in_flight:
            self.wait()
        a = self.api
        cbs = (_VP * 1)(self.cb)
        _ok("vkQueueSubmit", a.QueueSubmit(a.queue, 1, C.byref(_SubmitI(4, None, 0, None, None, 1, cbs, 0, None)),
                                          self.fence.value))
        self.in_flight = True
        awake.begun(self.rp.card)
        if wait:
            self.wait()

    def wait(self) -> None:
        if not self.in_flight:
            return
        a = self.api
        try:
            _ok("vkWaitForFences", a.WaitForFences(a.dev, 1, C.byref(self.fence), 1, 2**63 - 1))
        finally:
            awake.over(self.rp.card)
        _ok("vkResetFences", a.ResetFences(a.dev, 1, C.byref(self.fence)))
        self.in_flight = False

    def gpu_ms(self) -> float:
        """GPU time of the last finished submit (first to last dispatch), from timestamps."""
        self.wait()
        out = (_U64 * 2)()
        a = self.api
        _ok("vkGetQueryPoolResults", a.GetQueryPoolResults(a.dev, self.qp, 0, 2, 16, out, 8, 1 | 2))
        mask = (1 << self.api.ts_bits) - 1 if 0 < self.api.ts_bits < 64 else (1 << 64) - 1
        return ((out[1] - out[0]) & mask) * self.rp.timestamp_ns * 1e-6

    def free(self) -> None:
        """Release this recording now (a caller that re-records often); Replay.close frees the rest."""
        if self in self.rp._recordings:
            self.rp._recordings.remove(self)
            self._free()

    def _free(self):
        a = self.api
        if self.in_flight:
            try:
                self.wait()
            except VulkanError:
                pass
        a.FreeCommandBuffers(a.dev, self.rp._pool, 1, C.byref(self.cb))
        a.DestroyFence(a.dev, self.fence.value, None)
        a.DestroyQueryPool(a.dev, self.qp, None)
