# SPDX-License-Identifier: GPL-3.0-or-later
"""Point columns on the GPU: run point programs (core/pointprog.py) over them, drop rows, add rows. Columns are plain
buffers of 32-bit words, ``size`` a row; every call finishes before it returns. ``core/gpupoints.py`` is the only caller."""

from __future__ import annotations

import ctypes as C
import hashlib
import struct

import numpy as np

from ..core import pointprog as PP
from .prims import Kernels, Scan, buffer
from .readback import _MemProps, _Reader, fetch_all
from .vkreplay import _FUNC, _VP, Replay, _Api, _loader

_PTR = {"f": "float", "i": "int", "b": "uint"}


def card_memory(device) -> int:
    """Bytes of the device's own memory (its largest heap)."""
    a, props = _Api(device), _MemProps()
    _FUNC(None, _VP, C.POINTER(_MemProps))(_loader().vkGetInstanceProcAddr(a.instance, b"vkGetPhysicalDeviceMemoryProperties"))(
        a.phys, C.byref(props))
    return max((props.heaps[k].size for k in range(props.nh) if props.heaps[k].flags & 1), default=0)


class Slice:
    """A piece of a larger buffer, given back to its :class:`Pool` when nothing holds it any more."""

    __slots__ = ("chunk", "offset", "size", "device_address", "_free")

    def __init__(self, chunk, offset: int, size: int, free: list):
        self.chunk, self.offset, self.size, self._free = chunk, offset, size, free
        self.device_address = chunk.device_address + offset

    def __del__(self):
        self._free.append((self.chunk, self.offset))


class Pool:
    """Buffers for point columns. Asking a graphics driver for memory is slow, and a frame of particles needs some thirty
    columns: they are cut from chunks, and used again. What a slice holds at first is whatever was there."""

    CHUNK, IDLE = 64 << 20, 256 << 20  # bytes: a chunk at most (or one slice), and what may lie unused

    def __init__(self, device):
        self.device = device
        self.free: dict[int, list] = {}  # by slice size: (chunk, offset)

    def take(self, nbytes: int) -> Slice:
        n = max(256, int(nbytes))
        step = max(256, 1 << max(0, n.bit_length() - 4))  # sizes in steps of an eighth, so that they fit again
        n = -(-n // step) * step
        free = self.free.setdefault(n, [])
        try:
            chunk, offset = free.pop()
        except IndexError:
            self._trim()
            chunk, offset = buffer(self.device, n * max(1, min(8, self.CHUNK // n))), 0
            free.extend((chunk, o) for o in range(n, int(chunk.size) - n + 1, n))
        return Slice(chunk, offset, n, free)

    def _trim(self) -> None:
        """Lets go of slices of other sizes past ``IDLE``; a chunk goes when its last slice does."""
        idle = sum(n * len(f) for n, f in self.free.items())
        for n, f in list(self.free.items()):  # sizes first asked for long ago first
            while f and idle > self.IDLE:
                f.pop(0)
                idle -= n


class PointGpu:
    def __init__(self, device):
        self.device = device
        self.memory = card_memory(device)
        self.pool = Pool(device)
        self.rp = Replay(device)
        self.kernels: dict[str, object] = {}
        self.scan: Scan | None = None
        self._mover: _Reader | None = None

    # -- buffers ----------------------------------------------------------------------------------------------
    def upload(self, a: np.ndarray):
        return buffer(self.device, a.nbytes, a)

    def blank(self, words: int):
        return self.pool.take(4 * words)

    def fetch(self, buf, words: int, dtype) -> np.ndarray:
        return self.fetch_all([(buf, words, dtype)])[0]

    def fetch_all(self, parts: list) -> list[np.ndarray]:
        """The first ``words`` of each (buffer, words, dtype), with one wait."""
        got = fetch_all(self.device, [(b.chunk, 4 * w, b.offset) if isinstance(b, Slice) else (b, 4 * w, 0) for b, w, _t in parts])
        return [a.view(t) for a, (_b, _w, t) in zip(got, parts, strict=True)]

    def move_out(self, parts: list) -> list[np.ndarray]:
        """:meth:`fetch_all` for one thread beside the one that runs programs: it has a command buffer and memory of its own."""
        if self._mover is None:
            self._mover = _Reader(self.device)
        got = self._mover.fetch([(int((b.chunk if isinstance(b, Slice) else b).native_handle.value), 4 * w, b.offset if isinstance(b, Slice) else 0)
                                 for b, w, _t in parts])
        return [a.view(t) for a, (_b, _w, t) in zip(got, parts, strict=True)]

    def _run(self, record) -> None:
        rec = self.rp.record()
        try:
            record(rec)
            rec.end().submit()
        finally:
            rec.free()

    # -- programs ------------------------------------------------------------------------------------------------
    def program(self, n: int, steps: list, cols_in: dict, cols_out: dict, count: int) -> None:
        """``steps``: (typed program, parameters, globals, mask column name or None); ``cols_in`` and ``cols_out``: name to
        (buffer, size, kind)."""
        src, uniforms = _source(steps, cols_in, cols_out)
        key = hashlib.sha256(src.encode()).hexdigest()
        k = self.kernels.get(key)
        if k is None:
            mod = self.device.load_module_from_source(f"points_{key[:16]}", src)
            k = self.kernels[key] = self.rp.kernel(mod, "run_points")
        table = np.array([b.device_address for b, _s, _k in (*cols_in.values(), *cols_out.values())], np.uint64).tobytes()
        both = self.upload(np.frombuffer(table + np.asarray([count, *uniforms], np.float32).tobytes(), np.uint8))
        push = struct.pack("<2Q2I", both.device_address, both.device_address + len(table), n, 0)
        self._run(lambda rec: rec.dispatch(k, n, push))

    # -- rows ---------------------------------------------------------------------------------------------------
    def keep(self, n: int, flags, cols: list) -> tuple[int, list]:
        """The rows whose ``flags`` word is 1, of each (buffer, size) in ``cols``."""
        scan = self.scan
        if scan is None or scan.capacity < n:
            scan = self.scan = Scan(self.rp, max(1 << 16, 1 << (n - 1).bit_length()))
        to = self.blank(n)
        self._run(lambda rec: scan.record(rec, flags, to, n))
        last = [(b.chunk, 4, b.offset + 4 * (n - 1)) if isinstance(b, Slice) else (b, 4, 4 * (n - 1)) for b in (to, flags)]
        left = sum(int(a.view(np.uint32)[0]) for a in fetch_all(self.device, last))
        out = [self.blank(max(1, left) * s) for _b, s in cols]
        ks = Kernels.get(self.rp, "points.slang", ("pt_keep", "pt_copy"))

        def record(rec):
            for (b, s), o in zip(cols, out, strict=True):
                rec.dispatch(ks["pt_keep"], n, struct.pack("<4Q4I", b.device_address, o.device_address, flags.device_address,
                                                           to.device_address, n, s, 0, 0), barrier=False)

        if left:
            self._run(record)
        return left, out

    def join(self, na: int, nb: int, cols: list) -> list:
        """For each (a, b, size) in ``cols``: ``b``'s ``nb`` rows after ``a``'s ``na``. ``b`` may be an array: those go to the
        card together."""
        arrays = []
        for _a, b, _size in cols:
            if isinstance(b, np.ndarray):
                arrays.append(b.reshape(-1).view(np.uint8))
        at = self.upload(np.concatenate(arrays)).device_address if arrays else 0
        out = [self.blank((na + nb) * size) for _a, _b, size in cols]
        ks = Kernels.get(self.rp, "points.slang", ("pt_keep", "pt_copy"))

        def record(rec):
            nonlocal at
            for (a, b, size), o in zip(cols, out, strict=True):
                if isinstance(b, np.ndarray):
                    start, at = at, at + b.nbytes
                else:
                    start = b.device_address
                for address, n, first in ((a.device_address, na, 0), (start, nb, na)):
                    rec.dispatch(ks["pt_copy"], n, struct.pack("<4Q4I", address, o.device_address, 0, 0, n, size, first, 0),
                                 barrier=False)

        self._run(record)
        return out


def _source(steps: list, cols_in: dict, cols_out: dict) -> tuple[str, list[float]]:
    """One kernel that runs ``steps`` one after another, and its uniforms after ``u[0]`` (the point count)."""
    u: list[float] = []

    def uniform(v) -> str:
        v = [float(x) for x in np.atleast_1d(np.asarray(v, np.float64)).ravel()]
        at = len(u) + 1
        u.extend(v)
        w = [f"a.u[{at + k}]" for k in range(len(v))]
        return w[0] if len(v) == 1 else f"float{len(v)}({', '.join(w)})"

    names = [f"i{k}" for k in range(len(cols_in))] + [f"o{k}" for k in range(len(cols_out))]
    kinds = [k for _b, _s, k in (*cols_in.values(), *cols_out.values())]
    lines = ["import pointlib;", "import grid;", "struct Cols", "{", *[f"    {_PTR[k]}* {m};" for m, k in zip(names, kinds, strict=True)], "};",
             "struct Args { Cols* c; float* u; uint n; uint pad; };", "[[vk::push_constant]] ConstantBuffer<Args> a;",
             '[shader("compute")][numthreads(256, 1, 1)]',
             "void run_points(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)", "{",
             "    uint i = thread_flat(gid, lt, 256);", "    if (i >= a.n) return;", "    Cols c = a.c[0];",
             "    float G_index = float(i), G_count = a.u[0];"]  # fmt: skip
    have = set()

    def load(m, s):
        w = ", ".join(f"float(c.{m}[i * {s}u + {j}u])" if s > 1 else f"float(c.{m}[i])" for j in range(s))
        return w if s == 1 else f"float{s}({w})"

    for m, (name, (_b, s, _k)) in zip(names, cols_in.items(), strict=False):
        lines.append(f"    {PP._TYPE[s]} A_{name} = {load(m, s)};")
        have.add(name)
    for t, _p, _g, _m in steps:
        for name, s in (*t.reads.items(), *t.writes.items()):
            if name not in have:
                fill = 0.8 if name in PP.WHITE and name in t.reads else 0.0
                lines.append(f"    {PP._TYPE[s]} A_{name} = {PP._TYPE[s]}({fill}f);")
                have.add(name)
    ints = {name for cols in (cols_in, cols_out) for name, (_b, _s, k) in cols.items() if k == "i"}
    for q, (t, params, glob, mask) in enumerate(steps):
        lines.append(f"    if (A_{mask} != 0.0f)" if mask else "    // a step")
        lines.append("    {")
        lines += [f"        float G_{g} = {uniform(glob[g])};" for g in ("time", "frame", "dt")]
        lines += [f"        {PP._TYPE[s]} U{q}_{p} = {uniform(np.broadcast_to(params[p], (s,)))};" for p, s in t.params.items() if s <= 4]

        def table(p, s, at, params=params):
            uniform(params[p])
            return f"tx_table(a.u + {len(u) - s + 1}, {s}, {at})"

        lines.append(PP.slang(t, f"U{q}_", table))
        lines += [f"        A_{k} = floor(A_{k} + 0.5f);" for k in t.writes if k in ints]
        lines.append("    }")
    for m, (name, (_b, s, k)) in zip(names[len(cols_in):], cols_out.items(), strict=True):
        for j in range(s):
            v = f"A_{name}[{j}]" if s > 1 else f"A_{name}"
            v = f"int(floor({v} + 0.5f))" if k == "i" else f"({v} != 0.0f ? 1u : 0u)" if k == "b" else v
            lines.append(f"    c.{m}[i * {s}u + {j}u] = {v};")
    lines.append("}")
    if any("pp_heat(" in x for x in lines):
        lines.insert(2, PP.heat_slang())
    code = "\n".join(lines)
    defined = PP.defined_slang(code)
    if defined:
        lines.insert(2, defined)
    if "tx_" in code or "tx_" in defined:
        lines.insert(2, "import texlib;")
    return "\n".join(lines) + "\n", u
