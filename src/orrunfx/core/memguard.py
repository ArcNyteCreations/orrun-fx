# SPDX-License-Identifier: GPL-3.0-or-later
"""Memory guard: stop a simulation cleanly before the machine runs out of memory.

When RAM runs out, the system kills the biggest process (Linux) or the app crashes on a failed allocation
(Windows), and the work since the last save is gone. A GPU out of memory fails a kernel launch the same way.
The guard is asked once a frame (cheap: a few system calls, and the graphics card every few seconds) and answers with a reason to stop while there
is still room to write a checkpoint:

- free system RAM below ``reserve`` (default: ``ORRUNFX_RAM_RESERVE_GB``, 0 for none, else 1 GB or 5% of RAM, whichever is
  larger),
- this process above ``rss_limit`` bytes (when set),
- free VRAM on the sim's GPU below ``vram_reserve`` (default 512 MB).

The bake worker (core/simworker.py) checkpoints and exits when the guard trips, so a re-bake carries on.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

GB = 1 << 30
VRAM_EVERY = 5.0  # [s] between two looks at the graphics card's memory (nvidia-smi takes a moment)


def system_memory() -> tuple[int, int]:
    """(total, available) bytes of RAM."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except ImportError:
        pass
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MemoryStatus()
        st.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.ullTotalPhys), int(st.ullAvailPhys)
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"], info.get("MemAvailable", info.get("MemFree", 0))
    except (OSError, KeyError, ValueError):
        page = os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_PHYS_PAGES") * page, os.sysconf("SC_AVPHYS_PAGES") * page


def process_rss() -> int:
    """Resident memory of this process in bytes (0 when unknown)."""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        pass
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def free_vram_mb(adapter: str | None = None) -> tuple[float, float] | None:
    """(free, total) MB of the GPU named ``adapter`` (the only one when no name is given), from ``nvidia-smi``; None where
    that can't tell (no NVIDIA tool, no GPU of that name: another card's memory says nothing about this one). Runs a program: call it off the window's thread."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5.0,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                rows.append((parts[0], float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    named = [r for r in rows if adapter and r[0] and (r[0] in adapter or adapter in r[0])]
    pick = named[0] if named else (rows[0] if len(rows) == 1 and not adapter else None)
    return None if pick is None else (pick[1], pick[2])


@dataclass
class MemoryGuard:
    reserve: int | None = None  # free RAM to keep, bytes
    rss_limit: int | None = None  # most this process may hold, bytes
    vram_reserve: int = 512 << 20
    adapter: str | None = None  # the sims' graphics card; None: they run on the processor
    _vram: tuple[float, float | None] = (-1e9, None)  # when it was last asked, MB free then

    def __post_init__(self):
        if self.reserve is None:
            try:
                self.reserve = int(float(os.environ["ORRUNFX_RAM_RESERVE_GB"]) * GB)  # nan and inf raise here
            except (KeyError, ValueError, OverflowError):  # not set, or not a usable number
                self.reserve = max(GB, system_memory()[0] // 20)

    def check(self) -> str | None:
        """None while there is room, else a plain reason to stop now."""
        _, avail = system_memory()
        if avail < self.reserve:
            return f"only {avail / GB:.1f} GB of RAM left (keeping {self.reserve / GB:.1f} GB free)"
        if self.rss_limit is not None:
            rss = process_rss()
            if rss > self.rss_limit:
                return f"the simulation uses {rss / GB:.2f} GB, over its limit of {self.rss_limit / GB:.2f} GB"
        if self.adapter is not None and time.monotonic() - self._vram[0] > VRAM_EVERY:
            got = free_vram_mb(self.adapter)
            self._vram = (time.monotonic(), None if got is None else got[0])
        vram = self._vram[1]
        if vram is not None and vram * 2**20 < self.vram_reserve:
            return f"only {vram / 1024:.2f} GB of GPU memory left on {self.adapter}"
        return None
