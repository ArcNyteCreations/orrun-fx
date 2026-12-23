# SPDX-License-Identifier: GPL-3.0-or-later
"""Memory guard: stop a simulation cleanly before the machine runs out of memory.

When RAM runs out, the system kills the biggest process (Linux) or the app crashes on a failed allocation
(Windows), and the work since the last save is gone. A GPU out of memory fails a kernel launch the same way.
The guard is asked once a frame (cheap: a few system calls) and answers with a reason to stop while there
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
import sys
from dataclasses import dataclass

GB = 1 << 30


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


def free_vram(device: str) -> int | None:
    if not str(device).startswith("cuda"):
        return None
    try:
        import warp as wp

        return int(wp.get_device(device).free_memory)
    except Exception:  # noqa: BLE001 - no driver or an old Warp: no reading
        return None


@dataclass
class MemoryGuard:
    reserve: int | None = None  # free RAM to keep, bytes
    rss_limit: int | None = None  # most this process may hold, bytes
    vram_reserve: int = 512 << 20
    device: str = "cpu"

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
        vram = free_vram(self.device)
        if vram is not None and vram < self.vram_reserve:
            return f"only {vram / GB:.2f} GB of GPU memory left on {self.device}"
        return None
