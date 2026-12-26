# SPDX-License-Identifier: GPL-3.0-or-later
"""Spill: arrays that live on disk when RAM is short, so one node's result can be bigger than RAM
(docs/GRAPH_EVALUATOR.md "Bigger than RAM").

``empty``/``zeros``/``copy`` hand back a plain ``np.ndarray``. Small arrays, and big ones while RAM is plentiful,
are ordinary RAM arrays. A big array that would push free RAM under the reserve is instead a view of a memory
mapped scratch file: the operating system pages it in and out as spans of it are touched, so a node that
writes its output span by span (core/rows.py) never needs the whole output in RAM. Nothing else changes:
numpy, the Rust core, the node cache writer and pickling all see an ordinary array.

* **Crash safe.** A scratch file has no name on POSIX (``TemporaryFile`` is unlinked at once) and is opened
  delete-on-close on Windows, so a crash or kill leaves nothing behind and nothing to clean up.
* **Full disk is an error, not a crash.** The file's blocks are reserved up front (``posix_fallocate``; Windows
  extends files without holes), so a full disk raises ``SpillError`` when the array is made instead of SIGBUS
  later. A spill also leaves ``min_free_disk`` free on the spill disk.
* **The same bits.** A spilled array holds exactly what a RAM one would: callers write the same values.

* **Container limits.** Free RAM is the smaller of the machine's MemAvailable and the cgroup's limit minus its
  use, and big RAM arrays handed out but not yet written count as used (their pages commit later).

Settings: ``ORRUNFX_SPILL=0`` never spills; ``ORRUNFX_SPILL=force`` spills every array of ``min_bytes`` or more
(tests); ``ORRUNFX_SPILL_DIR`` (default the user's cache folder, ``.../orrastra/spill``: never ``/tmp``, which is
RAM on many Linux systems); ``ORRUNFX_SPILL_RESERVE_GB`` (RAM kept free, default the larger of 2 GB and a tenth
of RAM); ``ORRUNFX_SPILL_MIN_MB`` (default 64: smaller arrays stay in RAM). Nothing here imports Qt or Warp.
"""

from __future__ import annotations

import mmap
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ..folders import app_dir

MIN_BYTES = 64 << 20
MIN_FREE_DISK = 2 << 30


class SpillError(MemoryError):
    """Neither RAM nor the spill disk has room for an array."""


_lock = threading.Lock()
_stats = {"arrays": 0, "bytes": 0}
_pending: list[list] = []  # [time, nbytes, available then]: big RAM arrays whose pages may not be committed yet
PENDING_SECONDS = 30.0
CGROUP = Path("/sys/fs/cgroup")


def _env_float(name: str) -> float | None:
    v = os.environ.get(name, "").strip()
    try:
        return float(v) if v else None
    except ValueError:
        return None


def mode() -> str:
    """``off``, ``force`` or ``auto`` (from ``ORRUNFX_SPILL``)."""
    v = os.environ.get("ORRUNFX_SPILL", "").strip().lower()
    return "off" if v in ("0", "off", "no", "false") else "force" if v == "force" else "auto"


def min_bytes() -> int:
    mb = _env_float("ORRUNFX_SPILL_MIN_MB")
    return MIN_BYTES if mb is None else max(1, int(mb * (1 << 20)))


def spill_dir() -> Path:
    """``ORRUNFX_SPILL_DIR``, else the user's cache folder (on disk; /tmp is often RAM-backed tmpfs)."""
    d = os.environ.get("ORRUNFX_SPILL_DIR", "").strip()
    if d:
        return Path(d)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return app_dir(base) / "spill"


def _read_int(path: Path) -> int | None:
    try:
        v = path.read_text().strip()
    except OSError:
        return None
    return int(v) if v.isdigit() else None  # "max" (no limit) or a missing file -> None


def cgroup_ram(root: Path = CGROUP) -> tuple[int, int] | None:
    """(free, limit) under this container's memory limit (cgroup v2, then v1), or None when there is none."""
    for lim, cur in ((root / "memory.max", root / "memory.current"),
                     (root / "memory" / "memory.limit_in_bytes", root / "memory" / "memory.usage_in_bytes")):
        limit, used = _read_int(lim), _read_int(cur)
        if limit is not None and used is not None and limit < (1 << 60):  # v1 "no limit" is a huge number
            return max(0, limit - used), limit
    return None


def ram() -> tuple[int, int]:
    """(available, total) bytes of RAM for this process: the machine's MemAvailable (which counts reclaimable
    page cache, as it should here), capped by the container's memory limit."""
    avail, total = _host_ram()
    cg = cgroup_ram() if sys.platform.startswith("linux") else None
    return (min(avail, cg[0]), min(total, cg[1])) if cg else (avail, total)


def _host_ram() -> tuple[int, int]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except ImportError:
        pass
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        return info["MemAvailable"], info["MemTotal"]
    except (OSError, KeyError, ValueError):
        pass
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_AVPHYS_PAGES") * page, os.sysconf("SC_PHYS_PAGES") * page
    except (AttributeError, ValueError, OSError):
        return 8 << 30, 16 << 30  # unknown: assume a modest machine


def reserve(total: int) -> int:
    gb = _env_float("ORRUNFX_SPILL_RESERVE_GB")
    return int(gb * (1 << 30)) if gb is not None else max(2 << 30, total // 10)


def would_spill(nbytes: int) -> bool:
    """True when an array of ``nbytes`` would be made on disk now."""
    m = mode()
    if m == "off" or nbytes < min_bytes():
        return False
    if m == "force":
        return True
    avail, total = ram()
    return avail - _pending_bytes(avail) - nbytes < reserve(total)


def _pending_bytes(avail: int) -> int:
    """Big RAM arrays handed out lately whose pages have not shown up in free RAM yet (np.empty commits pages
    only when they are written): the drop in free RAM since each was made is taken as its pages arriving."""
    now = time.monotonic()
    with _lock:
        _pending[:] = [e for e in _pending if now - e[0] < PENDING_SECONDS and e[1] - (e[2] - avail) > 0]
        return sum(max(0, e[1] - max(0, e[2] - avail)) for e in _pending)


def _ram_array(shape, dtype, nbytes: int, zero: bool) -> np.ndarray:
    if mode() == "auto" and nbytes >= min_bytes():
        avail = ram()[0]
        with _lock:
            _pending.append([time.monotonic(), nbytes, avail])
    return np.zeros(shape, dtype=dtype) if zero else np.empty(shape, dtype=dtype)


def _disk_file(nbytes: int):
    d = spill_dir()
    d.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(d).free
    if free - nbytes < MIN_FREE_DISK:
        raise SpillError(f"an array of {nbytes / 2**30:.1f} GB does not fit: RAM is short and the spill disk "
                         f"({d}) has {free / 2**30:.1f} GB free (2 GB is kept free). Free disk space, point "
                         f"ORRUNFX_SPILL_DIR at a bigger disk, or make less geometry")
    f = tempfile.TemporaryFile(dir=d, prefix="spill-")  # noqa: SIM115 - closed once mapped; nameless on POSIX, delete-on-close on Windows
    try:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(f.fileno(), 0, nbytes)  # reserve blocks now: no SIGBUS on a full disk later
        elif sys.platform == "win32":
            f.truncate(nbytes)  # NTFS files are not sparse unless asked: the blocks are reserved here
        else:  # macOS and others: write the zeros, so a full disk fails here and not as SIGBUS later
            block = bytes(16 << 20)
            for off in range(0, nbytes, len(block)):
                f.write(block[:min(len(block), nbytes - off)])
            f.flush()
        return f, mmap.mmap(f.fileno(), nbytes)  # the mapping keeps its own handle; the file can close
    except OSError as e:
        f.close()
        raise SpillError(f"could not make a {nbytes / 2**30:.1f} GB spill file in {d}: {e}") from None


def empty(shape, dtype=np.float64) -> np.ndarray:
    """Like ``np.empty``; on disk when RAM is short (see the module notes). Object arrays always stay in RAM."""
    shape = (int(shape),) if np.isscalar(shape) else tuple(int(s) for s in shape)
    dtype = np.dtype(dtype)
    count = int(np.prod(shape, dtype=np.int64))
    nbytes = count * dtype.itemsize
    if dtype.hasobject or not would_spill(nbytes):
        return _ram_array(shape, dtype, nbytes, zero=False)
    f, mm = _disk_file(nbytes)
    f.close()
    with _lock:
        _stats["arrays"] += 1
        _stats["bytes"] += nbytes
    return np.frombuffer(mm, dtype=dtype, count=count).reshape(shape)


def zeros(shape, dtype=np.float64) -> np.ndarray:
    """Like ``np.zeros`` (a new spill file reads as zeros already)."""
    dtype = np.dtype(dtype)
    shape_t = (int(shape),) if np.isscalar(shape) else tuple(int(s) for s in shape)
    nbytes = int(np.prod(shape_t, dtype=np.int64)) * dtype.itemsize
    if dtype.hasobject or not would_spill(nbytes):
        return _ram_array(shape_t, dtype, nbytes, zero=True)
    return empty(shape_t, dtype)


def copy(a: np.ndarray) -> np.ndarray:
    """``a.copy()`` (C order), on disk when RAM is short; huge copies go span by span across threads."""
    if a.dtype.hasobject or not would_spill(a.nbytes):
        return a.copy()
    from . import rows

    out = empty(a.shape, a.dtype)
    if a.ndim == 0:
        out[...] = a
    else:
        rows.run(lambda s, e: out.__setitem__(slice(s, e), a[s:e]), len(a))
    return out


def is_spilled(a: np.ndarray) -> bool:
    """True when ``a`` (or the array it views) lives in a memory-mapped file (a spill file, or a node cache
    file mapped by core/nodecache.py)."""
    while isinstance(a, np.ndarray):
        a = a.base
    if isinstance(a, memoryview):
        a = a.obj
    return isinstance(a, mmap.mmap)


def stats() -> dict:
    """Arrays and bytes spilled by this process so far (a running total, not what is alive now)."""
    with _lock:
        return dict(_stats, dir=str(spill_dir()), mode=mode())
