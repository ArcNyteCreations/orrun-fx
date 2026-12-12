# SPDX-License-Identifier: GPL-3.0-or-later
"""How many pytest-xdist workers a CI machine can really hold, and whether the kernel killed any.

A rented pod is a container: ``os.cpu_count()`` reports the host's cores (often 32 or more) and
``/proc/meminfo`` the host's RAM, while the container's cgroup allows far less. Sizing workers by the host
gave 8 workers on every pod, each with its own CUDA context and large sims; the container ran out of memory
and the kernel killed a worker at random ("node down: Not properly terminated", issue 140).

Usage::

    python -m orrunfx.cloud.workers size [--max 8] [--gb-per-worker 5]   # prints N; limits go to stderr
    python -m orrunfx.cloud.workers oom-report                             # after the run: kills and peak

Standard library only.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
GB = 1024**3
DEFAULT_GB_PER_WORKER = 5.0  # a CUDA context plus the biggest gate sims; raise it if kills continue
_UNLIMITED = 1 << 60


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_cpus(root: Path = CGROUP) -> float | None:
    """CPUs the container may use (cgroup v2 cpu.max, or v1 cfs quota), None when unlimited/unknown."""
    v2 = _read(root / "cpu.max")
    if v2:
        quota, _, period = v2.partition(" ")
        if quota != "max" and period:
            return int(quota) / int(period)
        return None
    quota, period = _read(root / "cpu" / "cpu.cfs_quota_us"), _read(root / "cpu" / "cpu.cfs_period_us")
    if quota and period and int(quota) > 0:
        return int(quota) / int(period)
    return None


def cgroup_memory(root: Path = CGROUP) -> int | None:
    """Bytes the container may use, None when unlimited/unknown."""
    for p in (root / "memory.max", root / "memory" / "memory.limit_in_bytes"):
        v = _read(p)
        if v and v != "max" and int(v) < _UNLIMITED:
            return int(v)
    return None


def host_memory(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    text = _read(meminfo) or ""
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    return None


def affinity_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 2


def size(max_workers: int = 8, gb_per_worker: float = DEFAULT_GB_PER_WORKER, root: Path = CGROUP,
         meminfo: Path = Path("/proc/meminfo")) -> tuple[int, dict]:
    """Workers = min(max, usable CPUs - 1, usable RAM / gb_per_worker), at least 1."""
    cpus = cgroup_cpus(root) or affinity_cpus()
    cpus = min(cpus, affinity_cpus())
    mem = cgroup_memory(root) or host_memory(meminfo)
    by_cpu = max(1, int(cpus) - 1)
    by_mem = max(1, int(mem / GB / gb_per_worker)) if mem else max_workers
    n = max(1, min(max_workers, by_cpu, by_mem))
    return n, {"cpus": round(cpus, 1), "memory_gb": round(mem / GB, 1) if mem else None,
               "by_cpu": by_cpu, "by_memory": by_mem, "workers": n}


def oom_report(root: Path = CGROUP) -> str:
    """Kernel OOM kills and peak memory of this container (cgroup v2 memory.events / memory.peak)."""
    lines = []
    events = _read(root / "memory.events")
    if events:
        counts = dict(line.split() for line in events.splitlines() if " " in line)
        kills = int(counts.get("oom_kill", 0))
        lines.append(f"OOM kills in this container: {kills}" + (" <- a worker was killed for memory" if kills else ""))
    v1 = _read(root / "memory" / "memory.oom_control")
    if v1:
        lines.append("memory.oom_control: " + v1.replace("\n", ", "))
    peak = _read(root / "memory.peak") or _read(root / "memory" / "memory.max_usage_in_bytes")
    limit = cgroup_memory(root)
    if peak:
        lines.append(f"peak memory: {int(peak) / GB:.1f} GB" + (f" of {limit / GB:.1f} GB allowed" if limit else ""))
    return "\n".join(lines) or "no cgroup memory accounting here"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.workers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("size")
    s.add_argument("--max", type=int, default=8)
    s.add_argument("--gb-per-worker", type=float, default=DEFAULT_GB_PER_WORKER)
    sub.add_parser("oom-report")
    a = ap.parse_args(argv)
    if a.cmd == "size":
        n, info = size(a.max, a.gb_per_worker)
        print("test workers: " + ", ".join(f"{k} {v}" for k, v in info.items()), file=sys.stderr)
        print(n)
    else:
        print(oom_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
