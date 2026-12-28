# SPDX-License-Identifier: GPL-3.0-or-later
"""Which test was running when a pytest process died (docs/plans/ci-main-green.md).

On the 4090 an xdist worker died with no Python traceback ("[gw5] node down: Not properly terminated") and the
whole run stopped half way, so the log never said which test it was. With ``ORRUNFX_TEST_TRAIL=<folder>`` every
pytest process (each worker and the controller) writes ``<folder>/<worker>.log``: one ``start`` line before a test
and one ``end`` line after it, flushed to disk each time, so a killed process still leaves its last test behind.
``<worker>.fault`` gets faulthandler's stacks of every thread on a native crash, and on a hang just before
pytest-timeout ends the worker (pytest-timeout writes its own stacks to the worker's terminal, which xdist
discards). Tests that touch the GPU are the usual suspects, so the lines also say when each test started.

    python tests/orrunfx_trail.py <folder>     # after a failed run: the tests that started and never ended
    python tests/orrunfx_trail.py watch <folder> &   # beside a run on Linux: who uses the memory, minute by minute

``watch`` is for machines that shut down in the middle of a run ("The runner has received a shutdown signal"): then
only what is already in the job's log is left, so it prints the free memory, and each process's size and test.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import time
from pathlib import Path

import pytest

HANG_MARGIN_S = 30.0  # stacks this long before pytest-timeout's limit (it then ends the worker)


class TrailPlugin:
    def __init__(self, folder: Path, timeout_s: float | None, controller: bool):
        folder.mkdir(parents=True, exist_ok=True)
        name = os.environ.get("PYTEST_XDIST_WORKER", "main")
        self.log = open(folder / f"{name}.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - open all run
        self.fault = open(folder / f"{name}.fault", "a", encoding="utf-8")  # noqa: SIM115 - faulthandler's file
        self.hang_s = timeout_s - HANG_MARGIN_S if timeout_s and timeout_s > 2 * HANG_MARGIN_S else None
        self.controller = controller  # the xdist controller runs no tests: it logs workers going down instead
        self._write(f"pid {os.getpid()}")

    def pytest_sessionstart(self, session):
        # here, not at configure: pytest's own faulthandler plugin enables it (to the terminal) at configure, and
        # the last enable() wins
        faulthandler.enable(file=self.fault, all_threads=True)

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):  # xdist controller only
        why = str(error).strip().splitlines()[0][:200] if error else "clean"
        self._write(f"down {node.gateway.id} {why}")

    def _write(self, line: str) -> None:
        self.log.write(f"{time.strftime('%H:%M:%S', time.gmtime())} {line}\n")
        self.log.flush()
        try:
            os.fsync(self.log.fileno())  # a killed process keeps what it wrote
        except OSError:
            pass

    def pytest_runtest_logstart(self, nodeid, location):
        if self.controller:
            return
        self._write(f"start {nodeid}")
        if self.hang_s:
            self.fault.write(f"\n--- stacks if {nodeid} runs past {self.hang_s:.0f} s ---\n")
            self.fault.flush()
            faulthandler.dump_traceback_later(self.hang_s, repeat=False, file=self.fault)

    def pytest_runtest_logfinish(self, nodeid, location):
        if self.controller:
            return
        if self.hang_s:
            faulthandler.cancel_dump_traceback_later()
        self._write(f"end {nodeid}")

    def pytest_unconfigure(self, config):
        self._write("exit")
        faulthandler.cancel_dump_traceback_later()


def register(config) -> None:
    """Called from conftest.pytest_configure: on when ORRUNFX_TEST_TRAIL names a folder."""
    folder = os.environ.get("ORRUNFX_TEST_TRAIL")
    if not folder:
        return
    timeout = config.getoption("timeout", None) if config.pluginmanager.hasplugin("timeout") else None
    controller = "PYTEST_XDIST_WORKER" not in os.environ and bool(getattr(config.option, "numprocesses", None))
    config.pluginmanager.register(TrailPlugin(Path(folder), float(timeout) if timeout else None, controller),
                                  "orrunfx-trail")


def unfinished(folder: Path) -> list[tuple[str, str, str]]:
    """(process, start time, test) for every process whose last test started and never ended."""
    out = []
    for log in sorted(folder.glob("*.log")):
        last = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split(" ", 2)
            if len(parts) == 3 and parts[1] == "start":
                last = (parts[0], parts[2])
            elif len(parts) >= 2 and parts[1] in ("end", "exit"):
                last = None
        if last:
            out.append((log.stem, last[0], last[1]))
    return out


def _kb(path: Path, *fields: str) -> int:
    """Sum of the named kB fields of a /proc file (0 when the process is gone)."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    return sum(int(line.split()[1]) for line in lines if line.split(":")[0] in fields)


def memory_line(folder: Path, proc: Path = Path("/proc")) -> tuple[float, str]:
    """(GB left, memory and swap together; one line saying so, with every process's GB and the test it is in)."""
    left = _kb(proc / "meminfo", "MemAvailable", "SwapFree") / 1e6
    now = {who: nodeid for who, _t, nodeid in unfinished(folder)}
    parts = []
    for log in sorted(folder.glob("*.log")):
        pids = [w[2] for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(w := line.split()) == 3 and w[1] == "pid"]
        size = _kb(proc / pids[-1] / "status", "VmRSS", "VmSwap") / 1e6 if pids else 0.0
        if size:
            parts.append(f"{log.stem} {size:.1f} {now.get(log.stem, '-')}")
    return left, f"[memory] {left:.1f} GB left | " + " | ".join(parts)


def watch(folder: Path, every_s: float = 60.0, look_s: float = 5.0, drop_gb: float = 1.5) -> None:
    """Print memory_line every minute, and at once when ``drop_gb`` went since the last line. Runs until killed."""
    said, at = float("inf"), -float("inf")
    while True:
        left, line = memory_line(folder)
        if time.monotonic() - at >= every_s or said - left >= drop_gb:
            print(time.strftime("%H:%M:%S", time.gmtime()), line, flush=True)
            said, at = left, time.monotonic()
        time.sleep(look_s)


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "watch":
        watch(Path(argv[1]))
    folder = Path(argv[0]) if argv else Path(os.environ.get("ORRUNFX_TEST_TRAIL", "."))
    if not folder.is_dir():
        print(f"no test trail in {folder}")
        return 0
    left = unfinished(folder)
    print("tests that started and never ended (the process died or was stopped in them):")
    for proc, t, nodeid in left:
        print(f"  {proc}: {nodeid} (started {t} UTC)")
    if not left:
        print("  none")
    for f in sorted(folder.glob("*.fault")):
        text = f.read_text(encoding="utf-8", errors="replace")
        # the "--- stacks if ..." markers alone mean nothing happened; print only real stacks
        stacks = [b for b in text.split("\n--- ") if "File \"" in b or "Fatal Python error" in b or "fatal exception" in b]
        if stacks:
            print(f"\n== {f.name}: faulthandler stacks (native crash or hang) ==")
            for b in stacks[-3:]:
                # the crash itself stands at the top of its thread's stack; the end is only pytest's own frames
                print(b if len(b) <= 12000 else f"{b[:8000]}\n  ...\n{b[-4000:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
