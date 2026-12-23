# SPDX-License-Identifier: GPL-3.0-or-later
"""Name the test that broke the GPU, and keep it from failing the ones after it.

An illegal memory access (CUDA error 700) kills the whole CUDA context of a process. Kernels run asynchronously, so
the test that did it can pass, and every later test in the same process then fails with "Failed to allocate 12 bytes".
In the nightly of 2026-12-22 one such process failed about 40 tests and the log never said which test began it.

After each test this waits for the GPU and asks CUDA whether the context still works. If it does not, that test fails
with a message, and the process ends: under xdist a fresh worker takes over the remaining tests; a run in one process
stops there, since nothing after it could use the GPU. Costs nothing for tests that never opened a CUDA context.
"""

from __future__ import annotations

import os
import sys

import pytest


def gpu_error() -> str | None:
    """What is wrong with this process's CUDA contexts, or None (also when it has none)."""
    if "warp" not in sys.modules:
        return None
    from warp._src import context

    if context.runtime is None:
        return None
    core = context.runtime.core
    for d in context.runtime.cuda_devices:
        if not d.has_context:  # never used: asking would open one
            continue
        core.wp_cuda_context_synchronize(d.context)  # kernels still running report their errors here
        err = core.wp_cuda_context_check(d.context)
        if err:
            return f"CUDA error {err} on {d.alias}"
    return None


class GpuGuard:
    def __init__(self) -> None:
        self.dead: str | None = None

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        if call.when != "teardown":
            return report
        if not self.dead and (error := gpu_error()):
            self.dead = f"{error} after {item.nodeid}"
        if self.dead:
            if "PYTEST_XDIST_WORKER" not in os.environ:
                item.session.shouldstop = f"the GPU context is gone: {self.dead}"
            report.outcome = "failed"
            report.longrepr = (f"{self.dead}: this test broke the GPU for its whole process (an illegal memory access "
                               f"in one of its kernels). Later tests get a new process.\n{report.longrepr or ''}")
        return report

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_logfinish(self, nodeid, location):
        if self.dead and "PYTEST_XDIST_WORKER" in os.environ:
            os._exit(86)  # xdist starts another worker; a normal exit would hang or crash in the dead context
