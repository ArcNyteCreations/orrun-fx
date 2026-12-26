# SPDX-License-Identifier: GPL-3.0-or-later
"""A failed UI stress session prints its report at once, not only in the summary at the end: a job that hits its
time limit (ui-stress on Windows, December 2026: killed at 120 min with 8 seeds failed) loses the summary, and
with it which seeds failed and why. Under xdist this runs in the controller, which gets every worker's report."""

from __future__ import annotations

import pytest
from orrunfx_windows import free_windows_made_here


@pytest.fixture(autouse=True)
def _free_new_windows():
    """A window left over slows every later theme switch on the worker: it took 6 to 8 minutes in the merge queue
    behind these sessions, half a minute alone (2026-12-25)."""
    yield from free_windows_made_here()


def pytest_runtest_logreport(report):
    import os
    import sys

    if os.environ.get("PYTEST_XDIST_WORKER"):  # the controller prints it, once
        return
    # hooks of a conftest see every test's report: only the stress tests here
    if report.failed and report.when in ("setup", "call", "teardown") and "tests/stress/" in report.nodeid:
        text = report.longreprtext
        print(f"\n=== FAILED {report.nodeid} ({report.when}) ===\n{text[-8000:]}\n=== end of {report.nodeid} ===",
              file=sys.stderr, flush=True)
