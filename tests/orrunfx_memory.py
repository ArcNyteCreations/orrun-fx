# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand memory back between test files (docs/TESTING.md "Memory").

A test process runs hundreds of files, and grew from 1 GB to 6-12 GB doing so: three of them filled GitHub's 16 GB
machine, which then shut down in the middle of the run (2026-12-24: twice in PR 707's queue runs, and that night's
nightly). After each file this empties the caches the app keeps large things in, collects, and gives what malloc still
holds back to the system: with many threads, freed blocks stay scattered over its arenas, 0.2-0.4 GB after a file of
simulations.
"""

from __future__ import annotations

import ctypes
import gc
import sys

import pytest

# (module, name) of caches that hold large things for the next one who asks. Only modules already loaded are looked at.
CACHES = (("orrunfx.plants.shape", "_MADE"), ("orrunfx.plants.plant", "_WOOD"))


def release() -> None:
    for module, name in CACHES:
        m = sys.modules.get(module)
        if m is not None:
            with m._KEEPING:
                getattr(m, name).clear()
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):  # not glibc
            pass


class MemoryPlugin:
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item, nextitem):
        try:
            return (yield)  # the file's own fixtures go first
        finally:
            if nextitem is None or nextitem.path != item.path:
                release()
