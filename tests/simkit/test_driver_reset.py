# SPDX-License-Identifier: GPL-3.0-or-later
"""A graphics driver reset costs the test it hits one rerun, not every later test of the process (tests/conftest.py)."""

import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def test_the_tests_after_a_reset_get_a_new_device(pytester, monkeypatch, vulkan):
    pytest.importorskip("pytest_rerunfailures")
    tests = Path(__file__).parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(tests), os.environ.get("PYTHONPATH")) if p))
    pytester.makeconftest((tests / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile("""
        import numpy as np
        from orrunfx.simkit import prims

        seen = []

        def works(dev):
            b = prims.buffer(dev, 16, np.arange(4, dtype=np.uint32))
            assert b.to_numpy().view(np.uint32).tolist() == [0, 1, 2, 3]

        def test_hit(vulkan, gas_runner):
            seen.append(vulkan)
            works(vulkan)
            if len(seen) == 1:
                raise RuntimeError("submit failed: -4 (VK_ERROR_DEVICE_LOST)")
            assert vulkan is not seen[0]

        def test_later(vulkan, gas_runner):
            assert vulkan is seen[1] and gas_runner.dev is vulkan
            works(vulkan)
    """)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--reruns", "1")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*1 rerun*"])
