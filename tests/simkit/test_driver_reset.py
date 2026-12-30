# SPDX-License-Identifier: GPL-3.0-or-later
"""A graphics driver reset costs the test it hits one rerun, not every later test of the process (tests/conftest.py)."""

import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.mark.parametrize("says", ["submit failed: -4 (VK_ERROR_DEVICE_LOST)", "vkWaitForFences failed: VkResult -4 (device lost)"])
def test_the_tests_after_a_reset_get_a_new_device(pytester, monkeypatch, vulkan, says):
    pytest.importorskip("pytest_rerunfailures")
    tests = Path(__file__).parents[1]
    for name in [n for n in os.environ if n.startswith("ORRUNFX_") and n != "ORRUNFX_LAVAPIPE_ICD"]:
        monkeypatch.delenv(name)  # this job's own share of the suite, its reports and maps
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(tests), os.environ.get("PYTHONPATH")) if p))
    pytester.makeconftest((tests / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile("""
        import numpy as np
        import pytest
        from orrunfx.simkit import prims

        seen = []

        @pytest.fixture(scope="module")
        def runner(vulkan):  # what a module makes on the device goes with it
            return vulkan, prims.buffer(vulkan, 16)

        def works(dev):
            b = prims.buffer(dev, 16, np.arange(4, dtype=np.uint32))
            assert b.to_numpy().view(np.uint32).tolist() == [0, 1, 2, 3]

        def test_hit(vulkan, runner):
            seen.append(vulkan)
            works(vulkan)
            if len(seen) == 1:
                raise RuntimeError("SAYS")
            assert vulkan is not seen[0]

        def test_later(vulkan, runner):
            assert vulkan is seen[1] and runner[0] is vulkan
            works(vulkan)
    """.replace("SAYS", says))
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:randomly", "--reruns", "1")  # (in the order written)
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*1 rerun*"])
